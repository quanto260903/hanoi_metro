"""
Hanoi Metro AI Agent - Bộ công cụ cho vòng lặp agent (src/agent/loop.py).

Mỗi công cụ là một hàm Python mà LLM gọi theo tên; tham số do LLM viết nên được kiểm tra lại ở đây, còn những thứ LLM
KHÔNG được quyết thì gắn sẵn khi dựng `Toolbox`:
- `filters`: phạm vi xem của người hỏi. Mọi lần tìm / đọc văn bản nội bộ đều mang nó; LLM không có tham số nào để đổi.
- `outbound`: kiểm tra danh sách chặn tài liệu mật trước khi nội dung một văn bản được trả cho LLM bên ngoài. Văn bản bị
  chặn được bỏ khỏi kết quả (kèm thông báo), thiếu cấu hình danh sách chặn thì dừng hẳn (fail-closed như luồng hỏi đáp).
- web: câu tìm kiếm qua `QueryGuard`; chỉ đọc được trang đã xuất hiện trong kết quả tìm (LLM không tự ghép địa chỉ để đẩy
  dữ liệu ra ngoài qua URL); mọi lần tra ghi `WebAuditLog`.

Nguồn đánh số liên tục trong cả lượt: văn bản nội bộ [1], [2]… (một văn bản một số dù được tìm thấy nhiều lần), trang web
[W1], [W2]…; mã chương trình ghép danh sách nguồn từ các số này nên luôn trỏ đúng file / địa chỉ.
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from src.agent.llm import ToolCall
from src.agent.web import QueryGuard, QueryRejected, WebAuditLog, WebSearch, WebUnavailable
from src.indexing.indexer import BlockedDocumentError, BlocklistNotConfigured
from src.indexing.models import DocRecord
from src.store.base import Filters
from src.text.normalize import approx_tokens

logger = logging.getLogger("hanoi_metro.tools")


@dataclass
class WebTools:
    """Những gì công cụ web cần, do runtime dựng từ cấu hình (WEB_*)."""
    client: WebSearch
    guard: QueryGuard
    audit: WebAuditLog


@dataclass
class WebSource:
    n: int
    title: str
    url: str

    @property
    def label(self) -> str:
        return f"W{self.n}"


def _fn(name: str, description: str, properties: Dict, required: Sequence[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required), "additionalProperties": False}}}


INTERNAL_TOOLS = [
    _fn("search_internal", "Tìm đoạn văn liên quan trong kho văn bản nội bộ của công ty.",
        {"query": {"type": "string", "description": "Câu tìm kiếm tiếng Việt, tự đủ nghĩa"}}, ["query"]),
    _fn("read_document", "Đọc nội dung một văn bản nội bộ (thông tin chung, căn cứ, nội dung theo trang).",
        {"document": {"type": "string", "description": "Số hiệu (vd 916/CV-VT&QLPT) hoặc doc_id"},
         "page_from": {"type": "integer", "description": "Trang bắt đầu (tùy chọn)"},
         "page_to": {"type": "integer", "description": "Trang kết thúc (tùy chọn)"}}, ["document"]),
]
WEB_TOOLS = [
    _fn("web_search", "Tìm văn bản pháp luật công khai (luật, nghị định, thông tư, quy chuẩn…) trên các trang được phép.",
        {"query": {"type": "string", "description": "Chỉ tên loại, số hiệu, năm, chủ đề chung của văn bản pháp luật"}},
        ["query"]),
    _fn("web_fetch", "Đọc nội dung một trang web đã có trong kết quả web_search.",
        {"url": {"type": "string", "description": "Địa chỉ lấy nguyên từ kết quả web_search"}}, ["url"]),
]


@dataclass
class Toolbox:
    assistant: "object"                                     # DocumentAssistant (tránh import vòng)
    filters: Optional[Filters]
    web: Optional[WebTools] = None
    user: str = ""
    outbound: Optional[Callable[[Sequence[str]], None]] = None
    search_k: int = 6
    result_tokens: int = 2500                               # trần token của MỖI kết quả công cụ đưa lại cho LLM
    doc_ids: List[str] = field(default_factory=list)        # văn bản nội bộ đã đưa vào ngữ cảnh (nhật ký truy cập)
    internal: List = field(default_factory=list)            # Source theo thứ tự số [n]
    web_sources: List[WebSource] = field(default_factory=list)
    context: List[str] = field(default_factory=list)        # mọi nội dung đã đưa cho LLM: kiểm tra số liệu bịa
    _by_doc: Dict[str, object] = field(default_factory=dict)
    _hits: Dict[str, WebSource] = field(default_factory=dict)
    _blocked: int = 0

    @property
    def specs(self) -> List[dict]:
        return INTERNAL_TOOLS + (WEB_TOOLS if self.web is not None else [])

    @property
    def blocked(self) -> int:
        return self._blocked

    def call(self, call: ToolCall) -> str:
        handler = {"search_internal": self.search_internal, "read_document": self.read_document,
                   "web_search": self.web_search, "web_fetch": self.web_fetch}.get(call.name)
        if handler is None or (call.name.startswith("web_") and self.web is None):
            return f"Không có công cụ '{call.name}'."
        try:
            out = handler(**{k: v for k, v in call.arguments.items() if k in _PARAMS[call.name]})
        except TypeError:
            return f"Thiếu hoặc sai tham số cho công cụ '{call.name}'."
        self.context.append(out)
        return out

    # ------------------------------------------------------------ nội bộ
    def _sendable(self, doc_id: str) -> bool:
        if self.outbound is None:
            return True
        try:
            self.outbound([doc_id])
            return True
        except BlocklistNotConfigured:
            raise
        except BlockedDocumentError:
            self._blocked += 1
            return False

    def _register(self, doc: DocRecord, citation: str, pages: str, body: str, chunk_id: str = ""):
        from src.agent.assistant import Source
        src = self._by_doc.get(doc.doc_id)
        if src is None:
            src = Source(len(self.internal) + 1, citation, doc.doc_id, chunk_id, doc.source_file, pages, body, anchor=pages)
            self._by_doc[doc.doc_id] = src
            self.internal.append(src)
            self.doc_ids.append(doc.doc_id)
        else:
            src.body += "\n\n" + body
        return src

    def search_internal(self, query: str = "") -> str:
        query = " ".join(str(query).split())
        if not query:
            return "Câu tìm kiếm trống."
        res = self.assistant.search(query, self.filters, k=self.search_k)
        parts, used, skipped = [], 0, 0
        for ev in res.evidence:
            if not self._sendable(ev.doc.doc_id):
                skipped += 1
                continue
            body = ev.parent.text if ev.parent and approx_tokens(ev.parent.text) <= self.result_tokens // 2 else ev.chunk.text
            cost = approx_tokens(body)
            if used + cost > self.result_tokens:
                if parts:
                    break
                body = " ".join(body.split()[: int(self.result_tokens / 1.3)])
            src = self._register(ev.doc, ev.citation, ev.pages, body, ev.chunk.chunk_id)
            parts.append(f"[{src.n}] {ev.citation}\n{ev.chunk.context}\n{body}")
            used += approx_tokens(body)
        if skipped:
            parts.append(f"({skipped} kết quả là tài liệu có dấu chỉ độ mật nên không được đưa vào xử lý.)")
        return "\n\n---\n\n".join(parts) if parts else "Không tìm thấy đoạn văn nội bộ nào liên quan."

    def read_document(self, document: str = "", page_from: Optional[int] = None, page_to: Optional[int] = None) -> str:
        from src.agent.assistant import DocumentNotFound
        ref = " ".join(str(document).split())
        if not ref:
            return "Chưa nêu văn bản cần đọc."
        try:
            ans = self.assistant.read_document(ref, _page(page_from), _page(page_to), self.filters,
                                               max_tokens=self.result_tokens)
        except DocumentNotFound as e:
            return f"Không tìm thấy văn bản nội bộ: {e}"
        doc = ans.document
        if doc is None:
            return "Không đọc được văn bản."
        if not self._sendable(doc.doc_id):
            return "Văn bản này có dấu chỉ độ mật nên không được đưa vào xử lý."
        pages = f"trang 1–{doc.total_pages}" if doc.total_pages > 1 else "trang 1"
        citation = f"{doc.so_hieu + ' – ' if doc.so_hieu else ''}{doc.source_file}, {pages}"
        src = self._register(doc, citation, pages, ans.text)
        notes = "".join(f"\n({n})" for n in ans.notes)
        return f"[{src.n}] {citation}\n{ans.text}{notes}"

    # ------------------------------------------------------------ web
    def web_search(self, query: str = "") -> str:
        try:
            q = self.web.guard.check(str(query))
        except QueryRejected as e:
            self.web.audit.write(self.user, "tim", " ".join(str(query).split())[:200], "tu_choi")
            return f"Câu tìm kiếm bị từ chối: {e}"
        try:
            hits = self.web.client.search(q)
        except WebUnavailable as e:
            logger.warning(f"Tìm web lỗi: {e}")
            self.web.audit.write(self.user, "tim", q, "loi")
            return "Không tra được web lúc này (máy tìm kiếm không phản hồi)."
        self.web.audit.write(self.user, "tim", q, "ok", len(hits))
        if not hits:
            return "Không có kết quả web nào trên các trang được phép."
        rows = []
        for h in hits:
            src = self._web_source(h.title, h.url)
            rows.append(f"[{src.label}] {h.title}\n{h.url}\n{h.snippet}")
        return "\n\n".join(rows)

    def web_fetch(self, url: str = "") -> str:
        url = str(url).strip()
        src = self._hits.get(url)
        if src is None:
            self.web.audit.write(self.user, "doc", url[:300], "tu_choi")
            return "Chỉ đọc được trang đã có trong kết quả web_search."
        try:
            page = self.web.client.fetch(url)
        except (QueryRejected, WebUnavailable) as e:
            self.web.audit.write(self.user, "doc", url, "loi")
            return f"Không đọc được trang [{src.label}]: {e}"
        self.web.audit.write(self.user, "doc", url, "ok")
        if page.title:
            src.title = page.title
        cut = "\n(Nội dung bị cắt bớt.)" if page.truncated else ""
        return f"[{src.label}] {src.title}\n{page.url}\n{page.text}{cut}"

    def _web_source(self, title: str, url: str) -> WebSource:
        src = self._hits.get(url)
        if src is None:
            src = WebSource(len(self.web_sources) + 1, title or url, url)
            self._hits[url] = src
            self.web_sources.append(src)
        return src


_PARAMS = {"search_internal": {"query"}, "read_document": {"document", "page_from", "page_to"},
           "web_search": {"query"}, "web_fetch": {"url"}}


def _page(value) -> Optional[int]:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None
