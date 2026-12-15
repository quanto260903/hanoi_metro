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
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.agent.llm import ToolCall
from src.agent.web import QueryGuard, QueryRejected, WebAuditLog, WebBlocked, WebPage, WebSearch, WebUnavailable, on_domains
from src.indexing.indexer import BlockedDocumentError, BlocklistNotConfigured
from src.indexing.models import DocRecord
from src.store.base import Filters
from src.text.normalize import approx_tokens, fold

logger = logging.getLogger("hanoi_metro.tools")


@dataclass
class WebTools:
    """Những gì công cụ web cần, do runtime dựng từ cấu hình (WEB_*)."""
    client: WebSearch
    guard: QueryGuard
    audit: WebAuditLog
    max_chars: int = 8000                    # WEB_FETCH_MAX_CHARS: số ký tự mỗi lần đọc trang đưa cho LLM
    # đọc trang PDF scan (WEB_PDF_OCR): src.files.scan.ScanReader – VLM có sổ chi phí (đọc lại cùng file không tốn) hoặc
    # RapidOCR trên máy; None = báo là bản scan, không đọc
    ocr: Optional[object] = None
    # WEB_SNIPPET_ONLY_DOMAINS: trang chặn chương trình tự động / tải nội dung bằng JavaScript → chỉ dùng đoạn trích
    snippet_only: Sequence[str] = ()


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
    _fn("web_fetch", "Đọc một trang web hoặc tệp PDF đính kèm đã xuất hiện trong kết quả web_search / web_fetch trước. "
        "Văn bản dài: dùng find để lấy đúng đoạn có từ khóa (vd 'bảo trì', 'Điều 12'), hoặc page để đọc từ trang PDF đó.",
        {"url": {"type": "string", "description": "Địa chỉ lấy nguyên từ kết quả trước"},
         "find": {"type": "string", "description": "Từ khóa cần tìm trong trang (tùy chọn)"},
         "page": {"type": "integer", "description": "PDF: trang bắt đầu đọc (tùy chọn)"}}, ["url"]),
]


BLOCKED_REPLY = ("Máy tìm kiếm bên ngoài đang tạm chặn máy chủ (CAPTCHA / quá nhiều yêu cầu), nên KHÔNG có kết quả – đây "
                 "không phải là không có văn bản. Không gọi web_search nữa trong lượt này; trả lời từ tài liệu nội bộ và "
                 "nói rõ phần pháp luật bên ngoài chưa tra được, người dùng thử lại sau vài phút.")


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
    _blocked: bool = False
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
        if self._blocked:                      # đã bị chặn trong lượt này: gửi thêm chỉ kéo dài thời gian bị khóa
            self.web.audit.write(self.user, "tim", q, "bo_qua")
            return BLOCKED_REPLY
        try:
            hits = self.web.client.search(q)
        except WebBlocked as e:
            logger.warning(f"Tìm web bị chặn: {e}")
            self.web.audit.write(self.user, "tim", q, "bi_chan")
            self._blocked = True
            return BLOCKED_REPLY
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
            mark = " (chỉ có đoạn trích – trang không cho đọc toàn văn)" if on_domains(h.url, self.web.snippet_only) else ""
            rows.append(f"[{src.label}] {h.title}{mark}\n{h.url}\n{h.snippet}")
        return "\n\n".join(rows)

    def web_fetch(self, url: str = "", find: str = "", page: Optional[int] = None) -> str:
        url = str(url).strip()
        src = self._hits.get(url)
        if src is None:
            self.web.audit.write(self.user, "doc", url[:300], "tu_choi")
            return "Chỉ đọc được trang đã có trong kết quả web_search hoặc tệp đính kèm của trang đã đọc."
        if on_domains(url, self.web.snippet_only):        # không gửi yêu cầu ra ngoài: biết trước là không đọc được
            return (f"Trang [{src.label}] không cho đọc toàn văn tự động; chỉ dùng đoạn trích trong kết quả tìm. Tìm bản "
                    "chính thức trên vanban.chinhphu.vn hoặc congbao.chinhphu.vn (web_search kèm số hiệu văn bản).")
        try:
            doc = self.web.client.fetch(url)
        except (QueryRejected, WebUnavailable) as e:
            self.web.audit.write(self.user, "doc", url, "loi")
            return f"Không đọc được trang [{src.label}]: {e}"
        self.web.audit.write(self.user, "doc", url, "ok")
        if doc.title and not doc.is_pdf:
            src.title = doc.title
        notes: List[str] = []
        if doc.is_pdf:
            text = self._pdf_text(doc, _page(page) or 1, notes)
        else:
            text = doc.text
            if doc.truncated:
                notes.append("Trang quá dài, phần cuối không được đọc.")
        body, more = excerpt(text, str(find or ""), self.web.max_chars)
        if more:
            notes.append(more)
        for name, link in doc.attachments:
            att = self._web_source(f"{src.title} – tệp {name}", link)
            notes.append(f"Tệp đính kèm [{att.label}] {name}: {link}")
        tail = "".join(f"\n({n})" for n in notes)
        return f"[{src.label}] {src.title}\n{doc.url}\n{body}{tail}"

    def _pdf_text(self, doc: WebPage, start: int, notes: List[str]) -> str:
        """Chữ của PDF từ trang `start`, có dấu [Trang n]. Trang scan đọc bằng OCR (WEB_PDF_OCR) trong giới hạn số trang
        mỗi lần; văn bản pháp luật công khai nên không qua danh sách chặn tài liệu mật nội bộ."""
        pages = list(doc.pages)
        total = len(pages)
        start = min(max(1, start), max(1, total))
        scans = [i for i in doc.scan_pages if i >= start - 1]
        if scans and self.web.ocr is None:
            notes.append(f"{len(doc.scan_pages)}/{total} trang là bản scan, chưa bật đọc bản scan (WEB_PDF_OCR=off).")
        elif scans:
            from src.files.attachments import Attachment
            from src.files.scan import ScanRefused
            limit = getattr(self.web.ocr, "max_pages", len(scans))
            batch = scans[:limit]
            try:
                read = self.web.ocr.read(Attachment(doc.title or "web.pdf", "pdf", doc.data), batch)
                for i, t in read.items():
                    pages[i] = t
                if len(scans) > len(batch):
                    notes.append(f"Đã đọc bản scan tới trang {batch[-1] + 1}/{total}; đọc tiếp bằng page={batch[-1] + 2}.")
            except ScanRefused as e:
                notes.append(f"Không đọc được bản scan: {e}")
            except Exception as e:              # OCR / VLM lỗi: báo bằng lời, không làm hỏng cả lượt agent
                logger.warning(f"Đọc PDF scan trên web lỗi: {type(e).__name__}")
                notes.append("Không đọc được bản scan lúc này.")
        return "\n".join(f"[Trang {i + 1}]\n{pages[i].strip()}" for i in range(start - 1, total))

    def _web_source(self, title: str, url: str) -> WebSource:
        src = self._hits.get(url)
        if src is None:
            src = WebSource(len(self.web_sources) + 1, title or url, url)
            self._hits[url] = src
            self.web_sources.append(src)
        return src


_PARAMS = {"search_internal": {"query"}, "read_document": {"document", "page_from", "page_to"},
           "web_search": {"query"}, "web_fetch": {"url", "find", "page"}}


def _folded(text: str) -> str:
    """Bỏ dấu, chữ thường, GIỮ NGUYÊN độ dài (mỗi ký tự NFC → đúng một ký tự) để vị trí tìm thấy trùng với văn bản gốc."""
    return "".join((fold(ch) + " ")[0] for ch in text)


def excerpt(text: str, find: str, limit: int) -> Tuple[str, str]:
    """(đoạn đưa cho LLM, ghi chú). Có từ khóa: các đoạn quanh chỗ khớp (gộp chỗ chồng nhau) tới `limit` ký tự; không
    có: phần đầu văn bản. Ghi chú nói còn bao nhiêu chưa đọc để LLM biết dùng find / page."""
    text = unicodedata.normalize("NFC", text)
    key = " ".join(_folded(unicodedata.normalize("NFC", find)).split())
    if not key:
        if len(text) <= limit:
            return text, ""
        return text[:limit], (f"Mới đọc {limit}/{len(text)} ký tự; dùng find (từ khóa) hoặc page để đọc phần cần thiết.")
    hay = _folded(text)
    spans: List[List[int]] = []
    for m in re.finditer(re.escape(key), hay):
        a, b = max(0, m.start() - 500), min(len(text), m.end() + 1500)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    if not spans:
        head = text[:limit // 2]
        return head, f"Không thấy '{find}' trong phần đã đọc; dưới đây là phần đầu."
    parts, used = [], 0
    for a, b in spans:
        if used >= limit:
            break
        piece = text[a:min(b, a + limit - used)]
        parts.append(piece)
        used += len(piece)
    shown = sum(1 for _ in parts)
    note = f"Có {len(spans)} đoạn chứa '{find}', đã đưa {shown} đoạn." if len(spans) > shown else ""
    return "\n…\n".join(parts), note


def _page(value) -> Optional[int]:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None
