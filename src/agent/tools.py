"""
Hanoi Metro AI Agent - Bộ công cụ cho vòng lặp agent (src/agent/loop.py).

Mỗi công cụ là một hàm Python mà LLM gọi theo tên; tham số do LLM viết nên được kiểm tra lại ở đây, còn những thứ LLM
KHÔNG được quyết thì gắn sẵn khi dựng `Toolbox`:
- `filters`: phạm vi xem của người hỏi. Mọi lần tìm / đọc văn bản nội bộ đều mang nó; LLM không có tham số nào để đổi.
- `outbound`: kiểm tra danh sách chặn tài liệu mật trước khi nội dung một văn bản được trả cho LLM bên ngoài. Văn bản bị
  chặn được bỏ khỏi kết quả (kèm thông báo), thiếu cấu hình danh sách chặn thì dừng hẳn (fail-closed như luồng hỏi đáp).
- web: câu tìm kiếm qua `QueryGuard`; chỉ đọc được trang đã xuất hiện trong kết quả tìm hoặc là liên kết trên trang đã
  đọc (LLM không tự ghép địa chỉ để đẩy dữ liệu ra ngoài qua URL); mọi lần tra ghi `WebAuditLog`.
- đọc trang (WEB_READER=on): trang được giao cho con đọc riêng (src/agent/reader.py, context trống); con chính chỉ nhận bản
  ghi chép ngắn có trích dẫn nguyên văn đã đối chiếu. `nguyen_van=true` = lấy đoạn chữ gốc như trước (find / page).
- tìm kỹ (`muc_do="ky"`): tối đa WEB_DEEP_MAX lần mỗi câu hỏi, quá thì code tự hạ về tìm nhanh.

Nguồn đánh số liên tục trong cả lượt: văn bản nội bộ [1], [2]… (một văn bản một số dù được tìm thấy nhiều lần), trang web
[W1], [W2]…; mã chương trình ghép danh sách nguồn từ các số này nên luôn trỏ đúng file / địa chỉ.
"""

import inspect
import logging
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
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
    # WEB_SNIPPET_ONLY_DOMAINS: trang chặn chương trình tự động / tải nội dung bằng JavaScript → không tự tải; nhờ dịch
    # vụ tìm kiếm trích nội dung (client.extract) nếu có, không thì chỉ dùng đoạn trích
    snippet_only: Sequence[str] = ()
    reader: Optional[object] = None          # src.agent.reader.PageReader (WEB_READER=on); None = đưa đoạn chữ gốc như cũ
    deep_max: int = 3                        # WEB_DEEP_MAX: số lần tìm kỹ tối đa mỗi câu hỏi
    debug_dir: Optional[Path] = None         # WEB_DEBUG_LOG=on (chỉ bản test): mỗi câu hỏi ghi một file kiểm tra

    @property
    def can_highlight(self) -> bool:
        return callable(getattr(self.client, "highlights", None))

    @property
    def can_extract(self) -> bool:
        return callable(getattr(self.client, "extract", None))

    @property
    def can_deep(self) -> bool:
        try:
            return "deep" in inspect.signature(self.client.search).parameters
        except (TypeError, ValueError):
            return False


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

# bản đầy đủ (dịch vụ tìm kiếm có mức tìm kỹ + con đọc trang riêng)
WEB_SEARCH_OPEN = _fn(
    "web_search", "Tìm trên toàn bộ web (văn bản pháp luật, tiêu chuẩn trong nước và quốc tế, kỹ thuật, thiết bị, nhà sản "
    "xuất, thị trường, tin tức…). Trả về tiêu đề, địa chỉ, ngày (nếu có) và các đoạn trích liên quan của mỗi trang. Nhiều "
    "câu tìm độc lập: gọi cùng một lượt để chạy song song.",
    {"query": {"type": "string", "description": "Câu tìm ngắn, đúng thuật ngữ (tiếng Việt hoặc tiếng Anh). KHÔNG chứa "
                                                "thông tin nội bộ: số hiệu văn bản nội bộ, tên người, số liệu, gói thầu"},
     "muc_do": {"type": "string", "enum": ["nhanh", "ky"],
                "description": "nhanh (mặc định) | ky: kỹ hơn, mới hơn, đắt hơn – dùng khi tìm nhanh ra ít / lạc đề / cũ, "
                               "hoặc thông tin khó tìm, rất mới, giá cả, nghiên cứu nhiều bước"}},
    ["query"])
WEB_FETCH_READER = _fn(
    "web_fetch", "Đọc một trang (địa chỉ có trong kết quả web_search, hoặc liên kết / tệp đính kèm của trang đã đọc). "
    "Mặc định trả về các ĐOẠN NGUYÊN VĂN liên quan tới muc_dich (nhanh, < 1 giây). day_du=true: trợ lý đọc cả trang và trả "
    "bản ghi chép (tóm tắt, trích nguyên văn có vị trí) – chậm hơn, dùng khi đoạn liên quan chưa đủ hoặc cần cả mạch điều "
    "khoản / bảng số. Đọc nhiều trang: gọi cùng một lượt để chạy song song.",
    {"url": {"type": "string", "description": "Địa chỉ lấy nguyên từ kết quả trước"},
     "muc_dich": {"type": "string", "description": "Cần tìm gì trong trang này, cụ thể và đủ mọi ý cần (vd 'khoảng cách "
                                                  "cách điện tối thiểu cho thiết bị 1500 V DC; bảng giá trị; điều kiện ô nhiễm')"},
     "day_du": {"type": "boolean", "description": "true = đọc cả trang (chậm hơn); mặc định false"},
     "page": {"type": "integer", "description": "PDF: trang bắt đầu đọc (tùy chọn, đọc đầy đủ)"},
     "nguyen_van": {"type": "boolean", "description": "true = lấy nguyên văn đoạn chữ gốc quanh từ khóa find (kiểm lại "
                                                      "một điều khoản cụ thể)"},
     "find": {"type": "string", "description": "Từ khóa cần lấy nguyên văn khi nguyen_van=true (vd 'Điều 12')"}},
    ["url", "muc_dich"])

# tạo file cho người dùng tải về (src/files/xuat_file.py): LLM viết nội dung Markdown, code dựng file; chỉ có khi gateway
# bật kho file tạm + liên kết ký (Toolbox.files)
TAO_FILE = _fn(
    "tao_file", "Tạo file Word (docx), Excel (xlsx) hoặc PDF để người dùng tải về. CHỈ gọi khi người dùng yêu cầu file / "
    "xuất file / tải về. Gọi MỘT lần, sau khi đã có đủ thông tin, với nội dung hoàn chỉnh. Liên kết tải về được hệ thống tự "
    "gắn vào cuối câu trả lời.",
    {"loai": {"type": "string", "enum": ["docx", "xlsx", "pdf"], "description": "docx = Word, xlsx = Excel, pdf = PDF"},
     "tieu_de": {"type": "string", "description": "Tiêu đề hiển thị ở đầu file (tiếng Việt)"},
     "noi_dung": {"type": "string", "description": "TOÀN BỘ nội dung file bằng Markdown: ## đề mục, đoạn văn, gạch đầu "
                  "dòng, bảng |…|, **đậm**; giữ trích dẫn [n] / [Wn] (mục Nguồn cuối file do hệ thống tự thêm). Excel: dữ "
                  "liệu đặt trong bảng Markdown, đề mục ngay trên mỗi bảng thành tên sheet"},
     "ten_file": {"type": "string", "description": "Tên file ngắn, không có đuôi (tùy chọn)"}},
    ["loai", "tieu_de", "noi_dung"])
MAX_FILES = 6                # số file tạo tối đa trong một câu hỏi
VIEW_PARAM = "&xem=1"        # liên kết /tep/... mở xem trong trình duyệt (gateway trả inline) thay vì tải về


@dataclass
class MadeFile:
    name: str
    url: str                  # tải về
    view: str = ""            # xem trước trong tab trình duyệt ("" = không có)
    thumb: str = ""           # ảnh phần đầu trang 1 ("" = không có)
    title: str = ""
    pages: int = 0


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
    _known: Dict[str, str] = field(default_factory=dict)    # liên kết trên trang đã đọc: địa chỉ → chữ của liên kết
    _blocked: int = 0                                       # số tài liệu nội bộ bị chặn vì dấu mật
    _web_blocked: bool = False                              # máy tìm kiếm đã chặn / hết hạn mức trong lượt này
    _deep_used: int = 0
    _reads: Dict[str, int] = field(default_factory=dict)    # số lần đọc mỗi địa chỉ trong câu hỏi này
    _full: set = field(default_factory=set)                 # trang đã đọc đầy đủ (toàn văn / ghi chép cả trang)
    _inflight: set = field(default_factory=set)             # trang đang đọc (chống đọc trùng khi chạy song song)
    _raw_chars: int = 0                                     # chữ thô đã đưa thẳng cho con chính (so với RAW_TOTAL_MAX)
    deep_mode: bool = False                                 # câu "tìm kỹ" / nghiên cứu: ngân sách và đoạn trích lớn hơn
    deep_allowed: bool = True                               # False: câu ngoài lĩnh vực công ty → luôn tìm thường (AgentRun)
    _searches: int = 0
    _pages: int = 0
    trace: List[dict] = field(default_factory=list)         # nhật ký kiểm tra (WEB_DEBUG_LOG), chỉ khi bật
    _t0: float = field(default_factory=time.monotonic)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # con đọc trang: số lần đọc, token vào/ra, số trích dẫn, số trích dẫn không khớp nguyên văn
    reader_usage: Dict[str, int] = field(default_factory=lambda: {"pages": 0, "llm_calls": 0, "tokens_in": 0,
                                                                  "tokens_out": 0, "quotes": 0, "unverified": 0})
    # lưu file của NGƯỜI HỎI vào kho file tạm → liên kết tải về đã ký theo người đó (gateway gắn); None = không có tao_file
    files: Optional[Callable[[str, bytes], str]] = None
    made: List["MadeFile"] = field(default_factory=list)            # file đã tạo (tên, liên kết tải, xem trước, ảnh)

    @property
    def specs(self) -> List[dict]:
        extra = [TAO_FILE] if self.files is not None else []
        if self.web is None:
            return INTERNAL_TOOLS + extra
        if self.web.reader is not None:
            return INTERNAL_TOOLS + [WEB_SEARCH_OPEN, WEB_FETCH_READER] + extra
        return INTERNAL_TOOLS + WEB_TOOLS + extra

    @property
    def blocked(self) -> int:
        return self._blocked

    def call(self, call: ToolCall) -> str:
        handler = {"search_internal": self.search_internal, "read_document": self.read_document,
                   "web_search": self.web_search, "web_fetch": self.web_fetch,
                   "tao_file": self.tao_file if self.files is not None else None}.get(call.name)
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
        started = time.monotonic()
        with _SlowWatch("tìm kho"):
            res = self.assistant.search(query, self.filters, k=self.search_k)
        self._trace(kind="kho", what="Tìm kho", ref=query, seconds=round(time.monotonic() - started, 1),
                    status=f"{len(res.evidence)} đoạn")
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
        started = time.monotonic()
        try:
            with _SlowWatch("đọc văn bản nội bộ"):
                ans = self.assistant.read_document(ref, _page(page_from), _page(page_to), self.filters,
                                                   max_tokens=self.result_tokens)
        except DocumentNotFound as e:
            self._trace(kind="kho", what="Đọc văn bản nội bộ", ref=ref, seconds=round(time.monotonic() - started, 1),
                        status="không tìm thấy")
            return f"Không tìm thấy văn bản nội bộ: {e}"
        self._trace(kind="kho", what="Đọc văn bản nội bộ", ref=f"{ref} (trang {page_from or 1}–{page_to or 'hết'})",
                    seconds=round(time.monotonic() - started, 1), status="ok")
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

    # ------------------------------------------------------------ tạo file
    def tao_file(self, loai: str = "", tieu_de: str = "", noi_dung: str = "", ten_file: str = "") -> str:
        """Dựng file từ nội dung Markdown LLM viết (src/files/xuat_file.py), lưu vào kho file tạm của người hỏi. Liên kết do
        code gắn vào câu trả lời (AgentRun.finish), LLM không chép đường dẫn. Mục Nguồn của file ghép từ [n] / [Wn] có thật."""
        from src.agent.loop import normalize_citations
        from src.files.xuat_file import KINDS, build_file, safe_name
        kind = str(loai or "").strip().lower().lstrip(".")
        kind = {"word": "docx", "doc": "docx", "excel": "xlsx", "xls": "xlsx"}.get(kind, kind)
        if kind not in KINDS:
            return "loai phải là docx (Word), xlsx (Excel) hoặc pdf."
        body = str(noi_dung or "").strip()
        if not body:
            return "Nội dung file trống: viết toàn bộ nội dung vào noi_dung rồi gọi lại."
        with self._lock:
            if len(self.made) >= MAX_FILES:
                return f"Đã tạo {MAX_FILES} file cho câu hỏi này; không tạo thêm."
        started = time.monotonic()
        title = " ".join(str(tieu_de or "").split())[:200]
        body, sources = self._file_sources(normalize_citations(body))
        try:
            built = build_file(kind, title, body, sources)
        except ValueError as e:
            return f"Không tạo được file: {e}."
        except Exception as e:                   # lỗi khi dựng file: báo bằng lời, không làm hỏng cả lượt agent
            logger.warning(f"Tạo file {kind} lỗi: {type(e).__name__}: {e}")
            return "Không tạo được file lúc này (lỗi khi dựng file). Trả lời bằng chữ và nói rõ chưa tạo được file."
        name = f"{safe_name(ten_file or title)}.{kind}"
        url = self.files(name, built.data)
        stem = name.rsplit(".", 1)[0]
        # xem trước: PDF mở thẳng bằng trình xem của trình duyệt; Word / Excel mở trang HTML cùng nội dung (tab mới)
        if kind == "pdf":
            view = url + VIEW_PARAM
        else:
            view = self.files(f"{stem}_xem_truoc.html", built.preview.encode("utf-8")) + VIEW_PARAM if built.preview else ""
        thumb = self.files(f"{stem}_trang_1.png", built.thumb) + VIEW_PARAM if built.thumb else ""
        with self._lock:
            self.made.append(MadeFile(name, url, view, thumb, title or name, built.pages))
        size = max(1, len(built.data) // 1024)
        logger.info(f"Tạo file {kind}: {size} KB, {built.summary}, {len(sources)} nguồn")
        self._trace(kind="tep", what=f"Tạo file {kind}", ref=name, seconds=round(time.monotonic() - started, 1),
                    status=f"{size} KB – {built.summary}")
        return (f"Đã tạo file {name} ({built.summary}, {size} KB). Liên kết tải về được hệ thống tự gắn vào cuối câu trả "
                "lời: KHÔNG viết đường dẫn hay tên file dạng liên kết. Câu trả lời: một câu nói file gồm những gì, rồi 3–6 "
                "gạch đầu dòng nêu các ý / số liệu chính (có trích dẫn) để người hỏi nắm được ngay mà chưa cần mở file; "
                "không chép lại toàn bộ nội dung file.")

    def _file_sources(self, body: str) -> Tuple[str, List[Tuple[str, str, str]]]:
        """(nội dung đã đánh số lại nguồn web theo thứ tự xuất hiện, danh sách nguồn được trích trong file)."""
        from src.agent.loop import _RX_INTERNAL, _renumber_web
        internal = {s.n: s for s in self.internal}
        cited = [internal[n] for n in sorted({int(x) for x in _RX_INTERNAL.findall(body)}) if n in internal]
        body, web = _renumber_web(body, {s.n: s for s in self.web_sources})
        out = [(f"[{s.n}]", s.citation, "") for s in cited]
        out += [(f"[W{n}]", s.title, s.url) for n, s in web]
        return body, out

    # ------------------------------------------------------------ web
    # ------------------------------------------------------------ ngân sách mềm + nhật ký kiểm tra
    def _budget(self) -> Tuple[int, int]:
        """(số lần tìm, số lần đọc trang) nên dùng cho câu hỏi này: câu thường ít, câu tìm kỹ / nghiên cứu nhiều hơn."""
        return BUDGET_DEEP if self.deep_mode else BUDGET_NORMAL

    def _over(self, kind: str) -> str:
        """'' = trong ngân sách; 'mem' = vượt (vẫn chạy, nhắc trả lời); 'cung' = vượt xa (không chạy)."""
        used = self._searches if kind == "tim" else self._pages
        soft = self._budget()[0 if kind == "tim" else 1]
        if used > 2 * soft:
            return "cung"
        return "mem" if used > soft else ""

    def _budget_note(self) -> str:
        s, p = self._budget()
        return (f"\n(Ngân sách câu hỏi này: đã tìm {self._searches}/{s} lần, đọc {self._pages}/{p} trang. Nếu đã đủ MỌI ý "
                "người hỏi cần thì DỪNG và viết câu trả lời; còn thiếu ý cốt lõi thì chỉ đọc thêm nguồn sát nhất cho ý đó.)")

    def _trace(self, **event) -> None:
        if self.web is not None and self.web.debug_dir is not None:
            event["t"] = round(time.monotonic() - self._t0, 1)
            with self._lock:
                self.trace.append(event)

    def web_search(self, query: str = "", muc_do: str = "nhanh") -> str:
        started = time.monotonic()
        try:
            q = self.web.guard.check(str(query))
        except QueryRejected as e:
            self.web.audit.write(self.user, "tim", " ".join(str(query).split())[:200], "tu_choi")
            self._trace(kind="tim", query=str(query), status=f"tu_choi: {e}")
            return f"Câu tìm kiếm bị từ chối: {e}"
        if self._web_blocked:                  # đã bị chặn trong lượt này: gửi thêm chỉ kéo dài thời gian bị khóa
            self.web.audit.write(self.user, "tim", q, "bo_qua")
            return BLOCKED_REPLY
        wants_deep = str(muc_do or "").strip().lower() in ("ky", "kỹ", "deep", "advanced")
        demoted = wants_deep and not self.deep_allowed
        if demoted:                            # câu ngoài lĩnh vực công ty, người hỏi không bảo tìm kỹ: tìm thường
            wants_deep = False
        if wants_deep:
            self.deep_mode = True
        with self._lock:
            self._searches += 1
        if self.web.reader is not None and self._over("tim") == "cung":
            self._trace(kind="tim", query=q, status="vuot_ngan_sach")
            return "Đã tìm quá nhiều lần cho câu hỏi này. Không tìm thêm: hãy trả lời bằng thông tin đã có, nói rõ phần còn thiếu."
        deep, note = False, ""
        if demoted:
            note = "(Câu hỏi ngoài lĩnh vực công việc của công ty: chỉ tìm thường. Không gọi tìm kỹ cho câu này.)\n\n"
        if wants_deep and self.web.can_deep:
            with self._lock:
                deep = self._deep_used < self.web.deep_max
                self._deep_used += deep
            if not deep:
                note = f"(Đã dùng hết {self.web.deep_max} lần tìm kỹ của câu hỏi này; lần này tìm nhanh.)\n\n"
        try:
            hits = self.web.client.search(q, deep=True) if deep else self.web.client.search(q)
        except WebBlocked as e:
            logger.warning(f"Tìm web bị chặn: {e}")
            self.web.audit.write(self.user, "tim", q, "bi_chan")
            self._web_blocked = True
            self._trace(kind="tim", query=q, deep=deep, status=f"bi_chan: {e}")
            return BLOCKED_REPLY
        except WebUnavailable as e:
            logger.warning(f"Tìm web lỗi: {e}")
            self.web.audit.write(self.user, "tim", q, "loi")
            self._trace(kind="tim", query=q, deep=deep, status=f"loi: {e}")
            return "Không tra được web lúc này (máy tìm kiếm không phản hồi)."
        self.web.audit.write(self.user, "tim_ky" if deep else "tim", q, "ok", len(hits))
        if not hits:
            self._trace(kind="tim", query=q, deep=deep, status="0 kết quả", seconds=round(time.monotonic() - started, 1))
            return note + "Không có kết quả web nào" + (" trên các trang được phép." if self.web.reader is None else
                                                         ". Thử thuật ngữ khác, tiếng Anh, hoặc tìm kỹ.")
        rows = []
        for h in hits:
            src = self._web_source(h.title, h.url)
            mark = ""
            if on_domains(h.url, self.web.snippet_only) and not self.web.can_extract:
                mark = " (chỉ có đoạn trích – trang không cho đọc toàn văn)"
            date = f"\nNgày: {h.published}" if h.published else ""
            rows.append(f"[{src.label}] {h.title}{mark}\n{h.url}{date}\n{h.snippet}")
        self._trace(kind="tim", query=q, deep=deep, status="ok", seconds=round(time.monotonic() - started, 1),
                    hits=[(self._hits[h.url].label, h.title, h.url, h.published) for h in hits])
        tail = ""
        if self.web.reader is not None:
            # nhắc ngay chỗ con chính ra quyết định: gom các lần đọc vào MỘT lượt (chạy song song), đỡ nhiều lượt nối tiếp
            tail = ("\n\n(Nếu đoạn trích trên đã đủ thì trả lời luôn. Cần đọc thêm: chọn 2–3 trang tốt nhất và gọi web_fetch "
                    "cho TẤT CẢ trong CÙNG một lượt – chúng chạy song song.)")
            if self._over("tim"):
                tail += self._budget_note()
        return note + "\n\n".join(rows) + tail

    def _resolve(self, url: str) -> Tuple[str, Optional[WebSource]]:
        src = self._hits.get(url)
        if src is None:                                   # LLM hay thêm / bỏ "www.", đổi http↔https, thêm "/" cuối
            key = url_key(url)
            with self._lock:
                same = next((u for u in list(self._hits) + list(self._known) if url_key(u) == key), None)
            if same is not None:
                url = same
                src = self._hits.get(url)
        if src is None and url in self._known:            # liên kết trên trang đã đọc: được đọc, đánh số khi đọc
            src = self._web_source(self._known[url] or url, url)
        return url, src

    def web_fetch(self, url: str = "", find: str = "", page: Optional[int] = None, muc_dich: str = "",
                  nguyen_van: bool = False, day_du: bool = False) -> str:
        # cùng một trang được gọi 2 lần trong một lượt (chạy song song): chỉ đọc một lần
        key = (url_key(str(url).strip()), _page(page), _truthy(nguyen_van))
        with self._lock:
            busy = key in self._inflight
            self._inflight.add(key)
        if busy:
            return ("Trang này đang được đọc ở một lệnh khác trong cùng lượt; dùng kết quả của lệnh đó, không đọc lại.")
        try:
            return self._web_fetch(url, find, page, muc_dich, nguyen_van, day_du)
        finally:
            with self._lock:
                self._inflight.discard(key)

    def _web_fetch(self, url: str, find: str, page: Optional[int], muc_dich: str, nguyen_van: bool,
                   day_du: bool) -> str:
        started = time.monotonic()
        url, src = self._resolve(str(url).strip())
        if src is None:
            self.web.audit.write(self.user, "doc", url[:300], "tu_choi")
            self._trace(kind="doc", url=url, status="tu_choi: không có trong kết quả tìm")
            return ("Chỉ đọc được trang đã có trong kết quả web_search, hoặc liên kết / tệp đính kèm của trang đã đọc "
                    "(chép đúng địa chỉ).")
        raw = _truthy(nguyen_van)
        if url in self._full and not raw and not _page(page):
            # đã có toàn văn / bản ghi chép cả trang ở kết quả trước: đọc lại chỉ tốn thời gian
            self._trace(kind="doc", url=url, status="bo_qua: đã đọc đầy đủ trước đó")
            return (f"Trang [{src.label}] đã được đọc đầy đủ ở kết quả trước (toàn văn hoặc bản ghi chép cả trang). Dùng "
                    "thông tin đó; cần kiểm lại nguyên văn một điều khoản thì dùng nguyen_van=true kèm find.")
        with self._lock:
            self._reads[url] = self._reads.get(url, 0) + 1
            reads = self._reads[url]
            self._pages += 1
        opened = self.web.reader is not None
        if opened and reads > MAX_READS_PER_URL:
            self._trace(kind="doc", url=url, status="tu_choi: đã đọc đủ số lần")
            return (f"Đã đọc trang [{src.label}] {MAX_READS_PER_URL} lần trong câu hỏi này. Dùng thông tin đã có, hoặc đọc "
                    "nguồn khác.")
        if opened and self._over("doc") == "cung":
            self._trace(kind="doc", url=url, status="vuot_ngan_sach")
            return "Đã đọc quá nhiều trang cho câu hỏi này. Không đọc thêm: hãy trả lời bằng thông tin đã có."
        full = _truthy(day_du) or raw or bool(_page(page)) or reads > 1 or official_page(url, src.title)
        purpose = " ".join(x for x in (str(muc_dich or "").strip(), f"(từ khóa: {find})" if find else "") if x)
        # bậc 2: đoạn nguyên văn liên quan, do dịch vụ tìm kiếm chọn từ bản trang đã lưu (nhanh, không tải trang gốc)
        if opened and not full and self.web.can_highlight:
            out = self._highlights(src, url, purpose or src.title, started)
            if out is not None:
                return out
        # bậc 3: tải trang gốc (hạn 10 s) → trích nhờ dịch vụ nếu không tải được → con đọc đọc cả trang
        return self._read_full(src, url, purpose, find, page, raw, started)

    def _highlights(self, src: WebSource, url: str, purpose: str, started: float) -> Optional[str]:
        try:
            query = self.web.guard.check(purpose, max_words=80)
        except QueryRejected as e:              # mục đích đọc có thông tin nội bộ: không gửi ra dịch vụ, đọc cả trang
            self._trace(kind="doc", url=url, tier=2, purpose=purpose, status=f"bo_qua_bac_2: {e}")
            return None
        chars = HIGHLIGHT_CHARS_DEEP if self.deep_mode else HIGHLIGHT_CHARS
        try:
            doc = self.web.client.highlights(url, query, chars)
        except (QueryRejected, WebUnavailable) as e:
            self._trace(kind="doc", url=url, tier=2, purpose=purpose, status=f"bac_2_loi: {e}")
            return None
        if len(doc.text) < 400:                 # quá ít: không đủ để trả lời, đọc cả trang
            self._trace(kind="doc", url=url, tier=2, purpose=purpose, status=f"bac_2_qua_ngan ({len(doc.text)} ký tự)")
            return None
        with self._lock:
            self._raw_chars += len(doc.text)
        self.web.audit.write(self.user, "doc_doan", url, "ok")
        self._trace(kind="doc", url=url, label=src.label, tier=2, purpose=purpose, status="ok",
                    seconds=round(time.monotonic() - started, 1), chars=len(doc.text), input=doc.text)
        tail = self._budget_note() if self._over("doc") else ""
        return (f"[{src.label}] {src.title}\n{doc.url}\nĐOẠN LIÊN QUAN (nguyên văn trong trang, do máy tìm kiếm chọn theo "
                f"mục đích đọc; các đoạn cách nhau bằng …):\n{doc.text}\n(Thiếu bảng, số liệu, điều khoản, hoặc cần đọc "
                f"cả mạch → gọi lại web_fetch cùng địa chỉ với day_du=true.){tail}")

    def _read_full(self, src: WebSource, url: str, purpose: str, find: str, page: Optional[int], raw: bool,
                   started: float) -> str:
        doc, error = None, ""
        if on_domains(url, self.web.snippet_only):        # biết trước máy chủ mình không tải được: nhờ dịch vụ trích
            if not self.web.can_extract:
                return (f"Trang [{src.label}] không cho đọc toàn văn tự động; chỉ dùng đoạn trích trong kết quả tìm. Tìm "
                        "bản chính thức trên vanban.chinhphu.vn hoặc congbao.chinhphu.vn (web_search kèm số hiệu).")
        else:
            try:
                doc = self.web.client.fetch(url)
            except QueryRejected as e:
                self.web.audit.write(self.user, "doc", url, "tu_choi")
                self._trace(kind="doc", url=url, tier=3, status=f"tu_choi: {e}")
                return f"Không đọc trang [{src.label}]: {e}"
            except WebUnavailable as e:
                error = str(e)
        fetched = round(time.monotonic() - started, 1)
        # trang tải được nhưng gần như không có chữ (nội dung dựng bằng JavaScript) cũng nhờ dịch vụ trích
        thin = doc is not None and not doc.is_pdf and len(doc.text.strip()) < 300
        if (doc is None or thin) and self.web.can_extract:
            try:
                doc = self.web.client.extract(url)
                error = ""
            except (QueryRejected, WebUnavailable) as e:
                error = error or str(e)
        if doc is None:
            self.web.audit.write(self.user, "doc", url, "loi")
            self._trace(kind="doc", url=url, tier=3, purpose=purpose, status=f"loi: {error}",
                        seconds=round(time.monotonic() - started, 1))
            return f"Không đọc được trang [{src.label}]: {error or 'không rõ lỗi'}"
        self.web.audit.write(self.user, "doc", url, "ok")
        # tiêu đề từ kết quả tìm thường sạch hơn thẻ <title> (dính chữ menu); chỉ thay khi chưa có tiêu đề thật
        if doc.title and not doc.is_pdf and (self.web.reader is None or src.title == src.url):
            src.title = doc.title
        notes: List[str] = []
        if doc.is_pdf:
            text = self._pdf_text(doc, _page(page) or 1, notes)
        else:
            text = doc.text
            if doc.truncated:
                notes.append("Trang quá dài, phần cuối không được đọc.")
        with self._lock:
            for label, link in doc.links:
                if link not in self._hits:
                    self._known.setdefault(link, label)
        for name, link in doc.attachments:
            att = self._web_source(f"{src.title} – tệp {name}", link)
            notes.append(f"Tệp đính kèm [{att.label}] {name}: {link}")
        tail = "".join(f"\n({n})" for n in notes)
        short = False
        if self.web.reader is not None and not raw and len(text.strip()) <= FULL_RAW_MAX:
            with self._lock:                       # giữ chỗ trong trần chung (các lần đọc chạy song song)
                short = self._raw_chars + len(text.strip()) <= RAW_TOTAL_MAX
                if short:
                    self._raw_chars += len(text.strip())
        empty = ""
        if short and len(text.strip()) < EMPTY_PAGE_CHARS:
            # trang vỏ (mục lục, trang dựng bằng JavaScript): không phải một lần đọc thật, không tính vào ngân sách
            with self._lock:
                self._pages -= 1
            empty = ("\n(Trang gần như không có nội dung chữ – có thể là trang vỏ / dựng bằng JavaScript. Không tính vào "
                     "ngân sách; đọc nguồn khác có toàn văn.)")
        if short:
            # trang ngắn: đưa nguyên văn cả trang – nhanh hơn con đọc (4–6 s) và không có trích dẫn lệch
            self._full.add(url)
            self._trace(kind="doc", url=url, label=src.label, tier="3_ngan", purpose=purpose, status="ok",
                        via=doc.via or "tải trực tiếp", fetch_seconds=fetched,
                        seconds=round(time.monotonic() - started, 1), chars=len(text), input=text)
            budget = self._budget_note() if self._over("doc") else ""
            return (f"[{src.label}] {src.title}\n{doc.url}\nTOÀN VĂN TRANG (ngắn, đưa nguyên văn):\n{text.strip()}"
                    f"{tail}{empty}{budget}")
        if self.web.reader is None or raw:
            body, more = excerpt(text, str(find or ""), self.web.max_chars)
            if more:
                tail = f"\n({more})" + tail
            self._trace(kind="doc", url=url, label=src.label, tier="nguyen_van", purpose=purpose, status="ok",
                        via=doc.via or "tải trực tiếp", fetch_seconds=fetched,
                        seconds=round(time.monotonic() - started, 1), chars=len(body), input=body)
            return f"[{src.label}] {src.title}\n{doc.url}\n{body}{tail}"
        try:
            read = self.web.reader.read(text, purpose, src.title, doc.url, links=doc.links)
        except Exception as e:                     # con đọc lỗi: trả đoạn chữ gốc như cũ, không làm hỏng cả lượt agent
            logger.warning(f"Con đọc lỗi, trả đoạn chữ gốc: {type(e).__name__}")
            body, more = excerpt(text, str(find or ""), self.web.max_chars)
            return f"[{src.label}] {src.title}\n{doc.url}\n{body}" + (f"\n({more})" if more else "") + tail
        with self._lock:
            u = self.reader_usage
            u["pages"] += 1
            u["llm_calls"] += read.calls
            u["tokens_in"] += read.tokens_in
            u["tokens_out"] += read.tokens_out
            u["quotes"] += read.quotes
            u["unverified"] += read.unverified
        if not doc.is_pdf:            # PDF: lần sau có thể đọc trang khác (page)
            self._full.add(url)
        self._trace(kind="doc", url=url, label=src.label, tier=3, purpose=purpose, status="ok",
                    via=doc.via or "tải trực tiếp", fetch_seconds=fetched, seconds=round(time.monotonic() - started, 1),
                    chars=len(text), input=text, notes=read.notes, reader_seconds=read.seconds,
                    reader_tokens=(read.tokens_in, read.tokens_out), unverified=read.unverified)
        via = f" (nội dung do {doc.via} trích)" if doc.via else ""
        budget = self._budget_note() if self._over("doc") else ""
        return f"[{src.label}] {src.title}{via}\n{doc.url}\nBẢN GHI CHÉP CỦA TRỢ LÝ ĐỌC:\n{read.notes}{tail}{budget}"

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
        with self._lock:                        # web_search / web_fetch có thể chạy song song trong một lượt
            src = self._hits.get(url)
            if src is None:
                src = WebSource(len(self.web_sources) + 1, title or url, url)
                self._hits[url] = src
                self.web_sources.append(src)
            return src


_PARAMS = {"search_internal": {"query"}, "read_document": {"document", "page_from", "page_to"},
           "web_search": {"query", "muc_do"}, "web_fetch": {"url", "find", "page", "muc_dich", "nguyen_van", "day_du"},
           "tao_file": {"loai", "tieu_de", "noi_dung", "ten_file"}}
def url_key(url: str) -> str:
    """Khóa so khớp địa chỉ: bỏ giao thức, "www.", dấu "/" cuối, chữ hoa ở tên miền. Chỉ để nhận ra CÙNG một trang."""
    from urllib.parse import unquote, urlsplit
    try:
        p = urlsplit(url.strip())
    except ValueError:
        return url
    host = (p.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    path = unquote(p.path).replace(" ", "%20")          # "a b.pdf" và "a%20b.pdf" là một trang
    return f"{host}{path.rstrip('/')}{'?' + p.query if p.query else ''}"



class _SlowWatch:
    """Lệnh kho chạy quá `after` giây: ghi ngăn xếp của luồng đang chạy vào log (chẩn đoán lệnh bị kẹt), mỗi `after` giây."""

    def __init__(self, label: str, after: float = 5.0):
        self.label, self.after = label, after
        self._done = threading.Event()

    def __enter__(self):
        import sys
        import traceback
        ident, started = threading.get_ident(), time.monotonic()

        def watch():
            while not self._done.wait(self.after):
                frames = sys._current_frames()
                names = {t.ident: t.name for t in threading.enumerate()}
                stack = "".join(f"--- luồng {names.get(i, i)}\n" + "".join(traceback.format_stack(fr)[-8:])
                                for i, fr in frames.items() if i == ident or str(names.get(i, "")).startswith("search"))
                logger.warning(f"Lệnh kho chậm ({time.monotonic() - started:.0f} s): {self.label}\n{stack}")
        threading.Thread(target=watch, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        return False

MAX_READS_PER_URL = 2        # mỗi trang: một lần đọc + một lần đọc lại (thường là đọc đầy đủ sau đoạn trích)
BUDGET_NORMAL = (4, 4)       # ngân sách MỀM câu thường: (số lần tìm, số lần đọc trang); quá gấp đôi mới chặn hẳn
BUDGET_DEEP = (10, 12)       # câu "tìm kỹ" / nghiên cứu
HIGHLIGHT_CHARS = 7000       # bậc 2: số ký tự đoạn liên quan lấy mỗi trang
HIGHLIGHT_CHARS_DEEP = 15000
FULL_RAW_MAX = 14000         # đọc đầy đủ trang ngắn hơn mức này: đưa nguyên văn, không qua con đọc (trang điều luật 7–12 nghìn ký tự)
EMPTY_PAGE_CHARS = 1000      # trang đọc được ít chữ hơn mức này: coi là trang vỏ, không tính vào ngân sách đọc
RAW_TOTAL_MAX = 25000        # trần chữ thô (bậc 2 + trang ngắn) đưa thẳng cho con chính trong một câu hỏi; hết trần thì
                             # trang ngắn cũng qua con đọc, để context con chính không phình khi đọc nhiều trang
# cổng văn bản pháp luật chính thức: cần đúng từng điều khoản → đọc đầy đủ (bậc 3) ngay
OFFICIAL_LEGAL = ("chinhphu.vn", "vbpl.vn", "thuvienphapluat.vn", "quochoi.vn", "congbao.chinhphu.vn", "moj.gov.vn")


def official_page(url: str, title: str = "") -> bool:
    return on_domains(url, OFFICIAL_LEGAL)


def _truthy(value) -> bool:
    return value is True or str(value).strip().lower() in ("true", "1", "co", "có", "yes")
PARALLEL_TOOLS = {"web_search", "web_fetch"}     # chỉ gọi mạng ra ngoài, không đụng SQLite → chạy song song an toàn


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
