"""
Hanoi Metro AI Agent - Document Assistant.
Các chức năng trên kho tài liệu nội bộ:
- ask: hỏi đáp có trích dẫn [n] → file gốc, trang; câu hỏi liệt kê trả danh sách đầy đủ từ kho văn bản.
- summarize: tóm tắt một văn bản (theo số hiệu / doc_id / tên), văn bản dài tóm tắt map-reduce theo từng phần.
- draft_report: soạn dự thảo báo cáo / tờ trình / công văn / bản tổng hợp từ tài liệu liên quan, khối thể thức
  theo Nghị định 30, chỗ thiếu thông tin đánh dấu [cần bổ sung].
Danh sách nguồn do mã chương trình ghép từ số [n] mà LLM trích, nên luôn trỏ đúng file và trang.
"""

import logging
import re
from dataclasses import dataclass, field, replace
from datetime import date
from itertools import zip_longest
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from src.agent import prompts
from src.agent.draft import DRAFT_NOTE, DraftForm
from src.agent.intent import adds_content
from src.agent.llm import ChatModel
from src.agent.planner import QueryPlan, QueryPlanner
from src.agent.revise import ADDED_TITLE, ParsedDraft
from src.agent.templates import find_templates, mask_numbers, skeleton
from src.agent.tools import WebTools
from src.agent.totals import is_total_question, plan_total
from src.config import AgentConfig
from src.indexing.enrich import document_warnings
from src.indexing.models import Chunk, DocRecord
from src.retrieval.engine import Evidence, SearchEngine, SearchResult
from src.retrieval.recency import old_source_notes
from src.retrieval.scope import ScopeRouter
from src.store.base import DocumentStore, Filters, access_allows
from src.text.codes import extract_codes, normalize_code
from src.text.normalize import approx_tokens, content_terms

logger = logging.getLogger("hanoi_metro.assistant")


@dataclass
class Source:
    n: int
    citation: str
    doc_id: str
    chunk_id: str
    source_file: str
    pages: str
    body: str = field(default="", repr=False)
    anchor: str = ""            # trang của đoạn liên quan nhất: liên kết mở tài liệu gốc nhảy tới đây


@dataclass
class Answer:
    text: str                                   # Markdown hoàn chỉnh (nội dung + nguồn)
    sources: List[Source] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    document: Optional[DocRecord] = None


class DocumentNotFound(LookupError):
    pass


# quan hệ đi vào ghi trong dự thảo / tờ trình / góp ý: mới là đề xuất, chưa có hiệu lực
_PROPOSAL_LABELS = {"bị thay thế bởi": "được đề xuất thay thế trong (dự thảo / góp ý)",
                    "được sửa đổi, bổ sung bởi": "được đề xuất sửa đổi trong (dự thảo / góp ý)",
                    "bị bãi bỏ bởi": "được đề xuất bãi bỏ trong (dự thảo / góp ý)"}


def _fmt_date(iso: str) -> str:
    return "/".join(reversed(iso.split("-"))) if iso else ""


def format_pages(pages: Sequence[int]) -> str:
    """{2, 3, 5} → "2–3, 5"."""
    out: List[str] = []
    nums = sorted(set(pages))
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}" if i == j else f"{nums[i]}–{nums[j]}")
        i = j + 1
    return ", ".join(out)


def doc_facts(doc: DocRecord) -> str:
    """Thông tin văn bản lấy từ chỉ mục (người ký nằm cuối văn bản, đoạn tìm được thường là trang 1): gắn một lần cho mỗi
    văn bản để câu "ai ký", "cơ quan nào ban hành" trả lời được mà không cần đoạn chứa chữ ký."""
    rows = [("Cơ quan ban hành", " – ".join(dict.fromkeys(x for x in (doc.co_quan, doc.don_vi) if x))),
            ("Người ký", doc.nguoi_ky), ("Trích yếu", " ".join((doc.trich_yeu or "").split())[:300])]
    return "".join(f"\n{k}: {v}" for k, v in rows if v)


def build_context(evidence: Sequence[Evidence], budget_tokens: int, start: int = 1) -> Tuple[str, List[Source]]:
    """
    Đánh số [n] theo VĂN BẢN: nhiều đoạn của cùng một văn bản (vd. mục 4, 5, 6 của một quyết định) dùng chung một số,
    nguồn gộp các trang, nên danh sách nguồn không lặp một văn bản nhiều lần. Ưu tiên mục cha, không lặp mục cha.
    start: số đầu tiên (sửa dự thảo: tài liệu bổ sung đánh số tiếp sau trích dẫn đã có).
    """
    parts: List[str] = []
    sources: List[Source] = []
    by_doc: Dict[str, Tuple[Source, set]] = {}
    used_parents = set()
    described: set = set()
    used = 0
    for ev in evidence:
        if ev.parent and ev.parent.parent_id not in used_parents and approx_tokens(ev.parent.text) <= budget_tokens // 2:
            body = ev.parent.text
            used_parents.add(ev.parent.parent_id)
        elif ev.parent and ev.parent.parent_id in used_parents:
            continue
        else:
            body = ev.chunk.text
        cost = approx_tokens(body)
        if used + cost > budget_tokens:
            if parts:
                break
            body = " ".join(body.split()[: int(budget_tokens / 1.3)])
        span = range(ev.chunk.page_from, ev.chunk.page_to + 1)
        if ev.doc.doc_id in by_doc:
            src, pages = by_doc[ev.doc.doc_id]
            pages.update(span)
            src.pages = format_pages(pages)
            src.citation = ev.citation.rsplit(", trang ", 1)[0] + f", trang {src.pages}"
            src.body += "\n\n" + body
        else:
            src = Source(len(sources) + start, ev.citation, ev.doc.doc_id, ev.chunk.chunk_id, ev.doc.source_file, ev.pages, body,
                         anchor=ev.pages)
            by_doc[ev.doc.doc_id] = (src, set(span))
            sources.append(src)
        facts = "" if ev.doc.doc_id in described else doc_facts(ev.doc)
        described.add(ev.doc.doc_id)
        parts.append(f"[{src.n}] {ev.citation}\nBan hành: {_fmt_date(ev.doc.ngay_ban_hanh or '') or 'không rõ ngày'}"
                     f"{facts}\n{ev.chunk.context}\n{body}")
        used += cost
    return "\n\n---\n\n".join(parts), sources


def cited_sources(body: str, sources: List[Source]) -> List[Source]:
    """
    Nguồn được LLM trích [n]. Mô hình nhỏ hay quên ghi [n]: khi đó giữ các nguồn có từ/mã trùng với câu trả lời
    (ít nhất một nửa mức trùng cao nhất). Không trích và không trùng gì (câu chào, "không có thông tin"…) → không liệt kê
    nguồn nào: liệt kê đoạn không dùng tới khiến người đọc tưởng câu trả lời dựa trên chúng.
    """
    cited = {int(x) for x in re.findall(r"\[(\d+)\]", body)}
    if cited:
        return [s for s in sources if s.n in cited]
    if _RX_NO_INFO.search(body):
        return []
    answer_terms = _distinctive_terms(body)
    overlap = [(len(answer_terms & _distinctive_terms(s.body)), s) for s in sources]
    best = max((n for n, _ in overlap), default=0)
    return [s for n, s in overlap if n >= _MIN_OVERLAP and n >= best / 2]


_RX_NO_INFO = re.compile(r"(?i)\b(?:không|chưa) (?:có|tìm thấy|đề cập)(?: \w+){0,3} thông tin\b|\bkhông tìm thấy\b|"
                         r"\bkhông đề cập\b")
_GENERIC_PAIRS = {"tài liệu", "liệu nội", "nội bộ", "thông tin", "văn bản", "hôm nay", "tra cứu", "trợ lý", "cung cấp"}
_MIN_OVERLAP = 2


def _distinctive_terms(text: str) -> set:
    """Cụm 2 âm tiết liền nhau + mã/số hiệu: một âm tiết lẻ ("tài", "nội", "nay") văn bản nào cũng có, không đủ để
    coi câu trả lời là dựa trên nguồn."""
    words = content_terms(text)
    pairs = {f"{a} {b}" for a, b in zip(words, words[1:])} - _GENERIC_PAIRS
    return pairs | set(extract_codes(text))


_RX_FACT = re.compile(r"\d{1,5}(?:[/.,:-]\d+)+|(?<![\d\[])\d{2,}(?![\d\]])|\b[A-ZĐ]{1,6}\d[A-Z0-9-]{2,}\b")


_RX_DATE = re.compile(r"(?<!\d)(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?!\d)")
_RX_DATE_WORDS = re.compile(r"(?i)ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})")


def _date_keys(text: str) -> set:
    """'01/07/2018', '1-7-2018', '01.07.2018', 'ngày 01 tháng 7 năm 2018' → cùng khóa (1, 7, 2018)."""
    found = _RX_DATE.findall(text) + _RX_DATE_WORDS.findall(text)
    return {(int(d), int(m), int(y)) for d, m, y in found}


_MONTHS_EN = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
              "november", "december"]
_RX_MONTH_YEAR = re.compile(r"^(\d{1,2})/(\d{4})$")


def _fact_variants(fact: str) -> List[str]:
    """Cách viết khác của cùng một giá trị, để nguồn tiếng nước ngoài không bị báo nhầm là 'không thấy':
    1,9 ↔ 1.9; 75.000 ↔ 75,000 / 75000; 12/2024 ↔ December 2024 / Dec 2024 / 2024-12 / 2024年12月."""
    out = [fact.translate(str.maketrans(",.", ".,"))]
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", fact):
        out.append(re.sub(r"[.,]", "", fact))
    d = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", fact)
    if d and 1 <= int(d.group(2)) <= 12:
        dd, mo, yr = int(d.group(1)), int(d.group(2)), d.group(3)
        name = _MONTHS_EN[mo - 1]
        out += [f"{yr}年{mo}月{dd}日", f"{yr}년 {mo}월 {dd}일", f"{yr}-{mo:02d}-{dd:02d}", f"{name} {dd}, {yr}",
                f"{dd} {name} {yr}", f"{name[:3]} {dd}, {yr}", f"{dd} {name[:3]} {yr}", f"{mo}月{dd}日"]
    m = _RX_MONTH_YEAR.match(fact)
    if m and 1 <= int(m.group(1)) <= 12:
        mo, yr = int(m.group(1)), m.group(2)
        name = _MONTHS_EN[mo - 1]
        out += [f"{name} {yr}", f"{name[:3]} {yr}", f"{name[:3]}. {yr}", f"{yr}-{mo:02d}", f"{yr}年{mo}月",
                f"{yr}년 {mo}월", f"{mo:02d}/{yr}", f"{mo}.{yr}"]
    return out


def unsupported_facts(body: str, context: str) -> List[str]:
    """Số liệu, ngày tháng, mã trong câu trả lời mà không có trong tài liệu nguồn: dấu hiệu LLM bịa, cần người kiểm tra.
    Ngày so theo giá trị, không theo cách viết: nguồn ghi '01-07-2018' mà câu trả lời viết '01/07/2018' là khớp; số và
    tháng/năm cũng vậy (_fact_variants)."""
    text = re.sub(r"\[\d+\]", " ", body)
    compact = context.replace(" ", "")
    lowered = compact.lower()
    dates = _date_keys(context)
    facts = dict.fromkeys(m.group(0).rstrip(".,") for m in _RX_FACT.finditer(text))
    return [f for f in facts if f not in context and f.replace(" ", "") not in compact
            and not (_date_keys(f) and _date_keys(f) <= dates)
            and not any(v.replace(" ", "").lower() in lowered for v in _fact_variants(f))]


# (doc_id, source_file, pages) → URL mở file gốc tại trang được trích; None = trích dẫn dạng chữ
Linker = Callable[[str, str, str], Optional[str]]

_RX_MD_SPECIAL = re.compile(r"([\\\[\]*_`])")


def cite_text(s: Source, linker: Optional[Linker] = None) -> str:
    url = linker(s.doc_id, s.source_file, s.anchor or s.pages) if linker else None
    if not url:
        return s.citation
    label = _RX_MD_SPECIAL.sub(r"\\\1", s.citation)
    return f"[{label}]({url})"


def sources_block(sources: List[Source], title: str = "Nguồn", linker: Optional[Linker] = None) -> str:
    if not sources:
        return ""
    return f"**{title}:**\n" + "\n".join(f"- [{s.n}] {cite_text(s, linker)}" for s in sources)


def render_sources(body: str, sources: List[Source], title: str = "Nguồn",
                   linker: Optional[Linker] = None) -> Tuple[str, List[Source]]:
    chosen = cited_sources(body, sources)
    block = sources_block(chosen, title, linker)
    return (f"{body}\n\n{block}" if block else body), chosen


NO_LISTING = ("Không lập được danh sách: không văn bản nào khớp đủ các điều kiện trên. Kho vẫn có thể có văn bản liên quan "
              "nhưng dùng tên gọi khác; bạn thử bỏ bớt điều kiện hoặc hỏi bằng từ khóa khác.")


def format_listing(docs: List[DocRecord], total: int, linker: Optional[Linker] = None, near: Sequence[DocRecord] = (),
                   topic: str = "") -> str:
    """Bảng liệt kê văn bản. linker: cột File thành liên kết mở tài liệu gốc (MCP truyền vào; gateway để None).
    near: văn bản chỉ nhắc chủ đề trong nội dung – bảng riêng, để số đếm không lẫn hai mức chắc chắn."""
    if not docs:
        return NO_LISTING
    if near:
        return (f"**{total} văn bản khớp ở số hiệu, trích yếu hoặc tên file**\n\n{format_listing(docs, total, linker)}\n\n"
                f"**Thêm {len(near)} văn bản nhắc “{topic}” trong nội dung** (nên mở ra xem có đúng ý bạn không)\n\n"
                f"{format_listing(list(near), len(near), linker)}")
    rows = ["| STT | Số hiệu | Ngày | Loại | Trích yếu | File |", "|---|---|---|---|---|---|"]
    for i, d in enumerate(docs, start=1):
        subject = (d.trich_yeu or d.title).replace("|", "/")
        url = linker(d.doc_id, d.source_file, "1") if linker else None
        name = d.source_file.replace("|", "/")
        file_cell = "[" + _RX_MD_SPECIAL.sub(r"\\\1", name) + f"]({url})" if url else name
        rows.append(f"| {i} | {d.so_hieu or '—'} | {_fmt_date(d.ngay_ban_hanh) or '—'} | {d.loai_vb or '—'} | {subject} | {file_cell} |")
    more = f"\n\n*Hiển thị {len(docs)}/{total} văn bản.*" if total > len(docs) else f"\n\n*Tổng cộng {total} văn bản.*"
    return "\n".join(rows) + more



class DocumentAssistant:
    def __init__(self, engine: SearchEngine, store: DocumentStore, llm: ChatModel, config: AgentConfig,
                 outbound_guard: Optional[Callable[[Sequence[str]], None]] = None, linker: Optional[Linker] = None,
                 scope: Optional[ScopeRouter] = None, planner: Optional[QueryPlanner] = None,
                 web: Optional["WebTools"] = None):
        self.engine = engine
        # công cụ tìm web cho vòng lặp agent (WEB_SEARCH_URL, src/agent/web.py); None = agent chỉ dùng kho nội bộ
        self.web = web
        # LLM phân tích câu hỏi trước khi tìm (QUERY_PLANNER): tách câu gộp nhiều ý, viết lại câu nối tiếp; None = như cũ
        self.planner = planner
        # nhận ra câu hỏi ngoài phạm vi kho (thời tiết, kiến thức chung…) → từ chối lịch sự, không tìm, không gọi LLM
        self.scope = scope
        self.store = store
        self.llm = llm
        self.cfg = config
        # gọi trước mỗi lần gửi nội dung tài liệu tới LLM bên ngoài; ném lỗi nếu có tài liệu bị chặn
        self.outbound_guard = outbound_guard
        # tạo liên kết mở tài liệu gốc trong danh sách nguồn (gateway gắn vào; CLI/MCP để None = dạng chữ)
        self.linker = linker

    # ------------------------------------------------------------------ tra cứu
    def search(self, query: str, filters: Optional[Filters] = None, k: Optional[int] = None) -> SearchResult:
        return self.engine.search(query, filters, k)

    def resolve_document(self, ref: str, filters: Optional[Filters] = None) -> Tuple[DocRecord, List[str]]:
        """Tìm văn bản theo doc_id, số hiệu (khớp chính xác rồi gần đúng) hoặc mô tả tự nhiên."""
        ref = ref.strip()
        notes: List[str] = []
        f = filters or Filters()
        if re.fullmatch(r"[0-9a-fA-F]{32}", ref):
            doc = self.store.get_document(ref.lower())
            if doc and self._allowed(doc, f):
                return doc, notes
            raise DocumentNotFound(f"Không có văn bản doc_id={ref}")
        for code in dict.fromkeys(extract_codes(ref) + extract_codes(ref.upper())):
            docs = [d for d in self.store.find_documents_by_code(code) if self._allowed(d, f)]
            if docs:
                if docs[0].so_hieu.upper() != code:
                    notes.append(f"Không có số hiệu {code}; dùng văn bản gần nhất {docs[0].so_hieu}.")
                return docs[0], notes
        res = self.engine.search(ref, f, k=3)
        if not res.evidence:
            raise DocumentNotFound(f"Không tìm thấy văn bản khớp '{ref}'")
        doc = res.evidence[0].doc
        notes.append(f"Đã chọn văn bản khớp nhất với mô tả: {doc.so_hieu or doc.source_file}.")
        return doc, notes

    def _complete(self, system: str, user: str) -> str:
        return self.llm.complete(system, user, temperature=self.cfg.temperature)

    @staticmethod
    def _flag_unsupported(body: str, context: str, notes: List[str]) -> None:
        facts = unsupported_facts(body, context)
        if facts:
            notes.append("Cần kiểm tra – số liệu/mã không thấy trong tài liệu nguồn: " + ", ".join(facts[:10]))

    def _allowed(self, doc: DocRecord, f: Filters) -> bool:
        if doc.muc_mat > f.max_muc_mat or (f.don_vi and doc.don_vi not in f.don_vi):
            return False
        if f.access is None:
            return True
        return access_allows(f.access, doc.doc_id, self.store.access_labels([doc.doc_id]).get(doc.doc_id, []))

    def describe(self, doc: DocRecord) -> str:
        rows = [
            ("Số hiệu", doc.so_hieu), ("Loại", doc.loai_vb), ("Ngày", _fmt_date(doc.ngay_ban_hanh)),
            ("Cơ quan / đơn vị", " – ".join(dict.fromkeys(x for x in (doc.co_quan, doc.don_vi) if x))),
            ("Trích yếu", doc.trich_yeu), ("Kính gửi", "; ".join(doc.kinh_gui)), ("Người ký", doc.nguoi_ky),
            ("Số trang", str(doc.total_pages)), ("File", doc.source_file), ("Văn bản được dẫn chiếu", ", ".join(doc.cites)),
            ("doc_id", doc.doc_id),
        ]
        return "\n".join(f"- **{k}:** {v}" for k, v in rows if v)

    def read_document(self, ref: str, page_from: Optional[int] = None, page_to: Optional[int] = None,
                      filters: Optional[Filters] = None, max_tokens: int = 8000) -> Answer:
        doc, notes = self.resolve_document(ref, filters)
        parts, used = [], 0
        for ch in self.store.get_document_chunks(doc.doc_id):
            if (page_from and ch.page_to < page_from) or (page_to and ch.page_from > page_to):
                continue
            if used + ch.tokens > max_tokens:
                notes.append(f"Nội dung bị cắt ở trang {ch.page_from} (giới hạn {max_tokens} token); đọc tiếp bằng tham số trang.")
                break
            crumb = f"*{ch.breadcrumb}* (trang {ch.page_from})\n" if ch.breadcrumb else f"(trang {ch.page_from})\n"
            parts.append(crumb + ch.text)
            used += ch.tokens
        text = f"### {doc.so_hieu or doc.title}\n{self.describe(doc)}\n\n" + "\n\n".join(parts)
        return Answer(text, notes=notes, document=doc)

    def list_documents(self, query: str = "", filters: Optional[Filters] = None, limit: int = 50) -> Answer:
        q = self.engine.parse(query) if query else self.engine.parse("tất cả")
        found = self.engine.listing_full(q, filters, limit=limit)
        docs, total, notes = found.docs, found.total, found.notes
        return Answer("\n\n".join([format_listing(docs, total, near=found.near, topic=found.topic), *(f"> {n}" for n in notes)]), notes=notes)

    # ------------------------------------------------------------------ nhiệm vụ được giao (src/agent/tasks.py)
    def task_query(self, question: str, follow_up: str = ""):
        """Câu hỏi "nhiệm vụ được giao cho <phòng> <tháng/năm>" → TaskQuery; loại câu khác hoặc kho không hỗ trợ → None.
        follow_up: lượt nối tiếp ngắn đã được ghép vào cuối `question` ("còn Văn phòng thì sao?"). Phòng nêu trong đó
        THAY phòng của câu trước, không cộng thêm; không nêu phòng thì giữ phòng cũ."""
        if not hasattr(self.store, "tasks_query"):
            return None
        from src.agent.tasks import parse_task_question, unit_resolver
        resolve = unit_resolver(getattr(self.engine, "entity_map", None))
        q = parse_task_question(question, resolve)
        if q is not None and follow_up:
            units = list(dict.fromkeys(resolve(follow_up)))
            if units:
                q.units = units
        return q

    def plan_tasks(self, q, filters: Optional[Filters] = None, limit: int = 60) -> "Plan":
        """Liệt kê nhiệm vụ từ bảng doc_tasks theo phòng + thời gian (có lọc quyền), không gọi LLM."""
        from src.agent.tasks import format_tasks
        han_from, han_to = q.due_range
        tasks, total = self.store.tasks_query(filters or Filters(), [code for code, _ in q.units], q.period, limit=limit,
                                              han_from=han_from, han_to=han_to)
        docs = self.store.get_documents(list(dict.fromkeys(t.doc_id for t in tasks)))
        sources: Dict[str, Source] = {}

        def cite(doc_id: str, page: Optional[int]) -> int:
            if doc_id not in sources:
                d = docs[doc_id]
                pages = str(page or 1)
                sources[doc_id] = Source(len(sources) + 1, f"{d.so_hieu + ' – ' if d.so_hieu else ''}{d.source_file}, "
                                         f"trang {pages}", doc_id, "", d.source_file, pages)
            return sources[doc_id].n

        text = format_tasks(q, [t for t in tasks if t.doc_id in docs], total, docs, cite)
        notes = ["Đơn vị được giao do AI trích từ nội dung văn bản, chưa được cán bộ duyệt; mở văn bản gốc để kiểm tra."]
        if q.due or any(t.han for t in tasks):
            notes.append("Tình trạng hạn tính theo ngày hạn ghi trong văn bản so với hôm nay; hệ thống không biết việc đã "
                         "hoàn thành hay chưa (thông tin đó nằm ở sổ văn thư / phần mềm quản lý văn bản).")
        if q.year_assumed:
            notes.append(f"Câu hỏi không nêu năm nên hiểu là tháng {q.month}/{q.year}; ghi rõ năm nếu cần năm khác.")
        if not q.units:
            notes.append("Câu hỏi không nêu phòng/đơn vị cụ thể nên liệt kê nhiệm vụ của mọi đơn vị.")
        if sources:
            text += "\n\n" + sources_block(list(sources.values()), linker=self.linker)
        text += "\n\n" + "\n".join(f"> {n}" for n in notes)
        return Plan(direct=text, extra_doc_ids=list(sources))

    # ------------------------------------------------------------------ quan hệ văn bản (src/agent/relations.py)
    def relation_query(self, question: str, follow_up: str = ""):
        """follow_up: lượt nối tiếp ngắn đã ghép vào cuối `question`. Số hiệu lấy từ câu trước; loại quan hệ và chiều
        lấy từ riêng lượt nối tiếp nếu nó tự nêu ("còn văn bản nào thay thế nó?"), không cộng dồn với câu trước."""
        if not (hasattr(self.store, "doc_relations") and hasattr(self.store, "relations_to")):
            return None
        from src.agent.relations import guidance_query, parse_relation_question, with_code
        q = parse_relation_question(question)
        if q is not None and follow_up:
            q = parse_relation_question(with_code(follow_up, q.code)) or guidance_query(q.code, follow_up) or q
        return q

    def plan_relations(self, q, filters: Optional[Filters] = None) -> "Plan":
        """Bảng quan hệ của văn bản có số hiệu q.code (đi ra / đi vào), lọc quyền xem, không gọi LLM."""
        from src.agent.relations import relation_label, same_code
        f = filters or Filters()
        found = [d for d in self.store.find_documents_by_code(q.code) if same_code(d.so_hieu, q.code)]
        mine = [d for d in found if self._allowed(d, f)]
        wanted = lambda r: not q.kinds or r.loai in q.kinds          # noqa: E731
        rows = []                                                    # (nhãn, số hiệu đích, doc_id đích hoặc "", trang)
        if q.direction in ("out", "both"):
            for r in self.store.doc_relations([d.doc_id for d in mine]):
                if wanted(r):
                    rows.append((relation_label(r.loai, "out"), r.so_hieu_dich, r.doc_id_dich, r.trang, r.doc_id))
        if q.direction in ("in", "both"):
            # văn bản khác ghi quan hệ tới X (kể cả khi X chưa có trong kho / người hỏi không xem được X)
            incoming = []
            for d in mine or [None]:
                incoming += self.store.relations_to(d.doc_id if d else "", d.so_hieu if d else q.code)
            for r in incoming:
                if wanted(r):
                    rows.append((relation_label(r.loai, "in"), "", r.doc_id, r.trang, r.doc_id))
        other_ids = list(dict.fromkeys(doc_id for _, _, doc_id, _, _ in rows if doc_id))
        others = {i: d for i, d in self.store.get_documents(other_ids).items() if self._allowed(d, f)}

        sources: Dict[str, Source] = {}

        def cite(doc: DocRecord, page: Optional[int]) -> str:
            if doc.doc_id not in sources:
                p = str(page or 1)
                sources[doc.doc_id] = Source(len(sources) + 1, f"{doc.so_hieu + ' – ' if doc.so_hieu else ''}{doc.source_file}, "
                                             f"trang {p}", doc.doc_id, "", doc.source_file, p)
            return f"[{sources[doc.doc_id].n}]"

        head = mine[0] if mine else None
        title = (f"**Quan hệ của văn bản {head.so_hieu}** – {(head.trich_yeu or head.title)[:160]}"
                 f"{' (' + _fmt_date(head.ngay_ban_hanh) + ')' if head.ngay_ban_hanh else ''} {cite(head, 1)}"
                 if head else f"**Quan hệ của văn bản {q.code}** (văn bản này không có trong phần kho bạn được xem)")
        table, seen = ["| Quan hệ | Văn bản | Ngày | Nội dung |", "|---|---|---|---|"], set()
        from src.agent.relations import is_proposal
        for label, so_hieu, doc_id, page, src in rows:
            doc = others.get(doc_id)
            incoming = not so_hieu
            if incoming and doc is None:
                continue                                  # văn bản nguồn người hỏi không được xem: không lộ
            if incoming and doc is not None and is_proposal(doc) and label in _PROPOSAL_LABELS:
                label = _PROPOSAL_LABELS[label]           # dự thảo / tờ trình / góp ý chỉ ĐỀ XUẤT thay thế, chưa thay thế
            key = (label, doc_id or normalize_code(so_hieu))
            if key in seen:
                continue
            seen.add(key)
            if doc is not None:
                name = f"{doc.so_hieu or doc.source_file} {cite(doc, page)}"
                table.append(f"| {label} | {name.replace('|', '/')} | {_fmt_date(doc.ngay_ban_hanh) or '—'} | "
                             f"{(doc.trich_yeu or doc.title).replace('|', '/')[:150]} |")
            else:
                where = "chưa có trong kho" if not doc_id else "—"
                table.append(f"| {label} | {so_hieu.replace('|', '/')} | — | ({where}) |")
        parts = [title]
        if head is not None and hasattr(self.store, "doc_fields"):
            st = self.store.doc_fields([head.doc_id], ["trang_thai_hieu_luc", "thay_the_boi"]).get(head.doc_id, {})
            status = st.get("trang_thai_hieu_luc")
            names = {"con_hieu_luc": "còn hiệu lực", "bi_thay_the": "đã bị thay thế", "bai_bo": "đã bị bãi bỏ"}
            if status and status.gia_tri in names:
                by = st.get("thay_the_boi")
                parts.append(f"Trạng thái hiệu lực: **{names[status.gia_tri]}**"
                             + (f" (bởi {by.gia_tri.replace(';', ', ')})" if by and by.gia_tri else "") + ".")
            elif q.status:
                parts.append("Trạng thái hiệu lực: **chưa xác định** – kho không có văn bản nào ghi thay thế/bãi bỏ "
                             "văn bản này; điều đó không chắc chắn là văn bản còn hiệu lực.")
        if len(table) > 2:
            parts.append("\n".join(table))
        else:
            want = ", ".join(relation_label(k, q.direction if q.direction != "both" else "out") for k in q.kinds) or "nào"
            parts.append(f"Không tìm thấy quan hệ ({want}) nào được ghi trong các văn bản bạn được xem.")
        if sources:
            parts.append(sources_block(list(sources.values()), linker=self.linker))
        if q.guidance:
            from src.agent.relations import GUIDANCE_NOTE
            parts.append(f"> {GUIDANCE_NOTE}")
        parts.append("> Quan hệ được trích tự động từ nội dung văn bản khi văn bản ghi rõ số hiệu (\"căn cứ…\", \"thay thế "
                     "Quyết định số…\"); văn bản ghi không theo mẫu có thể bị sót. Mở văn bản gốc để kiểm tra.")
        return Plan(direct="\n\n".join(parts), extra_doc_ids=list(sources))

    # ------------------------------------------------------------------ chạy kế hoạch sinh nội dung
    def run(self, plan: "Plan") -> Answer:
        """Sinh trọn câu trả lời (CLI, MCP)."""
        if plan.runner is not None:
            return Answer("".join(plan.runner()), notes=list(plan.notes))
        if not plan.system:
            return Answer(plan.direct, plan.sources, plan.notes, plan.document)
        self._check_outbound(plan.doc_ids)
        body = self._complete(plan.system, plan.user)
        return self._finish(plan, body)

    def run_stream(self, plan: "Plan") -> Iterator[str]:
        """Trả từng mảnh chữ (dịch vụ hỏi đáp 1 lượt cho LibreChat); cảnh báo kiểm tra số liệu ở cuối."""
        if plan.runner is not None:
            yield from plan.runner()
            if plan.notes:
                yield "\n\n" + "\n".join(f"> {n}" for n in plan.notes)
            return
        if not plan.system:
            yield plan.direct
            return
        self._check_outbound(plan.doc_ids)
        if plan.head:
            yield plan.head
        parts: List[str] = []
        for piece in self.llm.stream(plan.system, plan.user, temperature=self.cfg.temperature):
            parts.append(piece)
            yield piece
        body = "".join(parts)
        answer = self._finish(plan, body)
        tail = answer.text[len(plan.head) + len(body):]
        if tail:
            yield tail
        if answer.notes:
            yield "\n\n" + "\n".join(f"> {n}" for n in answer.notes)

    def _finish(self, plan: "Plan", body: str) -> Answer:
        notes = list(plan.notes)
        self._flag_unsupported(body, plan.context, notes)
        cited = cited_sources(body, plan.sources) if plan.sources else []
        used = [s.doc_id for s in cited + plan.fixed_sources] + ([plan.document.doc_id] if plan.document else [])
        notes += document_warnings(self.store, used, self.cfg.low_read_ratio)
        if plan.flag_old:
            notes += self._old_notes([s.doc_id for s in cited])
        tail = plan.tail(body, cited) if plan.tail else ""
        return Answer(f"{plan.head}{body}{tail}", cited, notes, plan.document)

    def _old_notes(self, doc_ids: Sequence[str]) -> List[str]:
        docs = self.store.get_documents(list(dict.fromkeys(doc_ids))) if doc_ids else {}
        return old_source_notes([docs[d] for d in dict.fromkeys(doc_ids) if d in docs], self.cfg.old_source_years)

    def _check_outbound(self, doc_ids: Sequence[str]) -> None:
        """Kiểm tra lại danh sách chặn tài liệu mật ngay trước khi nội dung rời máy chủ nội bộ."""
        if self.outbound_guard and getattr(self.llm, "external", False):
            self.outbound_guard(doc_ids)

    # ------------------------------------------------------------------ hỏi đáp
    def plan_ask(self, question: str, filters: Optional[Filters] = None, history: str = "",
                 search_query: Optional[str] = None, prior_docs: Sequence[str] = ()) -> "Plan":
        """prior_docs: văn bản câu trả lời trước đã trích – câu nối tiếp ("ở trang bao nhiêu") tìm trong đó trước."""
        follow_up = question if search_query and search_query != question else ""
        task_q = self.task_query(search_query or question, follow_up)
        if task_q is not None:
            return self.plan_tasks(task_q, filters)
        rel_q = self.relation_query(search_query or question, follow_up)
        if rel_q is not None:
            return self.plan_relations(rel_q, filters)
        if is_total_question(search_query or question):
            summed = plan_total(self, search_query or question, filters)
            if summed is not None:
                return summed
        # xét câu hiện tại, không xét câu đã ghép với câu trước: "thời tiết hôm nay thế nào" hỏi sau một câu tra cứu bị
        # ghép thành câu nội bộ. Câu nối tiếp ("ở trang bao nhiêu") đứng riêng thì vector không đủ nghĩa, câu sát ranh giới
        # thì điểm không đủ chắc: để LLM xét kèm lịch sử. LLM lỗi → câu nối tiếp cho qua, câu đơn theo vector.
        # Nhiệm vụ / quan hệ đã xét ở trên bằng quy tắc, không cần LLM. Lỗi phân tích → None → tìm nguyên câu như cũ.
        has_code = bool(extract_codes(question))
        ask_llm = self.planner is not None and bool(
            follow_up or (self.scope is not None and not has_code and self.scope.unsure(question)))
        planned = ask_llm or (self.planner is not None and not self.cfg.query_planner_auto)
        if self.scope is not None and not has_code and not ask_llm and not self.scope.inside(question):
            return Plan(direct=prompts.OUT_OF_SCOPE_REPLY)
        qp = self.planner.plan(question, history) if planned else None
        if self.scope is not None and not has_code and ask_llm:
            if not (qp.in_scope if qp is not None else bool(follow_up) or self.scope.inside(question)):
                return Plan(direct=prompts.OUT_OF_SCOPE_REPLY)
        if qp is not None:
            if not qp.in_scope and self.cfg.query_planner_scope and not has_code:
                return Plan(direct=prompts.OUT_OF_SCOPE_REPLY)
            if qp.split:
                return self._plan_parts(question, qp, filters, history)
            search_query = qp.queries[0]
        res = self.engine.search(search_query or question, filters)
        if follow_up and prior_docs:
            self._prior_first(res, search_query or question, filters, prior_docs)
        notes = [f"Nhánh tìm kiếm '{b}' đang lỗi; kết quả chỉ từ nhánh còn lại." for b in res.degraded]
        if qp is not None:
            notes[:0] = qp.notes
        if res.map_scope is not None and res.map_scope.doc_ids and not res.map_scope.too_broad:
            notes.append(f"Bản đồ thực thể: ưu tiên văn bản liên quan {res.map_scope.describe()}.")
        if res.listing:
            docs, total = res.listing
            # hỏi danh sách mà không có chữ "liệt kê": một văn bản khớp chưa phải danh sách, trả lời từ nội dung có ích hơn
            if total >= (1 if res.query.listing else 2) or (res.query.listing and not res.evidence):
                direct = format_listing(docs, total, near=res.listing_near, topic=res.listing_topic)
                return Plan(direct=direct, notes=notes + res.listing_notes)
            notes.append("Chưa lập được danh sách đầy đủ cho câu này. Câu trả lời dựa trên các đoạn khớp nhất tìm được nên có "
                         "thể còn thiếu văn bản.")
        if not res.evidence:
            return Plan(direct="Không tìm thấy tài liệu nội bộ nào liên quan đến câu hỏi.", notes=notes)
        context, sources = build_context(res.evidence, self.cfg.context_budget_tokens)
        asked = f"{question} (ý đầy đủ: {qp.queries[0]})" if qp is not None and follow_up else question
        user = prompts.ANSWER_USER.format(context=context, question=asked)
        if history:
            user = f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY (chỉ để hiểu câu hỏi, không phải nguồn):\n{history}\n\n{user}"
        return Plan(
            system=prompts.ANSWER_SYSTEM.format(org=self.cfg.organization, out_of_scope=prompts.OUT_OF_SCOPE_REPLY), user=user, context=context,
            sources=sources, notes=notes, tail=lambda body, cited: "\n\n" + sources_block(cited, linker=self.linker) if cited else "",
            flag_old=not res.query.timed,
        )

    def _prior_first(self, res: SearchResult, query: str, filters: Optional[Filters], prior_docs: Sequence[str]) -> None:
        """Xen kẽ đoạn của các văn bản vừa trích (đứng trước) với kết quả tìm toàn kho: "ở trang bao nhiêu" hỏi về chính văn
        bản đó, còn "có cái nào khác không" vẫn cần văn bản mới. prior_docs lấy từ lịch sử do máy khách gửi nên chỉ dùng để
        THU HẸP Filters của người hỏi: văn bản không được xem thì không tìm thấy."""
        f = filters or Filters()
        ids = [d for d in dict.fromkeys(prior_docs) if f.doc_ids is None or d in f.doc_ids]
        if not ids:
            return
        prior = self.engine.search(query, replace(f, doc_ids=ids)).evidence
        mixed = [ev for pair in zip_longest(prior, res.evidence) for ev in pair if ev is not None]
        seen: set = set()
        keep = max(len(prior), len(res.evidence))
        res.evidence = [ev for ev in mixed if not (ev.chunk.chunk_id in seen or seen.add(ev.chunk.chunk_id))][:keep]

    def _plan_parts(self, question: str, qp: QueryPlan, filters: Optional[Filters], history: str) -> "Plan":
        """Câu hỏi gộp nhiều ý: tìm RIÊNG từng ý (mỗi ý một lượt bản đồ thực thể + tìm lai, cùng Filters quyền của người
        hỏi), rồi xen kẽ kết quả theo thứ hạng để ý nào cũng có chỗ trong ngân sách ngữ cảnh. Tìm chung một lượt thì ý có
        tên thực thể ("ga Láng") chiếm gần hết chỗ và ý kia mất hẳn."""
        n = len(qp.queries)
        notes = list(qp.notes)
        results = [self.engine.search(q, filters) for q in qp.queries]
        for res in results:
            notes += [f"Nhánh tìm kiếm '{b}' đang lỗi; kết quả chỉ từ nhánh còn lại." for b in res.degraded]
        notes = list(dict.fromkeys(notes))
        for i, res in enumerate(results, start=1):
            if res.map_scope is not None and res.map_scope.doc_ids and not res.map_scope.too_broad:
                notes.append(f"Ý {i} – bản đồ thực thể: ưu tiên văn bản liên quan {res.map_scope.describe()}.")
        # mục cha lớn của một ý không được chiếm phần của ý khác: chỉ mở rộng mục cha vừa nửa phần ngân sách của mỗi ý
        share = self.cfg.context_budget_tokens // n
        merged, seen = [], set()
        for rank in range(max(len(r.evidence) for r in results)):
            for res in results:
                if rank < len(res.evidence) and res.evidence[rank].chunk.chunk_id not in seen:
                    ev = res.evidence[rank]
                    seen.add(ev.chunk.chunk_id)
                    if ev.parent is not None and approx_tokens(ev.parent.text) > share // 2:
                        ev.parent = None
                    merged.append(ev)
        if not merged:
            return Plan(direct="Không tìm thấy tài liệu nội bộ nào liên quan đến câu hỏi.", notes=notes)
        context, sources = build_context(merged, self.cfg.context_budget_tokens)
        parts = "\n".join(f"{i}. {q}" for i, q in enumerate(qp.queries, start=1))
        asked = (f"{question}\n\n(Câu hỏi gồm {n} ý:\n{parts}\nTrả lời lần lượt từng ý; ý nào tài liệu không có thông tin "
                 f"thì nói rõ riêng ý đó.)")
        user = prompts.ANSWER_USER.format(context=context, question=asked)
        if history:
            user = f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY (chỉ để hiểu câu hỏi, không phải nguồn):\n{history}\n\n{user}"
        return Plan(
            system=prompts.ANSWER_SYSTEM.format(org=self.cfg.organization, out_of_scope=prompts.OUT_OF_SCOPE_REPLY), user=user, context=context,
            sources=sources, notes=notes, tail=lambda body, cited: "\n\n" + sources_block(cited, linker=self.linker) if cited else "",
            flag_old=not any(res.query.timed for res in results),
        )

    # ------------------------------------------------------------------ vòng lặp agent (src/agent/loop.py)
    @property
    def agent_ready(self) -> bool:
        """AGENT_MODE=on và LLM gọi được công cụ (API tương thích OpenAI; Ollama gốc chưa hỗ trợ)."""
        return self.cfg.agent_mode and callable(getattr(self.llm, "chat", None))

    def plan_agent(self, question: str, filters: Optional[Filters] = None, history: str = "", user: str = "") -> "Plan":
        """Câu cần nhiều bước (kho nội bộ + văn bản pháp luật trên web): LLM tự chọn công cụ. Plan chỉ chuẩn bị, chưa gọi
        LLM – vòng lặp chạy khi gateway đọc `plan.runner()`. Văn bản đã dùng được ghi dần vào `plan.extra_doc_ids`."""
        from src.agent.loop import AgentRun
        from src.agent.tools import Toolbox
        used: List[str] = []
        timed = self.engine.parse(question).timed
        guard = self.outbound_guard if getattr(self.llm, "external", False) else None
        # file_sink: gateway gắn cho từng yêu cầu (lưu file của người hỏi → liên kết ký theo người đó); không có = không tạo file
        box = Toolbox(self, filters, web=self.web, user=user, outbound=guard, doc_ids=used,
                      result_tokens=max(500, self.cfg.context_budget_tokens // 5),
                      files=getattr(self, "file_sink", None))
        run = AgentRun(self.llm, box, question, self.cfg.organization, history=history, max_steps=self.cfg.agent_max_steps,
                       temperature=self.cfg.temperature, outbound=guard, linker=self.linker,
                       force_web=bool(getattr(self, "force_web", False)) and self.web is not None,
                       finish_notes=lambda ids: document_warnings(self.store, ids, self.cfg.low_read_ratio)
                       + ([] if timed else self._old_notes(ids)))
        return Plan(runner=run.stream, extra_doc_ids=used, usage=run.usage)

    def ask(self, question: str, filters: Optional[Filters] = None) -> Answer:
        return self.run(self.plan_ask(question, filters))

    # ------------------------------------------------------------------ tóm tắt
    def plan_summarize(self, ref: str, style: str = "chi_tiet", focus: str = "", filters: Optional[Filters] = None) -> "Plan":
        doc, notes = self.resolve_document(ref, filters)
        chunks = self.store.get_document_chunks(doc.doc_id)
        if not chunks:
            raise DocumentNotFound(f"Văn bản {doc.doc_id} chưa có nội dung trong chỉ mục")
        style_text = prompts.SUMMARY_STYLES.get(style, prompts.SUMMARY_STYLES["chi_tiet"])
        focus_text = f"\nTrọng tâm: {focus}" if focus else ""
        title = " – ".join(x for x in (f"{doc.loai_vb} {doc.so_hieu}".strip(), doc.trich_yeu or doc.title) if x)
        system = prompts.SUMMARY_SYSTEM.format(org=self.cfg.organization)
        if doc.pending_pages:
            notes.append(f"Văn bản còn {doc.pending_pages} trang scan chưa được đọc vào kho; bản tóm tắt chỉ dựa trên các "
                         "trang đã đọc, có thể thiếu ý ở những trang đó.")

        texts = self._summary_texts(chunks)
        full = "\n\n".join(texts)

        if approx_tokens(full) <= self.cfg.context_budget_tokens:
            user = prompts.SUMMARY_SINGLE_USER.format(title=title, style=style_text, focus=focus_text, text=full)
        else:
            # văn bản dài: tóm tắt từng phần trước (không phát trực tiếp), lượt gộp cuối mới phát cho người dùng
            self._check_outbound([doc.doc_id])
            batches = self._batch(texts, self.cfg.summary_batch_tokens)
            partials = [
                self._complete(system, prompts.SUMMARY_MAP_USER.format(title=title, part=i, total=len(batches), text=b))
                for i, b in enumerate(batches, start=1)
            ]
            while approx_tokens("\n\n".join(partials)) > self.cfg.context_budget_tokens and len(partials) > 1:
                groups = self._batch(partials, self.cfg.context_budget_tokens)
                partials = [self._complete(system, prompts.SUMMARY_REDUCE_USER.format(title=title, style="Gộp thành gạch đầu dòng.", focus="", text=g)) for g in groups]
            user = prompts.SUMMARY_REDUCE_USER.format(title=title, style=style_text, focus=focus_text, text="\n\n".join(partials))
            notes.append(f"Văn bản dài: tóm tắt theo {len(batches)} phần rồi gộp lại.")

        pages = f"trang 1–{doc.total_pages}" if doc.total_pages > 1 else "trang 1"
        source = Source(1, f"{doc.so_hieu + ' – ' if doc.so_hieu else ''}{doc.source_file}, {pages}", doc.doc_id, chunks[0].chunk_id, doc.source_file, pages)
        return Plan(
            head=f"### Tóm tắt: {title}\n{self.describe(doc)}\n\n", system=system, user=user, context=full,
            notes=notes, document=doc, extra_doc_ids=[doc.doc_id], fixed_sources=[source],
            tail=lambda body, cited: f"\n\n**Nguồn:** {cite_text(source, self.linker)}",
        )

    @staticmethod
    def _summary_texts(chunks: Sequence[Chunk]) -> List[str]:
        texts, last_crumb = [], None
        for ch in chunks:
            texts.append(f"{ch.breadcrumb}\n{ch.text}" if ch.breadcrumb and ch.breadcrumb != last_crumb else ch.text)
            last_crumb = ch.breadcrumb
        return texts

    def summary_calls(self, doc_id: str) -> int:
        """Số lượt gọi LLM ước tính để tóm tắt cả văn bản: 1 nếu vừa một lần gọi, không thì mỗi phần một lượt + lượt gộp."""
        texts = self._summary_texts(self.store.get_document_chunks(doc_id))
        if approx_tokens("\n\n".join(texts)) <= self.cfg.context_budget_tokens:
            return 1
        return len(self._batch(texts, self.cfg.summary_batch_tokens)) + 1

    def summary_candidates(self, ref: str, filters: Optional[Filters] = None, limit: int = 3) -> List[DocRecord]:
        """Tối đa `limit` văn bản khớp nhất với mô tả (trong phạm vi xem của người hỏi), để người dùng chọn văn bản cần
        tóm tắt thay vì hệ thống tự chọn văn bản khớp nhất – có thể nhầm sang một văn bản dài, tốn nhiều lượt LLM."""
        docs: Dict[str, DocRecord] = {}
        for ev in self.engine.search(ref, filters or Filters(), k=limit * 4).evidence:
            docs.setdefault(ev.doc.doc_id, ev.doc)
            if len(docs) == limit:
                break
        return list(docs.values())

    def summarize(self, ref: str, style: str = "chi_tiet", focus: str = "", filters: Optional[Filters] = None) -> Answer:
        plan = self.plan_summarize(ref, style, focus, filters)
        answer = self.run(plan)
        answer.sources = plan.fixed_sources
        return answer

    @staticmethod
    def _batch(texts: Sequence[str], budget: int) -> List[str]:
        batches: List[str] = []
        cur: List[str] = []
        for t in texts:
            if cur and approx_tokens("\n\n".join(cur + [t])) > budget:
                batches.append("\n\n".join(cur))
                cur = []
            cur.append(t)
        if cur:
            batches.append("\n\n".join(cur))
        return batches

    # ------------------------------------------------------------------ soạn báo cáo
    def plan_report(self, topic: str, report_type: str = "bao_cao", doc_refs: Optional[Sequence[str]] = None,
                    recipient: str = "", unit: str = "", instructions: str = "", filters: Optional[Filters] = None) -> "Plan":
        spec = prompts.REPORT_TYPES.get(report_type)
        if spec is None:
            raise ValueError(f"Loại văn bản không hỗ trợ: {report_type}. Chọn: {', '.join(prompts.REPORT_TYPES)}")
        notes: List[str] = []
        evidence: List[Evidence] = []
        if doc_refs:
            for ref in doc_refs:
                doc, n = self.resolve_document(ref, filters)
                notes.extend(n)
                evidence.extend(Evidence(0, 0.0, ch, doc) for ch in self.store.get_document_chunks(doc.doc_id))
        else:
            res = self.engine.search(topic, filters, k=12)
            evidence = res.evidence
            notes.extend(f"Nhánh tìm kiếm '{b}' đang lỗi." for b in res.degraded)
        if not evidence:
            return Plan(direct=f"Không tìm thấy tài liệu nội bộ liên quan đến chủ đề '{topic}' để soạn {spec['ten'].lower() or 'công văn'}.", notes=notes)

        examples, example_text = self._report_templates(report_type, topic, filters)
        context, sources = build_context(evidence, self.cfg.context_budget_tokens - approx_tokens(example_text))
        extra = "\n".join(x for x in (
            f"Kính gửi: {recipient}" if recipient else "",
            f"Đơn vị soạn thảo: {unit}" if unit else "",
            f"Yêu cầu thêm: {instructions}" if instructions else "",
        ) if x)
        outline = "\n".join(spec["muc"])
        if example_text:
            outline = (f"Theo bố cục của VĂN BẢN MẪU bên dưới (thứ tự phần, cách đặt đề mục, câu mở đầu và kết thúc) nếu "
                       f"phù hợp với chủ đề; nếu không phù hợp, dùng dàn ý:\n{outline}\n\n{example_text}")
        head, foot = self._form_parts(report_type, spec, topic, recipient, unit)
        example_sources = [self._doc_source(d) for d in examples]

        def tail(body: str, cited: List[Source]) -> str:
            refs = sources_block(cited, "Tài liệu tham khảo (nội bộ)", self.linker)
            shown = "\n".join(f"- {cite_text(s, self.linker)}" for s in example_sources)
            return f"{foot}\n\n{refs}" + (f"\n\n**Văn bản mẫu tham khảo bố cục:**\n{shown}" if shown else "")

        return Plan(
            head=head,
            system=prompts.REPORT_SYSTEM.format(org=self.cfg.organization, loai=(spec["ten"] or "công văn").lower()),
            user=prompts.REPORT_USER.format(topic=topic, extra=extra, outline=outline, context=context),
            context=context, sources=sources, notes=notes, tail=tail,
            extra_doc_ids=[d.doc_id for d in examples],        # văn bản mẫu cũng rời máy chủ: qua bộ chặn tài liệu mật
            draft=DraftForm(report_type, spec["ten"], spec["ky_hieu"], topic, recipient, unit, self.cfg.organization),
        )

    def plan_revise(self, draft: ParsedDraft, instruction: str, filters: Optional[Filters] = None) -> "Plan":
        """Sửa phần nội dung của bản dự thảo lượt trước (src/agent/revise.py). Yêu cầu thêm nội dung → tìm tài liệu bổ sung
        trong phạm vi xem của người hỏi, đánh số tiếp sau [n] cũ; phần thể thức và danh mục nguồn cũ giữ nguyên."""
        form = draft.form
        notes: List[str] = []
        context, sources = "", []
        if adds_content(instruction):
            res = self.engine.search(f"{form.topic} {instruction}".strip(), filters, k=8)
            notes.extend(f"Nhánh tìm kiếm '{b}' đang lỗi." for b in res.degraded)
            budget = self.cfg.context_budget_tokens - approx_tokens(draft.body)
            if res.evidence and budget > 300:
                context, sources = build_context(res.evidence, budget, start=draft.last_citation + 1)
        name = (form.name or "công văn").lower()

        def tail(body: str, cited: List[Source]) -> str:
            new = sources_block(cited, ADDED_TITLE, self.linker)
            added = draft.added + new[new.index("\n"):] if draft.added and new else draft.added or new
            blocks = [b for b in (draft.refs, added, draft.examples) if b]
            return draft.foot + "".join(f"\n\n{b}" for b in blocks)

        return Plan(
            head=draft.head,
            system=prompts.REVISE_SYSTEM.format(org=self.cfg.organization, loai=name),
            user=prompts.REVISE_USER.format(instruction=instruction, body=draft.body,
                                            context=context or "(không có – chỉ sửa câu chữ, bố cục theo yêu cầu)"),
            context=f"{draft.body}\n\n{context}", sources=sources, notes=notes, tail=tail,
            extra_doc_ids=draft.doc_ids, draft=form,
        )

    def _report_templates(self, report_type: str, topic: str, filters: Optional[Filters]) -> Tuple[List[DocRecord], str]:
        """Văn bản mẫu cùng loại (src/agent/templates.py) và khung đã che số của chúng, trong ngân sách token."""
        limit = self.cfg.report_templates
        if limit <= 0:
            return [], ""
        docs = find_templates(self.engine, self.store, report_type, topic, filters, limit, self.cfg.report_template_max_pages)
        per_doc = self.cfg.report_template_tokens // max(len(docs), 1)
        kept, blocks = [], []
        for i, doc in enumerate(docs, start=1):
            text = skeleton(self.store.get_document_chunks(doc.doc_id), per_doc)
            if text:
                kept.append(doc)
                name = " – ".join(x for x in (f"{doc.loai_vb} {doc.so_hieu}".strip(), doc.trich_yeu or doc.title) if x)
                blocks.append(f"--- Mẫu {len(kept)}: {mask_numbers(name)}\n{text}")
        if not blocks:
            return [], ""
        return kept, ("VĂN BẢN MẪU (cùng loại, số liệu đã che bằng …; chỉ học bố cục và văn phong, KHÔNG lấy sự kiện, "
                      "số liệu, tên dự án, đơn vị hay ngày tháng từ đây):\n" + "\n\n".join(blocks))

    @staticmethod
    def _doc_source(doc: DocRecord) -> Source:
        pages = f"trang 1–{doc.total_pages}" if doc.total_pages > 1 else "trang 1"
        label = f"{doc.so_hieu + ' – ' if doc.so_hieu else ''}{doc.source_file}, {pages}"
        return Source(0, label, doc.doc_id, "", doc.source_file, pages)

    def draft_report(self, topic: str, report_type: str = "bao_cao", doc_refs: Optional[Sequence[str]] = None,
                     recipient: str = "", unit: str = "", instructions: str = "", filters: Optional[Filters] = None) -> Answer:
        return self.run(self.plan_report(topic, report_type, doc_refs, recipient, unit, instructions, filters))

    def _form_parts(self, report_type: str, spec: Dict, topic: str, recipient: str, unit: str) -> Tuple[str, str]:
        """Khối thể thức Nghị định 30 (phần trước và sau nội dung): cơ quan, quốc hiệu – tiêu ngữ, số ký hiệu, nơi nhận, chữ ký."""
        if report_type == "tong_hop":
            return f"# {spec['ten']}\n**{topic}**\n\n", f"\n\n{DRAFT_NOTE}"
        unit_name = unit or "[TÊN ĐƠN VỊ SOẠN THẢO]"
        today = date.today()
        so = f"Số: …/{spec['ky_hieu']}-[viết tắt đơn vị]"
        vv = f"<br>V/v {topic}" if report_type == "cong_van" else ""
        head = [
            f"| {self.cfg.organization}<br>**{unit_name.upper()}** | **CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM**<br>**Độc lập - Tự do - Hạnh phúc** |",
            "|:---:|:---:|",
            f"| {so}{vv} | *Hà Nội, ngày … tháng {today.month:02d} năm {today.year}* |",
            "",
        ]
        if spec["ten"]:
            head += [f"<p align=\"center\"><b>{spec['ten']}</b><br><b>{topic}</b></p>", ""]
        if report_type in ("to_trinh", "cong_van"):
            head += [f"Kính gửi: {recipient or '[cần bổ sung: nơi nhận]'}", ""]
        foot = [
            "",
            "",
            "| **Nơi nhận:**<br>- Như trên;<br>- Lưu: VT, " + (unit or "[đơn vị]") + ". | **[CHỨC VỤ NGƯỜI KÝ]**<br><br>*(Ký, ghi rõ họ tên)* |",
            "|:---|:---:|",
            "",
            DRAFT_NOTE,
        ]
        return "\n".join(head) + "\n", "\n".join(foot)


@dataclass
class Plan:
    """Một lượt sinh nội dung đã chuẩn bị: phần đầu cố định, prompt, nguồn và cách ghép phần cuối."""
    direct: str = ""                                   # trả thẳng, không gọi LLM (liệt kê, không tìm thấy)
    head: str = ""
    system: str = ""
    user: str = ""
    context: str = ""
    sources: List[Source] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    document: Optional[DocRecord] = None
    tail: Optional[Callable[[str, List[Source]], str]] = None
    extra_doc_ids: List[str] = field(default_factory=list)
    fixed_sources: List[Source] = field(default_factory=list)
    draft: Optional["DraftForm"] = None                # bản soạn thảo: thông tin thể thức để xuất .docx
    flag_old: bool = False                             # câu hỏi không nêu thời gian: ghi chú khi nguồn được trích đã cũ
    # vòng lặp agent: tự sinh toàn bộ nội dung (gọi LLM nhiều lượt); extra_doc_ids được điền dần trong lúc chạy
    runner: Optional[Callable[[], Iterator[str]]] = None
    usage: Dict[str, float] = field(default_factory=dict)  # agent: số lượt gọi LLM, token, công cụ, thời gian (điền khi chạy)

    @property
    def doc_ids(self) -> List[str]:
        return list(dict.fromkeys([s.doc_id for s in self.sources] + self.extra_doc_ids))
