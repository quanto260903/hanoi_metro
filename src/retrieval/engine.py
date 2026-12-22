"""
Hanoi Metro AI Agent - Two-branch Hybrid Search Engine (Mục 5.6 đề xuất).
1. Phân tích câu hỏi bằng quy tắc; 2. chạy song song nhánh ngữ nghĩa (Qdrant) và nhánh từ khóa với cùng bộ lọc
quyền; 3. gộp RRF: điểm = Σ 1/(60 + thứ hạng), chunk khớp chính xác số hiệu lên đầu, gộp bản E/V cùng pair_id
(ưu tiên tiếng Việt), tối đa 3 chunk mỗi văn bản; 4. reranker chấm lại, lấy mục cha của các chunk tốt nhất.
Câu hỏi liệt kê ("tất cả quyết định năm 2024 về…") trả thẳng danh sách từ kho văn bản thay vì top-k.
"""

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from src.indexing.models import Chunk, DocRecord, ParentSection
from src.retrieval.query import LOAI_NAMES, keyword_groups, listing_keywords, listing_sender, parse_query, type_codes
from src.retrieval.recency import newest_first
from src.store.base import DocumentStore, Filters, ParsedQuery, Ranked, SearchBranch, access_allows
from src.text.abbrev import AbbreviationDictionary
from src.text.codes import normalize_code
from src.text.normalize import fold
from src.text.period import PLAN, Period, is_plan

logger = logging.getLogger("hanoi_metro.engine")


@dataclass
class SearchConfig:
    rrf_k: int = 60
    branch_k: int = 50
    max_per_doc: int = 3
    rerank_top: int = 30
    final_k: int = 8
    parent_expand: int = 6
    # trọng số từng nhánh khi gộp RRF ({} = bằng nhau). Nhánh từ khóa nhiễu với câu hỏi diễn đạt khác chữ:
    # đoạn trùng từ ở cả hai nhánh (hạng trung bình) vượt đoạn vector xếp hạng 1 nếu hai nhánh ngang nhau.
    weights: Dict[str, float] = field(default_factory=dict)
    # "codes": nhánh từ khóa chỉ chạy khi câu có số hiệu/mã (mặc định từ 04/12); "always": luôn chạy song song
    keyword_when: str = "codes"
    # số chỗ trong final_k luôn dành cho kết quả tìm trên toàn kho khi bản đồ đã thu hẹp phạm vi: văn bản đúng chủ đề
    # nhưng bản đồ chưa nối với thực thể (thiếu cạnh, văn bản gửi chung cả Công ty) vẫn có cơ hội lọt vào
    map_global_slots: int = 1
    # True: xen kẽ 1–1 kết quả trong phạm vi bản đồ với kết quả toàn kho thay vì chia chỗ cố định. Bản đồ thiếu văn bản đúng ở
    # ~1/3 số câu có tên thực thể; chia chỗ 7+1 đẩy đoạn hạng 1 toàn kho xuống cuối (đo 16/12: R@5 150 → 161/230 câu)
    map_interleave: bool = True
    # True: câu nêu kỳ ("tháng 8/2026", "quý III") → xen kẽ kết quả trong các văn bản CỦA kỳ đó (trường ky_van_ban) với toàn kho
    period_prefer: bool = True
    # True: câu không nêu thời gian → trong các kết quả cùng loại, cùng chủ đề, bản mới đứng trước (src/retrieval/recency.py)
    recency_prefer: bool = True


@dataclass
class Evidence:
    rank: int
    score: float
    chunk: Chunk
    doc: DocRecord
    parent: Optional[ParentSection] = None
    branches: Dict[str, int] = field(default_factory=dict)   # thứ hạng trong từng nhánh

    @property
    def pages(self) -> str:
        c = self.chunk
        return f"{c.page_from}" if c.page_from == c.page_to else f"{c.page_from}–{c.page_to}"

    @property
    def citation(self) -> str:
        head = f"{self.doc.so_hieu} – " if self.doc.so_hieu else ""
        return f"{head}{self.doc.source_file}, trang {self.pages}"

    def to_dict(self, with_parent: bool = True) -> Dict:
        return {
            "rank": self.rank,
            "score": round(self.score, 5),
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.doc.doc_id,
            "citation": self.citation,
            "source_file": self.doc.source_file,
            "so_hieu": self.doc.so_hieu,
            "ngay_ban_hanh": self.doc.ngay_ban_hanh,
            "loai_vb": self.doc.loai_vb,
            "pages": self.pages,
            "breadcrumb": self.chunk.breadcrumb,
            "context": self.chunk.context,
            "text": self.chunk.text,
            "parent_text": self.parent.text if (with_parent and self.parent) else None,
            "branches": self.branches,
        }


OPENING_SEQ = 6                # số đoạn đầu coi là phần nói văn bản đó VỀ việc gì (tiêu đề, trích yếu, tên gói thầu)
NEAR_SHOWN = 20
# "Báo cáo…" gửi ra ngoài thường mang số công văn ("03/CV-ĐSHN V/v báo cáo kết quả…"): nhận theo chữ đầu trích yếu
TYPE_BY_SUBJECT = {"BC": "bao cao", "KH": "ke hoach"}


@dataclass
class Listing:
    docs: List[DocRecord]                                  # khớp ở số hiệu, trích yếu, tên file (đã gộp bản trùng)
    total: int
    notes: List[str] = field(default_factory=list)
    near: List[DocRecord] = field(default_factory=list)    # chủ đề chỉ xuất hiện ở phần đầu nội dung: cần người hỏi xem lại
    topic: str = ""


def topic_phrases(words: str) -> List[str]:
    """Chủ đề → các cụm phải cùng nằm trong một đoạn: ngắn thì giữ thứ tự từng cặp từ, dài thì từng từ (từ dừng đã bị bỏ nên
    cặp từ không còn liền nhau như trong văn bản)."""
    terms = words.split()
    if not terms or (len(terms) == 1 and len(terms[0]) < 4):
        return []
    return [" ".join(terms[i:i + 2]) for i in range(0, len(terms), 2)] if len(terms) <= 3 else terms


def merge_copies(docs: Sequence[DocRecord]) -> Tuple[List[DocRecord], int]:
    """Bản scan, bản ký, bản màu của cùng một văn bản (cùng số hiệu, cùng ngày) tính là một → (văn bản, số bản đã gộp)."""
    out: List[DocRecord] = []
    at: Dict[Tuple[str, str], int] = {}
    for d in docs:
        key = (normalize_code(d.so_hieu), d.ngay_ban_hanh) if d.so_hieu and d.ngay_ban_hanh else None
        if key is None or key not in at:
            if key is not None:
                at[key] = len(out)
            out.append(d)
        elif not out[at[key]].trich_yeu and d.trich_yeu:   # giữ bản có trích yếu để người đọc biết văn bản về việc gì
            out[at[key]] = d
    return out, len(docs) - len(out)


@dataclass
class SearchResult:
    query: ParsedQuery
    evidence: List[Evidence]
    listing: Optional[Tuple[List[DocRecord], int]] = None
    listing_notes: List[str] = field(default_factory=list)  # điều kiện đã áp dụng, phần có thể thiếu
    listing_near: List[DocRecord] = field(default_factory=list)
    listing_topic: str = ""
    degraded: List[str] = field(default_factory=list)     # nhánh bị lỗi (kết quả chỉ từ nhánh còn lại)
    latency_ms: float = 0.0
    map_scope: Optional[object] = None                    # src.map.lookup.MapScope: bản đồ đã chỉ hướng tìm


def rrf_fuse(results: Dict[str, Ranked], k: int,
             weights: Optional[Dict[str, float]] = None) -> List[Tuple[str, float, Dict[str, int]]]:
    scores: Dict[str, float] = {}
    ranks: Dict[str, Dict[str, int]] = {}
    for branch, ranked in results.items():
        w = (weights or {}).get(branch, 1.0)
        for cid, rank in ranked:
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            ranks.setdefault(cid, {})[branch] = rank
    return [(cid, s, ranks[cid]) for cid, s in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


class SearchEngine:
    def __init__(
        self,
        store: DocumentStore,
        branches: Sequence[SearchBranch],
        abbrev: AbbreviationDictionary,
        reranker=None,
        config: Optional[SearchConfig] = None,
        entity_map=None,
    ):
        self.store = store
        self.branches = list(branches)
        self.abbrev = abbrev
        self.reranker = reranker
        self.cfg = config or SearchConfig()
        self.entity_map = entity_map          # src.map.lookup.EntityMap; None = tìm như trước, không qua bản đồ
        self._pool = ThreadPoolExecutor(max_workers=max(2, len(self.branches)), thread_name_prefix="search")

    def parse(self, text: str) -> ParsedQuery:
        return parse_query(text, self.abbrev)

    def map_scope(self, q: ParsedQuery, f: Filters):
        """Bước 0: tra bản đồ thực thể. None khi không có bản đồ, câu không nhắc thực thể nào, hoặc đã lọc theo doc_id."""
        if self.entity_map is None or f.doc_ids is not None:
            return None
        try:
            return self.entity_map.scope(q.text)
        except Exception as e:                    # bản đồ lỗi không được làm hỏng tìm kiếm thường
            logger.warning(f"Tra bản đồ thực thể lỗi, tìm kiếm không qua bản đồ: {e}")
            return None

    def list_documents(self, q: ParsedQuery, filters: Optional[Filters] = None, limit: int = 200,
                       scope=None) -> Tuple[List[DocRecord], int]:
        docs, total, _ = self.listing(q, filters, limit, scope)
        return docs, total

    def listing(self, q: ParsedQuery, filters: Optional[Filters] = None, limit: int = 200,
                scope=None) -> Tuple[List[DocRecord], int, List[str]]:
        found = self.listing_full(q, filters, limit, scope)
        return found.docs, found.total, found.notes

    def listing_full(self, q: ParsedQuery, filters: Optional[Filters] = None, limit: int = 200, scope=None) -> Listing:
        """
        Liệt kê theo loại văn bản được hỏi, thời gian, hướng đi/đến, đơn vị (bản đồ) và từ khóa chủ đề → (văn bản, tổng, ghi
        chú). Ghi chú nêu điều kiện đã áp dụng để người hỏi thấy ngay khi hệ thống hiểu lệch. Không văn bản nào đủ từ khóa →
        tìm cụm từ ở phần đầu nội dung và nói rõ, rồi mới kết luận "không có". Có văn bản khớp thì vẫn tìm thêm trong nội dung
        (near): trích yếu nhiều quyết định chỉ ghi "Phê duyệt kết quả chỉ định thầu", tên gói thầu nằm ở thân văn bản.
        """
        f = replace(filters or Filters())
        said: List[str] = []
        asked = q.loai_hoi if not f.loai_vb else []
        if asked:
            present = self.store.document_types() if hasattr(self.store, "document_types") else []
            f.loai_vb = type_codes(asked, present)
            said.append("loại " + ", ".join(LOAI_NAMES.get(t, t) for t in asked))
        period = q.periods[-1] if q.periods and not (f.year_from or f.year_to) else None
        if period is not None:
            said.append(("thuộc " if period.kind != "ngay" else "") + period.describe())
        elif q.years and not (f.year_from or f.year_to):
            f.year_from, f.year_to = min(q.years), max(q.years)
            said.append("năm " + "–".join(map(str, sorted({f.year_from, f.year_to}))))
        if q.huong_vb and not f.huong_vb:
            f.huong_vb = q.huong_vb
            said.append("văn bản " + ", ".join({"di": "đi", "den": "đến", "noi_bo": "nội bộ"}.get(h, h) for h in q.huong_vb))
        keyword = listing_keywords(q)
        scope = scope if scope is not None else self.map_scope(q, f)
        ids, hits = self._listing_scope(q, scope) if scope is not None else (set(), [])
        attempts = []
        if ids:
            from src.map.lookup import strip_matched
            within = replace(f, doc_ids=sorted(ids if f.doc_ids is None else ids & set(f.doc_ids)) or ["__khong_co__"])
            left = strip_matched(keyword, sorted({w for h in hits for w in h.matched.split()}))
            attempts.append((within, left, [f"liên quan {'; '.join(dict.fromkeys(h.entity.ten_chuan for h in hits))}"]))
        sender = listing_sender(q)
        issued = self.store.docs_issued_by(keyword_groups(sender, q)) if sender and hasattr(self.store, "docs_issued_by") else set()
        if issued:
            within = replace(f, doc_ids=sorted(issued if f.doc_ids is None else issued & set(f.doc_ids)) or ["__khong_co__"])
            names = set(sender.split())
            attempts.insert(0, (within, " ".join(w for w in keyword.split() if w not in names), [f"nơi gửi “{sender}”"]))
        attempts.append((f, keyword, []))     # tên thực thể không ra văn bản nào: coi nó là từ khóa thường
        notes: List[str] = []
        for where, words, extra in attempts:
            groups = keyword_groups(words, q)
            f, conditions = where, said + extra
            docs = self._list_period(f, groups, period, q)
            if asked:
                docs = self._add_by_subject(docs, f, asked, groups, period, q)
            if not docs and groups:
                docs = self._opening_listing(f, words, period, q)
                if docs:
                    notes = [f"Không có văn bản nào mang “{words}” trong số hiệu, trích yếu hay tên file; danh sách dưới đây là các văn "
                             "bản có cụm từ đó ở phần đầu nội dung."]
                else:
                    conditions = conditions + [f"có “{words}” trong số hiệu, trích yếu, tên file hoặc phần đầu nội dung"]
            elif groups:
                conditions = conditions + [f"có “{words}” trong số hiệu, trích yếu hoặc tên file"]
            if docs:
                break
        if conditions:
            notes.insert(0, f"Điều kiện liệt kê: {'; '.join(conditions)}.")
        if period is not None and period.assumed:
            notes.append(f"Câu hỏi không nêu năm nên hiểu là {period.describe()}.")
        missing = self._unclassified(f, groups, period, q) if asked or period or f.year_from else 0
        if missing:
            notes.append(f"Danh sách có thể thiếu: còn {missing} văn bản chưa xác định được loại hoặc ngày ban hành nhưng khớp "
                         "các điều kiện còn lại.")
        docs, merged = merge_copies(docs)
        near, later = self._mentions(f, words, period, q, docs) if docs and groups else ([], 0)
        if merged:
            notes.append(f"Đã gộp {merged} bản trùng (cùng số hiệu, cùng ngày).")
        if len(near) > NEAR_SHOWN:                # chủ đề quá phổ biến trong nội dung: kê ra chỉ làm loãng danh sách
            later, near = later + len(near), []
        if later:
            notes.append(f"Còn {later} văn bản cùng điều kiện chỉ nhắc “{words}” trong nội dung, không đưa vào danh sách.")
        return Listing(docs[:limit], len(docs), notes, near, words)

    @staticmethod
    def year_filters(q: ParsedQuery, filters: Optional[Filters]) -> Filters:
        """Bản sao Filters của người hỏi, thêm năm nêu trong câu (nếu họ chưa lọc theo năm)."""
        f = replace(filters or Filters())
        if q.years and not (f.year_from or f.year_to):
            f.year_from, f.year_to = min(q.years), max(q.years)
        return f

    def _add_by_subject(self, docs: List[DocRecord], f: Filters, asked: Sequence[str], groups, period, q) -> List[DocRecord]:
        """Thêm văn bản mang loại khác nhưng trích yếu mở đầu bằng loại được hỏi (xem TYPE_BY_SUBJECT)."""
        heads = tuple(TYPE_BY_SUBJECT[t] for t in asked if t in TYPE_BY_SUBJECT)
        if not heads:
            return docs
        have = {d.doc_id for d in docs}
        more = [d for d in self._list_period(replace(f, loai_vb=None), groups, period, q)
                if d.doc_id not in have and fold(d.trich_yeu or "").lstrip(" *#").startswith(heads)]
        return sorted([*docs, *more], key=lambda d: (not d.ngay_ban_hanh, d.ngay_ban_hanh or "", d.source_file)) if more else docs

    def _mentions(self, f: Filters, words: str, period: Optional[Period], q: ParsedQuery,
                  docs: Sequence[DocRecord]) -> Tuple[List[DocRecord], int]:
        """Văn bản cùng điều kiện (loại, thời gian, quyền) nhắc chủ đề trong nội dung nhưng chưa có trong docs →
        (nhắc ở phần đầu, số văn bản chỉ nhắc ở phần sau)."""
        phrases = topic_phrases(words)
        if not phrases or not hasattr(self.store, "docs_mentioning"):
            return [], 0
        have = {d.doc_id for d in docs} | {(normalize_code(d.so_hieu), d.ngay_ban_hanh) for d in docs if d.so_hieu}

        def fresh(ids: Set[str]) -> List[DocRecord]:
            if f.doc_ids is not None:
                ids = ids & set(f.doc_ids)
            if not ids:
                return []
            found = merge_copies(self._list_period(replace(f, doc_ids=sorted(ids)), (), period, q))[0]
            return [d for d in found if d.doc_id not in have and (normalize_code(d.so_hieu or ""), d.ngay_ban_hanh) not in have]

        near = fresh(self.store.docs_mentioning(phrases, OPENING_SEQ))
        return near, max(0, len(fresh(self.store.docs_mentioning(phrases))) - len(near))

    def _listing_scope(self, q: ParsedQuery, scope) -> Tuple[Set[str], List[Any]]:
        """Phạm vi đơn vị khi liệt kê → (doc_id, thực thể đã dùng). "Báo cáo CỦA Xí nghiệp 3.1" chỉ lấy văn bản đơn vị đó ban
        hành hoặc chủ trì, không lấy mọi văn bản có nhắc tới nó. Tên cơ quan tự gom ("Bảo Hiểm", "Hội đồng Thành viên") hay
        trùng chữ chủ đề nên chỉ dùng khi câu ghi rõ "của", "gửi"…"""
        text = " ".join(re.findall(r"[0-9a-z]+", fold(q.text)))
        ids: Optional[Set[str]] = None
        used: List[Any] = []
        for h in scope.hits:
            eid = h.entity.entity_id
            owner = not h.roles and eid.split(":", 1)[0] in ("don_vi", "co_quan") and \
                re.search(rf"\b(?:cua|do) {re.escape(h.matched)}\b", text)
            if ":auto-" in eid and not owner and not h.roles:
                continue
            roles = ["ban_hanh", "chu_quan", "chu_tri", "soan_thao"] if owner else (list(h.roles) if h.roles else None)
            found = set(self.store.docs_for_entities(self.entity_map._with_related(eid, h.roles), vai_tro=roles, descendants=not owner))
            ids = found if ids is None else ids & found
            used.append(h)
        return ids or set(), used

    def _list_period(self, f: Filters, groups, period: Optional[Period], q: ParsedQuery) -> List[DocRecord]:
        """Văn bản ban hành trong kỳ, cộng văn bản báo cáo VỀ kỳ đó (báo cáo tháng 9 ban hành đầu tháng 10), trừ khi câu hỏi
        nói rõ "ban hành"."""
        if period is None:
            return self._named(self.store.list_documents(f, limit=100_000, groups=groups)[0], groups)
        docs = self.store.list_documents(f, limit=100_000, groups=groups, issued=(period.start, period.end))[0]
        if period.kind == "ngay" or re.search(r"\b(?:ban hanh|phat hanh)\b", fold(q.text)) or not hasattr(self.store, "docs_with_field"):
            return self._named(docs, groups)
        about = {d for d, v in self.store.docs_with_field("ky_van_ban", period.key).items() if period.key in v.split(";")}
        if f.doc_ids is not None:
            about &= set(f.doc_ids)
        about -= {d.doc_id for d in docs}
        if about:
            docs = docs + self.store.list_documents(replace(f, doc_ids=sorted(about)), limit=100_000, groups=groups)[0]
            docs.sort(key=lambda d: (not d.ngay_ban_hanh, d.ngay_ban_hanh or "", d.source_file))
        return self._named(docs, groups)

    def _opening_listing(self, f: Filters, words: str, period: Optional[Period], q: ParsedQuery) -> List[DocRecord]:
        """Chủ đề không có ở tên file / trích yếu ("thông báo kết luận giao ban"): tìm văn bản có đủ từng cặp từ của chủ đề ở
        phần đầu nội dung."""
        terms = words.split()
        if not terms or (len(terms) == 1 and len(terms[0]) < 4) or not hasattr(self.store, "docs_opening_with"):
            return []
        pairs = [" ".join(terms[i:i + 2]) for i in range(0, len(terms), 2)]
        found = self.store.docs_opening_with(pairs)
        if f.doc_ids is not None:
            found &= set(f.doc_ids)
        return self._list_period(replace(f, doc_ids=sorted(found)), (), period, q) if found else []

    @staticmethod
    def _named(docs: Sequence[DocRecord], groups) -> List[DocRecord]:
        """Giữ văn bản khớp theo TỪ trọn vẹn: điều kiện LIKE trong SQL khớp cả mảnh chữ ("du" trong "dung")."""
        if not groups:
            return list(docs)
        wanted = [[re.findall(r"[0-9a-z]+", fold(option)) for option in g] for g in groups]
        out = []
        for doc in docs:
            have = set(re.findall(r"[0-9a-z]+", fold(f"{doc.so_hieu} {doc.trich_yeu} {doc.title} {doc.source_file}")))
            if all(any(o and have.issuperset(o) for o in g) for g in wanted):
                out.append(doc)
        return out

    def _unclassified(self, f: Filters, groups, period: Optional[Period], q: ParsedQuery) -> int:
        """Số văn bản lẽ ra có thể nằm trong danh sách nhưng thiếu loại hoặc thiếu ngày (trong phạm vi người hỏi được xem)."""
        found: Set[str] = set()
        if f.loai_vb:
            found |= {d.doc_id for d in self._list_period(replace(f, loai_vb=[""]), groups, period, q)}
        if period is not None or f.year_from:
            loose = replace(f, year_from=None, year_to=None)
            found |= {d.doc_id for d in self._named(self.store.list_documents(loose, limit=100_000, groups=groups, undated=True)[0], groups)
                      if period is not None or d.nam is None}
        return len(found)

    def search(self, query: Union[str, ParsedQuery], filters: Optional[Filters] = None, k: Optional[int] = None,
               branches: Optional[Sequence[str]] = None) -> SearchResult:
        """
        Bản đồ trước: nếu câu hỏi nhắc thực thể có trong bản đồ, tìm lai trong các văn bản bản đồ chỉ ra trước,
        rồi bổ sung kết quả tìm trên toàn kho cho đủ k (bản đồ thiếu cạnh thì vẫn không mất kết quả).
        """
        started = time.perf_counter()
        q = self.parse(query) if isinstance(query, str) else query
        f = filters or Filters()
        k = k or self.cfg.final_k
        want = k
        if self.reranker:      # chấm lại MỘT lần trên kho ứng viên lớn hơn (mỗi lượt _search không tự chấm nữa)
            k = max(k, self.cfg.rerank_top)
        scope = self.map_scope(q, f)

        # năm, loại văn bản được hỏi, hướng đến/đi nêu trong câu: xen kẽ kết quả khớp điều kiện (đứng trước) với kết quả
        # không lọc. Không lọc cứng, cũng không để phần khớp chiếm hết chỗ: 30% văn bản chưa có năm, 43% chưa có loại,
        # 34% chưa rõ hướng – đáp án có thể nằm ở phần chưa gán (đo: lọc trước rồi mới bù làm câu tự nhiên tụt 30% → 23%)
        prefer = self._preferred(q, f)
        if prefer is not None:
            first, degraded = self._retrieve(q, prefer, k, branches, scope)
            plain, failed = self._retrieve(q, f, k, branches, scope)
            mixed = [ev for pair in zip(first, plain) for ev in pair] + first[len(plain):] + plain[len(first):]
            top = self._merge([], mixed, k)
            degraded = list(dict.fromkeys(degraded + failed))
        else:
            top, degraded = self._retrieve(q, f, k, branches, scope)
        ids = self._period_docs(q, f)
        if ids:
            timed, failed = self._retrieve(q, replace(f, doc_ids=ids), k, branches, scope)
            top = self._merge([], [ev for pair in zip_longest(timed, top) for ev in pair if ev is not None], k)
            degraded = list(dict.fromkeys(degraded + failed))
        if self.reranker:
            top = self._rerank(q, top)[:want]
        if self.cfg.recency_prefer and not q.timed:
            top = newest_first(top)

        parent_ids = [ev.chunk.parent_id for ev in top[: self.cfg.parent_expand]]
        parents = self.store.get_parents(list(dict.fromkeys(parent_ids)))
        for i, ev in enumerate(top, start=1):
            ev.rank = i
            if i <= self.cfg.parent_expand:
                ev.parent = parents.get(ev.chunk.parent_id)

        found = self.listing_full(q, f, scope=scope) if q.listing or q.listing_soft else None
        return SearchResult(q, top, (found.docs, found.total) if found else None, found.notes if found else [], degraded=degraded,
                            latency_ms=(time.perf_counter() - started) * 1000, map_scope=scope,
                            listing_near=found.near if found else [], listing_topic=found.topic if found else "")

    def _retrieve(self, q: ParsedQuery, f: Filters, k: int, branches: Optional[Sequence[str]],
                  scope) -> Tuple[List[Evidence], List[str]]:
        """Xen kẽ kết quả trong phạm vi bản đồ (cả câu + phần chủ đề) với kết quả toàn kho. map_interleave=False: phạm vi
        bản đồ trước, chừa map_global_slots chỗ cho toàn kho, rồi bù cho đủ k."""
        degraded: List[str] = []
        top: List[Evidence] = []
        rank_q = q
        # đã giới hạn theo doc_id (kỳ báo cáo): phạm vi bản đồ chỉ được thu hẹp thêm, không được mở ra ngoài
        mapped = set(scope.doc_ids) if scope is not None and not scope.too_broad else set()
        if f.doc_ids is not None:
            mapped &= set(f.doc_ids)
        if mapped:
            rank_q = self._topic_query(q, scope)
            if self.cfg.map_interleave:
                scoped, degraded = self._both(q, rank_q, replace(f, doc_ids=sorted(mapped)), k, branches)
                whole, failed = self._search(q, f, k, branches)
                mixed = [ev for pair in zip_longest(scoped, whole) for ev in pair if ev is not None]
                return self._merge([], mixed, k), list(dict.fromkeys(degraded + failed))
            keep = max(1, k - max(0, self.cfg.map_global_slots))
            top, degraded = self._both(q, rank_q, replace(f, doc_ids=sorted(mapped)), keep, branches)
        if len(top) < k:
            more, failed = self._both(q, rank_q, f, k, branches)
            top = self._merge(top, more, k) if top else more[:k]   # không qua bản đồ: giữ nguyên một lượt tìm
            degraded = list(dict.fromkeys(degraded + failed))
        return top, degraded

    def _period_docs(self, q: ParsedQuery, f: Filters) -> List[str]:
        """Văn bản của đúng kỳ được hỏi. Hỏi việc sẽ làm ("nhiệm vụ trọng tâm tháng 10") thì tính cả văn bản lập kế hoạch cho
        kỳ đó; hỏi kết quả mà không có báo cáo nào của kỳ thì mới dùng văn bản kế hoạch."""
        if not self.cfg.period_prefer or q.codes or f.doc_ids is not None or not hasattr(self.store, "docs_with_field"):
            return []
        folded, out = fold(q.text), []
        for p in q.periods:
            if p.kind == "ngay":
                continue
            found = {d: v.split(";") for d, v in self.store.docs_with_field("ky_van_ban", p.key).items()}
            done = [d for d, v in found.items() if p.key in v]
            out += list(found) if not done or is_plan(folded[:p.span[0]]) else done
        return list(dict.fromkeys(out))

    @staticmethod
    def _preferred(q: ParsedQuery, f: Filters) -> Optional[Filters]:
        """Bộ lọc ưu tiên từ câu hỏi (chỉ thêm điều kiện người gọi chưa đặt); None khi câu không nêu gì.
        Câu đã nêu số hiệu thì không cần: văn bản đúng số hiệu đã được đẩy lên đầu và không bị giới hạn số đoạn."""
        if q.codes:
            return None
        changes = {}
        if q.years and not (f.year_from or f.year_to):
            changes.update(year_from=min(q.years), year_to=max(q.years))
        if q.loai_hoi and not f.loai_vb:
            changes["loai_vb"] = list(q.loai_hoi)
        if q.huong_vb and not f.huong_vb:
            changes["huong_vb"] = list(q.huong_vb)
        return replace(f, **changes) if changes else None

    def _both(self, q: ParsedQuery, topic: ParsedQuery, f: Filters, k: int,
              branches: Optional[Sequence[str]]) -> Tuple[List[Evidence], List[str]]:
        """Tìm bằng cả câu và bằng phần chủ đề (bỏ tên thực thể), xen kẽ kết quả. Cả câu giữ tín hiệu "văn bản CỦA
        đơn vị" (tên ở phần đầu văn bản); phần chủ đề tránh để tên đơn vị lấn át chữ chủ đề ("hạ tầng truyền dẫn")."""
        full, degraded = self._search(q, f, k, branches)
        if topic is q:
            return full, degraded
        alt, failed = self._search(topic, f, k, branches)
        mixed = [ev for pair in zip(full, alt) for ev in pair] + full[len(alt):] + alt[len(full):]
        return self._merge([], mixed, k), list(dict.fromkeys(degraded + failed))

    def _merge(self, top: List[Evidence], more: Sequence[Evidence], k: int) -> List[Evidence]:
        """Nối kết quả lượt sau vào lượt trước: bỏ đoạn trùng, giữ giới hạn số đoạn mỗi văn bản, tối đa k."""
        out = list(top)
        seen = {ev.chunk.chunk_id for ev in out}
        per_doc: Dict[str, int] = {}
        for ev in out:
            per_doc[ev.doc.doc_id] = per_doc.get(ev.doc.doc_id, 0) + 1
        for ev in more:
            if len(out) >= k:
                break
            if ev.chunk.chunk_id in seen or per_doc.get(ev.doc.doc_id, 0) >= self.cfg.max_per_doc:
                continue
            out.append(ev)
            seen.add(ev.chunk.chunk_id)
            per_doc[ev.doc.doc_id] = per_doc.get(ev.doc.doc_id, 0) + 1
        return out

    def _topic_query(self, q: ParsedQuery, scope) -> ParsedQuery:
        """Câu hỏi bỏ tên thực thể bản đồ đã nhận (giữ số hiệu, năm, loại văn bản…); còn dưới 2 từ thì giữ nguyên câu."""
        from src.map.lookup import strip_phrases
        from src.store.base import alias_key
        topic = strip_phrases(q.text, [h.matched for h in scope.hits])
        if topic == q.text or len(alias_key(topic).split()) < 2:
            return q
        t = self.parse(topic)
        return replace(q, text=t.text, terms=t.terms, expansions=t.expansions)

    def _search(self, q: ParsedQuery, f: Filters, k: int,
                branches: Optional[Sequence[str]]) -> Tuple[List[Evidence], List[str]]:
        """Một lượt tìm lai: chạy song song các nhánh, gộp RRF, đa dạng hóa, xếp lại; trả (top k, nhánh lỗi)."""
        active = [b for b in self.branches if not branches or b.name in branches]
        # nhánh từ khóa (FTS SQLite) chỉ chạy khi câu có số hiệu/mã: Qdrant đã tìm cả dense lẫn sparse (từ ngữ),
        # FTS lặp lại phần từ ngữ, chậm nhất và kéo câu diễn đạt khác chữ xuống (đo 04/12: R@10 69% → 73%, p95 1,3 s →
        # 0,27 s). Nhánh còn lại lỗi thì vẫn chạy nó để không mất kết quả.
        held = [b for b in active if b.name == "keyword" and self.cfg.keyword_when == "codes" and not q.codes
                and len(active) > 1]
        run = [b for b in active if b not in held]
        results: Dict[str, Ranked] = {}
        degraded: List[str] = []
        while run:
            futures = {b.name: self._pool.submit(b.search, q, f, self.cfg.branch_k) for b in run}
            for name, fut in futures.items():
                try:
                    results[name] = fut.result()
                except Exception as e:
                    logger.warning(f"Nhánh '{name}' lỗi, dùng kết quả nhánh còn lại: {e}")
                    degraded.append(name)
            run, held = (held, []) if not results else ([], [])
        if active and len(degraded) == len(active) - len(held):
            raise RuntimeError(f"Tất cả nhánh tìm kiếm đều lỗi: {', '.join(degraded)}")

        fused = rrf_fuse(results, self.cfg.rrf_k, self.cfg.weights)
        pool_ids = [cid for cid, _, _ in fused[: self.cfg.rerank_top * 3]]
        chunks = self.store.get_chunks(pool_ids)
        docs = self._permitted(self.store.get_documents(list({c.doc_id for c in chunks.values()})), f)

        candidates = self._diversify(fused, chunks, docs, q)
        if q.codes:
            owners = self._owner_evidence(q, f, {ev.doc.doc_id for ev in candidates})
            if owners:
                candidates = sorted(owners + candidates, key=lambda ev: self._code_tier(ev, q.codes))
        return candidates[:k], degraded

    def _permitted(self, docs: Dict[str, DocRecord], f: Filters) -> Dict[str, DocRecord]:
        """Kiểm lại quyền và mức mật theo KHO (nguồn sự thật) cho kết quả mọi nhánh. Nhánh vector lọc theo nhãn chép
        sang payload Qdrant; nếu bản chép đó cũ (áp nhãn mà không đồng bộ Qdrant, 09/12/2026: 198 văn bản lệch kiểu
        cho thêm phòng), không có lớp này thì người hỏi thấy văn bản đã bị thu quyền."""
        docs = {d: doc for d, doc in docs.items() if doc.muc_mat <= f.max_muc_mat}
        if f.access is None or not docs:
            return docs
        labels = self.store.access_labels(list(docs))
        return {d: doc for d, doc in docs.items() if access_allows(f.access, d, labels.get(d, []))}

    def _diversify(self, fused, chunks: Dict[str, Chunk], docs: Dict[str, DocRecord], q: ParsedQuery) -> List[Evidence]:
        evidence = [
            Evidence(0, score, chunks[cid], docs[chunks[cid].doc_id], branches=ranks)
            for cid, score, ranks in fused
            if cid in chunks and chunks[cid].doc_id in docs
        ]
        # hỏi đích danh số hiệu/mã: chính văn bản mang số hiệu đó đứng đầu, rồi đến đoạn có nhắc tới mã
        # (văn bản trích dẫn "thực hiện văn bản số 1910/UBND-ĐT" không được vượt lên trên chính văn bản 1910)
        if q.codes:
            evidence.sort(key=lambda ev: (self._code_tier(ev, q.codes), -ev.score))

        vi_pairs = {ev.doc.pair_id for ev in evidence if ev.doc.pair_id and ev.doc.lang == "vi"}
        # Văn bản được hỏi đích danh theo số hiệu/mã: người dùng cần đọc kỹ chính văn bản đó, không giới hạn số chunk
        named = {ev.doc.doc_id for ev in evidence if q.codes and (set(q.codes) & ({ev.doc.so_hieu.upper()} | set(ev.chunk.codes)))}
        per_doc: Dict[str, int] = {}
        out: List[Evidence] = []
        for ev in evidence:
            if ev.doc.pair_id in vi_pairs and ev.doc.lang != "vi" and ev.doc.doc_id not in named:
                continue
            n = per_doc.get(ev.doc.doc_id, 0)
            if n >= self.cfg.max_per_doc and ev.doc.doc_id not in named:
                continue
            per_doc[ev.doc.doc_id] = n + 1
            out.append(ev)
        return out

    @staticmethod
    def _code_tier(ev: Evidence, codes: Sequence[str]) -> int:
        """0: văn bản có chính số hiệu/mã được hỏi; 1: đoạn có nhắc tới mã; 2: còn lại."""
        wanted = set(codes)
        so_hieu = ev.doc.so_hieu.upper()
        if so_hieu and (so_hieu in wanted or any(so_hieu.startswith(c + "-") for c in wanted if len(c) >= 12)):
            return 0
        return 1 if wanted & set(ev.chunk.codes) else 2

    @staticmethod
    def _passes(doc: DocRecord, f: Filters) -> bool:
        """Cùng điều kiện các nhánh tìm kiếm áp dụng (kể cả quyền đơn vị): văn bản chèn thêm không được vượt quyền."""
        if doc.muc_mat > f.max_muc_mat:
            return False
        if f.doc_ids is not None and doc.doc_id not in f.doc_ids:
            return False
        if f.don_vi and doc.don_vi not in f.don_vi:
            return False
        if f.loai_vb and doc.loai_vb not in f.loai_vb:
            return False
        if f.lang and doc.lang != f.lang:
            return False
        if (f.year_from or f.year_to) and doc.nam is None:
            return False
        if f.year_from and doc.nam < f.year_from:
            return False
        if f.year_to and doc.nam > f.year_to:
            return False
        return True

    def _owner_evidence(self, q: ParsedQuery, f: Filters, present: Set[str]) -> List[Evidence]:
        """Văn bản mang đúng số hiệu được hỏi nhưng không lọt vào top của 2 nhánh tìm kiếm: lấy đoạn đầu của nó."""
        out: List[Evidence] = []
        for code in q.codes:
            for doc in self.store.find_documents_by_code(code, limit=3):
                if doc.doc_id in present or not self._passes(doc, f):
                    continue
                if f.huong_vb and self._huong_vb(doc.doc_id) not in f.huong_vb:
                    continue
                if f.access is not None and not access_allows(
                        f.access, doc.doc_id, self.store.access_labels([doc.doc_id]).get(doc.doc_id, [])):
                    continue
                chunks = self.store.get_document_chunks(doc.doc_id)[:2]
                out += [Evidence(0, 0.0, c, doc, branches={}) for c in chunks]
                present.add(doc.doc_id)
        return out

    def _huong_vb(self, doc_id: str) -> str:
        field = self.store.doc_fields([doc_id], ["huong_vb"]).get(doc_id, {}).get("huong_vb")
        return field.gia_tri if field else ""

    def _rerank(self, q: ParsedQuery, candidates: List[Evidence]) -> List[Evidence]:
        if not self.reranker or len(candidates) < 2:
            return candidates
        scores = self.reranker.compute_score(q.text, [ev.chunk.search_text for ev in candidates])
        pinned = sorted((ev for ev in candidates if q.codes and self._code_tier(ev, q.codes) < 2),
                        key=lambda ev: self._code_tier(ev, q.codes))
        rest = [(s, ev) for s, ev in zip(scores, candidates) if ev not in pinned]
        rest.sort(key=lambda x: x[0], reverse=True)
        for s, ev in rest:
            ev.score = float(s)
        return pinned + [ev for _, ev in rest]
