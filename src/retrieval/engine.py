"""
Hanoi Metro AI Agent - Two-branch Hybrid Search Engine (Mục 5.6 đề xuất).
1. Phân tích câu hỏi bằng quy tắc; 2. chạy song song nhánh ngữ nghĩa (Qdrant) và nhánh từ khóa với cùng bộ lọc
quyền; 3. gộp RRF: điểm = Σ 1/(60 + thứ hạng), chunk khớp chính xác số hiệu lên đầu, gộp bản E/V cùng pair_id
(ưu tiên tiếng Việt), tối đa 3 chunk mỗi văn bản; 4. reranker chấm lại, lấy mục cha của các chunk tốt nhất.
Câu hỏi liệt kê ("tất cả quyết định năm 2024 về…") trả thẳng danh sách từ kho văn bản thay vì top-k.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from src.indexing.models import Chunk, DocRecord, ParentSection
from src.retrieval.query import listing_keywords, parse_query
from src.store.base import DocumentStore, Filters, ParsedQuery, Ranked, SearchBranch, access_allows
from src.text.abbrev import AbbreviationDictionary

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


@dataclass
class SearchResult:
    query: ParsedQuery
    evidence: List[Evidence]
    listing: Optional[Tuple[List[DocRecord], int]] = None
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
        f = replace(filters or Filters())
        if q.loai_vb and not f.loai_vb:
            f.loai_vb = q.loai_vb
        if q.years and not (f.year_from or f.year_to):
            f.year_from, f.year_to = min(q.years), max(q.years)
        if q.huong_vb and not f.huong_vb:
            f.huong_vb = q.huong_vb
        keyword = listing_keywords(q)
        scope = scope if scope is not None else self.map_scope(q, f)
        if scope is not None and not scope.too_broad:
            from src.map.lookup import strip_matched
            f.doc_ids = sorted(scope.doc_ids)
            keyword = strip_matched(keyword, sorted(scope.matched_words))
        return self.store.list_documents(f, keyword=keyword, limit=limit)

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
        if self.reranker:
            top = self._rerank(q, top)[:want]

        parent_ids = [ev.chunk.parent_id for ev in top[: self.cfg.parent_expand]]
        parents = self.store.get_parents(list(dict.fromkeys(parent_ids)))
        for i, ev in enumerate(top, start=1):
            ev.rank = i
            if i <= self.cfg.parent_expand:
                ev.parent = parents.get(ev.chunk.parent_id)

        listing = self.list_documents(q, f, scope=scope) if q.listing else None
        return SearchResult(q, top, listing, degraded, (time.perf_counter() - started) * 1000, scope)

    def _retrieve(self, q: ParsedQuery, f: Filters, k: int, branches: Optional[Sequence[str]],
                  scope) -> Tuple[List[Evidence], List[str]]:
        """Xen kẽ kết quả trong phạm vi bản đồ (cả câu + phần chủ đề) với kết quả toàn kho. map_interleave=False: phạm vi
        bản đồ trước, chừa map_global_slots chỗ cho toàn kho, rồi bù cho đủ k."""
        degraded: List[str] = []
        top: List[Evidence] = []
        rank_q = q
        if scope is not None and scope.doc_ids and not scope.too_broad:
            rank_q = self._topic_query(q, scope)
            if self.cfg.map_interleave:
                scoped, degraded = self._both(q, rank_q, replace(f, doc_ids=sorted(scope.doc_ids)), k, branches)
                whole, failed = self._search(q, f, k, branches)
                mixed = [ev for pair in zip_longest(scoped, whole) for ev in pair if ev is not None]
                return self._merge([], mixed, k), list(dict.fromkeys(degraded + failed))
            keep = max(1, k - max(0, self.cfg.map_global_slots))
            top, degraded = self._both(q, rank_q, replace(f, doc_ids=sorted(scope.doc_ids)), keep, branches)
        if len(top) < k:
            more, failed = self._both(q, rank_q, f, k, branches)
            top = self._merge(top, more, k) if top else more[:k]   # không qua bản đồ: giữ nguyên một lượt tìm
            degraded = list(dict.fromkeys(degraded + failed))
        return top, degraded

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
