"""
Hanoi Metro AI Agent - Tra bản đồ thực thể trước khi tìm kiếm.

Hai bước: (1) tên trong câu hỏi → thực thể (qua mọi cách viết đã biết: "Sở GTVT" = "Sở Giao thông vận tải");
(2) thực thể → văn bản theo vai trò (gồm cả thực thể con: "Tuyến 3" ra cả văn bản chỉ nhắc một ga của tuyến 3).
Nhiều thực thể trong cùng câu hỏi được giao nhau ("Sở GTVT gửi về Tuyến 3" = văn bản Sở GTVT ban hành VÀ thuộc tuyến 3).

Kết quả chỉ là PHẠM VI ƯU TIÊN cho bộ tìm kiếm lai: quyền xem vẫn do bộ lọc quyền áp ở mọi nhánh quyết định.
"""

import difflib
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.map.catalog import AliasMatcher
from src.store.base import Entity, alias_key

# Gợi ý vai trò từ chữ đứng ngay trước / sau tên (đã bỏ dấu)
_BEFORE = (
    (re.compile(r"(?:gui|kinh gui|gui cho|gui toi|gui den|gui ve)$"), ("noi_nhan", "de_biet")),
    (re.compile(r"(?:do|ban hanh boi|cua co quan)$"), ("ban_hanh", "chu_quan")),
    # "Văn bản của Sở Xây dựng", "công văn của Văn phòng": nơi ban hành / soạn thảo, không phải mọi văn bản nhắc tên
    (re.compile(r"(?:van ban|cong van|quyet dinh|thong bao|bao cao|to trinh|ke hoach|giay moi|cong dien|chi thi|huong dan) cua$"),
     ("ban_hanh", "chu_quan", "gui", "soan_thao")),
    (re.compile(r"(?:nguoi ky|ky boi|do ong|do ba)$"), ("nguoi_ky",)),
    (re.compile(r"(?:chu tri)$"), ("chu_tri",)),
    (re.compile(r"(?:phoi hop|phoi hop voi)$"), ("phoi_hop",)),
)
_AFTER = (
    (re.compile(r"^(?:gui|ban hanh|phat hanh)\b"), ("ban_hanh", "gui", "chu_quan")),
    (re.compile(r"^(?:ky)\b"), ("nguoi_ky",)),
    (re.compile(r"^(?:chu tri)\b"), ("chu_tri",)),
)
_ROLE_TYPES = {
    "ban_hanh": ("co_quan", "don_vi"), "chu_quan": ("co_quan",), "gui": ("co_quan",),
    "noi_nhan": ("co_quan", "don_vi"), "de_biet": ("co_quan", "don_vi"), "nguoi_ky": ("nguoi",),
    "chu_tri": ("don_vi",), "phoi_hop": ("don_vi",), "soan_thao": ("don_vi",),
}
_NOISE_TYPES = ("linh_vuc",)         # lĩnh vực chỉ nhận khi viết rõ "lĩnh vực …" (đã là cách viết duy nhất)
_NO_SUGGEST = ("linh_vuc", "nguoi")  # không gợi ý khi hỏi lại từ lạ: lĩnh vực không viết tắt, tên người dễ đoán bậy
SUGGEST_CUTOFF = 0.6


def compact_forms(key: str) -> List[str]:
    """Dạng viết liền và chữ cái đầu của một cách viết (đã bỏ dấu): "xi nghiep van hanh tuyen 2a" → xinghiep…, xnvht2a."""
    words = key.split()
    forms = ["".join(words)]
    if len(words) > 1:
        forms.append("".join(w if any(ch.isdigit() for ch in w) else w[0] for w in words))
    return forms


@dataclass
class MapHit:
    entity: Entity
    matched: str                      # cụm chữ khớp (đã bỏ dấu)
    roles: Optional[Tuple[str, ...]]  # None = mọi vai trò
    docs: int                         # số văn bản nối với thực thể (theo vai trò); đếm trên SQLite dừng ở 10 × max_docs


@dataclass
class MapScope:
    hits: List[MapHit]
    doc_ids: Set[str] = field(default_factory=set)
    too_broad: bool = False           # quá nhiều văn bản: không thu hẹp, chỉ ghi nhận

    @property
    def matched_words(self) -> Set[str]:
        return {w for h in self.hits for w in h.matched.split()}

    def describe(self, with_counts: bool = False) -> str:
        """Tên thực thể đã nhận. Số văn bản tính trên toàn kho (chưa lọc quyền) nên mặc định không hiện cho người hỏi."""
        parts = []
        for h in self.hits:
            role = f" ({', '.join(h.roles)})" if h.roles else ""
            parts.append(f"{h.entity.ten_chuan}{role}" + (f": {h.docs} văn bản" if with_counts else ""))
        return "; ".join(dict.fromkeys(parts))


class EntityMap:
    def __init__(self, store, company_id: str = "co_quan:DSHN", max_docs: int = 1500, reload_seconds: float = 300.0,
                 related: Optional[Dict[str, Sequence[str]]] = None):
        """related: thực thể → thực thể đi kèm khi hỏi không kèm vai trò, ví dụ đơn vị vận hành → tuyến của nó
        ("Xí nghiệp 2A" gồm cả văn bản về tuyến 2A, ga và depot tuyến 2A: config/map/thuc_the.yaml, tuyen_cua_don_vi)."""
        self.store = store
        self.company_id = company_id
        self.max_docs = max_docs
        self.reload_seconds = reload_seconds
        self.related = {k: list(v) for k, v in (related or {}).items()}
        self._matcher: Optional[AliasMatcher] = None
        self._forms: Optional[List[Tuple[str, str]]] = None
        self._loaded = 0.0
        self._lock = threading.Lock()

    def matcher(self) -> AliasMatcher:
        with self._lock:
            if self._matcher is None or time.monotonic() - self._loaded > self.reload_seconds:
                self._matcher = AliasMatcher(self.store.entity_aliases())
                self._forms = None
                self._loaded = time.monotonic()
            return self._matcher

    def reload(self) -> None:
        with self._lock:
            self._matcher = None
            self._forms = None

    def knows(self, key: str) -> bool:
        """Cụm (đã bỏ dấu) có là một cách viết đã biết của thực thể nào không."""
        return " ".join(key.split()) in self.matcher()

    def suggest(self, term: str, limit: int = 3) -> List[Entity]:
        """Thực thể có cách viết gần giống một từ lạ ("XNVH2A" ~ "xnvht2a" của Xí nghiệp Vận hành Tuyến 2A)."""
        target = "".join(alias_key(term).split())
        if not target or limit <= 0:
            return []
        self.matcher()
        with self._lock:
            if self._forms is None:
                self._forms = [(form, eid) for key, eid in self.store.entity_aliases()
                               if eid != self.company_id and eid.split(":", 1)[0] not in _NO_SUGGEST
                               for form in compact_forms(key)]
            forms = self._forms
        best: Dict[str, float] = {}
        sm = difflib.SequenceMatcher(autojunk=False)
        sm.set_seq2(target)
        for form, eid in forms:
            sm.set_seq1(form)
            if sm.real_quick_ratio() < SUGGEST_CUTOFF or sm.quick_ratio() < SUGGEST_CUTOFF:
                continue
            score = sm.ratio()
            if score >= SUGGEST_CUTOFF and score > best.get(eid, 0.0):
                best[eid] = score
        ranked = sorted(best, key=lambda e: (-best[e], e))[:limit]
        entities = self.store.entities(ranked)
        return [entities[e] for e in ranked if e in entities]

    def resolve(self, text: str) -> List[Tuple[str, str, Optional[Tuple[str, ...]]]]:
        """→ [(entity_id, cụm khớp, vai trò gợi ý)] cho các tên trong câu (bỏ Công ty và lĩnh vực)."""
        words = alias_key(text).split()
        out = []
        for eid, key, pos in self.matcher().find(text):
            if eid == self.company_id or (eid.split(":", 1)[0] in _NOISE_TYPES and not key.startswith("linh vuc")):
                continue
            if eid.startswith("dia_diem:auto-"):   # địa danh dòng "Hà Nội, ngày…": có ở gần như mọi văn bản, không phân biệt
                continue
            before = " ".join(words[max(0, pos - 3):pos])
            after = " ".join(words[pos + len(key.split()):pos + len(key.split()) + 2])
            roles = next((r for rx, r in _BEFORE if rx.search(before)), None) or \
                next((r for rx, r in _AFTER if rx.search(after)), None)
            if roles:      # "gửi về Tuyến 3": tuyến không thể là nơi nhận → bỏ gợi ý, tìm theo mọi vai trò
                roles = tuple(r for r in roles if eid.split(":", 1)[0] in _ROLE_TYPES.get(r, ())) or None
            out.append((eid, key, roles))
        return out

    def scope(self, text: str) -> Optional[MapScope]:
        found = self.resolve(text)
        if not found:
            return None
        entities = self.store.entities([eid for eid, _, _ in found])
        found = [(eid, key, roles) for eid, key, roles in found if eid in entities]
        if not found:
            return None
        # cùng một cụm chữ có thể ứng với nhiều thực thể (trùng tên): hợp trong nhóm, giao giữa các nhóm
        if hasattr(self.store, "docs_for_entity_groups"):
            return self._scope_sql(found, entities)
        hits: List[MapHit] = []
        groups: Dict[str, Set[str]] = {}
        for eid, key, roles in found:
            docs = self.store.docs_for_entities(self._with_related(eid, roles), vai_tro=list(roles) if roles else None)
            hits.append(MapHit(entities[eid], key, roles, len(docs)))
            groups.setdefault(key, set()).update(docs)
        doc_ids: Optional[Set[str]] = None
        for ids in groups.values():
            doc_ids = set(ids) if doc_ids is None else doc_ids & ids
        doc_ids = doc_ids or set()
        too_broad = len(doc_ids) > self.max_docs
        return MapScope(hits, set() if too_broad else doc_ids, too_broad=too_broad)

    def _scope_sql(self, found, entities: Dict[str, Entity]) -> MapScope:
        """Giao ngay trong kho: đếm từng thực thể (có giới hạn), chạy từ nhóm nhỏ nhất, lấy tối đa max_docs + 1 văn bản."""
        hits: List[MapHit] = []
        groups: Dict[str, List[Tuple[str, Optional[Tuple[str, ...]]]]] = {}
        size: Dict[str, int] = {}
        cap = self.max_docs * 10          # chỉ cần biết nhóm nào nhỏ hơn: không đếm hết thực thể rất lớn
        for eid, key, roles in found:
            ids = self.store.expand_entities(self._with_related(eid, roles))
            role_list = list(roles) if roles else None
            n = self.store.count_docs_for_entities(ids, vai_tro=role_list, descendants=False, cap=cap)
            hits.append(MapHit(entities[eid], key, roles, n))
            groups.setdefault(key, []).append((ids, role_list))
            size[key] = size.get(key, 0) + n
        ordered = [groups[k] for k in sorted(groups, key=lambda k: size[k])]
        rows = self.store.docs_for_entity_groups(ordered, descendants=False, limit=self.max_docs + 1)
        too_broad = len(rows) > self.max_docs
        return MapScope(hits, set() if too_broad else set(rows), too_broad=too_broad)

    def _with_related(self, eid: str, roles: Optional[Tuple[str, ...]]) -> List[str]:
        """Có gợi ý vai trò ("do XN2A ban hành") thì chỉ tính đúng thực thể đó; tuyến không có vai trò ban hành/nhận."""
        return [eid] if roles else [eid, *self.related.get(eid, ())]

    def lookup(self, name: str, limit: int = 10) -> List[Dict]:
        """Tra một tên (cho agent / dòng lệnh): thực thể khớp + số văn bản theo vai trò."""
        ids = self.store.find_entities(name) or [eid for eid, _, _ in self.resolve(name)]
        entities = self.store.entities(ids[:limit])
        return [{"entity_id": e.entity_id, "loai": e.loai, "ten": e.ten_chuan, "ma": e.ma, "cha": e.cha_id,
                 "van_ban_theo_vai_tro": self.store.entity_doc_counts(e.entity_id)} for e in entities.values()]


# Chữ chỉ vai trò / chung chung: đã được bản đồ xử lý, không dùng làm từ khóa lọc thêm khi liệt kê
_ROLE_WORDS = {"van", "ban", "hanh", "gui", "kinh", "cho", "toi", "den", "ve", "do", "boi", "ky", "nguoi",
               "chu", "tri", "phoi", "hop", "voi", "cua", "lien", "quan", "nhac"}


def unit_lines(map_dir) -> Dict[str, List[str]]:
    """Đơn vị vận hành → tuyến của nó (thuc_the.yaml, tuyen_cua_don_vi): {"don_vi:XN2": ["tuyen:T2A"]}."""
    from pathlib import Path
    import yaml
    path = Path(map_dir) / "thuc_the.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {f"don_vi:{u}": [f"tuyen:{t}"] for u, t in (raw.get("tuyen_cua_don_vi") or {}).items() if u and t}


def strip_phrases(text: str, phrases: Sequence[str]) -> str:
    """Bỏ các cụm tên đã khớp bản đồ (dạng bỏ dấu, theo đúng thứ tự từ) và chữ nối đứng ngay trước nó ("của", "gửi"),
    giữ phần chủ đề: "Hiện trạng hạ tầng truyền dẫn của xí nghiệp 2A" → "Hiện trạng hạ tầng truyền dẫn"."""
    words = text.split()
    keys = [alias_key(w) for w in words]
    drop = [False] * len(words)
    for phrase in sorted({p for p in phrases if p}, key=lambda p: -len(p.split())):
        target = phrase.split()
        flat: List[Tuple[int, str]] = [(i, part) for i, k in enumerate(keys) for part in k.split()]
        for s in range(len(flat) - len(target) + 1):
            if [p for _, p in flat[s:s + len(target)]] == target:
                idx = sorted({flat[j][0] for j in range(s, s + len(target))})
                for i in idx:
                    drop[i] = True
                j = idx[0] - 1
                while j >= 0 and keys[j] in _ROLE_WORDS and not drop[j]:
                    drop[j] = True
                    j -= 1
    return " ".join(w for w, d in zip(words, drop) if not d)


def strip_matched(keywords: str, words: Sequence[str]) -> str:
    """Bỏ các từ đã được bản đồ xử lý (tên thực thể, chữ chỉ vai trò) khỏi từ khóa liệt kê."""
    drop = set(words) | _ROLE_WORDS
    return " ".join(w for w in keywords.split() if alias_key(w) not in drop)
