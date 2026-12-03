"""
Hanoi Metro AI Agent - Danh mục thực thể cố định và bộ nhận diện tên.

Danh mục: phòng ban (config/access/phong_ban.yaml), 17 lĩnh vực (config/map/linh_vuc.yaml), tuyến, dự án, ga/depot
và cơ quan hay gặp (config/map/thuc_the.yaml). Đổi tên, thêm cách viết hay đổi đơn vị đầu mối chỉ sửa các file này
rồi chạy lại `python -m src.map dung` (không gọi API, không nhúng lại văn bản).

Bộ nhận diện (AliasMatcher) so khớp theo dãy từ đã bỏ dấu, ưu tiên cụm dài nhất, nên "Sở Giao thông vận tải Hà Nội"
không bị nhận thành "Sở Giao thông vận tải" + "Hà Nội". Tên một từ chỉ được nhận khi đủ đặc trưng (XN3, TCNS, KHDA);
mã ngắn như VP, KD, BDH không được nhận trong nội dung vì trùng nghĩa khác.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import yaml

from src.store.base import Entity, alias_key

MAX_ALIAS_WORDS = 12


def entity_id(loai: str, ma: str) -> str:
    return f"{loai}:{ma}"


def auto_id(loai: str, name: str) -> str:
    """Khóa ổn định cho thực thể gom tự động từ văn bản (cùng tên bỏ dấu → cùng khóa)."""
    return f"{loai}:auto-{hashlib.md5(alias_key(name).encode()).hexdigest()[:10]}"


# Từ chung chỉ loại tổ chức / phương hướng: một tên gọi CHỈ gồm các từ này ("cong ty", "tap doan", "uy ban nhan dan")
# khớp với mọi câu nhắc tới một công ty bất kỳ – thực thể tự gom từ OCR hay mang những tên như vậy.
GENERIC_WORDS = {"cong", "ty", "tap", "doan", "ngan", "hang", "lien", "danh", "co", "phan", "tnhh", "mtv", "to", "chuc",
                 "don", "vi", "uy", "ban", "nhan", "dan", "so", "bo", "cuc", "tong", "dong", "tay", "nam", "bac", "trung"}
# Một âm tiết tiếng Việt (đã bỏ dấu): "dong" là cả Đông, đồng, động… nên một chữ như vậy không đủ đặc trưng.
# Mã viết tắt (tcns, khda, vtqlpt, atcl) không phải âm tiết nên vẫn được nhận.
_RX_SYLLABLE = re.compile(r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?[aeiouy]{1,3}(ng|nh|ch|[cmnpt])?$")


def distinctive(key: str) -> bool:
    """Cách viết đủ đặc trưng để nhận trong câu chữ: từ 2 từ trở lên, hoặc một từ ≥ 4 ký tự / có chữ số (xn3, tcns).
    Không nhận: tên chỉ gồm từ chung (GENERIC_WORDS), tên một chữ là một âm tiết tiếng Việt thông thường."""
    words = key.split()
    if not words or all(w in GENERIC_WORDS for w in words):
        return False
    if len(words) >= 2:
        return True
    w = words[0]
    if any(ch.isdigit() for ch in w):
        return len(w) >= 3
    return len(w) >= 4 and not _RX_SYLLABLE.match(w)


@dataclass
class Catalog:
    entities: List[Entity] = field(default_factory=list)
    lv_keywords: Dict[str, List[str]] = field(default_factory=dict)      # entity_id lĩnh vực → từ khóa (khóa bỏ dấu)
    lv_units: Dict[str, List[str]] = field(default_factory=dict)         # entity_id lĩnh vực → mã đơn vị đầu mối
    unit_codes: Dict[str, str] = field(default_factory=dict)             # mã trong số hiệu / dòng "Lưu" → entity_id đơn vị
    project_prefixes: Dict[str, List[str]] = field(default_factory=dict) # entity_id dự án → tiền tố mã tài liệu
    unit_line: Dict[str, str] = field(default_factory=dict)              # entity_id đơn vị → entity_id tuyến
    company_id: str = entity_id("co_quan", "DSHN")
    deny: set = field(default_factory=set)                              # tên đã duyệt loại (khong_phai_co_quan.txt)

    def by_id(self) -> Dict[str, Entity]:
        return {e.entity_id: e for e in self.entities}


def load_catalog(map_dir: Path, departments: Dict[str, object]) -> Catalog:
    """departments: AccessPolicy.departments (mã → Department có name, aliases = mã trong số hiệu)."""
    cat = Catalog()
    raw = _yaml(map_dir / "thuc_the.yaml")
    extra_unit_aliases = raw.get("bi_danh_don_vi", {}) or {}
    for code, dept in departments.items():
        eid = entity_id("don_vi", code)
        aliases = [code, *sorted(getattr(dept, "aliases", ()) or ()), *(extra_unit_aliases.get(code) or [])]
        cat.entities.append(Entity(eid, "don_vi", getattr(dept, "name", code), code, cat.company_id, aliases=aliases))
        for c in [code, *(getattr(dept, "aliases", ()) or ())]:
            cat.unit_codes[str(c).upper()] = eid

    for code, item in (_yaml(map_dir / "linh_vuc.yaml").get("linh_vuc", {}) or {}).items():
        eid = entity_id("linh_vuc", code)
        cat.entities.append(Entity(eid, "linh_vuc", item.get("ten", code), code, aliases=[f"lĩnh vực {item.get('ten', code)}"]))
        cat.lv_keywords[eid] = [k for k in (alias_key(str(x)) for x in item.get("tu_khoa", []) or []) if k]
        cat.lv_units[eid] = [str(u) for u in item.get("don_vi", []) or []]

    for loai in ("co_quan", "tuyen", "du_an", "dia_diem"):
        for item in raw.get(loai, []) or []:
            eid = entity_id(loai, item["ma"])
            parent = item.get("cha") or ""
            if parent:
                parent = next((entity_id(t, parent) for t in ("tuyen", "du_an", "co_quan") if any(
                    x.get("ma") == parent for x in raw.get(t, []) or [])), "")
            cat.entities.append(Entity(eid, loai, item["ten"], item["ma"], parent, aliases=list(item.get("bi_danh", []) or [])))
            if loai == "du_an":
                cat.project_prefixes[eid] = [str(p).upper() for p in item.get("tien_to", []) or []]
    for unit, line in (raw.get("tuyen_cua_don_vi", {}) or {}).items():
        cat.unit_line[entity_id("don_vi", unit)] = entity_id("tuyen", line)
    from src.map.review import load_deny
    cat.deny = load_deny(map_dir)
    return cat


def _yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


class AliasMatcher:
    """Tìm tên thực thể trong một đoạn chữ: dãy từ bỏ dấu, khớp cụm dài nhất, không chồng lấn."""

    def __init__(self, aliases: Iterable[Tuple[str, str]], only_distinctive: bool = True):
        self._index: Dict[str, List[str]] = {}
        self._longest = 1
        for key, eid in aliases:
            key = " ".join(key.split())
            if not key or (only_distinctive and not distinctive(key)):
                continue
            ids = self._index.setdefault(key, [])
            if eid not in ids:
                ids.append(eid)
            self._longest = max(self._longest, min(len(key.split()), MAX_ALIAS_WORDS))

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def find(self, text: str) -> List[Tuple[str, str, int]]:
        """→ [(entity_id, cụm khớp, vị trí từ)] theo thứ tự xuất hiện."""
        words = alias_key(text).split()
        out: List[Tuple[str, str, int]] = []
        i = 0
        while i < len(words):
            for n in range(min(self._longest, len(words) - i), 0, -1):
                key = " ".join(words[i:i + n])
                if key in self._index:
                    out += [(eid, key, i) for eid in self._index[key]]
                    i += n
                    break
            else:
                i += 1
        return out

    def ids(self, text: str) -> List[str]:
        return list(dict.fromkeys(eid for eid, _, _ in self.find(text)))


def keyword_scores(text: str, keywords: Dict[str, Sequence[str]]) -> List[Tuple[str, int]]:
    """Điểm từ khóa theo lĩnh vực (số từ khóa khác nhau xuất hiện), giảm dần; chỉ lĩnh vực có điểm > 0."""
    hay = f" {alias_key(text)} "
    scores = [(eid, sum(1 for k in kws if f" {k} " in hay)) for eid, kws in keywords.items()]
    return sorted((s for s in scores if s[1] > 0), key=lambda s: -s[1])


def clean_name(name: str) -> str:
    """Bỏ phần chú thích trong ngoặc, dấu câu cuối, khoảng trắng thừa: "Sở GTVT (để b/c);" → "Sở GTVT"."""
    name = re.sub(r"\([^)]*\)", " ", name)
    return " ".join(name.split()).strip(" ;,.:-–")


def title_case_upper(name: str) -> str:
    """Tên viết hoa toàn bộ ở tiêu đề văn bản → viết hoa chữ đầu mỗi từ (giữ mã viết tắt ngắn)."""
    if not name.isupper():
        return name
    return " ".join(w if (len(w) <= 4 and not any(ch in "AEIOUY" for ch in w[1:])) else w.capitalize() for w in name.split())


def unit_codes_in(text: str, catalog: Catalog) -> List[str]:
    """Mã đơn vị trong một chuỗi mã (dòng "Lưu: VT, KHDA, Ng.15b", đuôi số hiệu "-ATCL")."""
    tokens = re.split(r"[\s,;/.\-]+", text.upper())
    return list(dict.fromkeys(catalog.unit_codes[t] for t in tokens if t in catalog.unit_codes))
