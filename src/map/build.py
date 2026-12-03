"""
Hanoi Metro AI Agent - Dựng bản đồ thực thể từ dữ liệu đã trích (không gọi API).

Nguồn: phần đầu/cuối văn bản đã bóc (cơ quan, số hiệu, kính gửi, nơi nhận, người ký), các bảng doc_fields /
doc_tasks của bước enrich và danh mục cố định (src.map.catalog). Mỗi cạnh văn bản — vai trò — thực thể ghi rõ nguồn:
  luat : quy tắc trên chữ đã bóc (độ tin cậy ghi ở do_tin_cay)
  ai   : chép từ gợi ý AI đã có (phòng chủ trì / phối hợp) – chỉ để tìm và hiển thị "do AI trích", không dùng phân quyền
Cạnh người duyệt sửa (duyet) không bị lần dựng sau ghi đè.

Cột lọc nhanh trên documents: huong (đến/đi/nội bộ), muc_nhay_cam (M0–M3, siết chặt tự động: có số CCCD → M3),
trang_thai_hieu_luc (lưu đệm từ quan hệ). muc_nhay_cam chỉ để lọc/hiển thị; quyền xem vẫn do doc_access quyết định.
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.indexing.models import DocRecord
from src.map.catalog import AliasMatcher, Catalog, auto_id, clean_name, keyword_scores, title_case_upper, unit_codes_in
from src.store.base import NGUON_AI, NGUON_DUYET, NGUON_LUAT, DocEntity, DocField, Entity, alias_key

logger = logging.getLogger("hanoi_metro.map")

MAP_VERSION = "ban-do-v1"
CHUNG = "CHUNG"
MENTION_TYPES = ("co_quan", "don_vi", "dia_diem", "tuyen", "du_an")
_RX_DE_BIET = re.compile(r"\(\s*(?:để|de)\s+([^)]*)\)", re.I)
_RX_LUU = re.compile(r"^\s*l[ưu]u\s*[:.]?", re.I)
_RX_NHU_TREN = re.compile(r"^\s*nh[ưu]\s+tr[êe]n\b", re.I)
_RX_PLACE_DATE = re.compile(r"(?m)^[\s*#_]*([A-ZĐÀ-Ỹ][^\d,\n|]{1,30}?),\s*ngày\s+\d")


@dataclass
class DocMap:
    entities: List[Entity] = field(default_factory=list)       # thực thể mới gom từ văn bản
    rule_edges: List[DocEntity] = field(default_factory=list)
    ai_edges: List[DocEntity] = field(default_factory=list)
    columns: Tuple[str, str, str] = ("", "", "")               # huong, muc_nhay_cam, trang_thai_hieu_luc


def _whole(matcher: AliasMatcher, name: str) -> Optional[str]:
    """Thực thể có cách viết trùng toàn bộ tên (không phải chỉ một phần)."""
    key = alias_key(name)
    hits = [eid for eid, k, _ in matcher.find(name) if k == key]
    return hits[0] if hits else None


# Tiêu đề văn bản bị bóc nhầm thành tên cơ quan ("BẢN GHI NHỚ HỢP TÁC" khớp từ khóa "ban "): không gom thành cơ quan
_RX_DOC_TITLE = re.compile(
    r"^(ban ghi nho|bien ban|thoa thuan|hop dong|quyet dinh|cong van|to trinh|thong bao|ke hoach|bao cao|giay moi|"
    r"phu luc|phieu trinh|de an|du thao|chuong trinh|ban sao|ban dang ky|ban tiep thu|ban so sanh|ban ke)\b")


def _agency(name: str) -> bool:
    from src.indexing.enrich import looks_like_agency
    return looks_like_agency(name) and not _RX_DOC_TITLE.match(alias_key(name))


class _Doc:
    """Gom cạnh của một văn bản (một cạnh cho mỗi (thực thể, vai trò); giữ cạnh đầu tiên)."""

    def __init__(self, cat: Catalog, matcher: AliasMatcher):
        self.cat, self.matcher = cat, matcher
        self.out = DocMap()
        self._seen: Dict[Tuple[str, str, str], DocEntity] = {}
        self._new: Dict[str, Entity] = {}

    def edge(self, eid: str, vai_tro: str, nguon: str = NGUON_LUAT, trang: Optional[int] = None, chi_tiet: str = "",
             tin_cay: str = "", phien_ban: str = MAP_VERSION) -> None:
        if not eid or (eid, vai_tro, nguon) in self._seen:
            return
        e = DocEntity(eid, vai_tro, chi_tiet, trang, nguon, tin_cay, phien_ban)
        self._seen[(eid, vai_tro, nguon)] = e
        (self.out.ai_edges if nguon == NGUON_AI else self.out.rule_edges).append(e)

    def has(self, eid: str) -> bool:
        return any(k[0] == eid for k in self._seen)

    def resolve(self, name: str, allow_new: bool = True) -> List[str]:
        """Tên cơ quan/đơn vị → thực thể: trùng danh mục; hoặc chứa tên trong danh mục; hoặc cơ quan mới."""
        name = clean_name(name)
        if len(alias_key(name)) < 2:
            return []
        if "duong sat ha noi" in alias_key(name) and "chi nhanh" not in alias_key(name):
            return [self.cat.company_id]
        whole = _whole(self.matcher, name)
        if whole:
            return [whole]
        if allow_new and _agency(name) and len(name) <= 120 and not self._denied(name):
            eid = auto_id("co_quan", name)
            if eid not in self._new:
                self._new[eid] = Entity(eid, "co_quan", title_case_upper(name), aliases=[name])
            return [eid]
        return [eid for eid in self.matcher.ids(name) if eid.startswith(("don_vi:", "co_quan:"))]

    def _denied(self, name: str) -> bool:
        """Tên cán bộ đã duyệt loại (config/map/khong_phai_co_quan.txt): không gom lại thành cơ quan."""
        if not self.cat.deny:
            return False
        from src.map.review import clean
        return alias_key(clean(name)) in self.cat.deny or alias_key(name) in self.cat.deny

    def new_entity(self, loai: str, name: str) -> str:
        eid = auto_id(loai, name)
        if eid not in self._new:
            self._new[eid] = Entity(eid, loai, name, aliases=[name])
        return eid

    def finish(self) -> DocMap:
        used = {k[0] for k in self._seen}
        self.out.entities = [e for eid, e in self._new.items() if eid in used]
        return self.out


def map_document(doc: DocRecord, fields: Dict[str, DocField], pages: Dict[int, str], labels: Sequence[str],
                 cat: Catalog, matcher: AliasMatcher) -> DocMap:
    from src.access.labels import has_personal_ids
    from src.indexing.enrich import issued_by_company

    d = _Doc(cat, matcher)
    first = min(pages) if pages else 1
    last = max(pages) if pages else 1
    huong = fields["huong_vb"].gia_tri if "huong_vb" in fields else ""

    # --- cơ quan ban hành (9), chủ quản (10), đơn vị trong số hiệu, cơ quan gửi (36)
    co_quan, don_vi = clean_name(doc.co_quan), clean_name(doc.don_vi)
    issuers: List[str] = []
    if co_quan and don_vi and alias_key(co_quan) != alias_key(don_vi):
        issuers = d.resolve(don_vi)
        joined = _whole(matcher, f"{co_quan} {don_vi}")
        if joined:                      # tên cơ quan xuống dòng: "ỦY BAN NHÂN DÂN" / "THÀNH PHỐ HÀ NỘI"
            issuers = [joined]
        elif issuers:
            for eid in d.resolve(co_quan):
                d.edge(eid, "chu_quan", trang=first, tin_cay="trung_binh")
        else:                           # dòng dưới không phải tên cơ quan (tiêu đề biểu mẫu…): lấy dòng trên
            issuers = d.resolve(co_quan)
    elif co_quan or don_vi:
        issuers = d.resolve(co_quan or don_vi)
    for eid in issuers:
        d.edge(eid, "ban_hanh", trang=first, tin_cay="cao")
        if huong == "den" and eid.startswith("co_quan:"):
            d.edge(eid, "gui", trang=first, tin_cay="trung_binh")
    if "/" in doc.so_hieu and issued_by_company(doc):
        for eid in unit_codes_in(doc.so_hieu.split("/", 1)[1], cat):
            d.edge(eid, "ban_hanh", trang=first, tin_cay="cao", chi_tiet=f"mã đơn vị trong số hiệu {doc.so_hieu}")

    # --- địa danh ban hành (11): "Hà Nội, ngày …"
    m = _RX_PLACE_DATE.search(pages.get(first, "")[:3000])
    if m and len(m.group(1).split()) <= 4:
        d.edge(d.new_entity("dia_diem", m.group(1).strip()), "dia_danh", trang=first, tin_cay="trung_binh")

    # --- nơi nhận (38), để biết (40), đơn vị soạn thảo (37)
    for name in doc.kinh_gui:
        for eid in d.resolve(name):
            d.edge(eid, "noi_nhan", trang=first, tin_cay="cao", chi_tiet="kính gửi")
    for item in doc.noi_nhan:
        if _RX_LUU.match(item):
            for eid in unit_codes_in(_RX_LUU.sub("", item), cat):
                d.edge(eid, "soan_thao", trang=last, tin_cay="trung_binh", chi_tiet=clean_name(item))
            continue
        if _RX_NHU_TREN.match(item):
            continue
        note = _RX_DE_BIET.search(item)
        role = "de_biet" if note else "noi_nhan"
        for eid in d.resolve(item):
            d.edge(eid, role, trang=last, tin_cay="cao", chi_tiet=f"để {note.group(1).strip()}" if note else "")

    # --- người ký (12, 13)
    if doc.nguoi_ky.strip():
        d.edge(d.new_entity("nguoi", " ".join(doc.nguoi_ky.split())), "nguoi_ky", trang=last, tin_cay="trung_binh")

    # --- dự án (mã tài liệu) và tuyến
    names = [doc.source_file.upper(), (doc.so_hieu or "").upper()]
    for eid, prefixes in cat.project_prefixes.items():
        if any(n.startswith(p) or (p.startswith("-") and p in n) for p in prefixes for n in names):
            d.edge(eid, "thuoc_du_an", tin_cay="cao", chi_tiet="tiền tố mã tài liệu")
    by_id = cat.by_id()
    header = " ".join([doc.title, doc.trich_yeu, doc.source_file])
    lines = {eid for eid in matcher.ids(header) if eid.startswith("tuyen:")}
    for e in d.out.rule_edges:
        if e.vai_tro == "thuoc_du_an":
            lines |= {_root_line(e.entity_id, by_id)}
        if e.vai_tro in ("ban_hanh", "noi_nhan", "soan_thao") and e.entity_id in cat.unit_line:
            lines.add(cat.unit_line[e.entity_id])
    for eid in sorted(x for x in lines if x):
        d.edge(eid, "thuoc_tuyen", tin_cay="trung_binh")

    # --- lĩnh vực (24, 25): từ khóa trên trích yếu / tên file
    scores = keyword_scores(f"{doc.trich_yeu} {doc.title}", cat.lv_keywords)
    if scores:
        d.edge(scores[0][0], "linh_vuc_chinh", tin_cay="thap", chi_tiet=f"{scores[0][1]} từ khóa")
        for eid, n in scores[1:4]:
            d.edge(eid, "linh_vuc_lien_quan", tin_cay="thap", chi_tiet=f"{n} từ khóa")

    # --- phòng chủ trì / phối hợp (70, 71): chép từ gợi ý AI đã có (nguồn ai)
    for truong, role in (("phong_chu_tri", "chu_tri"), ("phong_phoi_hop", "phoi_hop")):
        f = fields.get(truong)
        if not f or not f.gia_tri:
            continue
        for code in [c.strip() for c in f.gia_tri.split(";") if c.strip()]:
            eid = cat.unit_codes.get(code.upper())
            if eid:
                d.edge(eid, role, nguon=f.nguon, trang=f.trang, tin_cay=f.do_tin_cay,
                       phien_ban=f.phien_ban_bo_trich or MAP_VERSION)
    if not scores:
        chu_tri = [e.entity_id.split(":", 1)[1] for e in d.out.ai_edges if e.vai_tro == "chu_tri"]
        options = [lv for lv, units in cat.lv_units.items() if chu_tri and chu_tri[0] in units]
        if len(options) == 1:
            d.edge(options[0], "linh_vuc_chinh", nguon=NGUON_AI, tin_cay="thap", chi_tiet="suy từ phòng chủ trì (AI)")

    # --- nhắc tới (50, 51, 53, 54): tên trong danh mục xuất hiện trong nội dung
    for page, text in sorted(pages.items()):
        for eid in matcher.ids(text):
            loai = eid.split(":", 1)[0]
            if loai in MENTION_TYPES and eid != cat.company_id and not d.has(eid):
                d.edge(eid, "nhac_toi", trang=page, tin_cay="trung_binh")

    # --- cột lọc nhanh
    if has_personal_ids("\n".join(pages.values())):
        muc = "M3"
    elif doc.muc_mat > 0:
        muc = "M2"
    elif CHUNG in labels:
        muc = "M0"
    else:
        muc = "M1"
    status = fields["trang_thai_hieu_luc"].gia_tri if "trang_thai_hieu_luc" in fields else ""
    d.out.columns = (huong, muc, status)
    return d.finish()


def _root_line(eid: str, by_id: Dict[str, Entity]) -> str:
    """Tuyến gốc của một dự án (đi lên theo cha)."""
    seen = set()
    while eid and eid not in seen:
        seen.add(eid)
        if eid.startswith("tuyen:"):
            return eid
        eid = by_id[eid].cha_id if eid in by_id else ""
    return ""


def catalog_matcher(store, cat: Catalog) -> AliasMatcher:
    """Bộ nhận diện dùng khi dựng: tên trong danh mục + cách viết người duyệt đã thêm (ổn định giữa các lần dựng)."""
    keys = [(alias_key(a), e.entity_id) for e in cat.entities for a in [e.ten_chuan, *e.aliases]]
    return AliasMatcher(keys + store.entity_aliases(nguon=NGUON_DUYET))


def build_map(store, docs: Sequence[DocRecord], cat: Catalog,
              pages_fn: Optional[Callable[[object, str], Dict[int, str]]] = None) -> Counter:
    """Dựng (lại) bản đồ cho các văn bản: thực thể danh mục, thực thể gom từ văn bản, cạnh và cột lọc."""
    if pages_fn is None:
        from src.indexing.enrich import document_pages as pages_fn
    stats: Counter = Counter()
    stats["thuc_the_danh_muc"] = store.upsert_entities(cat.entities)
    matcher = catalog_matcher(store, cat)
    ids = [d.doc_id for d in docs]
    fields = store.doc_fields(ids, ["huong_vb", "trang_thai_hieu_luc", "phong_chu_tri", "phong_phoi_hop"])
    labels = store.access_labels(ids)
    columns = []
    for i, doc in enumerate(docs, 1):
        dm = map_document(doc, fields.get(doc.doc_id, {}), pages_fn(store, doc.doc_id), labels.get(doc.doc_id, []), cat, matcher)
        if dm.entities:
            store.upsert_entities(dm.entities)
            stats["luot_gom_thuc_the"] += len(dm.entities)
        store.set_doc_entities(doc.doc_id, dm.rule_edges, NGUON_LUAT)
        store.set_doc_entities(doc.doc_id, dm.ai_edges, NGUON_AI)
        stats["canh_luat"] += len(dm.rule_edges)
        stats["canh_ai"] += len(dm.ai_edges)
        stats["van_ban"] += 1
        columns.append((doc.doc_id, *dm.columns))
        if i % 500 == 0:
            logger.info(f"Bản đồ: {i}/{len(docs)} văn bản")
    store.set_doc_map_columns(columns)
    for _, _, muc, _ in columns:
        stats[f"muc_{muc}"] += 1
    stats["thuc_the_bo_vi_khong_con_canh"] = store.prune_entities()
    return stats
