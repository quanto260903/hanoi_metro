"""Rà soát cơ quan tự gom (src/map/review.py): gợi ý gộp/loại, áp quyết định đã duyệt, không gom lại tên đã loại."""
from openpyxl import load_workbook

from src.map import review
from src.map.build import build_map
from src.store.base import Entity, Filters
from test_map import catalog, ids, put  # noqa: F401


def test_suggestions_merge_same_agency_and_drop_titles():
    ents = [("co_quan:UBND_HN", "UBND thành phố Hà Nội"), ("co_quan:auto-1", "Ủy ban nhân dân Thành phố"),
            ("co_quan:auto-2", "BỘ Khoa học và Công nghệ"), ("co_quan:auto-3", "SỞ Khoa học và Công nghệ"),
            ("co_quan:auto-4", "Đ/c Giám đốc Sở"), ("co_quan:auto-5", "PCT UBND TP Trương Việt Dũng; b/c)"),
            ("co_quan:auto-6", "Sở Tài chính HN"), ("co_quan:auto-7", "Sở Tài chính Hà Nội")]
    counts = {"co_quan:UBND_HN": 2000, "co_quan:auto-1": 18, "co_quan:auto-2": 7, "co_quan:auto-3": 12,
              "co_quan:auto-4": 222, "co_quan:auto-5": 48, "co_quan:auto-6": 6, "co_quan:auto-7": 700}
    rows = {s.src_id: s for s in review.suggest(ents, counts, ["co_quan:UBND_HN"])}
    assert (rows["co_quan:auto-1"].action, rows["co_quan:auto-1"].dst_id) == ("gop", "co_quan:UBND_HN")
    assert (rows["co_quan:auto-6"].action, rows["co_quan:auto-6"].dst_id) == ("gop", "co_quan:auto-7")
    assert "co_quan:auto-2" not in rows                               # Bộ không gộp vào Sở
    assert rows["co_quan:auto-4"].action == rows["co_quan:auto-5"].action == "loai"
    assert "co_quan:UBND_HN" not in rows                              # danh mục chuẩn không bị gợi ý


def test_apply_reviewed_workbook_and_denied_names_stay_out(store, catalog, tmp_path):  # noqa: F811
    put(store, ids(1), ["Kính gửi Đ/c Giám đốc Sở."], so_hieu="1/CV-ĐSHN", co_quan="CÔNG TY TNHH MTV ĐƯỜNG SẮT HÀ NỘI",
        kinh_gui=["Đ/c Giám đốc Sở", "Sở Tài chính HN"], nam=2026, loai_vb="CV")
    build_map(store, store.list_documents(Filters())[0], catalog)
    auto = {e.ten_chuan: e.entity_id for e in store.entities(loai=["co_quan"]).values() if "auto-" in e.entity_id}
    assert "Đ/c Giám đốc Sở" in auto
    store.upsert_entities([Entity("co_quan:auto-tc", "co_quan", "Sở Tài chính Hà Nội", aliases=["Sở Tài chính Hà Nội"])])
    rows = [review.Suggestion(auto["Đ/c Giám đốc Sở"], "Đ/c Giám đốc Sở", 1, "loai", confidence="cao"),
            review.Suggestion(auto["Sở Tài chính HN"], "Sở Tài chính HN", 1, "gop", "co_quan:auto-tc", "Sở Tài chính Hà Nội")]
    path = tmp_path / "ra_soat.xlsx"
    review.write_xlsx(path, rows)
    wb = load_workbook(path)
    ws = wb["Rà soát"]
    for r in range(2, ws.max_row + 1):                                 # cán bộ duyệt: điền cột Quyết định
        ws.cell(row=r, column=9, value="gộp" if ws.cell(row=r, column=4).value == "Gộp" else "loại")
    wb.save(path)
    decisions = review.read_decisions(path)
    assert sorted(d[0] for d in decisions) == ["gop", "loai"]
    for kind, src, other in decisions:
        if kind == "gop":
            store.merge_entities(src, other, "duyet@vidu.vn")
        else:
            store.retire_entity(src, "duyet@vidu.vn")
    map_dir = tmp_path / "map"
    map_dir.mkdir()
    review.add_deny(map_dir, ["Đ/c Giám đốc Sở"])
    assert review.load_deny(map_dir) == {"d c giam doc so"}
    live = store.entities(loai=["co_quan"])
    assert auto["Đ/c Giám đốc Sở"] not in live and auto["Sở Tài chính HN"] not in live
    catalog.deny = review.load_deny(map_dir)                           # dựng lại: tên đã loại không bị gom lại
    try:
        build_map(store, store.list_documents(Filters())[0], catalog)
    finally:
        catalog.deny = set()
    names = {e.ten_chuan for e in store.entities(loai=["co_quan"]).values()}
    assert "Đ/c Giám đốc Sở" not in names
