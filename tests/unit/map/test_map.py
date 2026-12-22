"""Bản đồ thực thể (src.map): mọi văn bản ở đây là dữ liệu giả."""

from typing import Optional

import pytest

from src.map.build import build_map, map_document
from src.map.catalog import AliasMatcher
from src.map.lookup import EntityMap, strip_phrases, unit_lines
from src.retrieval.engine import SearchConfig, SearchEngine
from src.store.base import NGUON_AI, NGUON_DUYET, NGUON_LUAT, AccessScope, DocEntity, DocField, Filters, alias_key
from src.text.abbrev import AbbreviationDictionary

from conftest import ids, put



GTVT_CV = dict(
    so_hieu="1234/SGTVT-QLĐS", ngay_ban_hanh="2024-05-06", nam=2024, loai_vb="CV",
    co_quan="UBND THÀNH PHỐ HÀ NỘI", don_vi="SỞ GIAO THÔNG VẬN TẢI",
    trich_yeu="V/v kiểm tra an toàn chạy tàu Tuyến 3",
    kinh_gui=["Công ty TNHH MTV Đường sắt Hà Nội", "Xí nghiệp Vận hành Tuyến 3"],
    noi_nhan=["Như trên;", "Phòng ATCL (để biết);", "Lưu: VT, KHDA."],
    nguoi_ky="Trần Văn Giả",
)


# ---------------------------------------------------------------------- danh mục, nhận diện tên
def test_catalog_has_units_fields_lines_and_parents(catalog):
    by_id = catalog.by_id()
    assert {"don_vi:XN3", "don_vi:KHDA", "linh_vuc:LV12", "tuyen:T3", "du_an:DA_T3", "dia_diem:G3_CAUGIAY"} <= set(by_id)
    assert len([e for e in catalog.entities if e.loai == "linh_vuc"]) == 17
    assert by_id["dia_diem:G3_CAUGIAY"].cha_id == "tuyen:T3"
    assert by_id["du_an:DA_T3_DOANTAU"].cha_id == "du_an:DA_T3"
    assert catalog.unit_codes["VT&QLPT"] == "don_vi:VTQLPT"


def test_matcher_prefers_longest_and_skips_short_codes():
    m = AliasMatcher([(alias_key("Sở Giao thông vận tải"), "co_quan:A"), (alias_key("Sở Giao thông vận tải Hà Nội"), "co_quan:B"),
                      ("vp", "don_vi:VP"), ("xn3", "don_vi:XN3")])
    assert m.ids("gửi Sở Giao thông vận tải Hà Nội, VP và XN3") == ["co_quan:B", "don_vi:XN3"]


# ---------------------------------------------------------------------- dựng cạnh cho một văn bản
def test_map_document_roles(store, catalog):
    doc = put(store, ids(1), ["Hà Nội, ngày 06 tháng 5 năm 2024\nKiểm tra tại ga Cầu Giấy và depot Nhổn.",
                              "Đề nghị Ban Quản lý đường sắt đô thị phối hợp."], **GTVT_CV)
    from src.map.build import catalog_matcher
    dm = map_document(doc, {"huong_vb": DocField("huong_vb", "den")}, {1: store.get_document_chunks(doc.doc_id)[0].text,
                      2: store.get_document_chunks(doc.doc_id)[1].text}, [], catalog, catalog_matcher(store, catalog))
    edges = {(e.entity_id, e.vai_tro) for e in dm.rule_edges}
    assert ("co_quan:SO_GTVT_HN", "ban_hanh") in edges and ("co_quan:SO_GTVT_HN", "gui") in edges
    assert ("co_quan:UBND_HN", "chu_quan") in edges
    assert ("co_quan:DSHN", "noi_nhan") in edges and ("don_vi:XN3", "noi_nhan") in edges
    assert ("don_vi:ATCL", "de_biet") in edges and ("don_vi:KHDA", "soan_thao") in edges
    assert ("tuyen:T3", "thuoc_tuyen") in edges
    assert ("dia_diem:G3_CAUGIAY", "nhac_toi") in edges and ("dia_diem:D3_NHON", "nhac_toi") in edges
    assert ("co_quan:BQL_DSDT", "nhac_toi") in edges
    assert any(e.vai_tro == "nguoi_ky" for e in dm.rule_edges) and any(e.loai == "nguoi" for e in dm.entities)
    assert any(e.vai_tro == "dia_danh" for e in dm.rule_edges)
    assert any(e.vai_tro == "linh_vuc_chinh" and e.entity_id == "linh_vuc:LV09" for e in dm.rule_edges)
    assert dm.columns == ("den", "M1", "")


def test_agency_name_split_over_two_header_lines(store, catalog):
    from src.map.build import catalog_matcher
    doc = put(store, ids(5), ["x"], so_hieu="9/UBND-ĐT", co_quan="ỦY BAN NHÂN DÂN", don_vi="THÀNH PHỐ HÀ NỘI", trich_yeu="V/v giả")
    dm = map_document(doc, {}, {1: "x"}, [], catalog, catalog_matcher(store, catalog))
    assert [(e.entity_id, e.vai_tro) for e in dm.rule_edges if e.vai_tro in ("ban_hanh", "chu_quan")] == [("co_quan:UBND_HN", "ban_hanh")]
    assert dm.entities == []


def test_unknown_agency_becomes_new_entity_and_ai_edges_stay_ai(store, catalog):
    doc = put(store, ids(2), ["Nội dung."], so_hieu="5/CV-ABC", co_quan="CÔNG TY CỔ PHẦN GIẢ LẬP XYZ", trich_yeu="V/v giả")
    from src.map.build import catalog_matcher
    fields = {"phong_chu_tri": DocField("phong_chu_tri", "TCKT", NGUON_AI, 1, "", "ai-v8")}
    dm = map_document(doc, fields, {1: "Nội dung."}, [], catalog, catalog_matcher(store, catalog))
    new = [e for e in dm.entities if e.loai == "co_quan"]
    assert len(new) == 1 and new[0].entity_id.startswith("co_quan:auto-")
    assert [(e.entity_id, e.vai_tro, e.nguon) for e in dm.ai_edges][0] == ("don_vi:TCKT", "chu_tri", NGUON_AI)
    assert not any(e.vai_tro == "chu_tri" for e in dm.rule_edges)


def test_personal_ids_make_m3_and_chung_makes_m0(store, catalog):
    from src.map.build import catalog_matcher
    m = catalog_matcher(store, catalog)
    a = put(store, ids(3), ["Danh sách: Nguyễn Giả, số căn cước 001203004005"], trich_yeu="Danh sách")
    b = put(store, ids(4), ["Thông báo chung"], trich_yeu="Thông báo")
    assert map_document(a, {}, {1: "Danh sách: Nguyễn Giả, số căn cước 001203004005"}, ["CHUNG"], catalog, m).columns[1] == "M3"
    assert map_document(b, {}, {1: "Thông báo chung"}, ["CHUNG"], catalog, m).columns[1] == "M0"


# ---------------------------------------------------------------------- bảng, nguồn, gộp, xóa
def test_build_map_writes_tables_and_columns(store, catalog):
    put(store, ids(1), ["Kiểm tra tại ga Cầu Giấy."], **GTVT_CV)
    store.set_doc_fields(ids(1), [DocField("huong_vb", "den")])
    stats = build_map(store, store.list_documents(Filters())[0], catalog)
    assert stats["van_ban"] == 1 and stats["canh_luat"] > 5
    assert store.doc_map_columns([ids(1)])[ids(1)]["huong"] == "den"
    assert store.find_entities("Sở GTVT") == ["co_quan:SO_GTVT_HN"]
    assert "ban_hanh" in store.entity_doc_counts("co_quan:SO_GTVT_HN")
    # nạp lại văn bản (vd tăng phiên bản bộ chia đoạn) không xóa cột bản đồ
    put(store, ids(1), ["Kiểm tra tại ga Cầu Giấy."], **GTVT_CV)
    assert store.doc_map_columns([ids(1)])[ids(1)]["huong"] == "den"


def test_reviewed_edge_survives_rebuild_and_delete_removes_edges(store, catalog):
    put(store, ids(1), ["x"], **GTVT_CV)
    store.upsert_entities(catalog.entities)
    store.set_doc_entities(ids(1), [DocEntity("don_vi:XN3", "noi_nhan", "người duyệt sửa", nguon=NGUON_DUYET)], NGUON_DUYET)
    build_map(store, store.list_documents(Filters())[0], catalog)
    edge = [e for e in store.doc_entities([ids(1)]) if (e.entity_id, e.vai_tro) == ("don_vi:XN3", "noi_nhan")]
    assert len(edge) == 1 and edge[0].nguon == NGUON_DUYET
    store.delete_document(ids(1))
    assert store.doc_entities([ids(1)]) == []


def test_merge_moves_aliases_and_edges(store, catalog):
    put(store, ids(1), ["x"], **GTVT_CV)
    build_map(store, store.list_documents(Filters())[0], catalog)
    store.upsert_entities([type(catalog.entities[0])("co_quan:auto-x", "co_quan", "Sở GTVT HN cũ", aliases=["Sở GTVT HN cũ"])])
    store.set_doc_entities(ids(1), [DocEntity("co_quan:auto-x", "de_biet")], NGUON_LUAT)
    store.merge_entities("co_quan:auto-x", "co_quan:SO_GTVT_HN", "duyet@vidu.vn")
    assert store.find_entities("Sở GTVT HN cũ") == ["co_quan:SO_GTVT_HN"]
    assert "co_quan:auto-x" not in store.entities()
    assert any(e.entity_id == "co_quan:SO_GTVT_HN" and e.vai_tro == "de_biet" for e in store.doc_entities([ids(1)]))


# ---------------------------------------------------------------------- tra bản đồ, tìm kiếm
@pytest.fixture
def mapped(store, catalog):
    put(store, ids(1), ["Kiểm tra an toàn chạy tàu tại ga Cầu Giấy."], **GTVT_CV)
    put(store, ids(2), ["Kế hoạch bảo dưỡng đoàn tàu tại depot Phú Lương."], so_hieu="10/KH-ĐSHN", co_quan="CÔNG TY TNHH MTV ĐƯỜNG SẮT HÀ NỘI",
        trich_yeu="Kế hoạch bảo dưỡng đoàn tàu Tuyến 2A", kinh_gui=["Xí nghiệp Vận hành Tuyến 2A"], nam=2024, loai_vb="KH")
    put(store, ids(3), ["Kiểm tra an toàn chạy tàu định kỳ toàn mạng."], so_hieu="11/TB-ĐSHN", co_quan="CÔNG TY TNHH MTV ĐƯỜNG SẮT HÀ NỘI",
        trich_yeu="Thông báo kiểm tra an toàn chạy tàu", nam=2024, loai_vb="TB")
    build_map(store, store.list_documents(Filters())[0], catalog)
    return store


def test_scope_intersects_entities_and_uses_children(mapped):
    emap = EntityMap(mapped)
    sc = emap.scope("văn bản Sở Giao thông vận tải gửi về Tuyến 3")
    assert sc.doc_ids == {ids(1)}
    assert {h.entity.entity_id for h in sc.hits} == {"co_quan:SO_GTVT_HN", "tuyen:T3"}
    # chỉ nhắc ga Cầu Giấy (con của tuyến 3) vẫn ra khi hỏi theo tuyến
    assert ids(1) in mapped.docs_for_entities(["tuyen:T3"], vai_tro=["nhac_toi"])
    assert emap.scope("văn bản gửi XN2A").doc_ids == {ids(2)}
    assert emap.scope("câu hỏi không nhắc thực thể nào") is None


def test_role_hint_from_words_around_name(mapped):
    emap = EntityMap(mapped)
    (eid, _, roles), = emap.resolve("văn bản gửi Xí nghiệp Vận hành Tuyến 3")
    assert eid == "don_vi:XN3" and roles == ("noi_nhan", "de_biet")
    (eid, _, roles), = emap.resolve("Sở GTVT ban hành gì")
    assert roles[0] == "ban_hanh"
    (eid, _, roles), = emap.resolve("Văn bản của Sở GTVT về vé tháng")   # "văn bản của X": X ban hành, không phải mọi văn bản nhắc X
    assert roles == ("ban_hanh", "chu_quan", "gui")
    (eid, _, roles), = emap.resolve("Công văn của Xí nghiệp Vận hành Tuyến 3")
    assert roles == ("ban_hanh", "soan_thao")


def _engine(store, emap: Optional[EntityMap]):
    return SearchEngine(store, [store], AbbreviationDictionary([]), entity_map=emap)


def test_search_goes_through_map_first_then_fills(mapped):
    res = _engine(mapped, EntityMap(mapped)).search("kiểm tra an toàn chạy tàu Sở GTVT", k=3)
    assert res.map_scope is not None and res.evidence[0].doc.doc_id == ids(1)
    assert ids(3) in {ev.doc.doc_id for ev in res.evidence}     # bổ sung từ toàn kho cho đủ k
    plain = _engine(mapped, None).search("kiểm tra an toàn chạy tàu Sở GTVT", k=3)
    assert plain.map_scope is None


def test_map_never_widens_access(mapped):
    f = Filters(access=AccessScope(doc_ids=frozenset({ids(3)})))
    res = _engine(mapped, EntityMap(mapped)).search("kiểm tra an toàn chạy tàu Sở GTVT", f, k=3)
    assert {ev.doc.doc_id for ev in res.evidence} == {ids(3)}


def test_listing_uses_map_scope_without_name_keywords(mapped):
    engine = _engine(mapped, EntityMap(mapped))
    docs, total = engine.list_documents(engine.parse("liệt kê văn bản gửi Xí nghiệp Vận hành Tuyến 2A"))
    assert total == 1 and docs[0].doc_id == ids(2)


def test_unit_scope_includes_its_line_only_without_role_hint(mapped, tmp_path):
    """"Xí nghiệp 2A" gồm cả văn bản chỉ nhắc tuyến 2A / ga, depot tuyến 2A; "gửi XN2A" vẫn chỉ đúng vai trò nơi nhận."""
    put(mapped, ids(4), ["Hạ tầng truyền dẫn đã triển khai tại depot Phú Lương."], so_hieu="12/MBF", co_quan="MobiFone",
        trich_yeu="Khảo sát hạ tầng truyền dẫn", nam=2026, loai_vb="CV")
    mapped.set_doc_entities(ids(4), [DocEntity("tuyen:T2A", "nhac_toi")], NGUON_LUAT)
    plain = EntityMap(mapped).scope("hiện trạng truyền dẫn của Xí nghiệp 2A")
    linked = EntityMap(mapped, related={"don_vi:XN2": ["tuyen:T2A"]}).scope("hiện trạng truyền dẫn của Xí nghiệp 2A")
    assert ids(4) not in plain.doc_ids and ids(4) in linked.doc_ids and ids(2) in linked.doc_ids
    roled = EntityMap(mapped, related={"don_vi:XN2": ["tuyen:T2A"]}).scope("văn bản gửi XN2A")
    assert roled.doc_ids == {ids(2)}
    (tmp_path / "thuc_the.yaml").write_text("tuyen_cua_don_vi:\n  XN2: T2A\n  XN3: T3\n", encoding="utf-8")
    assert unit_lines(tmp_path) == {"don_vi:XN2": ["tuyen:T2A"], "don_vi:XN3": ["tuyen:T3"]}
    assert unit_lines(tmp_path / "khong_co") == {}


def test_document_titles_are_not_collected_as_agencies():
    from src.map.build import _agency
    assert not _agency("BẢN GHI NHỚ HỢP TÁC")
    assert not _agency("Biên bản cuộc họp giữa PIC, UJV, HMC")
    assert not _agency("Quyết định số 7517/QĐ-STC ngày 18/5/2026 của Sở Tài chính")
    assert _agency("Ban Quản lý đường sắt đô thị Hà Nội") and _agency("Sở Tài chính Hà Nội")


def test_strip_phrases_keeps_topic_words():
    assert strip_phrases("Hiện trạng của hạ tầng truyền dẫn của xí nghiệp 2A như thế nào", ["xi nghiep 2a"]) == \
        "Hiện trạng của hạ tầng truyền dẫn như thế nào"
    assert strip_phrases("Văn bản gửi Sở GTVT về an toàn", ["so gtvt"]) == "về an toàn"
    assert strip_phrases("không có tên nào", ["xi nghiep 2a"]) == "không có tên nào"


def test_map_scope_keeps_global_slots_and_ranks_by_topic(mapped):
    """Văn bản đúng chủ đề nằm ngoài phạm vi bản đồ vẫn được lấy từ toàn kho; phạm vi không chiếm hết k."""
    put(mapped, ids(5), ["Hạ tầng truyền dẫn cáp quang đã triển khai tại trụ sở và hai depot."], so_hieu="13/MBF",
        co_quan="MobiFone", trich_yeu="Khảo sát hạ tầng truyền dẫn", nam=2026, loai_vb="CV")
    q = "hạ tầng truyền dẫn cáp quang của Xí nghiệp Vận hành Tuyến 2A"
    eng = SearchEngine(mapped, [mapped], AbbreviationDictionary([]), entity_map=EntityMap(mapped),
                       config=SearchConfig(final_k=3, map_global_slots=1))
    res = eng.search(q)
    assert res.map_scope is not None and ids(5) not in res.map_scope.doc_ids
    assert ids(5) in {ev.doc.doc_id for ev in res.evidence}
    assert eng._topic_query(eng.parse(q), res.map_scope).text == "hạ tầng truyền dẫn cáp quang"


def test_question_year_and_asked_type_are_preferred_not_hard_filters(store):
    """"Thông báo nào … năm 2025": văn bản khớp năm + loại đứng trước, văn bản chưa có năm/loại vẫn còn trong kết quả."""
    from src.retrieval.query import asked_types
    assert asked_types("Báo cáo nào tổng kết hoạt động tháng 9?") == ["BC"]
    assert asked_types("Tìm cho tôi các quyết định về giá vé") == ["QĐ"]
    assert asked_types("Văn bản của Phòng Kế hoạch Dự án về góp ý dự thảo hợp đồng") == []
    put(store, ids(1), ["Lịch kiểm tra an toàn thang cuốn các nhà ga."], so_hieu="1/TB-ĐSHN", nam=2024, loai_vb="TB")
    put(store, ids(2), ["Lịch kiểm tra an toàn thang cuốn các nhà ga."], so_hieu="2/TB-ĐSHN", nam=2025, loai_vb="TB")
    put(store, ids(3), ["Lịch kiểm tra an toàn thang cuốn các nhà ga."], so_hieu="3/CV-ĐSHN", nam=2025, loai_vb="CV")
    put(store, ids(4), ["Lịch kiểm tra an toàn thang cuốn các nhà ga."])                     # chưa có năm, chưa có loại
    eng = SearchEngine(store, [store], AbbreviationDictionary([]), config=SearchConfig(final_k=4))
    res = eng.search("Thông báo nào về lịch kiểm tra an toàn thang cuốn năm 2025")
    got = [ev.doc.doc_id for ev in res.evidence]
    assert got[0] == ids(2) and set(got) == {ids(1), ids(2), ids(3), ids(4)}


def test_dateline_place_does_not_narrow_scope(mapped):
    mapped.upsert_entities([type(mapped.entities(["tuyen:T3"])["tuyen:T3"])("dia_diem:auto-hanoi", "dia_diem", "Hà Nội",
                                                                            aliases=["Hà Nội"])])
    mapped.set_doc_entities(ids(1), [DocEntity("dia_diem:auto-hanoi", "dia_danh")], NGUON_LUAT)
    assert EntityMap(mapped).scope("chuyên mục truyền thông về đồng hành cùng Hà Nội") is None


def test_broken_map_falls_back_to_plain_search(mapped):
    class Broken:
        def scope(self, text):
            raise RuntimeError("hỏng")
    res = _engine(mapped, Broken()).search("kiểm tra an toàn chạy tàu", k=2)
    assert res.evidence and res.map_scope is None


def test_sql_intersection_matches_python_and_caps(tmp_path):
    """Giao trong SQLite ra đúng như lấy hai tập về Python rồi giao; phạm vi quá rộng thì không thu hẹp."""
    from src.map.bench import fake, load_sqlite
    from src.store.sqlite import SQLiteStore
    docs_fn, ents = fake(600, seed=5)
    st = SQLiteStore(tmp_path / "g.sqlite")
    load_sqlite(st, docs_fn(), ents)
    a, t = "co_quan:auto-0000000", "tuyen:T2"
    expect = set(st.docs_for_entities([a], ["ban_hanh"])) & set(st.docs_for_entities([t]))
    assert expect and set(st.docs_for_entity_groups([[([t], None)], [([a], ["ban_hanh"])]])) == expect
    two = set(st.docs_for_entities(["don_vi:P01"])) | set(st.docs_for_entities(["don_vi:P02"]))
    assert set(st.docs_for_entity_groups([[(["don_vi:P01"], None), (["don_vi:P02"], None)]])) == two   # hợp trong nhóm
    assert st.count_docs_for_entities([t]) == len(st.docs_for_entities([t]))
    assert st.count_docs_for_entities([t], cap=10) == 10
    assert len(st.docs_for_entity_groups([[([t], None)]], limit=7)) == 7
    q = "văn bản do Cơ quan giả 0 ban hành liên quan Tuyến thử 2"
    fast = EntityMap(st).scope(q)

    class PythonOnly:            # cùng kho, ẩn hàm giao trong SQL → EntityMap đi đường cũ
        def __init__(self, s): self.s = s
        def __getattr__(self, n):
            if n == "docs_for_entity_groups": raise AttributeError(n)
            return getattr(self.s, n)
    slow = EntityMap(PythonOnly(st)).scope(q)
    assert fast.doc_ids == slow.doc_ids == expect and not fast.too_broad
    broad = EntityMap(st, max_docs=5).scope("Tuyến thử 2")
    assert broad.too_broad and broad.doc_ids == set()


def test_generic_and_syllable_aliases_are_not_matched():
    from src.map.catalog import AliasMatcher, distinctive
    for key in ("cong ty", "tap doan", "uy ban nhan dan", "cong ty tnhh mtv", "dong", "nam"):
        assert not distinctive(key), key
    for key in ("tcns", "khda", "vtqlpt", "xn3", "van phong", "so xay dung", "ha dong"):
        assert distinctive(key), key
    m = AliasMatcher([("dong", "dia_diem:auto-1"), ("cong ty", "co_quan:auto-2"), ("ha dong", "dia_diem:HD")])
    assert m.find("Hợp đồng với Công ty SAMAN") == []
    assert [e for e, _, _ in m.find("ga Hà Đông")] == ["dia_diem:HD"]


def test_interleave_lets_best_global_hit_rank_second_when_map_misses_it(mapped):
    """Bản đồ thiếu văn bản đúng: đoạn hạng 1 toàn kho đứng ngay sau kết quả đầu của phạm vi, không bị dồn xuống cuối."""
    put(mapped, ids(5), ["Hạ tầng truyền dẫn cáp quang của Xí nghiệp Vận hành Tuyến 2A đã triển khai tại hai depot."],
        so_hieu="13/MBF", co_quan="MobiFone", trich_yeu="Khảo sát hạ tầng truyền dẫn", nam=2026, loai_vb="CV")
    q = "hạ tầng truyền dẫn cáp quang của Xí nghiệp Vận hành Tuyến 2A"

    def ranks(**cfg):
        eng = SearchEngine(mapped, [mapped], AbbreviationDictionary([]), entity_map=EntityMap(mapped),
                           config=SearchConfig(final_k=8, **cfg))
        res = eng.search(q)
        assert ids(5) not in res.map_scope.doc_ids
        return [ev.doc.doc_id for ev in res.evidence]

    got = ranks()
    assert got.index(ids(5)) <= 1 and len(set(got)) > 1
    assert ranks(map_interleave=False).index(ids(5)) >= got.index(ids(5))
