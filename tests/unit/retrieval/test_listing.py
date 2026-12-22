"""Liệt kê văn bản theo loại, thời gian, đơn vị; ưu tiên văn bản của đúng kỳ khi tìm."""
from dataclasses import replace

import pytest

from src.indexing.models import Chunk, DocRecord, ParentSection
from src.retrieval.engine import SearchEngine
from src.retrieval.query import listing_keywords, parse_query
from src.store.base import AccessScope, DocField, Filters
from src.store.sqlite import SQLiteStore
from src.text.abbrev import AbbreviationDictionary

ABBREV = AbbreviationDictionary([])


def _parse(text):
    return parse_query(text, ABBREV)


@pytest.fixture
def engine(tmp_path):
    store = SQLiteStore(tmp_path / "i.sqlite")
    base = DocRecord(doc_id="", source_file="", source_path="", title="", total_pages=1)

    def put(n, name, text="Nội dung.", phong="XN3", ky="", **kw):
        doc = replace(base, doc_id=f"{n:032d}", source_file=name, title=name, **kw)
        pid = f"{doc.doc_id}:p0"
        chunk = Chunk(chunk_id=f"{doc.doc_id}:0", doc_id=doc.doc_id, parent_id=pid, seq=0, page_from=1, page_to=1, breadcrumb="",
                      context="", text=text, search_text=text, codes=[], is_table=False, tokens=20)
        store.upsert_document(doc, [ParentSection(pid, doc.doc_id, "", text, 1, 1)], [chunk])
        store.set_access_labels(doc.doc_id, [phong])
        store.set_doc_fields(doc.doc_id, [DocField("ky_van_ban", ky)])

    put(1, "18-NQ-HĐTV.pdf", so_hieu="18/NQ-HĐTV", loai_vb="NQ", nam=2026, ngay_ban_hanh="2026-09-30")
    put(2, "19-NQ-HĐTV.pdf", so_hieu="19/NQ-HĐTV", loai_vb="NQ", nam=2026, ngay_ban_hanh="2026-10-02", phong="BDH")
    put(3, "2793-QĐ.pdf", so_hieu="2793/QĐ-ĐSHN", loai_vb="QĐ", nam=2026, ngay_ban_hanh="2026-10-06", trich_yeu="Kiện toàn Tổ công tác")
    put(4, "2000-QĐ.pdf", so_hieu="2000/QĐ-ĐSHN", loai_vb="QĐ", nam=2025, ngay_ban_hanh="2025-11-06", trich_yeu="Thang lương")
    put(5, "2843-TB.pdf", "Kết luận của Tổng Giám đốc tại Hội nghị giao ban", so_hieu="2843/TB-ĐSHN", loai_vb="TB", nam=2026,
        ngay_ban_hanh="2026-10-09", ky="2026-09-01/2026-09-30;kh:2026-10-01/2026-10-31")
    put(6, "19830-SXD-GT.pdf", so_hieu="19830/SXD-GT", loai_vb="SXD", nam=2026, ngay_ban_hanh="2026-09-11")
    put(7, "quyet dinh scan.pdf", loai_vb="", nam=2026, ngay_ban_hanh="2026-10-20")
    put(8, "BC thang 8.pdf", "Kết quả hoạt động vận hành tàu", loai_vb="BC", nam=2026, ngay_ban_hanh="2026-09-03", ky="2026-08-01/2026-08-31")
    put(9, "BC thang 7.pdf", "Kết quả hoạt động vận hành tàu", loai_vb="BC", nam=2026, ngay_ban_hanh="2026-08-01", ky="2026-07-01/2026-07-31")
    return SearchEngine(store, [store], ABBREV)


def _names(engine, text, filters=None):
    docs, total, notes = engine.listing(_parse(text), filters)
    assert total == len(docs)
    return [int(d.doc_id) for d in docs], " ".join(notes)


@pytest.mark.parametrize("text", [
    "Trong kho có bao nhiêu nghị quyết HĐTV năm 2026, liệt kê số hiệu và nội dung chính",
    "Liệt kê các nghị quyết của Hội đồng thành viên năm 2026",
])
def test_resolutions_are_a_document_type_and_filler_words_do_not_filter(engine, text):
    ids, notes = _names(engine, text)
    assert ids == [1, 2] and "loại Nghị quyết" in notes


def test_month_limits_listing_and_unclassified_documents_are_reported(engine):
    ids, notes = _names(engine, "Có bao nhiêu quyết định ban hành tháng 10/2026?")
    assert ids == [3] and "tháng 10/2026" in notes
    assert "còn 1 văn bản chưa xác định được loại" in notes


def test_listing_by_month_includes_reports_about_that_month(engine):
    assert _names(engine, "Liệt kê thông báo tháng 9/2026")[0] == [5]                     # ban hành tháng 10, kỳ tháng 9
    assert _names(engine, "Liệt kê thông báo ban hành tháng 9/2026")[0] == []


def test_topic_found_in_opening_text_is_said_so(engine):
    ids, notes = _names(engine, "Liệt kê các thông báo kết luận giao ban năm 2026")
    assert ids == [5] and "phần đầu nội dung" in notes


def test_official_letters_include_agency_codes(engine):
    assert _names(engine, "Liệt kê công văn tháng 9/2026")[0] == [6]


def test_words_match_whole_and_kien_toan_is_kept(engine):
    assert listing_keywords(_parse("Danh sách quyết định kiện toàn quý IV năm 2026")) == "kiện toàn"
    assert _names(engine, "Danh sách quyết định kiện toàn quý IV năm 2026")[0] == [3]
    assert _names(engine, "Liệt kê quyết định về thang lư năm 2025")[0] == []


def test_listing_never_crosses_access(engine):
    for text in ("Liệt kê nghị quyết năm 2026", "Liệt kê các thông báo kết luận giao ban năm 2026", "Liệt kê thông báo tháng 9/2026"):
        ids, _ = _names(engine, text, Filters(access=AccessScope(phong=frozenset({"BDH"}))))
        assert set(ids) <= {2}


def test_only_document_kinds_trigger_listing():
    assert not _parse("Liệt kê các nhà ga của tuyến 2A").listing
    assert not _parse("Thống kê sản lượng hành khách năm 2026").listing
    assert _parse("Có bao nhiêu nghị quyết năm 2026").listing


def test_search_puts_document_of_asked_period_first(engine):
    q = "Kết quả hoạt động vận hành tàu tháng {}/2026"
    assert int(engine.search(q.format(8)).evidence[0].doc.doc_id) == 8
    assert int(engine.search(q.format(7)).evidence[0].doc.doc_id) == 9


def test_period_preference_respects_access(engine):
    found = engine.search("Kết quả hoạt động tháng 8/2026", Filters(access=AccessScope(phong=frozenset({"BDH"})))).evidence
    assert all(int(ev.doc.doc_id) == 2 for ev in found)


@pytest.fixture
def senders(engine):
    base = DocRecord(doc_id="", source_file="", source_path="", title="", total_pages=1)

    def put(n, text="Nội dung.", phong="XN3", **kw):
        doc = replace(base, doc_id=f"{n:032d}", source_file=f"{n}.pdf", title=f"{n}", nam=2026, **kw)
        pid = f"{doc.doc_id}:p0"
        engine.store.upsert_document(doc, [ParentSection(pid, doc.doc_id, "", text, 1, 1)], [Chunk(
            chunk_id=f"{doc.doc_id}:0", doc_id=doc.doc_id, parent_id=pid, seq=0, page_from=1, page_to=1, breadcrumb="",
            context="", text=text, search_text=text, codes=[], is_table=False, tokens=20)])
        engine.store.set_access_labels(doc.doc_id, [phong])

    put(21, so_hieu="2803/MBF.HN", loai_vb="KDVT", ngay_ban_hanh="2026-06-30", don_vi="MOBIFONE THÀNH PHỐ HÀ NỘI", trich_yeu="Hạ tầng")
    put(22, so_hieu="4240/MBF", loai_vb="MBF", ngay_ban_hanh="2026-10-13", don_vi="MOBIFONE THÀNH PHỐ HÀ NỘI", phong="BDH")
    put(23, so_hieu="50/CV-ĐSHN", loai_vb="CV", ngay_ban_hanh="2026-07-01", trich_yeu="Trả lời MobiFone về hạ tầng")
    put(24, so_hieu="1927/QĐ-ĐSHN", loai_vb="QĐ", ngay_ban_hanh="2026-07-21", trich_yeu="Bảo trì phần mềm Effect")
    put(25, so_hieu="1927/QĐ-ĐSHN", loai_vb="QĐ", ngay_ban_hanh="2026-07-21", trich_yeu="Bảo trì phần mềm Effect")
    put(26, "Gói thầu: nâng cấp phần mềm Effect", so_hieu="704/QĐ-ĐSHN", loai_vb="QĐ", ngay_ban_hanh="2026-03-26",
        trich_yeu="Phê duyệt kết quả chỉ định thầu")
    put(27, "Phần mềm Effect", so_hieu="705/QĐ-ĐSHN", loai_vb="QĐ", ngay_ban_hanh="2026-03-27", phong="BDH", trich_yeu="Kết quả")
    put(28, so_hieu="03/CV-ĐSHN", loai_vb="CV", ngay_ban_hanh="2026-01-05", trich_yeu="báo cáo kết quả công tác điều hành tháng 12")
    return engine


@pytest.mark.parametrize("text", ["Có bao nhiêu công văn MobiFone gửi Công ty trong năm 2026?",
                                  "Năm 2026 MobiFone đã gửi cho Công ty những công văn nào?"])
def test_sender_is_matched_on_issuing_body(senders, text):
    ids, notes = _names(senders, text)
    assert ids == [21, 22] and "nơi gửi “mobifone”" in notes
    assert _names(senders, text, Filters(access=AccessScope(phong=frozenset({"XN3"}))))[0] == [21]


def test_copies_are_counted_once_and_content_mentions_are_listed_apart(senders):
    q = _parse("Danh sách các quyết định liên quan đến phần mềm Effect")
    found = senders.listing_full(q)
    assert [int(d.doc_id) for d in found.docs] == [24] and [int(d.doc_id) for d in found.near] == [26, 27]
    assert any("gộp 1 bản trùng" in n for n in found.notes)
    limited = senders.listing_full(q, Filters(access=AccessScope(phong=frozenset({"XN3"}))))
    assert [int(d.doc_id) for d in limited.near] == [26] and not any("Còn" in n for n in limited.notes)


def test_report_sent_as_official_letter_counts_as_report(senders):
    assert _names(senders, "Liệt kê các báo cáo công tác điều hành hàng tháng năm 2026")[0] == [28]


def test_questions_for_documents_without_listing_words():
    assert _parse("Các quyết định mua sắm thiết bị văn phòng năm 2026").listing_soft
    assert _parse("Năm 2026 MobiFone đã gửi cho Công ty những công văn nào?").listing_soft
    for text in ("Các văn bản quy định thế nào về thời gian làm việc?", "Các quyết định năm 2026 quy định gì về thưởng?",
                 "Quyết định nào phê duyệt gói thầu bảo trì?", "Các nhà ga của tuyến 2A"):
        assert not _parse(text).listing_soft, text
