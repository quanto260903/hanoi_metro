"""Sửa số hiệu, ngày, loại: dòng đóng rời, tên file, ngày ký số, chữ in so với chữ viết tay."""
from datetime import date

import pytest

from src.indexing.enrich import fix_metadata
from src.indexing.metadata import Evidence, resolve, stamp
from src.indexing.models import Chunk, DocRecord, ParentSection
from src.indexing.structured import StructuredChunker
from src.store.base import Filters
from src.store.sqlite import SQLiteStore

TODAY = date(2026, 12, 17)
HEAD = ["UBND THÀNH PHỐ HÀ NỘI", "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM"]


def _fix(stored, name, head=(), signed=(), typed=True, manual=None):
    rows = resolve(*stored, Evidence(name, [*HEAD, *head], signed, typed), TODAY, manual)
    return {f.truong: f.moi for f in rows}


def test_stamped_number_and_date_fill_blank_fields():
    head = ["Hà Nội, ngày      tháng      năm 2025", "Số:          /VP-KT", "16621 / 14 / 10".replace(" / ", " "), "V/v triển khai"]
    assert stamp(head) == ("16621", "2025-10-14")
    assert _fix(("/VP-KT", "", "VP"), "945-(16030) Van ban chi dao.pdf", head) == {"so_hieu": "16621/VP-KT", "ngay_ban_hanh": "2025-10-14"}


def test_suffix_comes_from_printed_line_and_year_stays_in_legal_numbers():
    head = ["Số:     /SXD-TĐ", "Hà Nội, ngày   tháng   năm 2026", "18709", "25", "8"]
    assert _fix(("2026/SXD-TĐ", "", "SXD"), "672-18709-SXD 2026.pdf", head)["so_hieu"] == "18709/SXD-TĐ"
    head = ["Số:     /2025/QĐ-CTUBND", "Hà Nội, ngày   tháng   năm 2025", "58", "23", "9"]
    assert _fix(("2025/QĐ-CTUBND", "", "QĐ"), "866-58-2025.pdf", head)["so_hieu"] == "58/2025/QĐ-CTUBND"


def test_number_stamped_for_another_document_is_ignored():
    head = ["Phụ lục", "Tiến độ thực hiện văn bản 6308/UBND-ĐT năm 2026", "11746", "16", "7"]
    assert "so_hieu" not in _fix(("6308/UBND-ĐT", "2026-07-16", "PL"), "479-PL Tien do.pdf", head)


def test_number_table_is_not_a_stamp():
    assert stamp(["năm 2025", "1 2 3 4", "5 6 7"]) == ("", "")
    assert stamp(["năm 2025", "12", "45", "13"])[1] == ""


@pytest.mark.parametrize("typed, expected", [(False, {"so_hieu": "2843/TB-ĐSHN"}), (True, {})])
def test_file_name_beats_only_handwritten_numbers(typed, expected):
    stored = ("2883/TB-ĐSHN", "2026-10-09", "TB")
    assert _fix(stored, "2843-TB-ĐSHN ngày 09.10.2026.pdf", typed=typed) == expected


def test_words_after_the_number_in_file_names_are_not_part_of_it():
    name = "2026-09-03 - 427-BC-XN3 - KQ hoạt động tháng 08.2026.pdf"
    assert _fix(("12/BC-XN3", "2026-09-03", "BC"), name, typed=False) == {"so_hieu": "427/BC-XN3"}
    stored = ("4606/TTR-SNV-T", "2026-06-23", "TTr")
    assert _fix(stored, "425-4606-TTr-SNV-Tờ trình công nhận.pdf", ["Số:        /TTr-SNV"]) == {"so_hieu": "4606/TTR-SNV"}


def test_printed_date_beats_file_name():
    stored, name = ("06/CV-ĐSHN", "2026-01-08", "CV"), "41-CV-ĐSHN ngày 05.01.2026.pdf"
    assert _fix(stored, name, ["Hà Nội, ngày 08 tháng 01 năm 2026"]) == {}
    assert _fix(stored, name) == {"ngay_ban_hanh": "2026-01-05"}


def test_signature_decides_between_dates():
    name, signed = "538-2869-QĐ-UBND ngày 10062025.pdf", ["2025-06-09", "2025-06-10"]
    assert _fix(("2869/QĐ-UBND", "2025-02-19", "QĐ"), name, signed=signed) == {"ngay_ban_hanh": "2025-06-10"}
    assert _fix(("", "2025-06-27", "QĐ"), "2072_QD-TTg-signed.pdf", signed=["2025-09-17"])["ngay_ban_hanh"] == "2025-09-17"
    assert _fix(("", "2025-09-15", "QĐ"), "2072_QD-TTg-signed.pdf", signed=["2025-09-17"]) == {}


def test_impossible_dates_are_dropped():
    assert _fix(("", "2925-08-26", "CV"), "764 thong tin.pdf") == {"ngay_ban_hanh": ""}


@pytest.mark.parametrize("name, so_hieu, loai", [
    ("CIDM000341811_EN.pdf", "", "TLKT"), ("JXGC-013-2020 Quy trình bảo trì trạm biến áp.pdf", "", "QTr"),
    ("4. Phu luc 1.3 Km van hanh.xlsx", "", "PL"), ("674-12073-PCBADINH-KHL2 ngày 21.8.2026.pdf", "12073/PCBADINH-KHL2", "CV"),
    ("834-983-TB-VP ngày 12.10.2026.pdf", "983/TB-VP", "TB"), ("137trình tự quản lý giám sát (bản cuối).pdf", "", "QyĐ"),
])
def test_missing_types(name, so_hieu, loai):
    rows = resolve(so_hieu, "2026-01-01", "", Evidence(name, []), TODAY)
    assert [f.moi for f in rows if f.truong == "loai_vb"] == [loai]


def test_manual_value_wins_over_every_rule():
    assert _fix(("284/QĐ-ĐSHN", "2024-03-16", "QĐ"), "234 QĐ-ĐSHN ngày 16032024.pdf", typed=False, manual={"so_hieu": "284/QĐ-ĐSHN"}) == {}


def test_fix_metadata_updates_index_keeps_access_and_is_repeatable(tmp_path):
    store, md = SQLiteStore(tmp_path / "i.sqlite"), tmp_path / "md"
    md.mkdir()
    did, other = "a" * 32, "b" * 32
    for doc_id, name in ((did, "2634-QĐ-ĐSHN ngày 23.9.2026.pdf"), (other, "khong con markdown ngày 01.01.2026.pdf")):
        doc = DocRecord(doc_id, name, "", name, 1, so_hieu="34/QĐ-DSHN", ngay_ban_hanh="2025-01-02", nam=2025, loai_vb="QĐ")
        ctx = StructuredChunker.context_line(doc)
        store.upsert_document(doc, [ParentSection("p" + doc_id, doc_id, "", "Nội dung", 1, 1)],
                              [Chunk(doc_id + ":0", doc_id, "p" + doc_id, 0, 1, 1, "", ctx, "Nội dung", ctx + "\nNội dung", ["34/QĐ-DSHN"], False, 5)])
        store.set_access_labels(doc_id, ["TCNS"])
    (md / "x.md").write_text(f'---\nmd5_hash: "{did}"\n---\n<!-- TRANG 1 [VLM] -->\nQUYẾT ĐỊNH\n', encoding="utf-8")
    docs = lambda: store.list_documents(Filters(), limit=9)[0]            # noqa: E731
    assert len(fix_metadata(store, docs(), md, write=False)[1]) == 1 and {d.so_hieu for d in docs()} == {"34/QĐ-DSHN"}
    fix_metadata(store, docs(), md)
    new = {d.doc_id: d for d in docs()}
    assert (new[did].so_hieu, new[did].ngay_ban_hanh, new[did].nam) == ("2634/QĐ-ĐSHN", "2026-09-23", 2026)
    assert new[other].so_hieu == "34/QĐ-DSHN"                             # không còn Markdown gốc: không suy đoán
    assert store.access_labels([did])[did] == ["TCNS"]
    assert "34/QĐ-DSHN" in store.doc_fields([did])[did]["sua_metadata"].ghi_chu
    with store._conn() as c:
        ctx, text = c.execute("SELECT context, search_text FROM chunks WHERE doc_id = ?", (did,)).fetchone()
        codes = {r[0] for r in c.execute("SELECT code FROM chunk_codes WHERE doc_id = ?", (did,))}
        head = c.execute("SELECT head FROM chunks_fts WHERE chunk_id = ?", (did + ":0",)).fetchone()[0]
    assert "2634/QĐ-ĐSHN | 23/09/2026" in ctx and text.startswith(ctx) and "2634" in head
    assert codes == {"34/QĐ-DSHN", "2634/QĐ-ĐSHN"}
    assert fix_metadata(store, docs(), md)[1] == []
