"""Ưu tiên văn bản mới và ghi chú nguồn đã cũ."""
from datetime import date
from types import SimpleNamespace

import pytest

from src.indexing.models import DocRecord
from src.retrieval.query import parse_query
from src.retrieval.recency import newest_first, old_source_notes
from src.text.abbrev import AbbreviationDictionary

RULES = "Ban hành quy chế công tác văn thư của Công ty"


def _ev(n, ngay, trich_yeu=RULES, loai="QĐ"):
    return SimpleNamespace(doc=DocRecord(str(n), f"{n}.pdf", "", "", 1, so_hieu=f"{n}/QĐ", ngay_ban_hanh=ngay, trich_yeu=trich_yeu, loai_vb=loai))


def _order(*evs):
    return [ev.doc.doc_id for ev in newest_first(evs)]


def test_newer_version_takes_the_earlier_place():
    other = _ev(9, "2019-01-01", "Kết quả kiểm tra thang máy tại nhà ga Cát Linh")
    assert _order(_ev(1, "2020-06-17"), other, _ev(2, "2025-07-11")) == ["2", "9", "1"]


def test_unrelated_undated_short_or_other_type_keep_their_place():
    assert _order(_ev(1, "2020-06-17"), _ev(2, None)) == ["1", "2"]
    assert _order(_ev(1, "2020-06-17"), _ev(2, "2025-07-11", loai="TB")) == ["1", "2"]
    assert _order(_ev(1, "2020-06-17", "Báo cáo tháng 5"), _ev(2, "2025-07-11", "Báo cáo tháng 6")) == ["1", "2"]


def test_old_sources_are_named_once_and_technical_files_are_not():
    docs = [_ev(1, "2018-11-05").doc, _ev(2, "2026-01-01").doc, _ev(3, None).doc, _ev(4, "2018-01-01", loai="TLKT").doc]
    note, = old_source_notes(docs, 2, date(2026, 12, 17))
    assert "1/QĐ (ban hành 05/11/2018, khoảng 8 năm trước)" in note and "2/QĐ" not in note and "4/QĐ" not in note
    assert old_source_notes(docs, 0, date(2026, 12, 17)) == []


@pytest.mark.parametrize("text, timed", [
    ("Trưởng phòng Tài chính Kế toán là ai?", False), ("Giá vé tháng là bao nhiêu?", False),
    ("Trưởng phòng Tài chính Kế toán năm 2018 là ai?", True), ("Kết quả vận hành tháng 8/2026", True),
    ("Nội dung công văn 916/CV-ĐSHN", True), ("Trước đây ai là Chánh văn phòng?", True),
])
def test_only_untimed_questions_mean_now(text, timed):
    assert parse_query(text, AbbreviationDictionary([])).timed is timed
