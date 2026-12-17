from datetime import date

import pytest

from src.text.period import document_periods, find_periods

TODAY = date(2026, 12, 17)


@pytest.mark.parametrize("text, start, end", [
    ("Kết quả hoạt động tháng 8 năm 2026", "2026-08-01", "2026-08-31"),
    ("báo cáo tháng 02/2026 của Xí nghiệp", "2026-02-01", "2026-02-28"),
    ("từ ngày 01 đến 20 tháng 3/2026", "2026-03-01", "2026-03-20"),
    ("KQ hoạt động 01-20.07.2026", "2026-07-01", "2026-07-20"),
    ("(Từ 01/08/2026 – 31/08/2026)", "2026-08-01", "2026-08-31"),
    ("quý III năm 2026", "2026-07-01", "2026-09-30"),
    ("6 tháng đầu năm 2026", "2026-01-01", "2026-06-30"),
    ("KH 6 tháng cuối năm 2026", "2026-07-01", "2026-12-31"),
    ("văn bản ngày 15/9/2026", "2026-09-15", "2026-09-15"),
    ("tháng trước", "2026-11-01", "2026-11-30"),
])
def test_periods_in_questions(text, start, end):
    found = find_periods(text, TODAY)
    assert [(p.start, p.end) for p in found] == [(start, end)]


def test_month_without_year_means_latest_past_one():
    (p,) = find_periods("kết quả tháng 9", TODAY)
    assert p.start == "2026-09-01" and p.assumed
    (p,) = find_periods("kết quả tháng 12", date(2026, 3, 1))
    assert p.start == "2025-12-01" and p.assumed


@pytest.mark.parametrize("text", ["quy chế quản lý vật tư", "tháng 13 năm 2026", "Quyết định 2718/QĐ-ĐSHN", "tuyến 3.1 và 2A", "năm 2026"])
def test_not_a_period(text):
    assert find_periods(text, TODAY) == []


def test_document_period_separates_results_from_plans():
    assert document_periods("2026-10-01 - 448-BC-XN2A - Tình hình tháng 09, KH tháng 10", "", "", "2026-10-01") == \
        ["2026-09-01/2026-09-30", "kh:2026-10-01/2026-10-31"]
    # kế hoạch không ghi năm, lập trước kỳ đó: năm nay chứ không phải năm ngoái; "và quý IV" giữ nghĩa kế hoạch
    assert document_periods("KQ 9 tháng, NV tháng 10 và quý IV", "", "", "2026-09-25") == \
        ["2026-01-01/2026-09-30", "kh:2026-10-01/2026-10-31", "kh:2026-10-01/2026-12-31"]


def test_document_period_from_first_page_needs_reporting_words():
    head = "Kết luận tại Hội nghị giao ban kết quả thực hiện nhiệm vụ tháng 09/2026"
    assert document_periods("2843-TB-ĐSHN ngày 09.10.2026", "", head, "2026-10-09") == ["2026-09-01/2026-09-30"]
    assert document_periods("12-QĐ ngày 09.10.2026", "", "Căn cứ Luật có hiệu lực từ tháng 7/2025", "2026-10-09") == []
