"""Nhận ra trang chữ nằm ngang trước khi gửi ảnh cho VLM (src/ingestion/orient.py)."""
import fitz

from src.ingestion.orient import OrientationDetector, axis_ratio, decide

LINE = "Cong ty TNHH MTV Duong sat Ha Noi bao cao tinh hinh thuc hien nhiem vu thang 10 nam 2026"


def _page(rotate):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for i in range(40):
        if rotate:
            page.insert_text((60 + 13 * i, 790), LINE, fontname="helv", fontsize=9, rotate=90)
        else:
            page.insert_text((50, 60 + 18 * i), LINE, fontname="helv", fontsize=9)
    return doc, page


def test_axis_ratio_tells_upright_from_sideways_text():
    up, side = axis_ratio(_page(False)[1]), axis_ratio(_page(True)[1])
    assert up > 2 and side < 0.6, (up, side)


def test_blank_page_counts_as_upright():
    doc = fitz.open()
    assert axis_ratio(doc.new_page()) == 9.0


def test_decide_needs_a_clear_winner():
    assert decide(0, 900, 20) == 90 and decide(3, 10, 600) == 270
    assert decide(150, 160, 0) == 0, "hơn 0° chưa tới 30%: giữ nguyên"
    assert decide(0, 20, 10) == 0, "quá ít chữ: không đủ căn cứ xoay"


class FakeOCR:
    """RapidOCR giả: chỉ đọc được chữ khi ảnh rộng hơn cao (trang nằm ngang đã xoay đúng)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, img, use_cls=False):
        self.calls += 1
        h, w = img.shape[:2]
        return ([[[[0, 0], [200, 0], [200, 20], [0, 20]], "chu doc duoc " * 10, 0.9]] if w > h else []), None


def test_detector_skips_ocr_for_clear_pages_and_finds_turn():
    ocr = FakeOCR()
    det = OrientationDetector(ocr)
    assert det.check(_page(False)[1])["rotate"] == 0 and ocr.calls == 0
    r = det.check(_page(True)[1])
    assert r["rotate"] in (90, 270) and ocr.calls == 3
