import io
import zipfile
from datetime import date
from xml.etree import ElementTree

from src.agent.draft import DraftForm, build_docx, file_name

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
BODY = """## 1. Căn cứ và sự cần thiết
Căn cứ **Quyết định 916** [1], hệ thống cần nâng cấp [2, 3].
- Chi phí: [cần bổ sung: đơn giá dịch vụ AI]
## 2. Kiến nghị
Kính đề nghị *Tổng Giám đốc* xem xét."""


def _xml(data: bytes):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert {"[Content_Types].xml", "_rels/.rels", "word/document.xml"} <= set(z.namelist())
        return ElementTree.fromstring(z.read("word/document.xml"))


def _text(root) -> str:
    return "".join(t.text or "" for t in root.iter(f"{W}t"))


def test_word_file_follows_decree_30_layout():
    form = DraftForm("to_trinh", "TỜ TRÌNH", "TTr", "Xin kinh phí thuê dịch vụ AI", "", "Phòng KHDA", "CÔNG TY ĐƯỜNG SẮT")
    root = _xml(build_docx(form, BODY, date(2026, 12, 10)))
    text = _text(root)
    for part in ("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", "Độc lập - Tự do - Hạnh phúc", "Số: …/TTr-[viết tắt đơn vị]",
                 "tháng 12 năm 2026", "TỜ TRÌNH", "Xin kinh phí thuê dịch vụ AI", "PHÒNG KHDA", "Nơi nhận:",
                 "1. Căn cứ và sự cần thiết", "Quyết định 916", "Kính gửi: [cần bổ sung: nơi nhận]"):
        assert part in text, part
    assert "[1]" not in text and "[2, 3]" not in text, "bản trình ký không ghi trích dẫn"
    margins = root.find(f".//{W}pgMar").attrib
    assert int(margins[f"{W}left"]) == int(30 * 56.7) and int(margins[f"{W}right"]) == int(15 * 56.7)
    fonts = {f.attrib[f"{W}ascii"] for f in root.iter(f"{W}rFonts")}
    assert fonts == {"Times New Roman"}
    highlighted = [r for r in root.iter(f"{W}r") if r.find(f"{W}rPr/{W}highlight") is not None]
    assert any("cần bổ sung: đơn giá" in _text(r) for r in highlighted)
    assert any(j.attrib[f"{W}val"] == "both" for j in root.iter(f"{W}jc")), "nội dung căn đều hai bên"


def test_official_letter_has_subject_line_and_summary_has_no_form_blocks():
    cv = DraftForm("cong_van", "", "CV", "điều chỉnh giờ chạy tàu", "Sở Xây dựng", "", "CÔNG TY")
    text = _text(_xml(build_docx(cv, "Nội dung.")))
    assert "V/v điều chỉnh giờ chạy tàu" in text and "Kính gửi: Sở Xây dựng" in text
    th = DraftForm("tong_hop", "BẢN TỔNG HỢP", "", "sự cố tín hiệu")
    root = _xml(build_docx(th, "Nội dung."))
    assert root.find(f".//{W}tbl") is None and "Nơi nhận" not in _text(root)


def test_file_name_is_plain_ascii():
    assert file_name(DraftForm("to_trinh", "TỜ TRÌNH", "TTr", "Xin kinh phí: thuê dịch vụ AI/2026")) == \
        "Du_thao_To_trinh_xin_kinh_phi_thue_dich_vu_ai_2026.docx"
