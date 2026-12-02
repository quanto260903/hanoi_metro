"""Chuyển Word/Excel thành Markdown để nạp chỉ mục (src/ingestion/office.py) – dữ liệu giả."""
import io
import zipfile
from pathlib import Path

from openpyxl import Workbook

from src.files.scan import has_secret_stamp
from src.indexing.document import load_markdown
from src.ingestion.office import convert, docx_markdown, in_scope, xlsx_pages

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _docx(body: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f'<w:document {W}><w:body>{body}</w:body></w:document>')
    return buf.getvalue()


def _p(text: str, style: str = "") -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>"


def _xlsx(rows) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Tổng hợp"
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


REPORT = _docx(_p("BÁO CÁO GIAO BAN", "Heading1") + _p("Khảo sát hệ thống truyền dẫn, xây dựng báo cáo hiện trạng.")
               + '<w:tbl><w:tr><w:tc>' + _p("Hạng mục") + '</w:tc><w:tc>' + _p("Số lượng") + '</w:tc></w:tr>'
               + '<w:tr><w:tc>' + _p("Hệ thống truyền dẫn | OTN") + '</w:tc><w:tc>' + _p("13") + '</w:tc></w:tr></w:tbl>')


def test_docx_keeps_headings_paragraphs_and_tables():
    md = docx_markdown(REPORT)
    assert md.startswith("# BÁO CÁO GIAO BAN")
    assert "Khảo sát hệ thống truyền dẫn" in md
    assert "| Hệ thống truyền dẫn \\| OTN | 13 |" in md       # dấu | trong ô không làm vỡ bảng


def test_xlsx_one_page_per_sheet_and_trims_empty_columns():
    (page,) = xlsx_pages(_xlsx([["Hạng mục", "Số lượng", None], ["Hệ thống truyền dẫn", 13, None], [None, None, None]]))
    assert page.startswith("## Sheet: Tổng hợp")
    assert "| Hạng mục | Số lượng |" in page and "| Hệ thống truyền dẫn | 13 |" in page


def test_scope_follows_pdf_corpus_folders():
    assert in_scope("HỒ SƠ COPY TỪ MÁY VĂN THƯ/2025 CV Đi/a.docx")
    assert in_scope("Nguồn cho AI/Báo cáo, giao ban/b.docx")
    assert not in_scope("Nguồn cho AI/Test (dùng 1 lần xong xóa)/c.docx")
    assert not in_scope("Quang Anh/mobifone/d.docx")


def test_convert_writes_loadable_markdown_and_skips_secret_duplicate_and_lock(tmp_path):
    root, out = tmp_path / "kho", tmp_path / "md"
    folder = root / "Nguồn cho AI" / "Báo cáo"
    folder.mkdir(parents=True)
    (folder / "giao_ban.docx").write_bytes(REPORT)
    (folder / "ban_sao.docx").write_bytes(REPORT)                                  # trùng nội dung → một lần
    (folder / "~$giao_ban.docx").write_bytes(b"khoa tam")                          # file khóa của Word
    (folder / "mat.docx").write_bytes(_docx(_p("MẬT") + _p("Nội dung mật")))       # dấu mật đứng riêng
    (folder / "chan.xlsx").write_bytes(_xlsx([["a", "b"]]))
    (folder / "hong.docx").write_bytes(b"khong phai zip")
    (root / "Quang Anh").mkdir()
    (root / "Quang Anh" / "ngoai.docx").write_bytes(_docx(_p("ngoài phạm vi")))
    import hashlib
    blocked = {hashlib.md5((folder / "chan.xlsx").read_bytes()).hexdigest()}
    recorded = []
    stats = convert(root, out, blocked.__contains__, has_secret_stamp, record=lambda *a: recorded.append(a))
    assert stats == {"docx": 1, "xlsx": 0, "da_co": 0, "chan_mat": 2, "rong": 0, "loi": 1}
    (md,) = list(out.glob("*.md"))
    doc = load_markdown(md)
    assert doc.source_file in ("giao_ban.docx", "ban_sao.docx") and doc.pages[0].route == "DOCX"
    assert "hệ thống truyền dẫn" in doc.pages[0].text.lower()
    assert recorded and recorded[0][1].startswith("Nguồn cho AI\\Báo cáo\\")
    again = convert(root, out, blocked.__contains__, has_secret_stamp)                # chạy lại: không chuyển lại
    assert again["da_co"] == 1 and again["docx"] == 0
