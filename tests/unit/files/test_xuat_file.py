"""Tạo file Word / Excel / PDF cho agent (src/files/xuat_file.py, công cụ tao_file, định tuyến câu xin file ở gateway)."""

import copy
import io
import zipfile
from datetime import date
from typing import Callable, List
from xml.etree import ElementTree

import openpyxl
import pytest
from starlette.testclient import TestClient

from src.agent.assistant import DocumentAssistant
from src.agent.intent import file_request
from src.agent.llm import ToolCall, ToolTurn
from src.config import AgentConfig
from src.files.uploads import FileLinks, UploadStore
from src.files.xuat_file import build_file, cell_value, parse_markdown, safe_name
from src.gateway.server import FileFeatures, Turn, create_app, previous_answer
from src.indexing.indexer import Blocklist
from src.retrieval.engine import SearchEngine
from src.text.abbrev import AbbreviationDictionary

from conftest import ROOT, FakeLLM

ABBREV = AbbreviationDictionary.load(ROOT / "tests" / "fixtures" / "synonym_dict.json")
KEY = "test-key"
TODAY = date(2026, 12, 21)

CONTENT = """# So sánh thông số đoàn tàu

Bảng dưới tổng hợp **thông số chính** của các tuyến [1] và một số nước [W1].

## Thông số kỹ thuật

| Tuyến | Chiều dài (km) | Số ga | Tốc độ tối đa (km/h) | Tỷ lệ đúng giờ | Ghi chú |
|---|---|---|---|---|---|
| 2A Cát Linh – Hà Đông | 13,05 | 12 | 80 | 99,5% | Khai thác 2021 [1] |
| Tokyo Metro Ginza | 14,3 | 19 | 65 | 99,9% | dòng 1<br>dòng 2 |
| Tổng | 1.234.567 | 1.234 | 0123 | 8% | |

## Nhận xét

- Tuyến 2A ngắn hơn
  - mức hai
1. Bước một
2. Bước hai

> Lưu ý: số liệu tham khảo.
"""
SOURCES = [("[1]", "12/QĐ-ĐSHN – Quyết định khai thác.pdf, trang 1–3", ""),
           ("[W1]", "Tokyo Metro – Facts", "https://www.tokyometro.jp/en/")]


# ---------------------------------------------------------------- Markdown, ô Excel, tên file
def test_parse_markdown_blocks():
    kinds = [(b.kind, b.level) for b in parse_markdown(CONTENT)]
    assert kinds[:4] == [("h", 1), ("p", 0), ("h", 2), ("table", 0)]
    assert ("li", 0) in kinds and ("li", 1) in kinds and ("ol", 0) in kinds and ("quote", 0) in kinds
    table = next(b for b in parse_markdown(CONTENT) if b.kind == "table")
    assert table.rows[0][0] == "Tuyến" and len(table.rows) == 4 and table.rows[2][5] == "dòng 1\ndòng 2"
    assert parse_markdown("Dòng một\nDòng hai")[0].text == "Dòng một\nDòng hai", "giữ xuống dòng LLM viết"


@pytest.mark.parametrize("text,value,fmt", [
    ("13,05", 13.05, "#,##0.###"), ("12", 12, "#,##0"), ("1.234.567", 1234567, "#,##0"), ("1.234,5", 1234.5, "#,##0.###"),
    ("1,234,567", 1234567, "#,##0"), ("2.5", 2.5, "#,##0.###"), ("99,5%", 0.995, "0.##%"), ("-3", -3, "#,##0"),
    ("1.234", "1.234", ""), ("1,234", "1,234", ""),                     # nghìn hay thập phân: giữ nguyên chữ
    ("0123", "0123", ""), ("Khai thác 2021 [1]", "Khai thác 2021 [1]", ""), ("**80**", 80, "#,##0"), ("", None, ""),
])
def test_cell_values_only_convert_unambiguous_numbers(text, value, fmt):
    got, got_fmt = cell_value(text)
    assert (got, got_fmt) == (pytest.approx(value) if isinstance(value, float) else value, fmt)


def test_safe_name():
    assert safe_name("So sánh tàu: Cát Linh / Hà Đông!") == "so_sanh_tau_cat_linh_ha_dong"
    assert safe_name("") == "tai_lieu"


# ---------------------------------------------------------------- dựng 3 loại file
def test_docx_is_valid_word_with_table_and_sources():
    built = build_file("docx", "", CONTENT, SOURCES, today=TODAY)
    z = zipfile.ZipFile(io.BytesIO(built.data))
    xml = z.read("word/document.xml").decode("utf-8")
    ElementTree.fromstring(xml)                                  # XML hợp lệ (Word mở được)
    assert "So sánh thông số đoàn tàu" in xml and xml.count("So sánh thông số đoàn tàu") == 1, "tiêu đề không in hai lần"
    assert "<w:tbl>" in xml and "<w:tblHeader/>" in xml and "Cát Linh" in xml
    assert "thông số chính" in xml and "<w:b/>" in xml
    assert "Nguồn" in xml and "tokyometro.jp" in xml and "21/12/2026" in xml
    assert "1 bảng" in built.summary
    # thứ tự thẻ theo lược đồ OOXML (Word báo file hỏng nếu sai): pPr … spacing, ind, jc; rPr … color, sz, u
    import re
    for ppr in re.findall(r"<w:pPr>(.*?)</w:pPr>", xml):
        tags = re.findall(r"<w:(keepNext|pBdr|shd|spacing|ind|jc)\b", ppr)
        assert tags == sorted(tags, key=["keepNext", "pBdr", "shd", "spacing", "ind", "jc"].index), ppr
    for rpr in re.findall(r"<w:rPr>(.*?)</w:rPr>", xml):
        tags = [t for t in re.findall(r"<w:(\w+)", rpr) if t in ("rFonts", "b", "i", "color", "sz", "szCs", "u")]
        assert tags == sorted(tags, key=["rFonts", "b", "i", "color", "sz", "szCs", "u"].index), rpr


def test_xlsx_one_sheet_per_table_numbers_and_sources():
    built = build_file("xlsx", "So sánh", CONTENT, SOURCES, today=TODAY)
    wb = openpyxl.load_workbook(io.BytesIO(built.data))
    assert wb.sheetnames == ["Thông số kỹ thuật", "Ghi chú", "Nguồn"]
    ws = wb["Thông số kỹ thuật"]
    assert [c.value for c in ws[1]][:3] == ["Tuyến", "Chiều dài (km)", "Số ga"]
    assert ws["B2"].value == pytest.approx(13.05) and ws["C2"].value == 12 and ws["E2"].value == pytest.approx(0.995)
    assert ws["B4"].value == 1234567 and ws["C4"].value == "1.234" and ws["D4"].value == "0123"
    assert ws["F3"].value == "dòng 1\ndòng 2" and ws.freeze_panes == "A2" and ws["A1"].font.bold
    notes = [r[0].value for r in wb["Ghi chú"].iter_rows()]
    assert "So sánh thông số đoàn tàu" in notes and "• Tuyến 2A ngắn hơn" in notes
    src = wb["Nguồn"]
    assert src["A3"].value == "[W1]" and src["C3"].hyperlink.target == "https://www.tokyometro.jp/en/"


def test_xlsx_without_table_puts_text_in_one_sheet():
    wb = openpyxl.load_workbook(io.BytesIO(build_file("xlsx", "Ghi nhớ", "Chỉ có chữ.\n\n- ý một", today=TODAY).data))
    assert wb.sheetnames == ["Nội dung"] and wb["Nội dung"]["A1"].value == "Ghi nhớ"


def test_pdf_has_vietnamese_text_page_numbers_and_links():
    import pymupdf
    built = build_file("pdf", "", CONTENT, SOURCES, today=TODAY)
    doc = pymupdf.open(stream=built.data, filetype="pdf")
    text = " ".join(" ".join(p.get_text() for p in doc).split())          # chữ trong ô bảng tự xuống dòng
    assert "So sánh thông số đoàn tàu" in text and "Cát Linh – Hà Đông" in text and "Tốc độ tối đa" in text
    assert any("DejaVu Sans Bold" in f[3] for f in doc[0].get_fonts()), "chữ đậm dùng font đủ dấu tiếng Việt"
    assert "Trang 1/" in text and "Nguồn" in text
    assert any(l.get("uri") == "https://www.tokyometro.jp/en/" for p in doc for l in p.get_links())
    assert doc.metadata["title"] == "So sánh thông số đoàn tàu" and built.summary.startswith("PDF, ")
    assert len(built.data) < 400_000, "font chỉ nhúng phần chữ có dùng"


def test_wide_tables_use_landscape_pages():
    row = "|" + "|".join(f"c{i}" for i in range(8)) + "|"
    md = row + "\n|" + "---|" * 8 + "\n" + row
    import pymupdf
    page = pymupdf.open(stream=build_file("pdf", "Rộng", md).data, filetype="pdf")[0]
    assert page.rect.width > page.rect.height
    assert 'w:orient="landscape"' in zipfile.ZipFile(io.BytesIO(build_file("docx", "Rộng", md).data)).read(
        "word/document.xml").decode()


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        build_file("pptx", "x", "nội dung")
    with pytest.raises(ValueError):
        build_file("pdf", "x", "   ")


# ---------------------------------------------------------------- câu xin file
@pytest.mark.parametrize("text,formats", [
    ("Làm cho tôi file Excel so sánh thông số đoàn tàu metro các nước", {"xlsx"}),
    ("Xuất câu trả lời trên ra file Word", {"docx"}),
    ("Tổng hợp các văn bản về AFC năm 2025 thành bảng Excel", {"xlsx"}),
    ("Viết báo cáo tình hình vận hành tháng 11 dưới dạng PDF", {"pdf"}),
    ("Chuyển nội dung trên sang PDF", {"pdf"}),
    ("xuất file cho tôi", set()),
])
def test_file_requests_are_recognised(text, formats):
    assert file_request(text) == frozenset(formats)


@pytest.mark.parametrize("text", [
    "File PDF của quyết định 123/QĐ-ĐS ở đâu?", "Gửi cho tôi file PDF của quyết định 123",
    "Quy định về lưu trữ file word trong công ty", "Làm sao mở file PDF bị lỗi?",
    "Hồ sơ thiết kế bản vẽ pdf của ga Cát Linh", "Thông tư 25 quy định gì về bảo trì?",
])
def test_questions_about_existing_files_are_not_file_requests(text):
    assert file_request(text) is None


def test_previous_answer_is_passed_in_full_without_progress_lines():
    long = "> Tìm trên web: abc\n> Đọc trang web: x\n\nKết quả chính [1] và [W2]. " + "x" * 3000
    turns = [Turn("user", "câu trước"), Turn("assistant", long), Turn("user", "xuất ra Word")]
    out = previous_answer(turns)
    assert "CÂU TRẢ LỜI TRƯỚC" in out and "(nguồn 1)" in out and "(nguồn W2)" in out
    assert "Tìm trên web" not in out and len(out) > 3000
    assert previous_answer([Turn("user", "xuất ra Word")]) == ""


# ---------------------------------------------------------------- công cụ tao_file trong vòng agent + gateway
class ToolLLM(FakeLLM):
    def __init__(self, script: Callable[[int, List[dict]], ToolTurn]):
        super().__init__("không dùng")
        self.script = script
        self.turns: List[dict] = []

    def chat(self, messages, tools, max_tokens=None, temperature=None) -> ToolTurn:
        self.turns.append({"messages": copy.deepcopy(messages), "tools": [t["function"]["name"] for t in tools]})
        return self.script(len(self.turns) - 1, messages)


def calls(*items) -> ToolTurn:
    return ToolTurn("", [ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(items)])


def _assistant(store, llm) -> DocumentAssistant:
    return DocumentAssistant(SearchEngine(store, [store], ABBREV), store, llm, AgentConfig(agent_mode=True),
                             outbound_guard=Blocklist(set()).assert_allowed)


def test_tao_file_saves_for_asker_and_link_is_added_by_code(indexed_store):
    saved = []
    llm = ToolLLM(lambda i, _: [
        calls(("search_internal", {"query": "thiết bị DC Duy Tân"})),
        calls(("tao_file", {"loai": "excel", "tieu_de": "Thiết bị DC", "noi_dung":
                            "## Danh sách\n\n| Thiết bị | Số lượng |\n|---|---|\n| Switch [1] | 2 |\n| Khác [7] | 1 |"})),
        ToolTurn("Đã tạo file Excel gồm danh sách thiết bị [1]."),
    ][i])
    a = _assistant(indexed_store, llm)
    a.file_sink = lambda name, data: saved.append((name, data)) or f"http://tep/{name}"
    text = "".join(a.run_stream(a.plan_agent("Làm file Excel danh sách thiết bị DC Duy Tân", user="a@vidu.vn")))
    assert "tao_file" in llm.turns[0]["tools"]
    assert "> Tạo file Excel: Thiết bị DC" in text
    assert "**Tệp tải về**" in text and "- [thiet_bi_dc.xlsx](http://tep/thiet_bi_dc.xlsx)" in text
    result = [m["content"] for m in llm.turns[2]["messages"] if m["role"] == "tool"][-1]
    assert result.startswith("Đã tạo file thiet_bi_dc.xlsx") and "KHÔNG viết đường dẫn" in result
    from src.files.uploads import media_type
    assert media_type("a.xlsx").endswith("spreadsheetml.sheet") and media_type("b.docx").endswith("document")
    wb = openpyxl.load_workbook(io.BytesIO(saved[0][1]))
    assert wb.sheetnames == ["Danh sách", "Nguồn"]
    assert wb["Nguồn"]["A2"].value == "[1]" and wb["Nguồn"]["A3"].value is None, "[7] không có thật → không vào Nguồn"


def test_tao_file_absent_without_file_sink_and_limits(indexed_store):
    llm = ToolLLM(lambda i, _: ToolTurn("Trả lời bằng chữ."))
    a = _assistant(indexed_store, llm)
    "".join(a.run_stream(a.plan_agent("câu hỏi")))
    assert "tao_file" not in llm.turns[0]["tools"]
    from src.agent.tools import MAX_FILES, Toolbox
    box = Toolbox(a, None, files=lambda n, d: "u")
    assert box.tao_file("pptx", "x", "y").startswith("loai phải là")
    assert box.tao_file("pdf", "x", "").startswith("Nội dung file trống")
    for _ in range(MAX_FILES):
        assert box.tao_file("docx", "x", "nội dung").startswith("Đã tạo file")
    assert "không tạo thêm" in box.tao_file("docx", "x", "nội dung")


def test_answer_promising_a_file_that_was_not_made_gets_a_note(indexed_store):
    llm = ToolLLM(lambda i, _: ToolTurn("Tôi đã tạo file Word cho bạn."))
    a = _assistant(indexed_store, llm)
    a.file_sink = lambda name, data: "u"
    text = "".join(a.run_stream(a.plan_agent("xuất file")))
    assert "Chưa tạo được file trong lượt này" in text and "Tệp tải về" not in text


def test_gateway_routes_file_request_to_agent_and_file_downloads(indexed_store, tmp_path):
    llm = ToolLLM(lambda i, _: [
        calls(("tao_file", {"loai": "pdf", "tieu_de": "Ghi nhớ", "noi_dung": "## Ý chính\n\n- Một\n- Hai"})),
        ToolTurn("File PDF gồm 2 ý chính."),
    ][i])
    a = _assistant(indexed_store, llm)
    ustore = UploadStore(tmp_path / "uploads")
    client = TestClient(create_app(lambda: a, KEY, files=FileFeatures(ustore, FileLinks("s", "http://testserver", ustore))))
    resp = client.post("/v1/chat/completions", json={"model": "hanoi-metro-hoi-dap", "messages": [
        {"role": "user", "content": "Tóm tắt kế hoạch bảo dưỡng"},
        {"role": "assistant", "content": "Kế hoạch gồm hai ý: một và hai [1]."},
        {"role": "user", "content": "Xuất câu trả lời trên ra PDF"}]},
        headers={"Authorization": f"Bearer {KEY}", "x-user-email": "a@hanoimetro.vn"})
    text = resp.json()["choices"][0]["message"]["content"]
    assert "**Tệp tải về**" in text
    assert "CÂU TRẢ LỜI TRƯỚC" in llm.turns[0]["messages"][1]["content"], "agent nhận đủ câu trả lời trước"
    assert getattr(a, "file_sink", None) is None, "gateway gắn kho file trên bản sao theo yêu cầu, không sửa đối tượng chung"
    url = text[text.index("(http://testserver") + 1: text.index(")", text.index("(http://testserver"))]
    got = client.get(url.replace("http://testserver", ""))
    assert got.status_code == 200 and got.content[:4] == b"%PDF"
    assert "attachment" in got.headers["content-disposition"] and got.headers["content-type"] == "application/pdf"
    shown = client.get(url.replace("http://testserver", "") + "&xem=1")
    assert shown.status_code == 200 and shown.headers["content-disposition"].startswith("inline"), "PDF mở xem trong tab"
    png = text[text.index("](http://testserver", text.index("![")) + 2: text.index(")", text.index("![") + 5)]
    img = client.get(png.replace("http://testserver", ""))
    assert img.status_code == 200 and img.headers["content-type"] == "image/png" and img.content[:4] == b"\x89PNG"
    assert "inline" in img.headers["content-disposition"], "ảnh hiện được trong khung chat"


def test_gateway_serves_word_preview_page_locked_down(indexed_store, tmp_path):
    llm = ToolLLM(lambda i, _: [calls(("tao_file", {"loai": "docx", "tieu_de": "A", "noi_dung": "Một"})), ToolTurn("Xong.")][i])
    a = _assistant(indexed_store, llm)
    ustore = UploadStore(tmp_path / "uploads")
    client = TestClient(create_app(lambda: a, KEY, files=FileFeatures(ustore, FileLinks("s", "http://testserver", ustore))))
    text = client.post("/v1/chat/completions", json={"model": "hanoi-metro-hoi-dap", "messages": [
        {"role": "user", "content": "Tạo file Word ghi nhớ"}]},
        headers={"Authorization": f"Bearer {KEY}", "x-user-email": "a@hanoimetro.vn"}).json()["choices"][0]["message"]["content"]
    i = text.index("[Xem trước](") + len("[Xem trước](")
    page = client.get(text[i: text.index(")", i)].replace("http://testserver", ""))
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert page.headers["content-disposition"].startswith("inline") and "Một" in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"] and "sandbox" in page.headers["content-security-policy"]
    k = text.index("a.docx](") + len("a.docx](")
    raw = client.get(text[k: text.index(")", k)].replace("http://testserver", "") + "&xem=1")
    assert raw.headers["content-disposition"].startswith("attachment"), "Word không mở inline được: luôn tải về"


# ---------------------------------------------------------------- xem trước: ảnh trang 1 trong câu trả lời + tab trình duyệt
def test_every_file_has_preview_page_and_thumbnail():
    import pymupdf
    for kind in ("docx", "xlsx", "pdf"):
        built = build_file(kind, "", CONTENT, SOURCES, today=TODAY)
        page = built.preview
        assert page.startswith("<!DOCTYPE html>") and "So sánh thông số đoàn tàu" in page and "<table>" in page
        assert "src=" not in page and "<script" not in page, "không tải gì từ ngoài, không chạy mã"
        assert built.thumb[:8] == b"\x89PNG\r\n\x1a\n" and built.pages == 1
        img = pymupdf.Pixmap(built.thumb)
        assert img.width > 600 and img.height < img.width * 1.5, "chỉ phần đầu trang 1, không cả trang dài"
    assert "Sheet: Thông số kỹ thuật" in build_file("xlsx", "", CONTENT, today=TODAY).preview


def test_old_artifact_blocks_are_stripped_from_history():
    from src.agent.loop import strip_artifacts
    from src.gateway.server import parse_turns
    block = ':::artifact{identifier="x" type="text/html" title="Xem trước: A"}\n````\n<!DOCTYPE html><p>a</p>\n````\n:::'
    answer = f"Đã tạo file.\n\n**Tệp tải về**\n- [a](u)\n\n{block}\n\n**Nguồn web:**\n- [W1] x"
    assert strip_artifacts(answer) == "Đã tạo file.\n\n**Tệp tải về**\n- [a](u)\n\n**Nguồn web:**\n- [W1] x"
    assert ":::artifact" not in parse_turns([{"role": "assistant", "content": answer}])[0].text


def test_answer_has_download_preview_link_and_inline_thumbnail(indexed_store):
    saved = []
    llm = ToolLLM(lambda i, _: [
        calls(("tao_file", {"loai": "docx", "tieu_de": "Ghi nhớ", "noi_dung": "## Ý chính\n\n- Một"})),
        ToolTurn("File Word gồm 1 ý."),
    ][i])
    a = _assistant(indexed_store, llm)
    a.file_sink = lambda name, data: saved.append(name) or f"http://tep/{name}?k=1"
    text = "".join(a.run_stream(a.plan_agent("Tạo file Word ghi nhớ")))
    assert saved == ["ghi_nho.docx", "ghi_nho_xem_truoc.html", "ghi_nho_trang_1.png"]
    assert ("- [ghi_nho.docx](http://tep/ghi_nho.docx?k=1) · [Xem trước](http://tep/ghi_nho_xem_truoc.html?k=1&xem=1)"
            " · 1 trang khi in") in text
    assert "![Xem trước Ghi nhớ – trang 1](http://tep/ghi_nho_trang_1.png?k=1&xem=1)" in text
    assert ":::artifact" not in text


def test_pdf_preview_opens_the_pdf_itself(indexed_store):
    saved = []
    llm = ToolLLM(lambda i, _: [calls(("tao_file", {"loai": "pdf", "tieu_de": "A", "noi_dung": "Một"})), ToolTurn("Xong.")][i])
    a = _assistant(indexed_store, llm)
    a.file_sink = lambda name, data: saved.append(name) or f"http://tep/{name}?k=1"
    text = "".join(a.run_stream(a.plan_agent("Tạo file PDF")))
    assert saved == ["a.pdf", "a_trang_1.png"] and "[Xem trước](http://tep/a.pdf?k=1&xem=1)" in text


# ---------------------------------------------------------------- xin nhiều loại file trong một câu
def test_agent_is_reminded_once_to_make_every_requested_format(indexed_store):
    seen = []

    def script(i, req):
        seen.append(req[-1])
        return [
            calls(("tao_file", {"loai": "xlsx", "tieu_de": "Bảng", "noi_dung": "## Dữ liệu\n\n| A | B |\n|---|---|\n| 1 | 2 |"})),
            ToolTurn("Đã tạo file Excel. Chưa tạo PDF."),                      # AI bỏ sót PDF
            calls(("tao_file", {"loai": "pdf", "tieu_de": "Bảng", "noi_dung": "## Dữ liệu\n\n- A = 1, B = 2"})),
            ToolTurn("Đã tạo file Excel và PDF."),
        ][i]
    a = _assistant(indexed_store, ToolLLM(script))
    a.file_sink = lambda name, data: f"http://tep/{name}?k=1"
    text = "".join(a.run_stream(a.plan_agent("tương tự 1 file excel và 1 file pdf")))
    assert "Người dùng xin cả file PDF" in seen[2]["content"]
    assert "[bang.xlsx]" in text and "[bang.pdf]" in text and text.count("Đã tạo file Excel và PDF.") == 1
    assert "Chưa tạo PDF" not in text


def test_no_reminder_when_nothing_was_made_or_single_format(indexed_store):
    from src.agent.intent import formats_named
    assert formats_named("Quy định lưu trữ file word, pdf") == frozenset({"docx", "pdf"})
    llm = ToolLLM(lambda i, _: [ToolTurn("Quy định gồm…")][i])          # không tạo file nào → không nhắc (câu hỏi thường)
    a = _assistant(indexed_store, llm)
    a.file_sink = lambda name, data: "http://tep/x"
    assert "Quy định gồm" in "".join(a.run_stream(a.plan_agent("Quy định lưu trữ file word và pdf")))


def test_file_request_with_quantity_or_for_me():
    assert file_request("tương tự 1 file excel và 1 file pdf") == frozenset({"xlsx", "pdf"})
    assert file_request("Quy định về lưu trữ file word") is None


def test_same_content_in_several_formats_shows_one_thumbnail():
    from src.agent.loop import files_block
    from src.agent.tools import MadeFile
    made = [MadeFile(f"a.{k}", f"u{k}", f"v{k}", f"t{k}", "Báo cáo A", 1) for k in ("docx", "pdf", "xlsx")]
    made.append(MadeFile("b.pdf", "ub", "vb", "tb", "Báo cáo B", 2))
    text = files_block(made)
    assert text.count("![") == 2 and "(tdocx)" in text and "(tb)" in text
    assert text.count("[Xem trước](") == 4


# ---------------------------------------------------------------- nút "Web Search" (header X-Tim-Web từ LibreChat)
class _FakeWeb:
    reader = None
    client = type("C", (), {"parallel": False})()


def _web_assistant(indexed_store, llm):
    a = _assistant(indexed_store, llm)
    a.web = _FakeWeb()
    return a


def test_force_web_reminds_agent_once_when_it_skipped_web(indexed_store):
    from src.agent import prompts
    seen = []

    def script(i, msgs):
        seen.append(msgs)
        return [ToolTurn("Theo kho nội bộ…"), ToolTurn("Đã tìm.")][i]
    a = _web_assistant(indexed_store, ToolLLM(script))
    a.force_web = True
    "".join(a.run_stream(a.plan_agent("Quy trình xử lý tàu dừng giữa khu gian")))
    assert "Web Search" in seen[0][0]["content"], "hướng dẫn có mục nút Web Search"
    assert seen[1][-1]["content"] == prompts.AGENT_MUST_WEB and len(seen) == 2, "nhắc đúng một lần"


def test_no_force_web_no_reminder(indexed_store):
    seen = []
    a = _web_assistant(indexed_store, ToolLLM(lambda i, msgs: seen.append(msgs) or [ToolTurn("Theo kho…")][i]))
    "".join(a.run_stream(a.plan_agent("Quy trình xử lý tàu dừng giữa khu gian")))
    assert len(seen) == 1 and "Web Search" not in seen[0][0]["content"]


def test_header_routes_question_to_agent_with_force_web(indexed_store, tmp_path, monkeypatch):
    from src.gateway import server
    seen = {}

    def fake_agent(assistant, turns, filters, user):
        seen["force"] = getattr(assistant, "force_web", False)
        from src.agent.assistant import Plan
        return Plan(direct="ok")
    monkeypatch.setattr(server, "_agent", fake_agent)
    a = _web_assistant(indexed_store, ToolLLM(lambda i, _: ToolTurn("x")))
    client = TestClient(create_app(lambda: a, KEY))
    body = {"model": "hanoi-metro-hoi-dap", "messages": [{"role": "user", "content": "Quy trình xử lý tàu dừng giữa khu gian"}]}
    h = {"Authorization": f"Bearer {KEY}", "x-user-email": "a@hanoimetro.vn"}
    client.post("/v1/chat/completions", json=body, headers={**h, "X-Tim-Web": "1"})
    assert seen.get("force") is True
    assert getattr(a, "force_web", False) is False, "chỉ bật trên bản sao của yêu cầu này"
    seen.clear()
    client.post("/v1/chat/completions", json=body, headers={**h, "X-Tim-Web": ""})
    assert seen.get("force") in (None, False), "nút tắt: đi đường thường"
