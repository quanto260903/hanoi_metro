"""File đính kèm (src/files): nhận file, chuẩn hóa Excel theo mẫu, phân tích văn bản gửi lên. Dữ liệu đều là giả."""

import base64
import io
import json
import zipfile
from datetime import date, datetime

import openpyxl
import pytest
from starlette.testclient import TestClient

from src.agent.assistant import DocumentAssistant
from src.config import AgentConfig
from src.files import excel as xl
from src.files.attachments import parse_messages, secret_reason, Attachment, DOCX
from src.files.excel_flow import MARKER, ExcelFlow
from src.files.review import ReviewFlow, parse_outline
from src.files.uploads import FileLinks, UploadStore
from src.gateway.server import FileFeatures, create_app
from src.indexing.indexer import Blocklist
from src.retrieval.engine import SearchEngine
from src.text.abbrev import AbbreviationDictionary

from conftest import FakeLLM, ROOT
from test_map import ids, put

KEY = "test-key"
ABBREV = AbbreviationDictionary.load(ROOT / "data" / "dictionaries" / "synonym_dict.json")
SYNONYMS = ROOT / "config" / "excel" / "ten_cot.yaml"
MB = 1024 * 1024


def xlsx(rows, title=None, merge_title=False) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    if title:
        ws.append([title])
        if merge_title:
            ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(rows[0]))
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def docx(paragraphs) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = ('<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
           f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def part(name, data, mime="application/octet-stream"):
    return {"type": "file", "file": {"filename": name, "file_data": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}


SOURCE = [["Nội dung", "Số VB", "Ngày VB", "Phòng ban", "Số tiền"],
          ["Kế hoạch bảo dưỡng", "10/KH-ĐSHN", "05/11/2024", "Phòng KT", "1.250.000"],
          ["Báo cáo sự cố", "12/BC-ĐSHN", datetime(2024, 3, 2), "Phòng ATCL", "300.000"],
          [None, None, None, None, None],
          ["Tờ trình mua sắm", "15/TTr-ĐSHN", "31/02/2024", "Phòng TC-KT", "abc"]]
TEMPLATE = [["STT", "Số hiệu", "Ngày ban hành", "Trích yếu", "Đơn vị", "Thành tiền", "Ghi chú*"]]


# ---------------------------------------------------------------------- nhận file
def test_file_parts_are_decoded_and_bad_files_reported_only_for_their_message():
    msgs = parse_messages([
        {"role": "user", "content": [{"type": "text", "text": "cũ"}, part("ghi_chu.txt", b"abc")]},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": [{"type": "text", "text": "sắp xếp theo mẫu"}, part("a.xlsx", xlsx(SOURCE)),
                                     part("macro.xlsm", b"PK"), part("x.pdf", b"not a pdf")]},
    ], 5 * MB)
    assert msgs[0].errors and msgs[0].text == "cũ"
    last = msgs[-1]
    assert [f.name for f in last.files] == ["a.xlsx"] and last.files[0].kind == "xlsx"
    assert any("macro" in e for e in last.errors) and any("PDF" in e for e in last.errors)
    big = parse_messages([{"role": "user", "content": [part("a.xlsx", xlsx(SOURCE))]}], 100)
    assert big[0].files == [] and "vượt giới hạn" in big[0].errors[0]


def test_secret_markings_and_user_tag():
    att = Attachment("pa.docx", DOCX, b"x")
    assert secret_reason(att, "CÔNG TY\nMẬT\nPhương án", "")
    assert secret_reason(att, "Phương án", "cho ý kiến #mat")
    assert secret_reason(att, "Phương án", "", blocked_md5=lambda m: m == att.md5)
    assert not secret_reason(att, "Bảo mật thông tin mạng", "")


# ---------------------------------------------------------------------- Excel
def test_values_are_converted_vietnamese_style():
    assert xl.to_number("1.250.000") == 1250000 and xl.to_number("1.234,5") == 1234.5
    assert xl.to_number("12,5") == 12.5 and xl.to_number("300.000 đ") == 300000 and xl.to_number("abc") is None
    assert xl.to_date("ngày 05 tháng 11 năm 2024") == (date(2024, 11, 5), True)
    assert xl.to_date("31/02/2024") == (None, True) and xl.to_date("Phòng KT") == (None, False)
    assert xl.first_code("Số 10/KH-ĐSHN ngày 05/11/2024") == "10/KH-ĐSHN"


def test_header_row_skips_merged_title():
    t = xl.read_table(xlsx(TEMPLATE, title="SỔ THEO DÕI VĂN BẢN", merge_title=True))
    assert t.headers[:3] == ["STT", "Số hiệu", "Ngày ban hành"] and t.first_data_row == 3
    s = xl.read_table(xlsx(SOURCE))
    assert len(s.rows) == 3 and s.row_numbers == [2, 3, 5]          # dòng trống bị bỏ, số dòng giữ đúng Excel


def test_columns_matched_by_tiers_and_unknown_left_for_review():
    src, tpl = xl.read_table(xlsx(SOURCE)), xl.read_table(xlsx(TEMPLATE))
    plan = xl.match_columns(src, tpl, xl.load_synonyms(SYNONYMS))
    got = {m.header: (xl.letter(m.src), m.tier) for m in plan.matches}
    assert got["STT"] == ("", 0)
    assert got["Số hiệu"] == ("B", 2) and got["Ngày ban hành"] == ("C", 2) and got["Trích yếu"] == ("A", 2)
    assert got["Đơn vị"] == ("D", 2) and got["Thành tiền"] == ("E", 2) and got["Ghi chú*"] == ("", None)


def test_data_tier_finds_codes_and_dates_in_unnamed_column():
    src = xl.read_table(xlsx([["Cột lạ", "Mô tả"], ["10/KH-ĐSHN ngày 05/11/2024", "a"], ["12/BC-ĐSHN ngày 02/03/2024", "b"]]))
    tpl = xl.read_table(xlsx([["Số hiệu", "Ngày ban hành"]]))
    plan = xl.match_columns(src, tpl)
    assert [(m.src, m.tier) for m in plan.matches] == [(0, 3), (0, 3)]


def test_ai_tier_only_accepts_real_free_columns():
    src = xl.read_table(xlsx([["Cột 1", "Cột 2"], ["Nguyễn Văn A", "x"]]))
    tpl = xl.read_table(xlsx([["Người thực hiện", "Ghi chú"]]))
    llm = FakeLLM(json.dumps({"Người thực hiện": "A", "Ghi chú": "Z"}))
    plan = xl.match_columns(src, tpl, (), xl.llm_proposer(lambda s, u: llm.complete(s, u), src))
    assert [(m.src, m.tier) for m in plan.matches] == [(0, 4), (None, None)]
    assert "Nguyễn Văn A" in llm.calls[0][1]


def test_transform_keeps_every_row_and_reports_bad_cells():
    src, tpl = xl.read_table(xlsx(SOURCE)), xl.read_table(xlsx(TEMPLATE))
    plan = xl.match_columns(src, tpl, xl.load_synonyms(SYNONYMS))
    plan.sort_by, plan.descending = 1, True
    out, rep = xl.transform(src, xlsx(TEMPLATE), tpl, plan)
    ws = openpyxl.load_workbook(io.BytesIO(out)).active
    rows = [[c.value for c in r] for r in ws.iter_rows(min_row=2)]
    assert rep.rows_in == rep.rows_out == 3
    assert [r[0] for r in rows] == [1, 2, 3]                               # STT đánh lại sau khi sắp xếp
    assert [r[1] for r in rows] == ["15/TTr-ĐSHN", "12/BC-ĐSHN", "10/KH-ĐSHN"]
    assert rows[2][2] == datetime(2024, 11, 5) and rows[2][5] == 1250000
    assert rows[0][2] == "31/02/2024" and rows[0][5] == "abc"             # không đoán: giữ giá trị gốc, báo lỗi
    assert any("dòng 5" in e and "31/02/2024" in e for e in rep.errors)
    assert rep.blank_columns == ["Ghi chú*"] and rep.empty_required == ["“Ghi chú”: 3 ô trống"]


def _flow(tmp_path, links=True):
    store = UploadStore(tmp_path / "uploads")
    return ExcelFlow(store, FileLinks("s", "http://gw", store) if links else None, SYNONYMS), store


def _atts():
    return [Attachment("du_lieu.xlsx", "xlsx", xlsx(SOURCE)), Attachment("Mau_so.xlsx", "xlsx", xlsx(TEMPLATE))]


def test_flow_confirms_then_edits_then_produces(tmp_path):
    flow, store = _flow(tmp_path)
    ask = flow.start("u1", _atts(), "sắp xếp theo Số hiệu tăng dần")
    assert ask.startswith(MARKER) and "`du_lieu.xlsx`" in ask and "`Mau_so.xlsx`" in ask
    assert "chưa ghép được" in ask and "Sắp xếp theo “Số hiệu”, tăng dần" in ask
    edited = flow.handle("u1", ask, "Ghi chú* = Phòng ban", [])          # không có file trong lịch sử: lấy từ kho tạm
    assert edited.startswith("Đã cập nhật.") and "| Ghi chú* | D “Phòng ban” |" in edited
    done = flow.handle("u1", edited[edited.index(MARKER):], "đồng ý", [])
    assert done.startswith("**Đã tạo file:** [Mau_so_da_chuan_hoa.xlsx](http://gw/tep/")
    assert "3 ô không chuyển được" not in done and "ô không chuyển được" in done
    assert flow.handle("u2", ask, "đồng ý", []).startswith("File đã hết hạn")   # người khác không dùng được file
    assert flow.handle("u1", ask, "hủy", []) == "Đã hủy yêu cầu chuẩn hóa Excel."
    assert flow.handle("u1", ask, "Văn bản nào quy định về bảo dưỡng đoàn tàu tại depot Phú Lương năm 2024?", []) is None


def test_template_picked_by_name_or_fewer_rows():
    a, b = _atts()
    assert ExcelFlow.pick([b, a]) == (a, b)
    c, d = Attachment("x.xlsx", "xlsx", xlsx(TEMPLATE)), Attachment("y.xlsx", "xlsx", xlsx(SOURCE))
    assert ExcelFlow.pick([c, d]) == (d, c)


def test_file_links_are_bound_to_user_and_expiry(tmp_path):
    store = UploadStore(tmp_path)
    links = FileLinks("s", "http://gw", store)
    fid = store.put("u1", "a.xlsx", b"data")
    url = links.url(fid, "a.xlsx", "u1")
    q = dict(p.split("=") for p in url.split("?")[1].split("&"))
    assert links.resolve(fid, "u1", q["e"], q["k"])[0] == 200
    assert links.resolve(fid, "u2", q["e"], q["k"])[0] == 403
    assert links.resolve(fid, "u1", "1", q["k"])[0] == 403


# ---------------------------------------------------------------------- phân tích văn bản
OUTLINE = {"tom_tat": "Phương án nâng cấp đường truyền mạng depot Phú Lương.", "cau_hoi": "Cho ý kiến",
           "muc": [{"ten": "Bảo dưỡng", "noi_dung": "Bảo dưỡng đoàn tàu tại depot Phú Lương trước khi lắp thiết bị."},
                   {"ten": "Kinh phí", "noi_dung": "Kinh phí 2 tỷ đồng."}],
           "so_hieu": ["10/KH-ĐSHN", "99/XX-YY"]}


def _reply(user: str) -> str:
    if user.endswith("JSON:") and "VĂN BẢN:" in user:
        return json.dumps(OUTLINE, ensure_ascii=False)
    if "MỤC CỦA PHƯƠNG ÁN" in user:
        return "**Phù hợp** – Kế hoạch bảo dưỡng đã có [1]."
    return "**Ý kiến đề xuất:** Đồng ý có điều kiện [1]."


@pytest.fixture
def corpus(store):
    put(store, ids(1), ["Kế hoạch bảo dưỡng đoàn tàu tại depot Phú Lương năm 2024."], so_hieu="10/KH-ĐSHN",
        trich_yeu="Kế hoạch bảo dưỡng đoàn tàu", nam=2024, loai_vb="KH")
    return store


def _assistant(store, llm):
    engine = SearchEngine(store, [store], ABBREV)
    return DocumentAssistant(engine, store, llm, AgentConfig(), outbound_guard=Blocklist(set()).assert_allowed)


PLAN_TEXT = ["PHƯƠNG ÁN NÂNG CẤP ĐƯỜNG TRUYỀN MẠNG",
             "1. Bảo dưỡng: thực hiện theo Kế hoạch 10/KH-ĐSHN tại depot Phú Lương trước khi lắp thiết bị mạng mới.",
             "2. Kinh phí: dự kiến 2 tỷ đồng từ nguồn sửa chữa thường xuyên, triển khai trong quý I năm 2025.",
             "Đề nghị các đơn vị cho ý kiến về phương án trên."]


def test_outline_keeps_only_codes_present_in_text():
    text = "\n".join(PLAN_TEXT)
    o = parse_outline(json.dumps(OUTLINE, ensure_ascii=False), text, 8)
    assert o.codes == ["10/KH-ĐSHN"] and [s.name for s in o.sections] == ["Bảo dưỡng", "Kinh phí"]
    fb = parse_outline("không phải json", text, 8)
    assert fb.sections and fb.codes == ["10/KH-ĐSHN"]


def test_review_compares_each_section_with_global_citations(corpus):
    llm = FakeLLM(_reply)
    att = Attachment("phuong_an.docx", DOCX, docx(PLAN_TEXT))
    used = []
    out = "".join(ReviewFlow(_assistant(corpus, llm)).stream(att, "\n".join(PLAN_TEXT), "", None, used))
    assert "**Tóm tắt văn bản:** Phương án nâng cấp" in out
    assert "- 10/KH-ĐSHN: có trong kho [1]" in out
    assert "| Bảo dưỡng | **Phù hợp** – Kế hoạch bảo dưỡng đã có [1]. |" in out
    assert "**Nguồn:**\n- [1] 10/KH-ĐSHN" in out and "ý kiến tham khảo" in out
    assert used == [ids(1)]
    # mục không có tài liệu nội bộ: ghi "chưa có căn cứ", không gọi LLM đối chiếu
    assert "| Kinh phí | **Chưa có căn cứ trong kho** – không tìm thấy tài liệu nội bộ liên quan. |" in out
    assert len(llm.calls) == 1 + 1 + 1                                       # dàn ý + mục có tài liệu + tổng hợp


# ---------------------------------------------------------------------- qua gateway
def _client(store, llm, tmp_path):
    a = _assistant(store, llm)
    ustore = UploadStore(tmp_path / "uploads")
    ff = FileFeatures(ustore, FileLinks("s", "http://testserver", ustore), SYNONYMS)
    return TestClient(create_app(lambda: a, KEY, files=ff))


def _post(client, messages):
    resp = client.post("/v1/chat/completions", json={"model": "hanoi-metro-hoi-dap", "messages": messages},
                       headers={"Authorization": f"Bearer {KEY}", "x-user-email": "a@hanoimetro.vn"})
    return resp.json()["choices"][0]["message"]["content"]


def test_gateway_excel_round_trip_and_download(corpus, tmp_path):
    client = _client(corpus, FakeLLM(), tmp_path)
    first = {"role": "user", "content": [{"type": "text", "text": "Sắp xếp lại theo mẫu"},
                                         part("du_lieu.xlsx", xlsx(SOURCE)), part("Mau_so.xlsx", xlsx(TEMPLATE))]}
    ask = _post(client, [first])
    assert ask.startswith(MARKER)
    done = _post(client, [first, {"role": "assistant", "content": ask}, {"role": "user", "content": "đồng ý"}])
    url = done[done.index("(http://testserver") + 1: done.index(")")]
    got = client.get(url.replace("http://testserver", ""))
    assert got.status_code == 200 and got.content[:2] == b"PK"
    assert client.get(url.replace("http://testserver", "").replace("&k=", "&k=0")).status_code == 403


def test_gateway_review_and_secret_refusal(corpus, tmp_path):
    client = _client(corpus, FakeLLM(_reply), tmp_path)
    msg = {"role": "user", "content": [{"type": "text", "text": "Cho ý kiến"}, part("pa.docx", docx(PLAN_TEXT))]}
    assert "| Bảo dưỡng | **Phù hợp**" in _post(client, [msg])
    external = _client(corpus, FakeLLM(_reply, external=True), tmp_path)
    secret = {"role": "user", "content": [{"type": "text", "text": "Cho ý kiến"}, part("pa.docx", docx(["MẬT"] + PLAN_TEXT))]}
    assert "dấu chỉ độ mật “MẬT”" in _post(external, [secret])
    bad = {"role": "user", "content": [{"type": "text", "text": "xem"}, part("a.txt", b"abc")]}
    assert "chỉ nhận PDF, DOCX hoặc XLSX" in _post(client, [bad])


def test_uploaded_file_already_in_corpus_is_not_compared_with_itself(store):
    data = docx(PLAN_TEXT)
    att = Attachment("phuong_an.docx", DOCX, data)
    put(store, att.md5, ["Phương án nâng cấp đường truyền mạng, bảo dưỡng đoàn tàu tại depot Phú Lương."],
        so_hieu="10/KH-ĐSHN", trich_yeu="Phương án mạng", nam=2024)
    llm = FakeLLM(_reply)
    out = "".join(ReviewFlow(_assistant(store, llm)).stream(att, "\n".join(PLAN_TEXT), "", None, []))
    assert "- 10/KH-ĐSHN: không tìm thấy" in out                      # chính nó: không tính là văn bản được viện dẫn
    assert "**Chưa có căn cứ trong kho**" in out and "**Nguồn:**" not in out


# ---------------------------------------------------------------------- PDF scan (src/files/scan.py)
from src.files.scan import ScanReader, ScanRefused, has_secret_stamp, scan_pages


def scanned_pdf(n_pages: int = 2) -> bytes:
    import fitz
    doc = fitz.open()
    for _ in range(n_pages):
        doc.new_page().draw_rect(fitz.Rect(50, 50, 300, 300), fill=(0.8, 0.8, 0.8))   # chỉ có hình, không lớp chữ
    return doc.tobytes()


class FakeVLM:
    def __init__(self, budget_ok=True):
        self.pages, self.budget_ok = [], budget_ok

    def check_budget(self, n):
        if not self.budget_ok:
            raise RuntimeError("vượt hạn mức VLM_BUDGET_USD=1.0 USD")

    def parse_page(self, page, num, md5):
        self.pages.append(num)
        return type("R", (), {"markdown": "\n".join(PLAN_TEXT) if num == 1 else "Trang tiếp theo của phương án mạng."})()


def test_scan_reader_sends_pages_only_after_local_secret_check():
    att = Attachment("scan.pdf", "pdf", scanned_pdf(2))
    vlm = FakeVLM()
    reader = ScanReader("vlm", 20, lambda: vlm, local=lambda data, i: "CÔNG TY\nPhương án")
    got = reader.read(att, [0, 1])
    assert sorted(vlm.pages) == [1, 2] and "Bảo dưỡng" in got[0]
    secret = ScanReader("vlm", 20, lambda: FakeVLM(), local=lambda data, i: "CÔNG TY\nMẬT\nPhương án")
    with pytest.raises(ScanRefused, match="dấu chỉ độ mật"):
        secret.read(att, [0, 1])
    with pytest.raises(ScanRefused, match="đánh dấu tài liệu mật"):
        reader.read(att, [0], user_text="cho ý kiến #mat")
    with pytest.raises(ScanRefused, match="danh sách tài liệu mật"):
        reader.read(att, [0], is_blocked=lambda m: m == att.md5)
    with pytest.raises(ScanRefused, match="VLM_BUDGET_USD"):
        ScanReader("vlm", 20, lambda: FakeVLM(budget_ok=False), local=lambda d, i: "x").read(att, [0])
    with pytest.raises(ScanRefused, match="vượt giới hạn 1 trang"):
        ScanReader("vlm", 1, lambda: vlm, local=lambda d, i: "x").read(att, [0, 1])
    assert ScanReader("rapidocr", 20, local=lambda d, i: f"trang {i}").read(att, [0, 1]) == {0: "trang 0", 1: "trang 1"}


def test_scan_helpers():
    assert scan_pages(["", "x" * 80, "  "]) == [0, 2]
    assert has_secret_stamp("CÔNG TY\nTỐI MẬT\n") and not has_secret_stamp("Bảo mật thông tin")


def test_gateway_reads_scanned_pdf_then_reviews(corpus, tmp_path):
    a = _assistant(corpus, FakeLLM(_reply))
    ustore = UploadStore(tmp_path / "uploads")
    vlm = FakeVLM()
    ff = FileFeatures(ustore, None, SYNONYMS, scan=ScanReader("vlm", 20, lambda: vlm, local=lambda d, i: "Phương án"))
    client = TestClient(create_app(lambda: a, KEY, files=ff))
    msg = {"role": "user", "content": [{"type": "text", "text": "Cho ý kiến"}, part("scan.pdf", scanned_pdf(2), "application/pdf")]}
    out = _post(client, [msg])
    assert "có 2/2 trang là bản scan" in out and "| Bảo dưỡng | **Phù hợp**" in out
    off = FileFeatures(ustore, None, SYNONYMS, scan=None)
    out = _post(TestClient(create_app(lambda: a, KEY, files=off)), [msg])
    assert "Không đọc được chữ" in out
