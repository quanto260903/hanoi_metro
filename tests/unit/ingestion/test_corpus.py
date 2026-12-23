import json
from types import SimpleNamespace

import fitz
import pytest

from src.indexing.document import load_markdown
from src.indexing.indexer import Blocklist, BlocklistNotConfigured
from src.indexing.structured import StructuredChunker
from src.ingestion.cloud_vlm import CloudVLMParser, VLMLedger
from src.ingestion.corpus import Corpus, CorpusStore, FilePlan, direct_text_markdown, load_plan

A, B, C = "a" * 32, "b" * 32, "c" * 32


def _pdf(path, pages):
    doc = fitz.open()
    for draw in pages:
        page = doc.new_page(width=595, height=842)
        draw(page)
    doc.save(path)


def _text(lines):
    def draw(page):
        for i, line in enumerate(lines):
            page.insert_text((72, 100 + 20 * i), line, fontname="helv", fontsize=11)
    return draw


def _table(page):
    page.insert_text((72, 80), "Danh muc thiet bi", fontname="helv", fontsize=11)
    xs, ys = [72, 200, 330], [100, 125, 150, 175]
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    for r, row in enumerate([("STT", "Ten"), ("1", "Switch"), ("2", "Server")]):
        for c, cell in enumerate(row):
            page.insert_text((xs[c] + 5, ys[r] + 17), cell, fontname="helv", fontsize=10)
    page.insert_text((72, 220), "Ket thuc bang", fontname="helv", fontsize=11)


def test_direct_text_keeps_order_and_does_not_duplicate_table(tmp_path):
    _pdf(tmp_path / "t.pdf", [_table])
    md = direct_text_markdown(fitz.open(tmp_path / "t.pdf")[0])
    assert md.index("Danh muc thiet bi") < md.index("|") < md.index("Ket thuc bang")
    assert md.count("Switch") == 1, "chữ trong bảng chỉ xuất hiện trong bảng Markdown"


class FakeBatchClient:
    """Batch API là dịch vụ bên ngoài: giả lập files/batches và trả kết quả như OpenAI."""

    def __init__(self, reply="# Trang scan\\nNội dung"):
        self.uploaded = []
        self.reply = reply
        self.files = SimpleNamespace(create=self._upload, content=self._content)
        self.batches = SimpleNamespace(create=self._create, retrieve=self._retrieve)
        self.state = "in_progress"

    def _upload(self, file, purpose):
        self.uploaded.append([json.loads(line) for line in file.read().decode().splitlines()])
        return SimpleNamespace(id="file-in")

    def _create(self, **kw):
        return SimpleNamespace(id="batch-1")

    def _retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, status=self.state, output_file_id="file-out" if self.state == "completed" else None, error_file_id=None)

    def _content(self, file_id):
        lines = []
        for req in self.uploaded[-1]:
            ok = not req["custom_id"].startswith(B)          # trang của file B lỗi phía API
            lines.append(json.dumps({"custom_id": req["custom_id"], "response": {
                "status_code": 200 if ok else 500,
                "body": {"choices": [{"message": {"content": self.reply}}], "usage": {"prompt_tokens": 3000, "completion_tokens": 600}} if ok else {},
            }}))
        return SimpleNamespace(text="\n".join(lines))


def _setup(tmp_path, blocked=()):
    root = tmp_path / "kho"
    (root / "CV").mkdir(parents=True)
    _pdf(root / "CV" / "916 CV-VT&QLPT.pdf", [_text(["CONG TY TNHH MTV DUONG SAT HA NOI", "So: 916/CV-VT&QLPT"]), _text([]), _text(["trang scan"])])
    _pdf(root / "CV" / "khac.pdf", [_text(["trang 1"])])
    _pdf(root / "CV" / "mat.pdf", [_text(["tai lieu mat"])])
    res = tmp_path / "ket_qua"
    res.mkdir()
    (res / "ingest_manifest.csv").write_text(
        "path,md5,pages\nCV\\916 CV-VT&QLPT.pdf,%s,3\nCV\\khac.pdf,%s,1\nCV\\mat.pdf,%s,1\n" % (A, B, C), encoding="utf-8")
    (res / "pages_routed.csv").write_text(
        "path,md5,page,route,reasons\n"
        f"x,{A},0,DIRECT_TEXT,\nx,{A},1,BLANK,\nx,{A},2,VLM,table\nx,{B},0,STANDARD_OCR,clean_scan\nx,{C},0,VLM,table\n", encoding="utf-8")
    parser = CloudVLMParser(client=SimpleNamespace(), blocklist=Blocklist(set(blocked)), ledger=VLMLedger(tmp_path / "ledger.db"))
    parser.budget, parser.price_in, parser.price_out, parser.strips, parser.dpi = 1.0, 0.10, 0.50, 1, 40
    return Corpus(root, CorpusStore(tmp_path / "corpus.db"), parser, tmp_path / "md"), load_plan(res)


def test_batch_flow_assembles_complete_files_only(tmp_path, monkeypatch):
    corpus, plans = _setup(tmp_path, blocked=[C])
    monkeypatch.setattr("src.ingestion.corpus.os.remove", lambda p: None)
    assert corpus.run_local(plans)["pages"] == 2                       # DIRECT_TEXT + BLANK; OCR đi API
    pending = corpus.pending_api_pages(plans)
    assert {(pl.md5, p) for pl, p in pending} == {(A, 2), (B, 0)}       # tài liệu mật C không có

    client = FakeBatchClient()
    assert corpus.submit_batches(plans, client, batch_pages=10) == ["batch-1"]
    req = client.uploaded[0][0]
    assert req["url"] == "/v1/chat/completions" and req["body"]["messages"][1]["content"][1]["type"] == "image_url"
    assert corpus.pending_api_pages(plans) == [], "trang đang chờ Batch không bị gửi lại"

    assert corpus.collect_batches(client)["waiting"] == 1
    client.state = "completed"
    assert corpus.collect_batches(client) == {"done": 1, "failed": 1, "waiting": 0}
    assert corpus.parser.ledger.stats()["cost_usd"] > 0

    stats = corpus.assemble(plans)
    assert stats["assembled"] == 1 and stats["incomplete"] == 1        # A đủ trang; B lỗi trang Batch
    assert [(pl.md5, p) for pl, p in corpus.pending_api_pages(plans)] == [(B, 0)], "trang lỗi được gửi lại lần sau"

    src = load_markdown(tmp_path / "md" / f"{A}.md")
    assert src.doc_id == A and src.source_file == "916 CV-VT&QLPT.pdf" and [p.number for p in src.pages] == [1, 3]
    doc, _, chunks = StructuredChunker().chunk_document(src)
    assert doc.so_hieu == "916/CV-VT&QLPT" and chunks
    assert corpus.store.file_status()[C] == "blocked"


def test_batch_submit_respects_budget(tmp_path):
    corpus, plans = _setup(tmp_path)
    corpus.parser.budget = 0.0001
    try:
        corpus.submit_batches(plans, FakeBatchClient())
        raise AssertionError("phải dừng vì hạn mức")
    except Exception as e:
        assert type(e).__name__ == "BudgetExceeded"


def test_wrapped_lines_joined_but_articles_kept_apart():
    from src.ingestion.corpus import _join_wrapped_lines
    text = ("5. Nguồn kinh phí: Chi thường xuyên từ ngân sách\nThành phố.\n6. Thời gian thực hiện: Năm 2026.\n"
            "Điều 2. Tổ chức thực hiện\n1. Công ty TNHH MTV Đường sắt Hà Nội chịu trách nhiệm\ntoàn diện về tính chính xác")
    assert _join_wrapped_lines(text).splitlines() == [
        "5. Nguồn kinh phí: Chi thường xuyên từ ngân sách",
        "Thành phố.",
        "6. Thời gian thực hiện: Năm 2026.",
        "Điều 2. Tổ chức thực hiện",
        "1. Công ty TNHH MTV Đường sắt Hà Nội chịu trách nhiệm toàn diện về tính chính xác",
    ]


def test_api_steps_refuse_without_blocklist(tmp_path):
    corpus, plans = _setup(tmp_path)
    corpus.parser.blocklist = Blocklist(set(), configured=False, problem="chưa đặt BLOCKLIST_DIR")
    with pytest.raises(BlocklistNotConfigured):
        corpus.run_vlm_sync(plans)
    with pytest.raises(BlocklistNotConfigured):
        corpus.submit_batches(plans, client=None, work_dir=tmp_path / "batches")


def test_partial_assembly_indexes_local_text_then_completes_later(tmp_path):
    corpus, plans = _setup(tmp_path, blocked=[C])
    corpus.run_local(plans)
    stats = corpus.assemble(plans, partial=True, min_partial_chars=10)
    assert stats["partial"] == 1 and stats["assembled"] == 0           # A: có text gốc, trang 3 chờ API; B: chỉ có trang API
    md = (tmp_path / "md" / f"{A}.md").read_text(encoding="utf-8")
    assert "pending_api_pages: 1" in md and "916/CV-VT&QLPT" in md
    assert corpus.store.file_status()[A] == "partial"
    assert C not in corpus.store.file_status() or corpus.store.file_status()[C] == "blocked"

    corpus.parser.ledger.record(A, 3, corpus.parser.model, "Bảng thiết bị", 10, 10, 0.0001)
    assert corpus.assemble(plans)["assembled"] == 1                     # API xong → ghép lại đủ trang, ghi đè bản tạm
    assert "pending_api_pages" not in (tmp_path / "md" / f"{A}.md").read_text(encoding="utf-8")


def test_page_that_crashed_is_retried_without_tables_then_sent_to_api(tmp_path, monkeypatch):
    corpus, plans = _setup(tmp_path, blocked=[C])
    calls = []
    real = __import__("src.ingestion.corpus", fromlist=["x"]).direct_text_markdown
    monkeypatch.setattr("src.ingestion.corpus.direct_text_markdown",
                        lambda page, tables=True: calls.append(tables) or real(page, tables))

    corpus.store.mark_inflight(A, 0, "full")             # lần trước sập khi đang trích trang 1 của A (có dò bảng)
    corpus.run_local(plans)
    assert calls == [False], "trang nghi gây sập được trích lại, bỏ bước dò bảng"
    assert corpus.store.inflight() == {} and "916/CV-VT&QLPT" in corpus.store.local_pages(A)[0]

    corpus.store.save_local(A, 0, "DIRECT_TEXT", "")       # giả lập: chưa xong, lại sập ở chế độ an toàn
    with corpus.store._conn() as c:
        c.execute("DELETE FROM local_pages WHERE md5=? AND page=0", (A,))
    corpus.store.mark_inflight(A, 0, "safe")
    corpus.run_local(plans)
    assert corpus.store.failed_local_pages() == {(A, 0)}
    assert (A, 0) in {(pl.md5, p) for pl, p in corpus.pending_api_pages(plans)}, "trang trích hỏng chuyển sang API"

    corpus.parser.ledger.record(A, 1, corpus.parser.model, "So: 916/CV-VT&QLPT (API)", 10, 10, 0.0001)
    corpus.parser.ledger.record(A, 3, corpus.parser.model, "Bảng thiết bị", 10, 10, 0.0001)
    assert corpus.assemble(plans)["assembled"] == 1
    assert "(API)" in (tmp_path / "md" / f"{A}.md").read_text(encoding="utf-8")


def test_rapidocr_reader_falls_back_to_page_text_without_engine():
    from src.ingestion.ocr import RapidOCRReader
    reader = RapidOCRReader.__new__(RapidOCRReader)
    reader._engine = None
    page = SimpleNamespace(get_text=lambda kind: "  Công văn số 916  ")
    assert reader.parse(page, 1) == "Công văn số 916"
    empty = SimpleNamespace(get_text=lambda kind: "")
    assert "trang 2" in reader.parse(empty, 2)


class FakeDetector:
    """Hướng trang do RapidOCR quyết định (chậm, phụ thuộc máy): giả lập kết quả, đếm số trang đã xét."""

    def __init__(self, rotate=0):
        self.rotate, self.seen = rotate, 0

    def check(self, page):
        self.seen += 1
        return {"ratio": 0.2, "s0": 0, "s90": 900, "s270": 5, "rotate": self.rotate}


def _image_size(body):
    import base64
    pix = fitz.Pixmap(base64.b64decode(body["messages"][1]["content"][1]["image_url"]["url"].split(",", 1)[1]))
    return pix.width, pix.height


def test_unchecked_page_is_turned_before_it_is_sent(tmp_path, monkeypatch):
    corpus, plans = _setup(tmp_path, blocked=[C])
    corpus.detector = FakeDetector(rotate=90)
    monkeypatch.setattr("src.ingestion.corpus.os.remove", lambda p: None)
    client = FakeBatchClient()
    corpus.submit_batches(plans, client, batch_pages=10, work_dir=tmp_path / "batches")
    assert corpus.detector.seen == 2, "mọi trang gửi đi đều đã được xét hướng"
    w, h = _image_size(client.uploaded[0][0]["body"])
    assert w > h, "trang A4 dọc được xoay 90° trước khi chụp ảnh gửi đi"
    assert corpus.store.rotations() == {(A, 3): 90, (B, 1): 90}


def test_page_read_sideways_is_sent_again_and_file_reassembled(tmp_path, monkeypatch):
    from src.ingestion.orient import save
    corpus, plans = _setup(tmp_path, blocked=[C])
    corpus.detector = FakeDetector(rotate=0)
    monkeypatch.setattr("src.ingestion.corpus.os.remove", lambda p: None)
    corpus.run_local(plans)
    corpus.parser.ledger.record(A, 3, corpus.parser.model, "SO 3184 BIA", 1, 1, 0.0)    # đã đọc khi trang còn nằm ngang
    corpus.parser.ledger.record(B, 1, corpus.parser.model, "trang B", 1, 1, 0.0)
    assert corpus.assemble(plans)["assembled"] == 2 and "3184" in (tmp_path / "md" / f"{A}.md").read_text(encoding="utf-8")
    assert corpus.pending_api_pages(plans) == []

    save(corpus.store.path, A, 3, {"ratio": .2, "s0": 0, "s90": 900, "s270": 5, "rotate": 90}, reread=True)
    save(corpus.store.path, B, 1, {"ratio": 9, "s0": None, "s90": None, "s270": None, "rotate": 0}, reread=True)
    assert [(pl.md5, p) for pl, p in corpus.pending_api_pages(plans)] == [(A, 2)], "trang đứng thẳng không bị gửi lại"

    client = FakeBatchClient(reply="SO 5184 DUNG")
    corpus.submit_batches(plans, client, batch_pages=10, work_dir=tmp_path / "batches")
    assert corpus.detector.seen == 0 and _image_size(client.uploaded[0][0]["body"])[0] > _image_size(client.uploaded[0][0]["body"])[1]
    client.state = "completed"
    corpus.collect_batches(client)
    assert corpus.store.reread_pages() == set() and corpus.store.file_status()[A] == "stale"
    assert corpus.assemble(plans)["assembled"] == 1
    text = (tmp_path / "md" / f"{A}.md").read_text(encoding="utf-8")
    assert "5184" in text and "3184" not in text


def test_sync_reread_overwrites_the_old_reading(tmp_path):
    from src.ingestion.orient import save
    corpus, plans = _setup(tmp_path, blocked=[C, B])
    corpus.detector = FakeDetector()
    corpus.parser.ledger.record(A, 3, corpus.parser.model, "cu", 1, 1, 0.0)
    save(corpus.store.path, A, 3, {"ratio": .2, "s0": 0, "s90": 900, "s270": 5, "rotate": 270}, reread=True)
    sent = []

    def fake_create(**kw):
        sent.append(kw)
        return iter([SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(content="moi"))])])
    corpus.parser._create_with_retry = fake_create
    assert corpus.run_vlm_sync(plans, workers=1)["pages"] == 1 and len(sent) == 1
    assert corpus.parser.ledger.get(A, 3, corpus.parser.model)[0] == "moi" and corpus.store.reread_pages() == set()


def test_rotation_job_lists_split_read_and_unread_pages(tmp_path):
    corpus, plans = _setup(tmp_path, blocked=[C])
    corpus.parser.ledger.record(A, 3, corpus.parser.model, "x", 1, 1, 0.0)
    corpus.rotation_jobs(plans, tmp_path / "a.json")
    corpus.rotation_jobs(plans, tmp_path / "b.json", read_only=True)
    unread, read = (json.loads((tmp_path / f).read_text(encoding="utf-8")) for f in ("a.json", "b.json"))
    assert [(j["md5"], j["pages"], j["reread"]) for j in unread] == [(B, [1], [])]
    assert [(j["md5"], j["pages"], j["reread"]) for j in read] == [(A, [3], [3])]


def _scan(ratio, lines):
    """Trang có ảnh phủ `ratio` chiều cao và vài dòng chữ đè lên (dòng chữ ký số của văn thư)."""
    def draw(page):
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40))
        pix.clear_with(230)
        page.insert_image(fitz.Rect(0, 0, 595, 842 * ratio), pixmap=pix, keep_proportion=False)
        _text(lines)(page)
    return draw


def test_scan_with_only_a_signature_line_is_sent_to_api(tmp_path):
    long_text = [f"Noi dung van ban dong so {i} co san chu" for i in range(12)]
    _pdf(tmp_path / "a.pdf", [_scan(1, ["SAO Y; UBND; 16/12/2025 13:35:34"]), _scan(1, long_text),
                              _scan(0.3, ["Hinh 1. So do tuyen"]), _text(["Trang ngan"])])
    plan = FilePlan(A, "a.pdf", 4, {p: "DIRECT_TEXT" for p in range(4)})
    parser = CloudVLMParser(ledger=VLMLedger(tmp_path / "ledger.db"), blocklist=Blocklist(set()), client=SimpleNamespace())
    corpus = Corpus(tmp_path, CorpusStore(tmp_path / "corpus.db"), parser, tmp_path / "out")
    corpus.run_local({A: plan}, workers=1)
    assert [p for _, p in corpus.pending_api_pages({A: plan})] == [0]
    assert corpus.assemble({A: plan})["incomplete"] == 1, "chưa đọc trang 1 thì chưa coi là xong"

    parser.ledger.record(A, 1, parser.model, "QUYET DINH phe duyet du an", 1, 1, 0.0)
    assert corpus.assemble({A: plan})["assembled"] == 1
    text = (tmp_path / "out" / f"{A}.md").read_text(encoding="utf-8")
    assert "<!-- TRANG 1 [VLM] -->\n\nQUYET DINH" in text and "<!-- TRANG 2 [DIRECT_TEXT] -->" in text
