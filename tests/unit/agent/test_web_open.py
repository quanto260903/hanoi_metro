"""Tìm toàn web qua Tavily / Exa + con đọc trang riêng (WEB_SEARCH_PROVIDER, WEB_READER, bản test 17/12)."""
import json
from typing import List

import httpx
import pytest

from src.agent.intent import needs_web
from src.agent.llm import ToolCall, ToolTurn
from src.agent.reader import UNVERIFIED, PageReader, split_parts, verify_quotes
from src.agent.tools import WebTools
from src.agent.web import (ExaClient, QueryRejected, TavilyClient, WebAuditLog, WebHit, WebPage, WebUnavailable,
                           QueryGuard, host_allowed, internal_host)
from src.config import DEFAULT_PUBLIC_ISSUERS

from conftest import FakeLLM
from unit.agent.test_loop import ToolLLM, _assistant, _tool_results, calls, scripted


# ---------------------------------------------------------------- chặn địa chỉ nội bộ khi mở mọi trang
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "10.0.0.5", "192.168.112.194", "172.18.0.2", "qdrant",
                                  "hanoi-agent", "may.local", "[::1]", "169.254.169.254", "0.0.0.0"])
def test_internal_hosts_never_allowed_even_without_domain_list(host):
    assert internal_host(host.strip("[]")) or internal_host(host)
    assert not host_allowed(f"http://{host}:8080/x", [])


def test_public_hosts_allowed_when_domain_list_empty():
    assert host_allowed("https://webstore.iec.ch/en/publication/7118", [])
    assert host_allowed("https://vanban.chinhphu.vn/x", [])
    assert not host_allowed("ftp://vanban.chinhphu.vn/x", [])


# ---------------------------------------------------------------- Tavily / Exa (HTTP giả)
def _mock(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_tavily_basic_and_advanced_depth_and_hits():
    sent: List[dict] = []

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        sent.append({"path": req.url.path, "auth": req.headers.get("authorization"), **body})
        return httpx.Response(200, json={"results": [
            {"title": "IEC 62497-1", "url": "https://webstore.iec.ch/7118", "content": "Insulation  coordination",
             "published_date": "2010-02-01"},
            {"title": "Nội bộ", "url": "http://10.0.0.1/x", "content": "lọt"},
            {"title": "Trùng", "url": "https://webstore.iec.ch/7118", "content": "x"}]})

    c = TavilyClient("k-test", [], max_results=6, client=_mock(handler), check_dns=False)
    hits = c.search("IEC 62497-1 clearance")
    assert [h.url for h in hits] == ["https://webstore.iec.ch/7118"], "bỏ địa chỉ nội bộ và trùng"
    assert hits[0].snippet == "Insulation coordination" and hits[0].published == "2010-02-01"
    c.search("IEC 62497-1 clearance", deep=True)
    c.search("IEC 62497-1 clearance")                      # đệm: không gửi lại
    assert [s["search_depth"] for s in sent] == ["basic", "advanced"]
    assert sent[0]["auth"] == "Bearer k-test" and sent[0]["path"] == "/search" and "include_domains" not in sent[0]


def test_exa_auto_and_deep_lite_with_highlights():
    sent: List[dict] = []

    def handler(req: httpx.Request):
        sent.append({"key": req.headers.get("x-api-key"), **json.loads(req.content)})
        return httpx.Response(200, json={"results": [{"title": "T", "url": "https://a.org/p", "publishedDate":
                                                      "2024-05-06T00:00:00Z", "highlights": ["đoạn 1", "đoạn 2"]}]})

    c = ExaClient("e-test", [], client=_mock(handler), check_dns=False)
    hits = c.search("metro CBTC")
    c.search("metro CBTC", deep=True)
    assert [s["type"] for s in sent] == ["auto", "deep-lite"] and sent[0]["key"] == "e-test"
    assert "highlights" in sent[0]["contents"]
    assert hits[0].snippet == "đoạn 1 … đoạn 2" and hits[0].published == "2024-05-06"


def test_quota_and_bad_key_are_reported_not_crashing():
    from src.agent.web import WebBlocked
    c = TavilyClient("k", [], client=_mock(lambda r: httpx.Response(432, json={})), check_dns=False)
    with pytest.raises(WebBlocked):
        c.search("x y")
    c = ExaClient("k", [], client=_mock(lambda r: httpx.Response(401, json={})), check_dns=False)
    with pytest.raises(WebUnavailable):
        c.search("x y")


def test_extract_refuses_internal_url():
    c = TavilyClient("k", [], client=_mock(lambda r: httpx.Response(200, json={})), check_dns=False)
    with pytest.raises(QueryRejected):
        c.extract("http://qdrant:6333/collections")


def test_fetch_follows_links_only_to_public_pages_and_caches():
    n = {"get": 0}

    def handler(req: httpx.Request):
        n["get"] += 1
        html = ("<html><head><title>Trang</title></head><body><main>" + "Nội dung chính. " * 40 +
                '<a href="/tiep">Đọc tiếp</a><a href="http://192.168.1.1/admin">Quản trị</a></main></body></html>')
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    c = TavilyClient("k", [], client=_mock(handler), check_dns=False)
    page = c.fetch("https://a.org/bai")
    c.fetch("https://a.org/bai")
    assert n["get"] == 1, "trang đã tải được nhớ"
    assert page.links == [("Đọc tiếp", "https://a.org/tiep")], "liên kết nội bộ bị bỏ"


# ---------------------------------------------------------------- con đọc
PAGE = "Điều 5. Thiết bị chuyển mạch phải kiểm tra định kỳ 6 tháng một lần.\nĐiều 6. Hồ sơ lưu 10 năm."


def test_verify_quotes_marks_invented_quotes():
    notes = ('TÓM TẮT: …\nTRÍCH DẪN:\n- (Điều 5) "Thiết bị chuyển mạch phải kiểm tra định kỳ 6 tháng"\n'
             '- (Điều 7) "Thiết bị phải thay mới sau 5 năm sử dụng"')
    out, total, bad = verify_quotes(notes, PAGE)
    assert (total, bad) == (2, 1)
    assert out.splitlines()[2].endswith('6 tháng"') and out.splitlines()[3].endswith(UNVERIFIED)


def test_verify_quotes_ignores_case_accents_spacing_and_ellipsis():
    out, total, bad = verify_quotes('- (Điều 5) "thiet bi  chuyen mach … dinh ky 6 thang"', PAGE)
    assert (total, bad) == (1, 0)


def test_split_parts_cuts_on_paragraphs():
    text = ("A" * 50 + "\n\n") * 10
    parts = split_parts(text, 200)
    assert "".join(parts) == text and all(len(p) <= 200 for p in parts)


class ReaderLLM(FakeLLM):
    def __init__(self, reply):
        super().__init__(reply)
        self.last_usage = (1000, 100)


def test_reader_reads_long_page_in_parallel_parts_and_counts_tokens():
    llms: List[ReaderLLM] = []

    def factory():
        llms.append(ReaderLLM('LIÊN QUAN: cao\nTRÍCH DẪN:\n- (Điều 5) "Thiết bị chuyển mạch phải kiểm tra"'))
        return llms[-1]

    text = (PAGE + "\n\n") * 40
    r = PageReader(factory, "Công ty X", max_chars=len(text) // 3 + 300, max_parts=3, today="17/12/2026").read(
        text, "chu kỳ kiểm tra thiết bị", "TT 25", "https://a.org/tt25")
    assert r.calls == 3 and r.tokens_in == 3000 and r.tokens_out == 300 and r.unverified == 0
    assert "[Phần 1/3]" in r.notes and "[Phần 3/3]" in r.notes
    system, user = llms[0].calls[0]
    assert "17/12/2026" in system and "Công ty X" in system and "MỤC ĐÍCH ĐỌC: chu kỳ kiểm tra thiết bị" in user


def test_reader_keeps_most_relevant_parts_when_page_too_long():
    text = "\n\n".join(["mở đầu " * 30] + ["chuyện khác " * 30] * 4 + ["bảo trì thang cuốn " * 30])
    r = PageReader(lambda: ReaderLLM("LIÊN QUAN: một phần"), "X", max_chars=len(text) // 6 + 5, max_parts=2).read(
        text, "bảo trì thang cuốn", "t", "https://a.org")
    assert r.calls == 2 and "bỏ qua" in r.notes


# ---------------------------------------------------------------- công cụ: tìm kỹ có trần, đọc qua con đọc, dự phòng trích
class ApiWeb:
    parallel = True

    def __init__(self, page_text="Điều 5. Thiết bị chuyển mạch phải kiểm tra định kỳ 6 tháng một lần. " * 10,
                 fetch_fails=False):
        self.searches: List[tuple] = []
        self.extracted: List[str] = []
        self.page_text = page_text
        self.fetch_fails = fetch_fails

    def search(self, query, deep=False):
        self.searches.append((query, deep))
        return [WebHit("TT 25", "https://vbpl.vn/tt25", "đoạn"), WebHit("IEC", "https://iec.ch/a", "x", "2020-01-01")]

    def fetch(self, url):
        if self.fetch_fails:
            raise WebUnavailable("Trang trả lỗi HTTP 403")
        return WebPage(url, "Thông tư 25", self.page_text, links=[("Phụ lục", "https://iec.ch/phu-luc")])

    def extract(self, url):
        self.extracted.append(url)
        return WebPage(url, "", self.page_text, via="tavily")


def _open_web(tmp_path, client, reader_reply='LIÊN QUAN: cao\nTRÍCH DẪN:\n- (Điều 5) "phải kiểm tra định kỳ 6 tháng"',
              deep_max=2, snippet_only=("vbpl.vn",)):
    reader = PageReader(lambda: ReaderLLM(reader_reply), "Công ty X", max_chars=50_000)
    return WebTools(client, QueryGuard(DEFAULT_PUBLIC_ISSUERS.split(",")), WebAuditLog(tmp_path / "w.jsonl"),
                    snippet_only=list(snippet_only), reader=reader, deep_max=deep_max)


def test_open_web_agent_reads_through_reader_and_limits_deep_searches(indexed_store, tmp_path):
    web = ApiWeb()
    llm = ToolLLM(scripted(
        calls(("web_search", {"query": "IEC 62497-1", "muc_do": "ky"}),
              ("web_search", {"query": "phối hợp cách điện", "muc_do": "ky"}),
              ("web_search", {"query": "insulation coordination railway", "muc_do": "ky"})),
        calls(("web_fetch", {"url": "https://iec.ch/a", "muc_dich": "chu kỳ kiểm tra"}),
              ("web_fetch", {"url": "https://vbpl.vn/tt25", "muc_dich": "chu kỳ kiểm tra"})),
        calls(("web_fetch", {"url": "https://iec.ch/phu-luc", "muc_dich": "phụ lục"})),
        ToolTurn("Kiểm tra 6 tháng một lần [W1]."),
    ))
    a = _assistant(indexed_store, llm, web=_open_web(tmp_path, web))
    plan = a.plan_agent("Chu kỳ kiểm tra thiết bị theo IEC 62497-1?", user="a@vidu.vn")
    text = "".join(a.run_stream(plan))

    assert [d for _, d in web.searches] == [True, True, False], "WEB_DEEP_MAX=2: lần thứ 3 tự hạ về tìm nhanh"
    first = _tool_results(llm.turns[1])
    assert any("hết 2 lần tìm kỹ" in r for r in first)
    assert "Hôm nay là" in llm.turns[0]["messages"][0]["content"], "hướng dẫn kiểu trợ lý nghiên cứu"
    reads = _tool_results(llm.turns[2])[-2:]
    assert all("BẢN GHI CHÉP CỦA TRỢ LÝ ĐỌC" in r for r in reads)
    assert web.extracted == ["https://vbpl.vn/tt25"], "trang chặn tải tự động → nhờ dịch vụ trích"
    assert "nội dung do tavily trích" in reads[1]
    assert "BẢN GHI CHÉP" in _tool_results(llm.turns[3])[-1], "được đọc liên kết trên trang đã đọc"
    assert plan.usage["reader_pages"] == 3 and plan.usage["reader_tokens_in"] == 3000
    assert "Kiểm tra 6 tháng một lần" in text


def test_fetch_failure_falls_back_to_extract_and_raw_mode(tmp_path, indexed_store):
    web = ApiWeb(fetch_fails=True)
    tools = _open_web(tmp_path, web, snippet_only=())
    from src.agent.tools import Toolbox
    box = Toolbox(_assistant(indexed_store, ToolLLM(scripted())), None, web=tools, user="a")
    box.web_search("IEC")
    out = box.web_fetch("https://iec.ch/a", find="Điều 5", nguyen_van=True)
    assert web.extracted == ["https://iec.ch/a"] and "Điều 5. Thiết bị" in out and "BẢN GHI CHÉP" not in out
    assert box.web_fetch("https://evil.example/x", muc_dich="x").startswith("Chỉ đọc được trang")
    assert "BẢN GHI CHÉP" in box.web_fetch("http://www.iec.ch/a/", muc_dich="x"), "cùng trang, khác www / giao thức"


def test_query_guard_still_applies_in_open_mode(tmp_path, indexed_store):
    web = ApiWeb()
    from src.agent.tools import Toolbox
    box = Toolbox(_assistant(indexed_store, ToolLLM(scripted())), None, web=_open_web(tmp_path, web), user="a")
    out = box.web_search("916/CV-VT&QLPT kế hoạch khảo sát AFC")
    assert out.startswith("Câu tìm kiếm bị từ chối") and web.searches == []


# ---------------------------------------------------------------- định tuyến rộng
@pytest.mark.parametrize("text", [
    "IEC 62497-1 quy định khoảng cách cách điện thế nào?",
    "Giá thị trường thang cuốn nhà ga hiện nay khoảng bao nhiêu?",
    "Kinh nghiệm các nước về bảo trì tàu metro",
    "Nghị định mới nhất về đường sắt đô thị",
    "Công nghệ CBTC là gì",
    "Tìm kỹ giúp tôi: suất đầu tư của các tuyến đường sắt đô thị ở Việt Nam so với một số nước Đông Nam Á",
])
def test_needs_web_for_outside_knowledge(text):
    assert needs_web(text)


@pytest.mark.parametrize("text", [
    "Ai soạn kế hoạch khảo sát hệ thống AFC?",
    "Thiết bị nào tại DC Duy Tân bị hỏng?",
    "Liệt kê công văn tháng 9/2025 của phòng VT&QLPT",
])
def test_internal_questions_not_sent_to_web(text):
    assert not needs_web(text)


# ---------------------------------------------------------------- 17/12 chiều: bộ chặn, đọc 3 bậc, ngân sách, nhật ký
@pytest.mark.parametrize("text", ["trạm biến áp 110/22 kV", "vận hành 24/7", "tỷ lệ 1/3 đoàn tàu", "EN 50128:2011/A2:2020",
                                  "IEEE 1474.1-2004/Cor 1", "TCVN 9206:2012/ISO", "giờ cao điểm 6h30/9h00",
                                  "Nghị định 25/2025/NĐ-CP", "QCVN 08:2018/BGTVT"])
def test_guard_allows_technical_slash_notation(text):
    QueryGuard(DEFAULT_PUBLIC_ISSUERS.split(",")).check(text)


@pytest.mark.parametrize("text", ["công văn 1135/CV-ĐSHN", "hợp đồng 12/2025/HĐ-ĐSHN", "916/CV-VT&QLPT", "231/BC-BĐT"])
def test_guard_still_blocks_internal_numbers(text):
    with pytest.raises(QueryRejected):
        QueryGuard(DEFAULT_PUBLIC_ISSUERS.split(",")).check(text)


class HighlightWeb(ApiWeb):
    def __init__(self, highlight="Đoạn liên quan: cửa chắn sân ga hỏng do động cơ và cảm biến. " * 20, **kw):
        super().__init__(**kw)
        self.highlight = highlight
        self.asked: List[tuple] = []
        self.fetched: List[str] = []

    def highlights(self, url, query, max_chars=7000):
        self.asked.append((url, query, max_chars))
        if not self.highlight:
            raise WebUnavailable("không có")
        return WebPage(url, "", self.highlight, via="exa-doan")

    def fetch(self, url):
        self.fetched.append(url)
        return super().fetch(url)


def _box(tmp_path, indexed_store, web, **kw):
    from src.agent.tools import Toolbox
    tools = _open_web(tmp_path, web, snippet_only=())
    for k, v in kw.items():
        setattr(tools, k, v)
    return Toolbox(_assistant(indexed_store, ToolLLM(scripted())), None, web=tools, user="a")


def test_fetch_uses_highlights_first_then_full_read_on_second_call(tmp_path, indexed_store):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.web_search("cửa chắn sân ga")
    out = box.web_fetch("https://iec.ch/a", muc_dich="sự cố thường gặp của cửa chắn sân ga")
    assert "ĐOẠN LIÊN QUAN" in out and web.fetched == [], "bậc 2: không tải trang gốc, không gọi con đọc"
    assert web.asked[0][1] == "sự cố thường gặp của cửa chắn sân ga" and web.asked[0][2] == 7000
    out = box.web_fetch("https://iec.ch/a", muc_dich="bảng số liệu")
    assert "BẢN GHI CHÉP" in out and web.fetched == ["https://iec.ch/a"], "đọc lại = đọc đầy đủ"
    assert "đã được đọc đầy đủ" in box.web_fetch("https://iec.ch/a", muc_dich="x"), "đã đọc đầy đủ: không đọc lại"
    assert len(web.fetched) == 1


def test_day_du_and_official_pages_skip_highlights(tmp_path, indexed_store):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.web_search("luật")
    assert "BẢN GHI CHÉP" in box.web_fetch("https://iec.ch/a", muc_dich="x", day_du=True)
    assert "BẢN GHI CHÉP" in box.web_fetch("https://vbpl.vn/tt25", muc_dich="ngày hiệu lực")
    assert web.asked == []


def test_purpose_with_internal_number_is_not_sent_to_search_service(tmp_path, indexed_store):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.web_search("thang máy")
    out = box.web_fetch("https://iec.ch/a", muc_dich="so với công văn 1135/CV-ĐSHN về bảo trì thang máy")
    assert web.asked == [] and "BẢN GHI CHÉP" in out, "không chặn câu hỏi: chuyển sang con đọc (không gửi cho Exa)"


def test_short_or_missing_highlights_fall_back_to_full_read(tmp_path, indexed_store):
    web = HighlightWeb(highlight="ngắn")
    box = _box(tmp_path, indexed_store, web)
    box.web_search("x")
    assert "BẢN GHI CHÉP" in box.web_fetch("https://iec.ch/a", muc_dich="y")


def test_soft_budget_warns_then_stops(tmp_path, indexed_store):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    outs = [box.web_search(f"câu tìm {i}") for i in range(10)]
    assert "Ngân sách" not in outs[3] and "Ngân sách" in outs[4], "quá 4 lần: vẫn tìm nhưng nhắc trả lời"
    assert outs[8].startswith("Đã tìm quá nhiều"), "quá gấp đôi: dừng"
    assert len(web.searches) == 8


def test_deep_mode_gets_bigger_budget_and_highlights(tmp_path, indexed_store):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.deep_mode = True
    outs = [box.web_search(f"q {i}") for i in range(6)]
    assert all("Ngân sách" not in o for o in outs)
    box.web_fetch("https://iec.ch/a", muc_dich="z")
    assert web.asked[0][2] == 15000


def test_reader_drops_reference_list():
    from src.agent.reader import cut_references
    text = "Kết quả chính: động cơ hỏng nhiều nhất.\n" * 40 + "References\n1. A 2020\n2. B 2021\n"
    out, cut = cut_references(text)
    assert cut and "A 2020" not in out
    assert not cut_references("Tài liệu tham khảo\n" + "nội dung\n" * 50)[1], "đề mục ở đầu (mục lục) không cắt"


def test_debug_report_written_with_steps(tmp_path, indexed_store):
    web = HighlightWeb()
    debug = tmp_path / "kt"
    llm = ToolLLM(scripted(
        calls(("web_search", {"query": "cửa chắn sân ga sự cố"})),
        calls(("web_fetch", {"url": "https://iec.ch/a", "muc_dich": "sự cố thường gặp"})),
        ToolTurn("Động cơ hay hỏng [W2]."),
    ))
    tools = _open_web(tmp_path, web, snippet_only=())
    tools.debug_dir = debug
    a = _assistant(indexed_store, llm, web=tools)
    "".join(a.run_stream(a.plan_agent("Cửa chắn sân ga hay hỏng gì?", user="a@vidu.vn")))
    files = list(debug.glob("*.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert "Cửa chắn sân ga hay hỏng gì?" in text and "bậc 2" in text and "Đoạn liên quan: cửa chắn" in text
    assert "## Câu trả lời cuối" in text and "Động cơ hay hỏng" in text


@pytest.fixture(autouse=True)
def _reader_for_all_pages(monkeypatch, request):
    """Trang thử trong file này đều ngắn: mặc định cho qua con đọc để thử luồng con đọc; test trang ngắn tự bật lại."""
    if "short_page" not in request.node.name:
        monkeypatch.setattr("src.agent.tools.FULL_RAW_MAX", 0)


def test_short_page_full_read_returns_raw_text_without_reader(tmp_path, indexed_store):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.web_search("x")
    out = box.web_fetch("https://iec.ch/a", muc_dich="y", day_du=True)
    assert "TOÀN VĂN TRANG" in out and "BẢN GHI CHÉP" not in out
    assert box.reader_usage["pages"] == 0


def test_short_page_read_twice_is_not_fetched_again(tmp_path, indexed_store):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.web_search("x")
    box.web_fetch("https://iec.ch/a", muc_dich="y", day_du=True)
    out = box.web_fetch("https://iec.ch/a", muc_dich="z", day_du=True)
    assert "đã được đọc đầy đủ" in out and web.fetched == ["https://iec.ch/a"]


def test_fact_check_accepts_foreign_number_formats_but_flags_invented_ones():
    from src.agent.assistant import unsupported_facts
    ctx = "Island Line 1.9 minutes; 75,000 passengers; 22.15 %; October 2017; 2024年12月7日"
    assert unsupported_facts("1,9 phút, 75.000 khách, 22,15%, 10/2017, 12/2024, bịa 4,44 và 9/2019", ctx) == ["4,44", "9/2019"]


def test_short_page_raw_text_stops_at_total_cap(tmp_path, indexed_store, monkeypatch):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.web_search("x")
    first = box.web_fetch("https://iec.ch/a", muc_dich="y", day_du=True)
    assert "TOÀN VĂN TRANG" in first
    monkeypatch.setattr("src.agent.tools.RAW_TOTAL_MAX", box._raw_chars)      # trần đã đầy
    box.web_search("luật")
    second = box.web_fetch("https://vbpl.vn/tt25", muc_dich="ngày hiệu lực")
    assert "BẢN GHI CHÉP" in second and "TOÀN VĂN TRANG" not in second, "hết trần: trang ngắn cũng qua con đọc"


def test_short_page_nearly_empty_is_not_counted_in_budget(tmp_path, indexed_store, monkeypatch):
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.web_search("x")
    monkeypatch.setattr("src.agent.tools.EMPTY_PAGE_CHARS", 10 ** 6)     # trang thử coi như trang vỏ
    out = box.web_fetch("https://iec.ch/a", muc_dich="y", day_du=True)
    assert "gần như không có nội dung" in out and box._pages == 0


def test_same_page_twice_in_parallel_is_read_once(tmp_path, indexed_store):
    from src.agent.tools import url_key
    web = HighlightWeb()
    box = _box(tmp_path, indexed_store, web)
    box.web_search("x")
    box._inflight.add((url_key("https://iec.ch/a"), None, False))       # lệnh song song khác đang đọc trang này
    assert "đang được đọc" in box.web_fetch("https://iec.ch/a", muc_dich="y")
    assert web.asked == [] and web.fetched == []


def test_url_key_same_page_with_encoded_spaces():
    from src.agent.tools import url_key
    a = "https://www.example.com/up/MSY 520 Modes of EMU operation.pdf"
    b = "https://example.com/up/MSY%20520%20Modes%20of%20EMU%20operation.pdf"
    assert url_key(a) == url_key(b)
    assert url_key("https://example.com/a%2Fb") != url_key("https://example.com/a/c")


# ---------------------------------------------------------------- tìm kỹ chỉ cho câu thuộc lĩnh vực công ty (21/12)
def test_work_related_detector(tmp_path):
    from src.agent.intent import work_related
    assert not work_related("Luật bộ đội năm 2027 có gì thay đổi không?")
    assert not work_related("Cách nấu gà luộc ngon"), "'gà' bỏ dấu là 'ga' nhưng danh mục chỉ có cụm 'nhà ga', 'ga ngầm'…"
    assert not work_related("Tàu sân bay lớn nhất thế giới")
    assert work_related("Tiêu chuẩn PCCC cho nhà ga ngầm") and work_related("Kinh nghiệm vận hành metro GoA4 ở các nước")
    assert work_related("Quy định về tín hiệu CBTC trên thế giới") and work_related("đoàn  tàu tuyến 3")
    assert work_related("Chu kỳ kiểm tra thiết bị theo IEC 62497-1?"), "mã tiêu chuẩn kỹ thuật"
    custom = tmp_path / "t.txt"
    custom.write_text("# chú thích\nxe đạp\n", encoding="utf-8")
    assert work_related("giá xe đạp", custom) and not work_related("giá ô tô", custom)
    assert work_related("bất kỳ", tmp_path / "khong_co.txt"), "thiếu file danh mục: không hạn chế"


def _deep_run(tmp_path, indexed_store, question, history=""):
    web = ApiWeb()
    llm = ToolLLM(scripted(calls(("web_search", {"query": "luật nghĩa vụ quân sự 2027", "muc_do": "ky"})), ToolTurn("Xong [W1].")))
    a = _assistant(indexed_store, llm, web=_open_web(tmp_path, web))
    "".join(a.run_stream(a.plan_agent(question, history=history, user="a@vidu.vn")))
    return web, _tool_results(llm.turns[1])


def test_unrelated_question_is_demoted_to_quick_search(tmp_path, indexed_store):
    web, results = _deep_run(tmp_path, indexed_store, "Luật bộ đội năm 2027 có gì thay đổi không?")
    assert [d for _, d in web.searches] == [False], "ngoài lĩnh vực: code ép tìm thường"
    assert "ngoài lĩnh vực công việc" in results[0]


def test_unrelated_question_can_still_search_deep_when_asked(tmp_path, indexed_store):
    web, _ = _deep_run(tmp_path, indexed_store, "Tìm kỹ giúp tôi luật nghĩa vụ quân sự 2027")
    assert [d for _, d in web.searches] == [True]


def test_work_question_and_its_follow_up_keep_deep_search(tmp_path, indexed_store):
    web, _ = _deep_run(tmp_path, indexed_store, "Kinh nghiệm vận hành metro GoA4 ở các nước")
    assert [d for _, d in web.searches] == [True]
    web, _ = _deep_run(tmp_path, indexed_store, "còn Nhật Bản thì sao?",
                       history="Người dùng: Kinh nghiệm vận hành metro GoA4 ở các nước\nTrợ lý: …")
    assert [d for _, d in web.searches] == [True], "câu nối tiếp của câu thuộc lĩnh vực"
