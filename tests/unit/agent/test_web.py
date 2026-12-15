import json

import httpx
import pytest

from src.agent.web import (QueryGuard, QueryRejected, SearxngClient, WebAuditLog, WebUnavailable, code_issuer,
                           pdf_attachments,
                           host_allowed, html_text)
from src.config import DEFAULT_PUBLIC_ISSUERS

GUARD = QueryGuard(DEFAULT_PUBLIC_ISSUERS.split(","), max_words=20)
DOMAINS = ["vbpl.vn", "chinhphu.vn"]


# ---------------------------------------------------------------- kiểm tra câu tìm kiếm trước khi gửi ra ngoài
@pytest.mark.parametrize("code, issuer", [
    ("25/2023/TT-BGTVT", "BGTVT"), ("15/2019/NĐ-CP", "CP"), ("06/2017/QH14", "QH"), ("08:2018/BGTVT", "BGTVT"),
    ("1234/QĐ-TTg", "TTG"), ("916/CV-VT&QLPT", "VT&QLPT"), ("45/TTr-HMC", "HMC"),
])
def test_code_issuer_reads_last_segment(code, issuer):
    assert code_issuer(code) == issuer


@pytest.mark.parametrize("query", [
    "Thông tư 25/2023/TT-BGTVT an toàn chạy tàu đường sắt đô thị",
    "Nghị định 15/2019/NĐ-CP còn hiệu lực không",
    "Luật Đường sắt 06/2017/QH14",
    "QCVN 08:2018/BGTVT quy chuẩn đường sắt đô thị",
    "quy định phòng cháy chữa cháy nhà ga đường sắt đô thị",
])
def test_guard_accepts_public_legal_queries(query):
    assert GUARD.check(f"  {query}  ") == query


@pytest.mark.parametrize("query, reason", [
    ("công văn 916/CV-VT&QLPT về khảo sát AFC", "không phải văn bản của cơ quan nhà nước"),
    ("tờ trình 45/TTr-HMC kinh phí", "không phải văn bản của cơ quan nhà nước"),
    ("liên hệ nguyenvana@hanoimetro.vn", "email"),
    ("gọi 0912345678 hỏi thông tư", "số điện thoại"),
    ("e2311c730de842ef3c56314f98f4250e", "mã hoặc tên file"),
    ("Biên bản thiết bị DC ở Duy Tân.pdf", "mã hoặc tên file"),
    (" ".join(["từ"] * 21), "dài quá 20 từ"),
    ("   ", "trống"),
])
def test_guard_rejects_internal_or_personal_content(query, reason):
    with pytest.raises(QueryRejected, match=reason):
        GUARD.check(query)


def test_host_allowlist_includes_subdomains_and_blocks_others():
    assert host_allowed("https://vbpl.vn/TW/Pages/vbpq-toanvan.aspx?ItemID=1", DOMAINS)
    assert host_allowed("https://vanban.chinhphu.vn/?pageid=27160", DOMAINS)
    assert not host_allowed("https://vbpl.vn.evil.com/x", DOMAINS)
    assert not host_allowed("https://fakevbpl.vn/x", DOMAINS)
    assert not host_allowed("ftp://vbpl.vn/x", DOMAINS)
    assert host_allowed("https://any.example/x", []), "danh sách trống = mọi trang"


def test_html_text_drops_scripts_and_keeps_blocks():
    title, text = html_text("<html><head><title> Thông tư  25 </title><script>var x=1</script></head>"
                            "<body><nav>menu</nav><h1>Điều 1</h1><p>Phạm vi&nbsp;điều chỉnh</p><p>Điều 2</p></body></html>")
    assert title == "Thông tư 25"
    assert text.splitlines() == ["Điều 1", "Phạm vi điều chỉnh", "Điều 2"]


def test_html_text_keeps_aspnet_form_and_prefers_main_content():
    """Trang ASP.NET bọc cả trang trong <form>; menu, thời tiết đứng trước toàn văn → chỉ lấy khối nội dung chính."""
    law = "<p>Điều 1. Phạm vi điều chỉnh</p>" + "<p>Luật này quy định về quy hoạch, đầu tư, xây dựng đường sắt.</p>" * 8
    page = ("<html><body><form id='aspnetForm'><div class='menu'><ul><li>Trang chủ</li></ul></div>"
            "<div class='weather'>Hà Nội 17° - 20°</div>"
            f"<div id='ctl00_noidung'><div class='box'>{law}</div><p>Ngày ban hành: 16/6/2017</p></div>"
            "<div class='lienquan'>Tin liên quan</div></form></body></html>")
    _, text = html_text(page)
    assert text.startswith("Điều 1. Phạm vi điều chỉnh") and text.endswith("Ngày ban hành: 16/6/2017")
    assert "17°" not in text and "Tin liên quan" not in text
    _, short = html_text("<form><div class='content'>ngắn</div><p>Điều 1 nằm ngoài khối</p></form>")
    assert "Điều 1 nằm ngoài khối" in short, "khối nội dung quá ngắn → lấy cả trang"


# ---------------------------------------------------------------- SearXNG giả lập qua HTTP
def _client(handler) -> SearxngClient:
    return SearxngClient("http://searx.local", DOMAINS, max_results=2, max_chars=50, min_interval=0,
                         client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_search_filters_results_to_allowed_sites_and_limits_count():
    seen = {}

    def handler(request: httpx.Request):
        seen.update(request.url.params)
        return httpx.Response(200, json={"results": [
            {"url": "https://blog.example/tt25", "title": "Blog", "content": "x"},
            {"url": "https://vbpl.vn/tt25", "title": "Thông tư 25", "content": "Quy định  an toàn"},
            {"url": "https://vbpl.vn/tt25", "title": "trùng", "content": ""},
            {"url": "https://chinhphu.vn/nd15", "title": "Nghị định 15", "content": ""},
            {"url": "https://vbpl.vn/khac", "title": "thừa", "content": ""},
        ]})

    hits = _client(handler).search("Thông tư 25/2023/TT-BGTVT")
    # DOMAINS = [vbpl.vn, chinhphu.vn]: xếp theo thứ tự trang trước, rồi mới cắt theo max_results
    assert [h.url for h in hits] == ["https://vbpl.vn/tt25", "https://vbpl.vn/khac"]
    assert hits[0].snippet == "Quy định an toàn"
    assert seen["format"] == "json" and "site:vbpl.vn" in seen["q"] and seen["q"].startswith("Thông tư 25/2023/TT-BGTVT")


def test_search_failure_raises_web_unavailable():
    def handler(request):
        raise httpx.ConnectError("down")
    with pytest.raises(WebUnavailable):
        _client(handler).search("Luật Đường sắt")


def test_fetch_checks_every_redirect_and_truncates():
    def handler(request: httpx.Request):
        if request.url.path == "/a":
            return httpx.Response(302, headers={"location": "https://chinhphu.vn/b"})
        if request.url.path == "/b":
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"},
                                  text="<title>TT</title><p>" + "chữ " * 40 + "</p>")
        if request.url.path == "/ra-ngoai":
            return httpx.Response(302, headers={"location": "https://evil.example/thu"})
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")

    c = _client(handler)
    page = c.fetch("https://vbpl.vn/a")
    assert page.url == "https://chinhphu.vn/b" and page.title == "TT" and page.truncated and len(page.text) == 50
    with pytest.raises(QueryRejected):
        c.fetch("https://vbpl.vn/ra-ngoai")
    with pytest.raises(QueryRejected):
        c.fetch("https://evil.example/x")
    with pytest.raises(WebUnavailable, match="Không đọc được file PDF"):
        c.fetch("https://vbpl.vn/file.pdf")


def test_audit_log_records_outbound_query_without_question(tmp_path):
    log = WebAuditLog(tmp_path / "web.jsonl", clock=lambda: 0)
    log.write("a@vidu.vn", "tim", "Thông tư 25/2023/TT-BGTVT", "ok", 3)
    row = json.loads((tmp_path / "web.jsonl").read_text(encoding="utf-8"))
    assert row["nguoi"] == "a@vidu.vn" and row["noi_dung"] == "Thông tư 25/2023/TT-BGTVT" and row["so_ket_qua"] == 3
    WebAuditLog(None).write("a", "tim", "x", "ok")      # tắt sổ: không lỗi


# ---------------------------------------------------------------- PDF và tệp đính kèm
def make_pdf(pages) -> bytes:
    """PDF thật dựng bằng PyMuPDF; trang chuỗi rỗng = trang scan (không có lớp chữ)."""
    import fitz
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_attachments_resolve_relative_links_and_keep_allowed_sites():
    links = [("/files/06.signed.pdf", "06.signed.pdf"), ("https://datafiles.chinhphu.vn/vbpq/95qh.signed.pdf", "95qh"),
             ("https://evil.example/x.pdf", "x.pdf"), ("/tin-tuc", "Tin tức"), ("/files/06.signed.pdf", "trùng")]
    assert pdf_attachments(links, "https://vanban.chinhphu.vn/default.aspx?docid=1", ["chinhphu.vn"]) == [
        ("06.signed.pdf", "https://vanban.chinhphu.vn/files/06.signed.pdf"),
        ("95qh", "https://datafiles.chinhphu.vn/vbpq/95qh.signed.pdf")]


def test_fetch_reads_pdf_pages_and_marks_scans_and_lists_html_attachments():
    pdf = make_pdf(["Dieu 1. Pham vi dieu chinh cua luat nay ve duong sat do thi va quoc gia.", ""])

    def handler(request: httpx.Request):
        if request.url.path == "/luat.pdf":
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=pdf)
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text="<title>Luật</title><p>Tài liệu đính kèm <a href='/luat.pdf'>luat.pdf</a></p>")

    c = _client(handler)
    page = c.fetch("https://vbpl.vn/vb")
    assert page.attachments == [("luat.pdf", "https://vbpl.vn/luat.pdf")] and not page.is_pdf
    doc = c.fetch("https://vbpl.vn/luat.pdf")
    assert doc.is_pdf and doc.title == "luat.pdf" and len(doc.pages) == 2 and doc.scan_pages == [1]
    assert "Pham vi dieu chinh" in doc.pages[0]


# ---------------------------------------------------------------- ưu tiên nguồn chính thức
def test_search_puts_official_sources_first_and_dedupes_site_filter():
    from src.agent.web import site_domains
    from src.config import DEFAULT_ALLOWED_DOMAINS
    domains = DEFAULT_ALLOWED_DOMAINS.split(",")
    assert site_domains(domains) == ["chinhphu.vn", "moc.gov.vn", "mt.gov.vn", "hanoi.gov.vn", "vbpl.vn", "thuvienphapluat.vn"]
    seen = {}

    def handler(request: httpx.Request):
        seen.update(request.url.params)
        return httpx.Response(200, json={"results": [
            {"url": "https://thuvienphapluat.vn/luat95", "title": "TVPL 1"},
            {"url": "https://thuvienphapluat.vn/hoi-dap", "title": "TVPL 2"},
            {"url": "https://vbpl.vn/luat95", "title": "VBPL"},
            {"url": "https://chinhphu.vn/tin", "title": "Tin Chính phủ"},
            {"url": "https://vanban.chinhphu.vn/?docid=214604", "title": "Luật 95 – chính thức"},
            {"url": "https://congbao.chinhphu.vn/luat95", "title": "Công báo"},
        ]})

    c = SearxngClient("http://searx.local", domains, max_results=4, min_interval=0,
                      client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert [h.title for h in c.search("Luật 95/2025/QH15")] == [
        "Luật 95 – chính thức", "Công báo", "Tin Chính phủ", "VBPL"]
    assert "site:chinhphu.vn" in seen["q"] and "site:vanban.chinhphu.vn" not in seen["q"]



# ---------------------------------------------------------------- bị máy tìm kiếm chặn, nhớ kết quả, giãn cách
def _counting(results, unresponsive=()):
    calls = []

    def handler(request: httpx.Request):
        calls.append(request.url.params["q"])
        return httpx.Response(200, json={"results": results, "unresponsive_engines": [list(u) for u in unresponsive]})
    return handler, calls


def test_no_results_with_blocked_engines_raises_blocked_not_empty():
    from src.agent.web import WebBlocked
    handler, _ = _counting([], [("duckduckgo", "CAPTCHA"), ("google cse", "Suspended: too many requests")])
    with pytest.raises(WebBlocked, match="CAPTCHA"):
        _client(handler).search("Luật 22/2023/QH15")
    handler, _ = _counting([])                       # không máy nào báo lỗi: đúng là không có kết quả
    assert _client(handler).search("Luật 22/2023/QH15") == []


def test_same_query_reuses_results_and_empty_is_not_cached():
    handler, calls = _counting([{"url": "https://vbpl.vn/tt25", "title": "TT25"}])
    c = _client(handler)
    assert c.search("Luật  22/2023/QH15") == c.search("luật 22/2023/qh15")
    assert len(calls) == 1
    handler, calls = _counting([])
    c = _client(handler)
    c.search("x"); c.search("x")
    assert len(calls) == 2


def test_searches_are_spaced_out():
    handler, _ = _counting([{"url": "https://vbpl.vn/a", "title": "A"}])
    now, slept = [100.0], []
    c = SearxngClient("http://searx.local", DOMAINS, min_interval=1.5, clock=lambda: now[0],
                      sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)),
                      client=httpx.Client(transport=httpx.MockTransport(handler)))
    c.search("một"); now[0] += 0.5; c.search("hai")
    assert slept == [pytest.approx(1.0)]
