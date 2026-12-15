import copy
import json
from typing import Callable, List

import pytest

from src.agent.assistant import DocumentAssistant
from src.agent.intent import needs_agent
from src.agent.llm import ToolCall, ToolTurn
from src.agent.loop import WEB_NOTE
from src.agent.prompts import AGENT_LAST_STEP
from src.agent.tools import WebTools
from src.agent.web import QueryGuard, WebAuditLog, WebHit, WebPage, WebUnavailable
from src.config import DEFAULT_PUBLIC_ISSUERS, AgentConfig
from src.indexing.indexer import Blocklist, BlockedDocumentError
from src.retrieval.engine import SearchEngine
from src.store.base import AccessScope, Filters

from conftest import ABBREV, BB_ID, FakeLLM

TT_URL = "https://vbpl.vn/tt25"
QUESTION = "Biên bản thiết bị DC Duy Tân có phù hợp với Thông tư 25/2023/TT-BGTVT không?"


class ToolLLM(FakeLLM):
    """LLM gọi công cụ theo kịch bản: script(lượt thứ i, messages) → ToolTurn. Ghi lại messages và công cụ mỗi lượt."""

    def __init__(self, script: Callable[[int, List[dict]], ToolTurn], external: bool = False):
        super().__init__("không dùng", external=external)
        self.script = script
        self.turns: List[dict] = []

    def chat(self, messages, tools, max_tokens=None, temperature=None) -> ToolTurn:
        self.turns.append({"messages": copy.deepcopy(messages), "tools": [t["function"]["name"] for t in tools]})
        return self.script(len(self.turns) - 1, messages)


def calls(*items) -> ToolTurn:
    return ToolTurn("", [ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(items)])


def scripted(*turns: ToolTurn):
    return lambda i, _: turns[i]


class FakeWeb:
    def __init__(self, hits=None, fail=False):
        self.hits = hits if hits is not None else [WebHit("Thông tư 25/2023/TT-BGTVT", TT_URL, "an toàn chạy tàu")]
        self.fail = fail
        self.queries: List[str] = []
        self.fetched: List[str] = []

    def search(self, query):
        self.queries.append(query)
        if self.fail:
            raise WebUnavailable("down")
        return self.hits

    def fetch(self, url):
        self.fetched.append(url)
        return WebPage(url, "Thông tư 25/2023/TT-BGTVT", "Điều 5. Thiết bị chuyển mạch phải kiểm tra định kỳ 6 tháng.")


def _web(tmp_path, client=None) -> WebTools:
    return WebTools(client or FakeWeb(), QueryGuard(DEFAULT_PUBLIC_ISSUERS.split(",")), WebAuditLog(tmp_path / "web.jsonl"))


def _assistant(store, llm, web=None, blocklist=None, **cfg) -> DocumentAssistant:
    cfg.setdefault("agent_mode", True)
    return DocumentAssistant(SearchEngine(store, [store], ABBREV), store, llm, AgentConfig(**cfg),
                             outbound_guard=(blocklist or Blocklist(set())).assert_allowed, web=web)


def _tool_results(turn) -> List[str]:
    return [m["content"] for m in turn["messages"] if m["role"] == "tool"]


# ---------------------------------------------------------------- định tuyến
@pytest.mark.parametrize("text", [
    QUESTION,
    "Quy chế an toàn của phòng VT&QLPT có trái với nghị định của Chính phủ không",
    "Đối chiếu quy trình bảo trì với QCVN 08:2018/BGTVT",
    "Quy định này còn hiệu lực theo luật đường sắt không",
    "Tra trên mạng giúp tôi quy định mới về phòng cháy nhà ga",
])
def test_needs_agent_for_comparison_with_external_law(text):
    assert needs_agent(text)


@pytest.mark.parametrize("text", [
    "Thông tư 25/2023/TT-BGTVT quy định gì?",                 # có trong kho → tra cứu một lượt
    "So sánh hai biên bản kiểm đếm thiết bị DC Duy Tân",       # so sánh nội bộ
    "Thiết bị nào tại DC Duy Tân bị hỏng?",
    "Quy định về chấm công của công ty phù hợp chưa",           # "quy định" đơn lẻ là văn bản nội bộ
])
def test_ordinary_questions_stay_on_single_pass(text):
    assert not needs_agent(text)


def test_agent_ready_needs_mode_and_tool_calling_llm(indexed_store):
    assert _assistant(indexed_store, ToolLLM(scripted())).agent_ready
    assert not _assistant(indexed_store, ToolLLM(scripted()), agent_mode=False).agent_ready
    assert not _assistant(indexed_store, FakeLLM()).agent_ready, "LLM không có chat(tools) (Ollama gốc)"


# ---------------------------------------------------------------- vòng lặp đầy đủ
def test_agent_searches_internal_then_web_and_cites_both(indexed_store, tmp_path):
    web = FakeWeb()
    llm = ToolLLM(scripted(
        calls(("search_internal", {"query": "thiết bị DC Duy Tân bị hỏng"})),
        calls(("web_search", {"query": "Thông tư 25/2023/TT-BGTVT"})),
        calls(("web_fetch", {"url": TT_URL})),
        ToolTurn("Biên bản ghi switch hỏng [1]; thông tư yêu cầu kiểm tra định kỳ 6 tháng [W1]."),
    ))
    a = _assistant(indexed_store, llm, web=_web(tmp_path, web))
    plan = a.plan_agent(QUESTION, user="a@vidu.vn")
    assert llm.turns == [] and plan.extra_doc_ids == [], "dựng plan chưa gọi LLM, chưa tìm"
    text = "".join(a.run_stream(plan))

    assert text.startswith("> Tìm trong kho nội bộ: thiết bị DC Duy Tân bị hỏng\n> Tìm trên web: Thông tư 25/2023/TT-BGTVT\n")
    assert "> Đọc trang web: https://vbpl.vn/tt25" in text
    assert "**Nguồn nội bộ:**\n- [1] Biên bản thiết bị DC ở Duy Tân.pdf" in text
    assert "**Nguồn web:**\n- [W1] [Thông tư 25/2023/TT-BGTVT](https://vbpl.vn/tt25)" in text
    assert WEB_NOTE in text
    assert plan.extra_doc_ids[0] == BB_ID, "mọi văn bản đã đưa cho LLM → nhật ký truy cập"
    assert "- [2]" not in text, "nguồn chỉ gồm văn bản được trích"
    assert web.queries == ["Thông tư 25/2023/TT-BGTVT"] and web.fetched == [TT_URL]
    # LLM thấy kết quả đánh số, công cụ web có trong danh sách
    assert _tool_results(llm.turns[1])[0].startswith("[1] Biên bản thiết bị DC ở Duy Tân.pdf")
    assert _tool_results(llm.turns[2])[-1].startswith("[W1] Thông tư 25/2023/TT-BGTVT")
    assert set(llm.turns[0]["tools"]) == {"search_internal", "read_document", "web_search", "web_fetch"}
    rows = (tmp_path / "web.jsonl").read_text(encoding="utf-8")
    assert '"nguoi": "a@vidu.vn"' in rows and QUESTION not in rows, "sổ web ghi câu tìm kiếm, không ghi câu hỏi gốc"


def test_internal_tools_always_use_askers_scope(indexed_store):
    cv_id = next(d.doc_id for d in indexed_store.list_documents(Filters())[0] if d.doc_id != BB_ID)
    indexed_store.set_access_labels(cv_id, ["VTQLPT"], "duyet")
    indexed_store.set_access_labels(BB_ID, ["KHDA"], "duyet")
    llm = ToolLLM(scripted(
        calls(("search_internal", {"query": "thiết bị DC Duy Tân bị hỏng Cisco Switch"}),
              ("read_document", {"document": BB_ID})),
        ToolTurn("Không có thông tin."),
    ))
    a = _assistant(indexed_store, llm)
    plan = a.plan_agent(QUESTION, Filters(access=AccessScope(frozenset({"VTQLPT"}))))
    "".join(a.run_stream(plan))
    results = "\n".join(_tool_results(llm.turns[1]))
    assert "Cisco" not in results and "Không tìm thấy văn bản nội bộ" in results
    assert BB_ID not in plan.extra_doc_ids


def test_blocked_document_is_dropped_not_sent_to_external_llm(indexed_store):
    llm = ToolLLM(scripted(calls(("search_internal", {"query": "thiết bị DC Duy Tân bị hỏng"})), ToolTurn("Không có.")),
                  external=True)
    a = _assistant(indexed_store, llm, blocklist=Blocklist({BB_ID}))
    text = "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert "Cisco" not in "\n".join(_tool_results(llm.turns[1]))
    assert "dấu chỉ độ mật" in text and BB_ID not in a.plan_agent(QUESTION).extra_doc_ids


def test_unconfigured_blocklist_stops_external_run(indexed_store):
    llm = ToolLLM(scripted(calls(("search_internal", {"query": "thiết bị DC Duy Tân"})), ToolTurn("x")), external=True)
    a = _assistant(indexed_store, llm, blocklist=Blocklist(set(), configured=False, problem="thiếu"))
    with pytest.raises(BlockedDocumentError):
        "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert len(llm.turns) == 1, "không gửi lượt nào có nội dung tài liệu"


def test_web_query_with_internal_code_is_rejected_before_leaving(indexed_store, tmp_path):
    web = FakeWeb()
    llm = ToolLLM(scripted(calls(("web_search", {"query": "công văn 916/CV-VT&QLPT khảo sát AFC"})), ToolTurn("Chưa tra được.")))
    a = _assistant(indexed_store, llm, web=_web(tmp_path, web))
    "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert web.queries == []
    assert _tool_results(llm.turns[1])[0].startswith("Câu tìm kiếm bị từ chối: Số hiệu '916/CV-VT&QLPT'")
    assert '"trang_thai": "tu_choi"' in (tmp_path / "web.jsonl").read_text(encoding="utf-8")


def test_fetch_only_urls_from_search_results(indexed_store, tmp_path):
    web = FakeWeb()
    llm = ToolLLM(scripted(calls(("web_fetch", {"url": "https://vbpl.vn/tt25?q=noi-dung-noi-bo"})), ToolTurn("x")))
    a = _assistant(indexed_store, llm, web=_web(tmp_path, web))
    "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert web.fetched == [] and "Chỉ đọc được trang đã có trong kết quả" in _tool_results(llm.turns[1])[0]


def test_web_outage_is_reported_to_llm_not_raised(indexed_store, tmp_path):
    llm = ToolLLM(scripted(calls(("web_search", {"query": "Luật Đường sắt 06/2017/QH14"})), ToolTurn("Chưa tra được web.")))
    a = _assistant(indexed_store, llm, web=_web(tmp_path, FakeWeb(fail=True)))
    text = "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert "Không tra được web" in _tool_results(llm.turns[1])[0] and text.endswith("Chưa tra được web.")


def test_without_web_only_internal_tools_are_offered(indexed_store):
    llm = ToolLLM(scripted(calls(("web_search", {"query": "Luật Đường sắt"})), ToolTurn("Chỉ có kho nội bộ.")))
    a = _assistant(indexed_store, llm)
    "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert llm.turns[0]["tools"] == ["search_internal", "read_document"]
    assert "Tìm kiếm web đang tắt" in llm.turns[0]["messages"][0]["content"]
    assert _tool_results(llm.turns[1])[0] == "Không có công cụ 'web_search'."


def test_step_limit_forces_answer_without_tools(indexed_store):
    llm = ToolLLM(lambda i, _: calls(("search_internal", {"query": "DC Duy Tân"})) if i < 2 else ToolTurn("Trả lời [1]."))
    a = _assistant(indexed_store, llm, agent_max_steps=2)
    text = "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert len(llm.turns) == 3 and llm.turns[2]["tools"] == []
    assert llm.turns[2]["messages"][-1] == {"role": "user", "content": AGENT_LAST_STEP}
    assert "Trả lời [1]." in text


def test_unknown_citations_and_bad_arguments_are_flagged(indexed_store):
    llm = ToolLLM(scripted(calls(("read_document", {"trang": 3}), ("search_internal", {"query": "DC Duy Tân"})),
                           ToolTurn("Theo [1] và [7], xem thêm [W2].")))
    a = _assistant(indexed_store, llm)
    text = "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert _tool_results(llm.turns[1])[0] == "Chưa nêu văn bản cần đọc."
    assert "trích dẫn không có trong các nguồn đã tra: [7], [W2]" in text
    assert "**Nguồn nội bộ:**" in text and "**Nguồn web:**" not in text


def test_history_reaches_agent_and_run_returns_answer(indexed_store):
    llm = ToolLLM(scripted(ToolTurn("Không cần tra thêm.")))
    a = _assistant(indexed_store, llm)
    ans = a.run(a.plan_agent(QUESTION, history="user: câu trước"))
    assert ans.text == "Không cần tra thêm."
    assert llm.turns[0]["messages"][1]["content"].startswith("LỊCH SỬ HỘI THOẠI GẦN ĐÂY")


# ---------------------------------------------------------------- ngày, đánh số nguồn web, chi phí
def test_dates_match_by_value_not_by_separator():
    from src.agent.assistant import unsupported_facts
    context = "Ngày có hiệu lực 01-07-2018. Ký ngày 05 tháng 3 năm 2020."
    body = "Hiệu lực từ 01/07/2018, ký 5/3/2020, hết hạn 09/09/2099."
    assert unsupported_facts(body, context) == ["09/09/2099"]


def test_web_citations_are_renumbered_in_order_of_use(indexed_store, tmp_path):
    first = [WebHit(f"Kết quả {i}", f"https://vbpl.vn/a{i}", "") for i in range(1, 6)]
    second = [WebHit("Luật 95/2025/QH15", "https://vbpl.vn/luat95", "")]

    class TwoSearches(FakeWeb):
        def search(self, query):
            self.queries.append(query)
            return first if len(self.queries) == 1 else second

    llm = ToolLLM(scripted(calls(("web_search", {"query": "Luật 06/2017/QH14"})),
                           calls(("web_search", {"query": "Luật 95/2025/QH15"})),
                           ToolTurn("Luật mới [W6] thay luật cũ [W1]; xem lại [W6].")))
    a = _assistant(indexed_store, llm, web=_web(tmp_path, TwoSearches()))
    text = "".join(a.run_stream(a.plan_agent(QUESTION)))
    assert "Luật mới [W1] thay luật cũ [W2]; xem lại [W1]." in text
    assert "- [W1] [Luật 95/2025/QH15](https://vbpl.vn/luat95)\n- [W2] [Kết quả 1](https://vbpl.vn/a1)" in text


def test_usage_is_counted_per_run(indexed_store):
    class Counted(ToolLLM):
        def chat(self, messages, tools, max_tokens=None, temperature=None):
            self.last_usage = (100, 20)
            return super().chat(messages, tools, max_tokens, temperature)

    llm = Counted(scripted(calls(("search_internal", {"query": "DC Duy Tân"})), ToolTurn("Xong [1].")))
    a = _assistant(indexed_store, llm)
    plan = a.plan_agent(QUESTION)
    "".join(a.run_stream(plan))
    assert {k: plan.usage[k] for k in ("llm_calls", "tokens_in", "tokens_out", "tool_calls")} == {
        "llm_calls": 2, "tokens_in": 200, "tokens_out": 40, "tool_calls": 1}
    assert plan.usage["seconds"] >= 0


def test_access_log_records_usage_numbers_only(tmp_path):
    import json
    from src.access.policy import Principal
    from src.gateway.server import AccessLog
    principal = Principal(email="a@vidu.vn", phong="VP", vai_tro="quan_tri")
    AccessLog(tmp_path / "log.jsonl").write(principal, "hanoi-metro-hoi-dap", [BB_ID], "agent",
                                            {"llm_calls": 3, "tokens_in": 900, "tokens_out": 120})
    row = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8"))
    assert row["usage"] == {"llm_calls": 3, "tokens_in": 900, "tokens_out": 120} and row["outcome"] == "agent"


# ---------------------------------------------------------------- đọc PDF đính kèm, find, page, bản scan
PDF_URL = "https://datafiles.vbpl.vn/tt25.pdf"


class LawWeb(FakeWeb):
    """Trang thông tư có tệp PDF đính kèm; PDF 3 trang, trang 2 là bản scan."""

    def fetch(self, url):
        self.fetched.append(url)
        if url == PDF_URL:
            return WebPage(url, "tt25.pdf", "", pages=["Điều 1. Phạm vi", "", "Điều 12. Bảo trì công trình: định kỳ 6 tháng."],
                           scan_pages=[1], data=b"%PDF-gia")
        return WebPage(url, "Thông tư 25/2023/TT-BGTVT", "Số ký hiệu 25/2023/TT-BGTVT", attachments=[("tt25.pdf", PDF_URL)])


class FakeOCR:
    def __init__(self, max_pages=40):
        self.max_pages = max_pages
        self.calls = []

    def read(self, att, pages, user_text="", is_blocked=None):
        self.calls.append(list(pages))
        return {i: f"Điều 5. Trang scan {i + 1} đã đọc" for i in pages}


def _law_run(indexed_store, tmp_path, fetch_args, ocr=None):
    web = LawWeb()
    tools = _web(tmp_path, web)
    tools.ocr = ocr
    llm = ToolLLM(scripted(calls(("web_search", {"query": "Thông tư 25/2023/TT-BGTVT"})),
                           calls(("web_fetch", {"url": TT_URL})),
                           calls(("web_fetch", {"url": PDF_URL, **fetch_args})),
                           ToolTurn("Thông tư quy định bảo trì 6 tháng [W2].")))
    a = _assistant(indexed_store, llm, web=tools)
    text = "".join(a.run_stream(a.plan_agent(QUESTION)))
    return text, llm, web


def test_agent_reads_pdf_attachment_and_finds_article(indexed_store, tmp_path):
    ocr = FakeOCR()
    text, llm, web = _law_run(indexed_store, tmp_path, {"find": "bao tri"}, ocr)
    page_result = _tool_results(llm.turns[2])[-1]
    assert f"(Tệp đính kèm [W2] tt25.pdf: {PDF_URL})" in page_result, "tệp đính kèm có số riêng, đọc được"
    pdf_result = _tool_results(llm.turns[3])[-1]
    assert pdf_result.startswith("[W2] Thông tư 25/2023/TT-BGTVT – tệp tt25.pdf")
    assert "Điều 12. Bảo trì công trình: định kỳ 6 tháng." in pdf_result, "find không phân biệt dấu"
    assert ocr.calls == [[1]] and web.fetched == [TT_URL, PDF_URL]
    assert "> Đọc trang web: https://datafiles.vbpl.vn/tt25.pdf (tìm: bao tri)" in text
    assert "- [W1] [Thông tư 25/2023/TT-BGTVT – tệp tt25.pdf](https://datafiles.vbpl.vn/tt25.pdf)" in text


def test_scanned_pdf_without_ocr_is_reported(indexed_store, tmp_path):
    _, llm, _ = _law_run(indexed_store, tmp_path, {})
    pdf_result = _tool_results(llm.turns[3])[-1]
    assert "1/3 trang là bản scan, chưa bật đọc bản scan (WEB_PDF_OCR=off)" in pdf_result
    assert "[Trang 1]\nĐiều 1. Phạm vi" in pdf_result and "[Trang 3]\nĐiều 12." in pdf_result


def test_pdf_page_parameter_and_ocr_page_limit(indexed_store, tmp_path):
    ocr = FakeOCR(max_pages=1)

    class TwoScans(LawWeb):
        def fetch(self, url):
            page = super().fetch(url)
            if page.is_pdf:
                page.pages, page.scan_pages = ["Điều 1", "", "", "Điều 12"], [1, 2]
            return page

    web = TwoScans()
    tools = _web(tmp_path, web)
    tools.ocr = ocr
    llm = ToolLLM(scripted(calls(("web_search", {"query": "Thông tư 25/2023/TT-BGTVT"})),
                           calls(("web_fetch", {"url": TT_URL})),
                           calls(("web_fetch", {"url": PDF_URL, "page": 2})),
                           ToolTurn("x")))
    a = _assistant(indexed_store, llm, web=tools)
    "".join(a.run_stream(a.plan_agent(QUESTION)))
    pdf_result = _tool_results(llm.turns[3])[-1]
    assert ocr.calls == [[1]], "chỉ đọc tối đa WEB_PDF_OCR_MAX_PAGES trang mỗi lần"
    assert "[Trang 1]" not in pdf_result and "[Trang 2]\nĐiều 5. Trang scan 2 đã đọc" in pdf_result
    assert "Đã đọc bản scan tới trang 2/4; đọc tiếp bằng page=3." in pdf_result


def test_excerpt_windows_and_notes():
    from src.agent.tools import excerpt
    text = "Mở đầu. " * 300 + "Điều 12. Bảo trì định kỳ." + " Nội dung khác." * 300 + "Điều 30. Bảo trì đột xuất."
    body, note = excerpt(text, "bảo trì", 5000)
    assert "Điều 12. Bảo trì định kỳ." in body and "Điều 30. Bảo trì đột xuất." in body and note == ""
    body, note = excerpt(text, "Bảo trì", 1500)
    assert "Điều 12" in body and "Điều 30" not in body and note == "Có 2 đoạn chứa 'Bảo trì', đã đưa 1 đoạn."
    body, note = excerpt(text, "", 100)
    assert len(body) == 100 and note.startswith("Mới đọc 100/")
    body, note = excerpt(text, "phòng cháy", 100)
    assert note.startswith("Không thấy 'phòng cháy'")


def test_snippet_only_sites_are_marked_and_never_fetched(indexed_store, tmp_path):
    hits = [WebHit("Luật 95 – TVPL", "https://thuvienphapluat.vn/luat95", "Luật Đường sắt 2025 thay thế Luật 06/2017"),
            WebHit("Luật 95 – chính thức", "https://vanban.chinhphu.vn/?docid=214604", "")]
    web = FakeWeb(hits=hits)
    tools = _web(tmp_path, web)
    tools.snippet_only = ["thuvienphapluat.vn", "vbpl.vn"]
    llm = ToolLLM(scripted(calls(("web_search", {"query": "Luật 95/2025/QH15"})),
                           calls(("web_fetch", {"url": "https://thuvienphapluat.vn/luat95"})),
                           ToolTurn("Luật 95 thay thế Luật 06 [W1].")))
    a = _assistant(indexed_store, llm, web=tools)
    text = "".join(a.run_stream(a.plan_agent(QUESTION)))
    found = _tool_results(llm.turns[1])[0]
    assert "[W1] Luật 95 – TVPL (chỉ có đoạn trích – trang không cho đọc toàn văn)" in found
    assert "[W2] Luật 95 – chính thức\n" in found
    assert _tool_results(llm.turns[2])[-1].startswith("Trang [W1] không cho đọc toàn văn tự động")
    assert web.fetched == [], "không gửi yêu cầu tới trang chặn chương trình tự động"
    assert "- [W1] [Luật 95 – TVPL](https://thuvienphapluat.vn/luat95)" in text, "đoạn trích vẫn là nguồn trích được"


@pytest.mark.parametrize("text", [
    "tư vấn từ A đến Z về gói thầu bảo trì thang máy, thang cuốn 2026, luật liếc thế nào trong tài liệu nội bộ, "
    "tư vấn luôn cho tôi dựa trên các căn cứ, search web để tìm hiểu rõ về luật trước khi tư vấn cho tôi",
    "Gói thầu bảo trì thang máy năm 2026 cần làm theo luật đấu thầu nào?",
    "Lựa chọn nhà thầu bảo trì thang cuốn phải làm thủ tục gì",
    "Căn cứ pháp lý của nghị định về bảo trì công trình là gì",
    "web search quy chuẩn thang máy",
])
def test_needs_agent_for_advice_procurement_and_explicit_web(text):
    assert needs_agent(text)


@pytest.mark.parametrize("text", [
    "Mạng internet ở ga Cát Linh bị lỗi ngày nào?",
    "Gói thầu bảo trì thang máy năm 2025 do nhà thầu nào thực hiện?",     # tra kho nội bộ, không hỏi luật
    "Ai ký quyết định phê duyệt kế hoạch lựa chọn nhà thầu năm 2026?",
])
def test_internal_procurement_facts_stay_single_pass(text):
    assert not needs_agent(text)



def test_blocked_search_stops_further_searches_in_the_run(indexed_store, tmp_path):
    from src.agent.web import WebBlocked

    class BlockedWeb(FakeWeb):
        def search(self, query):
            self.queries.append(query)
            raise WebBlocked("máy tìm kiếm tạm chặn: CAPTCHA")

    web = BlockedWeb()
    llm = ToolLLM(scripted(calls(("web_search", {"query": "Luật 22/2023/QH15"}), ("web_search", {"query": "Nghị định 214/2025/NĐ-CP"})),
                           ToolTurn("Chưa tra được luật bên ngoài.")))
    a = _assistant(indexed_store, llm, web=_web(tmp_path, web))
    "".join(a.run_stream(a.plan_agent(QUESTION)))
    first, second = _tool_results(llm.turns[1])
    assert "tạm chặn" in first and "không phải là không có văn bản" in first and second == first
    assert web.queries == ["Luật 22/2023/QH15"], "không gửi thêm câu tìm khi đã bị chặn"
    log = [json.loads(x) for x in (tmp_path / "web.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["trang_thai"] for r in log] == ["bi_chan", "bo_qua"]
