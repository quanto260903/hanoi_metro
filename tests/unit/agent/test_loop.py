import copy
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
