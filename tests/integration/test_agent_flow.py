"""Gateway → vòng lặp agent: định tuyến, stream SSE, câu ngoài phạm vi, tắt AGENT_MODE (LLM và web giả lập)."""
import json

from starlette.testclient import TestClient

from src.agent.assistant import DocumentAssistant
from src.agent.llm import ToolCall, ToolTurn
from src.agent.prompts import OUT_OF_SCOPE_REPLY
from src.config import AgentConfig
from src.gateway.server import create_app
from src.indexing.indexer import Blocklist
from src.retrieval.engine import SearchEngine

from conftest import ABBREV, KEY, FakeLLM, _content

QUESTION = "Biên bản thiết bị DC Duy Tân có phù hợp với Thông tư 25/2023/TT-BGTVT không?"


class ToolLLM(FakeLLM):
    def __init__(self):
        super().__init__("Cisco Switch N3K93180 bị hỏng [1].")
        self.chats = 0

    def chat(self, messages, tools, max_tokens=None, temperature=None):
        self.chats += 1
        if self.chats == 1:
            return ToolTurn("", [ToolCall("c1", "search_internal", {"query": "thiết bị DC Duy Tân bị hỏng"})])
        return ToolTurn("Switch hỏng [1]; chưa tra được thông tư vì tìm web đang tắt.")


class Scope:
    def inside(self, text):
        return "thời tiết" not in text.lower()


def _client(store, agent_mode=True, scope=None):
    llm = ToolLLM()
    assistant = DocumentAssistant(SearchEngine(store, [store], ABBREV), store, llm, AgentConfig(agent_mode=agent_mode),
                                  outbound_guard=Blocklist(set()).assert_allowed, scope=scope)
    return TestClient(create_app(lambda: assistant, KEY)), llm


def _ask(client, text, stream=False):
    return client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
                       json={"model": "hanoi-metro-hoi-dap", "messages": [{"role": "user", "content": text}], "stream": stream})


def test_comparison_question_goes_through_agent_and_streams_progress(indexed_store):
    client, llm = _client(indexed_store)
    resp = _ask(client, QUESTION, stream=True)
    events = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    pieces = [json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1]]
    assert pieces[0] == "> Tìm trong kho nội bộ: thiết bị DC Duy Tân bị hỏng\n", "tiến độ tới trước câu trả lời"
    text = "".join(pieces)
    assert "Switch hỏng [1]" in text and "**Nguồn nội bộ:**\n- [1] Biên bản thiết bị DC ở Duy Tân.pdf" in text
    assert llm.chats == 2 and llm.calls == []


def test_ordinary_question_keeps_single_pass(indexed_store):
    client, llm = _client(indexed_store)
    text = _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert text.startswith("Cisco Switch N3K93180 bị hỏng [1].") and llm.chats == 0 and len(llm.calls) == 1


def test_agent_mode_off_answers_comparison_in_single_pass(indexed_store):
    client, llm = _client(indexed_store, agent_mode=False)
    _content(_ask(client, QUESTION))
    assert llm.chats == 0 and len(llm.calls) == 1


def test_out_of_scope_is_refused_before_agent_runs(indexed_store):
    client, llm = _client(indexed_store, scope=Scope())
    text = _content(_ask(client, "Thời tiết hôm nay có phù hợp với thông tư về an toàn lao động không"))
    assert text == OUT_OF_SCOPE_REPLY and llm.chats == 0 and llm.calls == []


def test_web_command_forces_agent_and_falls_back_when_off(indexed_store):
    client, llm = _client(indexed_store)
    text = _content(_ask(client, "/web thiết bị DC Duy Tân bị hỏng"))
    assert llm.chats == 2 and "Switch hỏng [1]" in text
    client, llm = _client(indexed_store, agent_mode=False)
    text = _content(_ask(client, "/web Thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert llm.chats == 0 and text.startswith("Cisco Switch N3K93180 bị hỏng [1].")
    assert "`/web <câu hỏi>`" in _content(_ask(client, "/web"))
