"""Mức suy luận theo từng bước và báo khi câu trả lời bị cắt."""
from types import SimpleNamespace as NS

import pytest

from src.agent.llm import CUT_NOTE, OpenAIChatModel
from src.config import settings


class _Client:
    def __init__(self, finish="stop"):
        self.sent, self.finish = [], finish
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        if kw["stream"]:
            return iter([NS(choices=[NS(delta=NS(content="Trả lời"), finish_reason=None)]),
                         NS(choices=[NS(delta=NS(content=None), finish_reason=self.finish)])])
        return NS(usage=None, choices=[NS(message=NS(content="ok", tool_calls=None), finish_reason=self.finish)])


@pytest.fixture
def make(monkeypatch):
    def build(finish="stop", effort="none", answer="medium"):
        client = _Client(finish)
        monkeypatch.setattr(type(settings), "get_llm_client", lambda self: client)
        return OpenAIChatModel(0.2, 10000, effort, answer), client
    return build


def test_only_the_answer_step_reasons(make):
    llm, client = make()
    list(llm.stream("s", "u"))
    llm.complete("s", "u", max_tokens=1000)
    llm.chat([], [{"type": "function"}])
    llm.chat([], [])
    assert [c["reasoning_effort"] for c in client.sent] == ["medium", "none", "none", "medium"]
    assert ["temperature" in c for c in client.sent] == [False, True, True, False]


def test_answer_effort_defaults_to_the_general_one(make):
    llm, client = make(effort="", answer="")
    list(llm.stream("s", "u"))
    assert "reasoning_effort" not in client.sent[0] and client.sent[0]["temperature"] == 0.2


def test_reader_is_told_when_the_answer_was_cut(make):
    assert "".join(make("length")[0].stream("s", "u")) == "Trả lời" + CUT_NOTE
    assert "".join(make("stop")[0].stream("s", "u")) == "Trả lời"
    assert make("length")[0].chat([], []).content.endswith(CUT_NOTE)
