import json
import logging

from src.agent.assistant import DocumentAssistant
from src.agent.llm import LLMError
from src.agent.planner import QueryPlanner
from src.agent.prompts import OUT_OF_SCOPE_REPLY
from src.config import AgentConfig
from src.retrieval.engine import SearchEngine
from src.store.base import AccessScope, Filters

from conftest import ABBREV, FakeLLM

ORG = "CÔNG TY THỬ"
GOP = "Thiết bị nào ở DC Duy Tân bị hỏng? Kế hoạch khảo sát hệ thống AFC do phòng nào thực hiện?"
Y1 = "Thiết bị nào ở DC Duy Tân bị hỏng?"
Y2 = "Kế hoạch khảo sát hệ thống AFC (hệ thống thu soát vé tự động) do phòng nào thực hiện?"


def _plan_json(queries, pham_vi=True) -> str:
    return json.dumps({"truy_van": queries, "pham_vi": pham_vi}, ensure_ascii=False)


class ScriptedLLM(FakeLLM):
    """Lượt phân tích (prompt có "CÂU HỎI HIỆN TẠI") trả kế hoạch dựng sẵn; lượt trả lời trả câu cố định."""

    def __init__(self, plan_reply, answer="Trả lời [1] và [2]."):
        super().__init__(lambda user: plan_reply if "CÂU HỎI HIỆN TẠI" in user else answer)


class SpyEngine(SearchEngine):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.queries = []

    def search(self, query, filters=None, k=None, branches=None):
        self.queries.append(query)
        return super().search(query, filters, k, branches)


def _assistant(store, llm, **cfg):
    engine = SpyEngine(store, [store], ABBREV)
    planner = QueryPlanner(llm, ORG, max_queries=cfg.pop("max_queries", 4))
    scope = cfg.pop("scope", None)
    cfg.setdefault("query_planner_auto", False)      # phân tích mọi câu, trừ khi test nêu khác
    return DocumentAssistant(engine, store, llm, AgentConfig(**cfg), planner=planner, scope=scope), engine


# ---------------------------------------------------------------- đọc kết quả của LLM
def test_parse_reads_json_even_with_surrounding_text():
    p = QueryPlanner(FakeLLM(), ORG)
    plan = p.parse("Kết quả:\n```json\n" + _plan_json([Y1, Y2]) + "\n```", GOP)
    assert plan.queries == [Y1, Y2] and plan.split and plan.in_scope


def test_parse_rejects_broken_or_empty_output():
    p = QueryPlanner(FakeLLM(), ORG)
    assert p.parse("không phải JSON", GOP) is None
    assert p.parse('{"truy_van": "một chuỗi"}', GOP) is None
    assert p.parse('{"truy_van": ["  ", ""]}', GOP) is None
    assert p.parse('{"truy_van": [', GOP) is None
    outside = p.parse('{"truy_van": [], "pham_vi": false}', "dạy tôi nấu phở")
    assert outside.queries == ["dạy tôi nấu phở"] and not outside.in_scope


def test_parse_rejects_plan_that_drops_or_changes_document_number():
    p = QueryPlanner(FakeLLM(), ORG)
    q = "Văn bản 916/CV-VT&QLPT do ai ký?"
    assert p.parse(_plan_json(["Văn bản 916/CV-VT&QLPT do ai ký?"]), q) is not None
    assert p.parse(_plan_json(["Văn bản 961/CV-VT&QLPT do ai ký?"]), q) is None
    assert p.parse(_plan_json(["Kế hoạch khảo sát AFC do ai ký?"]), q) is None


def test_parse_caps_number_of_parts_with_note_and_dedupes():
    p = QueryPlanner(FakeLLM(), ORG, max_queries=2)
    plan = p.parse(_plan_json(["a b", "a  b", "c d", "e f"]), "câu hỏi")
    assert plan.queries == ["a b", "c d"]
    assert plan.notes and "2 ý" in plan.notes[0]


def test_plan_returns_none_when_llm_fails():
    class Down(FakeLLM):
        def complete(self, *a, **kw):
            raise LLMError("llm_timeout", "quá thời gian")
    assert QueryPlanner(Down(), ORG).plan(GOP) is None


def test_plan_never_logs_question_or_plan_text(caplog):
    caplog.set_level(logging.DEBUG, logger="hanoi_metro.planner")
    QueryPlanner(FakeLLM(_plan_json([Y1, Y2])), ORG).plan(GOP, history="Người dùng: câu hỏi trước bí mật")
    QueryPlanner(FakeLLM("hỏng"), ORG).plan(GOP)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "2 ý" in logged
    for secret in ("Duy Tân", "AFC", "bí mật"):
        assert secret not in logged


def test_history_is_sent_to_planner_for_follow_up():
    llm = FakeLLM(_plan_json(["Văn bản 916/CV-VT&QLPT do ai ký?"]))
    QueryPlanner(llm, ORG).plan("ai ký vậy?", history="Người dùng: Kế hoạch 916/CV-VT&QLPT là gì?")
    system, user = llm.calls[0]
    assert "916/CV-VT&QLPT" in user and "ai ký vậy?" in user and ORG in system


# ---------------------------------------------------------------- hỏi đáp có bước phân tích
def test_combined_question_searches_each_part_and_keeps_both_documents(indexed_store):
    llm = ScriptedLLM(_plan_json([Y1, Y2]))
    assistant, engine = _assistant(indexed_store, llm)
    plan = assistant.plan_ask(GOP)
    assert engine.queries == [Y1, Y2], "mỗi ý một lượt tìm, không tìm nguyên câu gộp"
    files = {s.source_file for s in plan.sources}
    assert "Biên bản thiết bị DC ở Duy Tân.pdf" in files
    assert any("916" in f for f in files)
    assert "Câu hỏi gồm 2 ý" in plan.user and Y2 in plan.user and GOP in plan.user
    answer = assistant.run(plan)
    assert "**Nguồn:**" in answer.text


def test_single_part_uses_rewritten_query(indexed_store):
    rewritten = "Thiết bị nào ở trung tâm dữ liệu DC Duy Tân bị hỏng?"
    llm = ScriptedLLM(_plan_json([rewritten]), answer="Cisco Switch N3K93180 bị hỏng [1].")
    assistant, engine = _assistant(indexed_store, llm)
    answer = assistant.ask("còn ở DC Duy Tân thì sao?")
    assert engine.queries == [rewritten]
    assert [s.source_file for s in answer.sources] == ["Biên bản thiết bị DC ở Duy Tân.pdf"]


def test_planner_failure_falls_back_to_whole_question(indexed_store):
    llm = ScriptedLLM("xin lỗi, tôi không hiểu", answer="Cisco Switch N3K93180 bị hỏng [1].")
    assistant, engine = _assistant(indexed_store, llm)
    answer = assistant.ask(Y1)
    assert engine.queries == [Y1]
    assert answer.sources


def test_out_of_scope_verdict_only_used_when_enabled(indexed_store):
    q = "Thời tiết Hà Nội hôm nay thế nào?"
    llm = ScriptedLLM(_plan_json([q], pham_vi=False))
    off, _ = _assistant(indexed_store, llm)
    assert off.plan_ask(q).direct != OUT_OF_SCOPE_REPLY
    on, engine = _assistant(indexed_store, llm, query_planner_scope=True)
    assert on.plan_ask(q).direct == OUT_OF_SCOPE_REPLY
    assert engine.queries == [], "câu bị từ chối thì không tìm"


def test_out_of_scope_verdict_ignored_when_question_has_document_number(indexed_store):
    q = "916/CV-VT&QLPT nói gì về thời tiết?"
    llm = ScriptedLLM(_plan_json([q], pham_vi=False))
    assistant, engine = _assistant(indexed_store, llm, query_planner_scope=True)
    assert assistant.plan_ask(q).direct != OUT_OF_SCOPE_REPLY
    assert engine.queries == [q]


def test_one_planner_call_per_question(indexed_store):
    llm = ScriptedLLM(_plan_json([Y1, Y2]))
    assistant, _ = _assistant(indexed_store, llm)
    assistant.ask(GOP)
    planner_calls = [u for _, u in llm.calls if "CÂU HỎI HIỆN TẠI" in u]
    assert len(planner_calls) == 1 and len(llm.calls) == 2


def test_no_planner_keeps_old_single_search(indexed_store):
    engine = SpyEngine(indexed_store, [indexed_store], ABBREV)
    llm = FakeLLM()
    DocumentAssistant(engine, indexed_store, llm, AgentConfig()).plan_ask(GOP)
    assert engine.queries == [GOP] and llm.calls == []


# ---------------------------------------------------------------- QUERY_PLANNER=auto: chỉ gọi LLM khi vector không đủ chắc
class FakeScope:
    def __init__(self, inside: bool, unsure: bool = False):
        self._inside, self._unsure = inside, unsure

    def inside(self, text):
        return self._inside

    def unsure(self, text):
        return self._unsure


def _planner_calls(llm):
    return [u for _, u in llm.calls if "CÂU HỎI HIỆN TẠI" in u]


def test_auto_trusts_clear_vector_verdict_without_calling_llm(indexed_store):
    llm = ScriptedLLM(_plan_json([Y1]))
    a, engine = _assistant(indexed_store, llm, query_planner_auto=True, scope=FakeScope(True))
    assert a.plan_ask(Y1).sources and engine.queries == [Y1]
    a, engine = _assistant(indexed_store, llm, query_planner_auto=True, scope=FakeScope(False))
    assert a.plan_ask("thời tiết hôm nay").direct == OUT_OF_SCOPE_REPLY and engine.queries == []
    assert llm.calls == []


def test_auto_follow_up_blocked_by_vector_is_judged_by_llm_with_history(indexed_store):
    full = "Biên bản thiết bị hỏng tại DC Duy Tân nằm ở trang bao nhiêu?"
    llm = ScriptedLLM(_plan_json([full]))
    a, engine = _assistant(indexed_store, llm, query_planner_auto=True, scope=FakeScope(False))
    plan = a.plan_ask("ở trang bao nhiêu", history=f"Người dùng: {Y1}", search_query=f"{Y1} ở trang bao nhiêu")
    assert not plan.direct and engine.queries == [full] and full in plan.user
    assert len(_planner_calls(llm)) == 1 and Y1 in _planner_calls(llm)[0]


def test_auto_follow_up_outside_is_refused_and_llm_failure_lets_it_through(indexed_store):
    q = "mai trời có mưa không"
    a, engine = _assistant(indexed_store, ScriptedLLM(_plan_json([q], pham_vi=False)), query_planner_auto=True, scope=FakeScope(True))
    assert a.plan_ask(q, search_query=f"{Y1} {q}").direct == OUT_OF_SCOPE_REPLY and engine.queries == []
    a, engine = _assistant(indexed_store, ScriptedLLM("hỏng"), query_planner_auto=True, scope=FakeScope(False))
    assert a.plan_ask("ngày nào", search_query=f"{Y1} ngày nào").direct != OUT_OF_SCOPE_REPLY
    assert engine.queries == [f"{Y1} ngày nào"]


def test_auto_borderline_question_falls_back_to_vector_when_llm_fails(indexed_store):
    a, _ = _assistant(indexed_store, ScriptedLLM("hỏng"), query_planner_auto=True, scope=FakeScope(False, unsure=True))
    assert a.plan_ask("mua xe máy hãng nào bền").direct == OUT_OF_SCOPE_REPLY


def test_follow_up_searches_prior_documents_first_but_never_beyond_filters(indexed_store):
    llm = ScriptedLLM(_plan_json(["Văn bản đó ở trang bao nhiêu?"]))
    a, _ = _assistant(indexed_store, llm, query_planner_auto=True, scope=FakeScope(True))
    doc = next(s.doc_id for s in a.plan_ask(Y1).sources if "Duy Tân" in s.source_file)
    other = next(s.doc_id for s in a.plan_ask(Y2).sources if s.doc_id != doc)
    ask = dict(search_query=f"{Y1} ở trang bao nhiêu", prior_docs=[doc])
    assert a.plan_ask("ở trang bao nhiêu", **ask).sources[0].doc_id == doc
    plan = a.plan_ask("ở trang bao nhiêu", Filters(doc_ids=[other]), **ask)
    assert doc not in {s.doc_id for s in plan.sources}, "doc_id trong lịch sử không được mở rộng quyền xem"
    hidden = a.plan_ask("ở trang bao nhiêu", Filters(access=AccessScope(phong=frozenset({"KHONG_CO"}))), **ask)
    assert not hidden.sources
