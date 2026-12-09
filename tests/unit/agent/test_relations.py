"""Hỏi quan hệ giữa các văn bản (src/agent/relations.py, DocumentAssistant.plan_relations) – dữ liệu giả."""
from conftest import FakeLLM, ids, put
from src.agent.assistant import DocumentAssistant
from src.agent.relations import parse_relation_question
from src.config import AgentConfig
from src.retrieval.engine import SearchEngine
from src.store.base import NGUON_LUAT, AccessScope, DocRelation, Filters
from src.text.abbrev import AbbreviationDictionary
def test_parse_direction_and_kind():
    r = parse_relation_question("Văn bản nào thay thế Quyết định 21/2023/QĐ-UBND?")
    assert (r.code, r.kinds, r.direction) == ("21/2023/QĐ-UBND", ["thay_the"], "in")
    assert parse_relation_question("Căn cứ ban hành 2351/QĐ-ĐSHN là gì?").direction == "out"
    assert parse_relation_question("2133/ĐSĐT-KHTH trả lời văn bản nào").direction == "out"
    assert parse_relation_question("QĐ 3852/QĐ-SGTVT bị bãi bỏ bởi văn bản nào").direction == "in"
    st = parse_relation_question("1488/QĐ-ĐSHN có còn hiệu lực không")
    assert st.status and st.direction == "in" and "thay_the" in st.kinds
    assert parse_relation_question("Văn bản 638/TB-ĐSHN về việc gì?") is None          # không hỏi quan hệ
    assert parse_relation_question("Văn bản nào thay thế quy chế cũ?") is None           # không có số hiệu


def test_follow_up_puts_previous_code_in_place_of_pronoun():
    from src.agent.relations import with_code
    code = "10/QĐ-ĐSHN"
    assert with_code("nó trả lời văn bản nào?", code) == "10/QĐ-ĐSHN trả lời văn bản nào?"
    assert with_code("Quyết định đó bị bãi bỏ chưa?", code) == "10/QĐ-ĐSHN bị bãi bỏ chưa?"
    assert with_code("còn văn bản nào thay thế?", code) == "còn văn bản nào thay thế 10/QĐ-ĐSHN"
    r = parse_relation_question(with_code("nó trả lời văn bản nào?", code))
    assert (r.kinds, r.direction) == (["tra_loi"], "out")                # chiều ra, không lấy "thay thế" của câu trước
    r = parse_relation_question(with_code("nó còn hiệu lực không?", code))
    assert r.status and r.direction == "in"


def test_guidance_follow_up_maps_to_citing_documents():
    from src.agent.relations import guidance_query
    g = guidance_query("10/QĐ-ĐSHN", "có văn bản nào hướng dẫn nó không?")
    assert (g.kinds, g.direction, g.guidance) == (["can_cu", "lien_quan"], "in", True)
    assert guidance_query("10/QĐ-ĐSHN", "còn văn bản nào khác?") is None
    assert parse_relation_question("Văn bản nào hướng dẫn 10/QĐ-ĐSHN?") is None     # câu độc lập: tìm kiếm thường


def _store(store):
    put(store, ids(1), ["Quyết định về quy trình vận hành."], so_hieu="10/QĐ-ĐSHN", ngay_ban_hanh="2025-03-01", nam=2025,
        trich_yeu="Quy trình vận hành tuyến")
    put(store, ids(2), ["Thay thế Quyết định số 10/QĐ-ĐSHN."], so_hieu="20/QĐ-ĐSHN", ngay_ban_hanh="2026-02-01", nam=2026,
        trich_yeu="Quy trình vận hành tuyến (sửa đổi)")
    put(store, ids(3), ["Văn bản nội bộ cũng thay thế 10/QĐ-ĐSHN."], so_hieu="30/QĐ-ĐSHN", ngay_ban_hanh="2026-03-01", nam=2026)
    store.set_doc_relations(ids(1), [DocRelation("can_cu", "15/2023/NĐ-CP", "", 1)], NGUON_LUAT)
    store.set_doc_relations(ids(2), [DocRelation("thay_the", "10/QĐ-ĐSHN", ids(1), 1),
                                     DocRelation("can_cu", "15/2023/NĐ-CP", "", 1)], NGUON_LUAT)
    store.set_doc_relations(ids(3), [DocRelation("thay_the", "10/QĐ-ĐSHN", ids(1), 1)], NGUON_LUAT)
    llm = FakeLLM()
    return DocumentAssistant(SearchEngine(store, [store], AbbreviationDictionary([])), store, llm, AgentConfig()), llm


def test_incoming_and_outgoing_relations_without_llm(store):
    assistant, llm = _store(store)
    plan = assistant.plan_ask("Văn bản nào thay thế Quyết định 10/QĐ-ĐSHN?", Filters())
    assert not plan.system and llm.calls == []
    assert "bị thay thế bởi" in plan.direct and "20/QĐ-ĐSHN" in plan.direct and "30/QĐ-ĐSHN" in plan.direct
    out = assistant.plan_ask("Căn cứ ban hành 10/QĐ-ĐSHN là gì?", Filters()).direct
    assert "căn cứ vào" in out and "15/2023/NĐ-CP" in out and "chưa có trong kho" in out
    assert "20/QĐ-ĐSHN" not in out                                    # chiều đi ra không lẫn chiều đi vào


def test_target_not_in_store_matches_by_number_only(store):
    """Văn bản được hỏi không có trong kho: chỉ những văn bản ghi đúng số hiệu đó, không lẫn quan hệ đích-ngoài-kho khác."""
    assistant, _ = _store(store)
    put(store, ids(4), ["Quyết định này thay thế Quyết định số 21/2023/QĐ-UBND."], so_hieu="40/2026/QĐ-UBND", nam=2026)
    put(store, ids(5), ["Thay thế Thông tư số 9/2020/TT-BXD."], so_hieu="5/2025/TT-BXD", nam=2025)
    store.set_doc_relations(ids(4), [DocRelation("thay_the", "21/2023/QĐ-UBND", "", 1)], NGUON_LUAT)
    store.set_doc_relations(ids(5), [DocRelation("thay_the", "9/2020/TT-BXD", "", 1)], NGUON_LUAT)
    put(store, ids(6), ["Dự thảo quyết định thay thế Quyết định số 21/2023/QĐ-UBND."], source_file="QD21_du_thao_lan2.docx")
    store.set_doc_relations(ids(6), [DocRelation("thay_the", "21/2023/QĐ-UBND", "", 1)], NGUON_LUAT)
    text = assistant.plan_ask("Văn bản nào thay thế Quyết định 21/2023/QĐ-UBND?", Filters()).direct
    assert "| bị thay thế bởi | 40/2026/QĐ-UBND" in text
    assert "| được đề xuất thay thế trong (dự thảo / góp ý) | QD21_du_thao_lan2.docx" in text   # dự thảo ≠ đã thay thế
    assert "5/2025/TT-BXD" not in text and "20/QĐ-ĐSHN" not in text and "30/QĐ-ĐSHN" not in text


def test_relations_respect_access(store):
    assistant, _ = _store(store)
    f = Filters(access=AccessScope(doc_ids=frozenset({ids(1), ids(2)})))
    text = assistant.plan_ask("Văn bản nào thay thế Quyết định 10/QĐ-ĐSHN?", f).direct
    assert "20/QĐ-ĐSHN" in text and "30/QĐ-ĐSHN" not in text          # văn bản không được xem không lộ ra
    hidden = Filters(access=AccessScope(doc_ids=frozenset({ids(2)})))
    text = assistant.plan_ask("Căn cứ ban hành 10/QĐ-ĐSHN là gì?", hidden).direct
    assert "không có trong phần kho bạn được xem" in text and "15/2023/NĐ-CP" not in text
