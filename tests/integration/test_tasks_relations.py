"""Ca tích hợp: câu hỏi nhiệm vụ và câu hỏi quan hệ văn bản đi trọn đường qua gateway (quyền theo email người hỏi,
hỏi lại từ lạ, nhật ký truy cập, SSE). Test đơn vị của từng bước nằm ở tests/unit/agent/test_tasks.py, test_relations.py.
Mọi văn bản ở đây là dữ liệu giả."""

import json

import pytest
from starlette.testclient import TestClient

from src.access.policy import AccessPolicy
from src.agent.assistant import DocumentAssistant
from src.config import AgentConfig
from src.gateway.server import NOT_REGISTERED, AccessLog, create_app
from src.indexing.indexer import Blocklist
from src.map.build import build_map
from src.map.clarify import MARKER, Clarifier, TermReview
from src.map.lookup import EntityMap
from src.retrieval.engine import SearchEngine
from src.store.base import NGUON_AI, NGUON_LUAT, DocRelation, DocTask, Filters

from conftest import ABBREV, KEY, FakeLLM, ids, put

ROLES = {"nhan_vien": {"xem": ["phong_minh"], "chuc_nang": ["hoi_dap", "liet_ke"]},
         "lanh_dao": {"xem": "tat_ca", "chuc_nang": ["hoi_dap", "liet_ke"]}}
USERS = {"khda@dshn.vn": ("KHDA", "nhan_vien"), "vp@dshn.vn": ("VP", "nhan_vien"), "gd@dshn.vn": ("BGD", "lanh_dao")}
TASK_Q = "Nhiệm vụ được giao cho Phòng Kế hoạch – Dự án tháng 10/2026 là gì"
REL_Q = "Văn bản nào thay thế Quyết định 10/QĐ-ĐSHN?"

T_KHDA, T_CHUNG, T_XN2, T_AN, T_VP = ("Rà soát doanh nghiệp có năng lực", "Góp ý dự thảo hợp đồng", "Kiểm tra thiết bị",
                                      "Việc trong văn bản của Ban Giám đốc", "Lập báo cáo văn thư")


@pytest.fixture
def kho(store, catalog):
    """Văn bản giao việc + chuỗi văn bản thay thế nhau, mỗi văn bản gắn nhãn phòng được xem."""
    put(store, ids(1), ["Giao Phòng KHDA rà soát doanh nghiệp."], so_hieu="22063/SXD-KHTC", ngay_ban_hanh="2026-10-03", nam=2026)
    put(store, ids(2), ["Giao Phòng KHDA, VP góp ý dự thảo hợp đồng."], so_hieu="2133/ĐSĐT-KHTH", ngay_ban_hanh="2026-09-25",
        nam=2026)
    put(store, ids(3), ["Giao XN2 kiểm tra thiết bị."], so_hieu="15/TB-ĐSHN", ngay_ban_hanh="2026-10-05", nam=2026)
    put(store, ids(4), ["Văn bản của Ban Giám đốc giao Phòng KHDA."], so_hieu="9/TTr-BGD", ngay_ban_hanh="2026-10-08", nam=2026)
    store.set_doc_tasks(ids(1), [DocTask("KHDA", "", T_KHDA, "2026-10-08", "ngay", 1)], NGUON_AI)
    store.set_doc_tasks(ids(2), [DocTask("KHDA;VP", "", T_CHUNG, "2026-10-09", "ngay", 2)], NGUON_AI)
    store.set_doc_tasks(ids(3), [DocTask("XN2", "", T_XN2, "", "khong_co", 1)], NGUON_AI)
    store.set_doc_tasks(ids(4), [DocTask("KHDA", "", T_AN, "2026-10-20", "ngay", 1)], NGUON_AI)
    put(store, ids(5), ["Giao Văn phòng lập báo cáo văn thư."], so_hieu="40/TB-ĐSHN", ngay_ban_hanh="2026-10-10", nam=2026)
    store.set_doc_tasks(ids(5), [DocTask("VP", "", T_VP, "2026-10-15", "ngay", 1)], NGUON_AI)

    put(store, ids(11), ["Quyết định về quy trình vận hành."], so_hieu="10/QĐ-ĐSHN", ngay_ban_hanh="2025-03-01", nam=2025)
    put(store, ids(12), ["Thay thế Quyết định số 10/QĐ-ĐSHN."], so_hieu="20/QĐ-ĐSHN", ngay_ban_hanh="2026-02-01", nam=2026)
    put(store, ids(13), ["Văn bản của Ban Giám đốc thay thế 10/QĐ-ĐSHN."], so_hieu="30/QĐ-ĐSHN", ngay_ban_hanh="2026-03-01",
        nam=2026)
    store.set_doc_relations(ids(11), [DocRelation("can_cu", "15/2023/NĐ-CP", "", 1)], NGUON_LUAT)
    store.set_doc_relations(ids(12), [DocRelation("thay_the", "10/QĐ-ĐSHN", ids(11), 1)], NGUON_LUAT)
    store.set_doc_relations(ids(13), [DocRelation("thay_the", "10/QĐ-ĐSHN", ids(11), 1)], NGUON_LUAT)
    put(store, ids(14), ["Hướng dẫn thực hiện Quyết định số 10/QĐ-ĐSHN."], so_hieu="5/HD-ĐSHN", ngay_ban_hanh="2025-04-01", nam=2025)
    put(store, ids(15), ["Căn cứ Quyết định số 10/QĐ-ĐSHN, Ban Giám đốc…"], so_hieu="7/TB-BGD", ngay_ban_hanh="2025-05-01", nam=2025)
    store.set_doc_relations(ids(14), [DocRelation("lien_quan", "10/QĐ-ĐSHN", ids(11), None)], NGUON_LUAT)
    store.set_doc_relations(ids(15), [DocRelation("can_cu", "10/QĐ-ĐSHN", ids(11), 1)], NGUON_LUAT)

    labels = {1: ["KHDA"], 2: ["KHDA", "VP"], 3: ["XN2"], 4: ["BGD"], 5: ["VP"], 11: ["KHDA", "VP"], 12: ["KHDA", "VP"], 13: ["BGD"],
              14: ["KHDA"], 15: ["BGD"]}
    for n, phong in labels.items():
        store.set_access_labels(ids(n), phong)
    build_map(store, store.list_documents(Filters(max_muc_mat=9))[0], catalog)
    return store


@pytest.fixture
def gateway(kho, tmp_path):
    llm = FakeLLM("Không được gọi tới LLM [1].")
    entity_map = EntityMap(kho)
    engine = SearchEngine(kho, [kho], ABBREV, entity_map=entity_map)
    assistant = DocumentAssistant(engine, kho, llm, AgentConfig(), outbound_guard=Blocklist(set()).assert_allowed)
    policy = AccessPolicy(enabled=True, roles=ROLES,
                          users={e: {"phong": p, "vai_tro": r} for e, (p, r) in USERS.items()})
    log = tmp_path / "truy_cap.jsonl"
    clarifier = Clarifier(entity_map, kho, ABBREV, TermReview(tmp_path / "ten_cho_duyet.sqlite"))
    app = create_app(lambda: assistant, KEY, policy=policy, access_log=AccessLog(log), clarifier=clarifier)
    return TestClient(app), llm, log


def _post(client, *messages, email="khda@dshn.vn", stream=False):
    body = {"model": "hanoi-metro-hoi-dap", "stream": stream,
            "messages": [{"role": r, "content": c} for r, c in messages]}
    return client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {KEY}", "x-user-email": email})


def _chat(client, *messages, email="khda@dshn.vn"):
    return _post(client, *messages, email=email).json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------- câu hỏi nhiệm vụ
def test_task_question_is_answered_from_task_table_without_llm(gateway):
    client, llm, _ = gateway
    text = _chat(client, ("user", TASK_Q))
    assert not text.startswith(MARKER)                     # tên phòng viết đầy đủ không bị hỏi lại
    assert T_KHDA in text and T_CHUNG in text
    assert T_XN2 not in text                               # việc của đơn vị khác không lẫn vào
    assert "**Nguồn:**" in text and "22063/SXD-KHTC" in text
    assert "chưa được cán bộ duyệt" in text
    assert llm.calls == []


def test_task_question_only_shows_tasks_from_documents_the_user_may_see(gateway):
    client, _, _ = gateway
    assert T_AN not in _chat(client, ("user", TASK_Q), email="khda@dshn.vn")   # văn bản chỉ Ban Giám đốc được xem
    assert T_AN in _chat(client, ("user", TASK_Q), email="gd@dshn.vn")         # lãnh đạo xem tất cả
    vp = _chat(client, ("user", TASK_Q), email="vp@dshn.vn")
    assert T_CHUNG in vp and T_KHDA not in vp                                   # VP chỉ thấy văn bản gắn nhãn VP


def test_task_question_by_department_abbreviation(gateway):
    client, llm, _ = gateway
    text = _chat(client, ("user", "Nhiệm vụ được giao cho KHDA tháng 10/2026"))
    assert not text.startswith(MARKER), "mã phòng có trong danh mục, không được hỏi lại"
    assert T_KHDA in text and llm.calls == []


def test_follow_up_with_another_month_uses_the_new_month(gateway):
    """Lượt sau ngắn ("còn tháng 9/2026?") được ghép với câu trước để tìm; tháng mới phải thắng tháng cũ."""
    client, _, _ = gateway
    first = _chat(client, ("user", TASK_Q))
    text = _chat(client, ("user", TASK_Q), ("assistant", first), ("user", "còn tháng 9/2026 thì sao?"))
    assert "– tháng 9/2026**" in text.splitlines()[0]
    assert T_CHUNG in text and T_KHDA not in text          # chỉ văn bản ban hành tháng 9 (hạn tháng 10) còn lại


def test_follow_up_with_another_unit_uses_only_the_new_unit(gateway):
    """Lượt sau ngắn đổi phòng ("còn Văn phòng thì sao?"): chỉ lấy phòng mới, giữ nguyên tháng của câu trước."""
    client, _, _ = gateway
    first = _chat(client, ("user", TASK_Q), email="gd@dshn.vn")
    text = _chat(client, ("user", TASK_Q), ("assistant", first), ("user", "còn Văn phòng Công ty thì sao?"),
                 email="gd@dshn.vn")
    head = text.splitlines()[0]
    assert "Kế hoạch – Dự án" not in head and "tháng 10/2026" in head
    assert T_VP in text and T_CHUNG in text                # việc giao riêng VP và việc giao chung KHDA;VP
    assert T_KHDA not in text and T_AN not in text         # việc chỉ của KHDA không lẫn vào


def test_unregistered_user_gets_no_tasks(gateway):
    client, llm, _ = gateway
    text = _chat(client, ("user", TASK_Q), email="la@ngoai.vn")
    assert text == NOT_REGISTERED
    assert T_KHDA not in text and llm.calls == []


# ---------------------------------------------------------------- câu hỏi quan hệ
def test_relation_question_through_gateway_without_llm(gateway):
    client, llm, _ = gateway
    text = _chat(client, ("user", REL_Q), email="gd@dshn.vn")
    assert not text.startswith(MARKER)                     # số hiệu có "/" không bị coi là viết tắt lạ
    assert "bị thay thế bởi" in text and "20/QĐ-ĐSHN" in text and "30/QĐ-ĐSHN" in text
    out = _chat(client, ("user", "Căn cứ ban hành 10/QĐ-ĐSHN là gì?"), email="gd@dshn.vn")
    assert "15/2023/NĐ-CP" in out and "20/QĐ-ĐSHN" not in out
    assert llm.calls == []


def test_follow_up_relation_question_switches_to_the_new_relation(gateway):
    """Lượt sau ngắn không nhắc lại số hiệu ("còn căn cứ thì sao?"): vẫn là văn bản 10/QĐ-ĐSHN, nhưng hỏi quan hệ mới."""
    client, llm, _ = gateway
    first = _chat(client, ("user", REL_Q), email="gd@dshn.vn")
    text = _chat(client, ("user", REL_Q), ("assistant", first), ("user", "còn căn cứ của nó thì sao?"), email="gd@dshn.vn")
    assert "căn cứ vào" in text and "15/2023/NĐ-CP" in text
    assert "bị thay thế bởi" not in text and "20/QĐ-ĐSHN" not in text
    assert llm.calls == []


@pytest.mark.parametrize("first, follow_up, expect, absent", [
    ("Căn cứ ban hành 10/QĐ-ĐSHN là gì?", "còn văn bản nào thay thế nó?", ["bị thay thế bởi", "20/QĐ-ĐSHN"], ["15/2023/NĐ-CP"]),
    ("Căn cứ ban hành 10/QĐ-ĐSHN là gì?", "nó còn hiệu lực không?", ["bị thay thế bởi", "20/QĐ-ĐSHN"], ["15/2023/NĐ-CP"]),
    (REL_Q, "quyết định đó căn cứ vào văn bản nào?", ["15/2023/NĐ-CP"], ["20/QĐ-ĐSHN"]),    # 8 chữ, có đại từ
])
def test_follow_up_relation_question_does_not_inherit_previous_relation(gateway, first, follow_up, expect, absent):
    """Loại quan hệ và chiều lấy từ riêng lượt nối tiếp, không cộng dồn với câu trước; số hiệu lấy từ câu trước."""
    client, llm, _ = gateway
    prev = _chat(client, ("user", first), email="gd@dshn.vn")
    text = _chat(client, ("user", first), ("assistant", prev), ("user", follow_up), email="gd@dshn.vn")
    assert all(x in text for x in expect), text
    assert not any(x in text for x in absent), text
    assert llm.calls == []


def test_follow_up_guidance_question_lists_citing_documents_with_note(gateway):
    """Không có loại quan hệ "hướng dẫn": lượt nối tiếp hỏi hướng dẫn → văn bản căn cứ / dẫn chiếu tới X, kèm ghi chú;
    không được dùng lại loại "thay thế" của câu trước."""
    client, llm, _ = gateway
    prev = _chat(client, ("user", REL_Q))
    text = _chat(client, ("user", REL_Q), ("assistant", prev), ("user", "có văn bản nào hướng dẫn nó không?"))
    assert "5/HD-ĐSHN" in text and "được dẫn chiếu trong" in text
    assert "chưa phân biệt riêng quan hệ" in text
    assert "bị thay thế bởi" not in text and "20/QĐ-ĐSHN" not in text
    assert "7/TB-BGD" not in text                          # văn bản căn cứ chỉ Ban Giám đốc được xem: không lộ
    assert llm.calls == []
    lead = _chat(client, ("user", REL_Q), ("assistant", prev), ("user", "có văn bản nào hướng dẫn nó không?"),
                 email="gd@dshn.vn")
    assert "7/TB-BGD" in lead and "được làm căn cứ cho" in lead


def test_standalone_guidance_question_goes_to_normal_search(gateway):
    """Câu hỏi độc lập "văn bản nào hướng dẫn X" không trả bảng quan hệ: tìm đoạn văn, LLM đọc nội dung."""
    client, llm, _ = gateway
    text = _chat(client, ("user", "Văn bản nào hướng dẫn Quyết định 10/QĐ-ĐSHN?"))
    assert "Quan hệ của văn bản" not in text and len(llm.calls) == 1


def test_relation_question_hides_documents_outside_user_access(gateway):
    client, _, _ = gateway
    text = _chat(client, ("user", REL_Q), email="khda@dshn.vn")
    assert "20/QĐ-ĐSHN" in text and "30/QĐ-ĐSHN" not in text


# ---------------------------------------------------------------- đường ra: SSE và nhật ký
@pytest.mark.parametrize("question", [TASK_Q, REL_Q])
def test_direct_answers_stream_in_openai_sse_format(gateway, question):
    client, _, _ = gateway
    resp = _post(client, ("user", question), email="gd@dshn.vn", stream=True)
    events = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    joined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert joined == _chat(client, ("user", question), email="gd@dshn.vn")


def test_access_log_records_returned_documents_but_never_the_question(gateway):
    client, _, log = gateway
    _chat(client, ("user", TASK_Q))
    _chat(client, ("user", REL_Q))
    raw = log.read_text(encoding="utf-8")
    task_rec, rel_rec = [json.loads(line) for line in raw.splitlines()]
    assert task_rec["email"] == "khda@dshn.vn" and task_rec["outcome"] == "ok"
    assert set(task_rec["doc_ids"]) == {ids(1), ids(2)}             # không ghi văn bản người hỏi không được xem
    assert ids(12) in rel_rec["doc_ids"] and ids(13) not in rel_rec["doc_ids"]
    for word in ("Nhiệm vụ", "Kế hoạch – Dự án", "thay thế", "10/QĐ-ĐSHN"):
        assert word not in raw
