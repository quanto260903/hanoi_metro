"""Hỏi nhiệm vụ được giao theo phòng + thời gian (src/agent/tasks.py, SQLiteStore.tasks_query) – dữ liệu giả."""
from datetime import date

from conftest import FakeLLM, ids, put
from src.agent.assistant import DocumentAssistant
from src.agent.tasks import parse_task_question
from src.config import AgentConfig
from src.map.lookup import EntityMap
from src.retrieval.engine import SearchEngine
from src.store.base import NGUON_AI, AccessScope, DocTask, Filters
from src.text.abbrev import AbbreviationDictionary

TODAY = date(2026, 12, 2)
UNITS = {"phong ke hoach du an": ("KHDA", "Phòng Kế hoạch – Dự án"), "xn2a": ("XN2", "Xí nghiệp 2A")}


def _units(text):
    t = text.lower()
    return [v for k, v in (("kế hoạch – dự án", UNITS["phong ke hoach du an"]), ("kế hoạch dự án", UNITS["phong ke hoach du an"]),
                           ("xn2a", UNITS["xn2a"])) if k in t]


def test_detects_task_questions_and_time():
    q = parse_task_question("Nhiệm vụ được giao cho phòng kế hoạch dự án tháng 10 là gì", _units, TODAY)
    assert q.units == [("KHDA", "Phòng Kế hoạch – Dự án")] and q.period == "2026-10" and q.year_assumed
    assert parse_task_question("XN2A được giao việc gì tháng 3/2025", _units, TODAY).period == "2025-03"
    later = parse_task_question("việc được giao cho XN2A tháng 12", _units, date(2026, 5, 1))
    assert later.period == "2025-12"                      # tháng sau tháng hiện tại → năm trước
    assert parse_task_question("việc được giao tháng này", _units, TODAY).period == "2026-12"
    assert parse_task_question("việc được giao tháng trước", _units, date(2026, 1, 15)).period == "2025-12"
    assert parse_task_question("nhiệm vụ được giao năm 2025", _units, TODAY).period == "2025"
    assert parse_task_question("Hạ tầng truyền dẫn của XN2A như thế nào", _units, TODAY) is None
    assert parse_task_question("Chức năng nhiệm vụ của phòng kế hoạch dự án", _units, TODAY) is None
    # hỏi VĂN BẢN về chủ đề giao việc → tìm văn bản như thường; có chữ "nhiệm vụ" thì vẫn là câu hỏi nhiệm vụ
    assert parse_task_question("Văn bản của XN2A về phân công công việc trong phòng", _units, TODAY) is None
    assert parse_task_question("Văn bản giao nhiệm vụ cho XN2A tháng 10", _units, TODAY).period == "2026-10"
    # câu nối tiếp được ghép sau câu trước: mốc thời gian nhắc sau cùng thắng
    follow = "Nhiệm vụ được giao cho XN2A tháng 10/2026 là gì {}"
    assert parse_task_question(follow.format("còn tháng 9/2026 thì sao?"), _units, TODAY).period == "2026-09"
    assert parse_task_question(follow.format("còn tháng này?"), _units, TODAY).period == "2026-12"
    assert parse_task_question("nhiệm vụ được giao năm 2025 còn năm 2026?", _units, TODAY).period == "2026"


def _tasks_store(store):
    put(store, ids(1), ["Giao Phòng KHDA rà soát doanh nghiệp."], so_hieu="22063/SXD-KHTC", ngay_ban_hanh="2026-10-03", nam=2026)
    put(store, ids(2), ["Giao Phòng KHDA, VP góp ý dự thảo hợp đồng."], so_hieu="2133/ĐSĐT-KHTH", ngay_ban_hanh="2026-09-25", nam=2026)
    put(store, ids(3), ["Giao XN2 kiểm tra thiết bị."], so_hieu="15/TB-ĐSHN", ngay_ban_hanh="2026-10-05", nam=2026)
    put(store, ids(4), ["Văn bản mật của phòng KHDA."], so_hieu="9/TTr-KHDA", ngay_ban_hanh="2026-10-08", nam=2026)
    store.set_doc_tasks(ids(1), [DocTask("KHDA", "", "Rà soát doanh nghiệp có năng lực", "2026-10-08", "ngay", 1)], NGUON_AI)
    store.set_doc_tasks(ids(2), [DocTask("KHDA;VP", "", "Góp ý dự thảo hợp đồng", "2026-10-09", "ngay", 2)], NGUON_AI)
    store.set_doc_tasks(ids(3), [DocTask("XN2", "", "Kiểm tra thiết bị", "", "khong_co", 1)], NGUON_AI)
    store.set_doc_tasks(ids(4), [DocTask("KHDA", "", "Việc trong văn bản không được xem", "2026-10-20", "ngay", 1)], NGUON_AI)
    return store


def test_tasks_query_by_unit_month_and_access(store):
    st = _tasks_store(store)
    tasks, total = st.tasks_query(Filters(), ["KHDA"], "2026-10")
    # văn bản tháng 9 nhưng hạn tháng 10 vẫn tính; phòng ghép "KHDA;VP" vẫn khớp; XN2 không lẫn vào
    assert total == 3 and [t.doc_id for t in tasks][:2] == [ids(1), ids(2)]
    allowed = Filters(access=AccessScope(doc_ids=frozenset({ids(1), ids(2), ids(3)})))
    tasks, total = st.tasks_query(allowed, ["KHDA"], "2026-10")
    assert total == 2 and ids(4) not in {t.doc_id for t in tasks}          # không lộ nhiệm vụ của văn bản không được xem
    assert st.tasks_query(Filters(), ["VP"], "")[1] == 1
    assert st.tasks_query(Filters(), [], "2026-10")[1] == 4


def test_assistant_answers_task_question_without_llm(store, catalog):  # noqa: F811
    from src.map.build import build_map
    st = _tasks_store(store)
    build_map(st, st.list_documents(Filters())[0], catalog)
    llm = FakeLLM()
    engine = SearchEngine(st, [st], AbbreviationDictionary([]), entity_map=EntityMap(st))
    assistant = DocumentAssistant(engine, st, llm, AgentConfig())
    plan = assistant.plan_ask("Nhiệm vụ được giao cho Phòng Kế hoạch – Dự án tháng 10/2026 là gì", Filters())
    assert not plan.system and llm.calls == []
    assert "Rà soát doanh nghiệp có năng lực" in plan.direct and "Góp ý dự thảo hợp đồng" in plan.direct
    assert "Kiểm tra thiết bị" not in plan.direct
    assert "**Nguồn:**" in plan.direct and "chưa được cán bộ duyệt" in plan.direct
    assert set(plan.extra_doc_ids) == {ids(1), ids(2), ids(4)}
    normal = assistant.plan_ask("Kiểm tra thiết bị của XN2", Filters())       # không phải câu hỏi nhiệm vụ: tìm như thường
    assert normal.system or "Không tìm thấy" in normal.direct


def test_due_status_and_overdue_questions(store):
    from src.agent.tasks import due_status
    t = lambda han, loai="ngay": DocTask("KHDA", "", "x", han, loai)          # noqa: E731
    assert due_status(t("2026-11-30"), TODAY) == "**quá hạn 2 ngày**"
    assert due_status(t("2026-12-02"), TODAY) == "**hạn hôm nay**"
    assert due_status(t("2026-12-09"), TODAY) == "còn 7 ngày"
    assert due_status(t("", "dinh_ky"), TODAY) == "định kỳ" and due_status(t(""), TODAY) == "—"
    q = parse_task_question("Phòng kế hoạch dự án có việc nào quá hạn không", _units, TODAY)
    assert q.due == "qua_han" and q.period == "" and q.due_range == ("0000-01-01", "2026-12-01")
    q = parse_task_question("Việc được giao cho XN2A sắp đến hạn", _units, TODAY)
    assert q.due == "sap_den_han" and q.due_range == ("2026-12-02", "2026-12-09")
    st = _tasks_store(store)
    over, n = st.tasks_query(Filters(), ["KHDA"], "", han_from="0000-01-01", han_to="2026-10-08")
    assert n == 1 and over[0].han == "2026-10-08"                      # nhiệm vụ không có ngày hạn không bị tính


def test_document_questions_are_not_task_lists():
    assert parse_task_question("Thông báo 2438/TB-ĐSHN giao nhiệm vụ gì?", _units, TODAY) is None
    assert parse_task_question("Phân công nhiệm vụ cho nhân sự Phòng An toàn – Chất lượng", _units, TODAY) is None
    assert parse_task_question("Nhiệm vụ được giao cho phòng kế hoạch dự án tháng 10 là gì", _units, TODAY) is not None
