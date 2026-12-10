"""Chẩn đoán câu trả lời không đạt (src/eval/diagnose.py): mỗi kiểu hỏng phải được gọi đúng tên."""
from src.access.policy import AccessPolicy
from src.eval.diagnose import diagnose
from src.retrieval.engine import SearchEngine

from conftest import ABBREV, BB_ID

QUESTION = "Cisco Switch N3K93180 ở Duy Tân bị hỏng gì"
ROLES = {"nhan_vien": {"xem": ["phong_minh"], "chuc_nang": ["hoi_dap"]}}


def _engine(store):
    return SearchEngine(store, [store], ABBREV)


def _policy(**users):
    return AccessPolicy(enabled=True, roles=ROLES, users={e: {"phong": p, "vai_tro": "nhan_vien"} for e, p in users.items()})


def test_right_document_reaching_llm_is_not_blamed(indexed_store):
    d = diagnose(QUESTION, indexed_store, _engine(indexed_store), expected=[BB_ID])
    assert d.causes == [] and d.expected_ids == [BB_ID]
    assert "đã đưa cho LLM" in d.report()


def test_document_missing_from_index(indexed_store):
    d = diagnose(QUESTION, indexed_store, _engine(indexed_store), expected=["999/QĐ-KHONGCO"])
    assert any("không có trong chỉ mục" in c for c in d.causes)
    assert d.as_case("x") is None, "không biết văn bản đúng thì không lưu thành câu đo"


def test_user_without_access_to_the_right_document(indexed_store):
    indexed_store.set_access_labels(BB_ID, ["KT"])
    d = diagnose(QUESTION, indexed_store, _engine(indexed_store), policy=_policy(**{"a@dshn.vn": "TC"}),
                 email="a@dshn.vn", expected=[BB_ID])
    assert any("không có quyền xem" in c for c in d.causes)
    assert "ngoài quyền" in d.report()


def test_unregistered_user_is_refused_before_search(indexed_store):
    d = diagnose(QUESTION, indexed_store, _engine(indexed_store), policy=_policy(), email="la@ngoai.vn")
    assert "không được dùng hỏi đáp" in d.causes[0]


def test_answer_ignoring_the_right_source_blames_the_llm_step(indexed_store):
    d = diagnose(QUESTION, indexed_store, _engine(indexed_store), expected=[BB_ID],
                 answer="Không có thông tin về thiết bị này trong tài liệu.")
    assert any("LLM đã có đoạn" in c for c in d.causes)


def test_saved_case_uses_bakeoff_format(indexed_store):
    case = diagnose(QUESTION, indexed_store, _engine(indexed_store), expected=[BB_ID]).as_case("cd-1")
    assert case == {"id": "cd-1", "type": "chan_doan", "question": QUESTION, "answers": [{"doc_id": BB_ID}]}


def test_diagnosis_never_logs_or_stores_the_question(indexed_store, caplog, tmp_path, monkeypatch):
    """Chẩn đoán chạy lại cả luồng hỏi đáp: câu hỏi không được lọt vào log (bất biến không ghi nội dung câu hỏi)."""
    import logging
    cwd = tmp_path / "thu_muc_lam_viec"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    secret = "Câu hỏi riêng tư về Cisco Switch N3K93180 ở Duy Tân"
    with caplog.at_level(logging.DEBUG):
        d = diagnose(secret, indexed_store, _engine(indexed_store), expected=[BB_ID])
    assert d.question == secret
    assert all("riêng tư" not in r.getMessage() for r in caplog.records)
    assert list(cwd.iterdir()) == [], "không tự ghi tệp nào (chỉ --luu mới lưu câu hỏi)"
