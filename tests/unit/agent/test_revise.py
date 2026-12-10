import pytest

from src.agent.assistant import DocumentAssistant
from src.agent.intent import adds_content, is_revision
from src.agent.revise import parse_draft
from src.config import AgentConfig
from src.indexing.indexer import Blocklist
from src.retrieval.engine import SearchEngine

from conftest import ABBREV, FakeLLM

BODY = "## 1. Nội dung\nThiết bị tại DC Duy Tân bị hỏng [1].\n- Kinh phí: [cần bổ sung: dự toán]"


@pytest.mark.parametrize("text, expected", [
    ("Thêm phần kinh phí dự kiến", True),
    ("Bạn ơi, bổ sung căn cứ pháp lý giúp tôi", True),
    ("Rút gọn mục 2 lại", True),
    ("Bỏ đoạn cuối đi", True),
    ("Đổi thành gửi Sở Xây dựng", True),
    ("Viết lại trang trọng hơn", True),
    ("Kinh phí năm 2025 là bao nhiêu?", False),          # câu hỏi sau bản dự thảo: tra cứu
    ("Bộ Xây dựng có quy định gì về việc này", False),    # "bộ" không phải "bỏ"
    ("Thấy văn bản này ở đâu", False),
    ("Sửa phần 2 thế nào cho đúng", False),               # hỏi cách sửa, không phải nhờ sửa
    ("Soạn công văn khác về giá vé", False),              # soạn mới
])
def test_revision_request_grammar(text, expected):
    assert is_revision(text) is expected


def test_only_requests_that_add_content_search_the_corpus():
    assert adds_content("Thêm phần kinh phí") and adds_content("Nêu rõ căn cứ")
    assert not adds_content("Rút gọn mục 2") and not adds_content("Viết lại trang trọng hơn")


@pytest.mark.parametrize("kind, name, topic", [
    ("to_trinh", "TỜ TRÌNH", "xin kinh phí sửa chữa thiết bị"),
    ("bao_cao", "BÁO CÁO", "tình hình thiết bị tại DC Duy Tân"),
    ("cong_van", "", "đề nghị khắc phục thiết bị hỏng"),
    ("tong_hop", "BẢN TỔNG HỢP", "sự cố thiết bị"),
])
def test_every_draft_type_is_split_back_into_its_parts(indexed_store, kind, name, topic):
    assistant = DocumentAssistant(SearchEngine(indexed_store, [indexed_store], ABBREV), indexed_store, FakeLLM(BODY),
                                  AgentConfig(), outbound_guard=Blocklist(set()).assert_allowed)
    text = assistant.draft_report(topic, kind, recipient="Sở Xây dựng", unit="Phòng KHDA").text
    draft = parse_draft(text, assistant.cfg.organization)
    assert draft is not None and draft.body == BODY
    assert (draft.form.report_type, draft.form.name, draft.form.topic) == (kind, name, topic)
    assert draft.head + draft.body in text and "CỘNG HÒA" not in draft.body and "Nơi nhận" not in draft.body
    if kind != "tong_hop":
        assert draft.form.unit == "PHÒNG KHDA" and "| **Nơi nhận:**" in draft.foot
    if kind in ("to_trinh", "cong_van"):
        assert draft.form.recipient == "Sở Xây dựng"
    assert draft.refs.startswith("**Tài liệu tham khảo (nội bộ):**") and draft.last_citation == 1


def test_ordinary_answer_is_not_a_draft():
    assert parse_draft("Thiết bị bị hỏng [1].\n\n**Nguồn:**\n- [1] a.pdf") is None
