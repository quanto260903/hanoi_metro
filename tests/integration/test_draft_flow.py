"""Soạn thảo qua gateway: học bố cục từ văn bản mẫu cùng loại, xuất bản Word theo Nghị định 30, tải về theo người dùng."""

import io
import re
import zipfile
from pathlib import Path

from starlette.testclient import TestClient

from src.agent.assistant import DocumentAssistant
from src.config import AgentConfig
from src.files.uploads import FileLinks, UploadStore
from src.gateway.server import FileFeatures, create_app
from src.indexing.indexer import Blocklist
from src.retrieval.engine import SearchEngine
from src.store.base import Filters

from conftest import ABBREV, BB_ID, KEY, ROOT, FakeLLM, _content

SYNONYMS = ROOT / "config" / "excel" / "ten_cot.yaml"
REQUEST = "Soạn công văn đề nghị khắc phục thiết bị hỏng tại DC Duy Tân"


def _assistant(store, **cfg):
    llm = FakeLLM("## 1. Nội dung\nThiết bị bị hỏng [1]. Kinh phí [cần bổ sung: dự toán].")
    return DocumentAssistant(SearchEngine(store, [store], ABBREV), store, llm, AgentConfig(**cfg),
                             outbound_guard=Blocklist(set()).assert_allowed), llm


def _client(assistant, tmp_path: Path, links: bool = True):
    ustore = UploadStore(tmp_path / "uploads")
    ff = FileFeatures(ustore, FileLinks("s", "http://testserver", ustore) if links else None, SYNONYMS)
    return TestClient(create_app(lambda: assistant, KEY, files=ff))


def _ask(client, text):
    return _content(client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
                                json={"model": "hanoi-metro-hoi-dap", "messages": [{"role": "user", "content": text}]}))


def _cv_id(store):
    return next(d.doc_id for d in store.list_documents(Filters())[0] if d.doc_id != BB_ID)


def test_draft_learns_layout_from_same_type_document_and_offers_word_file(indexed_store, tmp_path):
    assistant, llm = _assistant(indexed_store)
    client = _client(assistant, tmp_path)
    text = _ask(client, REQUEST)
    prompt = llm.calls[-1][1]
    assert "VĂN BẢN MẪU" in prompt and "--- Mẫu 1: CV …/CV-VT&QLPT" in prompt, "công văn 916 là mẫu cùng loại"
    assert "916/CV" not in prompt.split("VĂN BẢN MẪU")[1].split("TÀI LIỆU:")[0], "số hiệu trong khung mẫu đã che"
    assert "**Văn bản mẫu tham khảo bố cục:**" in text
    link = re.search(r"\*\*Tải bản Word \(thể thức Nghị định 30\):\*\* \[(Du_thao_Cong_van_[\w]+\.docx)\]\((http://testserver[^)]+)\)",
                     text)
    assert link, text
    resp = client.get(link.group(2).replace("http://testserver", ""))
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        doc = z.read("word/document.xml").decode("utf-8")
    assert "V/v đề nghị khắc phục thiết bị hỏng tại DC Duy Tân" in doc and "[1]" not in doc


def test_templates_go_through_the_confidential_check_and_can_be_switched_off(indexed_store, tmp_path):
    assistant, llm = _assistant(indexed_store)
    plan = assistant.plan_report("khắc phục thiết bị hỏng tại DC Duy Tân", "cong_van")
    assert _cv_id(indexed_store) in plan.extra_doc_ids and plan.draft.code == "CV"
    off, llm_off = _assistant(indexed_store, report_templates=0)
    _ask(_client(off, tmp_path), REQUEST)
    assert "VĂN BẢN MẪU" not in llm_off.calls[-1][1]


def test_without_signed_links_the_draft_has_no_word_link(indexed_store, tmp_path):
    assistant, _ = _assistant(indexed_store)
    assert "Tải bản Word" not in _ask(_client(assistant, tmp_path, links=False), REQUEST)


def _post(client, history, text):
    messages = [{"role": r, "content": c} for r, c in history] + [{"role": "user", "content": text}]
    return _content(client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
                                json={"model": "hanoi-metro-hoi-dap", "messages": messages}))


def test_follow_up_edits_the_previous_draft_keeping_form_and_sources(indexed_store, tmp_path):
    assistant, llm = _assistant(indexed_store)
    client = _client(assistant, tmp_path)
    first = _ask(client, REQUEST)
    history = [("user", REQUEST), ("assistant", first)]

    llm.reply = "## 1. Nội dung\nThiết bị bị hỏng [1].\n## 2. Kinh phí\nTheo biên bản [2]."
    edited = _post(client, history, "Thêm phần kinh phí dự kiến")
    system, prompt = llm.calls[-1]
    assert "sửa PHẦN NỘI DUNG" in system
    assert "Thiết bị bị hỏng [1]. Kinh phí [cần bổ sung: dự toán]." in prompt, "gửi lại phần nội dung cũ"
    assert "CỘNG HÒA" not in prompt and "Nơi nhận" not in prompt, "không gửi lại phần thể thức"
    added = prompt.split("TÀI LIỆU BỔ SUNG:")[1]
    assert added.lstrip().startswith("[2]"), "tài liệu bổ sung đánh số tiếp sau [1] cũ"
    assert "V/v đề nghị khắc phục thiết bị hỏng tại DC Duy Tân" in edited and "## 2. Kinh phí" in edited
    assert "| **Nơi nhận:**" in edited and "**Tài liệu tham khảo (nội bộ):**" in edited
    assert "**Tài liệu bổ sung (nội bộ):**\n- [2]" in edited and "Tải bản Word" in edited

    # sửa câu chữ: không tìm thêm tài liệu; sửa tiếp được cả bản đã sửa
    llm.reply = "## 1. Nội dung\nThiết bị hỏng [1]."
    _post(client, history + [("user", "Thêm phần kinh phí dự kiến"), ("assistant", edited)], "Rút gọn lại")
    assert "(không có – chỉ sửa câu chữ" in llm.calls[-1][1] and "## 2. Kinh phí" in llm.calls[-1][1]

    # sửa lần hai có thêm nguồn: đánh số tiếp [3], giữ nguồn bổ sung [2] của lần trước trong cùng một khối
    llm.reply = "## 1. Nội dung\nThiết bị bị hỏng [1].\n## 2. Kinh phí\nTheo biên bản [2], công văn [3]."
    twice = _post(client, history + [("user", "Thêm phần kinh phí dự kiến"), ("assistant", edited)], "Bổ sung căn cứ")
    assert llm.calls[-1][1].split("TÀI LIỆU BỔ SUNG:")[1].lstrip().startswith("[3]")
    assert twice.count("**Tài liệu bổ sung (nội bộ):**") == 1 and "\n- [2]" in twice and "\n- [3]" in twice

    # câu hỏi sau bản dự thảo vẫn là tra cứu
    llm.reply = "Không có thông tin [1]."
    _post(client, history, "Kinh phí bảo trì năm 2025 là bao nhiêu?")
    assert "sửa PHẦN NỘI DUNG" not in llm.calls[-1][0] and "soạn PHẦN NỘI DUNG" not in llm.calls[-1][0]
