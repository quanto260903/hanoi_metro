"""Cấu hình phân quyền hỏng khi đang chạy (sửa tay sai vai_tro.yaml, xóa nhầm phong_ban.yaml): gateway phải KHÓA hết
(fail-closed) chứ không chạy tiếp với bảng thiếu, và tự mở lại khi file được sửa (PolicySource nạp lại theo mtime)."""
import os
import shutil

import pytest
from starlette.testclient import TestClient

from src.access.policy import PolicySource
from src.agent.assistant import DocumentAssistant
from src.config import AgentConfig
from src.gateway.server import NOT_REGISTERED, create_app
from src.retrieval.engine import SearchEngine

from conftest import ABBREV, BB_ID, KEY, ROOT, FakeLLM, _content

QUESTION = "Thiết bị nào tại DC Duy Tân bị hỏng?"


@pytest.fixture
def setup(indexed_store, tmp_path):
    d = tmp_path / "access"
    d.mkdir()
    for name in ("phong_ban.yaml", "vai_tro.yaml"):
        shutil.copy(ROOT / "config" / "access" / name, d / name)
    (d / "nguoi_dung.csv").write_text("email,ho_ten,phong,vai_tro,xem_them\nnv@dshn.vn,NV,KHDA,nhan_vien,\n", encoding="utf-8")
    (d / "cap_rieng.csv").write_text("email,doc_id,ghi_chu\n", encoding="utf-8")
    indexed_store.set_access_labels(BB_ID, ["KHDA"])
    llm = FakeLLM("Biên bản kiểm đếm thiết bị [1].")
    assistant = DocumentAssistant(SearchEngine(indexed_store, [indexed_store], ABBREV), indexed_store, llm, AgentConfig())
    return TestClient(create_app(lambda: assistant, KEY, policy=PolicySource(d, enabled=True))), llm, d


def _ask(client):
    return _content(client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": QUESTION}]},
                                headers={"Authorization": f"Bearer {KEY}", "x-user-email": "nv@dshn.vn"}))


def _touch(path, text):
    path.write_text(text, encoding="utf-8")
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))   # bảo đảm mtime đổi dù hệ thống tệp làm tròn


@pytest.mark.parametrize("name, broken", [
    ("vai_tro.yaml", "vai_tro: [khong: hop le"),           # YAML hỏng
    ("vai_tro.yaml", "- chi_la_danh_sach\n"),              # YAML đúng cú pháp nhưng sai cấu trúc
    ("phong_ban.yaml", None),                              # xóa nhầm file
])
def test_broken_access_config_locks_everyone_then_recovers(setup, name, broken):
    client, llm, d = setup
    good = (d / name).read_text(encoding="utf-8")
    assert "**Nguồn:**" in _ask(client) and len(llm.calls) == 1, "điều kiện thử: cấu hình đúng thì hỏi được"
    if broken is None:
        (d / name).unlink()
    else:
        _touch(d / name, broken)
    assert _ask(client) == NOT_REGISTERED and len(llm.calls) == 1, "cấu hình hỏng: khóa hết, không tìm, không gọi LLM"
    _touch(d / name, good)
    assert "**Nguồn:**" in _ask(client), "sửa lại file: mở lại ngay, không cần khởi động lại gateway"
