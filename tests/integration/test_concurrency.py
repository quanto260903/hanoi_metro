"""Nhiều người hỏi CÙNG LÚC qua gateway: quyền xem, liên kết mở file và nhật ký của mỗi yêu cầu phải gắn đúng người hỏi.

Gateway dựng cho mỗi yêu cầu một bản sao nhẹ của trợ lý (copy.copy) rồi gắn linker theo người hỏi; các yêu cầu chạy
song song trong threadpool. Nếu trạng thái theo người hỏi bị ghi vào đối tượng dùng chung, kết quả của người này
sẽ lẫn sang người kia – lỗi chỉ lộ ra khi các yêu cầu chồng thời gian lên nhau, nên LLM giả ở đây cố ý chạy chậm.
Mọi văn bản là dữ liệu giả."""

import asyncio
import json
import re
import threading
import time

import httpx
import pytest

from src.access.policy import AccessPolicy, user_key
from src.agent.assistant import DocumentAssistant
from src.config import AgentConfig
from src.gateway.documents import DocumentLinks
from src.gateway.server import AccessLog, create_app
from src.indexing.indexer import Blocklist
from src.retrieval.engine import SearchEngine
from src.store.base import NGUON_AI, DocTask

from conftest import ABBREV, KEY, FakeLLM, ids, put

ROLES = {"nhan_vien": {"xem": ["phong_minh"], "chuc_nang": ["hoi_dap", "liet_ke"]},
         "lanh_dao": {"xem": "tat_ca", "chuc_nang": ["hoi_dap", "liet_ke"]}}
USERS = {"khda@dshn.vn": ("KHDA", "nhan_vien"), "vp@dshn.vn": ("VP", "nhan_vien"), "gd@dshn.vn": ("BGD", "lanh_dao")}
QUESTION = "Kế hoạch bảo dưỡng thang cuốn"
TASK_Q = "Nhiệm vụ được giao cho Phòng Kế hoạch – Dự án tháng 10/2026 là gì"
CHUNG, MAT = "TCN-CHUNG", "TCN-MAT"           # số hiệu văn bản ai cũng xem được / chỉ Ban Giám đốc xem được
ROUNDS = 6                                   # số lượt hỏi của mỗi người, bắn cùng lúc


class SlowLLM(FakeLLM):
    """Trích dẫn mọi nguồn có trong ngữ cảnh, và chậm đủ để các yêu cầu chồng lên nhau."""

    def __init__(self):
        super().__init__(reply=lambda user: " ".join(f"[{n}]" for n in sorted(set(re.findall(r"^\[(\d+)\]", user, re.M)))))
        self.running = 0
        self.peak = 0
        self._lock = threading.Lock()

    def complete(self, system, user, max_tokens=None, temperature=None):
        with self._lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            time.sleep(0.05)
            return super().complete(system, user, max_tokens, temperature)
        finally:
            with self._lock:
                self.running -= 1


@pytest.fixture
def app(store, catalog, tmp_path):
    from src.map.build import build_map
    from src.map.lookup import EntityMap
    from src.store.base import Filters
    put(store, ids(1), ["Kế hoạch bảo dưỡng thang cuốn ga Cát Linh quý IV."], so_hieu=f"1/{CHUNG}",
        trich_yeu="Kế hoạch bảo dưỡng thang cuốn", nam=2026)
    put(store, ids(2), ["Kế hoạch bảo dưỡng thang cuốn, phần kinh phí dự phòng của Ban Giám đốc."], so_hieu=f"2/{MAT}",
        trich_yeu="Kế hoạch bảo dưỡng thang cuốn (kinh phí)", nam=2026)
    put(store, ids(3), ["Giao Phòng KHDA rà soát doanh nghiệp."], so_hieu="3/TB-ĐSHN", ngay_ban_hanh="2026-10-03", nam=2026)
    put(store, ids(4), ["Ban Giám đốc giao Phòng KHDA."], so_hieu="4/TTr-BGD", ngay_ban_hanh="2026-10-08", nam=2026)
    store.set_doc_tasks(ids(3), [DocTask("KHDA", "", "Việc ai cũng xem được", "2026-10-08", "ngay", 1)], NGUON_AI)
    store.set_doc_tasks(ids(4), [DocTask("KHDA", "", "Việc chỉ lãnh đạo xem được", "2026-10-20", "ngay", 1)], NGUON_AI)
    for n, phong in {1: ["KHDA", "VP"], 2: ["BGD"], 3: ["KHDA", "VP"], 4: ["BGD"]}.items():
        store.set_access_labels(ids(n), phong)
    build_map(store, store.list_documents(Filters(max_muc_mat=9))[0], catalog)

    llm = SlowLLM()
    engine = SearchEngine(store, [store], ABBREV, entity_map=EntityMap(store))
    assistant = DocumentAssistant(engine, store, llm, AgentConfig(), outbound_guard=Blocklist(set()).assert_allowed)
    policy = AccessPolicy(enabled=True, roles=ROLES, users={e: {"phong": p, "vai_tro": r} for e, (p, r) in USERS.items()})
    links = DocumentLinks.create("bi-mat", "http://h", [tmp_path], lambda _: False)
    log = tmp_path / "truy_cap.jsonl"
    return create_app(lambda: assistant, KEY, links, policy, AccessLog(log)), llm, log


async def _ask(client, email, question, stream):
    body = {"model": "hanoi-metro-hoi-dap", "stream": stream, "messages": [{"role": "user", "content": question}]}
    resp = await client.post("/v1/chat/completions", json=body,
                             headers={"Authorization": f"Bearer {KEY}", "x-user-email": email})
    if not stream:
        return email, resp.json()["choices"][0]["message"]["content"]
    pieces = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: {")]
    return email, "".join(p["choices"][0]["delta"].get("content", "") for p in pieces)


def _fire(app, jobs):
    """Bắn mọi yêu cầu cùng lúc (asyncio.gather trên ASGI): gateway chạy chúng song song trong threadpool."""
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await asyncio.gather(*(_ask(client, *job) for job in jobs))
    return asyncio.run(run())


def _jobs(question):
    return [(email, question, i % 2 == 1) for i in range(ROUNDS) for email in USERS]   # xen kẽ người và stream / không


def test_concurrent_questions_keep_each_users_scope_and_links(app):
    app, llm, _ = app
    results = _fire(app, _jobs(QUESTION))
    assert llm.peak > 1, "các yêu cầu phải thật sự chồng lên nhau, nếu không phép thử vô nghĩa"
    for email, text in results:
        assert CHUNG in text, (email, text)
        if email == "gd@dshn.vn":
            assert MAT in text
        else:
            assert MAT not in text, f"{email} thấy văn bản chỉ Ban Giám đốc được xem"
        mine = user_key(email)
        found = re.findall(r"[?&]u=([0-9a-f]+)", text)
        assert found and set(found) == {mine}, f"liên kết mở file trong câu trả lời của {email} gắn nhầm người"
    # văn bản mật chỉ tới LLM trong đúng số lượt hỏi của lãnh đạo, không lượt nào của người khác
    assert sum(MAT in p for _, p in llm.calls) == ROUNDS


def test_concurrent_direct_answers_keep_each_users_scope(app):
    """Câu hỏi nhiệm vụ trả thẳng (không qua LLM): bảng và liên kết cũng phải theo đúng người hỏi."""
    app, llm, _ = app
    results = _fire(app, _jobs(TASK_Q))
    assert llm.calls == []
    for email, text in results:
        assert "Việc ai cũng xem được" in text
        assert ("Việc chỉ lãnh đạo xem được" in text) == (email == "gd@dshn.vn"), email
        assert set(re.findall(r"[?&]u=([0-9a-f]+)", text)) == {user_key(email)}


def test_concurrent_access_log_lines_match_their_user(app):
    app, _, log = app
    _fire(app, _jobs(QUESTION) + _jobs(TASK_Q))
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2 * ROUNDS * len(USERS), "mỗi yêu cầu đúng một dòng, không mất dòng khi ghi song song"
    for rec in records:
        assert rec["phong"] == USERS[rec["email"]][0]
        if rec["email"] != "gd@dshn.vn":
            assert ids(2) not in rec["doc_ids"] and ids(4) not in rec["doc_ids"], rec
