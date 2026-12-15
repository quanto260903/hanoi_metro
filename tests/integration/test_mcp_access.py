"""MCP theo người dùng: email qua header chỉ được tin khi kèm đúng khóa; mọi công cụ lọc theo quyền người gọi."""

import json
import re
from typing import Dict

import anyio
import httpx2
import pytest
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.transport_security import TransportSecuritySettings

from src.access.policy import load_policy
from src.agent import mcp_server
from src.agent.assistant import DocumentAssistant
from src.config import AgentConfig
from src.gateway.server import NOT_REGISTERED, AccessLog
from src.indexing.indexer import Blocklist
from src.retrieval.engine import SearchEngine
from src.store.base import Filters

from conftest import ABBREV, BB_ID, ROOT, FakeLLM

KEY = "khoa-mcp-thu"
CONFIG = ROOT / "config" / "access"
USERS = ("nv.khda@vidu.vn,Nhân viên KHDA,KHDA,nhan_vien,\n"
         "nv.vt@vidu.vn,Nhân viên VT,VTQLPT,nhan_vien,\n"
         "ld@vidu.vn,Lãnh đạo,BDH,lanh_dao,\n")


def _policy(tmp_path):
    d = tmp_path / "access"
    d.mkdir()
    (d / "phong_ban.yaml").write_text((CONFIG / "phong_ban.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    roles = (CONFIG / "vai_tro.yaml").read_text(encoding="utf-8")
    roles = roles.replace("  nhan_vien:\n    ten: Nhân viên\n    xem: [phong_minh, CHUNG]\n    chuc_nang: [hoi_dap, tom_tat, soan_thao, liet_ke]",
                          "  nhan_vien:\n    ten: Nhân viên\n    xem: [phong_minh, CHUNG]\n    chuc_nang: [hoi_dap, tom_tat, liet_ke]")
    (d / "vai_tro.yaml").write_text(roles, encoding="utf-8")
    (d / "nguoi_dung.csv").write_text("email,ho_ten,phong,vai_tro,xem_them\n" + USERS, encoding="utf-8")
    (d / "cap_rieng.csv").write_text("email,doc_id,ghi_chu\n", encoding="utf-8")
    policy = load_policy(d, enabled=True)
    assert policy.problems == []
    return policy


@pytest.fixture
def mcp_on(indexed_store, tmp_path, monkeypatch):
    cv_id = next(d.doc_id for d in indexed_store.list_documents(Filters())[0] if d.doc_id != BB_ID)
    indexed_store.set_access_labels(cv_id, ["VTQLPT"], "duyet")
    indexed_store.set_access_labels(BB_ID, ["KHDA"], "duyet")
    assistant = DocumentAssistant(SearchEngine(indexed_store, [indexed_store], ABBREV), indexed_store, FakeLLM("x"),
                                  AgentConfig(), outbound_guard=Blocklist(set()).assert_allowed)
    monkeypatch.setattr(mcp_server.settings.agent, "access_control", True)
    monkeypatch.setattr(mcp_server.settings.agent, "mcp_api_key", KEY)
    policy = _policy(tmp_path)
    monkeypatch.setattr(mcp_server, "current_policy", lambda: policy)
    log = AccessLog(tmp_path / "log.jsonl")
    monkeypatch.setattr(mcp_server, "access_log", lambda: log)
    monkeypatch.setitem(mcp_server.runtime.__dict__, "store", indexed_store)
    monkeypatch.setitem(mcp_server.runtime.__dict__, "assistant", assistant)
    monkeypatch.setitem(mcp_server.runtime.__dict__, "clarifier", None)
    return cv_id, tmp_path / "log.jsonl"


def _call(headers: Dict[str, str], tool: str, args: dict) -> str:
    """Gọi công cụ qua streamable-http thật (trong bộ nhớ), như LibreChat gọi."""
    async def go() -> str:
        security = TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=["127.0.0.1"])
        app = mcp_server.server.streamable_http_app(transport_security=security)
        async with mcp_server.server.session_manager.run():
            http = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1",
                                      headers=headers)
            async with Client(streamable_http_client("http://127.0.0.1/mcp", http_client=http)) as client:
                result = await client.call_tool(tool, args)
                return "".join(getattr(c, "text", "") for c in result.content)
    return anyio.run(go)


def _user(email: str, key: str = KEY) -> Dict[str, str]:
    return {"authorization": f"Bearer {key}", "x-user-email": email}


def test_identity_is_trusted_only_with_the_shared_key(mcp_on):
    assert _call({"x-user-email": "ld@vidu.vn"}, "list_documents", {}) == mcp_server.MCP_UNTRUSTED
    assert _call(_user("ld@vidu.vn", key="sai"), "list_documents", {}) == mcp_server.MCP_UNTRUSTED
    assert _call(_user(""), "list_documents", {}) == mcp_server.MCP_NO_USER
    assert _call(_user("{{LIBRECHAT_USER_EMAIL}}"), "list_documents", {}) == mcp_server.MCP_NO_USER
    assert _call(_user("la@vidu.vn"), "list_documents", {}) == NOT_REGISTERED


def test_each_caller_sees_only_their_documents(mcp_on):
    cv_id, _ = mcp_on
    vt = _call(_user("nv.vt@vidu.vn"), "list_documents", {})
    khda = _call(_user("NV.KHDA@vidu.vn"), "list_documents", {})
    ld = _call(_user("ld@vidu.vn"), "list_documents", {})
    assert "916/CV-VT&QLPT" in vt and "Tổng cộng 1 văn bản" in vt
    assert "916/CV-VT&QLPT" not in khda and "Tổng cộng 1 văn bản" in khda
    assert "Tổng cộng 2 văn bản" in ld, "lãnh đạo xem toàn bộ"
    # đọc thẳng theo doc_id / số hiệu ngoài phạm vi: không lộ
    assert "916/CV-VT&QLPT" not in _call(_user("nv.khda@vidu.vn"), "read_document", {"document": cv_id})
    assert "916/CV-VT&QLPT" in _call(_user("nv.vt@vidu.vn"), "read_document", {"document": cv_id})
    found = _call(_user("nv.khda@vidu.vn"), "search_documents", {"query": "916/CV-VT&QLPT"})
    assert "916/CV-VT&QLPT" not in found


def test_role_features_apply_and_access_log_has_no_query_text(mcp_on):
    _, log_path = mcp_on
    denied = _call(_user("nv.khda@vidu.vn"), "draft_report", {"topic": "kế hoạch bảo trì bí mật"})
    assert denied == mcp_server.FEATURE_DENIED, "vai trò nhân viên (bản thử) không có soạn thảo"
    _call(_user("nv.vt@vidu.vn"), "list_documents", {"keyword": "câu hỏi riêng tư"})
    _call(_user("nv.vt@vidu.vn"), "list_documents", {})
    log = log_path.read_text(encoding="utf-8")
    records = [json.loads(line) for line in log.splitlines()]
    assert [(r["email"], r["model"], r["outcome"]) for r in records] == [
        ("nv.khda@vidu.vn", "mcp:draft_report", "tu_choi"), ("nv.vt@vidu.vn", "mcp:list_documents", "ok"),
        ("nv.vt@vidu.vn", "mcp:list_documents", "ok")]
    assert records[1]["doc_ids"] == [] and records[2]["doc_ids"] == [mcp_on[0]] and "bí mật" not in log and "riêng tư" not in log


def test_without_http_headers_tools_stay_locked(mcp_on):
    """stdio / gọi trực tiếp: không có header người dùng → khóa như trước."""
    result = anyio.run(lambda: mcp_server.server.call_tool("list_documents", {}))
    assert "".join(getattr(c, "text", "") for c in result.content) == mcp_server.MCP_LOCKED


def _links_in(text: str):
    """[(doc_id, u, e, k)] của mọi liên kết Markdown /tai-lieu/ trong kết quả công cụ."""
    from urllib.parse import parse_qs, urlparse
    out = []
    for url in re.findall(r"\]\((http://[^)\s]+)\)", text):
        parsed = urlparse(url)
        q = parse_qs(parsed.query)
        out.append((parsed.path.split("/")[2], q.get("u", [""])[0], q.get("e", [""])[0], q.get("k", [""])[0]))
    return out


def test_sources_are_clickable_links_signed_for_the_caller(mcp_on, indexed_store, monkeypatch):
    """Nguồn là liên kết Markdown tới gateway, ký cho đúng người gọi: agent chỉ chép lại, không phải tự tạo đường dẫn."""
    from src.access.policy import user_key
    from src.gateway.documents import DocumentLinks
    cv_id, _ = mcp_on
    links = DocumentLinks.create("khoa-ky-thu", "http://gw.vidu:8767", [ROOT], lambda d: False)
    monkeypatch.setattr(mcp_server, "doc_links", lambda: links)
    me = user_key("nv.vt@vidu.vn")

    listed = _call(_user("nv.vt@vidu.vn"), "list_documents", {})
    found = _call(_user("nv.vt@vidu.vn"), "search_documents", {"query": "916/CV-VT&QLPT"})
    read = _call(_user("nv.vt@vidu.vn"), "read_document", {"document": cv_id})
    for text in (listed, found, read):
        got = _links_in(text)
        assert got and all(d == cv_id and u == me for d, u, _, _ in got), text
        # chữ ký hợp lệ với gateway (403 = sai chữ ký; ở đây không có file gốc nên 404)
        for d, u, e, k in got:
            assert links.resolve(indexed_store, d, k, u, e, can_open=lambda *_: True)[0] != 403
    assert "**Nguồn:**" in found and "NGUYÊN VĂN" in found
    # người khác cầm liên kết của nv.vt: chữ ký không khớp người đó
    d, _, e, k = _links_in(read)[0]
    assert links.resolve(indexed_store, d, k, user_key("ld@vidu.vn"), e, can_open=lambda *_: True)[0] == 403


def test_without_link_base_url_sources_stay_plain_text(mcp_on, monkeypatch):
    monkeypatch.setattr(mcp_server, "doc_links", lambda: None)
    found = _call(_user("nv.vt@vidu.vn"), "search_documents", {"query": "916/CV-VT&QLPT"})
    assert "**Nguồn:**" in found and "http" not in found
