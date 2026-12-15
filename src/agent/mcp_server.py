"""
Hanoi Metro AI Agent - MCP Server cho LibreChat.
Đưa các chức năng của trợ lý thành công cụ MCP để agent trong LibreChat gọi:
  search_documents, ask_documents, summarize_document, draft_report, list_documents, read_document.
Chạy:  python -m src.agent.mcp_server              (streamable-http, MCP_HOST:MCP_PORT/mcp)
       python -m src.agent.mcp_server --stdio
Lỗi trả về người dùng là thông báo đã kiểm soát (không lộ exception, đường dẫn, câu truy vấn nội bộ).

Phân quyền (ACCESS_CONTROL=on): LibreChat gửi email người đăng nhập qua header ACCESS_USER_HEADER
("{{LIBRECHAT_USER_EMAIL}}", LibreChat tự mở kết nối riêng cho từng người khi header có biến người dùng) kèm
"Authorization: Bearer <MCP_API_KEY>". Header email chỉ được tin khi khóa đúng; mọi công cụ chạy với Filters quyền
của người đó và chức năng vai trò cho phép, giống gateway. stdio không có header → khóa.

Liên kết mở tài liệu gốc: nguồn trong kết quả công cụ là liên kết Markdown tới gateway (/tai-lieu/…), ký riêng cho người
gọi và hết hạn như gateway (DOC_LINK_TTL_HOURS). Agent chỉ chép lại, không phải tự tạo đường dẫn. Cần DOC_LINK_BASE_URL
= địa chỉ gateway mà trình duyệt người dùng mở được (MCP chạy cổng khác nên không tự suy ra); thiếu → nguồn dạng chữ.
"""

import argparse
import copy
import functools
import hmac
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, List, Literal, Mapping, Optional, Tuple, TypeVar

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from src.access.policy import AccessPolicy, PolicySource, Principal
from src.agent.assistant import Answer, DocumentAssistant, Linker, Source, cite_text, format_listing
from src.agent.errors import user_message
from src.config import settings
from src.gateway.documents import DocumentLinks
from src.gateway.server import NOT_REGISTERED, AccessLog, document_links
from src.runtime import build_runtime
from src.store.base import Filters

logger = logging.getLogger("hanoi_metro.mcp")
T = TypeVar("T")

runtime = build_runtime()

server = MCPServer(
    name="hanoi-metro-docs",
    title="Tài liệu nội bộ Đường sắt Hà Nội",
    instructions=(
        "Công cụ tra cứu kho tài liệu nội bộ Công ty TNHH MTV Đường sắt Hà Nội (công văn, quyết định, biên bản, "
        "quy trình vận hành – bảo trì, định mức...). Dùng search_documents để lấy đoạn trích kèm nguồn rồi tự trả lời, "
        "hoặc ask_documents để nhận câu trả lời có trích dẫn. Luôn giữ trích dẫn [n] và danh sách nguồn khi trả lời người dùng. "
        "Dùng list_documents cho câu hỏi liệt kê / thống kê, summarize_document để tóm tắt, draft_report để soạn dự thảo. "
        "Nguồn trong kết quả công cụ là liên kết Markdown dạng [tên văn bản](http://...) mở được file gốc: khi trích dẫn, "
        "chép NGUYÊN VĂN các liên kết đó (cả phần trong ngoặc tròn). Không tự tạo hay sửa đường dẫn, không dùng tên file "
        "làm đường dẫn; văn bản nào không có liên kết thì ghi số hiệu và tên file dạng chữ."
    ),
)

async def _run(fn: Callable[[], T]) -> T:
    return await anyio.to_thread.run_sync(fn)


def _filters(loai_vb: Optional[List[str]], year_from: Optional[int], year_to: Optional[int]) -> Filters:
    return Filters(loai_vb=loai_vb or None, year_from=year_from, year_to=year_to)


def _render(answer: Answer) -> str:
    notes = "\n".join(f"> {n}" for n in answer.notes)
    return f"{notes}\n\n{answer.text}".strip() if notes else answer.text


MCP_LOCKED = ("Công cụ tra cứu tài liệu qua MCP đang khóa vì hệ thống đã bật phân quyền theo phòng ban "
              "(MCP chưa nhận diện người dùng). Hãy dùng trợ lý \"Hỏi đáp tài liệu Hanoi Metro\" trong LibreChat.")
MCP_UNTRUSTED = ("Công cụ tra cứu tài liệu từ chối yêu cầu: thiếu hoặc sai khóa xác thực MCP. Quản trị cần đặt header "
                 "Authorization cho máy chủ MCP này trong librechat.yaml.")
MCP_NO_USER = ("Công cụ tra cứu tài liệu không nhận được email người dùng nên không thể xác định quyền xem. Quản trị cần "
               "đặt header email người dùng ({{LIBRECHAT_USER_EMAIL}}) cho máy chủ MCP này trong librechat.yaml.")
FEATURE_DENIED = "Vai trò của bạn chưa được dùng chức năng này. Liên hệ quản trị hệ thống nếu cần."

TOOL_FEATURE = {"search_documents": "hoi_dap", "ask_documents": "hoi_dap", "read_document": "hoi_dap",
                "summarize_document": "tom_tat", "draft_report": "soan_thao", "list_documents": "liet_ke"}


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else settings.project_root / path


@functools.lru_cache(maxsize=1)
def _policy_source() -> PolicySource:
    return PolicySource(_project_path(settings.agent.access_config_dir), settings.agent.access_control)


def current_policy() -> AccessPolicy:
    """Bảng phân quyền hiện hành (tự nạp lại khi file cấu hình đổi, như gateway)."""
    return _policy_source().get()


@functools.lru_cache(maxsize=1)
def access_log() -> AccessLog:
    return AccessLog(_project_path(settings.agent.access_log))


@functools.lru_cache(maxsize=1)
def doc_links() -> Optional[DocumentLinks]:
    """Bộ ký liên kết /tai-lieu/… của gateway (cùng khóa DOC_LINK_SECRET). Không có DOC_LINK_BASE_URL thì không tạo
    liên kết: địa chỉ mặc định suy từ GATEWAY_HOST:PORT là địa chỉ nội bộ, người dùng bấm vào sẽ không mở được."""
    cfg = settings.agent
    if not cfg.doc_link_base_url:
        return None
    return document_links(runtime.blocklist, cfg.gateway_host, cfg.gateway_port)


def linker_for(principal: Optional[Principal]) -> Optional[Linker]:
    """Liên kết mở file cho người gọi, như gateway: bật phân quyền → gắn người dùng và có hạn dùng (gateway kiểm lại
    quyền lúc mở); tắt phân quyền → liên kết không gắn người dùng."""
    links = doc_links()
    if links is None:
        return None
    if principal is None:
        return links.url
    ttl = int(settings.agent.doc_link_ttl_hours * 3600)
    return lambda doc_id, name, pages: links.url(doc_id, name, pages, principal.user_key, ttl)


def _assistant(linker: Optional[Linker]) -> DocumentAssistant:
    """Bản sao nhẹ của trợ lý cho riêng lần gọi này, để khối Nguồn mang liên kết của người gọi (gateway làm y như vậy)."""
    if linker is None:
        return runtime.assistant
    assistant = copy.copy(runtime.assistant)
    assistant.linker = linker
    return assistant


COPY_SOURCES = ("Khi dùng các đoạn trên để trả lời: trích dẫn [n] theo số ở đầu đoạn và cuối câu trả lời chép NGUYÊN VĂN "
                "các dòng Nguồn tương ứng (giữ nguyên liên kết Markdown, không sửa đường dẫn).")


@dataclass(frozen=True)
class Caller:
    principal: Optional[Principal] = None     # None khi tắt phân quyền (không giới hạn)
    refusal: str = ""                          # khác rỗng: không chạy công cụ, trả câu này


def identify(headers: Optional[Mapping[str, str]]) -> Caller:
    """Người gọi từ header HTTP. Khi bật phân quyền: không có header (stdio), sai khóa hay thiếu email → từ chối."""
    cfg = settings.agent
    if not cfg.access_control:
        return Caller()
    if headers is None:
        return Caller(refusal=MCP_LOCKED)
    auth = headers.get("authorization", "")
    token = auth[7:] if auth.lower().startswith("bearer ") else ""
    if not cfg.mcp_api_key or not hmac.compare_digest(token.encode(), cfg.mcp_api_key.encode()):
        return Caller(refusal=MCP_UNTRUSTED)
    email = headers.get(cfg.access_user_header.lower(), "").strip().lower()
    if not email or "{{" in email:            # LibreChat chưa thay biến → không rõ người dùng
        return Caller(refusal=MCP_NO_USER)
    principal = current_policy().resolve(email)
    if not principal.features:
        return Caller(principal, NOT_REGISTERED)
    return Caller(principal)


def _headers(ctx: Optional[Context]) -> Optional[Mapping[str, str]]:
    try:
        return ctx.headers if ctx is not None else None
    except (LookupError, ValueError, AttributeError):     # ngoài phiên HTTP (stdio, gọi trực tiếp)
        return None


def clarify_request(scope: Optional[Filters], *texts: str) -> str:
    """Viết tắt lạ trong đầu vào công cụ → lời yêu cầu agent hỏi lại người dùng (MCP không giữ hội thoại, không đoán
    nghĩa); "" nếu không có từ lạ hoặc bộ hỏi lại đang tắt. Tra kho chỉ trong phạm vi người gọi được xem."""
    if not any(t and t.strip() for t in texts):
        return ""
    clarifier = runtime.clarifier
    if clarifier is None:
        return ""
    for text in texts:
        term = clarifier.unknown(text or "", filters=scope) if text else None
        if term:
            hints = [e.ten_chuan for e in clarifier.entity_map.suggest(term)] if clarifier.entity_map else []
            near = f" Có thể là: {'; '.join(hints)}." if hints else ""
            return (f"**Cần làm rõ:** `{term}` không có trong danh mục tên gọi, từ điển viết tắt hay kho tài liệu.{near} "
                    f"Hãy hỏi người dùng `{term}` nghĩa là gì, rồi gọi lại công cụ với tên/nghĩa đầy đủ thay cho `{term}`. "
                    "Không tự đoán nghĩa.")
    return ""


Work = Callable[[Optional[Filters], Optional[Linker]], Tuple[str, List[str]]]


async def _guard(ctx: Optional[Context], tool: str, work: Work, *texts: str) -> str:
    """Chạy công cụ trong phạm vi quyền của người gọi.
    work(filters quyền | None, liên kết mở file của người gọi | None) → (nội dung, doc_id đã trả)."""
    caller = identify(_headers(ctx))
    principal = caller.principal
    if principal is not None and not caller.refusal and TOOL_FEATURE[tool] not in principal.features:
        caller = Caller(principal, FEATURE_DENIED)
    if caller.refusal:
        if principal is not None:
            access_log().write(principal, f"mcp:{tool}", [], "tu_choi")
        return caller.refusal
    scope = Filters(access=principal.scope) if principal is not None else None
    try:
        ask = await _run(lambda: clarify_request(scope, *texts))
        if ask:
            return ask
        linker = linker_for(principal)
        text, doc_ids = await _run(lambda: work(scope, linker))
    except Exception as e:
        return user_message(e)
    if principal is not None:
        access_log().write(principal, f"mcp:{tool}", doc_ids, "ok")
    return text


def _with_access(base: Filters, scope: Optional[Filters]) -> Filters:
    return replace(base, access=scope.access) if scope is not None else base


def _answer(answer: Answer) -> Tuple[str, List[str]]:
    ids = [s.doc_id for s in answer.sources] or ([answer.document.doc_id] if answer.document else [])
    return _render(answer), list(dict.fromkeys(ids))


@server.tool(description=(
    "Tìm đoạn tài liệu nội bộ liên quan (tìm kiếm lai ngữ nghĩa + từ khóa, khớp chính xác số hiệu như 916/CV-VT&QLPT, "
    "mã thiết bị, viết tắt). Trả về các đoạn trích đánh số [n] kèm file và trang để trích dẫn."
))
async def search_documents(query: str, loai_vb: Optional[List[str]] = None, year_from: Optional[int] = None,
                           year_to: Optional[int] = None, limit: int = 8, ctx: Optional[Context] = None) -> str:
    def work(scope: Optional[Filters], linker: Optional[Linker]) -> Tuple[str, List[str]]:
        f = _with_access(_filters(loai_vb, year_from, year_to), scope)
        res = runtime.assistant.search(query, f, k=max(1, min(limit, 20)))
        if not res.evidence:
            return "Không tìm thấy đoạn tài liệu nào liên quan.", []
        parts = [
            f"[{ev.rank}] {ev.citation}\n{ev.chunk.context}\n{(ev.parent.text if ev.parent else ev.chunk.text)}"
            for ev in res.evidence
        ]
        warn = "".join(f"> Nhánh '{b}' đang lỗi; kết quả chưa đầy đủ.\n" for b in res.degraded)
        return (warn + "\n\n---\n\n".join(parts) + "\n\n---\n\n" + _search_sources(res.evidence, linker),
                list(dict.fromkeys(ev.chunk.doc_id for ev in res.evidence)))
    return await _guard(ctx, "search_documents", work, query)


def _search_sources(evidence, linker: Optional[Linker]) -> str:
    """Khối Nguồn cuối kết quả tìm: mỗi văn bản một dòng (các số [n] của nó), liên kết mở tới trang của đoạn đầu tiên."""
    ranks: dict = {}
    for ev in evidence:
        ranks.setdefault(ev.chunk.doc_id, (ev, []))[1].append(ev.rank)
    lines = []
    for ev, ns in ranks.values():
        head = f"{ev.doc.so_hieu} – " if ev.doc.so_hieu else ""
        src = Source(ns[0], f"{head}{ev.doc.source_file}", ev.chunk.doc_id, ev.chunk.chunk_id, ev.doc.source_file, ev.pages)
        lines.append(f"- {''.join(f'[{n}]' for n in ns)} {cite_text(src, linker)}, trang {ev.pages}")
    return "**Nguồn:**\n" + "\n".join(lines) + ("\n\n" + COPY_SOURCES if linker else "")


@server.tool(description="Hỏi đáp trên kho tài liệu nội bộ; trả lời bằng LLM đã cấu hình (hiện qua API, có kiểm tra danh sách chặn tài liệu mật), có trích dẫn [n] và danh sách nguồn (file, trang).")
async def ask_documents(question: str, loai_vb: Optional[List[str]] = None, year_from: Optional[int] = None,
                        year_to: Optional[int] = None, ctx: Optional[Context] = None) -> str:
    return await _guard(ctx, "ask_documents", lambda scope, linker: _answer(
        _assistant(linker).ask(question, _with_access(_filters(loai_vb, year_from, year_to), scope))), question)


@server.tool(description=(
    "Tóm tắt một văn bản. `document`: số hiệu (vd 916/CV-VT&QLPT), doc_id hoặc mô tả (vd 'biên bản kiểm đếm thiết bị DC Duy Tân'). "
    "`style`: ngan | gach_dau_dong | chi_tiet. `focus`: trọng tâm cần tóm tắt (tùy chọn)."
))
async def summarize_document(document: str, style: Literal["ngan", "gach_dau_dong", "chi_tiet"] = "chi_tiet", focus: str = "",
                             ctx: Optional[Context] = None) -> str:
    return await _guard(ctx, "summarize_document", lambda scope, linker: _answer(
        _assistant(linker).summarize(document, style, focus, scope)), document, focus)


@server.tool(description=(
    "Soạn dự thảo văn bản từ tài liệu nội bộ theo thể thức Nghị định 30. `report_type`: bao_cao | to_trinh | cong_van | tong_hop. "
    "`documents`: danh sách số hiệu/doc_id làm căn cứ (bỏ trống để tự tìm theo chủ đề). Chỗ thiếu thông tin ghi [cần bổ sung]."
))
async def draft_report(topic: str, report_type: Literal["bao_cao", "to_trinh", "cong_van", "tong_hop"] = "bao_cao",
                       documents: Optional[List[str]] = None, recipient: str = "", unit: str = "", instructions: str = "",
                       ctx: Optional[Context] = None) -> str:
    return await _guard(ctx, "draft_report", lambda scope, linker: _answer(_assistant(linker).draft_report(
        topic, report_type, documents, recipient, unit, instructions, scope)), topic, instructions)


@server.tool(description=(
    "Liệt kê ĐẦY ĐỦ văn bản theo điều kiện (không giới hạn top-k): loại văn bản (CV, QĐ, TB, BC, TTr, BB, KH...), "
    "khoảng năm, từ khóa trong số hiệu / trích yếu / tên file."
))
async def list_documents(keyword: str = "", loai_vb: Optional[List[str]] = None, year_from: Optional[int] = None,
                         year_to: Optional[int] = None, limit: int = 50, ctx: Optional[Context] = None) -> str:
    def work(scope: Optional[Filters], linker: Optional[Linker]) -> Tuple[str, List[str]]:
        f = _with_access(_filters(loai_vb, year_from, year_to), scope)
        docs, total = runtime.store.list_documents(f, keyword=keyword, limit=max(1, min(limit, 500)))
        text = format_listing(docs, total, linker)
        if docs and linker:
            text += ("\n\nCột File là liên kết mở file gốc: khi nêu văn bản cho người dùng, chép NGUYÊN VĂN liên kết đó "
                     "(không sửa đường dẫn).")
        return text, [d.doc_id for d in docs]
    return await _guard(ctx, "list_documents", work, keyword)


@server.tool(description="Đọc nguyên văn một văn bản (metadata + nội dung theo trang). `document`: số hiệu, doc_id hoặc mô tả.")
async def read_document(document: str, page_from: Optional[int] = None, page_to: Optional[int] = None,
                        ctx: Optional[Context] = None) -> str:
    def work(scope: Optional[Filters], linker: Optional[Linker]) -> Tuple[str, List[str]]:
        answer = runtime.assistant.read_document(document, page_from, page_to, scope)
        text, ids = _answer(answer)
        doc = answer.document
        if doc is not None:
            head = f"{doc.so_hieu} – " if doc.so_hieu else ""
            src = Source(1, f"{head}{doc.source_file}", doc.doc_id, "", doc.source_file, str(page_from or 1))
            text += f"\n\n**Nguồn:** {cite_text(src, linker)}"
        return text, ids
    return await _guard(ctx, "read_document", work)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hanoi Metro MCP server")
    parser.add_argument("--stdio", action="store_true", help="Chạy qua stdio thay vì streamable-http")
    parser.add_argument("--host", default=settings.agent.mcp_host)
    parser.add_argument("--port", type=int, default=settings.agent.mcp_port)
    args = parser.parse_args()
    cfg = settings.agent
    if cfg.access_control:
        if args.stdio:
            logger.warning("ACCESS_CONTROL=on qua stdio: không có header người dùng nên mọi công cụ bị khóa.")
        elif not cfg.mcp_api_key:
            logger.error("ACCESS_CONTROL=on mà chưa có MCP_API_KEY/GATEWAY_API_KEY: không xác thực được header email "
                         "người dùng nên từ chối khởi động.")
            raise SystemExit(2)
        current_policy()                                   # nạp và ghi lỗi cấu hình (nếu có) ngay khi khởi động
        logger.info(f"Phân quyền BẬT: nhận người dùng qua header '{cfg.access_user_header}' kèm khóa Bearer.")
    if args.stdio:
        server.run("stdio")
    else:
        hosts = [h.strip() for h in settings.agent.mcp_allowed_hosts.split(",") if h.strip()]
        security = TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts)
        logger.info(f"MCP server: http://{args.host}:{args.port}/mcp (Host hợp lệ: {', '.join(hosts)})")
        server.run("streamable-http", host=args.host, port=args.port, transport_security=security)


if __name__ == "__main__":
    main()
