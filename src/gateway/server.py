"""
Hanoi Metro AI Agent - One-pass Chat Gateway.
API tương thích OpenAI (/v1/models, /v1/chat/completions) để LibreChat khai báo như một "mô hình".
Mỗi tin nhắn: tìm kiếm 2 nhánh → gọi LLM ĐÚNG MỘT LẦN → phát trực tiếp câu trả lời + nguồn.
So với Agent + công cụ MCP (mô hình quyết định gọi công cụ, công cụ lại gọi LLM, mô hình chép lại kết quả)
cách này bớt một lượt LLM và không còn khâu mô hình viết lại kết quả.

Mô hình cung cấp:
  hanoi-metro-hoi-dap    hỏi đáp có trích dẫn (hiểu câu hỏi nối tiếp); lệnh nhanh: /tomtat, /baocao, /lietke
  hanoi-metro-tom-tat    tin nhắn là số hiệu / mô tả văn bản cần tóm tắt
  hanoi-metro-soan-thao  tin nhắn là chủ đề; tự nhận loại (báo cáo, tờ trình, công văn, tổng hợp) và số hiệu căn cứ

Chạy: python -m src.gateway.server   (GATEWAY_HOST:GATEWAY_PORT, mặc định 127.0.0.1:8766)
"""

import argparse
import copy
import hmac
import threading
import json
import logging
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, FrozenSet, Iterator, List, Optional, Tuple, Union
from urllib.parse import urlencode

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route

from src.access.policy import AccessPolicy, PolicySource, Principal
from src.access.registration import CHO_DUYET, COMMANDS, Registrations, handle_command, status_text
from src.agent.assistant import DocumentAssistant, Plan
from src.agent.draft import build_docx, file_name
from src.agent.loop import strip_artifacts
from src.agent.errors import user_message
from src.agent.intent import (SOAN_THAO, TOM_TAT, TRA_CUU, detect, draft_topic, file_request, is_revision,
                              needs_agent, needs_web)
from src.agent.revise import parse_draft
from src.agent.prompts import OUT_OF_SCOPE_REPLY
from src.agent.relations import REFERS_BACK
from src.config import settings
from src.files.attachments import PDF, Message, parse_messages, read_pages, secret_reason, split_kinds
from src.files.scan import ScanReader, ScanRefused, scan_pages, vlm_factory
from src.files.excel_flow import ExcelFlow
from src.files.review import ReviewFlow
from src.files.uploads import FileLinks, UploadStore, media_type as file_media_type
from src.gateway.documents import RAW_PARAM, VIEWER_CSP, DocumentLinks, media_type, parse_path_map, viewer_page, viewer_title
from src.gateway.summary import CANCELLED, MARKERS as SUMMARY_MARKERS, summary_plan, summary_reply
from src.map.clarify import MARKER as CLARIFY_MARKER, Clarifier
from src.store.base import Filters, access_allows
from src.text.codes import extract_codes
from src.text.normalize import fold

logger = logging.getLogger("hanoi_metro.gateway")

MODELS = {
    "hanoi-metro-hoi-dap": "Hỏi đáp tài liệu nội bộ (có trích dẫn)",
    "hanoi-metro-tom-tat": "Tóm tắt một văn bản",
    "hanoi-metro-soan-thao": "Soạn dự thảo báo cáo / tờ trình / công văn",
}

HELP = """**Trợ lý tài liệu Hanoi Metro** – cách dùng:
- Đặt câu hỏi bình thường, ví dụ: *Thiết bị nào tại DC Duy Tân bị hỏng?*
- Hoặc nhờ trực tiếp: *Tóm tắt công văn 916/CV-VT&QLPT*, *Soạn tờ trình xin kinh phí khảo sát AFC* (không cần gõ lệnh)
- `/tomtat <số hiệu hoặc mô tả văn bản>` – tóm tắt (thêm *ngắn* hoặc *gạch đầu dòng* để đổi kiểu)
- `/baocao <chủ đề>` – soạn dự thảo; ghi *tờ trình*, *công văn*, *tổng hợp* để đổi loại; ghi số hiệu để dùng làm căn cứ
- `/lietke <điều kiện>` – liệt kê đầy đủ, ví dụ: */lietke quyết định năm 2024 về bảo hiểm*
- `/web <câu hỏi>` – tra cả kho nội bộ lẫn văn bản pháp luật chính thức trên web, ví dụ: */web gói thầu bảo trì thang máy
  cần làm theo quy định đấu thầu nào*
- `/phongban` – xem / khai báo đơn vị công tác (`/phongban KHDA Nguyễn Văn A`); trưởng phòng: `/choduyet`, `/duyet <email>`"""

GREETING_REPLY = ("Xin chào! Mình là trợ lý tra cứu tài liệu nội bộ Hanoi Metro. Bạn cứ hỏi về công văn, quyết định, "
                  "biên bản, nhiệm vụ được giao… ví dụ: *Nhiệm vụ được giao cho Phòng Kế hoạch – Dự án tháng 10/2026?* "
                  "Gõ `/help` để xem các lệnh.")
THANKS_REPLY = "Rất vui được hỗ trợ bạn. Cần tra cứu thêm gì bạn cứ hỏi nhé."
ASK_WHICH_DOCUMENT = ("Bạn muốn tóm tắt văn bản nào? Hãy ghi số hiệu (ví dụ *Tóm tắt công văn 916/CV-VT&QLPT*) "
                      "hoặc mô tả văn bản (ví dụ *Tóm tắt quyết định về định mức điện năng năm 2025*).")

# Tin nhắn xã giao: CẢ tin nhắn (đã bỏ dấu, bỏ dấu câu) phải khớp – "chào bạn, cho hỏi quyết định 10/QĐ…" vẫn đi tìm.
_ADDRESS = r"(?: (?:ban|em|anh|chi|tro ly|bot|ad|admin|moi nguoi|nhe|nha|nhieu|rat nhieu|a|ha))*"
_SMALL_TALK = (
    (re.compile(rf"^(?:xin )?(?:chao|hello|helo|hi|hey|alo|good (?:morning|afternoon|evening)){_ADDRESS}$"), "chao"),
    (re.compile(rf"^(?:cam on|thanks?|thank you|tks|ok|oke|okay|vang|da|duoc roi|tot qua|tuyet|hay qua|bye|tam biet)"
                rf"{_ADDRESS}$"), "cam_on"),
    (re.compile(r"^(?:ban|em|tro ly|bot)? ?(?:la ai|ten gi|lam duoc gi|giup duoc gi|co the lam gi|biet lam gi|"
                r"dung the nao|su dung the nao)$"), "gioi_thieu"),
)


def small_talk(text: str) -> Optional[str]:
    """Câu chào / cảm ơn / hỏi trợ lý là ai → câu trả lời cố định; không tìm kiếm, không gọi LLM (tìm vector luôn trả
    vài đoạn "gần nhất" dù không liên quan, và không cần gửi nội dung nội bộ ra LLM để chào lại).
    Chỉ nhóm câu hữu hạn này dùng quy tắc; câu hỏi ngoài phạm vi kho (thời tiết, kiến thức chung…) đủ kiểu nói nên do bộ
    định tuyến theo nghĩa xử lý (src/retrieval/scope.py, gọi trong DocumentAssistant.plan_ask)."""
    key = " ".join(re.sub(r"[^\w\s]", " ", fold(text)).split())
    if not key or len(key.split()) > 8:
        return None
    for rx, kind in _SMALL_TALK:
        if rx.match(key):
            return {"chao": GREETING_REPLY, "cam_on": THANKS_REPLY, "gioi_thieu": HELP}[kind]
    return None


# câu trả lời cố định (không phải nội dung tra cứu): lượt hỏi nhận câu này không phải "câu hỏi trước" để ghép
_FIXED_REPLIES = (GREETING_REPLY, THANKS_REPLY, HELP, OUT_OF_SCOPE_REPLY, ASK_WHICH_DOCUMENT, CANCELLED, *SUMMARY_MARKERS)


@dataclass
class Turn:
    role: str
    text: str


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # [{type: text, text: ...}, {type: image_url...}]
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def parse_turns(messages: List[dict]) -> List[Turn]:
    # bản xem trước file (khối artifact HTML) trong câu trả lời cũ: không phải nội dung hội thoại, bỏ trước khi dùng làm lịch sử
    return [Turn(m.get("role", ""), strip_artifacts(_text_of(m.get("content"))).strip()) for m in messages
            if m.get("role") in ("user", "assistant")]


def _real_turns(turns: List[Turn]) -> List[Turn]:
    """Bỏ các cặp xã giao / ngoài phạm vi (câu người dùng và câu đáp cố định ngay sau nó): "hello" hay "thời tiết hôm nay"
    không phải câu hỏi trước để ghép, lời chào lại (có câu ví dụ) không phải lịch sử cho LLM. Gateway không giữ trạng
    thái nên nhận ra lượt ngoài lề qua câu đáp cố định trong lịch sử, không phải mã hóa lại câu hỏi cũ."""
    kept: List[Turn] = []
    for i, t in enumerate(turns):
        reply = turns[i + 1] if t.role == "user" and i + 1 < len(turns) and turns[i + 1].role == "assistant" else None
        fixed = small_talk(t.text) is not None or (reply is not None and reply.text.startswith(_FIXED_REPLIES))
        if t.role == "user" and fixed:
            continue
        if t.role == "assistant" and t.text.startswith(_FIXED_REPLIES):
            continue
        kept.append(t)
    return kept


_SOURCES_MARK = "**Nguồn:**"
_RX_SOURCE_LINE = re.compile(r"^- \[(\d+)\] (.+)$", re.M)
_RX_LINKED_DOC = re.compile(r"/tai-lieu/([^/\s)]+)/")


def _last_answer(turns: List[Turn]) -> str:
    """Câu trả lời ngay trước câu hỏi hiện tại (bỏ lượt xã giao); "" nếu không có."""
    previous = _real_turns(turns[:-1])
    return previous[-1].text if previous and previous[-1].role == "assistant" else ""


def prior_documents(turns: List[Turn]) -> List[str]:
    """doc_id các văn bản câu trả lời trước đã trích, đọc từ liên kết trong khối Nguồn (không có liên kết → rỗng)."""
    _, mark, block = _last_answer(turns).partition(_SOURCES_MARK)
    return list(dict.fromkeys(_RX_LINKED_DOC.findall(block))) if mark else []


def _sources_text(block: str, max_chars: int = 700) -> str:
    """Khối Nguồn → một dòng "nguồn 1: <tên>, trang 3; …", bỏ liên kết (có chữ ký, dài)."""
    items = [f"nguồn {n}: " + re.sub(r"\[((?:\\.|[^\]\\])*)\]\([^)\s]*\)", r"\1", text).replace("\\", "").strip()
             for n, text in _RX_SOURCE_LINE.findall(block)]
    return "; ".join(items)[:max_chars]


def history_text(turns: List[Turn], max_chars: int = 2300) -> str:
    """Hai lượt gần nhất trước câu hỏi hiện tại (bỏ lượt xã giao) để LLM hiểu câu hỏi nối tiếp. Câu trả lời gần nhất giữ tên
    và số trang của nguồn ("ở trang bao nhiêu?"); [n] viết thành "(nguồn n)" để LLM không chép số trích dẫn cũ sang câu mới."""
    recent = (_real_turns(turns[:-1]) + turns[-1:])[-5:-1]
    lines = []
    for i, t in enumerate(recent):
        body, _, block = t.text.partition(_SOURCES_MARK)
        if t.role == "user":
            lines.append(f"Người dùng: {body.strip()[:600]}")
            continue
        lines.append("Trợ lý: " + re.sub(r"\[(\d+)\]", r"(nguồn \1)", body.strip())[:600])
        sources = _sources_text(block) if i == len(recent) - 1 else ""
        if sources:
            lines.append(f"Nguồn của câu trả lời trên: {sources}")
    return "\n".join(lines)[-max_chars:]


def search_query_for(turns: List[Turn]) -> str:
    """Câu hỏi ngắn kiểu "còn thiết bị nào khác?", hoặc câu có đại từ chỉ văn bản trước ("nó", "quyết định đó"…) dù dài,
    được ghép với câu hỏi trước để tìm đúng tài liệu. Câu tự nêu số hiệu thì không ghép."""
    current = turns[-1].text
    previous = [t.text for t in _real_turns(turns[:-1]) if t.role == "user"]
    refers_back = len(current.split()) < 8 or bool(REFERS_BACK.search(current))
    if previous and refers_back and not extract_codes(current):
        return f"{previous[-1]} {current}"
    return current


def summary_args(text: str) -> Tuple[str, str]:
    f = fold(text)
    style = "ngan" if re.search(r"\bngan\b", f) else ("gach_dau_dong" if "gach dau dong" in f else "chi_tiet")
    ref = re.sub(r"(?i)\b(tóm tắt|ngắn gọn|ngắn|gạch đầu dòng|chi tiết|văn bản|giúp tôi|hãy)\b", " ", text)
    return " ".join(ref.split()) or text, style


_SUMMARY_FILLER = re.compile(r"(?i)\b(cho tôi|cho mình|giúp|giùm|hộ|lại|nội dung|của|với|nhé|nha|đi|ý chính|điểm chính|"
                             r"các|những|vài ý|bản tóm tắt|giúp tôi)\b")


def summary_ref(rest: str, turns: List[Turn]) -> str:
    """Văn bản cần tóm tắt khi người dùng nói tự nhiên. "Tóm tắt giúp tôi", "tóm tắt văn bản đó" không nêu văn bản → văn
    bản của lượt trước: số hiệu đầu tiên trong câu trả lời trước, không có thì câu hỏi trước. "" = phải hỏi người dùng."""
    ref, _ = summary_args(rest) if rest else ("", "")
    own = " ".join(_SUMMARY_FILLER.sub(" ", REFERS_BACK.sub(" ", ref)).strip(" ,.:;?!").split())
    if extract_codes(own) or len(own.split()) >= 2:
        return own
    previous = _real_turns(turns[:-1])
    for t in reversed(previous):
        if t.role == "assistant":
            codes = extract_codes(t.text)
            if codes:
                return codes[0]
            break
    asked = [t.text for t in previous if t.role == "user"]
    return asked[-1] if asked else ""


def report_args(text: str) -> Tuple[str, str, List[str]]:
    """Chủ đề (đã bỏ lời nhờ, động từ soạn, loại văn bản ở đầu câu), loại văn bản và số hiệu dùng làm căn cứ."""
    f = fold(text)
    if "to trinh" in f:
        kind = "to_trinh"
    elif "cong van" in f:
        kind = "cong_van"
    elif "tong hop" in f:
        kind = "tong_hop"
    else:
        kind = "bao_cao"
    refs = [c for c in extract_codes(text) if "/" in c]
    return draft_topic(text), kind, refs


FEATURE_OF_MODEL = {"hanoi-metro-hoi-dap": "hoi_dap", "hanoi-metro-tom-tat": "tom_tat", "hanoi-metro-soan-thao": "soan_thao"}
FEATURE_NAMES = {"hoi_dap": "Hỏi đáp", "tom_tat": "Tóm tắt văn bản", "soan_thao": "Soạn thảo văn bản", "liet_ke": "Liệt kê văn bản"}


def build_plan(assistant: DocumentAssistant, model: str, turns: List[Turn], filters: Optional[Filters] = None,
               features: Optional[FrozenSet[str]] = None, clarifier: Optional[Clarifier] = None, user: str = "") -> Plan:
    """features=None: không giới hạn chức năng (tắt phân quyền); filters mang phạm vi xem của người dùng.
    clarifier: hỏi lại viết tắt lạ trước MỌI chức năng (hỏi đáp, /lietke, tóm tắt, soạn thảo); None = làm ngay như trước.
    Hỏi lại chạy trước khi tách lệnh: sau khi người dùng trả lời, câu gốc (kể cả "/tomtat …") được dựng lại với nghĩa đã chọn
    làm lượt cuối, rồi mới tách lệnh như bình thường. Lệnh bắt đầu bằng "/" không bị coi là viết tắt."""
    feature = FEATURE_OF_MODEL.get(model, "hoi_dap")
    if features is not None and feature not in features:
        return Plan(direct=_denied(feature))
    asked_back = (len(turns) > 1 and turns[-2].role == "assistant"
                  and turns[-2].text.startswith((CLARIFY_MARKER, *SUMMARY_MARKERS)))
    # "ok" đáp câu hỏi lại / tin xác nhận tóm tắt thì để bước đó xử lý, không phải lời cảm ơn
    reply = None if asked_back else small_talk(turns[-1].text)
    if reply is not None:
        return Plan(direct=reply)
    notes: List[str] = []
    if clarifier is not None:
        clarified = clarifier.handle([(t.role, t.text) for t in turns], user=user, filters=filters)
        if clarified.ask:                   # câu hỏi lại phải đứng đầu tin nhắn: lượt sau nhận ra nó qua MARKER
            return Plan(direct=_with_notes(clarified.ask, clarified.notes))
        turns = [Turn(r, x) for r, x in clarified.turns]
        notes = clarified.notes
    return _attach_notes(_dispatch(assistant, model, feature, turns, filters, features, user), notes)


def _dispatch(assistant: DocumentAssistant, model: str, feature: str, turns: List[Turn], filters: Optional[Filters],
              features: Optional[FrozenSet[str]], user: str = "") -> Plan:
    text = turns[-1].text
    # trả lời tin chọn văn bản / xác nhận tóm tắt văn bản dài ở lượt trước (src/gateway/summary.py)
    if len(turns) > 1 and turns[-2].role == "assistant" and (features is None or "tom_tat" in features):
        answered = summary_reply(assistant, turns[-2].text, text, filters)
        if answered is not None:
            return answered
    revised = _revision(assistant, model, turns, filters, features)
    if revised is not None:
        return revised
    command = re.match(r"^/(\w+)\s*(.*)$", text, re.S)
    if command:
        name, rest = command.group(1).lower(), command.group(2).strip()
        if name in ("tomtat", "tt"):
            model, text, feature = "hanoi-metro-tom-tat", rest, "tom_tat"
        elif name in ("baocao", "soanthao", "bc"):
            model, text, feature = "hanoi-metro-soan-thao", rest, "soan_thao"
        elif name in ("web", "agent"):
            if not rest:
                return Plan(direct=HELP)
            if model == "hanoi-metro-hoi-dap" and assistant.agent_ready:
                return _agent(assistant, turns[:-1] + [Turn("user", rest)], filters, user)
            text = rest                         # agent đang tắt: trả lời từ kho nội bộ như câu hỏi thường
        elif name in ("lietke", "lk"):
            if features is not None and "liet_ke" not in features:
                return Plan(direct=_denied("liet_ke"))
            # bỏ viết tắt trong ngoặc do bước hỏi lại thêm ("Xí nghiệp 2A (XNVH2A)"): liệt kê lọc theo MỌI từ khóa,
            # mà văn bản không chứa đúng chữ viết tắt người dùng đã gõ
            rest = re.sub(r"\s*\((?=[^()\s]*[A-ZĐ0-9])[^()\s]{2,15}\)", "", rest)
            return Plan(direct=assistant.list_documents(rest or "tất cả", filters).text)
        else:
            return Plan(direct=HELP)
    if not text or fold(text) in ("help", "tro giup", "huong dan", "?"):
        return Plan(direct=HELP)
    if features is not None and feature not in features:
        return Plan(direct=_denied(feature))
    if model == "hanoi-metro-tom-tat":
        ref, style = summary_args(text)
        return summary_plan(assistant, ref, style, filters)
    if model == "hanoi-metro-soan-thao":
        topic, kind, refs = report_args(text)
        return assistant.plan_report(topic, kind, doc_refs=refs or None, filters=filters)
    if _wants_file(assistant, model, text):
        return _agent(assistant, turns, filters, user)
    if _forced_web(assistant, model, text):
        # nút "Web Search" đang bật: mọi câu hỏi đáp (trừ nhờ tóm tắt một văn bản trong kho) vào agent, agent buộc tìm web
        # và tự quyết có tìm thêm kho hay không. Lệnh nhanh, trả lời tin chọn văn bản, sửa tiếp dự thảo đã xử lý ở trên.
        return _agent(assistant, turns, filters, user)
    if assistant.cfg.intent_router:
        routed = _routed(assistant, turns, filters, features)
        if routed is not None:
            return routed
    wide = _wide(assistant, model)
    if model == "hanoi-metro-hoi-dap" and assistant.agent_ready and (needs_web(text) if wide else needs_agent(text)):
        return _agent(assistant, turns, filters, user)
    plan = assistant.plan_ask(text, filters, history=history_text(turns), search_query=search_query_for(turns),
                              prior_docs=prior_documents(turns))
    if wide and plan.direct and (plan.direct == OUT_OF_SCOPE_REPLY or plan.direct.startswith("Không tìm thấy tài liệu nội bộ")):
        # AGENT_ROUTE=wide: câu ngoài phạm vi KHO (hoặc kho không có gì) chưa chắc ngoài phạm vi công việc (kiến thức
        # chuyên môn, kỹ năng…): để agent tự xét – nó tra web, hoặc tự đáp câu từ chối với câu giải trí / riêng tư
        return assistant.plan_agent(text, filters, history=history_text(turns), user=user)
    return plan


def _wants_file(assistant: DocumentAssistant, model: str, text: str) -> bool:
    """Câu nhờ tạo file Word / Excel / PDF ("làm file Excel so sánh…", "xuất câu trả lời trên ra PDF") → agent có công cụ
    tao_file (src/files/xuat_file.py). Câu soạn tờ trình / công văn chỉ xin Word vẫn đi chức năng soạn thảo (bản Word theo
    thể thức NĐ30 có sẵn); không có kho file tạm (file_sink) thì không đổi luồng."""
    formats = file_request(text)
    if formats is None or model != "hanoi-metro-hoi-dap" or not assistant.agent_ready:
        return False
    if getattr(assistant, "file_sink", None) is None:
        return False
    return not (formats <= {"docx"} and detect(text).kind == SOAN_THAO)


def _forced_web(assistant: DocumentAssistant, model: str, text: str) -> bool:
    if not getattr(assistant, "force_web", False) or model != "hanoi-metro-hoi-dap" or not assistant.agent_ready:
        return False
    return not (assistant.cfg.intent_router and detect(text).kind == TOM_TAT)


def _wide(assistant: DocumentAssistant, model: str) -> bool:
    return (model == "hanoi-metro-hoi-dap" and assistant.agent_ready and assistant.web is not None
            and getattr(assistant.cfg, "agent_route", "rules") == "wide")


def _revision(assistant: DocumentAssistant, model: str, turns: List[Turn], filters: Optional[Filters],
              features: Optional[FrozenSet[str]]) -> Optional[Plan]:
    """Lượt trước là bản dự thảo và câu hiện tại nhờ sửa ("thêm phần kinh phí", "rút gọn mục 2") → sửa tiếp bản đó
    (src/agent/revise.py); None = không phải yêu cầu sửa. Câu hỏi sau bản dự thảo ("kinh phí năm 2025 là bao nhiêu") vẫn
    đi tra cứu."""
    if not assistant.cfg.intent_router or model == "hanoi-metro-tom-tat" or len(turns) < 2 or turns[-2].role != "assistant":
        return None
    if not is_revision(turns[-1].text):
        return None
    draft = parse_draft(turns[-2].text, assistant.cfg.organization)
    if draft is None or not draft.body:
        return None
    if features is not None and "soan_thao" not in features:
        return Plan(direct=_denied("soan_thao"))
    return assistant.plan_revise(draft, turns[-1].text, filters)


def _routed(assistant: DocumentAssistant, turns: List[Turn], filters: Optional[Filters],
            features: Optional[FrozenSet[str]]) -> Optional[Plan]:
    """Model hỏi đáp: câu yêu cầu tóm tắt / soạn thảo (src/agent/intent.py) đi thẳng vào chức năng đó như /tomtat, /baocao;
    None = câu tra cứu. Văn bản được tóm tắt và tài liệu dùng để soạn vẫn lọc theo phạm vi xem của người hỏi (filters)."""
    text = turns[-1].text
    intent = detect(text)
    if intent.kind == TRA_CUU:
        return None
    if features is not None and intent.kind not in features:
        return Plan(direct=_denied(intent.kind))
    # "viết cho tôi bài thơ" cũng mở đầu bằng động từ soạn: câu ngoài phạm vi kho vẫn bị từ chối như ở luồng tra cứu
    if assistant.scope is not None and not extract_codes(text) and not assistant.scope.inside(text):
        return Plan(direct=OUT_OF_SCOPE_REPLY)
    if intent.kind == TOM_TAT:
        ref = summary_ref(intent.rest, turns)
        if not ref:
            return Plan(direct=ASK_WHICH_DOCUMENT)
        return summary_plan(assistant, ref, summary_args(text)[1], filters)
    topic, kind, refs = report_args(text)
    return assistant.plan_report(topic, kind, doc_refs=refs or None, filters=filters)


def _agent(assistant: DocumentAssistant, turns: List[Turn], filters: Optional[Filters], user: str) -> Plan:
    """Câu so sánh với văn bản pháp luật bên ngoài → vòng lặp agent (src/agent/loop.py). Câu ngoài phạm vi kho vẫn bị từ
    chối trước, không gọi LLM; công cụ nội bộ luôn mang filters của người hỏi."""
    text = turns[-1].text
    wide = getattr(assistant.cfg, "agent_route", "rules") == "wide" and assistant.web is not None
    forced = getattr(assistant, "force_web", False)
    if not (wide or forced) and assistant.scope is not None and not extract_codes(text) and not assistant.scope.inside(text):
        return Plan(direct=OUT_OF_SCOPE_REPLY)
    history = history_text(turns)
    if file_request(text) is not None:
        history += previous_answer(turns)
    return assistant.plan_agent(text, filters, history=history, user=user)


PREVIOUS_ANSWER_CHARS = 30000
TIM_WEB_HEADER = "x-tim-web"        # LibreChat librechat.test.yaml: X-Tim-Web: '{{LIBRECHAT_BODY_TIMWEB}}'


def previous_answer(turns: List[Turn], max_chars: int = PREVIOUS_ANSWER_CHARS) -> str:
    """Câu nhờ tạo file: câu trả lời gần nhất ĐẦY ĐỦ (lịch sử thường chỉ giữ 600 ký tự), để "xuất câu trả lời trên ra
    Word" có đủ nội dung. Trích dẫn [n] viết thành (nguồn n) như history_text, kèm danh sách nguồn của câu đó."""
    prev = next((t for t in reversed(_real_turns(turns[:-1])) if t.role == "assistant"), None)
    if prev is None or not prev.text.strip():
        return ""
    text = re.sub(r"^(?:>[^\n]*\n)+\s*", "", prev.text.strip())        # dòng tiến độ của agent ("> Tìm trên web: …")
    text = re.sub(r"\[(W?\d+)\]", r"(nguồn \1)", text)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[…phần sau bị cắt]"
    return f"\n\nCÂU TRẢ LỜI TRƯỚC (đầy đủ, kèm nguồn – dùng khi người dùng muốn xuất nó ra file):\n{text}"


def _attach_notes(plan: Plan, notes: List[str]) -> Plan:
    if not notes:
        return plan
    if plan.system or plan.runner is not None:
        plan.notes[:0] = notes
    else:                                   # trả thẳng (không tìm thấy, liệt kê) không in ghi chú: gắn vào nội dung
        plan.direct = _with_notes(plan.direct, notes)
    return plan


def _with_notes(text: str, notes: List[str]) -> str:
    return text + "".join(f"\n\n> {n}" for n in notes)


def _denied(feature: str) -> str:
    return (f"Tài khoản của bạn chưa được cấp quyền dùng chức năng **{FEATURE_NAMES.get(feature, feature)}**. "
            "Liên hệ quản trị hệ thống nếu cần.")


def _shape(message: dict) -> str:
    """Cấu trúc một tin nhắn để chẩn đoán (loại phần nội dung, độ dài), KHÔNG ghi nội dung."""
    content = message.get("content")
    if isinstance(content, str):
        return f"{message.get('role')}: chữ {len(content)} ký tự"
    parts = []
    for p in content if isinstance(content, list) else []:
        if not isinstance(p, dict):
            continue
        t = p.get("type", "?")
        if t == "text":
            parts.append(f"text({len(p.get('text', ''))})")
        elif t == "file" and isinstance(p.get("file"), dict):
            parts.append(f"file({len(p['file'].get('file_data', ''))} b64)")
        else:
            parts.append(t)
    return f"{message.get('role')}: [{', '.join(parts)}]"


@dataclass
class FileFeatures:
    """File đính kèm (src/files): phân tích văn bản PDF/DOCX gửi lên, chuẩn hóa Excel theo mẫu."""
    store: UploadStore
    links: Optional[FileLinks] = None
    synonyms: Optional[Path] = None
    max_bytes: int = 20 * 1024 * 1024
    review_sections: int = 8
    is_blocked: Optional[Callable[[str], bool]] = None    # md5 → file nằm trong danh sách tài liệu mật
    scan: Optional[ScanReader] = None                       # đọc trang scan (src/files/scan.py); None = không đọc


Reply = Callable[[List[str]], Iterator[str]]             # nhận danh sách doc_id đã dùng (bổ sung dần, để ghi nhật ký)


def with_word_file(plan: Plan, ff: Optional[FileFeatures], user: str) -> Plan:
    """Bản soạn thảo: sau khi LLM viết xong, ghi bản Word theo thể thức Nghị định 30 (src/agent/draft.py) vào kho file tạm
    của người hỏi và nối liên kết tải về (ký theo người dùng, có hạn). Không bật file (UPLOAD_DIR / khóa ký) → giữ nguyên."""
    if plan.draft is None or not plan.system or ff is None or ff.links is None:
        return plan
    form, base = plan.draft, plan.tail

    def tail(body: str, cited) -> str:
        out = base(body, cited) if base else ""
        name = file_name(form)
        fid = ff.store.put(user, name, build_docx(form, body))
        return f"{out}\n\n**Tải bản Word (thể thức Nghị định 30):** [{name}]({ff.links.url(fid, name, user)})"

    plan.tail = tail
    return plan


def _text(text: str) -> Reply:
    return lambda used: iter([text])


def file_reply(ff: FileFeatures, assistant: DocumentAssistant, msgs: List[Message], user: str,
               filters: Optional[Filters], features: Optional[FrozenSet[str]]) -> Optional[Reply]:
    """Trả lời cho tin nhắn có file đính kèm, hoặc lượt trả lời bảng ghép cột Excel; None = xử lý như câu hỏi thường."""
    last = msgs[-1] if msgs and msgs[-1].role == "user" else None
    if last is None:
        return None
    if not last.files:
        if last.errors:
            return _text("\n".join(last.errors))
        prev = next((m for m in reversed(msgs[:-1]) if m.role == "assistant"), None)
        if prev is None or not ExcelFlow.pending(prev.text):
            return None
        history = [f for m in msgs[:-1] if m.role == "user" for f in m.files]
        text = _excel(ff, assistant, last.text).handle(user, prev.text, last.text, history)
        return _text(text) if text is not None else None
    if features is not None and "hoi_dap" not in features:
        return _text(_denied("hoi_dap"))
    warn = "".join(f"> {e}\n\n" for e in last.errors)
    docs, sheets = split_kinds(last.files)
    if sheets:
        return _text(warn + _excel(ff, assistant, last.text, sheets).start(user, sheets, last.text))
    att = docs[0]
    if len(docs) > 1:
        warn += f"> Mỗi lần chỉ phân tích một văn bản; đang dùng `{att.name}`.\n\n"
    pages = read_pages(att)
    scans = scan_pages(pages) if att.kind == PDF else []
    flow = ReviewFlow(assistant, max_sections=ff.review_sections)
    external = getattr(assistant.llm, "external", False)

    def run(used: List[str]) -> Iterator[str]:
        if warn:
            yield warn
        if scans and ff.scan is not None and ff.scan.enabled:
            yield f"> `{att.name}` có {len(scans)}/{len(pages)} trang là bản scan, đang nhận dạng chữ…\n\n"
            try:
                for i, t in ff.scan.read(att, scans, last.text, ff.is_blocked).items():
                    pages[i] = t
            except ScanRefused as e:
                yield str(e)
                return
            if ff.scan.mode == "rapidocr":
                yield "> Bản scan được đọc bằng OCR trên máy: chữ có thể mất dấu, kết quả phân tích kém chính xác hơn.\n\n"
        text = "\n".join(pages).strip()
        if len(text) < 200:
            yield (f"Không đọc được chữ trong `{att.name}` (bản scan chưa có lớp chữ và chức năng đọc bản scan đang tắt). "
                   "Hãy gửi bản PDF có chữ hoặc file Word.")
            return
        reason = secret_reason(att, text, last.text, ff.is_blocked)
        if reason and external:
            yield (f"Không phân tích `{att.name}`: {reason}, nên nội dung không được gửi tới dịch vụ AI bên ngoài. "
                   "Cần dùng LLM nội bộ để phân tích tài liệu mật.")
            return
        yield from flow.stream(att, text, last.text, filters, used)
    return run


def _excel(ff: FileFeatures, assistant: DocumentAssistant, user_text: str, files=()) -> ExcelFlow:
    """Tầng 4 (AI đề xuất ghép cột) gửi tên cột và vài giá trị mẫu tới LLM: qua bộ chặn như mọi nội dung khác,
    và tắt hẳn khi người gửi đánh dấu tài liệu mật mà LLM ở bên ngoài."""
    md5s = [f.md5 for f in files]
    secret = any(secret_reason(f, "", user_text) for f in files)

    def complete(system: str, user: str) -> str:
        assistant._check_outbound(md5s)
        return assistant.llm.complete(system, user, temperature=0)

    use_llm = not (secret and getattr(assistant.llm, "external", False))
    return ExcelFlow(ff.store, ff.links, ff.synonyms, complete if use_llm else None)


NOT_REGISTERED = ("Tài khoản của bạn chưa được cấp quyền tra cứu kho tài liệu nội bộ. "
                  "Liên hệ quản trị hệ thống để được thêm vào danh sách người dùng.")


class AccessLog:
    """Nhật ký truy cập dạng JSON Lines: thời điểm, người dùng, chức năng, văn bản được trả (không ghi câu hỏi)."""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()

    def write(self, principal: Principal, model: str, doc_ids: List[str], outcome: str,
              usage: Optional[dict] = None) -> None:
        """usage: chi phí lượt agent (số lượt gọi LLM, token vào/ra, số lần gọi công cụ, giây) – chỉ con số."""
        if self.path is None:
            return
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "email": principal.email, "phong": principal.phong,
               "vai_tro": principal.vai_tro, "model": model, "outcome": outcome, "doc_ids": doc_ids}
        if usage:
            rec["usage"] = dict(usage)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as e:
            logger.error(f"Không ghi được nhật ký truy cập: {e}")


def _chunk(cid: str, model: str, content: Optional[str] = None, finish: Optional[str] = None) -> str:
    delta = {"role": "assistant", "content": content} if content is not None else {}
    payload = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(assistant_factory, api_key: str, links: Optional[DocumentLinks] = None,
               policy: Union[AccessPolicy, PolicySource, None] = None, access_log: Optional[AccessLog] = None,
               user_header: str = "x-user-email", link_ttl_hours: float = 24,
               registrations: Optional[Registrations] = None, clarifier: Optional[Clarifier] = None,
               files: Optional[FileFeatures] = None) -> Starlette:
    """policy: bảng phân quyền cố định, hoặc PolicySource (tự nạp lại khi file cấu hình đổi, vd sau khi duyệt khai báo).
    registrations: bật lệnh /phongban, /choduyet, /duyet, /tuchoi và hướng dẫn khai báo cho người dùng mới.
    clarifier: hỏi lại viết tắt lạ thay vì đoán (src.map.clarify)."""
    source = policy if isinstance(policy, PolicySource) else None
    fixed = policy if isinstance(policy, AccessPolicy) else AccessPolicy(enabled=False)
    current_policy = source.get if source else (lambda: fixed)
    access_log = access_log or AccessLog(None)

    def email_of(request: Request) -> str:
        email = request.headers.get(user_header, "").strip().lower()
        return "" if "{{" in email else email   # LibreChat chưa thay biến (cấu hình sai) → coi như không rõ người dùng

    def account_reply(pol: AccessPolicy, email: str, principal: Principal, text: str) -> Optional[Tuple[str, str]]:
        """Trả (nội dung, kết quả ghi nhật ký) khi tin nhắn là lệnh tài khoản hoặc người dùng chưa được duyệt."""
        command = re.match(r"^/(\w+)\s*(.*)$", text, re.S)
        if registrations is not None and command and command.group(1).lower() in COMMANDS:
            res = handle_command(command.group(1).lower(), command.group(2).strip(), email, pol, registrations)
            return res.text, res.outcome
        if not pol.enabled or email in pol.users:
            return None
        if registrations is None or not email:
            return (NOT_REGISTERED, "tu_choi") if not principal.features else None
        req = registrations.get(email)
        if req is None or req["trang_thai"] != CHO_DUYET:
            return status_text(pol, req, email), "chua_khai_bao"
        if not principal.features:                 # đang chờ duyệt, cấu hình không cho xem tài liệu chung
            return status_text(pol, req, email), "cho_duyet"
        return None

    def can_open(user: str, doc_id: str) -> bool:
        principal = current_policy().by_key(user)
        if principal is None or not principal.features:
            return False
        store = assistant_factory().store
        return access_allows(principal.scope, doc_id, store.access_labels([doc_id]).get(doc_id, []))
    def authorized(request: Request) -> bool:
        if not api_key:
            return True
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else ""
        return hmac.compare_digest(token.encode(), api_key.encode())

    async def models(request: Request):
        if not authorized(request):
            return JSONResponse({"error": {"message": "Unauthorized"}}, status_code=401)
        return JSONResponse({"object": "list", "data": [
            {"id": m, "object": "model", "owned_by": "hanoi-metro", "description": d} for m, d in MODELS.items()
        ]})

    async def chat(request: Request):
        if not authorized(request):
            return JSONResponse({"error": {"message": "Unauthorized"}}, status_code=401)
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": {"message": "Body phải là JSON UTF-8 hợp lệ"}}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": {"message": "Body phải là object JSON"}}, status_code=400)
        model = body.get("model") if body.get("model") in MODELS else "hanoi-metro-hoi-dap"
        raw_messages = [m for m in body.get("messages") or [] if isinstance(m, dict)]
        logger.info(f"Yêu cầu {body.get('model')}: tin nhắn cuối = {_shape(raw_messages[-1]) if raw_messages else '-'}")
        msgs = parse_messages(raw_messages, files.max_bytes) if files is not None else []
        turns = [Turn(m.role, strip_artifacts(m.text).strip()) for m in msgs] if files is not None else parse_turns(raw_messages)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        if not turns or turns[-1].role != "user":
            turns.append(Turn("user", ""))

        pol = current_policy()
        email = email_of(request)
        principal = pol.resolve(email)

        def generate() -> Iterator[str]:
            reply = account_reply(pol, email, principal, turns[-1].text)
            if reply is not None:                   # tra bảng, không gọi LLM
                access_log.write(principal, model, [], reply[1])
                yield reply[0]
                return
            assistant = assistant_factory()
            if not pol.enabled:
                filters, features = None, None
            else:
                filters, features = Filters(access=principal.scope), principal.features
                # bản sao nhẹ cho riêng yêu cầu này: liên kết mở file gắn với người hỏi
                assistant = copy.copy(assistant)
                if links is not None:
                    ttl = int(link_ttl_hours * 3600)
                    assistant.linker = lambda doc_id, name, pages: links.url(doc_id, name, pages, principal.user_key, ttl)
            if files is not None and files.links is not None:
                # công cụ tao_file của agent: file lưu vào kho tạm CỦA NGƯỜI HỎI, liên kết ký theo người đó
                assistant = assistant if pol.enabled else copy.copy(assistant)
                key = principal.user_key
                assistant.file_sink = lambda name, data: files.links.url(files.store.put(key, name, data), name, key)
            if request.headers.get(TIM_WEB_HEADER, "").strip() == "1" and assistant.web is not None:
                # nút "Web Search" của khung chat LibreChat (bản test): buộc tìm web cho câu hỏi này (_dispatch, AgentRun)
                assistant = copy.copy(assistant)       # bản sao nhẹ: không sửa đối tượng dùng chung
                assistant.force_web = True
                logger.info("Nút Web Search bật (X-Tim-Web): buộc tìm web cho câu hỏi này")
            try:
                reply = file_reply(files, assistant, msgs, principal.user_key, filters, features) if files else None
                if reply is not None:
                    used: List[str] = []
                    yield from reply(used)
                    if pol.enabled:
                        access_log.write(principal, model, used, "tep")
                    return
                plan = with_word_file(build_plan(assistant, model, turns, filters, features, clarifier, email),
                                      files, principal.user_key)
                if plan.runner is not None:         # agent: văn bản được dùng chỉ biết sau khi chạy xong
                    try:
                        yield from assistant.run_stream(plan)
                    finally:
                        if pol.enabled:
                            access_log.write(principal, model, plan.doc_ids, "agent", plan.usage)
                    return
                if pol.enabled:
                    access_log.write(principal, model, plan.doc_ids, "ok")
                yield from assistant.run_stream(plan)
            except Exception as e:  # lỗi giữa chừng: báo bằng lời, không lộ chi tiết kỹ thuật
                yield "\n\n" + user_message(e)

        if body.get("stream"):
            async def events():
                async for piece in iterate_in_threadpool(generate()):
                    if piece:
                        yield _chunk(cid, model, piece)
                yield _chunk(cid, model, finish="stop")
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(), media_type="text/event-stream")

        text = await run_in_threadpool(lambda: "".join(generate()))
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })

    async def document(request: Request):
        """Mở file gốc từ liên kết trong danh sách nguồn (trình duyệt tự nhảy tới trang nhờ #page=N)."""
        if links is None:
            return PlainTextResponse("Chức năng mở tài liệu gốc đang tắt.", status_code=404)
        doc_id = request.path_params["doc_id"].lower()
        q = request.query_params
        status, path, name = await run_in_threadpool(
            links.resolve, assistant_factory().store, doc_id, q.get("k", ""), q.get("u", ""), q.get("e", ""),
            can_open if current_policy().enabled else None)
        if status == 403:
            return PlainTextResponse("Liên kết không hợp lệ hoặc tài liệu không được phép mở.", status_code=403)
        if status != 200 or path is None:
            return PlainTextResponse("Không tìm thấy file gốc của tài liệu này trên máy chủ.", status_code=404)
        kind = media_type(path)
        if q.get(RAW_PARAM) or kind != "application/pdf":
            return FileResponse(path, media_type=kind, filename=name, content_disposition_type="inline",
                                headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
                                         "Referrer-Policy": "no-referrer"})
        # PDF: trang xem có tên tab đúng (Title trong nhiều file PDF lỗi bảng mã TCVN3), nhúng file gốc qua ?raw=1.
        # Liên kết tương đối giữ nguyên chữ ký; mỗi lần tải file gốc vẫn kiểm lại chữ ký, hạn dùng và quyền như trên.
        doc = await run_in_threadpool(lambda: assistant_factory().store.get_documents([doc_id]).get(doc_id))
        raw = "?" + urlencode([*((k, v) for k, v in q.multi_items() if k != RAW_PARAM), (RAW_PARAM, "1")])
        nonce = secrets.token_urlsafe(16)
        page = viewer_page(viewer_title(doc.so_hieu if doc else "", name), raw, nonce)
        return HTMLResponse(page, headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
                                           "Referrer-Policy": "no-referrer",
                                           "Content-Security-Policy": VIEWER_CSP.format(nonce=nonce)})

    async def result_file(request: Request):
        """Tải file kết quả (Excel đã chuẩn hóa): liên kết ký theo người dùng, có hạn dùng."""
        if files is None or files.links is None:
            return PlainTextResponse("Chức năng tải file kết quả đang tắt.", status_code=404)
        q = request.query_params
        status, path, name = files.links.resolve(request.path_params["fid"], q.get("u", ""), q.get("e", ""), q.get("k", ""))
        if status == 403:
            return PlainTextResponse("Liên kết không hợp lệ hoặc đã hết hạn.", status_code=403)
        if status != 200 or path is None:
            return PlainTextResponse("File đã hết hạn lưu tạm.", status_code=404)
        headers = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
        ext = Path(name).suffix.lower()
        inline = q.get("xem") == "1" and ext in (".pdf", ".png", ".html")
        if ext == ".html":
            # bản xem trước do code dựng (src/files/xuat_file.preview_page): vẫn khóa chặt – không script, không tải gì ngoài
            headers["Content-Security-Policy"] = ("default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
                                                  "base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
                                                  "sandbox allow-popups allow-popups-to-escape-sandbox")
        return FileResponse(path, media_type=file_media_type(name), filename=name, headers=headers,
                            content_disposition_type="inline" if inline else "attachment")

    return Starlette(routes=[
        Route("/v1/models", models, methods=["GET"]),
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route("/tai-lieu/{doc_id}/{name}", document, methods=["GET"]),
        Route("/tep/{fid}/{name}", result_file, methods=["GET"]),
    ])


def file_features(blocklist, host: str, port: int) -> Optional[FileFeatures]:
    cfg = settings.agent
    if not cfg.files_enabled:
        return None
    root = lambda p: Path(p) if Path(p).is_absolute() else settings.project_root / p
    store = UploadStore(root(cfg.upload_dir), cfg.upload_ttl_hours)
    removed = store.cleanup()
    if removed:
        logger.info(f"Đã xóa {removed} file tạm quá hạn trong {store.root}")
    base = cfg.doc_link_base_url or f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    links = FileLinks(cfg.doc_link_secret, base, store, cfg.upload_ttl_hours) if cfg.doc_link_secret else None
    scan = ScanReader(cfg.upload_ocr, cfg.upload_ocr_max_pages, vlm_factory)
    return FileFeatures(store, links, root(cfg.excel_columns_path), cfg.upload_max_mb * 1024 * 1024,
                        cfg.review_max_sections, blocklist.is_blocked, scan)


def warm_up(engine, scope=None) -> None:
    """Một lượt tìm khởi động: nạp mô hình nhúng (Ollama bge-m3, ~5 s lần đầu) và chỉ mục trước khi nhận câu hỏi,
    để người hỏi đầu tiên không phải chờ. Bộ định tuyến phạm vi mã hóa sẵn câu mẫu (~10–15 s khi chưa có cache).
    Lỗi ở đây không chặn khởi động (nhánh lỗi được báo khi tìm thật)."""
    started = time.perf_counter()
    try:
        engine.search("khởi động hệ thống", Filters(), k=1)
        if scope is not None:
            scope.judge("khởi động hệ thống")
        logger.info(f"Đã nạp sẵn mô hình tìm kiếm ({(time.perf_counter() - started) * 1000:.0f} ms).")
    except Exception as e:
        logger.warning(f"Lượt tìm khởi động lỗi ({type(e).__name__}); câu hỏi đầu tiên có thể chậm.")


def document_links(blocklist, host: str, port: int) -> Optional[DocumentLinks]:
    cfg = settings.agent
    roots = [Path(r) if Path(r).is_absolute() else settings.project_root / r for r in cfg.doc_roots.split(";") if r.strip()]
    base = cfg.doc_link_base_url or f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    path_map = [(old, new if Path(new).is_absolute() else settings.project_root / new)
                for old, new in parse_path_map(cfg.doc_path_map)]
    return DocumentLinks.create(cfg.doc_link_secret, base, roots, blocklist.is_blocked, path_map)


def main() -> None:
    from src.runtime import build_runtime
    parser = argparse.ArgumentParser(description="Hanoi Metro one-pass chat gateway")
    parser.add_argument("--host", default=settings.agent.gateway_host)
    parser.add_argument("--port", type=int, default=settings.agent.gateway_port)
    args = parser.parse_args()
    if not settings.agent.gateway_api_key:
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            # mở ra mạng mà không có khóa = ai trong mạng cũng gọi được và tự khai email người khác qua header
            logger.error(f"GATEWAY_API_KEY trống mà gateway mở ra mạng ({args.host}): từ chối khởi động. "
                         "Đặt GATEWAY_API_KEY trong .env, hoặc chạy với GATEWAY_HOST=127.0.0.1 khi thử trên máy.")
            raise SystemExit(2)
        logger.warning("GATEWAY_API_KEY trống: dịch vụ không kiểm tra khóa (chỉ chấp nhận vì đang chạy trên máy). "
                       "Đặt GATEWAY_API_KEY trong .env.")
    if not settings.agent.access_control and args.host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("ACCESS_CONTROL=off trong khi gateway mở ra mạng: mọi người dùng xem toàn bộ kho.")
    rt = build_runtime()
    assistant = rt.assistant  # nạp sẵn mô hình, kết nối Qdrant trước khi nhận yêu cầu
    warm_up(rt.engine, rt.scope)
    if not rt.blocklist.configured and getattr(assistant.llm, "external", False):
        logger.error(f"Danh sách chặn tài liệu mật chưa cấu hình ({rt.blocklist.problem}): mọi câu hỏi cần gọi LLM "
                     "bên ngoài sẽ bị từ chối cho tới khi đặt BLOCKLIST_DIR đúng.")
    cfg = settings.agent
    policy_dir = Path(cfg.access_config_dir)
    policy_dir = policy_dir if policy_dir.is_absolute() else settings.project_root / policy_dir
    policy = PolicySource(policy_dir, cfg.access_control)
    policy.get()                                             # nạp và ghi lỗi cấu hình (nếu có) ngay khi khởi động
    reg_path = Path(cfg.access_registrations)
    registrations = Registrations(reg_path if reg_path.is_absolute() else settings.project_root / reg_path,
                                  policy_dir / "nguoi_dung.csv")
    log_path = Path(cfg.access_log)
    access_log = AccessLog(log_path if log_path.is_absolute() else settings.project_root / log_path)
    if not cfg.access_control:
        logger.info("Phân quyền theo phòng ban đang TẮT (ACCESS_CONTROL=off): mọi người dùng xem toàn bộ kho.")
    links = document_links(rt.blocklist, args.host, args.port)
    if links:
        assistant.linker = links.url
        logger.info(f"Mở tài liệu gốc từ trích dẫn: {links.base_url}/tai-lieu/… (thư mục: {', '.join(map(str, links.roots))})")
    else:
        logger.warning("Không có DOC_LINK_SECRET/GATEWAY_API_KEY: trích dẫn hiển thị dạng chữ, không mở được file gốc.")
    files = file_features(rt.blocklist, args.host, args.port)
    if files:
        logger.info(f"Nhận file đính kèm (PDF/DOCX/XLSX ≤ {cfg.upload_max_mb} MB), lưu tạm ở {files.store.root}")
    uvicorn.run(create_app(lambda: rt.assistant, settings.agent.gateway_api_key, links, policy, access_log,
                           cfg.access_user_header.lower(), cfg.doc_link_ttl_hours, registrations, rt.clarifier, files),
                host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
