"""
Tóm tắt qua gateway: chọn đúng văn bản và báo trước chi phí, trước khi gọi LLM.

- Yêu cầu chỉ có mô tả (không số hiệu, không doc_id) mà nhiều văn bản khớp → liệt kê tối đa SUMMARY_PICK_CANDIDATES văn bản
  để người dùng chọn, thay vì tự chọn văn bản khớp nhất (đo 10/12: "quyết định về định mức tiêu hao điện năng" ra quyết
  định 194 trang của UBND, tóm tắt mất 16 phần).
- Văn bản cần nhiều lượt LLM hơn SUMMARY_CONFIRM_CALLS → hỏi xác nhận, nói rõ số trang và số lượt gọi.

Gateway không giữ trạng thái: tin hỏi lại mở đầu bằng marker và mang dòng "Mã xử lý: `tomtat s=<kiểu> d=<doc_id,...>`"; lượt
sau đọc lại dòng đó. doc_id trong lịch sử KHÔNG được tin: lịch sử do client gửi, nên văn bản luôn được tra lại theo phạm vi
xem của người hỏi (resolve_document với filters).
"""

import re
from typing import List, Optional

from src.agent.assistant import DocumentAssistant, Plan
from src.indexing.models import DocRecord
from src.store.base import Filters
from src.text.codes import extract_codes
from src.text.normalize import fold

PICK_MARKER = "**Chọn văn bản cần tóm tắt:**"
CONFIRM_MARKER = "**Văn bản dài:**"
MARKERS = (PICK_MARKER, CONFIRM_MARKER)
CANCELLED = "Đã hủy yêu cầu tóm tắt."

_CODE = re.compile(r"Mã xử lý: `tomtat s=(\w+) d=([0-9a-f]{32}(?:,[0-9a-f]{32})*)`")
_ORDINALS = {"mot": 1, "nhat": 1, "dau tien": 1, "hai": 2, "nhi": 2, "ba": 3, "bon": 4, "tu": 4, "nam": 5}
_CHOICE = re.compile(r"^(?:(?:chon|lay|tom tat|van ban|so|cai|muc|ban)\s+)*(?:thu\s+)?(\d+|dau tien|" +
                     "|".join(k for k in _ORDINALS if k != "dau tien") + r")(?:\s+(?:nhe|nha|a|di|giup toi))?$")
_YES = re.compile(r"^(?:dong y|ok|oke|okay|co|duoc|yes|tiep tuc|vang|u|uh|chac chan|tom tat|lam)\b")
_NO = re.compile(r"^(?:khong|thoi|huy|bo qua|no|dung)\b")


def names_document(ref: str) -> bool:
    """Yêu cầu đã chỉ đích danh văn bản (doc_id hoặc số hiệu) – không cần hỏi chọn."""
    return bool(re.fullmatch(r"\s*[0-9a-fA-F]{32}\s*", ref) or extract_codes(ref) or extract_codes(ref.upper()))


def summary_plan(assistant: DocumentAssistant, ref: str, style: str, filters: Optional[Filters],
                 confirmed: bool = False) -> Plan:
    cfg = assistant.cfg
    if cfg.summary_pick_candidates > 1 and not names_document(ref):
        docs = assistant.summary_candidates(ref, filters, cfg.summary_pick_candidates)
        if len(docs) > 1:
            return Plan(direct=_pick_text(docs, style))
        if docs:
            ref = docs[0].doc_id
    doc, notes = assistant.resolve_document(ref, filters)
    if not confirmed and cfg.summary_confirm_calls > 0:
        calls = assistant.summary_calls(doc.doc_id)
        if calls > cfg.summary_confirm_calls:
            return Plan(direct=_confirm_text(doc, calls, style, notes))
    plan = assistant.plan_summarize(doc.doc_id, style=style, filters=filters)
    plan.notes[:0] = notes
    return plan


def summary_reply(assistant: DocumentAssistant, previous: str, reply: str, filters: Optional[Filters]) -> Optional[Plan]:
    """Câu trả lời cho tin chọn văn bản / xác nhận ở lượt trước; None = không phải câu trả lời đó (đi luồng thường)."""
    if not previous.startswith(MARKERS):
        return None
    code = _CODE.search(previous)
    if code is None:
        return None
    style, ids = code.group(1), code.group(2).split(",")
    key = " ".join(re.sub(r"[^\w\s]", " ", fold(reply)).split())
    if previous.startswith(PICK_MARKER):
        n = _choice(key)
        if n is None or not 1 <= n <= len(ids):
            return None
        return summary_plan(assistant, ids[n - 1], style, filters)
    if _NO.match(key):
        return Plan(direct=CANCELLED)
    if _YES.match(key) and "khong" not in key.split():
        return summary_plan(assistant, ids[0], style, filters, confirmed=True)
    return None


def _choice(key: str) -> Optional[int]:
    m = _CHOICE.match(key)
    if m is None:
        return None
    word = m.group(1)
    return int(word) if word.isdigit() else _ORDINALS[word]


def _name(doc: DocRecord) -> str:
    head = f"{doc.loai_vb} {doc.so_hieu}".strip() or doc.source_file
    about = (doc.trich_yeu or doc.title or "").strip()
    if len(about) > 160:
        about = about[:157].rstrip() + "…"
    return f"**{head}**" + (f" – {about}" if about and about != head else "")


def _facts(doc: DocRecord) -> str:
    parts = ["/".join(reversed(doc.ngay_ban_hanh.split("-"))) if doc.ngay_ban_hanh else "", f"{doc.total_pages} trang"]
    if doc.pending_pages:
        parts.append(f"còn {doc.pending_pages} trang scan chưa đọc")
    return ", ".join(p for p in parts if p)


def _code_line(style: str, docs: List[DocRecord]) -> str:
    return f"Mã xử lý: `tomtat s={style} d={','.join(d.doc_id for d in docs)}`"


def _pick_text(docs: List[DocRecord], style: str) -> str:
    rows = [f"{i}. {_name(d)} ({_facts(d)})" for i, d in enumerate(docs, start=1)]
    return "\n".join([
        f"{PICK_MARKER} có {len(docs)} văn bản khớp với mô tả. Trả lời số thứ tự (ví dụ *1*), "
        "hoặc ghi số hiệu văn bản cần tóm tắt.", "", *rows, "", _code_line(style, docs)])


def _confirm_text(doc: DocRecord, calls: int, style: str, notes: List[str]) -> str:
    lines = [f"{CONFIRM_MARKER} {_name(doc)} ({_facts(doc)}). Tóm tắt cả văn bản cần khoảng {calls} lượt gọi mô hình "
             "AI, lâu và tốn chi phí hơn một câu hỏi thường. Trả lời *đồng ý* để tóm tắt, hoặc *không* để hủy."]
    lines += [f"> {n}" for n in notes]
    return "\n\n".join(lines + [_code_line(style, [doc])])
