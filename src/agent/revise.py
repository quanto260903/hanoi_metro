"""
Sửa tiếp bản dự thảo ở lượt sau ("thêm phần kinh phí", "rút gọn mục 2", "bỏ đoạn cuối"): gateway không giữ trạng thái nên
bản dự thảo được đọc lại từ tin nhắn trước trong lịch sử LibreChat gửi lên.

Bản dự thảo trong khung chat có dạng cố định (DocumentAssistant.plan_report): phần đầu thể thức (bảng quốc hiệu, tên loại,
trích yếu, Kính gửi) + phần nội dung LLM viết (đề mục ##) + phần cuối (bảng Nơi nhận / chữ ký, dòng DRAFT_NOTE) + danh mục
"Tài liệu tham khảo", "Văn bản mẫu", liên kết bản Word, ghi chú. parse_draft tách các phần đó; chỉ phần nội dung được gửi lại
cho LLM sửa, phần thể thức và danh mục nguồn cũ giữ nguyên, nên trích dẫn [n] cũ vẫn đúng.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional

from src.agent.draft import DRAFT_NOTE, DraftForm

_REFS = "**Tài liệu tham khảo (nội bộ):**"
ADDED_TITLE = "Tài liệu bổ sung (nội bộ)"
_ADDED = f"**{ADDED_TITLE}:**"
_EXAMPLES = "**Văn bản mẫu tham khảo bố cục:**"
_HEAD_LINE = re.compile(r"^(?:\||<p align|Kính gửi:|# )")
_DOC_LINK = re.compile(r"/tai-lieu/([0-9a-f]{32})/")
_NAMES = {"TỜ TRÌNH": ("to_trinh", "TTr"), "BÁO CÁO": ("bao_cao", "BC")}


@dataclass
class ParsedDraft:
    head: str
    body: str
    foot: str
    refs: str                       # khối "Tài liệu tham khảo" cũ (giữ nguyên), "" nếu không có
    added: str                      # khối "Tài liệu bổ sung" của các lần sửa trước (nguồn mới được nối vào đây)
    examples: str                   # khối "Văn bản mẫu tham khảo bố cục" cũ
    form: DraftForm
    doc_ids: List[str] = field(default_factory=list)     # văn bản nguồn cũ (từ liên kết mở tài liệu), cho bộ chặn tài liệu mật

    @property
    def last_citation(self) -> int:
        return max((int(n) for n in re.findall(r"\[(\d+)\]", "\n".join((self.body, self.refs, self.added)))), default=0)


def is_draft(text: str) -> bool:
    return DRAFT_NOTE in text


def _block(text: str, title: str) -> str:
    start = text.find(title)
    if start < 0:
        return ""
    rest = text[start:]
    end = re.search(r"\n\s*\n(?!- )", rest)
    return rest[:end.start()] if end else rest.rstrip()


def _form(head: str, organization: str) -> DraftForm:
    if head.startswith("# "):
        topic = re.search(r"^\*\*(.+?)\*\*\s*$", head, re.M)
        return DraftForm("tong_hop", head.splitlines()[0][2:].strip(), "", topic.group(1) if topic else "")
    org_unit = re.search(r"^\|\s*(.*?)<br>\*\*(.+?)\*\*", head, re.M)
    org = org_unit.group(1).strip() if org_unit else organization
    unit = org_unit.group(2).strip() if org_unit else ""
    unit = "" if unit.startswith("[") else unit
    recipient = re.search(r"^Kính gửi:\s*(.+)$", head, re.M)
    to = recipient.group(1).strip() if recipient and not recipient.group(1).startswith("[") else ""
    titled = re.search(r"<b>([^<]+)</b><br><b>([^<]+)</b>", head)
    if titled and titled.group(1) in _NAMES:
        kind, code = _NAMES[titled.group(1)]
        return DraftForm(kind, titled.group(1), code, titled.group(2), to, unit, org)
    subject = re.search(r"<br>V/v (.+?) \|", head)
    return DraftForm("cong_van", "", "CV", subject.group(1).strip() if subject else "", to, unit, org)


def parse_draft(text: str, organization: str = "") -> Optional[ParsedDraft]:
    """Tách bản dự thảo (tin nhắn trước của trợ lý); None nếu tin đó không phải bản dự thảo."""
    if not is_draft(text):
        return None
    lines = text.splitlines(keepends=True)
    head_end, pos = 0, 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        prev = lines[i - 1].strip() if i else ""
        if _HEAD_LINE.match(stripped) or not stripped or (prev.startswith("# ") and stripped.startswith("**")):
            pos += len(line)
            if stripped:
                head_end = pos
            continue
        break
    head = text[:head_end].rstrip("\n") + "\n\n"
    table = text.find("| **Nơi nhận:**", head_end)
    note = text.find(DRAFT_NOTE, head_end)
    foot_start = table if table >= 0 else note
    body = text[head_end:foot_start].strip()
    foot = "\n\n\n" + text[foot_start:note + len(DRAFT_NOTE)].strip() if foot_start >= 0 else f"\n\n{DRAFT_NOTE}"
    refs, added = _block(text, _REFS), _block(text, _ADDED)
    return ParsedDraft(head, body, foot, refs, added, _block(text, _EXAMPLES), _form(head, organization),
                       list(dict.fromkeys(_DOC_LINK.findall(refs + added))))
