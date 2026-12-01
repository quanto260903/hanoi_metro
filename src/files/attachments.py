"""
Hanoi Metro AI Agent - File đính kèm trong tin nhắn LibreChat.

LibreChat (chế độ "Tải lên cho nhà cung cấp" của endpoint tùy chỉnh) gửi file ngay trong `messages`, dạng phần nội dung
  {"type": "file", "file": {"filename": "...", "file_data": "data:<mime>;base64,<...>"}}
(hoặc {"type": "input_file", "filename", "file_data"} với Responses API). Gateway không giữ trạng thái nên đọc file
từ chính yêu cầu; file của lượt trước nằm trong tin nhắn cũ của lịch sử.

Chỉ nhận PDF, DOCX, XLSX; kiểm tra cả đuôi file lẫn chữ ký nhị phân, từ chối file có macro và file quá lớn.
"""

import base64
import binascii
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import List, Optional, Tuple
from xml.etree import ElementTree

from src.text.normalize import fold

PDF, DOCX, XLSX = "pdf", "docx", "xlsx"
_KINDS = {".pdf": PDF, ".docx": DOCX, ".xlsx": XLSX}
_RX_DATA_URL = re.compile(r"^data:([\w.+/-]*);base64,(.*)$", re.S)


class AttachmentError(ValueError):
    """Lỗi người dùng sửa được (sai loại file, quá lớn): nội dung lỗi được trả nguyên văn cho người dùng."""


@dataclass
class Attachment:
    name: str
    kind: str              # pdf | docx | xlsx
    data: bytes = field(repr=False)

    @property
    def md5(self) -> str:
        """Cùng cách tính doc_id của kho: file mật đã biết nằm trong danh sách chặn theo md5."""
        return hashlib.md5(self.data).hexdigest()

    @property
    def file_id(self) -> str:
        return hashlib.sha256(self.data).hexdigest()[:16]


@dataclass
class Message:
    role: str
    text: str
    files: List[Attachment] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)   # file không nhận (sai loại, quá lớn): báo khi là tin nhắn hiện tại


def _safe_name(name: str) -> str:
    base = PurePath(str(name or "").replace("\\", "/")).name
    base = re.sub(r"[^\w.\- ()]+", "_", base).strip(" .")
    return base[:120] or "tep"


def _kind(name: str, data: bytes) -> str:
    """Loại file theo đuôi, xác nhận bằng chữ ký nhị phân (PDF: %PDF; DOCX/XLSX: gói zip đúng cấu trúc Office)."""
    ext = PurePath(name.lower()).suffix
    if ext in (".xlsm", ".xltm", ".docm"):
        raise AttachmentError(f"File {name} có macro: không nhận. Lưu lại thành .xlsx/.docx rồi gửi lại.")
    kind = _KINDS.get(ext)
    if kind is None:
        raise AttachmentError(f"Không nhận file {name}: chỉ nhận PDF, DOCX hoặc XLSX.")
    if kind == PDF:
        if not data.startswith(b"%PDF"):
            raise AttachmentError(f"File {name} không phải PDF hợp lệ.")
        return kind
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = set(z.namelist())
            if any(n.lower().endswith("vbaproject.bin") for n in names):
                raise AttachmentError(f"File {name} có macro: không nhận.")
            if (kind == DOCX and "word/document.xml" not in names) or (kind == XLSX and "xl/workbook.xml" not in names):
                raise AttachmentError(f"File {name} không đúng định dạng {kind.upper()}.")
            # chống "bom zip": tổng dung lượng giải nén quá lớn so với file
            if sum(i.file_size for i in z.infolist()) > 200 * 1024 * 1024:
                raise AttachmentError(f"File {name} quá lớn khi giải nén.")
    except zipfile.BadZipFile:
        raise AttachmentError(f"File {name} không đúng định dạng {kind.upper()}.")
    return kind


def decode_part(part: dict, max_bytes: int) -> Optional[Attachment]:
    """Một phần nội dung kiểu file → Attachment; phần khác (chữ, ảnh) → None."""
    ptype = part.get("type")
    if ptype == "file" and isinstance(part.get("file"), dict):
        name, raw = part["file"].get("filename", ""), part["file"].get("file_data", "")
    elif ptype == "input_file":
        name, raw = part.get("filename", ""), part.get("file_data", "")
    else:
        return None
    name = _safe_name(name)
    m = _RX_DATA_URL.match(raw or "")
    payload = m.group(2) if m else (raw or "")
    if len(payload) * 3 // 4 > max_bytes:
        raise AttachmentError(f"File {name} vượt giới hạn {max_bytes // (1024 * 1024)} MB.")
    try:
        data = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError):
        raise AttachmentError(f"Không đọc được nội dung file {name}.")
    if not data:
        raise AttachmentError(f"File {name} rỗng.")
    if len(data) > max_bytes:
        raise AttachmentError(f"File {name} vượt giới hạn {max_bytes // (1024 * 1024)} MB.")
    return Attachment(name, _kind(name, data), data)


def parse_messages(messages: List[dict], max_bytes: int) -> List[Message]:
    out: List[Message] = []
    for m in messages:
        if m.get("role") not in ("user", "assistant"):
            continue
        content = m.get("content")
        if isinstance(content, str):
            out.append(Message(m["role"], content.strip()))
            continue
        texts, files, errors = [], [], []
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif m["role"] == "user":
                try:
                    att = decode_part(part, max_bytes)
                except AttachmentError as e:
                    errors.append(str(e))
                    continue
                if att is not None:
                    files.append(att)
        out.append(Message(m["role"], "\n".join(texts).strip(), files, errors))
    return out


def latest_files(messages: List[Message]) -> List[Attachment]:
    """File của tin nhắn người dùng gần nhất có đính kèm (lượt trả lời "đồng ý" không gửi lại file)."""
    for m in reversed(messages):
        if m.role == "user" and m.files:
            return m.files
    return []


# ---------------------------------------------------------------------- đọc chữ
def read_pages(att: Attachment) -> List[str]:
    """Chữ theo trang (PDF) hoặc một "trang" cho cả văn bản (DOCX). PDF scan không có lớp chữ → danh sách rỗng."""
    if att.kind == PDF:
        import fitz  # pymupdf
        with fitz.open(stream=att.data, filetype="pdf") as doc:
            return [page.get_text("text") for page in doc]
    if att.kind == DOCX:
        return [_docx_text(att.data)]
    raise AttachmentError(f"File {att.name} không phải văn bản (PDF/DOCX).")


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_text(data: bytes) -> str:
    """Đoạn văn và ô bảng của word/document.xml, mỗi đoạn một dòng (không cần python-docx)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))
    lines = []
    for p in root.iter(f"{_W}p"):
        text = "".join(t.text or "" for t in p.iter(f"{_W}t"))
        if text.strip():
            lines.append(text.strip())
    return "\n".join(lines)


# Dấu chỉ độ mật đóng trên văn bản (Luật Bảo vệ bí mật nhà nước): một dòng riêng, chữ in hoa.
_RX_SECRET = re.compile(r"^\s*(TUYỆT MẬT|TỐI MẬT|MẬT)\s*$", re.M)
_USER_SECRET_TAGS = ("#mat", "(mat)", "[mat]", "tai lieu mat", "van ban mat")


def secret_reason(att: Attachment, text: str, user_text: str, blocked_md5: Optional[callable] = None) -> str:
    """Lý do coi file là mật ("" = không thấy dấu hiệu): người gửi đánh dấu, dấu độ mật trong chữ, hoặc nằm trong danh sách chặn."""
    if any(tag in fold(user_text) for tag in _USER_SECRET_TAGS):
        return "người gửi đánh dấu tài liệu mật"
    m = _RX_SECRET.search(text[:4000])
    if m:
        return f"văn bản có dấu chỉ độ mật “{m.group(1)}”"
    if blocked_md5 is not None and blocked_md5(att.md5):
        return "file nằm trong danh sách tài liệu mật"
    return ""


def describe(files: List[Attachment]) -> str:
    return ", ".join(f"`{f.name}`" for f in files)


def split_kinds(files: List[Attachment]) -> Tuple[List[Attachment], List[Attachment]]:
    """(văn bản PDF/DOCX, bảng XLSX)."""
    return [f for f in files if f.kind in (PDF, DOCX)], [f for f in files if f.kind == XLSX]
