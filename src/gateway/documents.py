"""
Hanoi Metro AI Agent - Mở tài liệu gốc từ trích dẫn.
Mỗi nguồn [n] trong câu trả lời là một liên kết tới file PDF gốc, nhảy thẳng tới trang được trích (#page=N).

An toàn:
- Liên kết mang chữ ký HMAC theo doc_id: chỉ văn bản mà dịch vụ đã trích dẫn mới mở được, không đoán/dò được
  doc_id khác. Chữ ký không hết hạn để liên kết trong lịch sử hội thoại vẫn dùng được.
- Kiểm tra danh sách chặn (tài liệu mật) ngay lúc mở, kể cả khi văn bản bị đánh dấu mật sau khi đã được trích.
- Chỉ phục vụ file nằm trong các thư mục gốc cho phép (DOC_ROOTS); đường dẫn lấy từ chỉ mục, không lấy từ URL.
- Khi bật phân quyền: liên kết gắn với người dùng (định danh băm, không chứa email) và có hạn dùng; lúc mở kiểm tra
  LẠI quyền hiện tại của người đó, nên thu hồi quyền có hiệu lực ngay cả với liên kết cũ.
"""

import hashlib
import hmac
import html
import mimetypes
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple, Union
from urllib.parse import quote

from src.store.base import DocumentStore

_RX_DOC_ID = re.compile(r"^[0-9a-f]{32}$")
_RX_FIRST_PAGE = re.compile(r"\d+")


def first_page(pages: str) -> int:
    m = _RX_FIRST_PAGE.search(pages or "")
    return max(1, int(m.group(0))) if m else 1


@dataclass
class DocumentLinks:
    secret: bytes
    base_url: str
    roots: Sequence[Path]
    is_blocked: Callable[[str], bool]
    path_map: Sequence[Tuple[str, Path]] = ()
    # tên file quá dài cho máy chủ Linux (giới hạn 255 byte, chữ Việt có dấu tốn 2–3 byte mỗi ký tự) được chép với tên
    # rút gọn; bảng RENAME_FILE trong thư mục đích ghi "tên_rút_gọn<TAB>tên_gốc" (đường dẫn tương đối, chuẩn NFC)
    renames: Dict[str, Path] = field(default_factory=dict)

    @classmethod
    def create(cls, secret: str, base_url: str, roots: Sequence[Union[str, Path]],
               is_blocked: Callable[[str], bool],
               path_map: Sequence[Tuple[str, Union[str, Path]]] = ()) -> Optional["DocumentLinks"]:
        """Không có khóa bí mật thì không tạo liên kết (trích dẫn giữ dạng chữ như trước).
        path_map: [(tiền tố cũ, thư mục mới)] khi chỉ mục dựng ở máy khác (vd. Windows "D:/40GB" → máy chủ Linux)."""
        if not secret:
            return None
        key = hmac.new(secret.encode(), b"hanoi-metro/doc-links/v1", hashlib.sha256).digest()
        mapping = [(_norm(old).rstrip("/"), Path(new).resolve()) for old, new in path_map if str(old).strip()]
        resolved = [Path(r).resolve() for r in roots if str(r).strip()]
        return cls(key, base_url.rstrip("/"), resolved, is_blocked, sorted(mapping, key=lambda m: -len(m[0])),
                   load_renames(list(dict.fromkeys([new for _, new in mapping] + resolved))))

    def local_path(self, source_path: str) -> Path:
        """Đường dẫn trong chỉ mục → file trên máy này (áp tiền tố dài nhất khớp; so không phân biệt hoa thường)."""
        src = _norm(source_path)
        for old, new in self.path_map:
            if src.lower() == old.lower() or src.lower().startswith(old.lower() + "/"):
                path = (new / src[len(old):].lstrip("/")).resolve()
                return self.renames.get(_nfc(path), path)       # tra bảng trước: stat tên quá dài báo lỗi trên Linux
        return Path(source_path).resolve()

    def sign(self, doc_id: str, user: str = "", expires: int = 0) -> str:
        msg = doc_id if not user else f"{doc_id}|{user}|{expires}"
        return hmac.new(self.secret, msg.encode(), hashlib.sha256).hexdigest()[:32]

    def url(self, doc_id: str, source_file: str, pages: str, user: str = "", ttl_seconds: int = 0) -> str:
        name = quote(Path(source_file).name or "tai-lieu", safe="")
        if not user:
            return f"{self.base_url}/tai-lieu/{doc_id}/{name}?k={self.sign(doc_id)}#page={first_page(pages)}"
        expires = int(time.time()) + ttl_seconds if ttl_seconds > 0 else 0
        return (f"{self.base_url}/tai-lieu/{doc_id}/{name}?u={user}&e={expires}&k={self.sign(doc_id, user, expires)}"
                f"#page={first_page(pages)}")

    def _allowed(self, path: Path) -> bool:
        return any(path == root or root in path.parents for root in self.roots)

    def resolve(self, store: DocumentStore, doc_id: str, signature: str, user: str = "", expires: str = "",
                can_open: Optional[Callable[[str, str], bool]] = None) -> Tuple[int, Optional[Path], str]:
        """
        → (mã HTTP, đường dẫn file, tên hiển thị). Lỗi trả mã 403/404, không nói lý do chi tiết ra ngoài.
        can_open(user, doc_id): khi bật phân quyền, bắt buộc liên kết gắn người dùng và người đó còn quyền xem.
        """
        if not _RX_DOC_ID.match(doc_id or ""):
            return 403, None, ""
        try:
            exp = int(expires or 0)
        except ValueError:
            return 403, None, ""
        if not hmac.compare_digest(self.sign(doc_id, user, exp), signature or ""):
            return 403, None, ""
        if user and exp and time.time() > exp:
            return 403, None, ""
        if can_open is not None and (not user or not can_open(user, doc_id)):
            return 403, None, ""
        if self.is_blocked(doc_id):
            return 403, None, ""
        doc = store.get_documents([doc_id]).get(doc_id)
        if not doc or not doc.source_path:
            return 404, None, ""
        path = self.local_path(doc.source_path)
        if not self._allowed(path) or not _is_file(path):
            return 404, None, ""
        return 200, path, doc.source_file or path.name


def _norm(path: Union[str, Path]) -> str:
    return str(path).replace("\\", "/")


RENAME_FILE = "_ten_rut_gon.tsv"


def _is_file(path: Path) -> bool:
    """is_file() không ném lỗi: tên vượt giới hạn hệ điều hành (ENAMETOOLONG) coi như không có file → 404."""
    try:
        return path.is_file()
    except OSError:
        return False


def _nfc(path: Path) -> str:
    return unicodedata.normalize("NFC", str(path))


def load_renames(folders: Sequence[Path]) -> Dict[str, Path]:
    """Bảng tên rút gọn của các thư mục gốc: đường dẫn đầy đủ theo tên gốc (NFC) → file rút gọn có thật."""
    out: Dict[str, Path] = {}
    for folder in folders:
        table = folder / RENAME_FILE
        if not table.is_file():
            continue
        for line in table.read_text(encoding="utf-8-sig").splitlines()[1:]:
            short, sep, original = line.rstrip("\r").partition("\t")
            if sep and short and original and (folder / short).is_file():
                out[_nfc((folder / original).resolve())] = (folder / short).resolve()
    return out


def parse_path_map(spec: str) -> list:
    """'D:/40GB=data/goc;E:/kho=/srv/kho' → [("D:/40GB", "data/goc"), ("E:/kho", "/srv/kho")]."""
    pairs = []
    for item in (spec or "").split(";"):
        old, sep, new = item.partition("=")
        if sep and old.strip() and new.strip():
            pairs.append((old.strip(), new.strip()))
    return pairs


def media_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


# ------------------------------------------------------------------ trang xem PDF
# Trình duyệt đặt tên tab PDF theo trường Title bên trong file, không theo tên file. Nhiều văn bản soạn từ mẫu Word cũ
# bảng mã TCVN3 nên Title hiện lỗi ("UBND tØnh hµ t©y"). Không sửa Title trong file: văn bản ký số sẽ báo "đã bị thay
# đổi sau khi ký". Thay vào đó liên kết mở một trang HTML nhỏ đặt tên tab đúng và nhúng nguyên byte file gốc (?raw=1).
RAW_PARAM = "raw"

# Không đặt default-src 'none': trình xem PDF dựng sẵn của trình duyệt chạy trong khung và có thể bị chặn theo object-src.
# Tên văn bản luôn được escape; CSP chỉ là lớp phòng thêm (chỉ chạy đúng đoạn script có nonce).
VIEWER_CSP = ("script-src 'nonce-{nonce}'; object-src 'self'; frame-src 'self'; base-uri 'none'; form-action 'none'; "
              "frame-ancestors 'none'")

_VIEWER = """<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer"><title>{title}</title>
<style>html,body{{margin:0;height:100%;overflow:hidden;background:#525659}}iframe{{display:block;width:100%;height:100%;border:0}}</style>
</head><body>
<iframe id="pdf" title="{title}" data-src="{raw}"></iframe>
<noscript><style>#pdf{{display:none}}</style><iframe src="{raw}" title="{title}"></iframe></noscript>
<script nonce="{nonce}">var f=document.getElementById("pdf");f.src=f.dataset.src+(location.hash||"");</script>
</body></html>"""


def viewer_title(so_hieu: str, file_name: str) -> str:
    return f"{so_hieu} – {file_name}" if so_hieu else file_name


def viewer_page(title: str, raw_url: str, nonce: str) -> str:
    """Trang HTML xem PDF: tên tab = số hiệu + tên file; khung nhúng file gốc chiếm cả trang (tải về bằng nút của
    trình xem PDF), giữ #page=N của liên kết."""
    esc = lambda v: html.escape(v, quote=True)
    return _VIEWER.format(title=esc(title), raw=esc(raw_url), nonce=esc(nonce))
