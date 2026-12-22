"""
Hanoi Metro AI Agent - Kho file tạm và liên kết tải file kết quả.

- Mỗi người dùng một thư mục (tên là định danh băm, không chứa email); file hết hạn sau TTL thì bị xóa.
- File tạm KHÔNG đưa vào kho tài liệu, không lập chỉ mục.
- Liên kết tải về ký HMAC theo (mã file, người dùng, hạn dùng): chỉ người tạo mở được, hết hạn thì thôi.
"""

import hashlib
import hmac
import json
import mimetypes
import os
import re
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import quote

_RX_FID = re.compile(r"^[0-9a-f]{16}$")


def _owner_dir(user: str) -> str:
    return hashlib.sha256(f"hanoi-metro/uploads|{user or '-'}".encode()).hexdigest()[:24]


class UploadStore:
    def __init__(self, root: Path, ttl_hours: float = 24):
        self.root = Path(root)
        self.ttl = ttl_hours * 3600
        self._last_cleanup = time.time()

    def put(self, user: str, name: str, data: bytes) -> str:
        """Lưu file, trả mã file (16 ký tự hex của sha256 nội dung). Dọn file quá hạn tối đa mỗi giờ một lần."""
        if time.time() - self._last_cleanup > 3600:
            self._last_cleanup = time.time()
            self.cleanup()
        fid = hashlib.sha256(data).hexdigest()[:16]
        d = self.root / _owner_dir(user) / fid
        d.mkdir(parents=True, exist_ok=True)
        path = d / "data"
        if not path.exists():
            tmp = d / "data.tmp"
            tmp.write_bytes(data)
            os.replace(tmp, path)
        (d / "meta.json").write_text(json.dumps({"name": name, "ts": time.time()}, ensure_ascii=False), encoding="utf-8")
        return fid

    def get(self, user: str, fid: str) -> Optional[Tuple[str, bytes]]:
        if not _RX_FID.match(fid or ""):
            return None
        d = self.root / _owner_dir(user) / fid
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            if time.time() - meta["ts"] > self.ttl:
                return None
            return meta["name"], (d / "data").read_bytes()
        except (OSError, ValueError, KeyError):
            return None

    def path(self, user: str, fid: str) -> Optional[Tuple[str, Path]]:
        got = self.get(user, fid)
        return (got[0], self.root / _owner_dir(user) / fid / "data") if got else None

    def cleanup(self) -> int:
        """Xóa file quá hạn; trả số file đã xóa."""
        removed, now = 0, time.time()
        if not self.root.is_dir():
            return 0
        for owner in self.root.iterdir():
            for d in owner.iterdir() if owner.is_dir() else []:
                try:
                    ts = json.loads((d / "meta.json").read_text(encoding="utf-8"))["ts"]
                except (OSError, ValueError, KeyError):
                    ts = d.stat().st_mtime
                if now - ts > self.ttl:
                    shutil.rmtree(d, ignore_errors=True)
                    removed += 1
        return removed


class FileLinks:
    """Liên kết /tep/<mã>/<tên>?u=&e=&k= cho file kết quả; chỉ đúng người dùng, trong hạn dùng."""

    def __init__(self, secret: str, base_url: str, store: UploadStore, ttl_hours: float = 24):
        self.key = hmac.new(secret.encode(), b"hanoi-metro/file-links/v1", hashlib.sha256).digest()
        self.base_url = base_url.rstrip("/")
        self.store = store
        self.ttl = int(ttl_hours * 3600)

    def _sign(self, fid: str, user: str, expires: int) -> str:
        return hmac.new(self.key, f"{fid}|{user}|{expires}".encode(), hashlib.sha256).hexdigest()[:32]

    def url(self, fid: str, name: str, user: str) -> str:
        expires = int(time.time()) + self.ttl
        return (f"{self.base_url}/tep/{fid}/{quote(name, safe='')}?u={quote(user, safe='')}&e={expires}"
                f"&k={self._sign(fid, user, expires)}")

    def resolve(self, fid: str, user: str, expires: str, signature: str) -> Tuple[int, Optional[Path], str]:
        try:
            exp = int(expires or 0)
        except ValueError:
            return 403, None, ""
        if not _RX_FID.match(fid or "") or not hmac.compare_digest(self._sign(fid, user, exp), signature or ""):
            return 403, None, ""
        if time.time() > exp:
            return 403, None, ""
        found = self.store.path(user, fid)
        if not found:
            return 404, None, ""
        return 200, found[1], found[0]


# image python rút gọn không có /etc/mime.types: mimetypes không biết .docx / .xlsx → khai báo sẵn kiểu file kết quả
_OFFICE_TYPES = {".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                 ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                 ".pdf": "application/pdf", ".png": "image/png", ".html": "text/html; charset=utf-8"}


def media_type(name: str) -> str:
    ext = os.path.splitext(name or "")[1].lower()
    return _OFFICE_TYPES.get(ext) or mimetypes.guess_type(name)[0] or "application/octet-stream"
