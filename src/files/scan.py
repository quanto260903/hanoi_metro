"""
Hanoi Metro AI Agent - Đọc PDF scan người dùng gửi lên (trang không có lớp chữ).

Kết quả thử trên một trang scan thật trong kho (01/12/2026):
  RapidOCR (trên máy)          7–10 s/trang, mất hết dấu tiếng Việt, dính chữ
  qwen2.5vl:3b (Ollama nội bộ) ~160 s/trang, tốt nhưng quá chậm để chờ trong khung chat
  VLM đám mây (VLM_MODEL_NAME) ~12 s/trang, gần như đúng hoàn toàn, ~0,00075 USD/trang
Nên mặc định đọc bằng VLM đám mây – cùng cách kho đã nạp bản scan – với các chốt chặn:
  1. trước khi gửi ẢNH ra ngoài: md5 trong danh sách chặn, người gửi ghi #mat, hoặc RapidOCR (trên máy) thấy
     dấu "MẬT/TỐI MẬT/TUYỆT MẬT" ở trang đầu → không gửi, báo người dùng
  2. hạn mức chi phí VLM_BUDGET_USD và sổ vlm_ledger.db dùng chung với lúc nạp kho (gửi lại cùng file: lấy từ sổ, không tốn)
  3. tối đa UPLOAD_OCR_MAX_PAGES trang
UPLOAD_OCR=rapidocr: chỉ đọc trên máy (mất dấu, có cảnh báo); off: không đọc bản scan.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence

from src.files.attachments import Attachment
from src.text.normalize import fold

logger = logging.getLogger("hanoi_metro.scan")

MIN_TEXT_CHARS = 50                        # trang có ít chữ hơn = trang scan
_RX_STAMP = re.compile(r"^\s*(tuyet mat|toi mat|mat)\s*$", re.M)


class ScanRefused(Exception):
    """Không đọc bản scan (mật, hết hạn mức, quá nhiều trang): nội dung lỗi trả nguyên văn cho người dùng."""


def scan_pages(pages: Sequence[str]) -> List[int]:
    """Chỉ số (từ 0) các trang không có lớp chữ."""
    return [i for i, t in enumerate(pages) if len(t.strip()) < MIN_TEXT_CHARS]


def _render(data: bytes, index: int, dpi: int = 200):
    import fitz
    import numpy as np
    with fitz.open(stream=data, filetype="pdf") as doc:
        pix = doc[index].get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        return img[:, :, :3] if pix.n == 4 else img


class LocalOCR:
    """RapidOCR trên máy: dùng để soát dấu mật trước khi gửi ảnh ra ngoài, và làm phương án không gửi ảnh đi."""

    def __init__(self):
        self._engine = None

    def __call__(self, data: bytes, index: int) -> str:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
        res, _ = self._engine(_render(data, index))
        lines: List[List] = []                  # gom các ô chữ cùng hàng (lệch tung độ < 12 px) thành một dòng
        for box, text, _score in sorted(res or [], key=lambda r: (r[0][0][1], r[0][0][0])):
            y = box[0][1]
            if lines and abs(lines[-1][0] - y) < 12:
                lines[-1][1].append(text)
            else:
                lines.append([y, [text]])
        return "\n".join(" ".join(parts) for _, parts in lines)


def has_secret_stamp(text: str) -> bool:
    return bool(_RX_STAMP.search(fold(text)))


class ScanReader:
    def __init__(self, mode: str = "vlm", max_pages: int = 20, vlm_factory: Optional[Callable[[], object]] = None,
                 local: Optional[Callable[[bytes, int], str]] = None, workers: int = 4):
        self.mode = mode.lower()
        self.max_pages = max_pages
        self.vlm_factory = vlm_factory          # → CloudVLMParser; tạo khi cần (kết nối API, sổ chi phí)
        self.local = local or LocalOCR()
        self.workers = workers
        self._vlm = None

    @property
    def enabled(self) -> bool:
        return self.mode in ("vlm", "rapidocr")

    def read(self, att: Attachment, pages: Sequence[int], user_text: str = "",
             is_blocked: Optional[Callable[[str], bool]] = None) -> Dict[int, str]:
        """→ {chỉ số trang: chữ}. Ném ScanRefused khi không được/không thể đọc."""
        if not self.enabled:
            raise ScanRefused("Chức năng đọc bản scan đang tắt (UPLOAD_OCR=off). Hãy gửi bản PDF có chữ hoặc file Word.")
        if len(pages) > self.max_pages:
            raise ScanRefused(f"Văn bản có {len(pages)} trang scan, vượt giới hạn {self.max_pages} trang mỗi lần. "
                              "Hãy tách file hoặc gửi bản có chữ.")
        if self.mode == "rapidocr":
            return {i: self.local(att.data, i) for i in pages}

        # ----- chốt chặn trước khi gửi ảnh ra ngoài
        if is_blocked is not None and is_blocked(att.md5):
            raise ScanRefused("File nằm trong danh sách tài liệu mật, không gửi ảnh trang ra dịch vụ đọc ảnh bên ngoài.")
        tag = fold(user_text)
        if any(t in tag for t in ("#mat", "(mat)", "[mat]", "tai lieu mat", "van ban mat")):
            raise ScanRefused("Bạn đánh dấu tài liệu mật: không gửi ảnh trang ra dịch vụ đọc ảnh bên ngoài.")
        first = self.local(att.data, pages[0])
        if has_secret_stamp(first):
            raise ScanRefused("Trang đầu có dấu chỉ độ mật: không gửi ảnh trang ra dịch vụ đọc ảnh bên ngoài.")

        if self._vlm is None:
            self._vlm = self.vlm_factory() if self.vlm_factory else None
        if self._vlm is None:
            raise ScanRefused("Chưa cấu hình dịch vụ đọc ảnh (VLM) để đọc bản scan.")
        try:
            self._vlm.check_budget(len(pages))
        except Exception as e:                  # BudgetExceeded: hết hạn mức VLM_BUDGET_USD
            raise ScanRefused(f"Không đọc được bản scan: {e}")

        def one(i: int) -> str:
            import fitz
            with fitz.open(stream=att.data, filetype="pdf") as doc:
                return self._vlm.parse_page(doc[i], i + 1, att.md5).markdown

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            texts = list(pool.map(one, pages))
        return dict(zip(pages, texts))


def vlm_factory():
    """CloudVLMParser theo cấu hình VLM_*. VLM_API_KEY trống mà VLM dùng chung máy chủ với LLM: dùng khóa của LLM."""
    from src.config import settings
    from src.ingestion.cloud_vlm import CloudVLMParser
    try:
        client = settings.get_vlm_client()
    except Exception:
        if settings.vlm.base_url.rstrip("/") != settings.llm.base_url.rstrip("/"):
            raise
        from openai import OpenAI
        logger.info("VLM_API_KEY trống: đọc bản scan bằng khóa LLM (cùng máy chủ API)")
        client = OpenAI(base_url=settings.llm.base_url, api_key=settings.llm.api_key, timeout=settings.vlm.timeout_seconds)
    return CloudVLMParser(client=client)
