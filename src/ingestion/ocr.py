"""
Hanoi Metro AI Agent - OCR trên máy bằng RapidOCR (CORPUS_OCR_VIA=rapidocr trong src.ingestion.corpus).
RapidOCR mất dấu tiếng Việt và ~6 giây/trang trên CPU, nên mặc định trang OCR đi VLM; lớp này chỉ dùng khi chọn rõ.
"""

import logging
from typing import Any

logger = logging.getLogger("hanoi_metro.ocr")


class RapidOCRReader:
    """Đọc một trang PyMuPDF bằng RapidOCR (ảnh 200 DPI); thiếu RapidOCR hoặc lỗi → lấy chữ thô của trang."""

    def __init__(self):
        try:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
        except ImportError:
            logger.warning("Chưa cài rapidocr_onnxruntime: chỉ lấy được chữ thô của trang.")
            self._engine = None

    def parse(self, page: Any, page_num: int) -> str:
        if self._engine is not None:
            try:
                import cv2
                import fitz
                import numpy as np
                zoom = 200 / 72.0
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, pix.n))
                if pix.n == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
                result, _ = self._engine(img)
                if result:
                    lines = [item[1].strip() for item in sorted(result, key=lambda item: item[0][0][1])]
                    return "\n\n".join(line for line in lines if line)
            except Exception as e:
                logger.error(f"RapidOCR thất bại ở trang {page_num}: {e}", exc_info=True)
        raw = (page.get_text("text") or "").strip()
        return raw or f"<!-- RapidOCR: không nhận diện được nội dung trang {page_num}. Đề xuất chuyển sang VLM. -->"
