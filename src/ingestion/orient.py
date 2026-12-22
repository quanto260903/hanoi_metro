"""
Hanoi Metro AI Agent - Nhận ra trang scan nằm ngang trước khi gửi ảnh cho VLM.

Trang quét xoay 90°/270° (bảng khổ ngang đặt dọc máy scan) làm VLM đọc sai mà không báo lỗi: đo 17/12/2026 trên 200 trang
"VB ĐI - 2026", 35 trang nằm ngang, 3 trang chữ dày bị bịa số hiệu và ngày ("5184/SXD-ĐSĐT ngày 12/3/2026" thành
"3184… ngày 12/5/2026"); xoay đúng rồi đọc lại thì khớp bản gốc. Hai bước, đều chạy trên máy, không gửi gì ra ngoài:
  1. axis_ratio: các nét cỡ chữ xếp thành dòng ngang hay dọc (~25 ms/trang). Chỉ trang dưới SUSPECT_RATIO mới xét tiếp.
     Đo trên 200 trang mẫu (đáp án do OCR 3 hướng): 35 trang nằm ngang ≤ 0,28, 165 trang đứng thẳng ≥ 0,56.
  2. RapidOCR đọc vùng giữa trang ở 0°; đọc ra ít chữ thì thử thêm ảnh xoay 90° và 270°. Hướng đọc được nhiều chữ hơn
     hẳn là hướng đúng.
Kết quả là số độ cần cộng vào page.rotation (chiều kim đồng hồ, như /Rotate của PDF).

Module chỉ cần PyMuPDF, numpy, OpenCV, RapidOCR (không đọc .env) để chạy được cả trong môi trường có GPU DirectML:
  <python có onnxruntime-directml> -m src.ingestion.orient <danh_sach.json> --db data/corpus.db [--han 540]
danh_sach.json do `python -m src.ingestion.corpus xoay-ds` tạo.
"""

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

SUSPECT_RATIO = 0.6      # axis_ratio từ ngưỡng này trở lên: chữ chạy ngang rõ, không cần OCR
SMOOTH = 9               # làm mượt hồ sơ (điểm ảnh) để bỏ nhịp từng chữ cái, chỉ giữ nhịp dòng chữ
UPRIGHT_SCORE = 200      # điểm OCR ở 0° từ mức này: chắc chắn đứng thẳng, bỏ qua hai hướng còn lại
MIN_SCORE = 30           # hướng thắng phải đọc được ít nhất chừng này
MARGIN = 1.3             # và hơn hướng 0° ít nhất 30%

SCHEMA = """CREATE TABLE IF NOT EXISTS page_rotation (md5 TEXT, page INTEGER, ratio REAL, s0 REAL, s90 REAL, s270 REAL,
            rotate INTEGER, reread INTEGER DEFAULT 0, checked TEXT, PRIMARY KEY (md5, page))"""


def axis_ratio(page) -> float:
    """Năng lượng biến thiên theo hàng / theo cột của nét cỡ chữ; chữ đứng thẳng cho tỷ số lớn, chữ nằm ngang < 1."""
    import cv2
    import fitz
    import numpy as np
    z = 1100 / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z), colorspace=fitz.csGRAY)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 150).astype(np.uint8), connectivity=8)
    keep = (stats[:, 2] < 45) & (stats[:, 3] < 45) & (stats[:, 4] >= 4)     # bỏ đường kẻ bảng, khung, ảnh, đốm
    keep[0] = False
    if int(keep.sum()) < 150:
        return 9.0                                                       # gần như không có chữ
    mask = keep[labels].astype(np.float32)
    kernel = np.ones(SMOOTH) / SMOOTH
    ratios = []
    for i in range(0, mask.shape[0] - 200, 200):
        for j in range(0, mask.shape[1] - 200, 200):
            tile = mask[i:i + 200, j:j + 200]
            if tile.sum() < 600:
                continue
            rows, cols = np.convolve(tile.sum(1), kernel, "valid"), np.convolve(tile.sum(0), kernel, "valid")
            ratios.append((np.diff(rows) ** 2).sum() / max((np.diff(cols) ** 2).sum(), 1))
    return float(np.median(ratios)) if ratios else 9.0


def _rgb(page):
    import fitz
    import numpy as np
    z = 1300 / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def text_score(ocr: Callable, img) -> float:
    """Số ký tự đọc chắc chắn (điểm > 0,6) trong các ô chữ nằm ngang ở vùng giữa ảnh."""
    h, w = img.shape[:2]
    crop = img[int(h * .1):int(h * .75), int(w * .1):int(w * .75)].copy()
    res, _ = ocr(crop, use_cls=False)
    return round(sum(len(t) * float(s) for box, t, s in (res or [])
                     if float(s) > .6 and abs(box[1][0] - box[0][0]) > 1.5 * abs(box[3][1] - box[0][1])), 1)


def decide(s0: float, s90: Optional[float], s270: Optional[float]) -> int:
    best, deg = max((s90 or 0, 90), (s270 or 0, 270))
    return deg if best > MARGIN * s0 and best > MIN_SCORE else 0


class OrientationDetector:
    def __init__(self, ocr: Optional[Callable] = None):
        self._ocr = ocr

    def _engine(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            try:
                import onnxruntime
                gpu = "DmlExecutionProvider" in onnxruntime.get_available_providers()
            except Exception:
                gpu = False
            self._ocr = RapidOCR(det_use_dml=gpu, cls_use_dml=gpu, rec_use_dml=gpu)
        return self._ocr

    def check(self, page) -> Dict:
        """{ratio, s0, s90, s270, rotate}; rotate = số độ cộng thêm vào page.rotation."""
        import numpy as np
        ratio = axis_ratio(page)
        out = {"ratio": round(ratio, 3), "s0": None, "s90": None, "s270": None, "rotate": 0}
        if ratio >= SUSPECT_RATIO:
            return out
        ocr, img = self._engine(), _rgb(page)
        out["s0"] = text_score(ocr, img)
        if out["s0"] >= UPRIGHT_SCORE:
            return out
        out["s90"] = text_score(ocr, np.ascontiguousarray(np.rot90(img, -1)))    # ảnh xoay 90° theo chiều kim đồng hồ
        out["s270"] = text_score(ocr, np.ascontiguousarray(np.rot90(img, 1)))
        out["rotate"] = decide(out["s0"], out["s90"], out["s270"])
        return out


def save(db: Path, md5: str, page: int, r: Dict, reread: bool) -> None:
    with sqlite3.connect(db, timeout=60) as c:
        c.execute(SCHEMA)
        c.execute("INSERT OR REPLACE INTO page_rotation VALUES (?,?,?,?,?,?,?,?,?)",
                  (md5, page, r["ratio"], r["s0"], r["s90"], r["s270"], r["rotate"], int(reread and r["rotate"] != 0),
                   datetime.now().isoformat(timespec="seconds")))


_detector: Optional[OrientationDetector] = None


def _init() -> None:
    global _detector
    import cv2
    cv2.setNumThreads(1)
    _detector = OrientationDetector()


def _work(job: Tuple[str, str, Sequence[int]]) -> Tuple[str, List[Tuple[int, Dict]]]:
    import fitz
    fitz.TOOLS.mupdf_display_errors(False)
    md5, path, pages = job
    out = []
    with fitz.open(path) as doc:
        for p in pages:
            try:
                out.append((p, _detector.check(doc[p - 1])))
            except Exception as e:                  # trang hỏng: coi như đứng thẳng, ghi lại để biết
                out.append((p, {"ratio": -1.0, "s0": None, "s90": None, "s270": None, "rotate": 0, "loi": str(e)[:80]}))
    return md5, out


def main(argv: Optional[List[str]] = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Tìm trang scan nằm ngang (chạy trên máy)")
    ap.add_argument("list", type=Path, help="JSON từ `src.ingestion.corpus xoay-ds`")
    ap.add_argument("--db", type=Path, default=Path("data/corpus.db"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--han", type=float, default=0, help="Dừng sau chừng này giây (chạy lại thì làm tiếp)")
    args = ap.parse_args(argv)
    jobs = json.loads(args.list.read_text(encoding="utf-8"))
    with sqlite3.connect(args.db, timeout=60) as c:
        c.execute(SCHEMA)
        done = {(m, p) for m, p in c.execute("SELECT md5, page FROM page_rotation")}
    todo = [(j["md5"], j["path"], [p for p in j["pages"] if (j["md5"], p) not in done]) for j in jobs]
    todo = [t for t in todo if t[2]]
    reread = {(j["md5"], p) for j in jobs for p in j.get("reread", [])}
    total, t0, n, turned = sum(len(t[2]) for t in todo), time.time(), 0, 0
    from multiprocessing import Pool
    with Pool(args.workers, _init) as pool:
        for md5, res in pool.imap_unordered(_work, todo):
            for p, r in res:
                save(args.db, md5, p, r, (md5, p) in reread)
                turned += r["rotate"] != 0
            n += len(res)
            if args.han and time.time() - t0 > args.han:
                pool.terminate()
                break
    print(f"Đã xét {n}/{total} trang, {turned} trang nằm ngang, {time.time() - t0:.0f} s"
          + ("; chạy lại để làm tiếp" if n < total else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
