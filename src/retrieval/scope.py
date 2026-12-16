"""
Nhận ra câu hỏi ngoài phạm vi kho tài liệu nội bộ (thời tiết, kiến thức chung, giải trí, nhờ viết code…) bằng vector câu
hỏi bge-m3, không gọi LLM.

Cách làm (semantic router): so vector câu hỏi với hai bộ câu mẫu trong config/scope/ – câu hỏi công việc nội bộ và câu
hỏi ngoài lề. Điểm mỗi bên là trung bình cosine của k câu mẫu gần nhất; câu hỏi ngoài phạm vi khi điểm "ngoài" vượt điểm
"trong" ít nhất `margin`. So theo nghĩa nên bắt được cách diễn đạt chưa có trong mẫu – thêm loại câu mới chỉ cần thêm
vài dòng vào file mẫu, không sửa code. Ngưỡng đo bằng `python -m src.retrieval.scope do` (data/eval/).

Lỗi mã hóa (Ollama tắt) → coi là trong phạm vi: bước này chỉ để trả lời gọn, không phải kiểm soát quyền.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np

logger = logging.getLogger("hanoi_metro.scope")

INSIDE_FILE = "trong_pham_vi.txt"
OUTSIDE_FILE = "ngoai_pham_vi.txt"


def read_examples(path: Path) -> List[str]:
    """Mỗi dòng một câu; bỏ dòng trống và dòng chú thích (#)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [x.strip() for x in lines if x.strip() and not x.lstrip().startswith("#")]


@dataclass
class Verdict:
    inside: bool
    score_in: float
    score_out: float


def _unit(rows: Sequence[Sequence[float]]) -> np.ndarray:
    m = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class ScopeRouter:
    def __init__(self, encode_many: Callable[[List[str]], List[List[float]]],
                 encode_one: Callable[[str], Sequence[float]], inside: Sequence[str], outside: Sequence[str],
                 margin: float = 0.03, k: int = 3, cache: Optional[Path] = None, model: str = "", unsure_band: float = 0.05):
        """encode_many: mã hóa câu mẫu (một lần, lưu cache); encode_one: mã hóa câu hỏi – truyền hàm có cache của nhánh
        vector để câu hỏi chỉ mã hóa một lần cho cả định tuyến lẫn tìm kiếm. model: tên mô hình, vào khóa cache."""
        if not inside or not outside:
            raise ValueError("Bộ định tuyến phạm vi cần câu mẫu cả trong lẫn ngoài phạm vi")
        self.encode_many = encode_many
        self.encode_one = encode_one
        self.inside_texts = list(inside)
        self.outside_texts = list(outside)
        self.margin = margin
        self.unsure_band = unsure_band
        self.k = k
        self.cache = cache
        self.model = model
        self._inside: Optional[np.ndarray] = None
        self._outside: Optional[np.ndarray] = None

    @classmethod
    def from_dir(cls, folder: Path, encode_many, encode_one, **kw) -> "ScopeRouter":
        return cls(encode_many, encode_one, read_examples(folder / INSIDE_FILE), read_examples(folder / OUTSIDE_FILE), **kw)

    def _key(self) -> str:
        blob = json.dumps([self.model, self.inside_texts, self.outside_texts], ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if self._inside is not None:
            return
        key = self._key()
        if self.cache and self.cache.exists():
            try:
                data = np.load(self.cache)
                if str(data["key"]) == key:
                    self._inside, self._outside = data["inside"], data["outside"]
                    return
            except (OSError, KeyError, ValueError) as e:
                logger.warning(f"Bỏ cache vector câu mẫu phạm vi hỏng ({e}).")
        inside = _unit(self.encode_many(self.inside_texts))
        outside = _unit(self.encode_many(self.outside_texts))
        if self.cache:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.cache, key=key, inside=inside, outside=outside)
        self._inside, self._outside = inside, outside

    def _score(self, q: np.ndarray, examples: np.ndarray) -> float:
        sims = examples @ q
        k = min(self.k, len(sims))
        return float(np.sort(sims)[-k:].mean())

    def judge(self, text: str) -> Verdict:
        self._load()
        q = _unit([self.encode_one(text)])[0]
        s_in, s_out = self._score(q, self._inside), self._score(q, self._outside)
        return Verdict(inside=s_out - s_in < self.margin, score_in=s_in, score_out=s_out)

    def unsure(self, text: str) -> bool:
        """Điểm sát ngưỡng: nên để LLM quyết định. Lỗi mã hóa → False (inside() coi là trong phạm vi như cũ)."""
        try:
            v = self.judge(text)
        except Exception:
            return False
        return abs(v.score_out - v.score_in - self.margin) <= self.unsure_band

    def inside(self, text: str) -> bool:
        try:
            return self.judge(text).inside
        except Exception as e:                  # Ollama tắt, mô hình lỗi: để câu hỏi đi tìm như cũ
            logger.warning(f"Bộ định tuyến phạm vi lỗi ({type(e).__name__}); coi câu hỏi là trong phạm vi.")
            return True
