"""
Hanoi Metro AI Agent - Reranker. SearchEngine gọi compute_score một lần trên kho ứng viên đã gộp (src.runtime):
  - BGEReranker: bge-reranker-v2-m3 chạy trên máy (RERANK=auto/on); CPU ~30 s/câu.
  - LLMReranker: nhờ LLM qua API chấm mức liên quan của từng đoạn trong MỘT lượt gọi (RERANK=llm).
"""

import logging
import re
from typing import Callable, List, Optional

logger = logging.getLogger("hanoi_metro.rerank")


class BGEReranker:
    """Chấm lại cặp (câu hỏi, đoạn) bằng bge-reranker-v2-m3. Ném lỗi khi chưa cài FlagEmbedding hoặc model."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: Optional[str] = None):
        from FlagEmbedding import FlagReranker
        import torch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = torch.cuda.is_available()
        logger.info(f"Đang khởi tạo Reranker {model_name} (device={dev}, fp16={use_fp16})...")
        self.model = FlagReranker(model_name, use_fp16=use_fp16, device=dev)

    def compute_score(self, query: str, texts: List[str]) -> List[float]:
        if not texts:
            return []
        scores = self.model.compute_score([[query, t] for t in texts])
        if isinstance(scores, (float, int)):
            scores = [scores]
        return [float(s) for s in scores]


RERANK_SYSTEM = (
    "Bạn chấm mức liên quan giữa câu hỏi và các đoạn trích văn bản nội bộ của Công ty Đường sắt Hà Nội. "
    "Mỗi đoạn cho một điểm từ 0 đến 10: 10 = đoạn trả lời trực tiếp câu hỏi hoặc chính là văn bản được hỏi, "
    "5 = cùng chủ đề nhưng không trả lời, 0 = không liên quan. Chỉ trả về các dòng dạng <số đoạn>: <điểm>, "
    "đủ mọi đoạn, không giải thích."
)


class LLMReranker:
    """
    Chấm lại bằng LLM: gửi câu hỏi và tối đa N đoạn (cắt `max_chars` ký tự) trong một lượt, nhận điểm 0–10 mỗi đoạn.
    Lỗi gọi API hoặc phản hồi không đọc được → giữ thứ tự cũ (không làm hỏng tìm kiếm). Đoạn không được chấm giữ
    vị trí sau các đoạn được chấm cùng điểm nhờ cộng một phần nhỏ theo thứ tự ban đầu.
    """

    def __init__(self, complete: Callable[[str, str], str], max_chars: int = 700):
        self.complete = complete
        self.max_chars = max_chars
        self.last_usage = None

    def prompt(self, query: str, texts: List[str]) -> str:
        parts = [f"Câu hỏi: {query}", ""]
        for i, t in enumerate(texts, start=1):
            body = " ".join((t or "").split())[: self.max_chars]
            parts.append(f"[{i}] {body}")
        return "\n".join(parts)

    @staticmethod
    def parse(reply: str, n: int) -> List[Optional[float]]:
        scores: List[Optional[float]] = [None] * n
        for m in re.finditer(r"\[?(\d+)\]?\s*[:=\-]\s*(\d+(?:[.,]\d+)?)", reply or ""):
            i = int(m.group(1)) - 1
            if 0 <= i < n and scores[i] is None:
                scores[i] = min(10.0, float(m.group(2).replace(",", ".")))
        return scores

    def compute_score(self, query: str, texts: List[str]) -> List[float]:
        n = len(texts)
        if not n:
            return []
        base = [-(i / (n * 10.0)) for i in range(n)]      # giữ thứ tự cũ khi cùng điểm / không chấm được
        try:
            raw = self.parse(self.complete(RERANK_SYSTEM, self.prompt(query, texts)), n)
        except Exception as e:
            logger.warning(f"Chấm lại bằng LLM lỗi ({type(e).__name__}); giữ thứ tự cũ.")
            return [10.0 + b for b in base]
        if sum(s is not None for s in raw) < n // 2:
            logger.warning("Phản hồi chấm lại thiếu điểm; giữ thứ tự cũ.")
            return [10.0 + b for b in base]
        return [(s if s is not None else 0.0) + b for s, b in zip(raw, base)]
