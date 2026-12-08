"""
Hanoi Metro AI Agent - Reranker (BAAI/bge-reranker-v2-m3, cross-encoder qua FlagEmbedding).
SearchEngine gọi compute_score một lần trên kho ứng viên đã gộp (RERANK=auto/on, src.runtime).
"""

import logging
from typing import List, Optional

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
