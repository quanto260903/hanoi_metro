"""
Đo bộ định tuyến phạm vi (src/retrieval/scope.py) và chọn ngưỡng SCOPE_MARGIN. Chỉ gọi bge-m3 trên máy (Ollama), không tốn
phí API.

    python -m src.eval.scope_eval

Câu TRONG phạm vi: câu hỏi tự nhiên của bộ đo tìm kiếm (data/eval/*.jsonl, bỏ câu chỉ có số hiệu vì số hiệu không qua bộ
định tuyến) + data/eval/pham_vi_trong_kiem_tra.txt (câu dễ nhầm, câu nối tiếp ngắn). Câu NGOÀI phạm vi:
data/eval/pham_vi_ngoai_kiem_tra.txt. Hai file kiểm tra không được dùng làm câu mẫu.
Chặn nhầm câu trong phạm vi tệ hơn để lọt câu ngoài lề (lọt thì LLM vẫn đáp "không có thông tin"), nên chọn ngưỡng nhỏ
nhất mà không chặn nhầm câu nào.
"""

import json
from pathlib import Path
from typing import List, Tuple

from src.config import settings
from src.retrieval.scope import ScopeRouter, read_examples
from src.text.codes import extract_codes

EVAL = Path("data/eval")
MARGINS = [x / 100 for x in range(-6, 13)]


def inside_questions() -> List[str]:
    out: List[str] = []
    for name in ("auto_questions.jsonl", "routing_questions.jsonl", "questions.jsonl"):
        for line in (EVAL / name).read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("//"):
                continue
            row = json.loads(line)
            q = row.get("question") or row.get("q")
            if q and not extract_codes(q):
                out.append(q)
    return out + read_examples(EVAL / "pham_vi_trong_kiem_tra.txt")


def build_router() -> ScopeRouter:
    from src.indexing.embedder import HybridEmbedder
    embedder = HybridEmbedder(strict=True)
    return ScopeRouter.from_dir(settings.retrieval.scope_dir, lambda xs: embedder.encode(xs)[0],
                                lambda x: embedder.encode_query(x)[0], cache=settings.retrieval.scope_cache,
                                model=settings.embedding.model_name)


def diffs(router: ScopeRouter, texts: List[str]) -> List[Tuple[float, str]]:
    out = []
    for t in texts:
        v = router.judge(t)
        out.append((v.score_out - v.score_in, t))
    return out


def main() -> None:
    router = build_router()
    inside = diffs(router, inside_questions())
    outside = diffs(router, read_examples(EVAL / "pham_vi_ngoai_kiem_tra.txt"))
    print(f"Câu trong phạm vi: {len(inside)}, câu ngoài phạm vi: {len(outside)}")
    print("ngưỡng | chặn nhầm (trong) | bắt được (ngoài)")
    for m in MARGINS:
        wrong = sum(d >= m for d, _ in inside)
        caught = sum(d >= m for d, _ in outside)
        print(f"{m:+.2f}  | {wrong:3d}/{len(inside)}           | {caught:3d}/{len(outside)}")
    print("\nCâu trong phạm vi gần ranh giới nhất:")
    for d, t in sorted(inside, reverse=True)[:8]:
        print(f"  {d:+.3f}  {t}")
    print("Câu ngoài phạm vi gần ranh giới nhất:")
    for d, t in sorted(outside)[:8]:
        print(f"  {d:+.3f}  {t}")


if __name__ == "__main__":
    main()
