"""
Đo bộ nhận diện ý định (src/agent/intent.py): tra cứu / tóm tắt / soạn thảo. Không gọi LLM, không tốn phí.

    python -m src.eval.intent_eval              # chỉ quy tắc
    python -m src.eval.intent_eval --pham-vi    # thêm: câu tóm tắt/soạn thảo có bị bộ định tuyến phạm vi chặn nhầm không
                                                #   (cần Ollama bge-m3)

Bộ có nhãn: data/eval/y_dinh_kiem_tra.txt (dòng "<nhãn><TAB><câu>"). Ngoài ra mọi câu hỏi của bộ đo tìm kiếm
(data/eval/*.jsonl) và pham_vi_trong_kiem_tra.txt phải ra tra cứu: đó là câu hỏi, không phải yêu cầu soạn/tóm tắt.
"""

import argparse
from collections import Counter
from pathlib import Path
from typing import List, Tuple

from src.agent.intent import TRA_CUU, detect
from src.eval.scope_eval import EVAL, inside_questions
from src.retrieval.scope import read_examples


def labeled(path: Path = EVAL / "y_dinh_kiem_tra.txt") -> List[Tuple[str, str]]:
    return [tuple(line.split("\t", 1)) for line in read_examples(path)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pham-vi", action="store_true")
    args = ap.parse_args()

    rows = labeled()
    confusion: Counter = Counter()
    wrong = []
    for gold, text in rows:
        got = detect(text).kind
        confusion[(gold, got)] += 1
        if got != gold:
            wrong.append((gold, got, text))
    print(f"Bộ có nhãn: đúng {len(rows) - len(wrong)}/{len(rows)}")
    for (gold, got), n in sorted(confusion.items()):
        print(f"  {gold:9s} → {got:9s}: {n}")
    for gold, got, text in wrong:
        print(f"  SAI {gold} → {got}: {text}")

    questions = inside_questions()
    moved = [(detect(q).kind, q) for q in questions]
    moved = [(k, q) for k, q in moved if k != TRA_CUU]
    print(f"\nCâu hỏi tra cứu của bộ đo bị đưa sang việc khác: {len(moved)}/{len(questions)}")
    for kind, q in moved:
        print(f"  {kind}: {q}")

    if args.pham_vi:
        from src.eval.scope_eval import build_router
        router = build_router()
        tasks = [(g, t) for g, t in rows if g != TRA_CUU]
        blocked = [(g, t) for g, t in tasks if not router.inside(t)]
        print(f"\nCâu tóm tắt/soạn thảo bị bộ định tuyến phạm vi chặn nhầm: {len(blocked)}/{len(tasks)}")
        for g, t in blocked:
            print(f"  {g}: {t}")


if __name__ == "__main__":
    main()
