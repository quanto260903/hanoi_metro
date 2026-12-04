"""
Hanoi Metro AI Agent - Đo định tuyến câu hỏi (B3 hỏi lại viết tắt, B4 nhận loại câu, hai đường tắt nhiệm vụ / quan hệ).

Không gọi LLM, không tìm kiếm: chỉ chạy các bước quyết định câu hỏi đi đường nào, đúng thứ tự gateway chạy
(hỏi lại → nhiệm vụ → quan hệ → liệt kê → câu hỏi thường), trên kho thật (bản đồ, từ điển, nội dung kho dùng để
quyết định có hỏi lại không). Bộ câu có nhãn viết tay: data/eval/routing_questions.jsonl, gồm cả câu dễ nhầm
("chức năng nhiệm vụ của phòng X" không phải câu hỏi nhiệm vụ được giao).

    python -m src.eval.routing [--questions data/eval/routing_questions.jsonl] [--out data/eval/ket_qua_dinh_tuyen.md]
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROUTES = ("hoi_lai", "nhiem_vu", "quan_he", "liet_ke", "thuong")


def route_of(runtime, text: str) -> Tuple[str, str]:
    """(đường đi, chi tiết) của một câu hỏi, theo đúng thứ tự gateway. Chi tiết: từ bị hỏi lại, nếu có."""
    from src.retrieval.query import parse_query
    clarifier = runtime.clarifier
    if clarifier is not None:
        term = clarifier.unknown(text)
        if term:
            return "hoi_lai", term
    assistant = runtime.assistant
    if assistant.task_query(text) is not None:
        return "nhiem_vu", ""
    if assistant.relation_query(text) is not None:
        return "quan_he", ""
    if parse_query(text, runtime.engine.abbrev).listing:
        return "liet_ke", ""
    return "thuong", ""


def load(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip().startswith("{")]


def evaluate(runtime, items: List[Dict]) -> Dict:
    confusion: Dict[str, Counter] = defaultdict(Counter)
    wrong: List[Tuple[Dict, str, str]] = []
    started = time.perf_counter()
    for it in items:
        got, detail = route_of(runtime, it["q"])
        ok = got == it["route"] and (got != "hoi_lai" or not it.get("term") or detail == it["term"])
        confusion[it["route"]][got] += 1
        if not ok:
            wrong.append((it, got, detail))
    return {"confusion": confusion, "wrong": wrong, "n": len(items),
            "ms_per_q": (time.perf_counter() - started) * 1000 / max(1, len(items))}


def report(res: Dict) -> str:
    conf = res["confusion"]
    lines = ["# Kết quả đo định tuyến câu hỏi", "",
             f"{res['n']} câu có nhãn viết tay; đúng {res['n'] - len(res['wrong'])}/{res['n']} "
             f"({(res['n'] - len(res['wrong'])) / max(1, res['n']):.0%}); {res['ms_per_q']:.0f} ms/câu (không gọi LLM).", "",
             "## Theo đường đi", "", "| Đường đúng | Số câu | Đúng | Precision | Recall |", "|---|---:|---:|---:|---:|"]
    for r in ROUTES:
        n = sum(conf[r].values())
        if not n and not any(conf[x][r] for x in ROUTES):
            continue
        tp = conf[r][r]
        predicted = sum(conf[x][r] for x in ROUTES)
        lines.append(f"| {r} | {n} | {tp} | {tp / predicted if predicted else 0:.0%} | {tp / n if n else 0:.0%} |")
    lines += ["", "## Ma trận nhầm (hàng: nhãn, cột: hệ thống chọn)", "",
              "| | " + " | ".join(ROUTES) + " |", "|---|" + "---:|" * len(ROUTES)]
    for r in ROUTES:
        if sum(conf[r].values()):
            lines.append(f"| {r} | " + " | ".join(str(conf[r][x]) for x in ROUTES) + " |")
    lines += ["", "## Câu sai", ""]
    if not res["wrong"]:
        lines.append("Không có.")
    for it, got, detail in res["wrong"]:
        extra = f" (hỏi lại `{detail}`)" if detail else ""
        note = f" — {it['ghi_chu']}" if it.get("ghi_chu") else ""
        lines.append(f"- “{it['q']}”: nhãn **{it['route']}**, hệ thống **{got}**{extra}{note}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Đo định tuyến câu hỏi (không gọi LLM)")
    parser.add_argument("--questions", default="data/eval/routing_questions.jsonl")
    parser.add_argument("--out", default="data/eval/ket_qua_dinh_tuyen.md")
    args = parser.parse_args(argv)
    from src.runtime import build_runtime
    text = report(evaluate(build_runtime(), load(Path(args.questions))))
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
