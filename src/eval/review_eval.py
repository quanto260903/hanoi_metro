"""
Hanoi Metro AI Agent - Đo tính năng phân tích văn bản gửi lên (src/files/review.py) bằng LLM thật.

Đầu vào: file PDF thật trong kho (tờ trình, kế hoạch, báo cáo, quyết định… có lớp chữ), gửi lên như người dùng gửi.
Văn bản trùng md5 với chính nó bị loại khỏi kết quả tìm, nên agent phải đối chiếu với văn bản KHÁC trong kho.

So hai cách:
  theo_muc   thiết kế hiện tại: dàn ý → tìm và đối chiếu từng mục → tổng hợp
  mot_luot   một lượt LLM: cả văn bản + tài liệu tìm theo trích yếu/tóm tắt
Chỉ số tự động (chưa có ý kiến chuyên gia để so):
  - thời gian, số lượt LLM
  - trích dẫn hợp lệ: mọi [n] đều có trong danh sách nguồn
  - được tài liệu ủng hộ: LLM giám khảo đọc nhận định + nội dung nguồn được trích, chấm CÓ / MỘT PHẦN / KHÔNG
  - số liệu/mã không có trong văn bản gửi lên và nguồn (dấu hiệu bịa)

Chạy: python -m src.eval.review_eval --n 6 --out data/eval/ket_qua_phan_tich.md
"""

import argparse
import json
import random
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.agent import prompts
from src.agent.assistant import build_context, unsupported_facts
from src.config import settings
from src.files.attachments import Attachment, PDF, read_pages
from src.files.review import ReviewFlow, SourceRegistry

JUDGE_SYSTEM = """Bạn là giám khảo kiểm tra trích dẫn. Cho một NHẬN ĐỊNH (so sánh một phương án với tài liệu nội bộ) và
NỘI DUNG các tài liệu nội bộ được trích. Chỉ chấm PHẦN NHẬN ĐỊNH NÓI VỀ TÀI LIỆU NỘI BỘ: những gì nhận định khẳng định
tài liệu ghi (hoặc không ghi) có đúng với nội dung tài liệu không. Bỏ qua phần nhận định thuật lại phương án.
Câu "tài liệu không đề cập X" là đúng nếu trong nội dung được cung cấp quả thật không có X.
Trả lời đúng một từ: CO (đúng đầy đủ), MOT_PHAN (đúng một phần), KHONG (sai hoặc tài liệu không liên quan).
Chỉ dựa vào nội dung tài liệu, không dùng hiểu biết riêng."""

ONE_PASS_SYSTEM = """Bạn là chuyên viên của {org}, cho ý kiến tham khảo về văn bản người dùng gửi, dựa trên tài liệu nội bộ
có số thứ tự [n]. Viết: (1) bảng đối chiếu các mục chính với nhãn Phù hợp / Mâu thuẫn / Thiếu / Chưa có căn cứ trong kho,
mỗi nhận định dựa vào tài liệu nội bộ phải có [n]; (2) rủi ro; (3) ý kiến đề xuất. Không suy đoán, không tự viết danh sách nguồn."""

ONE_PASS_USER = """VĂN BẢN NGƯỜI DÙNG GỬI:
{text}

TÀI LIỆU NỘI BỘ:
{context}

Ý kiến tham khảo:"""


class CountingLLM:
    def __init__(self, llm):
        self.llm, self.external, self.calls = llm, getattr(llm, "external", False), 0

    def complete(self, system, user, max_tokens=None, temperature=None):
        self.calls += 1
        return self.llm.complete(system, user, max_tokens=max_tokens, temperature=temperature)

    def stream(self, system, user, max_tokens=None, temperature=None):
        self.calls += 1
        yield from self.llm.stream(system, user, max_tokens=max_tokens, temperature=temperature)


@dataclass
class Result:
    name: str
    seconds: float = 0.0
    llm_calls: int = 0
    sections: int = 0
    with_evidence: int = 0
    labels: Dict[str, int] = field(default_factory=dict)
    citations: int = 0
    invalid_citations: int = 0
    judged: Dict[str, int] = field(default_factory=dict)
    unsupported: int = 0
    error: str = ""


_RX_SENT = re.compile(r"[^.!?\n|]*\[\d+\][^.!?\n|]*[.!?]?")


def claims(text: str) -> List[Tuple[str, List[int]]]:
    """Các câu có trích dẫn [n] → (câu, các số n)."""
    out = []
    for m in _RX_SENT.finditer(text):
        nums = [int(x) for x in re.findall(r"\[(\d+)\]", m.group(0))]
        sent = re.sub(r"\s+", " ", m.group(0)).strip()
        if nums and len(sent) > 15:
            out.append((sent, nums))
    return out


def judge(llm, claim: str, bodies: List[str]) -> str:
    raw = llm.complete(JUDGE_SYSTEM, f"NHẬN ĐỊNH: {claim}\n\nTÀI LIỆU:\n" + "\n---\n".join(b[:2500] for b in bodies),
                       temperature=0).strip().upper()
    return "MOT_PHAN" if "MOT" in raw else ("CO" if raw.startswith("CO") else "KHONG")


def score(res: Result, text: str, sources: Dict[int, str], context: str, judge_llm, max_claims: int = 12) -> None:
    nums = [int(x) for x in re.findall(r"\[(\d+)\]", text)]
    res.citations = len(nums)
    res.invalid_citations = sum(1 for n in nums if n not in sources)
    for claim, ns in claims(text)[:max_claims]:
        bodies = [sources[n] for n in ns if n in sources]
        verdict = judge(judge_llm, claim, bodies) if bodies else "KHONG"
        res.judged[verdict] = res.judged.get(verdict, 0) + 1
    for label in ("Phù hợp", "Mâu thuẫn", "Thiếu", "Chưa có căn cứ trong kho"):
        res.labels[label] = text.count(f"**{label}**")
    res.unsupported = len(unsupported_facts(text, context))


def run_sections(assistant, att: Attachment, text: str, judge_llm) -> Result:
    res = Result("theo_muc")
    counter = CountingLLM(assistant.llm)
    assistant.llm = counter
    flow = ReviewFlow(assistant, max_sections=settings.agent.review_max_sections)
    regs: List[SourceRegistry] = []
    orig_init = SourceRegistry.__init__

    def spy(self):                       # giữ lại danh sách nguồn để giám khảo đọc đúng nội dung được trích
        orig_init(self)
        regs.append(self)
    SourceRegistry.__init__ = spy
    t = time.perf_counter()
    try:
        out = "".join(flow.stream(att, text, "Cho ý kiến về văn bản này", None, []))
    finally:
        SourceRegistry.__init__ = orig_init
        assistant.llm = counter.llm
    res.seconds, res.llm_calls = time.perf_counter() - t, counter.calls
    rows = [l for l in out.splitlines() if l.startswith("| ") and not l.startswith("| Mục")]
    res.sections = len(rows)
    res.with_evidence = sum("không tìm thấy tài liệu nội bộ liên quan" not in l for l in rows)
    sources = {s.n: s.body or s.citation for s in regs[0].sources} if regs else {}
    body = out.split("**Nguồn:**")[0]
    score(res, body, sources, text + "\n".join(sources.values()), judge_llm)
    return res, out


def run_one_pass(assistant, att: Attachment, text: str, summary_query: str, judge_llm) -> Result:
    res = Result("mot_luot")
    t = time.perf_counter()
    found = assistant.engine.search(summary_query, None, k=9)
    evidence = [ev for ev in found.evidence if ev.doc.doc_id != att.md5][:8]
    context, sources = build_context(evidence, assistant.cfg.context_budget_tokens)
    calls = 0
    if evidence:
        out = assistant.llm.complete(ONE_PASS_SYSTEM.format(org=assistant.cfg.organization),
                                     ONE_PASS_USER.format(text=text[:30000], context=context),
                                     temperature=assistant.cfg.temperature)
        calls = 1
    else:
        out = "Không tìm thấy tài liệu nội bộ liên quan."
    res.seconds, res.llm_calls = time.perf_counter() - t, calls
    score(res, out, {s.n: s.body for s in sources}, text + context, judge_llm)
    return res, out


def pick_docs(n: int, seed: int) -> List[Dict]:
    c = sqlite3.connect(str(settings.retrieval.sqlite_path))
    docs = [json.loads(r[0]) for r in c.execute("SELECT meta_json FROM documents")]
    cands = [d for d in docs if d.get("loai_vb") in ("TTr", "KH", "BC", "QĐ", "CV", "TB") and 3 <= d.get("total_pages", 0) <= 15
             and len(d.get("trich_yeu", "")) >= 20 and d.get("source_path") and Path(d["source_path"]).is_file()
             and d["source_path"].lower().endswith(".pdf")]
    random.Random(seed).shuffle(cands)
    out, seen_types = [], {}
    for d in cands:                       # rải loại văn bản, chỉ lấy file có lớp chữ đủ dài
        if seen_types.get(d["loai_vb"], 0) >= 2:
            continue
        data = Path(d["source_path"]).read_bytes()
        att = Attachment(Path(d["source_path"]).name, PDF, data)
        text = "\n".join(read_pages(att)).strip()
        if len(text) < 2500:
            continue
        d["_att"], d["_text"] = att, text
        seen_types[d["loai_vb"]] = seen_types.get(d["loai_vb"], 0) + 1
        out.append(d)
        if len(out) >= n:
            break
    return out


def fmt(results: List[Result]) -> List[str]:
    lines = ["| Văn bản | Cách | Thời gian (s) | Lượt LLM | Mục / có tài liệu | Nhãn (PH/MT/Th/CCC) | Trích dẫn (sai) | "
             "Giám khảo: có / một phần / không | Số liệu lạ |", "|---|---|---:|---:|---|---|---|---|---:|"]
    for r in results:
        lab = "/".join(str(r.labels.get(k, 0)) for k in ("Phù hợp", "Mâu thuẫn", "Thiếu", "Chưa có căn cứ trong kho"))
        j = f"{r.judged.get('CO', 0)} / {r.judged.get('MOT_PHAN', 0)} / {r.judged.get('KHONG', 0)}"
        sec = f"{r.sections} / {r.with_evidence}" if r.name == "theo_muc" else "–"
        lines.append(f"| {r.error or ''}{getattr(r, 'doc', '')} | {r.name} | {r.seconds:.0f} | {r.llm_calls} | {sec} | {lab} | "
                     f"{r.citations} ({r.invalid_citations}) | {j} | {r.unsupported} |")
    return lines


def main() -> None:
    import logging
    logging.disable(logging.WARNING)
    from src.runtime import build_runtime
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--out", default="data/eval/ket_qua_phan_tich.md")
    args = p.parse_args()
    rt = build_runtime()
    assistant = rt.assistant
    judge_llm = assistant.llm
    results: List[Result] = []
    samples: List[str] = []
    detail: List[str] = []
    for d in pick_docs(args.n, args.seed):
        label = f"{d.get('so_hieu')} ({d['loai_vb']}, {d['total_pages']} tr.)"
        print(f"→ {label}", flush=True)
        for runner in ("theo_muc", "mot_luot"):
            try:
                if runner == "theo_muc":
                    r, out = run_sections(assistant, d["_att"], d["_text"], judge_llm)
                    if len(samples) < 2:
                        samples.append(f"### {label}\n\n{out}")
                else:
                    r, out = run_one_pass(assistant, d["_att"], d["_text"], d["trich_yeu"], judge_llm)
                detail.append(f"## {label} – {runner}\n\n{out}\n")
            except Exception as e:
                r = Result(runner, error=f"LỖI {type(e).__name__}: {str(e)[:80]} – ")
            r.doc = label
            results.append(r)
    tot = {}
    for r in results:
        t = tot.setdefault(r.name, Result(r.name))
        t.seconds += r.seconds
        t.llm_calls += r.llm_calls
        t.sections += r.sections
        t.with_evidence += r.with_evidence
        t.citations += r.citations
        t.invalid_citations += r.invalid_citations
        t.unsupported += r.unsupported
        for k, v in r.judged.items():
            t.judged[k] = t.judged.get(k, 0) + v
        for k, v in r.labels.items():
            t.labels[k] = t.labels.get(k, 0) + v
    for t in tot.values():
        t.doc = "TỔNG"
    lines = [f"Đo phân tích văn bản gửi lên: {len(results) // 2} file PDF thật trong kho, mô hình {settings.llm.model_name}. "
             "Giám khảo là cùng mô hình (chấm tối đa 12 câu có trích dẫn mỗi kết quả).", ""] + fmt(results + list(tot.values()))
    lines += ["", "## Kết quả mẫu (theo mục)", ""] + samples
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.out).with_name(Path(args.out).stem + "_chi_tiet.md").write_text("\n".join(detail), encoding="utf-8")
    print("\n".join(fmt(results + list(tot.values()))))


if __name__ == "__main__":
    main()
