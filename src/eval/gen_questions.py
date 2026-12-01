"""
Hanoi Metro AI Agent - Sinh bộ câu hỏi đo tìm kiếm từ metadata thật của kho (known-item retrieval).

Mỗi câu hỏi có đúng một văn bản đáp án biết trước (cộng bản dịch cùng cặp E/V nếu có):
  ma_so      : số hiệu văn bản, có/không kèm lời hỏi
  tu_nhien   : LLM viết lại trích yếu thành câu hỏi tự nhiên, cấm chép nguyên cụm và cấm nêu số hiệu
  co_don_vi  : chủ đề (LLM viết lại) + tên đơn vị ban hành theo bản đồ → đo bản đồ có giúp không
Đây là câu hỏi TỰ SINH, chưa phải câu hỏi thật của người dùng: dùng để so các cấu hình với nhau, không phải để
khẳng định độ chính xác tuyệt đối. Bộ câu hỏi thật do các phòng cung cấp vẫn là mục tiêu.

Chạy: python -m src.eval.gen_questions --out data/eval/auto_questions.jsonl --n 60
"""

import argparse
import json
import random
import re
import sqlite3
from pathlib import Path
from typing import Dict, List

from src.config import settings
from src.text.codes import normalize_code

PROMPT_SYSTEM = """Bạn viết câu hỏi tra cứu như một nhân viên công ty đường sắt đô thị hỏi trợ lý tài liệu.
Với mỗi trích yếu, viết:
- "q": một câu hỏi tự nhiên (8–20 từ) để tìm đúng văn bản đó. Dùng từ ngữ khác trích yếu (đồng nghĩa, diễn đạt lại),
  KHÔNG chép nguyên cụm từ 4 chữ trở lên, KHÔNG nêu số hiệu, ngày tháng hay tên cơ quan.
- "topic": cụm danh từ ngắn (4–10 từ) nói chủ đề văn bản, cũng diễn đạt lại.
Trả về JSON: {"items": [{"id": ..., "q": ..., "topic": ...}, ...]} đúng thứ tự, không viết gì khác."""


def load_docs(db: Path) -> List[Dict]:
    c = sqlite3.connect(str(db))
    docs = [json.loads(r[0]) for r in c.execute("SELECT meta_json FROM documents")]
    issuer: Dict[str, Dict[str, List[str]]] = {}
    # đơn vị/cơ quan ban hành có trong danh mục (bỏ thực thể tự gom "auto-", tên thường bị OCR sai)
    for doc_id, eid, alias in c.execute(
            "SELECT de.doc_id, de.entity_id, ea.alias FROM doc_entities de JOIN entities e ON e.entity_id = de.entity_id "
            "JOIN entity_aliases ea ON ea.entity_id = e.entity_id "
            "WHERE de.vai_tro = 'ban_hanh' AND e.loai IN ('don_vi', 'co_quan') AND e.entity_id NOT LIKE '%auto-%' "
            "AND ea.nguon = 'luat' AND e.entity_id != 'don_vi:BDH'"):
        issuer.setdefault(doc_id, {}).setdefault(eid, []).append(alias)
    for d in docs:
        d["_issuer"], d["_issuer_id"] = "", ""
        for eid, aliases in issuer.get(d["doc_id"], {}).items():
            # tên gọi tự nhiên: không phải mã trơn (VP, SXD), không quá dài
            good = sorted((a for a in aliases if 6 <= len(a) <= 40 and not re.fullmatch(r"[A-ZĐ0-9_ ]+", a)), key=len)
            if good:
                d["_issuer"], d["_issuer_id"] = good[-1] if len(good) > 1 else good[0], eid
                break
    return docs


def answers(d: Dict, by_pair: Dict[str, List[str]]) -> List[Dict]:
    ids = [d["doc_id"]] + [x for x in by_pair.get(d.get("pair_id") or "", []) if x != d["doc_id"]]
    return [{"doc_id": x} for x in ids]


def paraphrase(llm, items: List[Dict]) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for i in range(0, len(items), 20):
        batch = items[i:i + 20]
        user = json.dumps([{"id": d["doc_id"][:8], "trich_yeu": d["trich_yeu"]} for d in batch], ensure_ascii=False)
        raw = llm.complete(PROMPT_SYSTEM, user, temperature=0.3)
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        for it in data.get("items", []):
            out[str(it.get("id"))] = it
    return out


def main() -> None:
    from src.agent.llm import create_chat_model
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/eval/auto_questions.jsonl")
    p.add_argument("--n", type=int, default=60, help="số văn bản mỗi loại")
    p.add_argument("--seed", type=int, default=20261201)
    args = p.parse_args()
    rng = random.Random(args.seed)
    docs = load_docs(settings.retrieval.sqlite_path)
    by_code: Dict[str, List[str]] = {}
    by_pair: Dict[str, List[str]] = {}
    for d in docs:
        if d.get("so_hieu"):
            by_code.setdefault(normalize_code(d["so_hieu"]), []).append(d["doc_id"])
        if d.get("pair_id"):
            by_pair.setdefault(d["pair_id"], []).append(d["doc_id"])
    # số hiệu trùng giữa nhiều văn bản khác cặp: đáp án không rõ ràng → bỏ
    unique = [d for d in docs if d.get("so_hieu") and "/" in d["so_hieu"]
              and len(set(by_code[normalize_code(d["so_hieu"])]) - set(by_pair.get(d.get("pair_id") or "", []))) <= 1]
    with_topic = [d for d in unique if len(d.get("trich_yeu", "")) >= 25]
    with_issuer = [d for d in with_topic if d["_issuer"]]

    ma_so = rng.sample(unique, min(args.n, len(unique)))
    tu_nhien = rng.sample(with_topic, min(args.n, len(with_topic)))
    # rải đều theo đơn vị ban hành (mỗi đơn vị tối đa 6 câu): không để một đơn vị chiếm cả bộ
    rng.shuffle(with_issuer)
    per: Dict[str, int] = {}
    co_don_vi = []
    for d in with_issuer:
        if per.get(d["_issuer_id"], 0) < 6 and len(co_don_vi) < args.n:
            per[d["_issuer_id"]] = per.get(d["_issuer_id"], 0) + 1
            co_don_vi.append(d)
    para = paraphrase(create_chat_model(), list({d["doc_id"]: d for d in tu_nhien + co_don_vi}.values()))

    rows = []
    for i, d in enumerate(ma_so):
        q = d["so_hieu"] if i % 2 == 0 else f"Văn bản {d['so_hieu']} nói về nội dung gì?"
        rows.append({"id": f"ms{i}", "type": "ma_so", "question": q, "answers": answers(d, by_pair)})
    for i, d in enumerate(tu_nhien):
        it = para.get(d["doc_id"][:8])
        if it and it.get("q"):
            rows.append({"id": f"tn{i}", "type": "tu_nhien", "question": it["q"], "answers": answers(d, by_pair)})
    for i, d in enumerate(co_don_vi):
        it = para.get(d["doc_id"][:8])
        if it and it.get("topic"):
            rows.append({"id": f"dv{i}", "type": "co_don_vi", "question": f"Văn bản của {d['_issuer']} về {it['topic']}",
                         "answers": answers(d, by_pair)})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    head = ["// Câu hỏi TỰ SINH từ metadata kho (src/eval/gen_questions.py), seed " + str(args.seed) +
            ": so sánh cấu hình, không thay bộ câu hỏi thật."]
    out.write_text("\n".join(head + [json.dumps(r, ensure_ascii=False) for r in rows]) + "\n", encoding="utf-8")
    print(f"Đã ghi {len(rows)} câu hỏi vào {out}: "
          + ", ".join(f"{t}={sum(r['type'] == t for r in rows)}" for t in ("ma_so", "tu_nhien", "co_don_vi")))


if __name__ == "__main__":
    main()
