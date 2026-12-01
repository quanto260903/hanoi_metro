"""
Hanoi Metro AI Agent - Đo chuẩn hóa Excel theo mẫu trên dữ liệu dựng từ metadata thật của kho.

Mỗi ca: file nguồn lộn xộn (cột xáo trộn, tên cột khác mẫu, ngày nhiều định dạng, cột nhiễu) + file mẫu, đáp án biết
trước. Ba mức khó theo tên cột nguồn: "tu_dien" (có trong config/excel/ten_cot.yaml), "dong_nghia" (đồng nghĩa chưa có
trong từ điển), "vo_nghia" (Cột 1, F3…: chỉ đoán được qua dữ liệu). Ba cấu hình ghép cột:
  quy_tac      tầng 1–3
  quy_tac_ai   tầng 1–4 (đề xuất)
  chi_ai       LLM ghép toàn bộ
Chỉ số: độ đúng ghép cột, số cột ghép SAI mà không bị đánh dấu cần xem (lỗi im lặng – nguy hiểm nhất),
độ đúng từng ô sau khi chuyển đổi, số dòng mất.

Chạy: python -m src.eval.excel_eval --out data/eval/ket_qua_excel.md
"""

import argparse
import io
import json
import random
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import openpyxl

from src.config import settings
from src.files import excel as xl

FIELDS = {"so_hieu": "Số hiệu", "ngay": "Ngày ban hành", "trich_yeu": "Trích yếu", "co_quan": "Cơ quan ban hành",
          "loai": "Loại văn bản", "nguoi_ky": "Người ký"}
HEADERS = {
    "tu_dien": {"so_hieu": ["Số văn bản", "Số ký hiệu", "Số VB"], "ngay": ["Ngày văn bản", "Ngày ký", "Ngày VB"],
                "trich_yeu": ["Nội dung", "Tên văn bản", "Về việc"], "co_quan": ["Nơi ban hành", "Cơ quan gửi", "Nơi gửi"],
                "loai": ["Loại VB", "Hình thức văn bản"], "nguoi_ky": ["Người duyệt", "Lãnh đạo ký"]},
    "dong_nghia": {"so_hieu": ["Số, ký hiệu VB", "Mã văn bản", "Số hiệu/ký hiệu VB"],
                   "ngay": ["Ngày phát hành", "Ban hành ngày", "Thời điểm ký"],
                   "trich_yeu": ["Tóm tắt nội dung", "Nội dung chính", "Tên tài liệu"],
                   "co_quan": ["Đơn vị phát hành", "Cơ quan soạn thảo", "Nơi phát hành"],
                   "loai": ["Thể loại", "Kiểu văn bản", "Phân loại VB"],
                   "nguoi_ky": ["Ký bởi", "Lãnh đạo phê duyệt", "Người phê duyệt ký"]},
}
NOISE = {"Mã lưu trữ": lambda r: f"LT-{r.randint(1, 99999):05d}", "Người nhập": lambda r: r.choice(["Lan", "Hùng", "Minh", "Thảo"]),
         "Số trang": lambda r: r.randint(1, 40)}
LOAI = {"QĐ": "Quyết định", "CV": "Công văn", "TB": "Thông báo", "BC": "Báo cáo", "TTr": "Tờ trình", "KH": "Kế hoạch",
        "GM": "Giấy mời"}


def fmt_date(d: date, r: random.Random):
    k = r.randrange(5)
    if k == 0:
        return datetime(d.year, d.month, d.day)
    return [f"{d.day:02d}/{d.month:02d}/{d.year}", f"{d.year}-{d.month:02d}-{d.day:02d}",
            f"ngày {d.day} tháng {d.month} năm {d.year}", f"{d.day}.{d.month}.{d.year}"][k - 1]


def load_records(db: Path) -> List[Dict]:
    c = sqlite3.connect(str(db))
    out = []
    for (raw,) in c.execute("SELECT meta_json FROM documents"):
        d = json.loads(raw)
        if d.get("so_hieu") and "/" in d["so_hieu"] and d.get("ngay_ban_hanh") and len(d.get("trich_yeu", "")) >= 20:
            y, m, dd = (int(x) for x in d["ngay_ban_hanh"].split("-"))
            out.append({"so_hieu": d["so_hieu"], "ngay": date(y, m, dd), "trich_yeu": d["trich_yeu"],
                        "co_quan": d.get("co_quan") or "", "loai": LOAI.get(d.get("loai_vb", ""), d.get("loai_vb", "")),
                        "nguoi_ky": d.get("nguoi_ky") or ""})
    return out


@dataclass
class Case:
    name: str
    level: str
    tpl_fields: List[str]                  # trường của từng cột mẫu (bỏ STT); "" = cột không có dữ liệu nguồn
    src_fields: List[str]                  # trường của từng cột nguồn; "~..." = cột nhiễu
    src_bytes: bytes
    tpl_bytes: bytes
    expected: List[Dict]                   # bản ghi gốc theo thứ tự dòng


def _book(rows: List[List]) -> bytes:
    wb = openpyxl.Workbook()
    for row in rows:
        wb.active.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def make_case(i: int, level: str, recs: List[Dict], r: random.Random, n_rows: int = 40) -> Case:
    fields = r.sample(list(FIELDS), r.randint(4, 6))
    tpl_fields = fields + [""]                                    # "Ghi chú": mẫu có, nguồn không có
    tpl_headers = ["STT"] + [FIELDS[f] for f in fields] + ["Ghi chú"]
    src_fields = fields + [f"~{n}" for n in r.sample(list(NOISE), 2)]
    r.shuffle(src_fields)
    if level == "vo_nghia":
        headers = [f"Cột {k + 1}" for k in range(len(src_fields))]
    else:
        headers = [r.choice(HEADERS[level][f]) if not f.startswith("~") else f[1:] for f in src_fields]
    rows = r.sample(recs, n_rows)
    body = []
    for rec in rows:
        line = []
        for f in src_fields:
            if f.startswith("~"):
                line.append(NOISE[f[1:]](r))
            elif f == "ngay":
                line.append(fmt_date(rec["ngay"], r))
            else:
                line.append(rec[f] or None)
        body.append(line)
    return Case(f"ca{i:02d}", level, tpl_fields, src_fields, _book([headers] + body), _book([tpl_headers]), rows)


@dataclass
class Score:
    cols: int = 0
    correct: int = 0
    flagged: int = 0
    silent_wrong: int = 0
    cells: int = 0
    cells_ok: int = 0
    rows_lost: int = 0
    llm_calls: int = 0
    seconds: float = 0.0
    wrong: List[str] = field(default_factory=list)


def plan_for(cfg: str, src: xl.Table, tpl: xl.Table, synonyms, complete) -> xl.MappingPlan:
    if cfg == "quy_tac":
        return xl.match_columns(src, tpl, synonyms)
    if cfg == "quy_tac_ai":
        return xl.match_columns(src, tpl, synonyms, xl.llm_proposer(complete, src))
    plan = xl.MappingPlan([xl.ColumnMatch(k, h, xl.header_kind(h)) for k, h in enumerate(tpl.headers)])
    for m in plan.matches:
        if m.kind == xl.STT:
            m.tier = 0
    rest = [m for m in plan.matches if m.tier is None]
    for tpl_i, j in xl.llm_proposer(complete, src)(rest, list(range(len(src.headers)))).items():
        plan.matches[tpl_i].src, plan.matches[tpl_i].tier = j, 4
    return plan


def score_case(case: Case, plan: xl.MappingPlan, src: xl.Table, tpl: xl.Table, s: Score) -> None:
    for m in plan.matches[1:]:                                     # bỏ STT
        want = case.tpl_fields[m.tpl - 1]
        got = case.src_fields[m.src] if m.src is not None else ""
        ok = got == want
        s.cols += 1
        s.correct += ok
        s.flagged += m.review
        if not ok:
            s.wrong.append(f"{case.name}/{case.level}: “{m.header}” ← {got or 'trống'} (đúng: {want or 'trống'}, tầng {m.tier})")
            if not m.review:
                s.silent_wrong += 1
    out, rep = xl.transform(src, case.tpl_bytes, tpl, plan)
    ws = openpyxl.load_workbook(io.BytesIO(out)).active
    rows = [[c.value for c in row] for row in ws.iter_rows(min_row=2)]
    s.rows_lost += len(case.expected) - len(rows)
    for rec, row in zip(case.expected, rows):
        for k, f in enumerate(case.tpl_fields, start=1):
            if not f:
                continue
            want, got = rec[f], row[k]
            if isinstance(got, datetime):
                got = got.date()
            s.cells += 1
            s.cells_ok += (got == want) or (not want and got is None)


def main() -> None:
    from src.agent.llm import create_chat_model
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/eval/ket_qua_excel.md")
    p.add_argument("--per-level", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261201)
    args = p.parse_args()
    r = random.Random(args.seed)
    recs = load_records(settings.retrieval.sqlite_path)
    cases = [make_case(i * 10 + k, lvl, recs, r) for i, lvl in enumerate(("tu_dien", "dong_nghia", "vo_nghia"))
             for k in range(args.per_level)]
    synonyms = xl.load_synonyms(settings.project_root / settings.agent.excel_columns_path)
    llm = create_chat_model()
    calls = {"n": 0}

    def complete(system: str, user: str) -> str:
        calls["n"] += 1
        return llm.complete(system, user, temperature=0)

    table: Dict[Tuple[str, str], Score] = {}
    for cfg in ("quy_tac", "quy_tac_ai", "chi_ai"):
        for case in cases:
            src, tpl = xl.read_table(case.src_bytes), xl.read_table(case.tpl_bytes)
            for key in ((cfg, case.level), (cfg, "TẤT CẢ")):
                table.setdefault(key, Score())
            before, t = calls["n"], time.perf_counter()
            plan = plan_for(cfg, src, tpl, synonyms, complete)
            spent = time.perf_counter() - t
            for key in ((cfg, case.level), (cfg, "TẤT CẢ")):
                s = table[key]
                s.llm_calls += calls["n"] - before
                s.seconds += spent
                score_case(case, plan, src, tpl, s)

    lines = [f"Đo chuẩn hóa Excel: {len(cases)} ca × 40 dòng, dựng từ metadata thật của kho (seed {args.seed}). "
             f"Mô hình: {settings.llm.model_name}.", "",
             "| Cấu hình | Mức khó | Cột | Ghép đúng | Đánh dấu cần xem | Sai im lặng | Ô đúng | Dòng mất | Lượt LLM | Thời gian ghép (s) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (cfg, lvl), s in table.items():
        lines.append(f"| {cfg} | {lvl} | {s.cols} | {s.correct / s.cols:.0%} | {s.flagged} | {s.silent_wrong} | "
                     f"{s.cells_ok / max(s.cells, 1):.1%} | {s.rows_lost} | {s.llm_calls} | {s.seconds:.1f} |")
    lines += ["", "Các cột ghép sai:"]
    for (cfg, lvl), s in table.items():
        if lvl == "TẤT CẢ":
            lines += [f"- [{cfg}] {w}" for w in s.wrong]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4 + len(table)]))


if __name__ == "__main__":
    main()
