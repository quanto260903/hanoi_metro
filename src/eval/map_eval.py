"""
Hanoi Metro AI Agent - Đo bước BẢN ĐỒ (đổi tên đơn vị/cơ quan trong câu hỏi thành phạm vi văn bản) theo 3 phương án,
cùng dữ liệu thật (data/index.sqlite), cùng bộ câu hỏi:

  SQL     hiện tại: bảng tên gọi nạp vào bộ nhớ (khớp dài nhất sau khi bỏ dấu) + cạnh văn bản–thực thể trong SQLite
  NoSQL   cùng thuật toán, dữ liệu bản đồ nằm trong MongoDB (src/store/mongo_map.py)
  Vector  nhận tên bằng độ gần nghĩa bge-m3: so câu hỏi (V1: cả câu; V2: từng cụm 1–6 chữ) với vector của mọi tên gọi,
          lấy tên gần nhất nếu điểm ≥ ngưỡng; ngưỡng chọn SAU KHI ĐO sao cho đúng nhiều nhất (có lợi cho vector)

Ba phép đo:
  A. Nhận đúng thực thể – câu có tên thật (đúng tên gọi, và dạng không dấu) + câu KHÔNG có thực thể nào trong danh mục
     (chủ đề chung, tên công ty lạ): đúng / nhận nhầm thực thể khác / bỏ sót / báo nhầm có thực thể
  B. Tìm văn bản đầu–cuối – 60 câu "Văn bản của <đơn vị> về <chủ đề>" (data/eval/auto_questions.jsonl, đáp án là văn
     bản thật): Recall@5/10, MRR khi bước bản đồ dùng SQL / vector / không dùng bản đồ
  C. NoSQL: cùng tập văn bản với SQL không, và nhanh chậm thế nào

Chạy (cần Qdrant + Ollama bge-m3; NoSQL cần MongoDB, mặc định một container tạm ở cổng 27018):
  python -m src.eval.map_eval --mongo mongodb://127.0.0.1:27018 --out data/eval/ket_qua_ban_do.md
"""

import argparse
import json
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.config import settings
from src.map.lookup import EntityMap, MapScope, _NOISE_TYPES
from src.store.base import alias_key
from src.text.normalize import fold

COMPANY = "co_quan:DSHN"
NAMED_TYPES = ("co_quan", "don_vi", "tuyen", "du_an", "dia_diem")
POS_TEMPLATES = ["Văn bản của {a} về kế hoạch thực hiện năm 2025", "{a} đã gửi những công văn nào trong tháng này",
                 "Tìm tờ trình gửi {a}", "Có thông báo nào liên quan đến {a} không", "Báo cáo của {a} về tiến độ công việc",
                 "Những quyết định nào nhắc tới {a}"]
NEGATIVES = [
    "Quy định về an toàn chạy tàu là gì", "Tìm văn bản hướng dẫn quyết toán kinh phí bảo trì", "Kế hoạch đào tạo nhân viên mới năm 2025",
    "Văn bản nào nói về phòng cháy chữa cháy tại nhà ga", "Báo cáo sự cố thang cuốn tháng trước", "Quy trình mua sắm thiết bị văn phòng",
    "Hướng dẫn chấm công và tính lương", "Thông báo nghỉ lễ Quốc khánh", "Kế hoạch diễn tập ứng phó sự cố", "Văn bản về chuyển đổi số",
    "Tìm biên bản nghiệm thu hệ thống điện", "Quy chế chi tiêu nội bộ mới nhất", "Đề xuất sửa chữa mái che nhà ga", "Văn bản về vé tháng học sinh",
    "Kết quả kiểm tra chất lượng nước uống", "Hợp đồng với Công ty SAMAN về bảo trì", "Văn bản gửi Công ty Hưng Thịnh Phát",
    "Liên danh ABC – XYZ đã nộp hồ sơ chưa", "Công văn của Tập đoàn Minh Long về cung cấp vật tư", "Báo cáo của Công ty CP Kỹ thuật Nam Việt",
    "Đề nghị của Công ty TNHH Thương mại Sao Mai", "Văn bản trao đổi với Ngân hàng Phương Đông", "Thư mời của Hiệp hội Vận tải Bắc Bộ",
    "Tìm văn bản của Công ty Đức Thành về camera", "Hồ sơ dự thầu của Công ty Tân Phú Hưng", "Quy định về đồng phục nhân viên",
    "Kế hoạch bảo dưỡng định kỳ hệ thống điều hòa", "Văn bản về tiết kiệm năng lượng", "Hướng dẫn sử dụng phần mềm quản lý văn bản",
    "Thông báo tuyển dụng kỹ sư", "Văn bản về khen thưởng cuối năm", "Báo cáo tổng kết công tác công đoàn", "Kế hoạch kiểm kê tài sản cuối năm",
    "Quy trình xử lý khiếu nại hành khách", "Văn bản về bảo hiểm xã hội cho người lao động", "Công văn của Công ty Hòa Bình Xanh",
    "Đề xuất của Công ty Việt Tiến Phát", "Báo giá của Công ty Ánh Dương", "Tìm hợp đồng với Công ty Kim Long", "Văn bản của Công ty Hoàng Gia Phát"]


# ---------------------------------------------------------------------- phương án vector
class VectorMap:
    """Nhận tên thực thể bằng độ gần nghĩa: vector bge-m3 của mọi tên gọi (cùng tập tên gọi phương án SQL dùng)."""

    def __init__(self, sql_map: EntityMap, spans: bool, tau: float = 0.0):
        from src.indexing.embedder import HybridEmbedder
        self.sql_map, self.spans, self.tau = sql_map, spans, tau
        self.emb = HybridEmbedder(strict=True)
        rows = [(a, e) for a, e in sql_map.store.entity_aliases()
                if e != COMPANY and not (e.split(":", 1)[0] in _NOISE_TYPES)]
        # vector mã hóa tên gọi GỐC có dấu ("Xí nghiệp Vận hành Tuyến 2A"), không phải dạng đã bỏ dấu
        import sqlite3
        con = sqlite3.connect(str(settings.retrieval.sqlite_path))
        names = {(f, e): a for a, f, e in con.execute("SELECT alias, alias_fold, entity_id FROM entity_aliases") if a}
        names.update({(alias_key(t), e): t for e, t in con.execute("SELECT entity_id, ten_chuan FROM entities")})
        con.close()
        self.keys = [a for a, _ in rows]
        self.eids = [e for _, e in rows]
        texts = [names.get((a, e), a) for a, e in rows]
        vecs = []
        for i in range(0, len(texts), 64):
            vecs += self.emb.encode_dense_api(texts[i:i + 64])
        m = np.array(vecs, dtype=np.float32)
        self.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)

    def _candidates(self, text: str) -> List[str]:
        if not self.spans:
            return [text]
        w = text.split()
        return list(dict.fromkeys(" ".join(w[i:j]) for i in range(len(w)) for j in range(i + 1, min(i + 6, len(w)) + 1)))

    def best(self, text: str) -> Tuple[float, str, str]:
        """→ (điểm, entity_id, tên gọi) gần nhất."""
        cands = self._candidates(text)
        q = np.array(self.emb.encode_dense_api(cands), dtype=np.float32)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        sims = q @ self.matrix.T
        i, j = np.unravel_index(int(np.argmax(sims)), sims.shape)
        return float(sims[i, j]), self.eids[j], self.keys[j]

    def scope(self, text: str) -> Optional[MapScope]:
        score, eid, key = self.best(text)
        if score < self.tau:
            return None
        entities = self.sql_map.store.entities([eid])
        return self.sql_map._scope_sql([(eid, key, None)], entities) if eid in entities else None


# ---------------------------------------------------------------------- bộ câu hỏi
@dataclass
class Case:
    text: str
    truth: Set[str]                 # rỗng = câu không có thực thể nào trong danh mục
    kind: str                       # ten_goi | khong_dau | khong_co


def build_cases(store, seed: int) -> List[Case]:
    r = random.Random(seed)
    import sqlite3
    c = sqlite3.connect(str(settings.retrieval.sqlite_path))
    rows = c.execute("SELECT a.alias, a.alias_fold, a.entity_id FROM entity_aliases a JOIN entities e ON e.entity_id = a.entity_id "
                     f"WHERE e.loai IN ({','.join('?' * len(NAMED_TYPES))}) AND a.entity_id NOT LIKE '%auto-%' "
                     "AND a.entity_id != ?", (*NAMED_TYPES, COMPANY)).fetchall()
    by_fold: Dict[str, Set[str]] = {}
    for _, f, e in c.execute("SELECT alias, alias_fold, entity_id FROM entity_aliases"):
        by_fold.setdefault(f, set()).add(e)
    cases = []
    for alias, f, eid in rows:
        name = alias or f
        if len(alias_key(name).replace(" ", "")) < 3:
            continue
        cases.append(Case(r.choice(POS_TEMPLATES).format(a=name), by_fold.get(f, {eid}), "ten_goi"))
    for case in r.sample(cases, min(40, len(cases))):
        cases.append(Case(fold(case.text), case.truth, "khong_dau"))
    cases += [Case(t, set(), "khong_co") for t in NEGATIVES]
    return cases


@dataclass
class Tally:
    n: int = 0
    dung: int = 0
    nham: int = 0
    sot: int = 0
    bao_nham: int = 0
    ms: List[float] = field(default_factory=list)

    def add(self, truth: Set[str], got: Set[str], ms: float) -> None:
        self.n += 1
        self.ms.append(ms)
        if not truth:
            self.dung += not got
            self.bao_nham += bool(got)
        elif got & truth:
            self.dung += 1
        elif got:
            self.nham += 1
        else:
            self.sot += 1


def sql_entities(m: EntityMap, text: str) -> Set[str]:
    return {eid for eid, _, _ in m.resolve(text)}


def p95(xs: Sequence[float]) -> float:
    return statistics.quantiles(xs, n=20)[-1] if len(xs) > 1 else (xs[0] if xs else 0.0)


def main() -> None:
    import logging
    logging.disable(logging.WARNING)
    from src.runtime import build_runtime
    from src.eval.bakeoff import first_hit, load_questions
    ap = argparse.ArgumentParser()
    ap.add_argument("--mongo", default="mongodb://127.0.0.1:27018")
    ap.add_argument("--out", default="data/eval/ket_qua_ban_do.md")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    rt = build_runtime()
    sql = rt.entity_map
    cases = build_cases(rt.store, args.seed)
    print(f"{len(cases)} câu: " + ", ".join(f"{k}={sum(c.kind == k for c in cases)}" for k in ("ten_goi", "khong_dau", "khong_co")))

    # ----- A. nhận thực thể
    lines: List[str] = []
    res: Dict[str, Dict[str, Tally]] = {}

    def run(name: str, fn) -> None:
        per = res.setdefault(name, {})
        for c in cases:
            t = time.perf_counter()
            got = fn(c.text)
            ms = (time.perf_counter() - t) * 1000
            for key in (c.kind, "TẤT CẢ"):
                per.setdefault(key, Tally()).add(c.truth, got, ms)

    sql.matcher()
    run("SQL (đang dùng)", lambda t: sql_entities(sql, t))

    vec_scores: Dict[str, List[Tuple[float, str, Case]]] = {}
    for label, spans in (("Vector V1 (cả câu)", False), ("Vector V2 (từng cụm 1–6 chữ)", True)):
        vm = VectorMap(sql, spans)
        rows = []
        for c in cases:
            t = time.perf_counter()
            score, eid, _ = vm.best(c.text)
            rows.append((score, eid, c, (time.perf_counter() - t) * 1000))
        # ngưỡng tốt nhất cho chính bộ câu này (lợi thế cho vector)
        best_tau, best_ok = 0.0, -1
        for tau in sorted({round(s, 3) for s, _, _, _ in rows}):
            ok = sum(((s >= tau and e in c.truth) or (s < tau and not c.truth)) for s, e, c, _ in rows)
            if ok > best_ok:
                best_tau, best_ok = tau, ok
        per = res.setdefault(f"{label}, ngưỡng {best_tau:.3f}", {})
        for s, e, c, ms in rows:
            for key in (c.kind, "TẤT CẢ"):
                per.setdefault(key, Tally()).add(c.truth, {e} if s >= best_tau else set(), ms)
        vec_scores[label] = (vm, best_tau, rows)

    lines += [f"## A. Nhận đúng thực thể ({len(cases)} câu)", "",
              "| Phương án | Loại câu | Số câu | Đúng | Nhận nhầm thực thể khác | Bỏ sót | Báo có khi không có | p95 (ms) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, per in res.items():
        for key in ("ten_goi", "khong_dau", "khong_co", "TẤT CẢ"):
            t = per.get(key)
            if t:
                lines.append(f"| {name} | {key} | {t.n} | {t.dung / t.n:.0%} | {t.nham} | {t.sot} | {t.bao_nham} | {p95(t.ms):.1f} |")

    # ----- C. NoSQL: cùng thuật toán, dữ liệu trong MongoDB
    from src.map.bench import read_real
    from src.store.mongo_map import MongoMapStore
    mongo = MongoMapStore(args.mongo, db="hm_do_ban_do")
    mongo.drop()
    docs, ents = read_real(settings.retrieval.sqlite_path)
    t = time.perf_counter()
    mongo.load(docs, ents)
    mongo.ensure_indexes()
    load_s = time.perf_counter() - t
    mmap = EntityMap(mongo)
    mmap.matcher()
    same, diff, ms_sql, ms_mongo = 0, 0, [], []
    for c in cases:
        t = time.perf_counter(); a = sql.scope(c.text); ms_sql.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); b = mmap.scope(c.text); ms_mongo.append((time.perf_counter() - t) * 1000)
        sa = (a.doc_ids, a.too_broad) if a else None
        sb = (b.doc_ids, b.too_broad) if b else None
        same += sa == sb
        diff += sa != sb
    lines += ["", "## C. NoSQL (MongoDB) so với SQL (SQLite): cùng thuật toán, cùng dữ liệu", "",
              f"Nạp bản đồ vào MongoDB: {load_s:.1f} s. Phạm vi văn bản giống hệt SQL ở {same}/{same + diff} câu.", "",
              "| Kho | Thời gian tra bản đồ trung vị (ms) | p95 (ms) |", "|---|---:|---:|",
              f"| SQLite | {statistics.median(ms_sql):.1f} | {p95(ms_sql):.1f} |",
              f"| MongoDB | {statistics.median(ms_mongo):.1f} | {p95(ms_mongo):.1f} |"]

    # ----- B. tìm văn bản đầu–cuối trên câu có tên đơn vị
    qs = [q for q in load_questions(Path("data/eval/auto_questions.jsonl")) if q.type == "co_don_vi"]
    vm2, tau2, _ = vec_scores["Vector V2 (từng cụm 1–6 chữ)"]
    vm2.tau = tau2
    configs = {"Không dùng bản đồ": None, "Bản đồ SQL (đang dùng)": sql, f"Bản đồ vector V2 (ngưỡng {tau2:.3f})": vm2}
    lines += ["", f"## B. Tìm văn bản đầu–cuối ({len(qs)} câu có tên đơn vị, đáp án là văn bản thật)", "",
              "| Bước bản đồ | Recall@5 | Recall@10 | MRR | Câu bản đồ thu hẹp được | p95 cả lượt tìm (ms) |",
              "|---|---:|---:|---:|---:|---:|"]
    engine = rt.engine
    saved = engine.entity_map
    for name, m in configs.items():
        engine.entity_map = m
        h5 = h10 = rr = scoped = 0
        lat = []
        for q in qs:
            out = engine.search(q.question, k=10)
            pos = first_hit(out.evidence, q.answers)
            h5 += bool(pos and pos <= 5)
            h10 += bool(pos and pos <= 10)
            rr += 1 / pos if pos else 0
            scoped += bool(out.map_scope and out.map_scope.doc_ids)
            lat.append(out.latency_ms)
        n = len(qs)
        lines.append(f"| {name} | {h5 / n:.0%} | {h10 / n:.0%} | {rr / n:.3f} | {scoped}/{n} | {p95(lat):.0f} |")
    engine.entity_map = saved
    mongo.drop()

    head = [f"# Đo bước bản đồ: SQL, NoSQL, vector ({time.strftime('%d/%m/%Y')})", "",
            "Dữ liệu thật: data/index.sqlite (2.915 văn bản). Vector: bge-m3 qua Ollama. Ngưỡng vector được chọn sau khi đo "
            "để đúng nhiều nhất trên chính bộ câu này, nên kết quả vector là mức tốt nhất có thể.", ""]
    Path(args.out).write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
