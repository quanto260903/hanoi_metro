"""
Hanoi Metro AI Agent - So sánh bản đồ thực thể trên SQLite và MongoDB (không gọi API, không in nội dung văn bản).

  python -m src.map.bench that                     chép bản đồ thật (data/index.sqlite) sang hai kho thử rồi so sánh
  python -m src.map.bench gia --so 10000,100000    dữ liệu GIẢ nhiều cỡ: đo khi kho lớn lên
  thêm --giu để giữ kho thử (mặc định xóa sau khi đo); --mongo URI (mặc định mongodb://127.0.0.1:27017)

Cả hai kho thử chứa cùng dữ liệu tối thiểu của bản đồ (mã văn bản, năm, nhãn phòng, thực thể, cách viết, cạnh) —
chỉ mục thật không bị sửa. Kết quả chỉ gồm số đếm và thời gian, ghi ra data/map/bench/.

Đo bốn việc: (1) ĐÚNG — cùng câu hỏi, hai bên có ra cùng tập văn bản không; (2) NHANH — thời gian từng loại câu hỏi;
(3) SỬA — gộp thực thể trùng tốn bao nhiêu lần ghi; (4) NHẤT QUÁN — dừng giữa lúc gộp thì dữ liệu ra sao.
"""

import argparse
import json
import random
import sqlite3
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from src.map.lookup import EntityMap
from src.store.base import NGUON_AI, NGUON_LUAT, DocEntity, Entity, alias_key
from src.store.mongo_map import FaultInjected, MongoMapStore
from src.store.sqlite import SQLiteStore

DocBundle = Tuple[dict, Sequence[str], Sequence[DocEntity]]
EntBundle = Tuple[Entity, Sequence[Tuple[str, str, str, str]]]
_DOC_COLS = ("doc_id", "muc_mat", "nam", "loai_vb", "huong", "muc_nhay_cam", "trang_thai_hieu_luc")
COMPANY = "co_quan:DSHN"


# ====================================================================== nguồn dữ liệu
def read_real(index_path: Path) -> Tuple[List[DocBundle], List[EntBundle]]:
    """Đọc phần bản đồ của chỉ mục thật (chỉ các cột cần, không đọc nội dung văn bản)."""
    c = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    edges: Dict[str, List[DocEntity]] = {}
    for r in c.execute("SELECT * FROM doc_entities"):
        edges.setdefault(r["doc_id"], []).append(DocEntity(
            r["entity_id"], r["vai_tro"], r["chi_tiet"] or "", r["trang"], r["nguon"], r["do_tin_cay"] or "",
            r["phien_ban_bo_trich"] or "", r["nguoi_duyet"] or "", r["doc_id"]))
    access: Dict[str, List[str]] = {}
    for r in c.execute("SELECT doc_id, phong FROM doc_access"):
        access.setdefault(r[0], []).append(r[1])
    docs = [(dict(r), access.get(r["doc_id"], []), edges.get(r["doc_id"], []))
            for r in c.execute(f"SELECT {', '.join(_DOC_COLS)} FROM documents")]
    aliases: Dict[str, List[Tuple[str, str, str, str]]] = {}
    for r in c.execute("SELECT alias_fold, entity_id, alias, nguon, nguoi_duyet FROM entity_aliases"):
        aliases.setdefault(r[1], []).append((r[0], r[2] or "", r[3], r[4] or ""))
    ents = [(Entity(r["entity_id"], r["loai"], r["ten_chuan"], r["ma"] or "", r["cha_id"] or "", bool(r["con_hieu_luc"])),
             aliases.get(r["entity_id"], [])) for r in c.execute("SELECT * FROM entities")]
    c.close()
    return docs, ents


def fake(n: int, seed: int = 7) -> Tuple[Callable[[], Iterator[DocBundle]], List[EntBundle]]:
    """Dữ liệu GIẢ có hình dạng giống kho thật: cơ quan phân bố lệch (ít cơ quan có rất nhiều văn bản), tuyến → ga/dự án."""
    def ent(eid, loai, ten, cha="", extra=()):
        return (Entity(eid, loai, ten, "", cha), [(alias_key(a), a, NGUON_LUAT, "") for a in dict.fromkeys([ten, *extra])])

    ents: List[EntBundle] = [ent(COMPANY, "co_quan", "Công ty Đường sắt thử nghiệm")]
    tuyen = [f"tuyen:T{i}" for i in range(1, 4)]
    ga, du_an = [], []
    for i, t in enumerate(tuyen, 1):
        ents.append(ent(t, "tuyen", f"Tuyến thử {i}"))
        for g in range(1, 21):
            ga.append(f"dia_diem:G{i}_{g}")
            ents.append(ent(ga[-1], "dia_diem", f"Ga thử {i} số {g}", t))
        for a in range(1, 3):
            du_an.append(f"du_an:DA{i}_{a}")
            ents.append(ent(du_an[-1], "du_an", f"Dự án thử {i} gói {a}", t))
            du_an.append(f"du_an:DA{i}_{a}_con")
            ents.append(ent(du_an[-1], "du_an", f"Hạng mục thử {i} gói {a}", f"du_an:DA{i}_{a}"))
    don_vi = [f"don_vi:P{i:02d}" for i in range(1, 13)]
    for i, d in enumerate(don_vi, 1):
        ents.append(ent(d, "don_vi", f"Phòng thử nghiệm số {i}", COMPANY, [f"PTN{i:02d}"]))
    n_cq, n_ng = max(500, n // 10), max(100, n // 100)
    co_quan = [f"co_quan:auto-{i:07d}" for i in range(n_cq)]
    for i, e in enumerate(co_quan):
        ents.append(ent(e, "co_quan", f"Cơ quan giả {i}", "", [f"Sở giả {i}"] if i % 3 == 0 else []))
    nguoi = [f"nguoi:auto-{i:07d}" for i in range(n_ng)]
    for i, e in enumerate(nguoi):
        ents.append(ent(e, "nguoi", f"Người ký giả {i}"))
    linh_vuc = [f"linh_vuc:LV{i:02d}" for i in range(1, 18)]
    for i, e in enumerate(linh_vuc, 1):
        ents.append(ent(e, "linh_vuc", f"Lĩnh vực thử {i}"))

    def docs() -> Iterator[DocBundle]:
        rnd = random.Random(seed)

        def skew(pool):
            return pool[min(len(pool) - 1, int(len(pool) * rnd.random() ** 3))]

        for k in range(n):
            did = f"gia{k:08d}"
            seen, edges = set(), []

            def add(eid, role, nguon=NGUON_LUAT):
                if (eid, role) not in seen:
                    seen.add((eid, role))
                    edges.append(DocEntity(eid, role, "", rnd.randint(1, 5), nguon, doc_id=did))

            if rnd.random() < 0.4:
                add(rnd.choice(don_vi), "ban_hanh")
            else:
                add(skew(co_quan), "ban_hanh")
            for _ in range(rnd.randint(1, 3)):
                add(skew(co_quan) if rnd.random() < 0.6 else rnd.choice(don_vi), "noi_nhan")
            add(skew(nguoi), "nguoi_ky")
            if rnd.random() < 0.7:
                add(rnd.choice(linh_vuc), "linh_vuc_chinh", NGUON_AI)
            if rnd.random() < 0.5:
                add(rnd.choice(tuyen), "thuoc_tuyen")
            for _ in range(rnd.randint(0, 2)):
                add(rnd.choice(ga), "nhac_toi")
            if rnd.random() < 0.2:
                add(rnd.choice(du_an), "thuoc_du_an")
            if rnd.random() < 0.6:
                add(rnd.choice(don_vi), "chu_tri", NGUON_AI)
            row = {"doc_id": did, "muc_mat": 0, "nam": rnd.randint(2015, 2026), "loai_vb": rnd.choice(["CV", "QD", "TB", "BC"]),
                   "huong": rnd.choice(["den", "di", "noi_bo"]), "muc_nhay_cam": "M1", "trang_thai_hieu_luc": None}
            yield row, rnd.sample([d.split(":")[1] for d in don_vi], rnd.randint(1, 2)), edges

    return docs, ents


# ====================================================================== nạp vào hai kho
def load_sqlite(store: SQLiteStore, docs: Iterable[DocBundle], ents: Iterable[EntBundle], batch: int = 5000) -> None:
    c = sqlite3.connect(store.path)
    d_rows, a_rows, e_rows = [], [], []

    def flush():
        c.executemany("INSERT INTO documents (doc_id, muc_mat, nam, loai_vb, huong, muc_nhay_cam, trang_thai_hieu_luc, "
                      "meta_json) VALUES (?,?,?,?,?,?,?,'{}')", d_rows)
        c.executemany("INSERT OR IGNORE INTO doc_access VALUES (?,?)", a_rows)
        c.executemany("INSERT OR IGNORE INTO doc_entities VALUES (?,?,?,?,?,?,?,?,?)", e_rows)
        d_rows.clear(), a_rows.clear(), e_rows.clear()

    for e, aliases in ents:
        c.execute("INSERT INTO entities VALUES (?,?,?,?,?,?,?,datetime('now'))",
                  (e.entity_id, e.loai, e.ten_chuan, alias_key(e.ten_chuan), e.ma or None, e.cha_id or None, int(e.con_hieu_luc)))
        c.executemany("INSERT OR IGNORE INTO entity_aliases VALUES (?,?,?,?,?)",
                      [(f, e.entity_id, a, n, p or None) for f, a, n, p in aliases])
    for row, phong, edges in docs:
        d_rows.append(tuple(row.get(k) for k in _DOC_COLS))
        a_rows.extend((row["doc_id"], p) for p in phong)
        e_rows.extend((row["doc_id"], x.entity_id, x.vai_tro, x.chi_tiet or None, x.trang, x.nguon, x.do_tin_cay or None,
                       x.phien_ban_bo_trich or None, x.nguoi_duyet or None) for x in edges)
        if len(d_rows) >= batch:
            flush()
    flush()
    c.commit()
    c.close()


# ====================================================================== câu hỏi mẫu (chọn trên SQLite, chạy trên cả hai)
def _sample(sq: SQLiteStore, rnd: random.Random, per_band: int) -> dict:
    with sq._conn() as c:
        counts = c.execute("SELECT e.entity_id, e.loai, COUNT(de.doc_id) n FROM entities e JOIN doc_entities de "
                           "ON de.entity_id = e.entity_id WHERE e.con_hieu_luc = 1 AND e.entity_id != ? "
                           "GROUP BY e.entity_id ORDER BY n DESC", (COMPANY,)).fetchall()
        tuyen = [r[0] for r in c.execute("SELECT entity_id FROM entities WHERE loai IN ('tuyen', 'du_an') AND cha_id IS NULL "
                                         "OR loai = 'tuyen'")]
        issuers = [r[0] for r in c.execute("SELECT entity_id FROM doc_entities WHERE vai_tro = 'ban_hanh' "
                                           "GROUP BY entity_id HAVING COUNT(*) >= 3 ORDER BY COUNT(*) DESC LIMIT 300")]
        phong = [r[0] for r in c.execute("SELECT DISTINCT phong FROM doc_access")]
        aliases = [r[0] for r in c.execute("SELECT alias FROM entity_aliases WHERE alias IS NOT NULL AND alias != ''")]
        names = {r[0]: r[1] for r in c.execute("SELECT entity_id, ten_chuan FROM entities")}
    ids = [r[0] for r in counts]
    third = max(1, len(ids) // 3)
    bands = {"pho_bien": ids[:per_band], "vua": ids[third:third + per_band], "hiem": ids[-per_band:]}
    pick = lambda pool, k: rnd.sample(pool, min(k, len(pool))) if pool else []
    pairs = [(a, t) for a in pick(issuers, per_band) for t in pick(tuyen, 1)]
    return {"bands": bands, "tuyen": tuyen, "issuers": pick(issuers, per_band), "phong": phong,
            "aliases": pick(aliases, per_band * 2), "pairs": pairs, "names": names}


def _complex_sqlite(sq: SQLiteStore, issuer: str, root: str, phong: Sequence[str], nam: int) -> set:
    """Một câu SQL: do `issuer` ban hành VÀ thuộc `root` (gồm thực thể con) VÀ phòng được xem VÀ từ năm `nam`."""
    sql = ("WITH RECURSIVE cay(id, tang) AS (SELECT ?, 0 UNION SELECT e.entity_id, cay.tang + 1 FROM entities e "
           "JOIN cay ON e.cha_id = cay.id WHERE e.con_hieu_luc = 1 AND cay.tang < 5) "
           "SELECT d.doc_id FROM doc_entities x JOIN documents d ON d.doc_id = x.doc_id "
           "WHERE x.entity_id = ? AND x.vai_tro = 'ban_hanh' AND d.nam >= ? "
           "AND EXISTS (SELECT 1 FROM doc_entities y WHERE y.doc_id = x.doc_id AND y.entity_id IN (SELECT id FROM cay)) "
           f"AND EXISTS (SELECT 1 FROM doc_access a WHERE a.doc_id = x.doc_id AND a.phong IN ({','.join('?' * len(phong))}))")
    with sq._conn() as c:
        return {r[0] for r in c.execute(sql, [root, issuer, nam, *phong])}


def _complex_mongo(mg: MongoMapStore, issuer: str, root: str, phong: Sequence[str], nam: int) -> set:
    ids = mg.expand([root])
    q = {"nam": {"$gte": nam}, "phong": {"$in": list(phong)},
         "$and": [{"thuc_the": {"$elemMatch": {"e": issuer, "r": "ban_hanh"}}}, {"thuc_the.e": {"$in": ids}}]}
    return {d["_id"] for d in mg.docs.find(q, {"_id": 1})}


def _norm(res) -> object:
    if isinstance(res, dict):
        return {k: sorted(v) if isinstance(v, list) else v for k, v in res.items()}
    if isinstance(res, list):
        return sorted(map(tuple, res)) if res and isinstance(res[0], (tuple, list)) else sorted(res)
    if isinstance(res, set):
        return sorted(res)
    return res


def _ms(xs: List[float]) -> dict:
    xs = sorted(xs)
    return {"so_lan": len(xs), "trung_vi_ms": round(statistics.median(xs) * 1000, 3),
            "p95_ms": round(xs[min(len(xs) - 1, int(len(xs) * 0.95))] * 1000, 3)} if xs else {}


def workload(sq: SQLiteStore, mg: MongoMapStore, per_band: int, seed: int) -> dict:
    rnd = random.Random(seed)
    s = _sample(sq, rnd, per_band)
    nam = 2020
    cases: Dict[str, List[Tuple[Callable, Callable]]] = {k: [] for k in (
        "mot_thuc_the_pho_bien", "mot_thuc_the_vua", "mot_thuc_the_hiem", "theo_vai_tro_ban_hanh", "tuyen_gom_cap_con",
        "loc_theo_quyen", "giao_hai_thuc_the", "cau_phuc_tap_mot_lenh", "dem_theo_vai_tro", "tim_ten", "tai_bo_nhan_ten",
        "tu_cau_hoi_den_van_ban")}
    for band, key in (("pho_bien", "mot_thuc_the_pho_bien"), ("vua", "mot_thuc_the_vua"), ("hiem", "mot_thuc_the_hiem")):
        for e in s["bands"][band]:
            cases[key].append((lambda st, e=e: st.docs_for_entities([e]),) * 2)
            cases["dem_theo_vai_tro"].append((lambda st, e=e: st.entity_doc_counts(e),) * 2)
    for e in s["issuers"]:
        cases["theo_vai_tro_ban_hanh"].append((lambda st, e=e: st.docs_for_entities([e], ["ban_hanh"]),) * 2)
        ph = rnd.sample(s["phong"], min(2, len(s["phong"]))) if s["phong"] else []
        cases["loc_theo_quyen"].append((lambda st, e=e, ph=ph: st.docs_for_entities([e], phong=ph),) * 2)
    for t in s["tuyen"]:
        cases["tuyen_gom_cap_con"].append((lambda st, t=t: st.docs_for_entities([t]),) * 2)
    for a, t in s["pairs"]:
        inter = lambda st, a=a, t=t: set(st.docs_for_entities([a], ["ban_hanh"])) & set(st.docs_for_entities([t]))
        cases["giao_hai_thuc_the"].append((inter, inter))
        ph = rnd.sample(s["phong"], min(3, len(s["phong"]))) if s["phong"] else []
        cases["cau_phuc_tap_mot_lenh"].append((lambda st, a=a, t=t, ph=ph: _complex_sqlite(st, a, t, ph, nam),
                                               lambda st, a=a, t=t, ph=ph: _complex_mongo(st, a, t, ph, nam)))
    for al in s["aliases"]:
        cases["tim_ten"].append((lambda st, al=al: st.find_entities(al),) * 2)
    for _ in range(5):
        cases["tai_bo_nhan_ten"].append((lambda st: st.entity_aliases(),) * 2)
    maps = {"sqlite": EntityMap(sq, COMPANY, reload_seconds=1e9), "mongo": EntityMap(mg, COMPANY, reload_seconds=1e9)}
    maps["sqlite"].matcher(), maps["mongo"].matcher()
    for a, t in s["pairs"]:
        q = f"văn bản do {s['names'][a]} ban hành liên quan {s['names'][t]}"   # câu hỏi chỉ giữ trong bộ nhớ
        cases["tu_cau_hoi_den_van_ban"].append(
            (lambda st, q=q: sorted((maps["sqlite"].scope(q) or _Empty()).doc_ids),
             lambda st, q=q: sorted((maps["mongo"].scope(q) or _Empty()).doc_ids)))

    out = {}
    for key, items in cases.items():
        t_sq, t_mg, wrong, sizes = [], [], 0, []
        for f_sq, f_mg in items:
            f_sq(sq), f_mg(mg)                                     # chạy làm nóng
            t0 = time.perf_counter(); r_sq = f_sq(sq); t_sq.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); r_mg = f_mg(mg); t_mg.append(time.perf_counter() - t0)
            wrong += _norm(r_sq) != _norm(r_mg)
            sizes.append(len(r_sq))
        if items:
            out[key] = {"so_cau": len(items), "lech": wrong, "so_kq_trung_vi": statistics.median(sizes),
                        "sqlite": _ms(t_sq), "mongo": _ms(t_mg)}
    return out


class _Empty:
    doc_ids: set = set()


# ====================================================================== sửa và nhất quán
def _merge_pairs(sq: SQLiteStore, k: int, rnd: random.Random) -> List[Tuple[str, str]]:
    with sq._conn() as c:
        ids = [r[0] for r in c.execute(
            "SELECT de.entity_id FROM doc_entities de JOIN entities e ON e.entity_id = de.entity_id "
            "WHERE e.loai = 'co_quan' AND e.entity_id LIKE '%:auto-%' AND e.con_hieu_luc = 1 "
            "GROUP BY de.entity_id HAVING COUNT(*) >= 2 ORDER BY COUNT(*) DESC LIMIT 400")]
    rnd.shuffle(ids)
    return [(ids[i], ids[i + 1]) for i in range(0, min(len(ids) - 1, 2 * k), 2)]


def writes(sq: SQLiteStore, mg: MongoMapStore, seed: int, n_set: int = 300, n_merge: int = 10) -> dict:
    rnd = random.Random(seed + 1)
    out: dict = {}
    with sq._conn() as c:
        ids = [r[0] for r in c.execute("SELECT DISTINCT doc_id FROM doc_entities LIMIT ?", (n_set,))]
    t_sq, t_mg = [], []
    for d in ids:
        edges = [e for e in sq.doc_entities([d]) if e.nguon == NGUON_LUAT]
        t0 = time.perf_counter(); sq.set_doc_entities(d, edges, NGUON_LUAT); t_sq.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); mg.set_doc_entities(d, edges, NGUON_LUAT); t_mg.append(time.perf_counter() - t0)
    out["ghi_lai_canh_mot_van_ban"] = {"sqlite": _ms(t_sq), "mongo": _ms(t_mg)}

    pairs = _merge_pairs(sq, n_merge + 2, rnd)
    merge, fault = pairs[:n_merge], pairs[n_merge:n_merge + 2]
    w_sq, w_mg, t_sq, t_mg, wrong = [], [], [], [], 0
    for src, dst in merge:
        t0 = time.perf_counter(); w_sq.append(sq.merge_entities(src, dst, "bench")); t_sq.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); w_mg.append(mg.merge_entities(src, dst, "bench")); t_mg.append(time.perf_counter() - t0)
        wrong += _norm(sq.docs_for_entities([dst])) != _norm(mg.docs_for_entities([dst]))
        wrong += _norm(sq.find_entities(sq_alias(sq, dst))) != _norm(mg.find_entities(sq_alias(sq, dst)))
    out["gop_thuc_the"] = {"so_lan_gop": len(merge), "lech_sau_gop": wrong,
                           "sqlite": {**_ms(t_sq), "ban_ghi_phai_ghi_trung_vi": statistics.median(w_sq) if w_sq else 0},
                           "mongo": {**_ms(t_mg), "ban_ghi_phai_ghi_trung_vi": statistics.median(w_mg) if w_mg else 0}}
    if fault:
        out["dung_giua_luc_gop"] = fault_test(sq, mg, *fault[0])
    return out


def sq_alias(sq: SQLiteStore, eid: str) -> str:
    with sq._conn() as c:
        r = c.execute("SELECT alias FROM entity_aliases WHERE entity_id = ? LIMIT 1", (eid,)).fetchone()
    return r[0] if r else ""


class _FaultyConn:
    """Bọc kết nối SQLite: lệnh cuối của bước gộp (ngừng hiệu lực thực thể nguồn) ném lỗi giả lập."""

    def __init__(self, c):
        self._c = c

    def execute(self, sql, *a):
        if sql.startswith("UPDATE entities SET con_hieu_luc = 0"):
            raise FaultInjected("ngung_hieu_luc")
        return self._c.execute(sql, *a)

    def __getattr__(self, name):
        return getattr(self._c, name)


def _state(st, src: str, dst: str) -> dict:
    return {"van_ban_con_tro_nguon": len(st.docs_for_entities([src], descendants=False)),
            "van_ban_tro_dich": len(st.docs_for_entities([dst], descendants=False)),
            "nguon_con_hieu_luc": src in st.entities([src]),
            "nguon_con_cach_viet": any(e == src for _, e in st.entity_aliases())}


def fault_test(sq: SQLiteStore, mg: MongoMapStore, src: str, dst: str) -> dict:
    before = _state(sq, src, dst)
    orig = sq._conn

    @contextmanager
    def faulty():
        with orig() as c:
            yield _FaultyConn(c)

    sq._conn = faulty
    try:
        sq.merge_entities(src, dst, "bench")
    except FaultInjected:
        pass
    finally:
        sq._conn = orig
    mg.fault_step = "giua_canh"
    try:
        mg.merge_entities(src, dst, "bench")
    except FaultInjected:
        pass
    finally:
        mg.fault_step = None
    return {"truoc": before, "sqlite_sau_loi": _state(sq, src, dst), "mongo_sau_loi": _state(mg, src, dst),
            "ghi_chu": "SQLite: lỗi ở lệnh cuối của bước gộp. MongoDB: lỗi sau khi đã ghi một nửa số văn bản."}


# ====================================================================== chạy
def run_one(label: str, docs_fn: Callable[[], Iterable[DocBundle]], ents: List[EntBundle], work_dir: Path,
            mongo_uri: str, per_band: int, keep: bool, seed: int = 11) -> dict:
    db_path = work_dir / f"ban_do_{label}.sqlite"
    for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        p.unlink(missing_ok=True)
    sq = SQLiteStore(db_path)
    mg = MongoMapStore(mongo_uri, f"hm_bench_{label}")
    mg.drop()
    mg = MongoMapStore(mongo_uri, f"hm_bench_{label}")
    res: dict = {"nhan": label}
    t0 = time.perf_counter(); load_sqlite(sq, docs_fn(), ents); res["nap_sqlite_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter(); mg.load(docs_fn(), ents); res["nap_mongo_s"] = round(time.perf_counter() - t0, 2)
    st_sq, st_mg = sq.map_stats(), mg.map_stats()
    res["quy_mo"] = {"van_ban": st_sq["van_ban"]["co_canh"], "thuc_the": sum(st_sq["thuc_the"].values()),
                     "canh": sum(st_sq["canh"].values()), "thong_ke_hai_ben_khop": st_sq == st_mg}
    with sq._conn() as c:
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    res["dung_luong_mb"] = {"sqlite": round(db_path.stat().st_size / 2**20, 1),
                            "mongo": {k: round(v / 2**20, 1) for k, v in mg.storage_bytes().items()}}
    print(f"[{label}] đã nạp: {res['quy_mo']}", flush=True)
    res["cau_hoi"] = workload(sq, mg, per_band, seed)
    print(f"[{label}] xong phần câu hỏi", flush=True)
    res["sua_du_lieu"] = writes(sq, mg, seed)
    if not keep:
        mg.drop()
        for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
            p.unlink(missing_ok=True)
    return res


def _print(res: dict) -> None:
    print(f"\n== {res['nhan']}: {res['quy_mo']} | nạp SQLite {res['nap_sqlite_s']}s, MongoDB {res['nap_mongo_s']}s "
          f"| dung lượng {res['dung_luong_mb']}")
    print(f"{'loại câu hỏi':28} {'số':>4} {'lệch':>4} {'SQLite tv/p95 ms':>20} {'MongoDB tv/p95 ms':>20}")
    for k, v in res["cau_hoi"].items():
        a, b = v["sqlite"], v["mongo"]
        print(f"{k:28} {v['so_cau']:>4} {v['lech']:>4} {a['trung_vi_ms']:>10}/{a['p95_ms']:<9} {b['trung_vi_ms']:>10}/{b['p95_ms']:<9}")
    print(json.dumps(res["sua_du_lieu"], ensure_ascii=False, indent=1))


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="So sánh bản đồ thực thể SQLite / MongoDB")
    ap.add_argument("kieu", choices=["that", "gia"])
    ap.add_argument("--so", default="10000,100000", help="cỡ dữ liệu giả, cách nhau dấu phẩy")
    ap.add_argument("--mau", type=int, default=30, help="số thực thể mỗi nhóm câu hỏi")
    ap.add_argument("--mongo", default="mongodb://127.0.0.1:27017")
    ap.add_argument("--giu", action="store_true")
    args = ap.parse_args(argv)

    from src.config import settings
    work = settings.project_root / "data" / "map" / "bench"
    work.mkdir(parents=True, exist_ok=True)
    results = []
    if args.kieu == "that":
        idx = Path(settings.retrieval.sqlite_path)
        idx = idx if idx.is_absolute() else settings.project_root / idx
        docs, ents = read_real(idx)
        results.append(run_one("that", lambda: iter(docs), ents, work, args.mongo, args.mau, args.giu))
    else:
        for n in (int(x) for x in args.so.split(",")):
            docs_fn, ents = fake(n)
            results.append(run_one(f"gia_{n}", docs_fn, ents, work, args.mongo, args.mau, args.giu))
    for r in results:
        _print(r)
    out = work / f"ket_qua_{args.kieu}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nĐã ghi {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
