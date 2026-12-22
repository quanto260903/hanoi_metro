"""
Hanoi Metro AI Agent - SQLite Keyword Branch & Document Store (môi trường thử nghiệm).
Cùng giao diện với nhánh PostgreSQL: FTS5 (BM25, bỏ dấu) cho toàn văn, bảng mã riêng để khớp chính xác
số hiệu/mã thiết bị, so khớp gần đúng số hiệu gõ thiếu/sai, liệt kê đầy đủ theo metadata.
Đề xuất xếp SQLite FTS5 vào loại "chỉ dùng thử nghiệm" (một luồng ghi, không phân quyền) — khi triển khai
nhiều người dùng, đặt KEYWORD_BACKEND=postgres.
"""

import difflib
import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from src.indexing.models import Chunk, DocRecord, ParentSection
from src.store.base import (NGUON_DUYET, NGUON_LUAT, DocEntity, DocField, DocRelation, DocTask, Entity, Filters,
                            ParsedQuery, Ranked, alias_key, nguon_rank)
from src.text.codes import normalize_code
from src.text.normalize import content_terms, fold

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, source_file TEXT, so_hieu TEXT, so_hieu_norm TEXT, ngay_ban_hanh TEXT,
    nam INTEGER, loai_vb TEXT, don_vi TEXT, ho_so TEXT, lang TEXT, pair_id TEXT, muc_mat INTEGER DEFAULT 0,
    meta_fold TEXT, meta_json TEXT NOT NULL, chunker_version TEXT, indexed_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_documents_date ON documents (ngay_ban_hanh, loai_vb);
CREATE TABLE IF NOT EXISTS parents (
    parent_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, breadcrumb TEXT, text TEXT, page_from INTEGER, page_to INTEGER
);
CREATE INDEX IF NOT EXISTS ix_parents_doc ON parents (doc_id);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, parent_id TEXT, seq INTEGER, page_from INTEGER, page_to INTEGER,
    breadcrumb TEXT, context TEXT, text TEXT, search_text TEXT, codes_json TEXT, is_table INTEGER, tokens INTEGER
);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks (doc_id, seq);
CREATE TABLE IF NOT EXISTS chunk_codes (code TEXT NOT NULL, chunk_id TEXT NOT NULL, doc_id TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_chunk_codes ON chunk_codes (code);
CREATE INDEX IF NOT EXISTS ix_chunk_codes_doc ON chunk_codes (doc_id);
CREATE TABLE IF NOT EXISTS doc_access (doc_id TEXT NOT NULL, phong TEXT NOT NULL, PRIMARY KEY (doc_id, phong));
CREATE INDEX IF NOT EXISTS ix_doc_access_phong ON doc_access (phong, doc_id);
CREATE TABLE IF NOT EXISTS doc_access_info (doc_id TEXT PRIMARY KEY, nguon TEXT, ghi_chu TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS doc_fields (
    doc_id TEXT NOT NULL, truong TEXT NOT NULL, gia_tri TEXT, nguon TEXT NOT NULL, do_tin_cay TEXT, trang INTEGER,
    phien_ban_bo_trich TEXT, nguoi_duyet TEXT, ghi_chu TEXT, cap_nhat TEXT, PRIMARY KEY (doc_id, truong)
);
CREATE INDEX IF NOT EXISTS ix_doc_fields_value ON doc_fields (truong, gia_tri, doc_id);
CREATE TABLE IF NOT EXISTS doc_relations (
    doc_id TEXT NOT NULL, loai TEXT NOT NULL, so_hieu_dich TEXT, so_hieu_dich_norm TEXT, doc_id_dich TEXT,
    trang INTEGER, nguon TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_doc_relations_doc ON doc_relations (doc_id);
CREATE INDEX IF NOT EXISTS ix_doc_relations_target ON doc_relations (doc_id_dich);
CREATE INDEX IF NOT EXISTS ix_doc_relations_code ON doc_relations (so_hieu_dich_norm);
CREATE TABLE IF NOT EXISTS doc_tasks (
    doc_id TEXT NOT NULL, phong TEXT, nguoi TEXT, noi_dung TEXT, han TEXT, loai_han TEXT, trang INTEGER, nguon TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_doc_tasks_doc ON doc_tasks (doc_id);
CREATE INDEX IF NOT EXISTS ix_doc_tasks_phong ON doc_tasks (phong, han);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED, head, body, tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY, loai TEXT NOT NULL, ten_chuan TEXT NOT NULL, ten_fold TEXT NOT NULL, ma TEXT,
    cha_id TEXT, con_hieu_luc INTEGER DEFAULT 1, cap_nhat TEXT
);
CREATE INDEX IF NOT EXISTS ix_entities_loai ON entities (loai, ten_fold);
CREATE INDEX IF NOT EXISTS ix_entities_cha ON entities (cha_id);
CREATE INDEX IF NOT EXISTS ix_entities_ten ON entities (ten_fold);
CREATE TABLE IF NOT EXISTS entity_aliases (
    alias_fold TEXT NOT NULL, entity_id TEXT NOT NULL, alias TEXT, nguon TEXT NOT NULL, nguoi_duyet TEXT,
    PRIMARY KEY (alias_fold, entity_id)
);
CREATE TABLE IF NOT EXISTS doc_entities (
    doc_id TEXT NOT NULL, entity_id TEXT NOT NULL, vai_tro TEXT NOT NULL, chi_tiet TEXT, trang INTEGER,
    nguon TEXT NOT NULL, do_tin_cay TEXT, phien_ban_bo_trich TEXT, nguoi_duyet TEXT,
    PRIMARY KEY (doc_id, entity_id, vai_tro)
);
CREATE INDEX IF NOT EXISTS ix_doc_entities_entity ON doc_entities (entity_id, vai_tro, doc_id);
CREATE INDEX IF NOT EXISTS ix_doc_entities_doc ON doc_entities (doc_id);
"""

# Cột thêm cho documents (bản đồ thực thể): kho cũ được bổ sung khi mở, không phải nạp lại văn bản
_DOC_MAP_COLUMNS = ("huong", "muc_nhay_cam", "trang_thai_hieu_luc")
_DOC_COLUMNS = ("doc_id", "source_file", "so_hieu", "so_hieu_norm", "ngay_ban_hanh", "nam", "loai_vb", "don_vi",
                "ho_so", "lang", "pair_id", "muc_mat", "meta_fold", "meta_json", "chunker_version", "indexed_at")

def _fts_quote(text: str) -> str:
    return '"' + fold(text).replace('"', '""') + '"'


class SQLiteStore:
    """Kho văn bản + nhánh từ khóa. Mỗi lời gọi mở kết nối riêng nên dùng được từ nhiều luồng."""

    name = "keyword"

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._so_hieu_cache: Optional[List[Tuple[str, str]]] = None
        # WAL là thiết lập lưu trong file: đặt MỘT lần ở đây. Đặt lại mỗi lần mở kết nối thì phải chờ khóa khi luồng khác
        # đang mở/đóng (đo 18/12: một lần tìm kho kẹt 6–77 s). Kết nối giữ chỗ (_keeper) mở suốt đời đối tượng để SQLite
        # không xóa rồi dựng lại file -wal/-shm mỗi khi kết nối cuối cùng đóng.
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.close()
        self._keeper = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self._keeper.execute("SELECT count(*) FROM sqlite_master").fetchone()     # mở WAL thật (tạo -wal/-shm)
        with self._conn() as c:
            c.executescript(_SCHEMA)
            have = {r[1] for r in c.execute("PRAGMA table_info(documents)")}
            for col in _DOC_MAP_COLUMNS:
                if col not in have:
                    c.execute(f"ALTER TABLE documents ADD COLUMN {col} TEXT")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ ghi
    def upsert_document(self, doc: DocRecord, parents: Sequence[ParentSection], chunks: Sequence[Chunk]) -> None:
        with self._write_lock, self._conn() as c:
            kept = c.execute(f"SELECT {', '.join(_DOC_MAP_COLUMNS)} FROM documents WHERE doc_id = ?", (doc.doc_id,)).fetchone()
            self._delete(c, doc.doc_id)
            c.execute(
                f"INSERT INTO documents ({', '.join(_DOC_COLUMNS)}) VALUES ({','.join('?' * len(_DOC_COLUMNS))})",
                (doc.doc_id, doc.source_file, doc.so_hieu, normalize_code(doc.so_hieu) if doc.so_hieu else "",
                 doc.ngay_ban_hanh or None, doc.nam, doc.loai_vb, doc.don_vi, doc.ho_so, doc.lang, doc.pair_id,
                 doc.muc_mat, fold(" ".join([doc.so_hieu, doc.trich_yeu, doc.title, doc.source_file])),
                 json.dumps(doc.to_dict(), ensure_ascii=False), doc.chunker_version, datetime.now().isoformat(timespec="seconds")),
            )
            if kept is not None:      # nạp lại văn bản không xóa giá trị bản đồ đã tính
                c.execute(f"UPDATE documents SET {', '.join(f'{k} = ?' for k in _DOC_MAP_COLUMNS)} WHERE doc_id = ?",
                          (*tuple(kept), doc.doc_id))
            c.executemany(
                "INSERT INTO parents VALUES (?,?,?,?,?,?)",
                [(p.parent_id, p.doc_id, p.breadcrumb, p.text, p.page_from, p.page_to) for p in parents],
            )
            c.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(ch.chunk_id, ch.doc_id, ch.parent_id, ch.seq, ch.page_from, ch.page_to, ch.breadcrumb, ch.context,
                  ch.text, ch.search_text, json.dumps(ch.codes, ensure_ascii=False), int(ch.is_table), ch.tokens) for ch in chunks],
            )
            c.executemany(
                "INSERT INTO chunk_codes VALUES (?,?,?)",
                [(code, ch.chunk_id, ch.doc_id) for ch in chunks for code in ch.codes],
            )
            c.executemany(
                "INSERT INTO chunks_fts (chunk_id, head, body) VALUES (?,?,?)",
                [(ch.chunk_id, fold(ch.context), fold(ch.search_text[len(ch.context):])) for ch in chunks],
            )
        self._so_hieu_cache = None

    def update_metadata(self, doc: DocRecord, head: Tuple[str, str]) -> None:
        """Ghi lại số hiệu, ngày, năm, loại của văn bản đã có, không lập chỉ mục lại. head = (dòng ngữ cảnh cũ, mới) ở đầu mỗi đoạn;
        số hiệu mới được thêm vào bảng mã của đoạn đầu, số hiệu cũ vẫn tra được. Vector không đổi."""
        norm = normalize_code(doc.so_hieu) if doc.so_hieu else ""
        old_head, new_head = head
        with self._write_lock, self._conn() as c:
            c.execute("UPDATE documents SET so_hieu = ?, so_hieu_norm = ?, ngay_ban_hanh = ?, nam = ?, loai_vb = ?, meta_fold = ?, "
                      "meta_json = ? WHERE doc_id = ?",
                      (doc.so_hieu, norm, doc.ngay_ban_hanh or None, doc.nam, doc.loai_vb,
                       fold(" ".join([doc.so_hieu, doc.trich_yeu, doc.title, doc.source_file])),
                       json.dumps(doc.to_dict(), ensure_ascii=False), doc.doc_id))
            if old_head and old_head != new_head:
                rows = c.execute("SELECT chunk_id, context, search_text FROM chunks WHERE doc_id = ? AND substr(context, 1, ?) = ?",
                                 (doc.doc_id, len(old_head), old_head)).fetchall()
                c.executemany("UPDATE chunks SET context = ?, search_text = ? WHERE chunk_id = ?",
                              [(new_head + r["context"][len(old_head):], new_head + r["search_text"][len(old_head):]
                                if r["search_text"].startswith(old_head) else r["search_text"], r["chunk_id"]) for r in rows])
                # chunk_id trong bảng FTS không có chỉ mục: quét một lần lấy rowid rồi mới sửa từng dòng
                heads = {r["chunk_id"]: fold(new_head + r["context"][len(old_head):]) for r in rows}
                found = c.execute("SELECT rowid, chunk_id FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                                  (doc.doc_id,)).fetchall()
                c.executemany("UPDATE chunks_fts SET head = ? WHERE rowid = ?",
                              [(heads[r["chunk_id"]], r["rowid"]) for r in found if r["chunk_id"] in heads])
            if norm and norm[:1].isdigit():
                first = c.execute("SELECT chunk_id FROM chunks WHERE doc_id = ? ORDER BY seq LIMIT 1", (doc.doc_id,)).fetchone()
                if first and not c.execute("SELECT 1 FROM chunk_codes WHERE doc_id = ? AND code = ?", (doc.doc_id, norm)).fetchone():
                    c.execute("INSERT INTO chunk_codes VALUES (?,?,?)", (norm, first["chunk_id"], doc.doc_id))
                c.execute("UPDATE doc_relations SET doc_id_dich = '' WHERE doc_id_dich = ? AND so_hieu_dich_norm != ?", (doc.doc_id, norm))
                c.execute("UPDATE doc_relations SET doc_id_dich = ? WHERE coalesce(doc_id_dich, '') = '' AND so_hieu_dich_norm = ? "
                          "AND doc_id != ?", (doc.doc_id, norm, doc.doc_id))
        self._so_hieu_cache = None

    def set_pending_pages(self, pending: Dict[str, int]) -> int:
        with self._write_lock, self._conn() as c:
            rows = [(int(n), doc_id) for doc_id, n in pending.items()]
            c.executemany("UPDATE documents SET meta_json = json_set(meta_json, '$.pending_pages', ?) WHERE doc_id = ?", rows)
            return c.total_changes

    def delete_document(self, doc_id: str) -> None:
        with self._write_lock, self._conn() as c:
            self._delete(c, doc_id)
            c.execute("DELETE FROM doc_entities WHERE doc_id = ?", (doc_id,))   # văn bản rời kho (vd bị chặn) rời cả bản đồ
        self._so_hieu_cache = None

    @staticmethod
    def _delete(c: sqlite3.Connection, doc_id: str) -> None:
        c.execute("DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)", (doc_id,))
        for table in ("chunk_codes", "chunks", "parents", "documents"):
            c.execute(f"DELETE FROM {table} WHERE doc_id = ?", (doc_id,))

    # SearchBranch: nội dung đã được ghi trong upsert_document
    def index(self, doc: DocRecord, chunks: Sequence[Chunk]) -> None:
        return None

    def delete(self, doc_id: str) -> None:
        return None

    # ------------------------------------------------------------------ đọc
    def indexed_version(self, doc_id: str) -> Optional[str]:
        with self._conn() as c:
            row = c.execute("SELECT chunker_version FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return row["chunker_version"] if row else None

    def get_document(self, doc_id: str) -> Optional[DocRecord]:
        with self._conn() as c:
            row = c.execute("SELECT meta_json FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return DocRecord(**json.loads(row["meta_json"])) if row else None

    def get_documents(self, doc_ids: Sequence[str]) -> Dict[str, DocRecord]:
        if not doc_ids:
            return {}
        marks = ",".join("?" * len(doc_ids))
        with self._conn() as c:
            rows = c.execute(f"SELECT doc_id, meta_json FROM documents WHERE doc_id IN ({marks})", list(doc_ids)).fetchall()
        return {r["doc_id"]: DocRecord(**json.loads(r["meta_json"])) for r in rows}

    def find_documents_by_code(self, code: str, limit: int = 5) -> List[DocRecord]:
        norm = normalize_code(code)
        with self._conn() as c:
            rows = c.execute("SELECT meta_json FROM documents WHERE so_hieu_norm = ? LIMIT ?", (norm, limit)).fetchall()
        if not rows:
            close = self._fuzzy_so_hieu(norm, limit)
            if close:
                with self._conn() as c:
                    marks = ",".join("?" * len(close))
                    rows = c.execute(f"SELECT meta_json FROM documents WHERE doc_id IN ({marks})", close).fetchall()
        return [DocRecord(**json.loads(r["meta_json"])) for r in rows]

    def list_documents(self, filters: Filters, keyword: str = "", limit: int = 200, offset: int = 0,
                       groups: Sequence[Sequence[str]] = (), issued: Optional[Tuple[str, str]] = None,
                       undated: bool = False) -> Tuple[List[DocRecord], int]:
        where, args = self._filter_sql(filters, alias="")
        if keyword:
            for term in content_terms(keyword):
                where.append("meta_fold LIKE ?")
                args.append(f"%{fold(term)}%")
        for group in groups:
            options = [[fold(w) for w in option.split()] for option in group if option.strip()]
            if options:
                where.append("(" + " OR ".join("(" + " AND ".join(["meta_fold LIKE ?"] * len(o)) + ")" for o in options) + ")")
                args.extend(f"%{w}%" for o in options for w in o)
        if issued:
            where.append("ngay_ban_hanh BETWEEN ? AND ?")
            args.extend(issued)
        if undated:
            where.append("(ngay_ban_hanh IS NULL OR ngay_ban_hanh = '')")
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        with self._conn() as c:
            total = c.execute(f"SELECT COUNT(*) FROM documents {clause}", args).fetchone()[0]
            rows = c.execute(
                f"SELECT meta_json FROM documents {clause} ORDER BY ngay_ban_hanh IS NULL, ngay_ban_hanh, source_file LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
        return [DocRecord(**json.loads(r["meta_json"])) for r in rows], total

    def get_chunks(self, chunk_ids: Sequence[str]) -> Dict[str, Chunk]:
        if not chunk_ids:
            return {}
        marks = ",".join("?" * len(chunk_ids))
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", list(chunk_ids)).fetchall()
        return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}

    def get_document_chunks(self, doc_id: str) -> List[Chunk]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM chunks WHERE doc_id = ? ORDER BY seq", (doc_id,)).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_parents(self, parent_ids: Sequence[str]) -> Dict[str, ParentSection]:
        if not parent_ids:
            return {}
        marks = ",".join("?" * len(parent_ids))
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM parents WHERE parent_id IN ({marks})", list(parent_ids)).fetchall()
        return {r["parent_id"]: ParentSection(**dict(r)) for r in rows}

    def stats(self) -> Dict[str, int]:
        with self._conn() as c:
            return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("documents", "parents", "chunks")}

    @staticmethod
    def _row_to_chunk(r: sqlite3.Row) -> Chunk:
        d = dict(r)
        d["codes"] = json.loads(d.pop("codes_json") or "[]")
        d["is_table"] = bool(d["is_table"])
        return Chunk(**d)

    def term_in_corpus(self, term: str, filters: Optional[Filters] = None) -> bool:
        """Có đoạn nào (trong phạm vi người hỏi được xem) chứa đúng cụm này không: dùng để quyết định hỏi lại từ lạ."""
        if not fold(term).strip():
            return False
        where, args = self._filter_sql(filters or Filters(), alias="d.")
        clause = (" AND " + " AND ".join(where)) if where else ""
        with self._conn() as c:
            row = c.execute(
                "SELECT 1 FROM chunks_fts f JOIN chunks ch ON ch.chunk_id = f.chunk_id "
                f"JOIN documents d ON d.doc_id = ch.doc_id WHERE chunks_fts MATCH ?{clause} LIMIT 1",
                [_fts_quote(term), *args],
            ).fetchone()
        return row is not None

    # ------------------------------------------------------------------ tìm kiếm
    def search(self, query: ParsedQuery, filters: Filters, k: int) -> Ranked:
        where, args = self._filter_sql(filters, alias="d.")
        clause = (" AND " + " AND ".join(where)) if where else ""
        ordered: List[str] = []

        with self._conn() as c:
            # (1) khớp chính xác số hiệu / mã
            if query.codes:
                marks = ",".join("?" * len(query.codes))
                rows = c.execute(
                    f"SELECT DISTINCT cc.chunk_id FROM chunk_codes cc JOIN documents d ON d.doc_id = cc.doc_id "
                    f"JOIN chunks ch ON ch.chunk_id = cc.chunk_id WHERE cc.code IN ({marks}){clause} ORDER BY ch.seq LIMIT ?",
                    [*query.codes, *args, k],
                ).fetchall()
                ordered.extend(r["chunk_id"] for r in rows)
                # (3) gần đúng khi gõ thiếu/sai số hiệu
                if not rows:
                    for code in query.codes:
                        for doc_id in self._fuzzy_so_hieu(code, 3):
                            rows = c.execute(
                                f"SELECT ch.chunk_id FROM chunks ch JOIN documents d ON d.doc_id = ch.doc_id "
                                f"WHERE ch.doc_id = ?{clause} ORDER BY ch.seq LIMIT 3",
                                [doc_id, *args],
                            ).fetchall()
                            ordered.extend(r["chunk_id"] for r in rows)

            # (2) toàn văn BM25, đã mở rộng viết tắt; ngữ cảnh (head) trọng số 3, nội dung trọng số 1
            match = self._match_expression(query)
            if match:
                rows = c.execute(
                    f"SELECT f.chunk_id FROM chunks_fts f JOIN chunks ch ON ch.chunk_id = f.chunk_id "
                    f"JOIN documents d ON d.doc_id = ch.doc_id WHERE chunks_fts MATCH ?{clause} "
                    f"ORDER BY bm25(chunks_fts, 0.0, 3.0, 1.0) LIMIT ?",
                    [match, *args, k],
                ).fetchall()
                ordered.extend(r["chunk_id"] for r in rows)

        seen: Dict[str, int] = {}
        for cid in ordered:
            if cid not in seen:
                seen[cid] = len(seen) + 1
        return list(seen.items())[:k]

    @staticmethod
    def _match_expression(query: ParsedQuery) -> str:
        parts = [_fts_quote(t) for t in query.terms]
        for exp in query.expansions:
            parts.extend(_fts_quote(x) for x in [exp.matched, *exp.alternatives])
        parts.extend(_fts_quote(code) for code in query.codes)
        return " OR ".join(dict.fromkeys(p for p in parts if p.strip('"')))

    def _fuzzy_so_hieu(self, code: str, limit: int) -> List[str]:
        if self._so_hieu_cache is None:
            with self._conn() as c:
                self._so_hieu_cache = [(r[0], r[1]) for r in c.execute("SELECT doc_id, so_hieu_norm FROM documents WHERE so_hieu_norm != ''")]
        norms = [n for _, n in self._so_hieu_cache]
        close = difflib.get_close_matches(normalize_code(code), norms, n=limit, cutoff=0.8)
        return [doc_id for doc_id, n in self._so_hieu_cache if n in close][:limit]

    @staticmethod
    def _filter_sql(f: Filters, alias: str) -> Tuple[List[str], list]:
        where: List[str] = [f"{alias}muc_mat <= ?"]
        args: list = [f.max_muc_mat]
        for col, values in (("doc_id", f.doc_ids), ("loai_vb", f.loai_vb), ("don_vi", f.don_vi)):
            if values:
                where.append(f"{alias}{col} IN ({','.join('?' * len(values))})")
                args.extend(values)
        if f.year_from:
            where.append(f"{alias}nam >= ?")
            args.append(f.year_from)
        if f.year_to:
            where.append(f"{alias}nam <= ?")
            args.append(f.year_to)
        if f.lang:
            where.append(f"{alias}lang = ?")
            args.append(f.lang)
        if f.huong_vb:
            where.append(f"{alias}doc_id IN (SELECT doc_id FROM doc_fields WHERE truong = 'huong_vb' "
                         f"AND gia_tri IN ({','.join('?' * len(f.huong_vb))}))")
            args.extend(f.huong_vb)
        if f.access is not None:
            # nhãn phòng nằm ở bảng riêng (đổi quyền không phải nạp lại văn bản); văn bản chưa gán nhãn không khớp
            parts, phong, ids = [], sorted(f.access.phong), sorted(f.access.doc_ids)
            if phong:
                # EXISTS dò khóa (doc_id, phong) theo từng văn bản, nhanh hơn nhiều so với gom cả tập văn bản của phòng.
                # Cột ngoài PHẢI ghi rõ bảng: "doc_id" trơn bên trong sẽ bị hiểu là a.doc_id → điều kiện luôn đúng → lộ quyền.
                outer = f"{alias}doc_id" if alias else "documents.doc_id"
                parts.append(f"EXISTS (SELECT 1 FROM doc_access a WHERE a.doc_id = {outer} "
                             f"AND a.phong IN ({','.join('?' * len(phong))}))")
                args.extend(phong)
            if ids:
                parts.append(f"{alias}doc_id IN ({','.join('?' * len(ids))})")
                args.extend(ids)
            where.append("(" + " OR ".join(parts) + ")" if parts else "0")
        return where, args

    # ------------------------------------------------------------------ nhãn phân quyền
    def set_access_labels(self, doc_id: str, phong: Sequence[str], nguon: str = "", ghi_chu: str = "") -> None:
        with self._write_lock, self._conn() as c:
            c.execute("DELETE FROM doc_access WHERE doc_id = ?", (doc_id,))
            c.executemany("INSERT INTO doc_access VALUES (?, ?)", [(doc_id, p) for p in dict.fromkeys(phong)])
            c.execute("INSERT OR REPLACE INTO doc_access_info VALUES (?, ?, ?, datetime('now'))", (doc_id, nguon, ghi_chu))

    def access_labels(self, doc_ids: Sequence[str]) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {d: [] for d in doc_ids}
        ids = list(doc_ids)
        with self._conn() as c:
            for i in range(0, len(ids), 500):
                part = ids[i:i + 500]
                for r in c.execute(f"SELECT doc_id, phong FROM doc_access WHERE doc_id IN ({','.join('?' * len(part))})", part):
                    out[r[0]].append(r[1])
        return out

    # ------------------------------------------------------------------ metadata bổ sung (src.indexing.enrich)
    def document_types(self) -> List[str]:
        """Các mã loại văn bản đang có trong kho (cột loai_vb)."""
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT DISTINCT loai_vb FROM documents WHERE loai_vb != ''")]

    def docs_with_field(self, truong: str, contains: str) -> Dict[str, str]:
        """{doc_id: giá trị} các văn bản có trường `truong` chứa chuỗi `contains`. KHÔNG lọc quyền: chỉ dùng làm phạm vi tìm."""
        with self._conn() as c:
            rows = c.execute("SELECT doc_id, gia_tri FROM doc_fields WHERE truong = ? AND instr(gia_tri, ?) > 0", (truong, contains))
            return {r[0]: r[1] for r in rows}

    def docs_opening_with(self, phrases: Sequence[str], max_seq: int = 6) -> set:
        """doc_id các văn bản có ĐỦ các cụm (đúng thứ tự từ) trong mấy đoạn đầu. KHÔNG lọc quyền: chỉ dùng làm phạm vi tìm."""
        out: Optional[set] = None
        with self._conn() as c:
            for phrase in phrases:
                words = re.findall(r"[0-9a-z]+", fold(phrase))
                if not words:
                    continue
                rows = c.execute("SELECT DISTINCT ch.doc_id FROM chunks_fts JOIN chunks ch ON ch.chunk_id = chunks_fts.chunk_id "
                                 "WHERE chunks_fts MATCH ? AND ch.seq < ?", (f'"{" ".join(words)}"', max_seq))
                found = {r[0] for r in rows}
                out = found if out is None else out & found
                if not out:
                    return set()
        return out or set()

    def docs_mentioning(self, phrases: Sequence[str], max_seq: Optional[int] = None) -> set:
        """doc_id các văn bản có MỘT đoạn chứa đủ các cụm đứng gần nhau (đúng thứ tự từ trong cụm). max_seq: chỉ xét mấy đoạn đầu.
        KHÔNG lọc quyền: chỉ dùng làm phạm vi tìm."""
        quoted = [f'"{" ".join(w)}"' for w in (re.findall(r"[0-9a-z]+", fold(p)) for p in phrases) if w]
        if not quoted:
            return set()
        sql = "SELECT DISTINCT ch.doc_id FROM chunks_fts JOIN chunks ch ON ch.chunk_id = chunks_fts.chunk_id WHERE chunks_fts MATCH ?"
        args: list = [f"NEAR({' '.join(quoted)}, {2 * len(quoted) + 4})" if len(quoted) > 1 else quoted[0]]
        if max_seq is not None:
            sql += " AND ch.seq < ?"
            args.append(max_seq)
        with self._conn() as c:
            return {r[0] for r in c.execute(sql, args)}

    def docs_issued_by(self, groups: Sequence[Sequence[str]]) -> set:
        """doc_id các văn bản mà nơi ban hành (cơ quan, đơn vị, ký hiệu trong số hiệu) khớp MỌI nhóm từ, theo từ trọn vẹn.
        KHÔNG lọc quyền: chỉ dùng làm phạm vi tìm."""
        wanted = [[set(re.findall(r"[0-9a-z]+", fold(o))) for o in g if o.strip()] for g in groups]
        if not wanted:
            return set()
        with self._conn() as c:
            rows = c.execute("SELECT doc_id, so_hieu, don_vi, json_extract(meta_json, '$.co_quan') FROM documents").fetchall()
        out = set()
        for doc_id, *parts in rows:
            have = set(re.findall(r"[0-9a-z]+", fold(" ".join(p or "" for p in parts))))
            if all(any(o and o <= have for o in g) for g in wanted):
                out.add(doc_id)
        return out

    @staticmethod
    def _parts(ids: Sequence[str], size: int = 500) -> Iterator[List[str]]:
        ids = list(ids)
        for i in range(0, len(ids), size):
            yield ids[i:i + size]

    def set_doc_fields(self, doc_id: str, fields: Sequence[DocField]) -> List[str]:
        changed: List[str] = []
        with self._write_lock, self._conn() as c:
            for f in fields:
                old = c.execute("SELECT gia_tri, nguon, trang, phien_ban_bo_trich, ghi_chu FROM doc_fields "
                                "WHERE doc_id = ? AND truong = ?", (doc_id, f.truong)).fetchone()
                if old is not None and nguon_rank(old["nguon"]) > nguon_rank(f.nguon):
                    continue                    # không để luật/AI ghi đè giá trị người đã duyệt
                if old is not None and tuple(old) == (f.gia_tri, f.nguon, f.trang, f.phien_ban_bo_trich, f.ghi_chu):
                    continue
                c.execute("INSERT OR REPLACE INTO doc_fields VALUES (?,?,?,?,?,?,?,?,?,datetime('now'))",
                          (doc_id, f.truong, f.gia_tri, f.nguon, f.do_tin_cay, f.trang, f.phien_ban_bo_trich,
                           f.nguoi_duyet, f.ghi_chu))
                changed.append(f.truong)
        return changed

    def doc_fields(self, doc_ids: Sequence[str], truong: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, DocField]]:
        out: Dict[str, Dict[str, DocField]] = {d: {} for d in doc_ids}
        extra, extra_args = "", []
        if truong:
            extra = f" AND truong IN ({','.join('?' * len(truong))})"
            extra_args = list(truong)
        with self._conn() as c:
            for part in self._parts(doc_ids):
                rows = c.execute(f"SELECT * FROM doc_fields WHERE doc_id IN ({','.join('?' * len(part))}){extra}",
                                 [*part, *extra_args]).fetchall()
                for r in rows:
                    out[r["doc_id"]][r["truong"]] = DocField(
                        r["truong"], r["gia_tri"] or "", r["nguon"], r["trang"], r["do_tin_cay"] or "",
                        r["phien_ban_bo_trich"] or "", r["ghi_chu"] or "", r["nguoi_duyet"] or "")
        return out

    def set_doc_relations(self, doc_id: str, relations: Sequence[DocRelation], nguon: str) -> None:
        with self._write_lock, self._conn() as c:
            c.execute("DELETE FROM doc_relations WHERE doc_id = ? AND nguon = ?", (doc_id, nguon))
            c.executemany("INSERT INTO doc_relations VALUES (?,?,?,?,?,?,?)",
                          [(doc_id, r.loai, r.so_hieu_dich, normalize_code(r.so_hieu_dich) if r.so_hieu_dich else "",
                            r.doc_id_dich or "", r.trang, nguon) for r in relations])

    @staticmethod
    def _row_to_relation(r: sqlite3.Row) -> DocRelation:
        return DocRelation(r["loai"], r["so_hieu_dich"] or "", r["doc_id_dich"] or "", r["trang"], r["nguon"], r["doc_id"])

    def doc_relations(self, doc_ids: Sequence[str]) -> List[DocRelation]:
        out: List[DocRelation] = []
        with self._conn() as c:
            for part in self._parts(doc_ids):
                out += [self._row_to_relation(r) for r in c.execute(
                    f"SELECT * FROM doc_relations WHERE doc_id IN ({','.join('?' * len(part))}) ORDER BY doc_id, rowid", part)]
        return out

    def relations_to(self, doc_id: str, so_hieu: str = "") -> List[DocRelation]:
        norm = normalize_code(so_hieu) if so_hieu else ""
        with self._conn() as c:
            # doc_id rỗng (văn bản không có trong kho): chỉ khớp theo số hiệu. So "doc_id_dich = ''" sẽ khớp MỌI quan hệ
            # có đích ngoài kho – lỗi đã gặp 03/12 (câu "văn bản nào thay thế QĐ 21/2023" ra hàng chục văn bản sai)
            rows = c.execute("SELECT * FROM doc_relations WHERE ((? != '' AND doc_id_dich = ?) OR (? != '' AND so_hieu_dich_norm = ?)) "
                             "AND doc_id != ? ORDER BY rowid", (doc_id, doc_id, norm, norm, doc_id)).fetchall()
        return [self._row_to_relation(r) for r in rows]

    def set_doc_tasks(self, doc_id: str, tasks: Sequence[DocTask], nguon: str) -> None:
        with self._write_lock, self._conn() as c:
            c.execute("DELETE FROM doc_tasks WHERE doc_id = ? AND nguon = ?", (doc_id, nguon))
            c.executemany("INSERT INTO doc_tasks VALUES (?,?,?,?,?,?,?,?)",
                          [(doc_id, t.phong, t.nguoi, t.noi_dung, t.han, t.loai_han, t.trang, nguon) for t in tasks])

    def doc_tasks(self, doc_ids: Sequence[str]) -> List[DocTask]:
        out: List[DocTask] = []
        with self._conn() as c:
            for part in self._parts(doc_ids):
                for r in c.execute(f"SELECT * FROM doc_tasks WHERE doc_id IN ({','.join('?' * len(part))}) "
                                   "ORDER BY doc_id, rowid", part):
                    out.append(DocTask(r["phong"] or "", r["nguoi"] or "", r["noi_dung"] or "", r["han"] or "",
                                       r["loai_han"] or "", r["trang"], r["nguon"], r["doc_id"]))
        return out

    def tasks_query(self, filters: Filters, phong: Sequence[str] = (), month: str = "", limit: int = 100,
                    han_from: str = "", han_to: str = "") -> Tuple[List[DocTask], int]:
        """Nhiệm vụ theo phòng (mã) và tháng ("2026-10": văn bản ban hành trong tháng HOẶC hạn rơi vào tháng).
        Luôn qua bộ lọc văn bản (quyền xem, mức mật…) như tìm kiếm. → (nhiệm vụ, tổng số khớp)."""
        where, args = self._filter_sql(filters, alias="d.")
        if phong:
            norm = "(';' || replace(replace(coalesce(t.phong, ''), ',', ';'), ' ', '') || ';')"
            where.append("(" + " OR ".join(f"instr({norm}, ?) > 0" for _ in phong) + ")")
            args.extend(f";{p};" for p in phong)
        if month:
            where.append("(coalesce(d.ngay_ban_hanh, '') LIKE ? OR coalesce(t.han, '') LIKE ?)")
            args.extend([f"{month}%", f"{month}%"])
        if han_from or han_to:              # "việc quá hạn / sắp đến hạn": chỉ nhiệm vụ có ngày hạn cụ thể
            where.append("length(coalesce(t.han, '')) = 10 AND t.han BETWEEN ? AND ?")
            args.extend([han_from or "0000-01-01", han_to or "9999-12-31"])
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        base = f"FROM doc_tasks t JOIN documents d ON d.doc_id = t.doc_id{clause}"
        with self._conn() as c:
            total = c.execute(f"SELECT COUNT(*) {base}", args).fetchone()[0]
            order = "t.han DESC" if (han_from or "").startswith("0000") else "t.han"   # quá hạn: việc vừa quá hạn trước
            rows = c.execute(f"SELECT t.* {base} ORDER BY (coalesce(t.han, '') = ''), {order}, d.ngay_ban_hanh, t.doc_id, "
                             "t.rowid LIMIT ?", [*args, limit]).fetchall()
        return [DocTask(r["phong"] or "", r["nguoi"] or "", r["noi_dung"] or "", r["han"] or "", r["loai_han"] or "",
                        r["trang"], r["nguon"], r["doc_id"]) for r in rows], total

    # ------------------------------------------------------------------ bản đồ thực thể (src.map)
    def upsert_entities(self, entities: Sequence[Entity], nguon: str = NGUON_LUAT) -> int:
        """Thêm/cập nhật thực thể và cách viết khác. Thực thể người duyệt đã gộp (con_hieu_luc = 0) giữ nguyên."""
        with self._write_lock, self._conn() as c:
            for e in entities:
                old = c.execute("SELECT con_hieu_luc FROM entities WHERE entity_id = ?", (e.entity_id,)).fetchone()
                active = int(e.con_hieu_luc) if old is None else int(old[0])
                c.execute("INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,datetime('now'))",
                          (e.entity_id, e.loai, e.ten_chuan, alias_key(e.ten_chuan), e.ma or None, e.cha_id or None, active))
                for alias in dict.fromkeys([e.ten_chuan, *e.aliases]):
                    self._put_alias(c, alias, e.entity_id, nguon, "")
        return len(entities)

    @staticmethod
    def _put_alias(c: sqlite3.Connection, alias: str, entity_id: str, nguon: str, nguoi_duyet: str) -> None:
        key = alias_key(alias)
        if not key:
            return
        old = c.execute("SELECT nguon FROM entity_aliases WHERE alias_fold = ? AND entity_id = ?", (key, entity_id)).fetchone()
        if old is not None and nguon_rank(old[0]) > nguon_rank(nguon):
            return
        c.execute("INSERT OR REPLACE INTO entity_aliases VALUES (?,?,?,?,?)", (key, entity_id, alias, nguon, nguoi_duyet or None))

    def add_alias(self, alias: str, entity_id: str, nguon: str, nguoi_duyet: str = "") -> None:
        with self._write_lock, self._conn() as c:
            self._put_alias(c, alias, entity_id, nguon, nguoi_duyet)

    def merge_entities(self, src_id: str, dst_id: str, nguoi_duyet: str) -> int:
        """
        Người duyệt gộp hai thực thể trùng: cách viết và cạnh của src chuyển sang dst, src ngừng hiệu lực.
        Một giao dịch: lỗi giữa chừng thì không đổi gì. Trả số dòng đã ghi.
        """
        with self._write_lock, self._conn() as c:
            before = c.total_changes
            for r in c.execute("SELECT alias FROM entity_aliases WHERE entity_id = ?", (src_id,)).fetchall():
                self._put_alias(c, r[0], dst_id, NGUON_DUYET, nguoi_duyet)
            c.execute("DELETE FROM entity_aliases WHERE entity_id = ?", (src_id,))
            c.execute("UPDATE OR IGNORE doc_entities SET entity_id = ? WHERE entity_id = ?", (dst_id, src_id))
            c.execute("DELETE FROM doc_entities WHERE entity_id = ?", (src_id,))
            c.execute("UPDATE entities SET cha_id = ? WHERE cha_id = ?", (dst_id, src_id))
            c.execute("UPDATE entities SET con_hieu_luc = 0, cap_nhat = datetime('now') WHERE entity_id = ?", (src_id,))
            return c.total_changes - before

    def retire_entity(self, entity_id: str, nguoi_duyet: str) -> int:
        """Người duyệt loại một tên bị bóc nhầm thành thực thể: gỡ cách viết và liên kết văn bản, ngừng hiệu lực.
        Một giao dịch. Trả số dòng đã ghi."""
        with self._write_lock, self._conn() as c:
            before = c.total_changes
            c.execute("DELETE FROM entity_aliases WHERE entity_id = ?", (entity_id,))
            c.execute("DELETE FROM doc_entities WHERE entity_id = ?", (entity_id,))
            c.execute("UPDATE entities SET cha_id = NULL WHERE cha_id = ?", (entity_id,))
            c.execute("UPDATE entities SET con_hieu_luc = 0, cap_nhat = datetime('now') WHERE entity_id = ?", (entity_id,))
            return c.total_changes - before

    @staticmethod
    def _row_to_entity(r: sqlite3.Row) -> Entity:
        return Entity(r["entity_id"], r["loai"], r["ten_chuan"], r["ma"] or "", r["cha_id"] or "", bool(r["con_hieu_luc"]))

    def entities(self, entity_ids: Optional[Sequence[str]] = None, loai: Optional[Sequence[str]] = None,
                 active_only: bool = True) -> Dict[str, Entity]:
        where, args = [], []
        if active_only:
            where.append("con_hieu_luc = 1")
        if loai:
            where.append(f"loai IN ({','.join('?' * len(loai))})")
            args += list(loai)
        rows: List[sqlite3.Row] = []
        with self._conn() as c:
            if entity_ids is None:
                clause = (" WHERE " + " AND ".join(where)) if where else ""
                rows = c.execute(f"SELECT * FROM entities{clause}", args).fetchall()
            else:
                for part in self._parts(entity_ids):
                    clause = " WHERE " + " AND ".join([*where, f"entity_id IN ({','.join('?' * len(part))})"])
                    rows += c.execute(f"SELECT * FROM entities{clause}", [*args, *part]).fetchall()
        return {r["entity_id"]: self._row_to_entity(r) for r in rows}

    def entity_aliases(self, nguon: Optional[str] = None) -> List[Tuple[str, str]]:
        """(alias_fold, entity_id) của thực thể còn hiệu lực (lọc theo nguồn nếu có): bộ nhận diện tên dựng từ đây."""
        extra, args = (" AND a.nguon = ?", [nguon]) if nguon else ("", [])
        with self._conn() as c:
            rows = c.execute("SELECT a.alias_fold, a.entity_id FROM entity_aliases a JOIN entities e "
                             f"ON e.entity_id = a.entity_id WHERE e.con_hieu_luc = 1{extra}", args).fetchall()
        return [(r[0], r[1]) for r in rows]

    def find_entities(self, name: str) -> List[str]:
        """Bước 1 của tìm theo thực thể: tên (mọi cách viết) → entity_id."""
        key = alias_key(name)
        with self._conn() as c:
            rows = c.execute("SELECT a.entity_id FROM entity_aliases a JOIN entities e ON e.entity_id = a.entity_id "
                             "WHERE a.alias_fold = ? AND e.con_hieu_luc = 1 UNION "
                             "SELECT entity_id FROM entities WHERE ten_fold = ? AND con_hieu_luc = 1", (key, key)).fetchall()
        return [r[0] for r in rows]

    def set_doc_entities(self, doc_id: str, edges: Sequence[DocEntity], nguon: str) -> None:
        """Thay toàn bộ cạnh nguồn `nguon` của văn bản; không ghi đè cạnh có nguồn cao hơn (duyet > luat > ai)."""
        with self._write_lock, self._conn() as c:
            c.execute("DELETE FROM doc_entities WHERE doc_id = ? AND nguon = ?", (doc_id, nguon))
            for e in edges:
                old = c.execute("SELECT nguon FROM doc_entities WHERE doc_id = ? AND entity_id = ? AND vai_tro = ?",
                                (doc_id, e.entity_id, e.vai_tro)).fetchone()
                if old is not None and nguon_rank(old[0]) >= nguon_rank(nguon):
                    continue
                c.execute("INSERT OR REPLACE INTO doc_entities VALUES (?,?,?,?,?,?,?,?,?)",
                          (doc_id, e.entity_id, e.vai_tro, e.chi_tiet or None, e.trang, nguon, e.do_tin_cay or None,
                           e.phien_ban_bo_trich or None, e.nguoi_duyet or None))

    def doc_entities(self, doc_ids: Sequence[str]) -> List[DocEntity]:
        out: List[DocEntity] = []
        with self._conn() as c:
            for part in self._parts(doc_ids):
                for r in c.execute(f"SELECT * FROM doc_entities WHERE doc_id IN ({','.join('?' * len(part))}) "
                                   "ORDER BY doc_id, vai_tro, entity_id", part):
                    out.append(DocEntity(r["entity_id"], r["vai_tro"], r["chi_tiet"] or "", r["trang"], r["nguon"],
                                         r["do_tin_cay"] or "", r["phien_ban_bo_trich"] or "", r["nguoi_duyet"] or "",
                                         r["doc_id"]))
        return out

    def docs_for_entities(self, entity_ids: Sequence[str], vai_tro: Optional[Sequence[str]] = None,
                          descendants: bool = True, phong: Optional[Sequence[str]] = None) -> Dict[str, List[str]]:
        """
        Bước 2: thực thể → văn bản. Trả {doc_id: [vai_tro…]}; descendants=True tính cả thực thể con
        (tìm "Tuyến 3" ra cả văn bản chỉ nhắc một ga của Tuyến 3). Chỉ văn bản còn trong kho.
        phong: chỉ văn bản có nhãn một trong các phòng này (None = không lọc quyền).
        """
        if not entity_ids:
            return {}
        marks = ",".join("?" * len(entity_ids))
        if descendants:
            head = (f"WITH RECURSIVE cay(id, tang) AS (SELECT entity_id, 0 FROM entities WHERE entity_id IN ({marks}) "
                    "UNION SELECT e.entity_id, cay.tang + 1 FROM entities e JOIN cay ON e.cha_id = cay.id "
                    "WHERE e.con_hieu_luc = 1 AND cay.tang < 5) ")
            ids_sql = "SELECT id FROM cay"
        else:
            head, ids_sql = "", marks
        role = f" AND de.vai_tro IN ({','.join('?' * len(vai_tro))})" if vai_tro else ""
        if phong is not None:
            # EXISTS dò theo khóa (doc_id, phong) của từng văn bản: nhanh hơn nhiều so với gom cả tập văn bản của phòng
            role += (" AND EXISTS (SELECT 1 FROM doc_access a WHERE a.doc_id = de.doc_id "
                     f"AND a.phong IN ({','.join('?' * len(phong))}))" if phong else " AND 0")
        sql = (f"{head}SELECT de.doc_id, de.vai_tro FROM doc_entities de JOIN documents d ON d.doc_id = de.doc_id "
               f"WHERE de.entity_id IN ({ids_sql}){role}")
        out: Dict[str, List[str]] = {}
        with self._conn() as c:
            for r in c.execute(sql, [*entity_ids, *(vai_tro or []), *(phong or [])]):
                roles = out.setdefault(r[0], [])
                if r[1] not in roles:
                    roles.append(r[1])
        return out

    def expand_entities(self, entity_ids: Sequence[str]) -> List[str]:
        """Thực thể + mọi thực thể con còn hiệu lực (tối đa 5 tầng): "Tuyến 3" → tuyến, ga, dự án, hạng mục."""
        if not entity_ids:
            return []
        marks = ",".join("?" * len(entity_ids))
        sql = (f"WITH RECURSIVE cay(id, tang) AS (SELECT entity_id, 0 FROM entities WHERE entity_id IN ({marks}) "
               "UNION SELECT e.entity_id, cay.tang + 1 FROM entities e JOIN cay ON e.cha_id = cay.id "
               "WHERE e.con_hieu_luc = 1 AND cay.tang < 5) SELECT DISTINCT id FROM cay")
        with self._conn() as c:
            return [r[0] for r in c.execute(sql, list(entity_ids))]

    @staticmethod
    def _edge_cond(alias: str, terms: Sequence[Tuple[Sequence[str], Optional[Sequence[str]]]]) -> Tuple[str, list]:
        """(mã thực thể đã mở rộng, vai trò) … → điều kiện HOẶC trên bảng doc_entities mang bí danh `alias`."""
        parts, args = [], []
        for ids, roles in terms:
            p = f"{alias}.entity_id IN ({','.join('?' * len(ids))})"
            args += list(ids)
            if roles:
                p += f" AND {alias}.vai_tro IN ({','.join('?' * len(roles))})"
                args += list(roles)
            parts.append(f"({p})")
        return "(" + " OR ".join(parts) + ")", args

    def count_docs_for_entities(self, entity_ids: Sequence[str], vai_tro: Optional[Sequence[str]] = None,
                                descendants: bool = True, cap: int = 100_000) -> int:
        """Số văn bản nối với thực thể (gồm thực thể con), dừng đếm ở `cap` để không quét hết một thực thể rất lớn."""
        ids = self.expand_entities(entity_ids) if descendants else list(entity_ids)
        if not ids:
            return 0
        cond, args = self._edge_cond("de", [(ids, vai_tro)])
        sql = (f"SELECT COUNT(*) FROM (SELECT DISTINCT de.doc_id FROM doc_entities de JOIN documents d "
               f"ON d.doc_id = de.doc_id WHERE {cond} LIMIT ?)")
        with self._conn() as c:
            return c.execute(sql, [*args, cap]).fetchone()[0]

    def docs_for_entity_groups(self, groups: Sequence[Sequence[Tuple[Sequence[str], Optional[Sequence[str]]]]],
                               descendants: bool = True, limit: Optional[int] = None) -> List[str]:
        """
        Giao giữa các nhóm, hợp trong mỗi nhóm, tính hết trong SQLite (không kéo tập văn bản về Python).
        groups = [[([entity_id…], vai_tro | None), …], …]: mỗi nhóm là một cụm tên trong câu hỏi; descendants=False khi
        người gọi đã tự mở rộng thực thể con (expand_entities) để khỏi mở rộng lại.
        Câu lệnh chạy từ nhóm ĐẦU rồi dò các nhóm còn lại bằng EXISTS theo doc_id, nên người gọi xếp nhóm nhỏ nhất lên đầu.
        `limit`: dừng sớm (người gọi chỉ cần biết phạm vi có vượt ngưỡng hay không).
        """
        conds: List[Tuple[str, list]] = []
        for i, group in enumerate(groups):
            terms = []
            for eids, roles in group:
                ids = self.expand_entities(eids) if descendants else list(eids)
                if ids:
                    terms.append((ids, roles))
            if not terms:
                return []
            conds.append(self._edge_cond("x" if i == 0 else f"y{i}", terms))
        if not conds:
            return []
        sql = f"SELECT DISTINCT x.doc_id FROM doc_entities x JOIN documents d ON d.doc_id = x.doc_id WHERE {conds[0][0]}"
        args = list(conds[0][1])
        for i, (cond, a) in enumerate(conds[1:], start=1):
            sql += f" AND EXISTS (SELECT 1 FROM doc_entities y{i} WHERE y{i}.doc_id = x.doc_id AND {cond})"
            args += a
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        with self._conn() as c:
            return [r[0] for r in c.execute(sql, args)]

    def entity_doc_counts(self, entity_id: str) -> Dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT de.vai_tro, COUNT(*) FROM doc_entities de JOIN documents d ON d.doc_id = de.doc_id "
                             "WHERE de.entity_id = ? GROUP BY de.vai_tro ORDER BY 2 DESC", (entity_id,)).fetchall()
        return {r[0]: r[1] for r in rows}

    def set_doc_map_columns(self, rows: Sequence[Tuple[str, str, str, str]]) -> None:
        """(doc_id, huong, muc_nhay_cam, trang_thai_hieu_luc): cột lọc nhanh của bản đồ trên documents."""
        with self._write_lock, self._conn() as c:
            c.executemany("UPDATE documents SET huong = ?, muc_nhay_cam = ?, trang_thai_hieu_luc = ? WHERE doc_id = ?",
                          [(h or None, m or None, t or None, d) for d, h, m, t in rows])

    def doc_map_columns(self, doc_ids: Sequence[str]) -> Dict[str, Dict[str, str]]:
        out: Dict[str, Dict[str, str]] = {}
        with self._conn() as c:
            for part in self._parts(doc_ids):
                for r in c.execute(f"SELECT doc_id, {', '.join(_DOC_MAP_COLUMNS)} FROM documents "
                                   f"WHERE doc_id IN ({','.join('?' * len(part))})", part):
                    out[r["doc_id"]] = {k: r[k] or "" for k in _DOC_MAP_COLUMNS}
        return out

    def prune_entities(self) -> int:
        """Xóa thực thể gom tự động (…:auto-…) không còn cạnh nào và không có cách viết người duyệt đã thêm."""
        with self._write_lock, self._conn() as c:
            dead = [r[0] for r in c.execute(
                "SELECT e.entity_id FROM entities e WHERE e.entity_id LIKE '%:auto-%' "
                "AND NOT EXISTS (SELECT 1 FROM doc_entities de WHERE de.entity_id = e.entity_id) "
                "AND NOT EXISTS (SELECT 1 FROM entity_aliases a WHERE a.entity_id = e.entity_id AND a.nguon = ?)",
                (NGUON_DUYET,))]
            for part in self._parts(dead):
                marks = ",".join("?" * len(part))
                c.execute(f"DELETE FROM entity_aliases WHERE entity_id IN ({marks})", part)
                c.execute(f"DELETE FROM entities WHERE entity_id IN ({marks})", part)
        return len(dead)

    def map_stats(self) -> Dict[str, Dict[str, int]]:
        with self._conn() as c:
            ent = {r[0]: r[1] for r in c.execute("SELECT loai, COUNT(*) FROM entities WHERE con_hieu_luc = 1 GROUP BY loai")}
            edges = {r[0]: r[1] for r in c.execute("SELECT vai_tro, COUNT(*) FROM doc_entities GROUP BY vai_tro")}
            docs = c.execute("SELECT COUNT(DISTINCT doc_id) FROM doc_entities").fetchone()[0]
        return {"thuc_the": ent, "canh": edges, "van_ban": {"co_canh": docs}}
