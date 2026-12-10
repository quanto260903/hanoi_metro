"""
Hanoi Metro AI Agent - Hỏi lại viết tắt lạ và sổ cách viết chờ duyệt.

Câu hỏi có một viết tắt agent chưa biết (không có trong bản đồ thực thể, không có trong từ điển viết tắt đã duyệt,
không xuất hiện trong phần kho người hỏi được xem) → không đoán nghĩa mà hỏi lại, kèm vài thực thể có cách viết gần giống.

Người dùng trả lời → nghĩa đó được dùng ngay, nhưng chỉ trong cuộc trò chuyện ấy (đọc lại từ lịch sử tin nhắn:
gateway không giữ trạng thái), và được ghi vào sổ chờ duyệt. Chỉ sau khi cán bộ duyệt (python -m src.map duyet-ten)
cách viết mới dùng chung cho mọi người, nên một người trả lời nhầm không làm lệch kết quả của người khác.

Sổ không ghi nội dung câu hỏi (giống nhật ký truy cập): chỉ ghi từ, nghĩa được chọn, email người xác nhận.
Gateway và lệnh duyệt chạy ở hai tiến trình: sổ được ghi kiểu thay thế nguyên tử, hai lần ghi trùng thời điểm
có thể mất một lượt đếm xác nhận nhưng không hỏng file.
"""

import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.store.base import Entity, Filters, alias_key

CHO_DUYET, DA_DUYET, TU_CHOI = "cho_duyet", "da_duyet", "tu_choi"
THUC_THE, VIET_TAT = "thuc_the", "viet_tat"
MARKER = "**Cần làm rõ:**"

_RX_MARKER = re.compile(r"^\*\*Cần làm rõ:\*\*\s*`([^`\n]{1,40})`")
_RX_OPTION = re.compile(r"^(\d{1,2})\.\s+\*\*(.+?)\*\*\s*$", re.M)
_RX_WORD = re.compile(r"[0-9A-Za-zÀ-ỹĐđ&\-]+")
_LETTER = "0-9A-Za-zÀ-ỹĐđ"
_SKIP_REPLIES = {"bo qua", "bo", "khong", "khong phai", "khong biet", "thoi", "skip"}
# lời đáp xã giao: KHÔNG phải nghĩa của viết tắt ("XNVH2A là ok" lọt vào sổ chờ duyệt) → hỏi lại lần nữa
_NOT_AN_ANSWER = {"ok", "oke", "okay", "uh", "um", "u", "vang", "da", "roi", "duoc", "dong y", "co", "chua", "cam on",
                  "thanks", "chao", "xin chao", "hello", "hi", "hmm", "a", "uhm"}
_RX_PICK = re.compile(r"(?:so|chon|phuong an|y)?\s*(\d{1,2})")
_RX_LEAD = re.compile(r"^\s*(?:là|nghĩa là|tức là|viết tắt của|=|:|-)\s*", re.I)
_MAX_MEANING = 120
# chữ đứng ngay trước / sau cho biết đó là tên riêng của tổ chức (SAMAN, ABE…), không phải viết tắt cần hỏi
_ORG_BEFORE = {"cong ty", "tap doan", "ngan hang", "lien danh", "nha thau", "doi tac", "tong cong ty",
               "tnhh", "co phan", "cty", "jsc", "group", "corporation", "corp", "company"}
# so theo chữ gốc (không bỏ dấu): "co." là Company, "có" thì không
_ORG_AFTER = {"jsc", "co.", "co.,", "ltd", "ltd.", "corp", "corp.", "corporation", "group", "inc", "inc.", "company",
              "limited", "plc", "gmbh"}
_MAX_CONFIRMERS = 50


def term_key(term: str) -> str:
    """Khóa so sánh một viết tắt: "XN-2A", "xn 2a", "XN2A" → "xn2a"."""
    return "".join(alias_key(term).split())


def _org_name(chunks: Sequence[str], pos: int) -> bool:
    """Từ ở vị trí pos là tên tổ chức: 1–3 chữ ngay trước là "Công ty", "Tập đoàn"…, hoặc ngay sau là "JSC", "Co.", "Ltd"…"""
    # cả cụm chữ in hoa liền nhau quanh pos là một tên ("Công ty SAMAN ABE Việt Nam"): xét chữ trước và sau CỤM
    # "Liên danh QZX – KLM", "A & B": dấu nối nằm trong cụm tên
    part = lambda c: looks_abbreviation(c.strip(",.;:()")) or c in ("–", "-", "&", "+")
    start, end = pos, pos
    while start > 0 and part(chunks[start - 1]):
        start -= 1
    while end + 1 < len(chunks) and part(chunks[end + 1]):
        end += 1
    # chữ chỉ tổ chức đứng trước cụm, hoặc nằm ở đầu cụm khi cả tên viết hoa ("CÔNG TY SAMAN")
    words = alias_key(" ".join(chunks[max(0, start - 3):end + 1])).split()
    grams = {" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, min(i + 3, len(words)) + 1)}
    if grams & _ORG_BEFORE:
        return True
    after = chunks[end + 1].lower().rstrip(",;:)") if end + 1 < len(chunks) else ""
    return after in _ORG_AFTER or after.rstrip(".,") + "." in _ORG_AFTER


def looks_abbreviation(token: str) -> bool:
    """Chữ in hoa (≥ 2 chữ cái: XNVH, PKT) hoặc chữ lẫn số (xnvh2a); "T3", "2024" không tính.
    Từ 3 chữ số trở lên (serial N3K93180, mã thiết bị) là mã, không phải viết tắt: nhánh tìm mã xử lý, không hỏi nghĩa."""
    core = token.replace("&", "").replace("-", "")
    if not 2 <= len(core) <= 15:
        return False
    letters = [ch for ch in core if ch.isalpha()]
    if len(letters) < 2 or sum(ch.isdigit() for ch in core) >= 3:
        return False
    return all(ch.isupper() for ch in letters) or any(ch.isdigit() for ch in core)


@dataclass
class Resolution:
    """Cách hiểu một viết tắt. kind rỗng: người dùng chọn bỏ qua, tìm đúng theo chữ đã gõ."""
    term: str
    kind: str = ""
    target: str = ""          # entity_id (thuc_the) hoặc nghĩa đầy đủ (viet_tat)
    label: str = ""           # chữ thay vào câu hỏi


@dataclass
class Clarified:
    ask: str = ""                                               # khác rỗng: trả câu hỏi lại này, không tìm kiếm
    turns: List[Tuple[str, str]] = field(default_factory=list)  # (vai, nội dung) đã thay nghĩa
    notes: List[str] = field(default_factory=list)


_REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS ten_cho_duyet (
    ma TEXT PRIMARY KEY, tu TEXT NOT NULL, loai TEXT, dich TEXT, ten_dich TEXT, trang_thai TEXT NOT NULL,
    so_lan INTEGER NOT NULL DEFAULT 0, tao_luc TEXT, cap_nhat TEXT, nguoi_duyet TEXT, ngay_duyet TEXT, ghi_chu TEXT);
CREATE TABLE IF NOT EXISTS ten_xac_nhan (ma TEXT NOT NULL, nguoi TEXT NOT NULL, PRIMARY KEY (ma, nguoi));
"""
_REVIEW_COLS = ("ma", "tu", "loai", "dich", "ten_dich", "trang_thai", "so_lan", "tao_luc", "cap_nhat", "nguoi_duyet",
                "ngay_duyet", "ghi_chu")


class TermReview:
    """Sổ chờ duyệt (SQLite): mỗi mục là một cặp (từ, nghĩa); nhiều người xác nhận cùng cặp thì tăng so_lan.

    Mỗi lần ghi là một giao dịch BEGIN IMMEDIATE: nhiều tiến trình (gateway, lệnh duyệt) ghi cùng lúc không mất lượt đếm
    như khi còn là file JSON đọc–sửa–ghi đè. Đường dẫn .json (cấu hình cũ) → dùng file .sqlite cùng tên; lần đầu tự
    chuyển các mục từ file JSON cũ sang (file JSON giữ nguyên làm bản lưu)."""

    def __init__(self, path: Path):
        path = Path(path)
        self.path = path.with_suffix(".sqlite") if path.suffix.lower() == ".json" else path
        self.legacy = self.path.with_suffix(".json")
        self._ready = False

    def _conn(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        if not self._ready:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(_REVIEW_SCHEMA)
            self._migrate(c)
            self._ready = True
        return c

    def _migrate(self, c: sqlite3.Connection) -> None:
        if not (self.legacy and self.legacy.exists()) or c.execute("SELECT COUNT(*) FROM ten_cho_duyet").fetchone()[0]:
            return
        items = json.loads(self.legacy.read_text(encoding="utf-8")).get("muc", [])
        c.execute("BEGIN IMMEDIATE")
        for i in items:
            c.execute(f"INSERT OR IGNORE INTO ten_cho_duyet ({','.join(_REVIEW_COLS)}) VALUES ({','.join('?' * len(_REVIEW_COLS))})",
                      [i.get(k, 0 if k == "so_lan" else None) for k in _REVIEW_COLS])
            for who in i.get("nguoi_xac_nhan", []):
                c.execute("INSERT OR IGNORE INTO ten_xac_nhan VALUES (?, ?)", (i["ma"], who))
        c.execute("COMMIT")

    @staticmethod
    def _row(c: sqlite3.Connection, r: sqlite3.Row) -> dict:
        item = {k: r[k] for k in _REVIEW_COLS if r[k] is not None}
        item["nguoi_xac_nhan"] = [x[0] for x in c.execute("SELECT nguoi FROM ten_xac_nhan WHERE ma = ? ORDER BY rowid", (r["ma"],))]
        return item

    def items(self, status: Optional[str] = None) -> List[dict]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT * FROM ten_cho_duyet" + (" WHERE trang_thai = ?" if status else "") + " ORDER BY rowid",
                             (status,) if status else ()).fetchall()
            return [self._row(c, r) for r in rows]

    def get(self, ma: str) -> Optional[dict]:
        with closing(self._conn()) as c:
            r = c.execute("SELECT * FROM ten_cho_duyet WHERE ma = ?", (ma,)).fetchone()
            return self._row(c, r) if r else None

    def record(self, res: Resolution, user: str) -> dict:
        ma = hashlib.md5(f"{term_key(res.term)}|{res.kind}|{alias_key(res.target)}".encode()).hexdigest()[:8]
        now = time.strftime("%Y-%m-%d %H:%M")
        who = (user or "").strip().lower() or "(không rõ)"
        with closing(self._conn()) as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute("INSERT OR IGNORE INTO ten_cho_duyet (ma, tu, loai, dich, ten_dich, trang_thai, so_lan, tao_luc) "
                          "VALUES (?, ?, ?, ?, ?, ?, 0, ?)", (ma, res.term, res.kind, res.target, res.label, CHO_DUYET, now))
                c.execute("UPDATE ten_cho_duyet SET so_lan = so_lan + 1, cap_nhat = ? WHERE ma = ?", (now, ma))
                if c.execute("SELECT COUNT(*) FROM ten_xac_nhan WHERE ma = ?", (ma,)).fetchone()[0] < _MAX_CONFIRMERS:
                    c.execute("INSERT OR IGNORE INTO ten_xac_nhan VALUES (?, ?)", (ma, who))
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise
            return self._row(c, c.execute("SELECT * FROM ten_cho_duyet WHERE ma = ?", (ma,)).fetchone())

    def decide(self, ma: str, status: str, reviewer: str, kind: str = "", target: str = "", label: str = "",
               note: str = "") -> Optional[dict]:
        with closing(self._conn()) as c:
            c.execute("BEGIN IMMEDIATE")
            if not c.execute("SELECT 1 FROM ten_cho_duyet WHERE ma = ?", (ma,)).fetchone():
                c.execute("ROLLBACK")
                return None
            if kind:
                c.execute("UPDATE ten_cho_duyet SET loai = ?, dich = ?, ten_dich = ? WHERE ma = ?",
                          (kind, target, label or target, ma))
            c.execute("UPDATE ten_cho_duyet SET trang_thai = ?, nguoi_duyet = ?, ngay_duyet = ? WHERE ma = ?",
                      (status, reviewer, time.strftime("%Y-%m-%d %H:%M"), ma))
            if note:
                c.execute("UPDATE ten_cho_duyet SET ghi_chu = ? WHERE ma = ?", (note[:200], ma))
            c.execute("COMMIT")
            return self._row(c, c.execute("SELECT * FROM ten_cho_duyet WHERE ma = ?", (ma,)).fetchone())

    def approved(self) -> Dict[str, List[Resolution]]:
        out: Dict[str, List[Resolution]] = {}
        for i in self.items(DA_DUYET):
            out.setdefault(term_key(i["tu"]), []).append(Resolution(i["tu"], i["loai"], i["dich"], i["ten_dich"]))
        return out


class Clarifier:
    def __init__(self, entity_map, store, abbrev, review: TermReview, suggestions: int = 3,
                 ignore: Iterable[str] = (), max_words: int = 40):
        self.max_words = max_words      # tin nhắn dài hơn = nội dung dán vào (bảng, văn bản), không phải câu hỏi tự gõ
        self.entity_map = entity_map
        self.store = store
        self.abbrev = abbrev
        self.review = review
        self.suggestions = suggestions
        self.ignore = {x.strip().upper() for x in ignore if x.strip()}

    def handle(self, turns: Sequence[Tuple[str, str]], user: str = "", filters: Optional[Filters] = None) -> Clarified:
        approved = self.review.approved()
        learned: Dict[str, Resolution] = {}
        out: List[Tuple[str, str]] = []
        current: Optional[Resolution] = None
        pending: Optional[Tuple[str, str]] = None       # (từ, câu hỏi lại) khi câu trả lời hiện tại chưa dùng được
        i = 0
        while i < len(turns):
            role, text = turns[i]
            term = parse_marker(text) if role == "assistant" else None
            if term and out and out[-1][0] == "user" and i + 1 < len(turns) and turns[i + 1][0] == "user":
                reply = turns[i + 1][1]
                res = self.interpret(term, reply, parse_options(text))
                last = i + 1 == len(turns) - 1
                if res is not None:
                    learned[term_key(term)] = res
                    current = res if last else current
                    i += 2              # bỏ lượt hỏi lại và câu trả lời: câu hỏi gốc được hỏi lại với nghĩa đã chọn
                    continue
                if last and len(reply.split()) <= 3:
                    pending = (term, text)
            out.append((role, text))
            i += 1

        if pending is not None:
            return Clarified(ask=pending[1], turns=out)
        out = [(r, self.rewrite(t, learned, approved) if r == "user" else t) for r, t in out]
        notes: List[str] = []
        if current is not None and current.kind:
            self.review.record(current, user)
            notes.append(f"Đã hiểu “{current.term}” là {current.label} theo xác nhận của bạn. Cách hiểu này chỉ dùng "
                         "trong cuộc trò chuyện này cho tới khi cán bộ chuyên môn duyệt.")
        elif current is not None:
            notes.append(f"Đã tìm theo đúng chữ “{current.term}” như bạn gõ.")
        if out and out[-1][0] == "user":
            term = self.unknown(out[-1][1], set(learned) | set(approved), filters)
            if term:
                return Clarified(ask=self.question(term), turns=out, notes=notes)
        return Clarified(turns=out, notes=notes)

    # ------------------------------------------------------------------ nhận ra từ lạ
    def unknown(self, text: str, skip: Iterable[str] = (), filters: Optional[Filters] = None) -> Optional[str]:
        """Viết tắt đầu tiên trong câu mà agent không có cách nào hiểu; None nếu không có."""
        skip = set(skip)
        if self.max_words and len(text.split()) > self.max_words:
            return None                            # nội dung dán vào: hỏi từng tên riêng trong đó chỉ gây phiền
        covered = {w for _, key, _ in self.entity_map.matcher().find(text) for w in key.split()}
        chunks = text.split()
        for pos, chunk in enumerate(chunks):
            if "/" in chunk:                       # số hiệu văn bản (916/CV-VT&QLPT) do nhánh tìm mã xử lý
                continue
            if _org_name(chunks, pos):
                continue
            for token in _RX_WORD.findall(chunk):
                token = token.strip("&-")
                if not looks_abbreviation(token) or token.upper() in self.ignore or term_key(token) in skip:
                    continue
                words = alias_key(token).split()
                if not words or set(words) <= covered or self.entity_map.knows(" ".join(words)):
                    continue
                if self.abbrev is not None and self.abbrev.knows(token):
                    continue
                if self.store.term_in_corpus(token, filters):
                    continue
                return token
        return None

    def question(self, term: str) -> str:
        options = self.entity_map.suggest(term, self.suggestions)
        lines = [f"{MARKER} `{term}` chưa có trong danh mục tên gọi và từ điển viết tắt, cũng không thấy trong "
                 "tài liệu bạn được xem, nên tôi không đoán nghĩa của nó."]
        if options:
            lines += ["", "Có phải bạn muốn nói:", *[f"{n}. **{e.ten_chuan}**" for n, e in enumerate(options, 1)], "",
                      f"Trả lời bằng số thứ tự, hoặc gõ tên / nghĩa đầy đủ của `{term}`. "
                      "Gõ *bỏ qua* để tìm đúng theo chữ bạn đã gõ."]
        else:
            lines += ["", f"Bạn cho biết `{term}` là viết tắt của gì (tên đơn vị, cơ quan hoặc nghĩa đầy đủ)? "
                      "Gõ *bỏ qua* để tìm đúng theo chữ bạn đã gõ."]
        return "\n".join(lines)

    # ------------------------------------------------------------------ hiểu câu trả lời
    def interpret(self, term: str, reply: str, options: Sequence[str]) -> Optional[Resolution]:
        """Câu trả lời cho lượt hỏi lại → cách hiểu; None nếu đó không phải câu trả lời (người dùng hỏi sang việc khác)."""
        text = " ".join(reply.split())
        key = " ".join(alias_key(text).split())
        if key in _SKIP_REPLIES:
            return Resolution(term)
        if key in _NOT_AN_ANSWER:
            return None
        pick = _RX_PICK.fullmatch(key)
        if pick:
            n = int(pick.group(1))
            entity = self._entity_named(options[n - 1]) if 1 <= n <= len(options) else None
            return Resolution(term, THUC_THE, entity.entity_id, entity.ten_chuan) if entity else None
        found = [eid for eid, _, _ in self.entity_map.resolve(text)]
        if found:
            entity = self.store.entities(found[:1]).get(found[0])
            if entity is not None:
                return Resolution(term, THUC_THE, entity.entity_id, entity.ten_chuan)
        if text.endswith("?") or len(text.split()) > 12:
            return None
        meaning = re.sub(rf"(?i)^`?{re.escape(term)}`?", "", text)
        meaning = _RX_LEAD.sub("", meaning).strip(" .,;:\"'`“”")[:_MAX_MEANING]
        if len(term_key(meaning)) < 2:
            return None
        return Resolution(term, VIET_TAT, meaning, meaning)

    def _entity_named(self, name: str) -> Optional[Entity]:
        entities = self.store.entities(self.store.find_entities(name))
        return next((entities[e] for e in sorted(entities) if entities[e].ten_chuan == name), None) or \
            next(iter(entities.values()), None)

    # ------------------------------------------------------------------ thay nghĩa vào câu hỏi
    @staticmethod
    def rewrite(text: str, learned: Dict[str, Resolution], approved: Dict[str, List[Resolution]]) -> str:
        """"Văn bản của XNVH2A" → "Văn bản của Xí nghiệp Vận hành Tuyến 2A (XNVH2A)"; từ được duyệt nhiều nghĩa thì giữ nguyên."""
        meaning = {k: r for k, rs in approved.items() if len(rs) == 1 for r in rs}
        meaning.update(learned)
        meaning = {k: r for k, r in meaning.items() if r.kind}
        if not meaning:
            return text

        def swap(m: re.Match) -> str:
            res = meaning.get(term_key(m.group(0)))
            return f"{res.label} ({m.group(0)})" if res else m.group(0)

        rx = re.compile(rf"(?<![{_LETTER}])[{_LETTER}&\-]+(?![{_LETTER}])")
        return rx.sub(swap, text)


def parse_marker(text: str) -> Optional[str]:
    m = _RX_MARKER.match(text.strip())
    return m.group(1) if m else None


def parse_options(text: str) -> List[str]:
    return [name for _, name in sorted(((int(n), name) for n, name in _RX_OPTION.findall(text)), key=lambda x: x[0])]
