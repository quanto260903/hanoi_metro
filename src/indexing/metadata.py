"""
Hanoi Metro AI Agent - Document Metadata Correction (số hiệu, ngày ban hành, loại văn bản).
Bộ tách thể thức (structure.py) đọc dòng "Số:", "ngày … tháng … năm …"; văn bản ký số để trống các ô này rồi đóng số, ngày,
tháng thành các dòng rời ("16621 / 14 / 10"), còn bản scan dễ đọc nhầm chữ viết tay hoặc bắt nhầm ngày của văn bản viện dẫn.
Ở đây đối chiếu thêm ba nguồn: dòng đóng rời, tên file văn thư đặt, ngày ký số trong PDF.
Số, ngày gõ máy trên trang có sẵn chữ đáng tin hơn tên file; trên trang scan (chữ viết tay) thì ngược lại – xem ảnh 16 văn bản
lệch số 17/12/2026: 5/5 bản gõ máy kho đúng, 10/11 bản viết tay tên file đúng. Ngoại lệ đã xem tận mắt: config/metadata/sua_tay.csv.
Đo 17/12/2026: ngày trong kho khác tên file → chữ ký số xác nhận tên file đúng 74 lần, kho đúng 4 lần.
"""

import csv
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.indexing.structure import admin_from_filename, iso_date, loai_vb_from_so_hieu, split_loai_vb
from src.retrieval.query import KNOWN_TYPES
from src.text.codes import normalize_code
from src.text.normalize import fold

_HEAD_LINES = 45
_SIGN_GAP = 30          # ngày trong kho lệch khoảng ký số quá số ngày này là ngày của văn bản khác
_RX_NUMERIC = re.compile(r"\d{1,5}(?:\s+\d{1,4})*")
_RX_SIGN = re.compile(rb"/M\s*\(D:(\d{8})")
_RX_ADMIN = re.compile(r"cong hoa xa hoi chu nghia|doc lap|kinh gui|\bso\s*:")
_RX_LETTER = re.compile(r"cong hoa xa hoi chu nghia|kinh gui")
# bản scan văn thư Thành ủy: "A26.01-VBĐ - VP XVIII-CV-1921-2026_dadongdau" = 1921-CV/VPTU
_RX_PARTY = re.compile(r"-\s*(TU|VP)\s*XVIII-([A-ZĐ]{2,3})-0*(\d+)-(20\d\d)")
_RX_LEGAL = re.compile(r"/(?:QĐ|NQ|TT|NĐ)-")          # văn bản quy phạm: số hiệu có cả năm ("58/2025/QĐ-CTUBND")
_RX_TAIL = re.compile(r"^\W*S[ốo]\s*:?\s*/?\s*((?:20\d\d\s*/\s*)?[A-ZĐ][A-ZĐa-z0-9&]*(?:\s*[-/&]\s*[A-ZĐ][A-ZĐa-z0-9&]*)+)\s*\W*$")
_RX_DATELINE = re.compile(r"^\W*[A-ZĐÀ-Ỹ][^\d,]{2,30},\s*ngày\s*(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(20\d\d)\W*$", re.I)
_RX_YEAR = re.compile(r"nam\s*(20\d\d)")
_RX_NAME_DATES = (
    (re.compile(r"ng[àa]y\s*(\d{1,2})[./_ -]?(\d{1,2})[./_ -]?(20\d\d)(?!\d)", re.I), (3, 2, 1)),
    (re.compile(r"(?<![\d.])(\d{1,2})[.-](\d{1,2})[.-](20\d\d)(?!\d)"), (3, 2, 1)),
    (re.compile(r"(?<!\d)(\d\d)(\d\d)(20[12]\d)(?!\d)"), (3, 2, 1)),
    (re.compile(r"(?<!\d)(20[12]\d)[. _-]?(\d\d)[. _-]?(\d\d)(?!\d)"), (1, 2, 3)),
)
# mã tài liệu kỹ thuật dự án ("CIDM000341811_EN", "PIC-OMP-PRC-…", "HMC-L3-TL-00403", "VC2-IMP-TRE-…")
_RX_TECH = re.compile(r"CIDM\d|[A-Z][A-Z0-9]{2}-[A-Z0-9]{2,3}-[A-Z]{2,3}-|[A-Z]{3}-[A-Z]{3}-|UJV|DTR")
# loại tài liệu không phải văn bản hành chính, nhận theo chữ mở đầu tên file
_NAME_TYPES = (
    ("PL", r"phu luc|pl\b|appendix|annex|bieu\b|mau so"), ("QTr", r"quy trinh"), ("STAY", r"so tay|huong dan van hanh"),
    ("TCh", r"(?:du thao )?(?:tcvn|qcvn)|tieu chuan|quy chuan"), ("PA", r"phuong an"), ("QyĐ", r"quy dinh|quy tac|bien phap quan ly"),
    ("BB", r"bien ban|bb\b"), ("TTr", r"to trinh|ttr\b"), ("QC", r"quy che"), ("KH", r"ke hoach"), ("BC", r"bao cao|bc\b"),
    ("QĐ", r"quyet dinh|qd\b"), ("CV", r"cong van|cv\b|cong thu|letter"), ("GM", r"giay moi|gm\b"), ("TB", r"thong bao|tbkl|tb\b"),
)
_RX_NAME_LEAD = re.compile(r"^(?:[\d\s._()-]+|du ?_?thao\b|mau\b|ban\s+so\s+sanh\b|signed-?)+")


@dataclass
class Evidence:
    """Những gì đọc được ngoài các trường đã lưu."""
    name: str
    head: List[str] = field(default_factory=list)       # các dòng đầu trang 1, chưa bỏ khối thể thức
    signed: Sequence[str] = ()                          # các ngày ký số, tăng dần
    typed: bool = True                                  # trang 1 có sẵn chữ (False = đọc từ ảnh scan)


@dataclass
class Fix:
    truong: str
    cu: str
    moi: str
    nguon: str


def signing_dates(path: Path) -> List[str]:
    """Ngày của các chữ ký số trong PDF (ISO, tăng dần); không có chữ ký → []."""
    try:
        data = path.read_bytes()
    except OSError:
        return []
    if b"/ByteRange" not in data:
        return []
    found = {iso_date(int(x[6:]), int(x[4:6]), int(x[:4])) for x in (m.decode() for m in _RX_SIGN.findall(data))}
    return sorted(d for d in found if d)


def stamp(head: Sequence[str]) -> Tuple[str, str]:
    """Số và ngày đóng thành dòng rời ở phần đầu: ["16621", "14", "10"] + "năm 2025" → ("16621", "2025-10-14")."""
    year = _RX_YEAR.search(" ".join(fold(x) for x in head[:_HEAD_LINES]))
    run: List[str] = []
    for line in [*head[:_HEAD_LINES], "."]:
        if _RX_NUMERIC.fullmatch(line.strip()):
            run += line.split()
            continue
        if len(run) >= 3:
            y = run[3] if len(run) > 3 and re.fullmatch(r"20\d\d", run[3]) else year.group(1) if year else ""
            if y and len(run) <= 4:
                return run[0].lstrip("0"), iso_date(int(run[1]), int(run[2]), int(y))
            return "", ""
        run = []
    return "", ""


def name_date(name: str, strict: bool = False) -> str:
    """Ngày trong tên file; strict: chỉ dạng văn thư ghi rõ "ngày …"."""
    for rx, (y, m, d) in _RX_NAME_DATES[:1] if strict else _RX_NAME_DATES:
        for found in rx.finditer(name):
            iso = iso_date(int(found.group(d)), int(found.group(m)), int(found.group(y)))
            if iso:
                return iso
    return ""


def printed_date(ev: Evidence) -> str:
    """Ngày gõ máy ở dòng địa danh "Hà Nội, ngày 08 tháng 01 năm 2026"; trang scan → ""."""
    if not ev.typed:
        return ""
    m = next((x for x in map(_RX_DATELINE.match, ev.head[:25]) if x), None)
    return iso_date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else ""


def _near(day: str, signed: Sequence[str], gap: int) -> bool:
    d = date.fromisoformat(day)
    return date.fromisoformat(signed[0]) - timedelta(gap) <= d <= date.fromisoformat(signed[-1]) + timedelta(gap)


def resolve_date(stored: str, ev: Evidence, today: date) -> Tuple[str, str]:
    """(ngày ban hành, nguồn); nguồn rỗng = giữ giá trị đang có."""
    sane = lambda v: bool(v) and "1990" <= v[:4] and v <= (today + timedelta(1)).isoformat()      # noqa: E731
    named, stamped = name_date(ev.name, strict=True), stamp(ev.head)[1]
    named, stamped = named if sane(named) else "", stamped if sane(stamped) else ""
    current = stored if sane(stored) else ""
    if ev.signed:
        for value, source in ((stamped, "số và ngày đóng trên văn bản"), (named, "tên file")):
            if value and _near(value, ev.signed, 1):
                return (value, source) if value != current else (current, "")
        if current and _near(current, ev.signed, _SIGN_GAP):
            return current, ""
    printed = printed_date(ev)
    if sane(printed):
        return printed, "ngày in trên văn bản" if printed != current else ""
    if named:
        return (named, "tên file") if named != current else (current, "")
    admin = bool(_RX_ADMIN.search(" ".join(fold(x) for x in ev.head)))
    if stamped and admin and not current:
        return stamped, "số và ngày đóng trên văn bản"
    if ev.signed and not _RX_TECH.match(ev.name) and sane(ev.signed[-1]):
        return ev.signed[-1], "ngày ký số"
    if current or _RX_TECH.match(ev.name):
        return current, "ngày không hợp lệ" if stored and not current else ""
    loose = name_date(ev.name)
    if sane(loose):
        return loose, "tên file"
    return "", "ngày không hợp lệ" if stored else ""


def resolve_number(stored: str, day: str, ev: Evidence) -> Tuple[str, str]:
    """(số hiệu, nguồn). Chỉ thay phần SỐ khi số đóng rời có ngày khớp ngày văn bản; không suy đoán từ chữ trong nội dung."""
    party = _RX_PARTY.search(ev.name)
    if party:
        org = "TU" if party.group(1) == "TU" else "VPTU"
        value = normalize_code(f"{party.group(3)}-{party.group(2)}/{org}")
        return (value, "tên file") if value != stored else (stored, "")
    number, stamped_day = stamp(ev.head)
    trusted = number if number and stamped_day and stamped_day == day else ""
    m = re.match(r"(\d+)((?:/20\d\d)?/.+)$", stored)
    if trusted and (not stored[:1].isdigit() or (m and m.group(1).lstrip("0") != trusted)):
        # đuôi (loại – cơ quan) lấy ở dòng "Số:    /SXD-ĐSĐT" của chính văn bản, không có thì ở số hiệu đang lưu ("/VP-KT");
        # đang có số mà văn bản không có dòng "Số:" (phụ lục, biểu) → số đóng rời là của văn bản khác, giữ nguyên
        printed = next((x.group(1) for x in map(_RX_TAIL.match, ev.head[:20]) if x), "")
        year = bool(m) and re.fullmatch(r"20\d\d", m.group(1)) is not None
        if m and not printed and not year:
            return stored, ""
        tail = "/" + (printed or (m.group(2) if m else stored)).lstrip("/") if printed or stored else ""
        if year and _RX_LEGAL.match(tail):
            tail = f"/{m.group(1)}{tail}"
        if trusted in re.findall(r"\d+", tail):
            return stored, ""
        if tail and tail != "/":
            return normalize_code(trusted + tail), "số và ngày đóng trên văn bản"
    printed = next((normalize_code(x.group(1)) for x in map(_RX_TAIL.match, ev.head[:20]) if x), "")
    if m and printed and m.group(2).lstrip("/").startswith(printed + "-"):
        return f"{m.group(1)}/{printed}", "đuôi số hiệu in trên văn bản"      # "4606/TTR-SNV-T": "T" là chữ đầu của trích yếu
    if not ev.typed and stored[:1].isdigit() and not trusted and not _RX_TECH.match(ev.name) and not re.match(r"HMC-L\d", ev.name):
        guess, _ = admin_from_filename(ev.name)
        (n_old, _, t_old), (n_new, _, t_new) = stored.partition("/"), guess.partition("/")
        if guess and len(t_old) > 2 and fold(t_new).startswith(fold(t_old) + "-"):
            t_new, guess = t_old, f"{n_new}/{t_old}"          # "427-BC-XN3 - KQ hoạt động": "KQ" là chữ đầu của trích yếu
        if guess and n_old.lstrip("0") != n_new.lstrip("0") and (fold(t_old) == fold(t_new) or len(t_old) <= 2):
            return guess, "tên file (số viết tay)"
    if not stored:
        stem = re.sub(r"(?<=\d)\.(?=[A-ZĐ])|(?<=[A-ZĐa-z])\.(?=[A-ZĐ])", "-", ev.name)
        guess, guess_day = admin_from_filename(stem)
        if guess and guess_day and not _RX_TECH.match(ev.name):
            return guess, "tên file"
    return stored, ""


def resolve_type(stored: str, so_hieu: str, ev: Evidence) -> Tuple[str, str]:
    if stored:
        return stored, ""
    if _RX_TECH.match(ev.name) and not _RX_LETTER.search(" ".join(fold(x) for x in ev.head)):
        return "TLKT", "mã tài liệu"
    lead = _RX_NAME_LEAD.sub("", re.sub(r"[_]+", " ", fold(ev.name))).strip(" -._")
    if re.match(r"phu luc|pl\b|s?pl ", lead):
        return "PL", "tên file"
    if so_hieu and "/" in so_hieu:
        code = loai_vb_from_so_hieu(so_hieu)
        return (code if code in KNOWN_TYPES else "CV"), "số hiệu"
    for code, rx in _NAME_TYPES:
        if re.match(rf"(?:{rx})", lead):
            return code, "tên file"
    for line in ev.head[:15]:
        text = line.strip("#*| ")
        if re.match(r"phu luc\b", fold(text)):
            return "PL", "tiêu đề"
        code, _ = split_loai_vb(text)
        if code and len(text) < 100:
            return code, "tiêu đề"
    if re.match(r"JXGC-", ev.name):
        return "QTr", "mã tài liệu"
    if "(ban cuoi" in fold(ev.name).replace("（", "("):      # bộ quy định vận hành tuyến 2A "137 trình tự quản lý … (bản cuối)"
        return "QyĐ", "tên file"
    return "", ""


def resolve(so_hieu: str, ngay: str, loai: str, ev: Evidence, today: Optional[date] = None,
            manual: Optional[Dict[str, str]] = None) -> List[Fix]:
    """Các sửa đổi cần áp cho một văn bản (rỗng = không đổi)."""
    day, day_src = resolve_date(ngay, ev, today or date.today())
    number, number_src = resolve_number(so_hieu, day, ev)
    kind, kind_src = resolve_type(loai, number, ev)
    if re.search(r"[-/](?:DSHN|QD)(?=-|$)", number):       # OCR bỏ dấu gạch chữ Đ: "1188/QĐ-DSHN"
        number = re.sub(r"(?<=[-/])QD(?=-|$)", "QĐ", re.sub(r"(?<=[-/])DSHN(?=-|$)", "ĐSHN", number))
        number_src = number_src or "chuẩn hóa chữ Đ"
    rows = [("ngay_ban_hanh", ngay, day, day_src), ("so_hieu", so_hieu, number, number_src), ("loai_vb", loai, kind, kind_src)]
    rows = [(t, old, manual[t], "đã xem bản gốc") if manual and t in manual else (t, old, new, src) for t, old, new, src in rows]
    return [Fix(*r) for r in rows if r[1] != r[2]]


def first_page_typed(markdown: str) -> bool:
    m = re.search(r"<!--\s*TRANG\s+1\s*\[([A-Z_]+)\]", markdown)
    return m is None or m.group(1) in ("DIRECT_TEXT", "DOCX", "XLSX")


def load_manual(path: Path) -> Dict[str, Dict[str, str]]:
    """Giá trị người đã mở bản gốc xác nhận (doc_id, truong, gia_tri, ghi_chu): thắng mọi quy tắc."""
    out: Dict[str, Dict[str, str]] = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                out.setdefault(row["doc_id"].strip().lower(), {})[row["truong"].strip()] = row["gia_tri"].strip()
    return out


def head_lines(markdown: str) -> List[str]:
    """Các dòng có chữ của trang 1 (bỏ frontmatter và dấu trang)."""
    body = markdown.split("---", 2)[-1] if markdown.startswith("---") else markdown
    first = re.split(r"<!--\s*TRANG\s+2\b", body)[0]
    return [x.strip() for x in first.splitlines() if x.strip() and not x.lstrip().startswith("<!--")][:_HEAD_LINES]


def summary(fixes: Dict[str, List[Fix]]) -> Dict[Tuple[str, str, str], int]:
    out: Dict[Tuple[str, str, str], int] = {}
    for fix in (f for rows in fixes.values() for f in rows):
        key = (fix.truong, "sửa" if fix.cu else "bổ sung", fix.nguon)
        out[key] = out.get(key, 0) + 1
    return out
