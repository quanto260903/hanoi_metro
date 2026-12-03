"""
Hanoi Metro AI Agent - Rà soát cơ quan tự gom: gợi ý gộp tên trùng / loại tên không phải cơ quan, cán bộ duyệt trong Excel.

    python -m src.map goi-y-gop [--out data/map/ra_soat_co_quan.xlsx]       # máy gợi ý, không đổi dữ liệu
    python -m src.map ap-dung-gop --file <file đã duyệt> --nguoi <email>     # áp dòng có cột Quyết định = gộp / loại

- Gộp: cách viết và liên kết văn bản của tên nguồn chuyển sang tên đích (`merge_entities`, nguồn "duyet"), giữ qua mọi
  lần dựng lại bản đồ.
- Loại: tên không phải cơ quan (chức danh, người, tiêu đề, cụm chung chung) ngừng hiệu lực, liên kết bị gỡ, và tên được
  ghi vào config/map/khong_phai_co_quan.txt để lần dựng lại sau không gom lại.
- Máy chỉ gợi ý; không dòng nào được áp nếu cán bộ chưa ghi Quyết định.
"""

import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.store.base import alias_key

DENY_FILE = "khong_phai_co_quan.txt"

# chuẩn hóa cách viết tắt trước khi so (đã bỏ dấu, chữ thường)
_ABBR = [(r"\bubnd\b", "uy ban nhan dan"), (r"\bubndtp\b", "uy ban nhan dan"), (r"\bql\b", "quan ly"),
         (r"\bqldsdt\b", "quan ly duong sat do thi"), (r"\bdsdt\b", "duong sat do thi"), (r"\bds\b", "duong sat"),
         (r"\bmtv\b", "mot thanh vien"), (r"\btnhh\b", "trach nhiem huu han"), (r"\bhh\b", "trach nhiem huu han"),
         (r"\bdshn\b", "duong sat ha noi"), (r"\bkhcn\b", "khoa hoc va cong nghe"), (r"\bgtvt\b", "giao thong van tai"),
         (r"\bttdhgt\b", "trung tam quan ly va dieu hanh giao thong"), (r"\bcand\b", "cong an nhan dan")]
_PLACE = {"thanh", "pho", "tp", "ha", "noi", "hn"}
# cấp / loại cơ quan: hai tên chỉ được gợi ý gộp khi cùng cấp (Bộ ≠ Sở ≠ Cục)
_LEVEL = re.compile(r"^(bo|so|cuc|tong cuc|uy ban nhan dan|ban|vien|trung tam|cong ty|tap doan|lien danh|van phong|hoi dong|"
                    r"thanh uy|dang uy|cong an|kho bac|ngan hang|truong|benh vien|chi cuc|thanh tra|kiem toan)\b")
# người / chức danh / cụm chung chung bị bóc nhầm thành cơ quan
_NOT_AGENCY = re.compile(
    r"^(cac\s+)?(d c|dong chi|ong|ba|chu tich|pho chu tich|pct|pgd|gd|giam doc|pho giam doc|tong giam doc|pho tong giam doc|"
    r"truong phong|pho truong phong|truong ban|pho truong ban|chu nhiem|pho chu nhiem|uy vien|chanh van phong|bi thu|"
    r"pho bi thu|thu truong|lanh dao|kinh gui|noi nhan|luu)\b"
    r"|^(cac\s+)?(phong|ban|don vi|so|nganh)( ban| don vi| nganh)*( thuoc| truc thuoc| lien quan)\b"
    r"|^ho\s?so van ban\b")


def clean(name: str) -> str:
    """Bỏ đuôi ghi chú dòng Nơi nhận: "PCT UBND TP Trương Việt Dũng; b/c)" → "PCT UBND TP Trương Việt Dũng"."""
    return re.split(r"[;:(]", name, maxsplit=1)[0].strip(" .,-–")


def core(name: str) -> str:
    k = alias_key(clean(name))
    for rx, full in _ABBR:
        k = re.sub(rx, full, k)
    return " ".join(w for w in k.split() if w not in _PLACE)


def level(name: str) -> str:
    m = _LEVEL.match(core(name))
    return m.group(1) if m else ""


def has_place(name: str) -> bool:
    return bool(set(alias_key(name).split()) & {"ha", "noi", "hn", "tp", "thanh"})


@dataclass
class Suggestion:
    src_id: str
    src_name: str
    src_docs: int
    action: str                   # gop | loai
    dst_id: str = ""
    dst_name: str = ""
    dst_docs: int = 0
    reason: str = ""
    confidence: str = ""          # cao | trung_binh


def suggest(entities: Sequence[Tuple[str, str]], doc_counts: Dict[str, int], catalog_ids: Sequence[str],
            ratio: float = 0.92) -> List[Suggestion]:
    """entities: (entity_id, tên) cơ quan còn hiệu lực. Chỉ gợi ý cho tên tự gom (auto-); đích ưu tiên danh mục chuẩn,
    rồi tên tự gom xuất hiện trong nhiều văn bản hơn."""
    catalog = set(catalog_ids)
    by_id = dict(entities)
    autos = sorted((e for e in by_id if e not in catalog), key=lambda e: -doc_counts.get(e, 0))
    cores = {e: core(t) for e, t in by_id.items()}
    levels = {e: level(t) for e, t in by_id.items()}
    out: List[Suggestion] = []
    for e in autos:
        name, n = by_id[e], doc_counts.get(e, 0)
        if _NOT_AGENCY.match(alias_key(clean(name))) or not cores[e]:
            out.append(Suggestion(e, name, n, "loai", reason="chức danh / người / cụm chung chung, không phải cơ quan",
                                  confidence="cao"))
            continue
        best: Optional[Tuple[tuple, str]] = None
        for e2 in list(catalog) + autos:
            if e2 == e or e2 not in by_id or (e2 not in catalog and doc_counts.get(e2, 0) <= n):
                continue
            if levels[e] != levels[e2] or not cores[e2]:
                continue
            r = 1.0 if cores[e] == cores[e2] else difflib.SequenceMatcher(None, cores[e], cores[e2]).ratio()
            if r < ratio:
                continue
            score = (e2 in catalog, r, doc_counts.get(e2, 0))
            if best is None or score > best[0]:
                best = (score, e2)
        if best:
            e2 = best[1]
            same = cores[e] == cores[e2]
            conf = "cao" if same and (has_place(name) or levels[e] not in ("uy ban nhan dan", "so", "ban")) else "trung_binh"
            why = "trùng tên sau khi chuẩn hóa viết tắt" if same else f"gần giống ({best[0][1]:.0%})"
            if conf == "trung_binh" and not has_place(name):
                why += "; tên không nêu địa phương – kiểm tra có đúng cơ quan này không"
            out.append(Suggestion(e, name, n, "gop", e2, by_id[e2], doc_counts.get(e2, 0), why, conf))
    return out


def load_deny(map_dir: Path) -> set:
    path = Path(map_dir) / DENY_FILE
    if not path.exists():
        return set()
    return {alias_key(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}


def add_deny(map_dir: Path, names: Sequence[str]) -> None:
    path = Path(map_dir) / DENY_FILE
    have = load_deny(map_dir)
    new = [n for n in dict.fromkeys(clean(x) for x in names) if n and alias_key(n) not in have]
    if not new:
        return
    head = "" if path.exists() else ("# Tên bị bóc nhầm thành cơ quan (cán bộ đã duyệt loại): bước dựng bản đồ không gom lại.\n"
                                     "# Mỗi dòng một tên; so sánh không dấu, không phân biệt hoa thường.\n")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(head + "".join(n + "\n" for n in new))


# ---------------------------------------------------------------------- Excel
HEAD = ["STT", "Tên tự gom", "Số văn bản", "Gợi ý", "Gộp vào (tên)", "Số văn bản (đích)", "Lý do", "Độ chắc",
        "Quyết định", "Ghi chú người duyệt", "Mã nguồn", "Mã đích"]


def write_xlsx(path: Path, rows: Sequence[Suggestion]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "Rà soát"
    head_font, fill = Font(name="Arial", bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E78")
    decide = PatternFill("solid", fgColor="FFF2CC")
    for j, h in enumerate(HEAD, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font, c.fill = head_font, fill
    order = sorted(rows, key=lambda s: (s.action != "gop", s.confidence != "cao", -s.src_docs))
    for i, s in enumerate(order, 2):
        vals = [i - 1, s.src_name, s.src_docs, "Gộp" if s.action == "gop" else "Loại", s.dst_name, s.dst_docs or None,
                s.reason, "cao" if s.confidence == "cao" else "trung bình", None, None, s.src_id, s.dst_id]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name="Arial", size=10)
        ws.cell(row=i, column=9).fill = decide
    dv = DataValidation(type="list", formula1='"gộp,loại,giữ"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"I2:I{len(order) + 1}")
    for col, w in zip("ABCDEFGHIJKL", (6, 48, 10, 8, 48, 10, 44, 10, 11, 30, 30, 30)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:L{len(order) + 1}"
    guide = wb.create_sheet("Hướng dẫn", 0)
    lines = [
        "Rà soát tên cơ quan do hệ thống tự gom từ văn bản",
        "",
        "Mỗi dòng ở sheet 'Rà soát' là MỘT GỢI Ý của máy. Máy không tự sửa gì: chỉ dòng nào cán bộ điền cột 'Quyết định' mới được áp dụng.",
        "• gộp – tên ở cột B là cùng một cơ quan với tên ở cột E: mọi văn bản của B chuyển sang E.",
        "• loại – tên ở cột B không phải cơ quan (chức danh, người, tiêu đề…): gỡ khỏi bản đồ, lần dựng sau không gom lại.",
        "• giữ – gợi ý sai, giữ nguyên. Để trống cũng là giữ nguyên.",
        "Có thể sửa gợi ý: muốn gộp vào cơ quan khác thì ghi mã thực thể đích (cột L) đúng như trong file Ban_do_du_lieu.xlsx.",
        "",
        "Ưu tiên duyệt: 'Gộp' độ chắc cao trước, rồi các dòng nhiều văn bản (cột C).",
        "Dòng 'trung bình' thường là tên không nêu địa phương (ví dụ 'Ủy ban nhân dân') – kiểm tra văn bản trước khi gộp.",
        "",
        "Áp dụng sau khi duyệt:  python -m src.map ap-dung-gop --file <file này> --nguoi <email người duyệt>",
    ]
    for i, t in enumerate(lines, 1):
        c = guide.cell(row=i, column=1, value=t)
        c.font = Font(name="Arial", size=14 if i == 1 else 10, bold=(i == 1))
        c.alignment = Alignment(wrap_text=True, vertical="top")
    guide.column_dimensions["A"].width = 120
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def read_decisions(path: Path) -> List[Tuple[str, str, str]]:
    """→ [(quyết định 'gop'|'loai', mã nguồn, mã đích)] cho các dòng đã điền Quyết định gộp/loại."""
    from openpyxl import load_workbook
    from src.text.normalize import fold
    ws = load_workbook(path, read_only=True, data_only=True)["Rà soát"]
    rows = ws.iter_rows(values_only=True)
    head = [str(h or "") for h in next(rows)]
    ci = {h: head.index(h) for h in ("Quyết định", "Mã nguồn", "Mã đích", "Tên tự gom")}
    out = []
    for r in rows:
        d = fold(str(r[ci["Quyết định"]] or "")).strip()
        src, dst = str(r[ci["Mã nguồn"]] or "").strip(), str(r[ci["Mã đích"]] or "").strip()
        if d == "gop" and src and dst:
            out.append(("gop", src, dst))
        elif d == "loai" and src:
            out.append(("loai", src, str(r[ci["Tên tự gom"]] or "")))
    return out
