"""
Hanoi Metro AI Agent - Chuẩn hóa file Excel theo file mẫu.

Nguyên tắc: LLM chỉ ĐỀ XUẤT cách ghép cột cho phần quy tắc không ghép được; mọi thao tác trên dữ liệu (chuyển đổi,
sắp xếp, ghi file) do code làm, nên không có ô nào bị chép sai, mất dòng hay bị bịa.

Ghép cột qua 4 tầng, từ chắc chắn đến kém chắc chắn (cột đã ghép ở tầng trên không xét lại):
  1. trùng tên sau khi bỏ dấu, chữ thường, bỏ dấu câu
  2. từ điển tên cột nội bộ (config/excel/ten_cot.yaml)
  3. nhận dạng theo dữ liệu: cột số hiệu (123/QĐ-ĐSHN), cột ngày, cột số
  4. LLM đề xuất (đánh dấu cần xem)
"""

import copy
import io
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import openpyxl
from openpyxl.utils import get_column_letter, column_index_from_string

from src.store.base import alias_key
from src.text.codes import extract_codes
from src.text.normalize import fold

logger = logging.getLogger("hanoi_metro.excel")

STT, SO_HIEU, NGAY, SO, CHU = "stt", "so_hieu", "ngay", "so", "chu"
KIND_NAMES = {STT: "số thứ tự", SO_HIEU: "số hiệu", NGAY: "ngày", SO: "số", CHU: "chữ"}
TIER_NAMES = {0: "tự đánh số", 1: "trùng tên", 2: "từ điển tên cột", 3: "theo dữ liệu", 4: "AI đề xuất – cần xem"}


def compact(text: Any) -> str:
    return "".join(alias_key(str(text or "")).split())


# ---------------------------------------------------------------------- đọc bảng
@dataclass
class Table:
    sheet: str
    header_rows: Tuple[int, int]          # dòng đầu, dòng cuối của phần tiêu đề (đánh số từ 1 như Excel)
    headers: List[str]
    rows: List[List[Any]]                 # dòng dữ liệu (đã bỏ dòng trống)
    row_numbers: List[int]                # số dòng Excel của từng dòng dữ liệu (để báo lỗi)

    @property
    def first_data_row(self) -> int:
        return self.header_rows[1] + 1

    def column(self, i: int) -> List[Any]:
        return [r[i] if i < len(r) else None for r in self.rows]


def _empty(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _grid(ws) -> List[List[Any]]:
    """Giá trị các ô, ô gộp được điền giá trị ô đầu (tiêu đề nhiều tầng thường gộp ô)."""
    grid = [[c for c in row] for row in ws.iter_rows(values_only=True)]
    for rng in ws.merged_cells.ranges:
        top = grid[rng.min_row - 1][rng.min_col - 1] if rng.min_row - 1 < len(grid) else None
        for r in range(rng.min_row - 1, min(rng.max_row, len(grid))):
            for c in range(rng.min_col - 1, rng.max_col):
                while len(grid[r]) <= c:
                    grid[r].append(None)
                grid[r][c] = top
    return grid


def _is_header_row(row: Sequence[Any], width: int) -> bool:
    filled = [v for v in row if not _empty(v)]
    # dòng tên bảng gộp ngang ("SỔ THEO DÕI VĂN BẢN") lặp một giá trị trên mọi ô: không phải tiêu đề cột
    if len(filled) < max(2, (width + 1) // 2) or len({str(v) for v in filled}) < max(2, len(filled) // 2):
        return False
    texts = [v for v in filled if isinstance(v, str) and not re.fullmatch(r"[\d.,\s/-]+", v)]
    return len(texts) >= 0.6 * len(filled)


def read_table(data: bytes, scan_rows: int = 10) -> Table:
    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
    ws = next((s for s in wb.worksheets if s.max_row > 1 or s.max_column > 1), wb.worksheets[0])
    grid = _grid(ws)
    width = max((len(r) for r in grid), default=0)
    head = next((i for i, r in enumerate(grid[:scan_rows]) if _is_header_row(r, width)), None)
    if head is None:
        raise ValueError(f"Không tìm thấy dòng tiêu đề trong {scan_rows} dòng đầu của trang “{ws.title}”.")
    end = head
    # tiêu đề hai tầng: dòng trên có ô gộp ngang, dòng dưới cũng toàn chữ
    merged_rows = {r.min_row - 1 for r in ws.merged_cells.ranges if r.max_col > r.min_col}
    if head in merged_rows and head + 1 < len(grid) and _is_header_row(grid[head + 1], width):
        end = head + 1
    headers = []
    for c in range(width):
        parts = []
        for r in range(head, end + 1):
            v = grid[r][c] if c < len(grid[r]) else None
            v = "" if _empty(v) else " ".join(str(v).split())
            if v and v not in parts:
                parts.append(v)
        headers.append(" – ".join(parts) or f"Cột {get_column_letter(c + 1)}")
    rows, numbers = [], []
    for i in range(end + 1, len(grid)):
        row = list(grid[i]) + [None] * (width - len(grid[i]))
        if all(_empty(v) for v in row):
            continue
        rows.append(row[:width])
        numbers.append(i + 1)
    return Table(ws.title, (head + 1, end + 1), headers, rows, numbers)


# ---------------------------------------------------------------------- chuyển đổi giá trị
_RX_DATE_DMY = re.compile(r"(?<!\d)(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{4})(?!\d)")
_RX_DATE_YMD = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_RX_DATE_TEXT = re.compile(r"ngay\s*(\d{1,2})\s*thang\s*(\d{1,2})\s*nam\s*(\d{4})")


def to_date(v: Any) -> Tuple[Optional[date], bool]:
    """→ (ngày, có dạng ngày). Có dạng ngày nhưng sai (31/02) → (None, True) để báo lỗi thay vì đoán."""
    if isinstance(v, datetime):
        return v.date(), True
    if isinstance(v, date):
        return v, True
    if not isinstance(v, str):
        return None, False
    f = fold(v)
    for rx, order in ((_RX_DATE_DMY, "dmy"), (_RX_DATE_TEXT, "dmy"), (_RX_DATE_YMD, "ymd")):
        m = rx.search(f)
        if m:
            a, b, c = (int(x) for x in m.groups())
            d, mth, y = (a, b, c) if order == "dmy" else (c, b, a)
            try:
                return date(y, mth, d), True
            except ValueError:
                return None, True
    return None, False


def to_number(v: Any) -> Optional[float]:
    """Số kiểu Việt Nam: "1.234.567", "1.234,5", "12,5"; bỏ đơn vị tiền "đ", "VNĐ"."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    if not isinstance(v, str):
        return None
    s = re.sub(r"(?i)\s|vn[dđ]|đồng|đ$|d$", "", v.strip())
    if not re.fullmatch(r"-?[\d.,]+", s or "x"):
        return None
    if "." in s and "," in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        s = s.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "." in s:
        s = s.replace(".", "") if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s) else s
    elif "," in s:
        s = s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s) else s.replace(",", ".")
    try:
        n = float(s)
    except ValueError:
        return None
    return int(n) if n.is_integer() else n


def first_code(v: Any) -> Optional[str]:
    codes = [c for c in extract_codes(str(v or "")) if "/" in c]
    return codes[0] if codes else None


def column_kind(values: Sequence[Any]) -> Dict[str, float]:
    """Tỷ lệ ô (không trống) có dạng số hiệu, ngày, số."""
    vals = [v for v in values if not _empty(v)][:200]
    if not vals:
        return {SO_HIEU: 0.0, NGAY: 0.0, SO: 0.0}
    n = len(vals)
    return {SO_HIEU: sum(first_code(v) is not None for v in vals) / n,
            NGAY: sum(to_date(v)[1] for v in vals) / n,
            SO: sum(to_number(v) is not None and not isinstance(v, (date, datetime)) for v in vals) / n}


_KIND_WORDS = [
    (STT, ("stt", "tt", "so thu tu")),
    (SO_HIEU, ("so hieu", "so van ban", "so ky hieu", "ky hieu", "so vb")),
    (NGAY, ("ngay", "thoi gian ban hanh")),
    (SO, ("so luong", "so tien", "thanh tien", "don gia", "gia tri", "kinh phi", "tong tien", "khoi luong", "sl")),
]


def header_kind(header: str) -> str:
    key = alias_key(header.rstrip("* "))
    for kind, words in _KIND_WORDS:
        for w in words:
            if key == w or (len(w) > 3 and (key.startswith(w + " ") or f" {w} " in f" {key} ")):
                if kind == NGAY and key.startswith("so ngay"):
                    continue
                return kind
    return CHU


# ---------------------------------------------------------------------- ghép cột
@dataclass
class ColumnMatch:
    tpl: int                              # chỉ số cột trong mẫu
    header: str
    kind: str
    src: Optional[int] = None             # chỉ số cột nguồn; None = để trống
    tier: Optional[int] = None            # 0..4; None = chưa ghép được

    @property
    def review(self) -> bool:
        return self.tier is None or self.tier == 4


@dataclass
class MappingPlan:
    matches: List[ColumnMatch]
    sort_by: Optional[int] = None         # chỉ số cột mẫu dùng để sắp xếp
    descending: bool = False

    def code(self) -> str:
        """Dạng gọn ghi trong tin nhắn xác nhận, để lượt sau dựng lại đúng cách ghép đã hiển thị."""
        cols = " ".join(f"{m.tpl + 1}:{get_column_letter(m.src + 1) if m.src is not None else '-'}"
                        f"{'' if m.tier is None else '/' + str(m.tier)}" for m in self.matches)
        sort = f" sx:{self.sort_by + 1}{'g' if self.descending else 't'}" if self.sort_by is not None else ""
        return cols + sort

    @classmethod
    def from_code(cls, code: str, tpl: Table) -> "MappingPlan":
        plan = cls([ColumnMatch(i, h, header_kind(h)) for i, h in enumerate(tpl.headers)])
        for tok in code.split():
            m = re.fullmatch(r"(\d+):([A-Z]+|-)(?:/(\d))?", tok)
            if m and 0 < int(m.group(1)) <= len(plan.matches):
                cm = plan.matches[int(m.group(1)) - 1]
                cm.src = None if m.group(2) == "-" else column_index_from_string(m.group(2)) - 1
                cm.tier = int(m.group(3)) if m.group(3) else None
            s = re.fullmatch(r"sx:(\d+)([gt])", tok)
            if s and 0 < int(s.group(1)) <= len(plan.matches):
                plan.sort_by, plan.descending = int(s.group(1)) - 1, s.group(2) == "g"
        return plan


def load_synonyms(path: Optional[Path]) -> List[set]:
    if not path or not Path(path).is_file():
        return []
    import yaml
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [{compact(x) for x in group} for group in raw.get("nhom", []) if group]


def match_columns(src: Table, tpl: Table, synonyms: Sequence[set] = (),
                  propose: Optional[Callable[[List[ColumnMatch], List[int]], Dict[int, int]]] = None) -> MappingPlan:
    plan = MappingPlan([ColumnMatch(i, h, header_kind(h)) for i, h in enumerate(tpl.headers)])
    used: set = set()
    src_keys = [compact(h) for h in src.headers]

    def take(m: ColumnMatch, j: int, tier: int) -> None:
        m.src, m.tier = j, tier
        used.add(j)

    for m in plan.matches:                                         # STT: tự đánh số, không lấy từ nguồn
        if m.kind == STT:
            m.tier = 0
    for m in plan.matches:                                         # tầng 1: trùng tên
        if m.tier is None:
            key = compact(m.header.rstrip("* "))
            j = next((j for j, k in enumerate(src_keys) if k == key and j not in used), None)
            if j is not None:
                take(m, j, 1)
    for m in plan.matches:                                         # tầng 2: từ điển tên cột
        if m.tier is None:
            group = next((g for g in synonyms if compact(m.header.rstrip("* ")) in g), None)
            j = next((j for j, k in enumerate(src_keys) if group and k in group and j not in used), None)
            if j is not None:
                take(m, j, 2)
    kinds = [column_kind(src.column(j)) for j in range(len(src.headers))]
    for m in plan.matches:                                         # tầng 3: nhận dạng theo dữ liệu
        if m.tier is not None or m.kind not in (SO_HIEU, NGAY, SO):
            continue
        need = 0.8 if m.kind == SO else 0.6
        cands = [j for j, k in enumerate(kinds) if k[m.kind] >= need and j not in used]
        if m.kind == NGAY and not cands:
            # "123/QĐ-ĐSHN ngày 05/11/2024": ngày nằm chung cột số hiệu → lấy ngày từ chính cột đó
            cands = [j for j, k in enumerate(kinds) if k[NGAY] >= need]
        if len(cands) == 1:
            m.src, m.tier = cands[0], 3
            if m.kind != NGAY:
                used.add(cands[0])
    rest = [m for m in plan.matches if m.tier is None]
    free = [j for j in range(len(src.headers)) if j not in used]
    if propose and rest and free:                                  # tầng 4: AI đề xuất, người dùng xác nhận
        try:
            for tpl_i, j in propose(rest, free).items():
                m = plan.matches[tpl_i]
                if m.tier is None and j in free and j not in used:
                    take(m, j, 4)
        except Exception as e:  # đề xuất hỏng không chặn được phần quy tắc
            logger.warning(f"AI không đề xuất được cách ghép cột: {e}")
    return plan


def llm_proposer(complete: Callable[[str, str], str], src: Table) -> Callable[[List[ColumnMatch], List[int]], Dict[int, int]]:
    """Hỏi LLM ghép các cột mẫu còn lại; chỉ nhận chữ cái cột có thật trong danh sách được phép."""
    from src.agent import prompts

    def propose(rest: List[ColumnMatch], free: List[int]) -> Dict[int, int]:
        cols = []
        for j in free:
            samples = [str(v)[:40] for v in src.column(j) if not _empty(v)][:3]
            cols.append(f"- {get_column_letter(j + 1)}: “{src.headers[j]}” – ví dụ: {'; '.join(samples) or '(trống)'}")
        wanted = "\n".join(f"- {m.header}" for m in rest)
        raw = complete(prompts.EXCEL_MATCH_SYSTEM, prompts.EXCEL_MATCH_USER.format(template=wanted, source="\n".join(cols)))
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        by_header = {fold(m.header): m.tpl for m in rest}
        out: Dict[int, int] = {}
        for header, letter in data.items():
            if not isinstance(letter, str) or not re.fullmatch(r"[A-Z]{1,3}", letter.strip()):
                continue
            j = column_index_from_string(letter.strip()) - 1
            if fold(header) in by_header and j in free:
                out[by_header[fold(header)]] = j
        return out

    return propose


# ---------------------------------------------------------------------- chuyển đổi và ghi file
@dataclass
class Report:
    rows_in: int = 0
    rows_out: int = 0
    errors: List[str] = field(default_factory=list)
    empty_required: List[str] = field(default_factory=list)
    blank_columns: List[str] = field(default_factory=list)


def _convert(kind: str, v: Any) -> Tuple[Any, str]:
    """→ (giá trị ghi vào mẫu, lỗi). Không chuyển được thì giữ nguyên giá trị gốc và báo lỗi."""
    if _empty(v):
        return None, ""
    if kind == SO_HIEU:
        s = str(v).strip()
        # ô chỉ có số hiệu: giữ nguyên ("15/TTr-ĐSHN" có chữ thường mà bộ nhận mã cắt mất); ô có thêm chữ: tách số hiệu
        return (s if " " not in s else first_code(s) or s), ""
    if kind == NGAY:
        d, looks = to_date(v)
        if d:
            return d, ""
        return v, (f"ngày “{v}” không hợp lệ" if looks else f"“{v}” không phải ngày")
    if kind == SO:
        n = to_number(v)
        return (n, "") if n is not None else (v, f"“{v}” không phải số")
    return v.strip() if isinstance(v, str) else v, ""


def transform(src: Table, tpl_data: bytes, tpl: Table, plan: MappingPlan) -> Tuple[bytes, Report]:
    wb = openpyxl.load_workbook(io.BytesIO(tpl_data))
    ws = wb[tpl.sheet]
    start = tpl.first_data_row
    styles = {c: copy.copy(ws.cell(start, c + 1)._style) for c in range(len(tpl.headers))}
    formats = {c: ws.cell(start, c + 1).number_format for c in range(len(tpl.headers))}
    if ws.max_row >= start:                       # xóa dòng mẫu cũ (nếu có) trước khi ghi
        ws.delete_rows(start, ws.max_row - start + 1)

    report = Report(rows_in=len(src.rows))
    out_rows: List[List[Any]] = []
    for row, number in zip(src.rows, src.row_numbers):
        values = []
        for m in plan.matches:
            if m.kind == STT or m.src is None:
                values.append(None)
                continue
            val, err = _convert(m.kind, row[m.src] if m.src < len(row) else None)
            if err:
                report.errors.append(f"dòng {number}, cột “{m.header}”: {err}")
            values.append(val)
        out_rows.append(values)
    if plan.sort_by is not None:
        i = plan.sort_by
        present = [r for r in out_rows if r[i] is not None]
        missing = [r for r in out_rows if r[i] is None]
        try:
            present.sort(key=lambda r: r[i], reverse=plan.descending)
        except TypeError:                          # cột lẫn kiểu (ngày và chữ): so theo chữ
            present.sort(key=lambda r: str(r[i]), reverse=plan.descending)
        out_rows = present + missing

    for k, values in enumerate(out_rows):
        r = start + k
        for c, m in enumerate(plan.matches):
            v = k + 1 if m.kind == STT else values[c]
            cell = ws.cell(r, c + 1, v)
            cell._style = copy.copy(styles[c])
            if isinstance(v, date) and formats[c] == "General":
                cell.number_format = "DD/MM/YYYY"
    report.rows_out = len(out_rows)
    for c, m in enumerate(plan.matches):
        if m.kind != STT and m.src is None:
            report.blank_columns.append(m.header)
        if m.header.rstrip().endswith("*"):
            empty = sum(1 for values in out_rows if _empty(values[c]))
            if empty:
                report.empty_required.append(f"“{m.header.rstrip('* ')}”: {empty} ô trống")
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue(), report


def letter(j: Optional[int]) -> str:
    return get_column_letter(j + 1) if j is not None else ""
