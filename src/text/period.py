"""
Hanoi Metro AI Agent - Nhận khoảng thời gian trong câu hỏi và trong tên / phần đầu văn bản.

"tháng 8/2026", "quý III năm 2026", "6 tháng đầu năm 2026", "từ ngày 01 đến 20 tháng 3/2026", "Từ 01/08/2026 – 31/08/2026"
đều quy về một khoảng ngày (từ, đến). Câu hỏi về báo cáo tháng 8 cần đúng báo cáo KỲ tháng 8: các báo cáo định kỳ giống
nhau gần như từng chữ nên vector không phân biệt được kỳ.
"""

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Tuple

from src.text.normalize import fold

_D = r"(\d{1,2})"
_Y = r"(20\d{2})"
_TO = r"\s*(?:-|–|—|den(?:\s+het)?(?:\s+ngay)?)\s*"
_SEP_Y = r"(?:\s*(?:[/.-]|nam)\s*" + _Y + r"(?!\d))"
_QUY = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "1": 1, "2": 2, "3": 3, "4": 4}
_RX = (
    ("khoang_day_du", re.compile(rf"(?<!\d){_D}[/.]{_D}[/.]{_Y}{_TO}{_D}[/.]{_D}[/.]{_Y}(?!\d)")),
    ("khoang_ngay", re.compile(rf"(?<![\d/.]){_D}{_TO}{_D}\s*(?:[/.]|thang)\s*{_D}(?![\d]){_SEP_Y}?")),
    ("nhieu_thang", re.compile(rf"(?<![\d/.])0?([369])\s+thang\s+(dau|cuoi)\s+nam(?:\s*{_Y})?")),
    ("nhieu_thang", re.compile(rf"(?<![\d/.])0?([369])\s+thang()\s+nam\s+{_Y}")),
    ("quy", re.compile(rf"\bquy\s+(iii|ii|iv|i|[1-4])\b{_SEP_Y}?")),
    ("ngay", re.compile(rf"(?<![\d/.-]){_D}[/.-]{_D}[/.-]{_Y}(?!\d)")),
    ("ngay", re.compile(rf"\bngay\s+{_D}\s+thang\s+{_D}\s+nam\s+{_Y}(?!\d)")),
    ("thang", re.compile(rf"\bthang\s*{_D}(?![\d]){_SEP_Y}?(?!\s*[/.-]\s*\d)")),
    ("thang_tuong_doi", re.compile(r"\bthang\s+(nay|truoc|vua roi)\b")),
)


@dataclass(frozen=True)
class Period:
    start: str                    # ISO yyyy-mm-dd
    end: str
    kind: str = "thang"           # thang | quy | nhieu_thang | khoang | ngay
    assumed: bool = False         # câu không nêu năm → tự chọn lần gần nhất đã qua
    span: Tuple[int, int] = (0, 0)     # vị trí trong chuỗi đã bỏ dấu

    @property
    def key(self) -> str:
        return f"{self.start}/{self.end}"

    def describe(self) -> str:
        a, b = date.fromisoformat(self.start), date.fromisoformat(self.end)
        if a == b:
            return f"ngày {a:%d/%m/%Y}"
        if a.day == 1 and (a.year, a.month) == (b.year, b.month) and b.day == monthrange(b.year, b.month)[1]:
            return f"tháng {a.month}/{a.year}"
        return f"từ {a:%d/%m/%Y} đến {b:%d/%m/%Y}"


def _months(year: int, first: int, last: int) -> Tuple[date, date]:
    return date(year, first, 1), date(year, last, monthrange(year, last)[1])


def find_periods(text: str, today: Optional[date] = None, year: Optional[int] = None) -> List[Period]:
    """
    Các khoảng thời gian theo thứ tự xuất hiện. Thiếu năm: dùng `year`, rồi năm nêu trong chuỗi ("năm 2026"), rồi năm gần nhất
    mà khoảng đó đã bắt đầu (assumed=True).
    """
    f = fold(text)
    today = today or date.today()
    if year is None:
        years = re.findall(rf"\bnam\s+{_Y}(?!\d)", f)
        year = int(years[-1]) if years else None
    out: List[Period] = []
    taken: List[Tuple[int, int]] = []

    def pick(value: Optional[str], month: int) -> Tuple[int, bool]:
        if value:
            return int(value), False
        if year:
            return year, False
        return (today.year if month <= today.month else today.year - 1), True

    for kind, rx in _RX:
        for m in rx.finditer(f):
            if any(m.start() < b and a < m.end() for a, b in taken):
                continue
            g, assumed = m.groups(), False
            try:
                if kind == "khoang_day_du":
                    a, b = date(int(g[2]), int(g[1]), int(g[0])), date(int(g[5]), int(g[4]), int(g[3]))
                elif kind == "khoang_ngay":
                    y, assumed = pick(g[3], int(g[2]))
                    a, b = date(y, int(g[2]), int(g[0])), date(y, int(g[2]), int(g[1]))
                elif kind == "nhieu_thang":
                    n = int(g[0])
                    y, assumed = pick(g[2], n)
                    a, b = _months(y, 13 - n, 12) if g[1] == "cuoi" else _months(y, 1, n)
                elif kind == "quy":
                    n = _QUY[g[0]]
                    y, assumed = pick(g[1], 3 * n - 2)
                    a, b = _months(y, 3 * n - 2, 3 * n)
                elif kind == "ngay":
                    a = b = date(int(g[2]), int(g[1]), int(g[0]))
                elif kind == "thang":
                    y, assumed = pick(g[1], int(g[0]))
                    a, b = _months(y, int(g[0]), int(g[0]))
                else:
                    back = 0 if g[0] == "nay" else 1
                    y, mon = (today.year - 1, 12) if back and today.month == 1 else (today.year, today.month - back)
                    a, b = _months(y, mon, mon)
            except ValueError:                # "tháng 13", "31/02": không phải ngày tháng
                continue
            if a > b:
                continue
            taken.append(m.span())
            name = {"khoang_day_du": "khoang", "khoang_ngay": "khoang", "thang_tuong_doi": "thang"}.get(kind, kind)
            out.append(Period(a.isoformat(), b.isoformat(), name, assumed, m.span()))
    return sorted(out, key=lambda p: p.span)


# ---------------------------------------------------------------- kỳ mà một văn bản báo cáo / lên kế hoạch
PLAN = "kh:"                      # tiền tố: kỳ nằm ở phần kế hoạch, nhiệm vụ sắp tới
_RX_RESULT = re.compile(r"ket qua|\bkq\b|tinh hinh|giao ban|bao cao|ket luan|nghiem thu|thuc hien nhiem vu|so lieu")
_RX_PLAN = re.compile(r"ke hoach|\bkh\b|\bnv\b|nhiem vu|phuong huong|trien khai|du kien")
_HEAD_CHARS = 1200


def is_plan(folded: str) -> bool:
    """Chữ đứng trước một kỳ nói về việc SẼ làm ("nhiệm vụ trọng tâm tháng 10") chứ không phải kết quả của kỳ đó."""
    plan = max((m.start() for m in _RX_PLAN.finditer(folded)), default=-1)
    result = max((m.end() for m in _RX_RESULT.finditer(folded)), default=-1)
    return plan >= 0 and plan > result


def _next_year(p: Period) -> Period:
    a, b = date.fromisoformat(p.start), date.fromisoformat(p.end)
    last = monthrange(b.year, b.month)[1] == b.day
    end = date(b.year + 1, b.month, monthrange(b.year + 1, b.month)[1] if last else b.day)
    return Period(a.replace(year=a.year + 1).isoformat(), end.isoformat(), p.kind, p.assumed, p.span)


def document_periods(name: str, subject: str, first_page: str, issued: str = "") -> List[str]:
    """
    Kỳ của văn bản: ["2026-08-01/2026-08-31", "kh:2026-09-01/2026-09-30"]. Đọc tên file và trích yếu, rồi phần đầu trang 1
    (chỉ nhận kỳ đứng sau chữ "kết quả", "báo cáo", "giao ban", "kế hoạch"…). Ngày đơn lẻ là ngày ban hành, không phải kỳ.
    """
    issued_on = date.fromisoformat(issued) if re.fullmatch(r"\d{4}-\d\d-\d\d", issued or "") else None
    out: List[str] = []
    for text, strict in ((name, False), (subject, False), (first_page[:_HEAD_CHARS], True)):
        f = fold(text)
        if not strict:                        # tên file "KQ 9 tháng, NV tháng 10": không kèm chữ "đầu năm"
            f = re.sub(r"(?<![\d/.])(0?[369]) thang(?=\s*(?:,|-|\.|$))", r"\1 thang dau nam", f)
        if not issued_on and not re.search(_Y, f):
            continue
        prev, plan = 0, False
        for p in find_periods(f, today=issued_on):
            before = f[max(prev, p.span[0] - 120):p.span[0]]
            prev = p.span[1]
            if _RX_PLAN.search(before) or _RX_RESULT.search(before):
                plan = is_plan(before)        # "NV tháng 10 và quý IV": kỳ nối tiếp giữ nghĩa của kỳ trước
            if p.kind == "ngay" or (strict and not plan and not _RX_RESULT.search(before)):
                continue
            if plan and p.assumed and issued_on and p.end < issued_on.replace(day=1).isoformat():
                p = _next_year(p)             # kế hoạch không ghi năm là cho kỳ sắp tới, không phải kỳ năm ngoái
            key = (PLAN if plan else "") + p.key
            if key not in out:
                out.append(key)
    return out[:6]
