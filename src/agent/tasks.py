"""
Hanoi Metro AI Agent - Hỏi nhiệm vụ được giao theo phòng và thời gian (tiêu chí 49, 62, 65 của bộ 120 tiêu chí).

"Nhiệm vụ được giao cho phòng Kế hoạch – Dự án tháng 10 là gì" là câu hỏi liệt kê có điều kiện, không phải tìm đoạn văn
gần nghĩa: trả lời bằng truy vấn bảng doc_tasks (nhiệm vụ do bước enrich trích) theo phòng + tháng, có lọc quyền,
không gọi LLM. Phòng được giao hiện do AI trích, chưa người duyệt → câu trả lời luôn ghi chú điều đó.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Sequence, Tuple

from src.text.normalize import fold

_RX_TASK = re.compile(r"\b(nhiem vu|cong viec|viec|dau viec)\b")
_RX_ASSIGN = re.compile(r"\b(giao|phan cong|chu tri|phu trach|phai lam|can lam|den han|qua han|thoi han)\b")
_RX_MONTH = re.compile(r"\bthang\s*(\d{1,2})(?:\s*(?:nam|/|-)\s*(\d{4}))?\b")
_RX_MONTH_REL = re.compile(r"\bthang\s+(nay|truoc|vua roi)\b")
_RX_YEAR = re.compile(r"\bnam\s*(\d{4})\b")
_RX_DOC_ASK = re.compile(r"\b(van ban|tai lieu|cong van|quyet dinh|thong bao|ho so)\b")


@dataclass
class TaskQuery:
    units: List[Tuple[str, str]] = field(default_factory=list)     # (mã phòng, tên chuẩn)
    year: Optional[int] = None
    month: Optional[int] = None
    year_assumed: bool = False                                       # tháng không kèm năm → tự chọn năm

    @property
    def period(self) -> str:
        """Tiền tố ngày ISO để lọc: "2026-10", "2026" hoặc "" (không giới hạn thời gian)."""
        if self.year and self.month:
            return f"{self.year}-{self.month:02d}"
        return str(self.year) if self.year else ""

    def describe(self) -> str:
        who = ", ".join(name for _, name in self.units) or "các đơn vị"
        when = (f"tháng {self.month}/{self.year}" if self.month else f"năm {self.year}") if self.year else "mọi thời gian"
        return f"{who} – {when}"


def parse_task_question(text: str, resolve_units, today: Optional[date] = None) -> Optional[TaskQuery]:
    """Câu hỏi về nhiệm vụ được giao → TaskQuery; không phải loại câu này → None.
    resolve_units(text) → [(mã phòng, tên chuẩn)] (từ bản đồ thực thể)."""
    f = fold(text)
    if not (_RX_TASK.search(f) and _RX_ASSIGN.search(f)):
        return None
    if _RX_DOC_ASK.search(f) and not re.search(r"\bnhiem vu\b", f):
        return None          # "văn bản của phòng X về giao việc…" hỏi văn bản, không hỏi danh sách nhiệm vụ
    today = today or date.today()
    q = TaskQuery(units=list(dict.fromkeys(resolve_units(text))))
    m = _RX_MONTH.search(f)
    rel = _RX_MONTH_REL.search(f)
    if m and 1 <= int(m.group(1)) <= 12:
        q.month = int(m.group(1))
        if m.group(2):
            q.year = int(m.group(2))
        else:
            y = _RX_YEAR.search(f)
            q.year = int(y.group(1)) if y else (today.year if q.month <= today.month else today.year - 1)
            q.year_assumed = not y
    elif rel:
        d = today if rel.group(1) == "nay" else date(today.year - (today.month == 1), (today.month - 2) % 12 + 1, 1)
        q.year, q.month = d.year, d.month
    else:
        y = _RX_YEAR.search(f)
        q.year = int(y.group(1)) if y else None
    return q


def unit_resolver(entity_map) -> callable:
    """Dùng bản đồ thực thể nhận tên phòng ban/đơn vị trong câu → [(mã, tên chuẩn)]."""
    def resolve(text: str) -> List[Tuple[str, str]]:
        if entity_map is None:
            return []
        ids = [eid for eid, _, _ in entity_map.resolve(text) if eid.startswith("don_vi:")]
        entities = entity_map.store.entities(ids) if ids else {}
        return [(entities[e].ma or e.split(":", 1)[1], entities[e].ten_chuan) for e in ids if e in entities]
    return resolve


def format_tasks(q: TaskQuery, tasks: Sequence, total: int, docs: dict, cite) -> str:
    """Bảng nhiệm vụ + khối nguồn. cite(doc) → (số thứ tự nguồn)."""
    title = f"**Nhiệm vụ được giao: {q.describe()}**"
    if q.month:
        title += " (văn bản ban hành trong tháng hoặc có hạn trong tháng)"
    if not tasks:
        return title + "\n\nKhông tìm thấy nhiệm vụ nào khớp điều kiện trong các văn bản bạn được xem."
    rows = ["| STT | Nhiệm vụ | Đơn vị | Hạn | Văn bản |", "|---|---|---|---|---|"]
    for i, t in enumerate(tasks, start=1):
        d = docs.get(t.doc_id)
        name = (d.so_hieu or d.source_file) if d else t.doc_id
        han = "/".join(reversed(t.han.split("-"))) if t.han else ("định kỳ" if t.loai_han == "dinh_ky" else "—")
        ngay = "/".join(reversed(d.ngay_ban_hanh.split("-"))) if d and d.ngay_ban_hanh else ""
        rows.append(f"| {i} | {' '.join(t.noi_dung.split()).replace('|', '/')} | {t.phong or '—'} | {han} | "
                    f"{name.replace('|', '/')}{' (' + ngay + ')' if ngay else ''} [{cite(t.doc_id, t.trang)}] |")
    more = f"\n\n*Hiển thị {len(tasks)}/{total} nhiệm vụ.*" if total > len(tasks) else f"\n\n*Tổng cộng {total} nhiệm vụ.*"
    return title + "\n\n" + "\n".join(rows) + more
