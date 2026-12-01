"""
Hanoi Metro AI Agent - Hội thoại chuẩn hóa Excel: đề xuất cách ghép cột → người dùng xác nhận / sửa → tạo file.

Gateway không giữ trạng thái: tin nhắn xác nhận chứa MARKER và một dòng "Mã xử lý" (mã hai file + cách ghép) để lượt
sau dựng lại đúng cách ghép đã hiển thị. Hai file được lưu tạm (UploadStore) phòng khi LibreChat không gửi lại file
của tin nhắn cũ.
"""

import re
from pathlib import Path, PurePath
from typing import Callable, List, Optional, Tuple

from src.files import excel as xl
from src.files.attachments import Attachment, XLSX
from src.files.uploads import FileLinks, UploadStore
from src.text.normalize import fold

MARKER = "**Xác nhận ghép cột:**"
_RX_CODE = re.compile(r"Mã xử lý: `d=([0-9a-f]{16}) m=([0-9a-f]{16}) \| ([^`]*)`")
_CONFIRM = ("dong y", "ok", "oke", "dung roi", "chay", "tao file", "yes", "duoc", "xac nhan", "dong y het")
_CANCEL = ("huy", "dung lai", "thoi", "bo qua")
_EMPTY = ("bo", "trong", "de trong", "-", "khong", "khong co")
_RX_SORT = re.compile(r"sap xep theo\s+(.+?)(?:\s+(giam dan|tang dan))?\s*$")


def _is(text: str, words) -> bool:
    f = " ".join(fold(text).replace(".", " ").replace("!", " ").split())
    return f in words or any(f.startswith(w + " ") for w in words if len(w) > 2)


class ExcelFlow:
    def __init__(self, store: UploadStore, links: Optional[FileLinks] = None, synonyms_path: Optional[Path] = None,
                 complete: Optional[Callable[[str, str], str]] = None):
        self.store = store
        self.links = links
        self.synonyms = xl.load_synonyms(synonyms_path)
        self.complete = complete          # None = bỏ tầng 4 (AI đề xuất)

    # ------------------------------------------------------------------ lượt đầu
    @staticmethod
    def pick(files: List[Attachment]) -> Tuple[Attachment, Attachment]:
        """(file dữ liệu, file mẫu): tên có chữ "mẫu"/"template" là mẫu; không thì file ít dòng dữ liệu hơn là mẫu."""
        named = [f for f in files if re.search(r"\b(mau|template|form)\b", fold(PurePath(f.name).stem).replace("_", " "))]
        if len(named) == 1:
            tpl = named[0]
            return next(f for f in files if f is not tpl), tpl
        a, b = files[0], files[1]
        return (a, b) if len(xl.read_table(a.data).rows) >= len(xl.read_table(b.data).rows) else (b, a)

    def start(self, user: str, files: List[Attachment], request: str) -> str:
        sheets = [f for f in files if f.kind == XLSX]
        if len(sheets) < 2:
            return ("Để sắp xếp lại theo mẫu, hãy gửi **hai file Excel**: file dữ liệu và file mẫu "
                    "(nên đặt tên file mẫu có chữ “mau”, ví dụ `Mau_so_theo_doi.xlsx`).")
        data, tpl = self.pick(sheets[:2])
        src, form = xl.read_table(data.data), xl.read_table(tpl.data)
        propose = xl.llm_proposer(self.complete, src) if self.complete else None
        plan = xl.match_columns(src, form, self.synonyms, propose)
        self._apply_sort(plan, form, request)
        d_id, m_id = self.store.put(user, data.name, data.data), self.store.put(user, tpl.name, tpl.data)
        return self.confirmation(data.name, tpl.name, src, form, plan, d_id, m_id)

    @staticmethod
    def _apply_sort(plan: xl.MappingPlan, form: xl.Table, text: str) -> bool:
        for line in re.split(r"[\n;]", text):
            m = _RX_SORT.search(" ".join(fold(line).split()))
            if not m:
                continue
            i = ExcelFlow._find_tpl(form, m.group(1))
            if i is not None:
                plan.sort_by, plan.descending = i, m.group(2) == "giam dan"
                return True
        return False

    def confirmation(self, data_name: str, tpl_name: str, src: xl.Table, form: xl.Table, plan: xl.MappingPlan,
                     d_id: str, m_id: str) -> str:
        lines = [f"{MARKER} dữ liệu `{data_name}` (trang “{src.sheet}”, {len(src.rows)} dòng) → mẫu `{tpl_name}`", "",
                 "| Cột mẫu | Lấy từ cột nguồn | Cách ghép |", "|---|---|---|"]
        for m in plan.matches:
            if m.kind == xl.STT:
                source = "–"
            elif m.src is None:
                source = "(để trống)"
            else:
                source = f"{xl.letter(m.src)} “{src.headers[m.src]}”"
            how = xl.TIER_NAMES.get(m.tier, "") if m.tier is not None else "**chưa ghép được – cần xem**"
            if m.tier == 4:
                how = f"**{how}**"
            lines.append(f"| {m.header} | {source} | {how} |")
        if plan.sort_by is not None:
            lines += ["", f"Sắp xếp theo “{form.headers[plan.sort_by]}”, {'giảm' if plan.descending else 'tăng'} dần."]
        review = [m.header for m in plan.matches if m.review and m.kind != xl.STT]
        lines += ["", (f"Cần xem lại: {', '.join(f'“{h}”' for h in review)}." if review else "Mọi cột đã ghép theo quy tắc."),
                  "Trả lời **đồng ý** để tạo file, hoặc sửa từng dòng, ví dụ `Ghi chú = F`, `Người ký = bỏ`, "
                  "`sắp xếp theo Ngày ban hành giảm dần`. Trả lời **hủy** để dừng.", "",
                  f"Mã xử lý: `d={d_id} m={m_id} | {plan.code()}`"]
        return "\n".join(lines)

    # ------------------------------------------------------------------ lượt sau
    @staticmethod
    def pending(assistant_text: str) -> bool:
        return assistant_text.lstrip().startswith(MARKER) and bool(_RX_CODE.search(assistant_text))

    def _load(self, user: str, fid: str, history: List[Attachment]) -> Optional[Tuple[str, bytes]]:
        hit = next((f for f in history if f.file_id == fid), None)
        return (hit.name, hit.data) if hit else self.store.get(user, fid)

    @staticmethod
    def _find_tpl(form: xl.Table, text: str) -> Optional[int]:
        t = text.strip()
        if t.isdigit() and 0 < int(t) <= len(form.headers):
            return int(t) - 1
        key = xl.compact(t)
        exact = [i for i, h in enumerate(form.headers) if xl.compact(h.rstrip("* ")) == key]
        if exact:
            return exact[0]
        near = [i for i, h in enumerate(form.headers) if key and xl.compact(h).startswith(key)]
        return near[0] if len(near) == 1 else None

    @staticmethod
    def _find_src(src: xl.Table, text: str) -> Tuple[bool, Optional[int]]:
        """→ (hiểu được, chỉ số cột nguồn | None = để trống)."""
        t = text.strip().strip("`“”\"")
        if _is(t, _EMPTY):
            return True, None
        if re.fullmatch(r"[A-Za-z]{1,3}", t):
            j = xl.column_index_from_string(t.upper()) - 1
            return (j < len(src.headers)), (j if j < len(src.headers) else None)
        key = xl.compact(t)
        hits = [j for j, h in enumerate(src.headers) if xl.compact(h) == key]
        return (True, hits[0]) if hits else (False, None)

    def handle(self, user: str, assistant_text: str, reply: str, history: List[Attachment]) -> Optional[str]:
        """Trả lời cho lượt sau tin nhắn xác nhận; None = tin nhắn không liên quan (để gateway xử lý như câu hỏi)."""
        m = _RX_CODE.search(assistant_text)
        if not m:
            return None
        if _is(reply, _CANCEL):
            return "Đã hủy yêu cầu chuẩn hóa Excel."
        data, tpl = self._load(user, m.group(1), history), self._load(user, m.group(2), history)
        if not data or not tpl:
            return "File đã hết hạn lưu tạm. Hãy gửi lại file dữ liệu và file mẫu."
        src, form = xl.read_table(data[1]), xl.read_table(tpl[1])
        plan = xl.MappingPlan.from_code(m.group(3), form)

        changed, unknown = self._apply_sort(plan, form, reply), []
        for seg in re.split(r"[\n;]", reply):
            e = re.match(r"^\s*(.+?)\s*(?:=|->|→)\s*(.+?)\s*$", seg)
            if not e:
                continue
            i = self._find_tpl(form, e.group(1))
            ok, j = self._find_src(src, e.group(2))
            if i is None or not ok:
                unknown.append(seg.strip())
                continue
            plan.matches[i].src, plan.matches[i].tier = j, (1 if j is not None else None)
            changed = True
        confirmed = _is(reply, _CONFIRM) or bool(re.search(r"\b(dong y|ok)\b", fold(reply)))
        if not changed and not confirmed:
            if len(reply.split()) > 12 or reply.rstrip().endswith("?"):
                return None                     # một câu hỏi mới, không phải trả lời bảng ghép
            return "Chưa hiểu phần sửa. " + self.confirmation(data[0], tpl[0], src, form, plan, m.group(1), m.group(2))
        if unknown or not confirmed:
            head = f"Không hiểu: {', '.join(f'`{u}`' for u in unknown)}. " if unknown else "Đã cập nhật. "
            return head + self.confirmation(data[0], tpl[0], src, form, plan, m.group(1), m.group(2))
        return self.produce(user, data[0], tpl, src, form, plan)

    def produce(self, user: str, data_name: str, tpl: Tuple[str, bytes], src: xl.Table, form: xl.Table,
                plan: xl.MappingPlan) -> str:
        out, rep = xl.transform(src, tpl[1], form, plan)
        name = f"{PurePath(tpl[0]).stem}_da_chuan_hoa.xlsx"
        fid = self.store.put(user, name, out)
        link = f"[{name}]({self.links.url(fid, name, user)})" if self.links else f"`{name}` (liên kết tải về chưa bật)"
        lines = [f"**Đã tạo file:** {link}", "",
                 f"- Dòng dữ liệu nguồn: {rep.rows_in}; dòng đã ghi vào mẫu: {rep.rows_out}."]
        if rep.blank_columns:
            lines.append(f"- Cột để trống (không có dữ liệu nguồn): {', '.join(f'“{c}”' for c in rep.blank_columns)}.")
        if rep.empty_required:
            lines.append(f"- Cột bắt buộc còn ô trống: {'; '.join(rep.empty_required)}.")
        if rep.errors:
            lines.append(f"- {len(rep.errors)} ô không chuyển được, đã giữ nguyên giá trị gốc:")
            lines += [f"    - {e}" for e in rep.errors[:20]]
            if len(rep.errors) > 20:
                lines.append(f"    - … và {len(rep.errors) - 20} ô khác")
        else:
            lines.append("- Mọi ô đã chuyển đúng kiểu dữ liệu của mẫu.")
        lines.append(f"\n> File được lưu tạm và tự xóa sau thời hạn lưu; liên kết chỉ dùng được với tài khoản của bạn.")
        return "\n".join(lines)
