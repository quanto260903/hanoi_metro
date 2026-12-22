"""
Hanoi Metro AI Agent - Tạo file Word / Excel / PDF từ nội dung Markdown (công cụ `tao_file` của agent, src/agent/tools.py).

LLM chỉ viết NỘI DUNG bằng Markdown (đề mục #, đoạn văn, gạch đầu dòng, danh sách số, bảng |…|, **đậm**, *nghiêng*);
code dựng file. Không chạy code do LLM viết, nên không cần code-interpreter.

- Word (.docx): zipfile + XML như src/agent/draft.py, kiểu trình bày thường (không theo thể thức NĐ30): A4, Times New
  Roman 13, đề mục đậm, bảng có viền, dòng tiêu đề bảng tô nền và lặp lại khi sang trang.
- Excel (.xlsx): openpyxl. Mỗi bảng Markdown một sheet (tên sheet = đề mục ngay trên bảng); ô chỉ đổi sang SỐ khi cách
  viết không thể hiểu hai nghĩa (1.234.567 / 12,5 / 12,5% / 2026); "1.234" hay "1,234" giữ nguyên chữ. Dòng tiêu đề đậm,
  cố định, có lọc. Chữ ngoài bảng vào sheet "Ghi chú"; không có bảng nào thì cả nội dung vào sheet "Nội dung".
- PDF: PyMuPDF (Story, HTML → PDF). Font có sẵn của MuPDF hiển thị đủ dấu tiếng Việt (đã xem ảnh trang 21/12); đánh số trang.
- Bảng từ 7 cột trở lên: trang ngang (Word, PDF).
- Nguồn: danh sách (nhãn, mô tả, địa chỉ) do code ghép từ các số [n] / [Wn] có trong nội dung, nối vào cuối file.
"""

import io
import re
from dataclasses import dataclass, field
from datetime import date
from html import escape as html_escape
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

from src.text.normalize import fold

KINDS = ("docx", "xlsx", "pdf")
MAX_CHARS = 300_000               # nội dung một file (ký tự)
WIDE_COLUMNS = 7                  # bảng từ chừng này cột: trang ngang

Source = Tuple[str, str, str]     # (nhãn "[1]" / "[W2]", mô tả, địa chỉ hoặc "")


@dataclass
class Block:
    kind: str                     # h | p | li | ol | table | quote | code | hr
    text: str = ""
    level: int = 0                # đề mục: 1–6; danh sách: mức thụt (0, 1, 2…)
    marker: str = ""              # danh sách số: "1." / "a)"
    rows: List[List[str]] = field(default_factory=list)


@dataclass
class Built:
    data: bytes
    summary: str                  # mô tả ngắn cho agent: "2 sheet: A, B" / "3 trang"
    preview: str = ""             # trang HTML tự chứa để xem trước trong tab trình duyệt (Word, Excel); "" = quá lớn
    thumb: bytes = b""            # ảnh PNG phần đầu trang 1, hiện ngay trong câu trả lời
    pages: int = 0                # số trang khi in (theo bản PDF)


# ---------------------------------------------------------------- Markdown → khối
_RX_H = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_RX_HR = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_RX_LI = re.compile(r"^(\s*)[-*+•]\s+(.*)$")
_RX_OL = re.compile(r"^(\s*)(\d{1,3}[.)]|[a-zđ][.)])\s+(.*)$")
_RX_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_RX_BR = re.compile(r"<br\s*/?>", re.I)


def _cells(line: str) -> List[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [_RX_BR.sub("\n", c.strip().replace("\\|", "|")) for c in re.split(r"(?<!\\)\|", s)]


def _indent(spaces: str) -> int:
    return min(3, len(spaces.replace("\t", "    ")) // 2)


def parse_markdown(md: str) -> List[Block]:
    lines = (md or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: List[Block] = []
    para: List[str] = []

    def flush():
        if para:
            out.append(Block("p", "\n".join(x.strip() for x in para)))   # LLM xuống dòng là có ý: giữ, không nối
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            flush()
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            out.append(Block("code", "\n".join(code)))
            i += 1
            continue
        if not s:
            flush()
            i += 1
            continue
        if "|" in s and i + 1 < len(lines) and _RX_SEP.match(lines[i + 1]):
            flush()
            rows = [_cells(s)]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_cells(lines[i]))
                i += 1
            n = max(len(r) for r in rows)
            out.append(Block("table", rows=[r + [""] * (n - len(r)) for r in rows]))
            continue
        m = _RX_H.match(line)
        if m:
            flush()
            out.append(Block("h", m.group(2).strip(), level=len(m.group(1))))
        elif _RX_HR.match(line):
            flush()
            out.append(Block("hr"))
        elif _RX_LI.match(line):
            flush()
            m = _RX_LI.match(line)
            out.append(Block("li", m.group(2).strip(), level=_indent(m.group(1))))
        elif _RX_OL.match(line):
            flush()
            m = _RX_OL.match(line)
            out.append(Block("ol", m.group(3).strip(), level=_indent(m.group(1)), marker=m.group(2)))
        elif s.startswith(">"):
            flush()
            out.append(Block("quote", s.lstrip(">").strip()))
        else:
            para.append(line)
        i += 1
    flush()
    return out


# chữ đậm / nghiêng / mã / liên kết trong một dòng
_RX_INLINE = re.compile(r"(\*\*.+?\*\*|__.+?__|(?<![*\w])\*(?![\s*]).+?(?<![\s*])\*(?![*\w])|`[^`]+`|"
                        r"\[[^\]\n]+\]\((?:https?://|mailto:)[^)\s]+\))")
_RX_LINK = re.compile(r"^\[([^\]]+)\]\(([^)\s]+)\)$")


def spans(text: str) -> List[Tuple[str, bool, bool, str]]:
    """(chữ, đậm, nghiêng, địa chỉ liên kết) theo thứ tự."""
    out = []
    for part in _RX_INLINE.split(text or ""):
        if not part:
            continue
        link = _RX_LINK.match(part)
        if link:
            out.append((link.group(1), False, False, link.group(2)))
        elif (part.startswith("**") and part.endswith("**") or part.startswith("__") and part.endswith("__")) \
                and len(part) > 4:
            for t, _, it, url in spans(part[2:-2]):
                out.append((t, True, it, url))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append((part[1:-1], False, True, ""))
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            out.append((part[1:-1], False, False, ""))
        else:
            out.append((part, False, False, ""))
    return out


def plain(text: str) -> str:
    """Chữ trơn (bỏ dấu Markdown; liên kết → "chữ (địa chỉ)")."""
    return "".join(t + (f" ({u})" if u and u != t else "") for t, _, _, u in spans(text)).strip()


def safe_name(text: str, default: str = "tai_lieu") -> str:
    """Tên file chỉ có chữ không dấu, số, gạch dưới (an toàn cho liên kết và mọi hệ điều hành)."""
    name = re.sub(r"[^a-z0-9]+", "_", fold(text or "")).strip("_")[:60].strip("_")
    return name or default


def _columns(blocks: Sequence[Block]) -> int:
    return max((len(b.rows[0]) for b in blocks if b.kind == "table" and b.rows), default=0)


def _title_blocks(title: str, blocks: List[Block]) -> Tuple[str, List[Block]]:
    """Nội dung mở đầu bằng "# <tiêu đề>" thì dùng đề mục đó làm tiêu đề, không in hai lần."""
    if blocks and blocks[0].kind == "h" and blocks[0].level == 1:
        first = plain(blocks[0].text)
        if not title or fold(first) == fold(title) or len(blocks) > 1:
            return first, blocks[1:]
    return title, blocks


def build_file(kind: str, title: str, markdown: str, sources: Sequence[Source] = (),
               today: Optional[date] = None) -> Built:
    if kind not in KINDS:
        raise ValueError(f"loại file phải là {', '.join(KINDS)}")
    if len(markdown or "") > MAX_CHARS:
        raise ValueError(f"nội dung quá dài (tối đa {MAX_CHARS:,} ký tự)".replace(",", "."))
    blocks = parse_markdown(markdown)
    if not blocks:
        raise ValueError("nội dung trống")
    title, blocks = _title_blocks(" ".join((title or "").split()), blocks)
    today = today or date.today()
    if kind == "docx":
        built = _docx(title, blocks, sources, today)
    elif kind == "xlsx":
        built = _xlsx(title, blocks, sources, today)
    else:
        built = _pdf(title, blocks, sources, today)
    built.preview = preview_page(kind, title, _html_body(title, blocks, sources, today, sheets=kind == "xlsx"),
                                 built.summary, wide=_columns(blocks) >= WIDE_COLUMNS)
    pdf = built.data if kind == "pdf" else _pdf(title, blocks, sources, today).data
    built.thumb, built.pages = thumbnail(pdf)
    return built


def thumbnail(pdf: bytes, dpi: int = 96, max_ratio: float = 0.6) -> Tuple[bytes, int]:
    """(PNG phần đầu trang 1 – tới hết chữ hoặc 60% trang, số trang). Lỗi → (b"", 0): không có ảnh thì vẫn có file."""
    try:
        import pymupdf
        doc = pymupdf.open(stream=pdf, filetype="pdf")
        page = doc[0]
        limit = page.rect.height * max_ratio
        boxes = [(b[1], b[3]) for b in page.get_text("blocks") if b[3] < page.rect.height - 40]   # bỏ dòng "Trang i/n"
        inside = [y1 for _, y1 in boxes if y1 <= limit]
        # cắt ở khoảng trống ngay sau khối chữ cuối cùng nằm trọn trong giới hạn: không cắt ngang dòng
        bottom = max(inside) if inside else min(max((y1 for _, y1 in boxes), default=limit), limit)
        below = [y0 for y0, _ in boxes if y0 > bottom]
        cut = min(bottom + 16, (bottom + min(below)) / 2) if below else bottom + 16
        clip = pymupdf.Rect(0, 0, page.rect.width, cut)
        png = page.get_pixmap(dpi=dpi, clip=clip).tobytes("png")
        n = doc.page_count
        doc.close()
        return png, n
    except Exception:
        return b"", 0


def _stamp(today: date) -> str:
    return f"Tạo bởi trợ lý AI Hanoi Metro ngày {today.day:02d}/{today.month:02d}/{today.year}. Kiểm tra lại trước khi dùng chính thức."


# ---------------------------------------------------------------- Word
MM = 56.7
_FONT = "Times New Roman"


def _r(text: str, size: float = 13, bold: bool = False, italic: bool = False, mono: bool = False, color: str = "",
       link: bool = False) -> str:
    # thứ tự thẻ theo lược đồ OOXML (rFonts, b, i, color, sz, szCs, u): Word báo file hỏng nếu sai thứ tự
    font = "Consolas" if mono else _FONT
    props = [f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>']
    props += ["<w:b/>"] if bold else []
    props += ["<w:i/>"] if italic else []
    if link or color:
        props.append(f'<w:color w:val="{color or "1F4E9A"}"/>')
    props.append(f'<w:sz w:val="{int(size * 2)}"/><w:szCs w:val="{int(size * 2)}"/>')
    props += ['<w:u w:val="single"/>'] if link else []
    pieces = (text or "").split("\n")
    body = '<w:br/>'.join(f'<w:t xml:space="preserve">{escape(p)}</w:t>' for p in pieces)
    return f'<w:r><w:rPr>{"".join(props)}</w:rPr>{body}</w:r>'


def _runs(text: str, size: float = 13, bold: bool = False, italic: bool = False) -> str:
    return "".join(_r(t + (f" ({u})" if u and u != t else ""), size, bold or b, italic or it, link=False)
                   for t, b, it, u in spans(text))


def _p(runs: str, align: str = "both", left: float = 0, hanging: float = 0, before: float = 0, after: float = 6,
       keep_next: bool = False, border_bottom: bool = False, shade: str = "") -> str:
    # thứ tự thẻ theo lược đồ OOXML: keepNext, pBdr, shd, spacing, ind, jc
    props = ["<w:keepNext/>"] if keep_next else []
    if border_bottom:
        props.append('<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="999999"/></w:pBdr>')
    if shade:
        props.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>')
    props.append(f'<w:spacing w:before="{int(before * 20)}" w:after="{int(after * 20)}" w:line="276" w:lineRule="auto"/>')
    if left or hanging:
        props.append(f'<w:ind w:left="{int(left * MM)}" w:hanging="{int(hanging * MM)}"/>')
    props.append(f'<w:jc w:val="{align}"/>')
    return f'<w:p><w:pPr>{"".join(props)}</w:pPr>{runs}</w:p>'


def _widths(rows: List[List[str]], total_mm: float) -> List[float]:
    n = len(rows[0])
    need = [max(4, min(40, max(len(plain(r[c]).split("\n")[0]) for r in rows))) for c in range(n)]
    scale = total_mm / sum(need)
    return [w * scale for w in need]


def _docx_table(rows: List[List[str]], total_mm: float) -> str:
    widths = _widths(rows, total_mm)
    border = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="8C8C8C"/>'
                     for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    grid = "".join(f'<w:gridCol w:w="{int(w * MM)}"/>' for w in widths)
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{int(total_mm * MM)}" w:type="dxa"/><w:tblBorders>{border}</w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
           f'</w:tblCellMar></w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    size = 11 if len(widths) < WIDE_COLUMNS else 10
    for i, row in enumerate(rows):
        head = i == 0
        tr = '<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' if head else '<w:trPr><w:cantSplit/></w:trPr>'
        cells = []
        for c, value in enumerate(row):
            shade = '<w:shd w:val="clear" w:color="auto" w:fill="DCE6F2"/>' if head else ""
            paras = "".join(_p(_runs(line, size, bold=head), align="center" if head else "left", after=0)
                            for line in (value.split("\n") or [""]))
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{int(widths[c] * MM)}" w:type="dxa"/>{shade}</w:tcPr>'
                         f'{paras or _p("")}</w:tc>')
        out.append(f"<w:tr>{tr}{''.join(cells)}</w:tr>")
    out.append("</w:tbl>")
    return "".join(out) + _p("", after=4)


def _docx(title: str, blocks: List[Block], sources: Sequence[Source], today: date) -> Built:
    from src.agent.draft import package_docx
    wide = _columns(blocks) >= WIDE_COLUMNS
    page_w, page_h = (297, 210) if wide else (210, 297)
    margin = 20
    text_w = page_w - 2 * margin
    parts = []
    if title:
        parts.append(_p(_r(title, 17, bold=True), align="center", after=4))
    parts.append(_p(_r(_stamp(today), 9.5, italic=True, color="666666"), align="center", after=12))
    sizes = {1: 15, 2: 14, 3: 13}
    tables = 0
    for b in blocks:
        if b.kind == "h":
            parts.append(_p(_runs(b.text, sizes.get(b.level, 13), bold=True, italic=b.level >= 4), align="left",
                            before=10 if b.level <= 2 else 6, after=4, keep_next=True))
        elif b.kind == "p":
            parts.append(_p(_runs(b.text)))
        elif b.kind == "li":
            left = 7 + 6 * b.level
            parts.append(_p(_r("•  " if b.level == 0 else "–  ") + _runs(b.text), align="left", left=left, hanging=4,
                            after=3))
        elif b.kind == "ol":
            left = 8 + 6 * b.level
            parts.append(_p(_r(f"{b.marker}  ") + _runs(b.text), align="left", left=left, hanging=6, after=3))
        elif b.kind == "quote":
            parts.append(_p(_runs(b.text, italic=True), left=8, shade="F2F2F2"))
        elif b.kind == "code":
            parts.append(_p(_r(b.text, 10, mono=True), align="left", shade="F2F2F2"))
        elif b.kind == "hr":
            parts.append(_p("", border_bottom=True, after=6))
        elif b.kind == "table" and b.rows:
            tables += 1
            parts.append(_docx_table(b.rows, text_w))
    if sources:
        parts.append(_p(_r("Nguồn", 14, bold=True), align="left", before=12, after=4, keep_next=True))
        for label, text, url in sources:
            runs = _r(f"{label} ", 11, bold=True) + _r(text, 11) + (_r(f" – {url}", 11, link=True) if url else "")
            parts.append(_p(runs, align="left", left=8, hanging=8, after=2))
    orient = ' w:orient="landscape"' if wide else ""
    section = (f'<w:sectPr><w:pgSz w:w="{int(page_w * MM)}" w:h="{int(page_h * MM)}"{orient}/>'
               f'<w:pgMar w:top="{int(margin * MM)}" w:right="{int(margin * MM)}" w:bottom="{int(margin * MM)}" '
               f'w:left="{int(margin * MM)}" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    summary = f"Word, {len(blocks)} khối nội dung" + (f", {tables} bảng" if tables else "")
    return Built(package_docx("".join(parts) + section), summary)


# ---------------------------------------------------------------- Excel
_RX_INT = re.compile(r"^-?\d{1,15}$")
_RX_VN_THOUSANDS = re.compile(r"^-?\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?$|^-?\d{1,3}\.\d{3},\d+$")   # 1.234.567 | 1.234,5
_RX_EN_THOUSANDS = re.compile(r"^-?\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?$|^-?\d{1,3},\d{3}\.\d+$")   # 1,234,567 | 1,234.5
_RX_COMMA_DEC = re.compile(r"^-?\d+,\d+$")
_RX_DOT_DEC = re.compile(r"^-?\d+\.\d+$")
_RX_AMBIGUOUS = re.compile(r"^-?\d{1,3}[.,]\d{3}$")          # 1.234 / 1,234: nghìn hay thập phân? giữ nguyên chữ


def cell_value(text: str):
    """Chữ trong ô bảng → số khi chắc chắn, còn lại giữ chữ. Trả (giá trị, định dạng số hoặc "")."""
    s = " ".join(plain(text).split())
    if not s:
        return None, ""
    pct = s.endswith("%")
    core = s[:-1].strip() if pct else s
    core = core.replace("\u2212", "-")
    num = None
    if _RX_AMBIGUOUS.match(core):
        return s, ""
    if _RX_INT.match(core) and not (len(core.lstrip("-")) > 1 and core.lstrip("-").startswith("0")):
        num = int(core)
    elif _RX_VN_THOUSANDS.match(core):
        num = float(core.replace(".", "").replace(",", "."))
    elif _RX_EN_THOUSANDS.match(core):
        num = float(core.replace(",", ""))
    elif _RX_COMMA_DEC.match(core):
        num = float(core.replace(",", "."))
    elif _RX_DOT_DEC.match(core):
        num = float(core)
    if num is None:
        return plain(text), ""                    # giữ xuống dòng trong ô (<br>)
    if isinstance(num, float) and num.is_integer() and not pct:
        num = int(num)
    if pct:
        return num / 100, "0.##%"
    return num, ("#,##0" if isinstance(num, int) else "#,##0.###")


def _sheet_name(text: str, used: set, fallback: str) -> str:
    name = re.sub(r"[\[\]:*?/\\]", " ", plain(text) or fallback)
    name = " ".join(name.split())[:31].strip("' ") or fallback
    base, n = name, 2
    while name.lower() in used:
        suffix = f" ({n})"
        name = base[:31 - len(suffix)] + suffix
        n += 1
    used.add(name.lower())
    return name


def _xlsx(title: str, blocks: List[Block], sources: Sequence[Source], today: date) -> Built:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    used: set = set()
    thin = Side(style="thin", color="A6A6A6")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor="DCE6F2")
    tables: List[Tuple[str, List[List[str]]]] = []
    notes: List[Block] = []
    heading = ""
    for b in blocks:
        if b.kind == "table" and b.rows:
            tables.append((heading, b.rows))
            heading = ""
        else:
            if b.kind == "h":
                heading = b.text
            notes.append(b)
    for k, (head, rows) in enumerate(tables, 1):
        ws = wb.create_sheet(_sheet_name(head or (title if len(tables) == 1 else ""), used, f"Bảng {k}"))
        widths = [0] * len(rows[0])
        for r, row in enumerate(rows, 1):
            for c, raw in enumerate(row, 1):
                if r == 1:
                    value, fmt = plain(raw), ""
                else:
                    value, fmt = cell_value(raw)
                cell = ws.cell(r, c, value)
                cell.border = box
                cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="center" if r == 1 else None)
                if fmt:
                    cell.number_format = fmt
                if r == 1:
                    cell.font = Font(bold=True)
                    cell.fill = head_fill
                longest = max((len(x) for x in str(value if value is not None else "").split("\n")), default=0)
                widths[c - 1] = max(widths[c - 1], longest)
        for c, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(c)].width = max(8, min(60, w + 2))
        ws.freeze_panes = "A2"
        if len(rows) > 2:
            ws.auto_filter.ref = f"A1:{get_column_letter(len(rows[0]))}{len(rows)}"
    texts = [b for b in notes if b.kind != "hr"]
    if any(b.kind != "h" for b in texts) or not tables:      # chỉ có đề mục (đã thành tên sheet): không cần sheet Ghi chú
        ws = wb.create_sheet("Ghi chú" if tables else "Nội dung", 0 if not tables else None)
        ws.column_dimensions["A"].width = 120
        r = 1
        if title:
            ws.cell(r, 1, title).font = Font(bold=True, size=14)
            r += 1
        ws.cell(r, 1, _stamp(today)).font = Font(italic=True, size=9, color="666666")
        r += 2
        for b in texts:
            text = b.text
            if b.kind == "li":
                text = "    " * b.level + "• " + plain(text)
            elif b.kind == "ol":
                text = "    " * b.level + f"{b.marker} " + plain(text)
            else:
                text = plain(text)
            cell = ws.cell(r, 1, text)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if b.kind == "h":
                cell.font = Font(bold=True, size=13 if b.level <= 2 else 11)
            r += 1
    if sources:
        ws = wb.create_sheet(_sheet_name("Nguồn", used, "Nguồn"))
        for c, (name, width) in enumerate((("Nhãn", 8), ("Nguồn", 80), ("Địa chỉ", 60)), 1):
            cell = ws.cell(1, c, name)
            cell.font, cell.fill, cell.border = Font(bold=True), head_fill, box
            ws.column_dimensions[get_column_letter(c)].width = width
        for r, (label, text, url) in enumerate(sources, 2):
            ws.cell(r, 1, label)
            ws.cell(r, 2, text).alignment = Alignment(wrap_text=True, vertical="top")
            if url:
                link = ws.cell(r, 3, url)
                link.hyperlink = url
                link.font = Font(color="1F4E9A", underline="single")
    wb.properties.title = title or None
    wb.properties.creator = "Trợ lý AI Hanoi Metro"
    buf = io.BytesIO()
    wb.save(buf)
    names = ", ".join(ws.title for ws in wb.worksheets)
    return Built(buf.getvalue(), f"Excel, {len(wb.worksheets)} sheet: {names}")


# ---------------------------------------------------------------- PDF
_PDF_CSS = """
body { font-size: 10pt; line-height: 1.4; }
h1 { font-size: 17pt; text-align: center; margin: 0 0 2pt 0; }
h2 { font-size: 14.5pt; margin: 12pt 0 4pt 0; }
h3 { font-size: 13pt; margin: 10pt 0 3pt 0; }
h4, h5, h6 { font-size: 11.5pt; margin: 8pt 0 3pt 0; }
p { margin: 0 0 5pt 0; text-align: justify; }
p.stamp { font-size: 8.5pt; color: #666666; font-style: italic; text-align: center; margin-bottom: 12pt; }
p.li { text-align: left; margin-bottom: 3pt; }
p.quote { font-style: italic; background-color: #f2f2f2; padding: 3pt 6pt; }
p.src { font-size: 9.5pt; text-align: left; margin-bottom: 2pt; }
pre { font-family: monospace; font-size: 9pt; background-color: #f2f2f2; padding: 4pt; }
table { border-collapse: collapse; width: 100%; margin: 2pt 0 8pt 0; }
th, td { border: 0.6pt solid #8c8c8c; padding: 2.5pt 4pt; vertical-align: top; font-size: 8.5pt; text-align: left; }
th { background-color: #dce6f2; text-align: center; }
hr { border: 0; border-top: 0.6pt solid #999999; }
a { color: #1f4e9a; }
"""


PREVIEW_MAX_CHARS = 250_000      # bản xem trước lớn hơn: không gửi (nằm trong tin nhắn LibreChat lưu lại)
_PREVIEW_CSS = """
* { box-sizing: border-box; }
body { margin: 0; background: #eef0f3; font-family: "Segoe UI", Roboto, "Noto Sans", "DejaVu Sans", Arial, sans-serif;
       color: #1f2328; font-size: 14px; line-height: 1.55; }
.bar { position: sticky; top: 0; background: #1f4e9a; color: #fff; padding: 8px 16px; font-size: 13px; z-index: 1; }
.page { max-width: 860px; margin: 18px auto; background: #fff; padding: 36px 44px; box-shadow: 0 1px 4px rgba(0,0,0,.15); }
.page.wide { max-width: 1180px; }
h1 { font-size: 22px; text-align: center; margin: 0 0 4px; }
h2 { font-size: 18px; margin: 22px 0 8px; } h3 { font-size: 16px; margin: 18px 0 6px; } h4, h5, h6 { font-size: 15px; }
p { margin: 0 0 8px; } p.stamp { text-align: center; color: #6b7280; font-style: italic; font-size: 12px; margin-bottom: 18px; }
p.li { margin-bottom: 4px; } p.quote { background: #f3f4f6; border-left: 3px solid #9ca3af; padding: 6px 10px; font-style: italic; }
p.src { font-size: 13px; margin-bottom: 4px; } p.sheet { font-weight: 600; color: #1f4e9a; margin: 16px 0 4px; }
pre { background: #f3f4f6; padding: 8px; overflow-x: auto; font-size: 12px; }
.tbl { overflow-x: auto; margin: 4px 0 14px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { border: 1px solid #c4c9d0; padding: 5px 8px; vertical-align: top; text-align: left; }
th { background: #dce6f2; text-align: center; } tr:nth-child(even) td { background: #fafbfc; }
a { color: #1f4e9a; } hr { border: 0; border-top: 1px solid #c4c9d0; }
"""
_KIND_NAMES = {"docx": "Word", "xlsx": "Excel", "pdf": "PDF"}


def preview_page(kind: str, title: str, body: str, summary: str, wide: bool = False) -> str:
    """Trang HTML tự chứa (không tải gì từ ngoài) để xem trước nội dung file ngay trong khung chat."""
    bar = (f"Bản xem trước file {_KIND_NAMES.get(kind, kind)}. Định dạng đầy đủ (font, trang"
           f"{', sheet, ô số' if kind == 'xlsx' else ''}) xem trong file tải về.")
    page = (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>{html_escape(title or "Xem trước")}</title>'
            f'<style>{_PREVIEW_CSS}</style></head><body><div class="bar">{bar}</div>'
            f'<div class="page{" wide" if wide else ""}">{body}</div></body></html>')
    return page if len(page) <= PREVIEW_MAX_CHARS else ""


def _html_inline(text: str) -> str:
    out = []
    for t, bold, italic, url in spans(text):
        h = html_escape(t).replace("\n", "<br/>")
        if url:
            h = f'<a href="{html_escape(url, quote=True)}">{h}</a>'
        if italic:
            h = f"<i>{h}</i>"
        if bold:
            h = f"<b>{h}</b>"
        out.append(h)
    return "".join(out)


FONT_FILES = {("normal", "normal"): "DejaVuSans.ttf", ("bold", "normal"): "DejaVuSans-Bold.ttf",
              ("normal", "italic"): "DejaVuSans-Oblique.ttf", ("bold", "italic"): "DejaVuSans-BoldOblique.ttf"}


def _font_dir() -> Optional[Path]:
    """Thư mục có đủ 4 kiểu DejaVu Sans: config/fonts (kèm repo), rồi bản đi kèm opencv, rồi font hệ thống. Không có thì
    dùng font có sẵn của MuPDF (chữ thường đủ dấu, nhưng chữ ĐẬM có hai dấu như "ố" bị lệch)."""
    here = Path(__file__).resolve().parents[2]
    candidates = [here / "config" / "fonts", Path("/usr/share/fonts/truetype/dejavu")]
    try:
        import cv2
        candidates.insert(1, Path(cv2.__file__).parent / "qt" / "fonts")
    except Exception:
        pass
    return next((d for d in candidates if all((d / f).is_file() for f in FONT_FILES.values())), None)


def _font_css() -> Tuple[str, Optional[object]]:
    import pymupdf
    folder = _font_dir()
    if folder is None:
        return "", None
    faces = "".join(f"@font-face {{ font-family: vn; src: url({name}); font-weight: {w}; font-style: {s}; }}\n"
                    for (w, s), name in FONT_FILES.items())
    return faces + "body, h1, h2, h3, h4, h5, h6, p, td, th, b, i { font-family: vn; }\n", pymupdf.Archive(str(folder))


def _html_body(title: str, blocks: List[Block], sources: Sequence[Source], today: date, sheets: bool = False) -> str:
    """Thân HTML của nội dung (dùng cho PDF và bản xem trước). sheets=True: ghi tên sheet Excel trên mỗi bảng."""
    html = []
    if title:
        html.append(f"<h1>{html_escape(title)}</h1>")
    html.append(f'<p class="stamp">{html_escape(_stamp(today))}</p>')
    heading, used, k = "", set(), 0
    for b in blocks:
        if b.kind == "h":
            heading = b.text
            level = min(6, b.level + 1)          # h1 dành cho tiêu đề file
            html.append(f"<h{level}>{_html_inline(b.text)}</h{level}>")
        elif b.kind == "p":
            html.append(f"<p>{_html_inline(b.text)}</p>")
        elif b.kind in ("li", "ol"):
            mark = ("•" if b.level == 0 else "–") if b.kind == "li" else html_escape(b.marker)
            left = 14 + 14 * b.level
            html.append(f'<p class="li" style="margin-left:{left}pt;text-indent:-{9 if b.kind == "li" else 13}pt">'
                        f"{mark} {_html_inline(b.text)}</p>")
        elif b.kind == "quote":
            html.append(f'<p class="quote">{_html_inline(b.text)}</p>')
        elif b.kind == "code":
            html.append(f"<pre>{html_escape(b.text)}</pre>")
        elif b.kind == "hr":
            html.append("<hr/>")
        elif b.kind == "table" and b.rows:
            k += 1
            if sheets:
                name = _sheet_name(heading or title, used, f"Bảng {k}")
                html.append(f'<p class="sheet">Sheet: {html_escape(name)}</p>')
            heading = ""
            rows = []
            for i, row in enumerate(b.rows):
                tag = "th" if i == 0 else "td"
                rows.append("<tr>" + "".join(f"<{tag}>{_html_inline(c)}</{tag}>" for c in row) + "</tr>")
            html.append('<div class="tbl"><table>' + "".join(rows) + "</table></div>")
    if sources:
        html.append("<h2>Nguồn</h2>")
        for label, text, url in sources:
            link = (f' – <a href="{html_escape(url, quote=True)}" target="_blank" rel="noopener">{html_escape(url)}</a>'
                    if url else "")
            html.append(f'<p class="src"><b>{html_escape(label)}</b> {html_escape(text)}{link}</p>')
    return "".join(html)


def _pdf(title: str, blocks: List[Block], sources: Sequence[Source], today: date) -> Built:
    import pymupdf

    html = [_html_body(title, blocks, sources, today)]
    wide = _columns(blocks) >= WIDE_COLUMNS
    page = pymupdf.paper_rect("a4-l" if wide else "a4")
    where = page + (50, 48, -50, -56)
    fonts, archive = _font_css()
    story = pymupdf.Story(html="<body>" + "".join(html) + "</body>", user_css=fonts + _PDF_CSS, archive=archive)
    doc = story.write_with_links(lambda n, filled: (page, where, None))
    total = doc.page_count
    for p in doc:
        label = f"Trang {p.number + 1}/{total}"
        p.insert_text((page.width / 2 - len(label) * 2.2, page.height - 28), label, fontsize=8.5, fontname="helv",
                      color=(0.4, 0.4, 0.4))
    doc.set_metadata({"title": title or "", "creator": "Trợ lý AI Hanoi Metro", "producer": "PyMuPDF"})
    try:
        doc.subset_fonts()                       # chỉ giữ chữ có dùng: nhúng cả 4 font DejaVu ~1,2 MB → ~0,2 MB
    except Exception:
        pass
    data = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return Built(data, f"PDF, {total} trang")
