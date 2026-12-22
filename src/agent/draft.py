"""
Xuất bản dự thảo ra file Word (.docx) theo thể thức Nghị định 30/2020/NĐ-CP (Phụ lục I), bằng thư viện chuẩn (zipfile + XML),
không cần cài python-docx trên máy chủ.

- Trang A4, lề trên/dưới 20 mm, trái 30 mm, phải 15 mm; Times New Roman; nội dung cỡ 14, căn đều hai bên, thụt đầu dòng
  1,27 cm, cách đoạn 6 pt, giãn dòng 1,15.
- Đầu văn bản: bảng 2 cột không viền – tên cơ quan chủ quản / cơ quan ban hành (in hoa, đậm), số ký hiệu, "V/v" (công văn)
  | Quốc hiệu (in hoa, đậm, cỡ 13), Tiêu ngữ (đậm, cỡ 14), địa danh ngày tháng (nghiêng). Tên loại và trích yếu ở giữa, đậm.
- Cuối văn bản: bảng 2 cột – "Nơi nhận:" (đậm nghiêng, cỡ 12; danh sách cỡ 11) | chức vụ người ký (in hoa, đậm).
- Nội dung lấy từ phần Markdown LLM viết: "## …" → đề mục đậm; "- …" → gạch đầu dòng; **đậm**, *nghiêng*. Trích dẫn [n]
  bỏ khỏi bản Word (văn bản trình ký không ghi), "[cần bổ sung: …]" tô vàng để cán bộ thấy chỗ phải điền.
"""

import io
import re
import zipfile
from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Tuple
from xml.sax.saxutils import escape

from src.text.normalize import fold


@dataclass
class DraftForm:
    report_type: str        # bao_cao | to_trinh | cong_van | tong_hop
    name: str               # tên loại văn bản in hoa ("TỜ TRÌNH"); "" với công văn
    code: str               # ký hiệu loại ("TTr")
    topic: str              # trích yếu
    recipient: str = ""
    unit: str = ""
    organization: str = ""


# dòng cuối mọi bản dự thảo trong khung chat: lượt sau nhận ra tin trước là dự thảo (sửa tiếp, src/agent/revise.py)
DRAFT_NOTE = ("> *Dự thảo do trợ lý AI soạn từ tài liệu nội bộ; cán bộ soạn thảo kiểm tra số liệu, bổ sung các mục "
              "[cần bổ sung] trước khi trình ký.*")
MM = 56.7                   # twip trên mm
_CITE = re.compile(r"\s?\[\d+(?:\s*[,–-]\s*\d+)*\]")
_INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[cần bổ sung[^\]]*\])")


def _run(text: str, size: int = 14, bold: bool = False, italic: bool = False, highlight: bool = False,
         underline: bool = False) -> str:
    props = ['<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>']
    props += ["<w:b/>"] if bold else []
    props += ["<w:i/>"] if italic else []
    props += ['<w:u w:val="single"/>'] if underline else []
    props += ['<w:highlight w:val="yellow"/>'] if highlight else []
    props += [f'<w:sz w:val="{size * 2}"/><w:szCs w:val="{size * 2}"/>']
    return f'<w:r><w:rPr>{"".join(props)}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def _inline(text: str, size: int = 14) -> str:
    """**đậm**, *nghiêng*, [cần bổ sung: …] trong một dòng Markdown → các run."""
    out = []
    for part in _INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            out.append(_run(part[2:-2], size, bold=True))
        elif part.startswith("[cần bổ sung"):
            out.append(_run(part, size, highlight=True))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append(_run(part[1:-1], size, italic=True))
        else:
            out.append(_run(part, size))
    return "".join(out)


def _para(runs: str, align: str = "both", indent_first: float = 0, indent_left: float = 0, before: int = 0,
          after: int = 6, keep_next: bool = False) -> str:
    props = [f'<w:jc w:val="{align}"/>',
             f'<w:spacing w:before="{before * 20}" w:after="{after * 20}" w:line="276" w:lineRule="auto"/>']
    if indent_first or indent_left:
        props.append(f'<w:ind w:left="{int(indent_left * MM)}" w:firstLine="{int(indent_first * MM)}"/>')
    if keep_next:
        props.append("<w:keepNext/>")
    return f'<w:p><w:pPr>{"".join(props)}</w:pPr>{runs}</w:p>'


def _cell(paragraphs: List[str], width_mm: float) -> str:
    return (f'<w:tc><w:tcPr><w:tcW w:w="{int(width_mm * MM)}" w:type="dxa"/></w:tcPr>'
            f'{"".join(paragraphs) or _para("")}</w:tc>')


def _grid_col(width_mm: float) -> str:
    return f'<w:gridCol w:w="{int(width_mm * MM)}"/>'


def _table(left: List[str], right: List[str], widths: Tuple[float, float] = (65, 100)) -> str:
    none = "".join(f'<w:{s} w:val="nil"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{int(sum(widths) * MM)}" w:type="dxa"/><w:tblBorders>{none}</w:tblBorders>'
            f'<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>'
            f'{"".join(_grid_col(w) for w in widths)}</w:tblGrid>'
            f'<w:tr>{_cell(left, widths[0])}{_cell(right, widths[1])}</w:tr></w:tbl>')


def _center(text: str, size: int = 13, bold: bool = False, italic: bool = False, after: int = 0, underline: bool = False):
    return _para(_run(text, size, bold, italic, underline=underline), align="center", after=after)


def _header(form: DraftForm, today: date) -> List[str]:
    if form.report_type == "tong_hop":
        return [_center(form.name, 14, bold=True), _center(form.topic, 14, bold=True, after=12)]
    unit = (form.unit or "[TÊN ĐƠN VỊ SOẠN THẢO]").upper()
    left = [_center(form.organization.upper(), 12), _center(unit, 12, bold=True, after=6),
            _center(f"Số: …/{form.code}-[viết tắt đơn vị]", 13)]
    if form.report_type == "cong_van":
        left.append(_center(f"V/v {form.topic}", 12))
    right = [_center("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", 13, bold=True),
             _center("Độc lập - Tự do - Hạnh phúc", 14, bold=True, underline=True, after=6),
             _center(f"Hà Nội, ngày … tháng {today.month:02d} năm {today.year}", 14, italic=True)]
    out = [_table(left, right), _para("", after=6)]
    if form.name:
        out += [_center(form.name, 14, bold=True), _center(form.topic, 14, bold=True, after=12)]
    if form.report_type in ("to_trinh", "cong_van"):
        out.append(_para(_run(f"Kính gửi: {form.recipient or '[cần bổ sung: nơi nhận]'}", 14,
                              highlight=not form.recipient), align="center", after=12))
    return out


def _footer(form: DraftForm) -> List[str]:
    if form.report_type == "tong_hop":
        return []
    left = [_para(_run("Nơi nhận:", 12, bold=True, italic=True), align="left", after=0),
            _para(_run("- Như trên;", 11), align="left", after=0),
            _para(_run(f"- Lưu: VT, {form.unit or '[đơn vị]'}.", 11), align="left", after=0)]
    right = [_center("[CHỨC VỤ NGƯỜI KÝ]", 14, bold=True, after=48), _center("(Ký, ghi rõ họ tên)", 14, italic=True)]
    return [_para("", after=6), _table(left, right, (80, 85))]


def _body(markdown: str) -> List[str]:
    out = []
    for raw in markdown.splitlines():
        line = _CITE.sub("", raw).rstrip()
        if not line.strip():
            continue
        heading = re.match(r"^\s*#{1,6}\s+(.*)$", line)
        bullet = re.match(r"^\s*[-*+]\s+(.*)$", line)
        if heading:
            out.append(_para(_run(heading.group(1).strip().strip("*"), 14, bold=True), indent_first=12.7,
                             before=6, keep_next=True))
        elif bullet:
            out.append(_para(_inline("- " + bullet.group(1)), indent_first=12.7))
        else:
            out.append(_para(_inline(line.strip()), indent_first=12.7))
    return out


def build_docx(form: DraftForm, body_markdown: str, today: Optional[date] = None) -> bytes:
    """File .docx hoàn chỉnh (bytes) của bản dự thảo."""
    parts = _header(form, today or date.today()) + _body(body_markdown) + _footer(form)
    section = (f'<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="{int(20 * MM)}" w:right="{int(15 * MM)}" '
               f'w:bottom="{int(20 * MM)}" w:left="{int(30 * MM)}" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    return package_docx("".join(parts) + section)


def package_docx(body_xml: str) -> bytes:
    """Gói phần thân (đoạn, bảng, sectPr) thành file .docx tối thiểu Word mở được (dùng chung với src/files/xuat_file.py)."""
    document = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f'<w:body>{body_xml}</w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/word/document.xml" '
                   'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                   '</Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" '
                   'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                   'Target="word/document.xml"/></Relationships>')
        z.writestr("word/document.xml", document)
    return buf.getvalue()


def file_name(form: DraftForm) -> str:
    """Tên file tải về: "Du_thao_To_trinh_<chủ đề>.docx" (chỉ chữ, số, gạch dưới)."""
    kind = {"to_trinh": "To_trinh", "cong_van": "Cong_van", "bao_cao": "Bao_cao", "tong_hop": "Tong_hop"}.get(
        form.report_type, "Van_ban")
    topic = re.sub(r"[^a-z0-9]+", "_", fold(form.topic)).strip("_")[:50]
    return f"Du_thao_{kind}_{topic or 'moi'}.docx"
