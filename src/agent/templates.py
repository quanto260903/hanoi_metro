"""
Văn bản mẫu cho soạn thảo: tìm văn bản CÙNG LOẠI, gần chủ đề trong kho (trong phạm vi xem của người hỏi), rút khung bằng
code để LLM học bố cục, cách mở đầu / kết thúc, cách đặt đề mục và văn phong – không học sự kiện.

- Chọn mẫu: lọc cứng loại văn bản (TTr / CV / BC), ưu tiên văn bản ĐI của Công ty (huong_vb=di), chỉ nhận văn bản đủ trang
  (pending_pages=0: văn bản "partial" hay mất đúng trang đầu – phần thể thức cần học nhất) và không quá dài.
- Rút khung không gọi LLM: đoạn mở đầu, các dòng đề mục kèm câu đầu của mục, đoạn kết trước "Nơi nhận". Số liệu, ngày tháng,
  số hiệu bị che thành "…" để LLM không chép số liệu cũ sang văn bản mới (đề mục "1.", "II.", "a)" giữ nguyên).
- Định dạng trang (lề, cỡ chữ, thụt đầu dòng) không học được từ kho Markdown: lấy theo Nghị định 30 khi xuất .docx.
"""

import re
from dataclasses import replace
from typing import List, Optional, Sequence

from src.indexing.models import Chunk, DocRecord
from src.store.base import DocumentStore, Filters
from src.text.normalize import approx_tokens

# loại văn bản cần soạn → mã loại trong chỉ mục; "tong_hop" không có loại tương ứng nên không dùng mẫu
TEMPLATE_TYPES = {"to_trinh": ["TTr"], "cong_van": ["CV"], "bao_cao": ["BC"]}

_HEADING = re.compile(r"^\s*(?:#{1,6}\s+|\*\*(?=\S)|(?:[IVXLC]+|\d+(?:\.\d+)*|[a-zđ])[.)]\s+|Điều\s+\d+|Phần\s+|Mục\s+)")
_HEADER_LINE = re.compile(r"(?i)(cộng hòa|cộng hoà|độc lập|tự do|hạnh phúc|^số\s*:|ngày\s+(?:\S+\s+)?tháng|^kính gửi|^v/v)")
_SIGNATURE = re.compile(r"(?i)^(?:kt\.|tm\.|tl\.|q\.|giám đốc|phó giám đốc|tổng giám đốc|chủ tịch|người ký|nơi nhận)")
_MARKER = re.compile(r"^\s*(?:#{1,6}\s+)?(?:\*\*)?(?:[IVXLC]+|\d+(?:\.\d+)*|[a-zđ])[.)]\s*")
_NUMBER = re.compile(r"\d[\d.,/:-]*\d|\d")


def find_templates(engine, store: DocumentStore, report_type: str, topic: str, filters: Optional[Filters],
                   limit: int = 2, max_pages: int = 15) -> List[DocRecord]:
    """Tối đa `limit` văn bản mẫu cùng loại, gần chủ đề, người hỏi được xem; [] nếu loại văn bản không có mẫu."""
    codes = TEMPLATE_TYPES.get(report_type)
    if not codes or limit <= 0:
        return []
    base = filters or Filters()
    chosen: List[DocRecord] = []
    for huong in (["di"], None):              # văn bản đi của Công ty trước, thiếu thì lấy mọi văn bản cùng loại
        res = engine.search(topic, replace(base, loai_vb=codes, huong_vb=huong), k=limit * 6)
        for ev in res.evidence:
            doc = ev.doc
            if doc.doc_id in {d.doc_id for d in chosen} or doc.pending_pages or not 0 < doc.total_pages <= max_pages:
                continue
            chosen.append(doc)
            if len(chosen) == limit:
                return chosen
    return chosen


def mask_numbers(line: str) -> str:
    """Che số liệu, ngày tháng, số hiệu; giữ ký hiệu đề mục đầu dòng ("1.", "II.", "a)")."""
    marker = _MARKER.match(line)
    head = marker.group(0) if marker else ""
    return head + _NUMBER.sub("…", line[len(head):])


def _lines(chunks: Sequence[Chunk]) -> List[str]:
    out: List[str] = []
    for ch in chunks:
        out.extend(x.strip() for x in ch.text.splitlines()
                   if any(c.isalpha() for c in x) and not x.strip().startswith("|"))      # bỏ dòng kẻ, bảng
    return out


def _caps(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.8 and len(line.split()) <= 14


def _take(lines: Sequence[str], budget: int) -> List[str]:
    out, used = [], 0
    for x in lines:
        cost = approx_tokens(x)
        if used + cost > budget:
            break
        out.append(x)
        used += cost
    return out


def skeleton(chunks: Sequence[Chunk], budget_tokens: int = 700) -> str:
    """Khung văn bản mẫu: mở đầu, đề mục + câu đầu mỗi mục, kết thúc; đã che số. "" nếu văn bản không có nội dung."""
    lines = _lines(chunks)
    if not lines:
        return ""
    end = next((i for i, x in enumerate(lines) if re.match(r"(?i)^\W*nơi nhận", x)), len(lines))
    body = lines[:end]
    # bỏ khối thể thức đầu văn bản: quốc hiệu, số ký hiệu, ngày tháng, tên cơ quan / tên loại văn bản viết hoa
    # chỉ xét khối đầu: dừng khi gặp hai dòng nội dung liền nhau (dòng in hoa về sau là đề mục / chữ ký, không phải thể thức)
    start = 0
    for i, x in enumerate(body[:20]):
        if _HEADER_LINE.search(x) or _caps(x):
            start = i + 1
        elif i - start >= 1:
            break
    body = body[start:]
    if not body:
        return ""
    quarter = max(budget_tokens // 4, 60)
    opening = _take([x for x in body if not _HEADING.match(x)][:6], quarter)
    outline: List[str] = []
    for i, x in enumerate(body):
        if _HEADING.match(x) and len(x) <= 200:
            outline.append(x)
            nxt = body[i + 1] if i + 1 < len(body) else ""
            if nxt and not _HEADING.match(nxt):
                outline.append("   " + (nxt[:160] + "…" if len(nxt) > 160 else nxt))
    # bỏ khối chữ ký: chức danh, họ tên người ký (dòng ngắn không có dấu câu)
    closing = [x for x in body[-6:] if not _SIGNATURE.match(x) and not _caps(x)
               and not (len(x.split()) <= 5 and not re.search(r"[.,;:!/]", x))][-3:]
    parts = ["[Mở đầu]", *opening]
    if outline:
        parts += ["[Các mục]", *_take(outline, budget_tokens - 2 * quarter)]
    if closing:
        parts += ["[Kết thúc]", *_take(closing, quarter)]
    return "\n".join(mask_numbers(x) for x in parts)
