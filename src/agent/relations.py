"""
Hanoi Metro AI Agent - Hỏi quan hệ giữa các văn bản (tiêu chí 28, 78, 82–87, 110 của bộ 120 tiêu chí).

"Văn bản nào thay thế QĐ 21/2023/QĐ-UBND?", "Căn cứ ban hành 2351/QĐ-ĐSHN là gì?", "Công văn nào trả lời 916/CV-VT&QLPT?"
trả lời bằng bảng doc_relations (quan hệ trích theo luật từ nội dung văn bản), không tìm đoạn văn gần nghĩa, không gọi LLM.

Hướng quan hệ:
- đi ra ("out"): văn bản X căn cứ / thay thế / sửa đổi / trả lời … những văn bản nào (ghi trong chính X);
- đi vào ("in"): những văn bản nào căn cứ / thay thế / sửa đổi / trả lời … X (ghi trong văn bản khác).
Quyền xem: chỉ hiện văn bản người hỏi được xem; văn bản đích không có trong kho chỉ hiện số hiệu do X ghi.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.text.codes import extract_codes, normalize_code
from src.text.normalize import fold

# loại quan hệ → (biểu thức nhận trong câu hỏi đã bỏ dấu, nhãn chiều đi ra, nhãn chiều đi vào)
KINDS: Dict[str, tuple] = {
    "thay_the": (r"thay the", "thay thế", "bị thay thế bởi"),
    "sua_doi": (r"sua doi|bo sung|dieu chinh", "sửa đổi, bổ sung", "được sửa đổi, bổ sung bởi"),
    "bai_bo": (r"bai bo|huy bo|thu hoi|bai bỏ", "bãi bỏ", "bị bãi bỏ bởi"),
    "tra_loi": (r"tra loi|phuc dap|hoi dap", "trả lời", "được trả lời bởi"),
    "can_cu": (r"can cu", "căn cứ vào", "được làm căn cứ cho"),
    "kem_theo": (r"kem theo|ban hanh kem", "kèm theo", "có văn bản kèm theo là"),
    "lien_quan": (r"lien quan|dan chieu|vien dan|nhac (den|toi)", "dẫn chiếu", "được dẫn chiếu trong"),
}
_RX_KIND = {k: re.compile(rf"\b({v[0]})\b") for k, v in KINDS.items()}
_RX_STATUS = re.compile(r"\b(con hieu luc|het hieu luc|hieu luc khong|con ap dung|con dung duoc)\b")
_RX_PASSIVE = re.compile(r"\b(bi|da bi|duoc|da duoc)\s+(?:\w+\s+){0,2}?(thay the|sua doi|bo sung|bai bo|huy bo|tra loi|"
                         r"phuc dap|can cu|dan chieu|vien dan)\b")
_STATUS_KINDS = ["thay_the", "bai_bo", "sua_doi"]


@dataclass
class RelationQuery:
    code: str
    kinds: List[str] = field(default_factory=list)          # rỗng = mọi loại
    direction: str = "both"                                 # out | in | both
    status: bool = False                                    # hỏi còn hiệu lực không
    guidance: bool = False                                  # hỏi "văn bản hướng dẫn X": không có loại riêng, xem guidance_query


def parse_relation_question(text: str) -> Optional[RelationQuery]:
    """Câu hỏi về quan hệ của một văn bản có số hiệu → RelationQuery; loại câu khác → None."""
    codes = list(dict.fromkeys(extract_codes(text) + extract_codes(text.upper())))
    if not codes:
        return None
    f = fold(text)
    kinds = [k for k, rx in _RX_KIND.items() if rx.search(f)]
    status = bool(_RX_STATUS.search(f))
    if not kinds and not status:
        return None
    code = codes[0]
    if status and not kinds:
        return RelationQuery(code, list(_STATUS_KINDS), "in", True)
    c = f.find(fold(code).split("/")[0])          # vị trí số hiệu (phần số) trong câu đã bỏ dấu
    v = min(m.start() for k in kinds for m in [_RX_KIND[k].search(f)])
    if _RX_PASSIVE.search(f):
        direction = "in"                          # "QĐ X bị thay thế bởi văn bản nào"
    elif 0 <= c < v:
        direction = "out"                         # "X thay thế văn bản nào", "X căn cứ vào đâu"
    elif "can_cu" in kinds or re.search(r"\bcua\b", f[v:c] if c > v else ""):
        direction = "out"                         # "căn cứ (ban hành) của X"
    else:
        direction = "in"                          # "văn bản nào thay thế / trả lời X"
    return RelationQuery(code, kinds, direction, status)


REFERS_BACK = re.compile(r"(?i)\b(nó|(?:văn bản|quyết định|công văn|thông báo|thông tư|nghị định)\s+(?:đó|này|trên|ấy))\b")


def with_code(follow_up: str, code: str) -> str:
    """Lượt nối tiếp không nhắc lại số hiệu ("nó trả lời văn bản nào?") → đặt số hiệu của câu trước vào chỗ đại từ;
    không có đại từ thì đặt cuối câu ("còn văn bản nào thay thế?" → "... thay thế <số hiệu>")."""
    text, n = REFERS_BACK.subn(code, follow_up, count=1)
    return text if n else f"{follow_up.rstrip(' ?.!')} {code}"


_RX_GUIDANCE = re.compile(r"\bhuong dan\b")
GUIDANCE_NOTE = ("Hệ thống chưa phân biệt riêng quan hệ \"hướng dẫn\" (trong kho, chữ \"hướng dẫn\" đi kèm số hiệu thường là "
                 "căn cứ hoặc liệt kê, khó xác định văn bản nào hướng dẫn văn bản nào). Đây là các văn bản căn cứ vào hoặc "
                 "nhắc tới văn bản được hỏi; mở từng văn bản để xem văn bản nào hướng dẫn thi hành.")


def guidance_query(code: str, follow_up: str) -> Optional[RelationQuery]:
    """Lượt nối tiếp "có văn bản nào hướng dẫn nó không?": không có loại quan hệ "hướng dẫn" trong bảng, nên trả các văn
    bản căn cứ vào / dẫn chiếu tới văn bản đó (kèm GUIDANCE_NOTE), thay vì dùng lại loại quan hệ của câu trước.
    Câu hỏi độc lập có chữ "hướng dẫn" vẫn đi đường tìm kiếm thường (LLM đọc nội dung)."""
    if not _RX_GUIDANCE.search(fold(follow_up)):
        return None
    return RelationQuery(code, ["can_cu", "lien_quan"], "in", guidance=True)


_RX_PROPOSAL = re.compile(r"\b(du thao|gop y|gopy|y kien|to trinh|ttr|de nghi|de xuat|bang so sanh|tong hop y kien|sua lan|"
                          r"tiep thu|giai trinh|thuyet minh|mau so|bieu mau)\b")


def is_proposal(doc) -> bool:
    """Văn bản chỉ ĐỀ XUẤT (dự thảo, tờ trình, góp ý, bảng so sánh…), không tự có hiệu lực thay thế / sửa đổi / bãi bỏ."""
    if (doc.loai_vb or "").upper() in ("TTR",):
        return True
    text = re.sub(r"[_.\-()]+", " ", fold(" ".join(x for x in (doc.source_file, doc.title, doc.trich_yeu or "") if x)))
    return bool(_RX_PROPOSAL.search(text))


def relation_label(kind: str, direction: str) -> str:
    return KINDS.get(kind, ("", kind, kind))[1 if direction == "out" else 2]


def same_code(a: str, b: str) -> bool:
    return bool(a and b) and normalize_code(a) == normalize_code(b)
