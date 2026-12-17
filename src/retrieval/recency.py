"""
Văn bản cũ / mới. Câu hỏi không nêu thời gian thường muốn thông tin hiện tại, nhưng kho giữ cả bản cũ lẫn bản mới của cùng một
quy chế, quyết định, báo cáo định kỳ và 93% văn bản chưa rõ hiệu lực.
- newest_first: các văn bản CÙNG loại, CÙNG chủ đề trong kết quả đổi chỗ cho nhau để bản mới đứng trước; không thêm, không bỏ
  kết quả nào. Đã thử hạ bậc mọi văn bản cũ: không hơn mà làm tụt câu hỏi về văn bản cũ (đo 17/12, data/eval/xep_hang/v7.py).
- old_source_notes: ghi chú khi nguồn được trích đã cũ.
"""

import re
from datetime import date
from typing import Dict, Iterable, List, Optional, Sequence, Set

from src.indexing.models import DocRecord
from src.text.normalize import fold

SAME_SUBJECT = 0.75          # tỷ lệ từ chung của hai trích yếu (bỏ mọi cụm có chữ số: ngày, kỳ, số hiệu)
MIN_WORDS = 5                # trích yếu ngắn hơn ("báo cáo tháng 5") không đủ để kết luận cùng chủ đề
TIMELESS = {"TLKT"}          # tài liệu kỹ thuật của nhà thầu: ngày cũ không có nghĩa là lỗi thời


def subject(doc: DocRecord) -> Set[str]:
    return set(re.findall(r"\w+", re.sub(r"\S*\d\S*", " ", fold(doc.trich_yeu or ""))))


def same_subject(a: DocRecord, b: DocRecord) -> bool:
    x, y = subject(a), subject(b)
    return a.loai_vb == b.loai_vb and min(len(x), len(y)) >= MIN_WORDS and len(x & y) / len(x | y) >= SAME_SUBJECT


def newest_first(evidence: Sequence) -> List:
    """Trong mỗi nhóm cùng chủ đề: bản mới nhận các vị trí đứng trước. Văn bản chưa có ngày giữ nguyên chỗ."""
    out = list(evidence)
    docs: Dict[str, DocRecord] = {ev.doc.doc_id: ev.doc for ev in out if ev.doc.ngay_ban_hanh}
    left = list(docs)
    while left:
        head = docs[left[0]]
        group = {d for d in left if d == head.doc_id or same_subject(head, docs[d])}
        left = [d for d in left if d not in group]
        if len(group) > 1:
            places = [i for i, ev in enumerate(out) if ev.doc.doc_id in group]
            ordered = sorted((out[i] for i in places), key=lambda ev: ev.doc.ngay_ban_hanh, reverse=True)
            for i, ev in zip(places, ordered):
                out[i] = ev
    return out


def old_source_notes(docs: Iterable[DocRecord], years: float, today: Optional[date] = None) -> List[str]:
    """Một ghi chú chung cho các nguồn đã trích ban hành từ `years` năm trở lên; years <= 0 = tắt."""
    if years <= 0:
        return []
    today = today or date.today()
    old = []
    for doc in docs:
        try:
            issued = date.fromisoformat(doc.ngay_ban_hanh or "")
        except ValueError:
            continue
        age = (today - issued).days / 365.25
        if age >= years and doc.loai_vb not in TIMELESS:
            old.append(f"{doc.so_hieu or doc.source_file} (ban hành {issued:%d/%m/%Y}, khoảng {int(age)} năm trước)")
    if not old:
        return []
    return [f"Nguồn đã cũ: {'; '.join(old)}. Thông tin có thể đã thay đổi, nên kiểm tra văn bản mới hơn trước khi dùng."]
