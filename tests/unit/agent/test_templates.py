from dataclasses import dataclass, field
from typing import List

from src.agent.templates import find_templates, mask_numbers, skeleton
from src.indexing.models import Chunk, DocRecord
from src.store.base import Filters


def _chunk(text: str, seq: int = 0) -> Chunk:
    return Chunk(f"c{seq}", "d", "p", seq, 1, 1, "", "", text, text)


TO_TRINH = """CÔNG TY TNHH MTV ĐƯỜNG SẮT HÀ NỘI
CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM
Độc lập - Tự do - Hạnh phúc
Số: 522/TTr-KTCSHT
Hà Nội, ngày 12 tháng 3 năm 2026
TỜ TRÌNH
Căn cứ Quyết định số 1234/QĐ-UBND ngày 05/01/2020 của UBND Thành phố;
Phòng Kỹ thuật kính trình Chủ tịch xem xét nội dung sau:
1. Sự cần thiết
Hệ thống camera tại 12 nhà ga đã xuống cấp sau 5 năm sử dụng.
2. Kinh phí dự kiến
Tổng kinh phí 18.360.000 đồng.
| Hạng mục | Kinh phí |
-----------------------------
Kính đề nghị Chủ tịch xem xét phê duyệt.
Xin trân trọng cảm ơn!
TRƯỞNG PHÒNG
Nguyễn Văn An
Nơi nhận:
- Như trên;"""


def test_number_masking_keeps_heading_markers():
    assert mask_numbers("2.1. Kinh phí 18.360.000 đồng ngày 05/01/2020") == "2.1. Kinh phí … đồng ngày …"
    assert mask_numbers("II. Nội dung") == "II. Nội dung"
    assert mask_numbers("Quyết định số 1234/QĐ-UBND") == "Quyết định số …/QĐ-UBND"


def test_skeleton_keeps_structure_and_style_but_not_facts_or_signature():
    sk = skeleton([_chunk(TO_TRINH)])
    assert "[Mở đầu]" in sk and "Căn cứ Quyết định số …/QĐ-UBND ngày …" in sk
    assert "1. Sự cần thiết" in sk and "2. Kinh phí dự kiến" in sk and "Tổng kinh phí … đồng." in sk
    assert "Xin trân trọng cảm ơn!" in sk
    for leaked in ("18.360.000", "522/TTr", "CỘNG HÒA", "Nguyễn Văn An", "TRƯỞNG PHÒNG", "Như trên", "| Hạng mục", "-----"):
        assert leaked not in sk, leaked
    assert skeleton([]) == ""


@dataclass
class _Ev:
    doc: DocRecord


@dataclass
class _Res:
    evidence: List[_Ev]


@dataclass
class FakeEngine:
    by_huong: dict
    calls: list = field(default_factory=list)

    def search(self, query, filters, k):
        self.calls.append((query, filters))
        return _Res([_Ev(d) for d in self.by_huong.get(tuple(filters.huong_vb or ()), [])])


def _doc(doc_id: str, pages: int = 3, pending: int = 0) -> DocRecord:
    return DocRecord(doc_id, f"{doc_id}.pdf", "", doc_id, pages, loai_vb="TTr", pending_pages=pending)


def test_templates_are_same_type_outgoing_first_complete_and_short():
    engine = FakeEngine({("di",): [_doc("partial", pending=4), _doc("di1"), _doc("dai", pages=80)],
                         (): [_doc("di1"), _doc("den1"), _doc("den2")]})
    scope = Filters(access="pham-vi-nguoi-hoi")
    docs = find_templates(engine, None, "to_trinh", "xin kinh phí", scope, limit=2)
    assert [d.doc_id for d in docs] == ["di1", "den1"]
    assert all(f.loai_vb == ["TTr"] and f.access == "pham-vi-nguoi-hoi" for _, f in engine.calls), "luôn giữ quyền xem"
    assert [f.huong_vb for _, f in engine.calls] == [["di"], None]
    assert find_templates(engine, None, "tong_hop", "x", scope) == [] and find_templates(engine, None, "to_trinh", "x", scope, 0) == []
