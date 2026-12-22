"""
Hanoi Metro AI Agent - Search & Storage Contracts.
Thiết kế adapter dùng chung cho đánh giá thu nhỏ và triển khai thật (Mục 5.2 đề xuất):
Qdrant, PostgreSQL, SQLite (thử nghiệm) đều cài đặt cùng một giao diện, trả về [(chunk_id, thứ hạng)],
nên gộp RRF giống nhau cho mọi hệ và đổi nhánh từ khóa chỉ là thay một module.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Protocol, Sequence, Tuple

from src.indexing.models import Chunk, DocRecord, ParentSection
from src.text.abbrev import Expansion
from src.text.normalize import fold


@dataclass(frozen=True)
class AccessScope:
    """
    Phạm vi người dùng được xem: văn bản có nhãn phòng thuộc `phong`, hoặc doc_id được cấp riêng.
    Hai tập rỗng = không xem được văn bản nào (mặc định chặn). Filters.access = None nghĩa là không giới hạn.
    """
    phong: FrozenSet[str] = frozenset()
    doc_ids: FrozenSet[str] = frozenset()

    @property
    def empty(self) -> bool:
        return not self.phong and not self.doc_ids


@dataclass
class Filters:
    """Bộ lọc metadata và quyền, áp ở mọi nhánh TRƯỚC khi gộp kết quả."""
    doc_ids: Optional[List[str]] = None
    loai_vb: Optional[List[str]] = None
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    don_vi: Optional[List[str]] = None        # đơn vị người dùng được xem; None = không giới hạn
    max_muc_mat: int = 0                      # tài liệu mật không có trong chỉ mục; giữ để mở rộng
    lang: Optional[str] = None
    access: Optional[AccessScope] = None      # phân quyền theo phòng ban (src.access); None = không giới hạn
    huong_vb: Optional[List[str]] = None      # di / den / noi_bo / khong_ro (bảng doc_fields, src.indexing.enrich)


@dataclass
class ParsedQuery:
    """Câu hỏi đã phân tích bằng quy tắc (không cần LLM)."""
    text: str
    terms: List[str] = field(default_factory=list)          # từ nội dung (đã bỏ từ dừng)
    codes: List[str] = field(default_factory=list)          # số hiệu / mã đã chuẩn hóa
    expansions: List[Expansion] = field(default_factory=list)
    loai_vb: List[str] = field(default_factory=list)
    years: List[int] = field(default_factory=list)
    listing: bool = False                                   # "tất cả / liệt kê / danh sách"
    # "Các quyết định … năm 2026", "những công văn nào": hỏi danh sách nhưng không có chữ liệt kê. Chỉ trả bảng khi lập được
    # danh sách, không thì trả lời từ nội dung như câu thường
    listing_soft: bool = False
    huong_vb: List[str] = field(default_factory=list)       # "công văn đến", "văn bản đi"
    # loại văn bản là ĐỐI TƯỢNG được hỏi ("Báo cáo nào…", "Tìm quyết định về…"), khác loai_vb (mọi chữ loại văn bản
    # trong câu, kể cả "góp ý dự thảo hợp đồng") – hỏi đáp chỉ ưu tiên theo loai_hoi
    loai_hoi: List[str] = field(default_factory=list)
    # khoảng thời gian nêu trong câu ("tháng 8/2026", "quý III", "01–20/3/2026"): src.text.period.Period
    periods: List[Any] = field(default_factory=list)

    @property
    def timed(self) -> bool:
        """Câu đã chỉ rõ thời gian, một văn bản cụ thể, hoặc hỏi chuyện trước đây: không suy ra là hỏi tình hình hiện tại."""
        return bool(self.codes or self.years or self.periods or _RX_PAST.search(fold(self.text)))


_RX_PAST = re.compile(r"\b(?:truoc day|truoc kia|khi do|luc do|ban cu|lich su|giai doan)\b")
Ranked = List[Tuple[str, int]]

# Nguồn của một giá trị metadata bổ sung. Phân quyền chỉ dùng giá trị NGUON_DUYET; NGUON_AI chỉ để hiển thị.
NGUON_LUAT, NGUON_AI, NGUON_DUYET = "luat", "ai", "duyet"
_NGUON_RANK = {NGUON_AI: 0, NGUON_LUAT: 1, NGUON_DUYET: 2}


def nguon_rank(nguon: str) -> int:
    """Giá trị nguồn thấp hơn không được ghi đè giá trị nguồn cao hơn (AI < luật < người duyệt)."""
    return _NGUON_RANK.get(nguon, -1)


@dataclass
class DocField:
    """Một giá trị metadata bổ sung (bảng doc_fields): không nằm trong DocRecord nên không phải nhúng lại."""
    truong: str
    gia_tri: str
    nguon: str = NGUON_LUAT
    trang: Optional[int] = None               # trang chứng cứ (tính từ 1)
    do_tin_cay: str = ""
    phien_ban_bo_trich: str = ""
    ghi_chu: str = ""
    nguoi_duyet: str = ""


@dataclass
class DocRelation:
    """Quan hệ văn bản → văn bản (bảng doc_relations); lưu theo số hiệu đích, có doc_id_dich nếu đích có trong kho."""
    loai: str                                 # can_cu, tra_loi, thay_the, bai_bo, sua_doi, kem_theo, lien_quan
    so_hieu_dich: str
    doc_id_dich: str = ""
    trang: Optional[int] = None
    nguon: str = NGUON_LUAT
    doc_id: str = ""                          # văn bản nguồn (điền khi đọc ra)


@dataclass
class DocTask:
    """Nhiệm vụ được giao trong văn bản (bảng doc_tasks); hiện chỉ do AI trích."""
    phong: str
    nguoi: str
    noi_dung: str
    han: str = ""                             # ISO yyyy-mm-dd hoặc rỗng
    loai_han: str = ""                        # ngay | dinh_ky | khong_co
    trang: Optional[int] = None
    nguon: str = NGUON_AI
    doc_id: str = ""


ENTITY_TYPES = ("co_quan", "don_vi", "nguoi", "linh_vuc", "tuyen", "dia_diem", "du_an", "su_kien")
ENTITY_ROLES = ("ban_hanh", "chu_quan", "dia_danh", "nguoi_ky", "gui", "soan_thao", "noi_nhan", "de_biet",
                "linh_vuc_chinh", "linh_vuc_lien_quan", "chu_tri", "phoi_hop", "thuoc_tuyen", "thuoc_du_an", "nhac_toi")
MUC_NHAY_CAM = ("M0", "M1", "M2", "M3")   # chung / nội bộ theo lĩnh vực (mặc định) / hạn chế / dữ liệu cá nhân


def alias_key(name: str) -> str:
    """Khóa so khớp tên thực thể: bỏ dấu, chữ thường, chỉ giữ chữ và số ("Sở GTVT," → "so gtvt")."""
    return " ".join(re.findall(r"[0-9a-z]+", fold(name)))


@dataclass
class Entity:
    """Một thực thể dùng chung giữa nhiều văn bản (bảng entities): cơ quan, đơn vị, người, lĩnh vực, tuyến…"""
    entity_id: str
    loai: str                                 # một trong ENTITY_TYPES
    ten_chuan: str
    ma: str = ""                              # mã nghiệp vụ: XN3, LV12, PIC-…
    cha_id: str = ""                          # thực thể cha (ga thuộc tuyến, dự án thuộc tuyến)
    con_hieu_luc: bool = True
    aliases: List[str] = field(default_factory=list)   # cách viết khác (khi ghi; khi đọc ra thì rỗng)


@dataclass
class DocEntity:
    """Cạnh văn bản — vai trò — thực thể (bảng doc_entities)."""
    entity_id: str
    vai_tro: str                              # một trong ENTITY_ROLES
    chi_tiet: str = ""                        # chức vụ người ký, "để biết"…
    trang: Optional[int] = None
    nguon: str = NGUON_LUAT
    do_tin_cay: str = ""
    phien_ban_bo_trich: str = ""
    nguoi_duyet: str = ""
    doc_id: str = ""                          # điền khi đọc ra


def access_allows(scope: Optional[AccessScope], doc_id: str, labels: Sequence[str]) -> bool:
    """Một văn bản cụ thể có trong phạm vi xem không (dùng khi tra thẳng theo doc_id/số hiệu, mở file gốc)."""
    return scope is None or doc_id in scope.doc_ids or bool(scope.phong & set(labels))


class SearchBranch(Protocol):
    """Một nhánh tìm kiếm (vector hoặc từ khóa)."""
    name: str

    def index(self, doc: DocRecord, chunks: Sequence[Chunk]) -> None: ...

    def delete(self, doc_id: str) -> None: ...

    def search(self, query: ParsedQuery, filters: Filters, k: int) -> Ranked: ...


class DocumentStore(Protocol):
    """Kho metadata văn bản, mục cha và nội dung chunk (PostgreSQL khi triển khai, SQLite khi thử nghiệm)."""

    def upsert_document(self, doc: DocRecord, parents: Sequence[ParentSection], chunks: Sequence[Chunk]) -> None: ...

    def delete_document(self, doc_id: str) -> None: ...

    def set_pending_pages(self, pending: Dict[str, int]) -> int:
        """Ghi số trang scan chưa đọc vào metadata văn bản đã lập chỉ mục (không lập chỉ mục lại); trả số văn bản đã ghi."""
        ...

    def indexed_version(self, doc_id: str) -> Optional[str]: ...

    def get_document(self, doc_id: str) -> Optional[DocRecord]: ...

    def get_documents(self, doc_ids: Sequence[str]) -> Dict[str, DocRecord]: ...

    def find_documents_by_code(self, code: str, limit: int = 5) -> List[DocRecord]: ...

    def list_documents(self, filters: Filters, keyword: str = "", limit: int = 200, offset: int = 0,
                       groups: Sequence[Sequence[str]] = (), issued: Optional[Tuple[str, str]] = None,
                       undated: bool = False) -> Tuple[List[DocRecord], int]:
        """groups: mỗi nhóm cần ít nhất một cách viết (mọi từ của cách viết đó) có trong số hiệu / trích yếu / tên file.
        issued: ngày ban hành trong khoảng ISO (từ, đến); undated: chỉ văn bản chưa rõ ngày ban hành."""
        ...

    def get_chunks(self, chunk_ids: Sequence[str]) -> Dict[str, Chunk]: ...

    def get_document_chunks(self, doc_id: str) -> List[Chunk]: ...

    def get_parents(self, parent_ids: Sequence[str]) -> Dict[str, ParentSection]: ...

    def set_access_labels(self, doc_id: str, phong: Sequence[str], nguon: str = "", ghi_chu: str = "") -> None: ...

    def access_labels(self, doc_ids: Sequence[str]) -> Dict[str, List[str]]: ...

    # ---- metadata bổ sung (src.indexing.enrich); khóa doc_id, không đụng tới chunk/vector
    def set_doc_fields(self, doc_id: str, fields: Sequence[DocField]) -> List[str]:
        """Ghi các trường; không ghi đè giá trị có nguồn cao hơn (duyet > luat > ai). Trả về tên trường đã đổi."""
        ...

    def doc_fields(self, doc_ids: Sequence[str], truong: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, DocField]]: ...

    def set_doc_relations(self, doc_id: str, relations: Sequence[DocRelation], nguon: str) -> None:
        """Thay toàn bộ quan hệ nguồn `nguon` của văn bản."""
        ...

    def doc_relations(self, doc_ids: Sequence[str]) -> List[DocRelation]:
        """Quan hệ đi ra từ các văn bản."""
        ...

    def relations_to(self, doc_id: str, so_hieu: str = "") -> List[DocRelation]:
        """Quan hệ trỏ tới văn bản (theo doc_id_dich hoặc số hiệu đích)."""
        ...

    def set_doc_tasks(self, doc_id: str, tasks: Sequence[DocTask], nguon: str) -> None: ...

    def doc_tasks(self, doc_ids: Sequence[str]) -> List[DocTask]: ...
