"""
Nhận ra câu chat trong model hỏi đáp là yêu cầu TRA CỨU, TÓM TẮT hay SOẠN THẢO, để người dùng không phải gõ /tomtat, /baocao.

Cách làm: xét NGỮ PHÁP câu yêu cầu, không xét chủ đề.
- Câu mở đầu (sau lời nhờ "giúp tôi", "hãy", "bạn ơi"…) bằng động từ tóm tắt ("tóm tắt", "nêu ý chính"…), hoặc có vế
  ", tóm tắt cho tôi" → tóm tắt.
- Câu mở đầu bằng động từ soạn ("soạn", "viết", "dự thảo"…), hoặc "tôi cần một tờ trình…" → soạn thảo. Động từ nhiều nghĩa
  ("lập", "làm", "chuẩn bị", "thảo") chỉ tính khi ngay sau là loại văn bản ("lập báo cáo", "làm giúp tôi tờ trình").
- Còn lại → tra cứu, kể cả câu hỏi có chủ ngữ: "ai soạn tờ trình…", "phòng nào lập báo cáo…".

Vì sao quy tắc mà không so nghĩa như bộ định tuyến phạm vi (src/retrieval/scope.py): đo 10/12/2026, so vector bge-m3 cả câu
với câu mẫu chỉ đúng 47/59 câu vì chủ đề lấn át động từ ("Tìm tờ trình về chi phí AI" ra soạn thảo). Động từ yêu cầu là tập
đóng, khác với câu ngoài phạm vi (đủ kiểu nói) nên mới cần so nghĩa ở đó.
Không chắc → tra cứu: nhầm sang tra cứu vẫn ra câu trả lời có nguồn; nhầm sang soạn thảo sinh văn bản người dùng không cần.
"""

import re
import unicodedata
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from src.text.codes import extract_codes
from src.text.normalize import fold

TRA_CUU, TOM_TAT, SOAN_THAO = "tra_cuu", "tom_tat", "soan_thao"

# lời nhờ / xưng hô đứng trước động từ (dạng đã bỏ dấu): "bạn ơi, giúp tôi", "hãy", "nhờ bạn", "tôi cần", "cho mình"
# Xưng hô chỉ tính khi có "ơi", dấu phẩy hoặc lời nhờ theo sau: dạng bỏ dấu "ban", "chi" còn là "bản", "chi" ("Bản tóm tắt
# dự án nằm ở đâu", "Chi phí…").
_POLITE = (r"(?:(?:(?:ban|anh|chi|em|tro ly)(?: oi|(?=\s*,)|(?= (?:hay|giup|vui long|lam on|xin)\b))|"
           r"(?<=nho )(?:ban|anh|chi|em|tro ly)|hay|vui long|lam on|"
           r"xin|nho|giup|giup do|ho|cho|toi|minh|tui|em|can|muon|duoc)(?:\s+|\s*,\s*))*")
_DOC = (r"(?:mot |1 |cac )?(?:ban |van ban )?(?:du thao )?(?:to trinh|cong van|bao cao|ban tong hop|tong hop|thong bao|"
        r"ke hoach|quyet dinh|bien ban|de an|phuong an|du toan|giay moi|van ban|thu moi)\b")
_SUMMARY = (r"(?:doc (?:va |roi )?)?(?:tom tat|tom luoc|tom lai|tom gon|rut gon|diem lai|"
            r"(?:neu|rut ra|liet ke|cho toi) (?:cac |nhung )?(?:y|diem|noi dung) (?:chinh|quan trong))\b")
_STRONG_DRAFT = r"(?:soan(?: thao)?|viet(?! tat\b)|du thao)\b"
_WEAK_DRAFT = r"(?:lap(?! tuc\b)|lam(?! (?:the nao|sao|gi|ro|viec)\b)|chuan bi|thao(?! luan\b))\b"

_SUMMARY_HEAD = re.compile(_POLITE + _SUMMARY)
_SUMMARY_CLAUSE = re.compile(r"[,.;:]\s*" + _POLITE + _SUMMARY)
_SUMMARY_NOUN = re.compile(_POLITE + r"(?:mot |1 )?ban tom tat\b")
_DRAFT_HEAD = re.compile(_POLITE + _STRONG_DRAFT)
_WEAK_HEAD = re.compile(_POLITE + _WEAK_DRAFT + r"\s+(?:" + _POLITE + r")?" + _DOC)
_NEED_DOC = re.compile(_POLITE + _DOC)
_POLITE_ONLY = re.compile(_POLITE)
# từ để hỏi: câu có động từ soạn mà là câu hỏi ("Cần lập kế hoạch ra sao…", "Dự thảo quy định … cần góp ý những nội dung
# nào?") → tra cứu. "được không" cuối câu nhờ là lời lịch sự, không phải câu hỏi nên không có ở đây.
_QUESTION = re.compile(r"\b(?:ra sao|the nao|nao|gi|bao nhieu|o dau|khi nao|tai sao|vi sao|co phai)\b")
_TOPIC_LEAD = re.compile(r"\s*" + _POLITE + r"(?:" + _DOC + r")?\s*(?:ve viec |ve |v/v )?")


@dataclass
class Intent:
    kind: str           # tra_cuu | tom_tat | soan_thao
    rest: str = ""      # phần câu sau động từ yêu cầu (chủ đề cần soạn / văn bản cần tóm tắt); "" nếu không tách được


def _aligned(text: str):
    """Câu gốc (chuẩn hóa khoảng trắng, NFC) và dạng bỏ dấu cùng độ dài để cắt câu gốc theo vị trí khớp trên dạng bỏ dấu."""
    t = " ".join(unicodedata.normalize("NFC", text).split())
    f = fold(t)
    return t, (f if len(f) == len(t) else None)


def _after(text: str, folded, end: int) -> str:
    return text[end:].strip(" ,.:;") if folded is not None else ""


def detect(text: str) -> Intent:
    t, f = _aligned(text)
    key = f if f is not None else fold(t)
    head = _SUMMARY_HEAD.match(key)
    if head is None and _requested(key, "can|muon|cho"):              # "cho tôi bản tóm tắt…"
        head = _SUMMARY_NOUN.match(key)
    if head:
        return Intent(TOM_TAT, _after(t, f, head.end()))
    clause = _SUMMARY_CLAUSE.search(key)
    if clause:
        return Intent(TOM_TAT, t[:clause.start()].strip() if f is not None else "")
    head = _DRAFT_HEAD.match(key) or _WEAK_HEAD.match(key)
    # "tôi cần một tờ trình…" là soạn; "cho tôi công văn về…" và "tôi cần công văn 916/…" là tìm
    if head is None and _requested(key, "can|muon") and not extract_codes(t):
        head = _NEED_DOC.match(key)
    if head and not _QUESTION.search(key):
        return Intent(SOAN_THAO, draft_topic(t))
    return Intent(TRA_CUU)


# Động từ sửa văn bản. Dạng bỏ dấu nhiều nghĩa ("bo" = bỏ / bộ, "thay" = thay / thấy, "doi" = đổi / đội, "dien" = điền /
# điện…) chỉ tính khi đi cùng chữ đặc trưng của việc sửa ("bỏ đoạn", "thay bằng", "đổi thành", "điền vào").
_REVISE = re.compile(_POLITE + r"(?:them|bo sung|sua|chinh|chinh sua|dieu chinh|xoa|luoc bo|viet lai|soan lai|lam lai|"
                     r"rut gon|rut ngan|ngan gon|ngan lai|chi tiet hon|mo rong|nhan manh|ghi ro|neu ro|cap nhat|"
                     r"trinh bay lai|sap xep lai|"
                     r"bo (?:di|phan|doan|muc|cau|y|bot|het|noi dung|dong)|thay (?:bang|the|cho|vao)|"
                     r"doi (?:lai|thanh|sang|ten|tieu de|cach|giong)|dua (?:them|vao|ra|len)|"
                     r"chuyen (?:sang|thanh|len|xuong|doan|muc)|tach (?:rieng|thanh|ra)|gop (?:lai|chung|thanh)|"
                     r"dien (?:vao|them|so))\b")
# yêu cầu sửa có thêm nội dung → tìm tài liệu bổ sung; sửa câu chữ / bố cục thì không
_ADDS_CONTENT = re.compile(r"\b(?:them|bo sung|mo rong|chi tiet|ghi ro|neu ro|cap nhat|dua (?:them|vao)|dien)\b")


def is_revision(text: str) -> bool:
    """Câu nhờ sửa bản dự thảo vừa soạn (chỉ xét khi lượt trước là dự thảo): mở đầu bằng động từ sửa, không phải câu hỏi."""
    key = fold(" ".join(text.split()))
    return bool(_REVISE.match(key)) and not _QUESTION.search(key)


def adds_content(text: str) -> bool:
    return bool(_ADDS_CONTENT.search(fold(text)))


def _requested(key: str, words: str) -> bool:
    """Lời nhờ đầu câu có chữ xin ("tôi cần", "muốn", "cho tôi"), để danh từ đứng đầu ("bản tóm tắt", "một tờ trình") được
    hiểu là thứ được yêu cầu chứ không phải chủ ngữ của câu hỏi ("Bản tóm tắt dự án nằm ở đâu")."""
    lead = _POLITE_ONLY.match(key).group(0)
    return bool(re.search(rf"\b(?:{words})\b", lead))


def draft_topic(text: str) -> str:
    """Chủ đề văn bản cần soạn: bỏ lời nhờ, động từ soạn và loại văn bản ở đầu câu.
    "Soạn cho tôi công văn về việc điều chỉnh giờ chạy tàu" → "điều chỉnh giờ chạy tàu". Không tách được → cả câu."""
    t, f = _aligned(text)
    if f is None:
        return t
    head = _DRAFT_HEAD.match(f) or re.compile(_POLITE + _WEAK_DRAFT).match(f)
    start = head.end() if head else 0
    lead = _TOPIC_LEAD.match(f, start)
    topic = t[lead.end():].strip(" ,.:;") if lead else ""
    return topic or t


# ---------------------------------------------------------------- câu cần vòng lặp agent (src/agent/loop.py)
# Văn bản pháp luật / quy định bên ngoài công ty (dạng bỏ dấu). "quy dinh" đơn lẻ không tính: kho nội bộ cũng đầy quy định.
_EXTERNAL_LAW = re.compile(r"\b(?:thong tu|nghi dinh|nghi quyet cua chinh phu|luat|bo luat|quy chuan|tieu chuan "
                           r"(?:quoc gia|viet nam|nganh)|qcvn|tcvn|van ban phap luat|van ban quy pham|quy dinh (?:cua )?"
                           r"(?:nha nuoc|phap luat|chinh phu|bo|thanh pho)|cua bo (?:xay dung|giao thong)|cua chinh phu)\b")
_COMPARE = re.compile(r"\b(?:so sanh|doi chieu|doi sanh|khop|phu hop|trai (?:voi|luat|quy)|mau thuan|khac (?:gi|nhau|biet)|"
                      r"co dung|dung voi|tuan thu|dap ung|con hieu luc|het hieu luc|bi thay the|cap nhat theo|sai lech|"
                      r"vuot|thap hon|cao hon)\b")
_WEB = re.compile(r"\b(?:tren mang|tren internet|tren web|tim tren google|tra cuu (?:ngoai|tren mang|web)|nguon ben ngoai|"
                  r"web ?search|search(?: tren)? (?:web|mang|google|internet)|tra web|tim (?:tren |tren mang |)web|"
                  r"tra google|search google)\b")
# đấu thầu là lĩnh vực luật bên ngoài (Luật Đấu thầu, nghị định hướng dẫn): hỏi về gói thầu kèm "luật / quy định" là
# cần tra văn bản pháp luật hiện hành chứ không chỉ kho nội bộ
_PROCUREMENT = re.compile(r"\b(?:dau thau|goi thau|lua chon nha thau|chi dinh thau|chao hang canh tranh|ho so moi thau|"
                          r"ke hoach lua chon nha thau)\b")
# nhờ tư vấn / hỏi căn cứ pháp lý, thủ tục phải làm theo luật
_ADVISE = re.compile(r"\b(?:tu van|can cu(?: phap ly)?|co so phap ly|theo (?:luat|quy dinh|phap luat)|"
                     r"lam theo (?:luat|quy dinh)|ap dung (?:luat|quy dinh|van ban)|quy dinh nao|"
                     r"luat (?:nao|gi|ra sao|the nao|lieu|liec)|thu tuc|trinh tu|phai lam gi|can lam gi|nhung gi)\b")


# AGENT_ROUTE=wide: câu nhắc tới kiến thức bên ngoài → giao agent tự chọn kho / web (bản test, 17/12)
_STANDARD_CODE = re.compile(r"\b(?:iec|en|iso|ieee|uic|astm|tcvn|qcvn|nfpa|bs|din|ansi|jis|gb|ul|itu|etsi|csa)"
                            r"[ /-]?\d{2,}")
_OUTSIDE = re.compile(r"\b(?:tieu chuan|quy chuan|luat|nghi dinh|thong tu|nghi quyet|van ban phap luat|"
                      r"gia thi truong|bao gia|gia (?:ca|ban|tham khao|hien nay|bao nhieu)|thi truong|xu huong|"
                      r"cong nghe (?:moi|hien dai|tien tien)|the gioi|quoc te|nuoc ngoai|cac nuoc|nhat ban|han quoc|"
                      r"trung quoc|chau au|singapore|dong nam a|asean|chau a|khu vuc|mot so nuoc|nuoc khac|"
                      r"kinh nghiem (?:cua |o |tai )?(?:cac|nuoc|quoc)|tin tuc|suat dau tu|chi phi (?:dau tu|xay dung) "
                      r"(?:tren|moi|1) ?km|tim ky|tra cuu ky|tim hieu ky|nghien cuu|tong hop (?:cac )?nguon|"
                      r"hien hanh|nha san xuat|nha cung cap|hang san xuat|metro (?:cac|o|tai)|"
                      r"duong sat do thi (?:cac|o|tai|tren)|cbtc|goa ?[1-4]|tri tue nhan tao|chuyen doi so)\b")


# ---------------------------------------------------------------- câu xin tạo file (công cụ tao_file của agent)
_FILE_FORMAT = r"(word|docx|excel|xlsx|pdf|bang tinh)"
_FILE_REQUEST = re.compile(
    # động từ tạo / xuất … (≤ 80 ký tự) … định dạng: "làm cho tôi file Excel…", "xuất câu trả lời trên ra Word".
    # Không dùng động từ nhiều nghĩa: "lưu trữ", "in", "kê / thiết kế", "chuyển"; "làm sao / làm rõ" là hỏi, không phải nhờ
    rf"\b(?:tao|lam(?! (?:the nao|sao|gi|ro|viec|cach)\b)|xuat|lap|soan|viet|tong hop|dong goi)\b"
    rf"[^.?!\n]{{0,80}}?\b{_FILE_FORMAT}\b"
    # "… ra / thành / dưới dạng (file) PDF"
    rf"|\b(?:ra|thanh|duoi dang|dang|sang|vao)\s+(?:(?:mot|1)\s+)?(?:(?:file|tep|ban|bang)\s+)?{_FILE_FORMAT}\b"
    # "xuất file" không nói định dạng
    r"|\bxuat\s+(?:ra\s+)?(?:file|tep)\b"
    # có số lượng: "tương tự 1 file excel và 1 file pdf" ("gửi cho tôi file PDF của QĐ 123" là xin bản gốc: không tính)
    rf"|\b(?:mot|1|2|3|hai|ba)\s+(?:file|tep|ban)\s+{_FILE_FORMAT}\b")
_FORMATS = {"word": "docx", "docx": "docx", "excel": "xlsx", "xlsx": "xlsx", "bang tinh": "xlsx", "pdf": "pdf"}


def file_request(text: str) -> Optional[frozenset]:
    """Câu nhờ TẠO file ("làm file Excel so sánh…", "xuất câu trả lời trên ra PDF") → tập định dạng được nêu (rỗng = không
    nói định dạng); None = không xin file. Câu hỏi về file có sẵn ("file PDF của quyết định 12 ở đâu") không tính: phải có
    động từ tạo / xuất hoặc "ra / thành / dưới dạng <định dạng>"."""
    words = fold(text or "")
    if not _FILE_REQUEST.search(words):
        return None
    return frozenset(_FORMATS[m] for m in re.findall(rf"\b{_FILE_FORMAT}\b", words))


# ---------------------------------------------------------------- lĩnh vực công việc (quy tắc "tìm kỹ trên web")
WORK_TERMS_FILE = Path(__file__).resolve().parents[2] / "config" / "scope" / "linh_vuc_cong_ty.txt"
_work_cache: dict = {}


def _work_pattern(path: Path = WORK_TERMS_FILE) -> Optional["re.Pattern"]:
    """Biểu thức khớp mọi cụm trong file thuật ngữ lĩnh vực (đã bỏ dấu); đọc lại khi file đổi."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    hit = _work_cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    terms = sorted({" ".join(fold(line).split()) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")}, key=len, reverse=True)
    rx = re.compile(r"\b(?:" + "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in terms if t) + r")\b") if terms else None
    _work_cache[path] = (mtime, rx)
    return rx


def work_related(text: str, path: Path = WORK_TERMS_FILE) -> bool:
    """Câu thuộc lĩnh vực công việc của công ty (đường sắt đô thị, Hanoi Metro…) theo danh mục thuật ngữ
    config/scope/linh_vuc_cong_ty.txt. Không đọc được file → coi là liên quan (không hạn chế gì)."""
    rx = _work_pattern(path)
    words = fold(text or "")
    # câu nêu mã tiêu chuẩn kỹ thuật (IEC 62497-1, EN 50126, TCVN, QCVN…) là việc kỹ thuật: tính là thuộc lĩnh vực
    return True if rx is None else bool(rx.search(words) or _STANDARD_CODE.search(words))


def formats_named(text: str) -> frozenset:
    """Mọi định dạng file được nêu trong câu (không xét có phải câu xin file không) – agent dùng để kiểm đã tạo đủ loại."""
    return frozenset(_FORMATS[m] for m in re.findall(rf"\b{_FILE_FORMAT}\b", fold(text or "")))


def needs_web(text: str) -> bool:
    """Câu có thể cần nguồn ngoài kho: văn bản pháp luật, mã tiêu chuẩn, giá – thị trường, công nghệ, nước ngoài, tin mới."""
    words = fold(text or "")
    return bool(needs_agent(text) or _STANDARD_CODE.search(words) or _OUTSIDE.search(words + " "))


def needs_agent(text: str) -> bool:
    """Câu cần vừa tra kho nội bộ vừa tra văn bản pháp luật bên ngoài: nhắc tới văn bản pháp luật (thông tư, nghị định,
    luật, QCVN…) hoặc đấu thầu KÈM ý so sánh / đối chiếu / kiểm tra hiệu lực / nhờ tư vấn, hỏi căn cứ, thủ tục; hoặc nói
    rõ tra trên mạng ("search web", "tìm trên google"). Lệnh /web buộc đi agent (gateway). Câu hỏi thường về thông tư đã
    có trong kho ("Thông tư 25 quy định gì?") vẫn đi luồng tra cứu một lượt – rẻ và đã đo."""
    words = fold(text or "")
    if _WEB.search(words):
        return True
    legal = _EXTERNAL_LAW.search(words) or _PROCUREMENT.search(words)
    return bool(legal and (_COMPARE.search(words) or _ADVISE.search(words)))
