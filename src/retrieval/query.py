"""
Hanoi Metro AI Agent - Rule-based Query Parser (bước 1 luồng truy vấn, không cần LLM).
Nhận diện số hiệu, mã, năm, loại văn bản, ý định liệt kê và mở rộng viết tắt bằng từ điển nội bộ.
"""

import re
from typing import List

from src.store.base import ParsedQuery
from src.text.abbrev import AbbreviationDictionary
from src.text.codes import extract_codes
from src.text.normalize import content_terms, fold

_LOAI_WORDS = {
    "quyet dinh": "QĐ", "cong van": "CV", "to trinh": "TTr", "thong bao": "TB", "bien ban": "BB",
    "ke hoach": "KH", "bao cao": "BC", "giay moi": "GM", "hop dong": "HĐ", "quy che": "QC",
}
_DOC_KINDS = r"(van ban|quyet dinh|cong van|to trinh|bien ban|thong bao|ke hoach|bao cao|hop dong|tai lieu|ho so|giay moi)"
# "danh sách" chỉ là câu liệt kê khi đi với loại văn bản: "đứng đầu danh sách dự thầu" là nội dung cần tìm
_RX_LISTING = re.compile(rf"\b(tat ca|liet ke|danh sach (cac |nhung )?{_DOC_KINDS}|toan bo|thong ke|bao nhieu {_DOC_KINDS})\b")
_RX_YEAR = re.compile(r"(?<![\d/.-])((?:19|20)\d{2})(?![\d/-])")
_RX_HUONG = re.compile(r"\b(?:cong van|van ban|cv|vb|thu)\s+(di|den|noi bo)\b")
_HUONG = {"di": "di", "den": "den", "noi bo": "noi_bo"}
_LISTING_WORDS = {"tất", "cả", "liệt", "kê", "danh", "sách", "toàn", "bộ", "năm", "thống"}
_LOAI_ALT = "|".join(_LOAI_WORDS)
# loại văn bản đứng ở vị trí đối tượng được hỏi: đầu câu (sau "tìm", "liệt kê", "các"…) hoặc ngay trước "nào"
_RX_ASKED_START = re.compile(rf"^(?:(?:hay\s+)?(?:tim|liet ke|cho toi xem|xem)\s+)?(?:cho toi\s+)?(?:cac\s+|nhung\s+)?({_LOAI_ALT})\b")
_RX_ASKED_WHICH = re.compile(rf"\b({_LOAI_ALT})\s+nao\b")


def asked_types(text: str) -> List[str]:
    """Loại văn bản người hỏi muốn tìm ("Báo cáo nào…", "Tìm quyết định về…") – không tính chữ loại văn bản trong
    phần chủ đề ("văn bản về góp ý dự thảo hợp đồng") hay trong tên đơn vị ("phòng Kế hoạch – Dự án")."""
    folded = fold(text).strip()
    words = [m.group(1) for m in (_RX_ASKED_START.match(folded),) if m] + _RX_ASKED_WHICH.findall(folded)
    return list(dict.fromkeys(_LOAI_WORDS[w] for w in words))


def parse_query(text: str, abbrev: AbbreviationDictionary) -> ParsedQuery:
    text = text.strip()
    codes = list(dict.fromkeys(extract_codes(text) + extract_codes(text.upper())))
    folded = fold(text)
    loai = [code for word, code in _LOAI_WORDS.items() if re.search(rf"\b{word}\b", folded)]
    without_codes = text
    for raw in re.findall(r"\S*\d\S*[/-]\S+", text):
        without_codes = without_codes.replace(raw, " ")
    years = [int(y) for y in _RX_YEAR.findall(without_codes)]
    return ParsedQuery(
        text=text,
        terms=content_terms(without_codes),
        codes=codes,
        expansions=abbrev.expand(text),
        loai_vb=loai,
        years=years,
        listing=bool(_RX_LISTING.search(folded)),
        huong_vb=list(dict.fromkeys(_HUONG[m] for m in _RX_HUONG.findall(folded))),
        loai_hoi=asked_types(text),
    )


def listing_keywords(q: ParsedQuery) -> str:
    """Từ khóa còn lại của câu hỏi liệt kê sau khi bỏ tên loại văn bản, năm và từ chỉ ý liệt kê."""
    drop = {w for word in _LOAI_WORDS for w in word.split()}
    if q.huong_vb:
        drop |= {"đến", "đi", "nội", "bộ", "văn", "bản"}
    kept: List[str] = [t for t in q.terms if fold(t) not in drop and t not in _LISTING_WORDS and not t.isdigit()]
    return " ".join(kept)
