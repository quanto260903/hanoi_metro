"""
Hanoi Metro AI Agent - Rule-based Query Parser (bước 1 luồng truy vấn, không cần LLM).
Nhận diện số hiệu, mã, năm, loại văn bản, ý định liệt kê và mở rộng viết tắt bằng từ điển nội bộ.
"""

import re
import unicodedata
from dataclasses import replace
from datetime import date
from typing import List, Optional, Sequence

from src.store.base import ParsedQuery
from src.text.abbrev import AbbreviationDictionary
from src.text.codes import extract_codes
from src.text.normalize import content_terms, fold
from src.text.period import find_periods

_LOAI_WORDS = {
    "quyet dinh": "QĐ", "cong van": "CV", "to trinh": "TTr", "thong bao": "TB", "bien ban": "BB",
    "ke hoach": "KH", "bao cao": "BC", "giay moi": "GM", "hop dong": "HĐ", "quy che": "QC",
    "nghi quyet": "NQ", "nghi dinh": "NĐ", "thong tu": "TT",
}
LOAI_NAMES = {"QĐ": "Quyết định", "CV": "Công văn", "TTr": "Tờ trình", "TB": "Thông báo", "BB": "Biên bản", "KH": "Kế hoạch",
              "BC": "Báo cáo", "GM": "Giấy mời", "HĐ": "Hợp đồng", "QC": "Quy chế", "NQ": "Nghị quyết", "NĐ": "Nghị định",
              "TT": "Thông tư", "QyĐ": "Quy định", "PA": "Phương án", "PL": "Phụ lục", "QTr": "Quy trình", "STAY": "Sổ tay",
              "TCh": "Tiêu chuẩn", "TLKT": "Tài liệu kỹ thuật"}
# Mã loại văn bản có thật. Số hiệu công văn không có mã loại ("19830/SXD-GT") nên cột loai_vb mang mã cơ quan (SXD, VP, STC…):
# mọi mã ngoài tập này được tính là công văn khi liệt kê.
KNOWN_TYPES = frozenset(_LOAI_WORDS.values()) | {
    "QyĐ", "HD", "PA", "TM", "PT", "CTr", "PC", "ĐA", "KL", "CĐ", "QT", "PL", "GGT", "GP", "CT", "TTLT", "L", "BTĐ", "TRĐT",
    "TLKT", "QTR", "QTr", "STAY", "TCh"}
_LOAI_ALT = "|".join(_LOAI_WORDS)
_DOC_KINDS = rf"(van ban|tai lieu|ho so|{_LOAI_ALT})"
_MANY = r"(?:(?:tat ca|toan bo|cac|nhung)\s+)*"
# Chỉ là câu liệt kê VĂN BẢN khi từ liệt kê đi với loại văn bản: "liệt kê các nhà ga", "thống kê sản lượng", "đứng đầu danh
# sách dự thầu" là nội dung cần tìm trong văn bản
_RX_LISTING = re.compile(rf"\b(?:(?:liet ke|danh sach|thong ke|bao nhieu)\s+{_MANY}|(?:tat ca|toan bo)\s+{_MANY}){_DOC_KINDS}\b")
_RX_SOFT_LISTING = re.compile(rf"^(?:tat ca\s+)?(?:cac|nhung)\s+{_DOC_KINDS}\b|\b(?:cac|nhung)\s+{_DOC_KINDS}\s+nao\b")
# hỏi NỘI DUNG của các văn bản, không phải danh sách
_RX_CONTENT_ASK = re.compile(r"\b(?:quy dinh (?:gi|nhung gi)|noi gi|neu gi|yeu cau gi|la gi|nhu the nao|ra sao|the nao|bao nhieu|bao lau|"
                             r"khi nao|vi sao|tai sao|so sanh|tom tat|tong hop|noi dung|khac nhau|ai (?:ky|la|phu trach|chiu))\b")
# "MobiFone đã gửi …", "công văn của VNPT gửi …": phần đứng trước chữ gửi là nơi gửi
_RX_SENT = re.compile(r"\b(?:da |duoc )?gui\b")
_RX_YEAR = re.compile(r"(?<![\d/.-])((?:19|20)\d{2})(?![\d/-])")
_RX_HUONG = re.compile(r"\b(?:cong van|van ban|cv|vb|thu)\s+(di|den|noi bo)\b")
_HUONG = {"di": "di", "den": "den", "noi bo": "noi_bo"}
# loại văn bản đứng ở vị trí đối tượng được hỏi: đầu câu (sau "tìm", "liệt kê", "các"…) hoặc ngay trước "nào"
_RX_ASKED_START = re.compile(rf"^(?:(?:hay\s+)?(?:tim|cho toi xem|xem)\s+)?(?:cho toi\s+)?(?:cac\s+|nhung\s+)?({_LOAI_ALT})\b")
_RX_ASKED_WHICH = re.compile(rf"\b({_LOAI_ALT})\s+nao\b")
_RX_ASKED_MORE = re.compile(rf"\s*(?:,|va|hoac)\s*{_MANY}({_LOAI_ALT})\b")
# phần câu hỏi nói về CÁCH liệt kê, không phải chủ đề văn bản
_RX_LISTING_FILLER = re.compile(
    r"^\s*(?:(?:hay|tat ca|toan bo|liet ke|danh sach|thong ke|cac|nhung|van ban|tai lieu|ho so)\b\s*)+|"
    r"\b(?:(?:hien )?(?:co )?(?:trong|o) (?:kho|he thong)(?: (?:du lieu|tai lieu|van ban))?|(?:kem )?(?:theo )?(?:so hieu|trich yeu)|"
    r"noi dung(?: chinh| tom tat| cu the)?|ngay (?:ban hanh|thang)|(?:da |duoc |moi )*(?:ban hanh|phat hanh)(?: trong| vao| tu| ngay)*|"
    r"cho toi(?: biet| xem)?|giup (?:toi|minh)|hien (?:co|nay)|tong (?:so|cong)|day du|gom nhung gi|la gi|co nhung gi|"
    r"lien quan(?: den| toi)?(?: viec)?|ve viec|hang (?:thang|quy|tuan)|"
    r"(?:da )?gui(?: (?:cho|den|toi|ve))?(?: cong ty(?! (?:co phan|cp|tnhh|dau tu)))?|cua cong ty|(?:trong )?nam \d{4}|hay|liet ke|thong ke)\b")


def asked_types(text: str) -> List[str]:
    """Loại văn bản người hỏi muốn tìm ("Báo cáo nào…", "Tìm quyết định về…", "Có bao nhiêu nghị quyết…") – không tính chữ
    loại văn bản trong phần chủ đề ("văn bản về góp ý dự thảo hợp đồng") hay trong tên đơn vị ("phòng Kế hoạch – Dự án")."""
    folded = fold(text).strip()
    words: List[str] = []
    for m in (_RX_ASKED_START.match(folded), _RX_LISTING.search(folded)):
        if m and m.group(1) in _LOAI_WORDS:
            words.append(m.group(1))
            pos = m.end()
            while (more := _RX_ASKED_MORE.match(folded, pos)):
                words.append(more.group(1))
                pos = more.end()
    words += _RX_ASKED_WHICH.findall(folded)
    return list(dict.fromkeys(_LOAI_WORDS[w] for w in words))


def parse_query(text: str, abbrev: AbbreviationDictionary, today: Optional[date] = None) -> ParsedQuery:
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
        listing_soft=bool(_RX_SOFT_LISTING.search(folded.strip())) and not _RX_CONTENT_ASK.search(folded),
        huong_vb=list(dict.fromkeys(_HUONG[m] for m in _RX_HUONG.findall(folded))),
        loai_hoi=asked_types(text),
        periods=find_periods(text, today),
    )


def listing_sender(q: ParsedQuery) -> str:
    """Nơi gửi nêu trong yêu cầu liệt kê: "công văn MobiFone gửi Công ty năm 2026" → "mobifone"; không nêu → rỗng."""
    text = unicodedata.normalize("NFC", q.text)
    m = _RX_SENT.search(fold(text))
    if m is None or len(fold(text)) != len(text):
        return ""
    words = listing_keywords(replace(q, text=text[:m.start()], periods=[p for p in q.periods if p.span[1] <= m.start()])).split()
    return "" if [fold(w) for w in words] in ([], ["cong", "ty"], ["chung", "ta"]) else " ".join(words)


def listing_keywords(q: ParsedQuery, drop: Sequence["re.Pattern"] = ()) -> str:
    """Chủ đề còn lại của yêu cầu liệt kê sau khi bỏ từ liệt kê, loại văn bản được hỏi, thời gian, hướng đi/đến và chữ chỉ
    cách trình bày ("kèm số hiệu và nội dung chính"). drop: mẫu (trên chữ bỏ dấu) cần bỏ thêm."""
    text = unicodedata.normalize("NFC", q.text)
    folded = fold(text)
    if len(folded) != len(text):              # ký tự lạ làm lệch vị trí: dùng bản bỏ dấu
        text = folded
    spans = [p.span for p in q.periods]
    for rx in (_RX_LISTING, _RX_LISTING_FILLER, _RX_HUONG, _RX_ASKED_START, _RX_ASKED_WHICH, _RX_SOFT_LISTING, *drop):
        spans += [m.span() for m in rx.finditer(folded)]
    for m in _RX_LISTING.finditer(folded):    # "quyết định và tờ trình": phần nối tiếp cũng là loại văn bản
        pos = m.end()
        while (more := _RX_ASKED_MORE.match(folded, pos)):
            spans.append(more.span())
            pos = more.end()
    chars = list(text)
    for a, b in spans:
        chars[a:b] = " " * (b - a)
    return " ".join(t for t in content_terms("".join(chars)) if t != "năm" and not re.fullmatch(r"(?:19|20)\d{2}", t))


def keyword_groups(keyword: str, q: ParsedQuery) -> List[List[str]]:
    """
    Từ khóa → các nhóm điều kiện (bỏ dấu); văn bản khớp khi MỖI nhóm có ít nhất một cách viết. Cụm có trong từ điển viết tắt đã
    duyệt thành một nhóm gồm mọi cách viết; cụm 4–6 chữ chấp nhận thêm dạng viết tắt bằng chữ cái đầu ("hội đồng thành viên" =
    "hđtv"), chỉ để so khớp, không đoán nghĩa từ lạ.
    """
    words = [fold(w) for w in keyword.split()]
    groups: List[List[str]] = []
    rest = " ".join(words)
    for e in sorted(q.expansions, key=lambda e: -len(e.matched)):
        name = fold(e.matched)
        if re.search(rf"\b{re.escape(name)}\b", rest):
            rest = re.sub(rf"\b{re.escape(name)}\b", " | ", rest)
            groups.append(list(dict.fromkeys([name, *(fold(a) for a in e.alternatives)])))
    for run in rest.split("|"):
        part = run.split()
        if 4 <= len(part) <= 6 and all(w.isalpha() for w in part):
            initials = "".join(w[0] for w in part)
            groups.append([" ".join(part), initials])
        else:
            groups += [[w] for w in part]
    return groups


def type_codes(asked: Sequence[str], present: Sequence[str]) -> List[str]:
    """Mã loại để lọc cột loai_vb; công văn gồm cả các mã cơ quan (xem KNOWN_TYPES)."""
    out = list(asked)
    if "CV" in out:
        out += [t for t in present if t and t not in KNOWN_TYPES]
    return list(dict.fromkeys(out))
