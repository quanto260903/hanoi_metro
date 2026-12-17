"""
Hanoi Metro AI Agent - Tìm kiếm web cho vòng lặp agent (src/agent/loop.py).

Máy tìm kiếm (WEB_SEARCH_PROVIDER):
- `searxng`: SearXNG tự cài trên máy chủ (WEB_SEARCH_URL, API JSON `/search?format=json`). Không có chỉ mục riêng, đi hỏi
  hộ Google/DuckDuckGo… nên hay bị CAPTCHA khi dùng nhiều.
- `tavily`, `exa`: dịch vụ tìm kiếm làm cho AI, có khóa API (TAVILY_API_KEY, EXA_API_KEY). Trả kèm đoạn trích liên quan
  tới câu tìm; có mức tìm "kỹ" (Tavily `advanced`, Exa `deep-lite`) đắt hơn. Trang không tải được bằng máy chủ của mình
  (chặn chương trình tự động, nội dung tải bằng JavaScript) thì nhờ dịch vụ trích nội dung (`extract`).
Trang web luôn tải bằng máy chủ của mình trước (`_PageFetcher`, có bộ nhớ đệm theo địa chỉ).

Câu tìm kiếm và địa chỉ trang là thứ DUY NHẤT rời mạng nội bộ ở bước này, nên đi qua ba lớp chặn:

1. `QueryGuard`: câu tìm kiếm ngắn (WEB_QUERY_MAX_WORDS), không chứa email, số điện thoại, doc_id, tên file, và mọi số hiệu
   trong câu phải do cơ quan nhà nước ban hành (WEB_PUBLIC_ISSUERS: -CP, -TTg, QH, -BGTVT, -BXD…). Số hiệu văn bản nội bộ
   ("916/CV-VT&QLPT", "45/TTr-HMC") bị từ chối: chỉ văn bản pháp luật công khai mới được tra ngoài.
2. Danh sách trang cho phép (WEB_ALLOWED_DOMAINS): kết quả tìm và trang được đọc phải thuộc các trang này, kể cả sau
   chuyển hướng. Để trống = mọi trang công khai trên Internet. Dù để trống, địa chỉ nội bộ (localhost, IP mạng riêng,
   tên máy không có dấu chấm như `qdrant`, `.local`) KHÔNG BAO GIỜ được đọc – kể cả khi tên miền công khai trỏ về IP nội
   bộ – để một trang lạ không lừa được agent đọc dịch vụ trong mạng công ty rồi gửi nội dung ra LLM bên ngoài.
3. `WebAuditLog`: ghi ai tra gì, lúc nào (câu tìm kiếm / địa chỉ, số kết quả, trạng thái) – đây là sổ kiểm soát dữ liệu
   ra ngoài. Câu hỏi gốc của người dùng KHÔNG được ghi.

Lỗi mạng / SearXNG tắt → `WebUnavailable`; công cụ trả lời bằng chữ để agent nói rõ "không tra được web", không làm hỏng
cả câu trả lời.
"""

import ipaddress
import json
import logging
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, List, Optional, Protocol, Sequence, Tuple
from urllib.parse import urljoin, urlparse

import httpx

logger = logging.getLogger("hanoi_metro.web")

class WebUnavailable(RuntimeError):
    """Không tra được web (SearXNG tắt, quá thời gian, trang lỗi)."""


class WebBlocked(WebUnavailable):
    """Máy tìm kiếm phía sau SearXNG tạm chặn máy chủ (CAPTCHA, quá nhiều yêu cầu): không có kết quả nào, KHÔNG phải
    là "không có văn bản". Không tìm cách vượt chặn – dừng tìm trong lượt này, chờ hết thời gian khóa."""


class QueryRejected(ValueError):
    """Câu tìm kiếm / địa chỉ không được phép gửi ra ngoài; thông điệp nói rõ lý do để agent sửa câu."""


@dataclass
class WebHit:
    title: str
    url: str
    snippet: str
    published: str = ""                                         # ngày đăng / cập nhật nếu máy tìm kiếm biết


@dataclass
class WebPage:
    url: str
    title: str
    text: str                                                   # trang HTML; PDF thì để trống, chữ nằm trong pages
    truncated: bool = False
    pages: List[str] = field(default_factory=list)              # PDF: chữ từng trang (trang scan gần như trống)
    scan_pages: List[int] = field(default_factory=list)         # PDF: chỉ số (từ 0) trang không có lớp chữ
    data: Optional[bytes] = field(default=None, repr=False)     # PDF: byte gốc, để đọc bản scan khi cần
    attachments: List[Tuple[str, str]] = field(default_factory=list)   # HTML: (tên, địa chỉ) tệp PDF đính kèm được phép
    links: List[Tuple[str, str]] = field(default_factory=list)         # HTML: (chữ, địa chỉ tuyệt đối) liên kết được phép
    via: str = ""                                               # "" = máy chủ mình tải; "tavily"/"exa" = nhờ dịch vụ trích

    @property
    def is_pdf(self) -> bool:
        return self.data is not None


class WebSearch(Protocol):
    """search(query, deep=True) = tìm kỹ (dịch vụ có hỗ trợ); SearXNG bỏ qua deep. extract(url) (tùy chọn) = nhờ dịch vụ
    trích nội dung trang mà máy chủ mình không tải được."""
    def search(self, query: str) -> List[WebHit]: ...

    def fetch(self, url: str) -> WebPage: ...


# ---------------------------------------------------------------- kiểm tra trước khi gửi ra ngoài
_RX_CODE = re.compile(r"[\w&.:]*\d[\w&.:]*/[\w&./:-]+")
_RX_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_RX_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)\d{8,10}(?!\d)")
_RX_DOC_ID = re.compile(r"\b[0-9a-fA-F]{32}\b")
_RX_FILE = re.compile(r"(?i)\.(?:pdf|docx?|xlsx?|md)\b")


def code_issuer(code: str) -> str:
    """'25/2023/TT-BGTVT' → 'BGTVT'; '06/2017/QH14' → 'QH'; '08:2018/BGTVT' → 'BGTVT'; '916/CV-VT&QLPT' → 'VT&QLPT'."""
    last = code.rstrip("/-.").rsplit("/", 1)[-1]
    issuer = last.rsplit("-", 1)[-1].upper()
    return re.sub(r"\d+$", "", issuer)


# phần sau dấu "/" của tiêu chuẩn / bản sửa đổi: EN 50128:2011/A2:2020, IEEE 1474.1-2004/Cor 1, TCVN 9206:2012/ISO
_RX_STD_SUFFIX = re.compile(r"(?i)^(?:a\d|amd|cor|iso|iec|en|ieee|astm|din|bs)\b")


def _looks_like_doc_number(code: str) -> bool:
    """Chỉ coi là SỐ HIỆU VĂN BẢN (có nơi ban hành) khi phần sau dấu "/" có cụm chữ ≥ 2 ký tự kiểu mã cơ quan
    (1135/CV-ĐSHN, 12/2025/HĐ-ĐSHN). Phân số, giờ, điện áp, ngày (110/22 kV, 24/7, 1/3, 6h30/9h00, 3/2026) và bản sửa đổi
    tiêu chuẩn là chữ kỹ thuật bình thường: không chặn."""
    tail = code.split("/", 1)[1] if "/" in code else ""
    parts = [p for p in re.split(r"/", tail) if p]
    if not any(re.search(r"[^\W\d_]{2,}", p) for p in parts):
        return False
    return not any(_RX_STD_SUFFIX.match(p) for p in parts)


class QueryGuard:
    def __init__(self, public_issuers: Sequence[str], max_words: int = 20):
        self.public = {i.strip().upper() for i in public_issuers if i.strip()}
        self.max_words = max_words

    def check(self, query: str, max_words: Optional[int] = None) -> str:
        """Trả câu tìm kiếm đã chuẩn hóa; vi phạm → QueryRejected (lý do bằng lời để agent viết lại câu). max_words: giới
        hạn riêng (mục đích đọc gửi cho dịch vụ chọn đoạn được dài hơn câu tìm)."""
        q = " ".join((query or "").split())
        limit = max_words or self.max_words
        if not q:
            raise QueryRejected("Câu tìm kiếm trống.")
        if len(q.split()) > limit:
            raise QueryRejected(f"Câu tìm kiếm dài quá {limit} từ; viết ngắn lại, chỉ giữ thuật ngữ chính.")
        if _RX_EMAIL.search(q) or _RX_PHONE.search(q):
            raise QueryRejected("Câu tìm kiếm có email hoặc số điện thoại; không được gửi thông tin cá nhân ra ngoài.")
        if _RX_DOC_ID.search(q) or _RX_FILE.search(q):
            raise QueryRejected("Câu tìm kiếm có mã hoặc tên file nội bộ; không được gửi ra ngoài.")
        for code in _RX_CODE.findall(q):
            if not _looks_like_doc_number(code):
                continue
            issuer = code_issuer(code)
            if issuer not in self.public:
                raise QueryRejected(f"Số hiệu '{code}' không phải văn bản của cơ quan nhà nước (nơi ban hành '{issuer}'); "
                                    "số hiệu văn bản nội bộ không được tra trên web.")
        return q


def _host_in(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def domain_rank(url: str, domains: Sequence[str]) -> int:
    """Vị trí trang đầu tiên trong danh sách khớp với địa chỉ (danh sách xếp theo ưu tiên); không khớp → cuối."""
    host = (urlparse(url).hostname or "").lower()
    return next((i for i, d in enumerate(domains) if _host_in(host, d)), len(domains))


def on_domains(url: str, domains: Sequence[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(_host_in(host, d) for d in domains)


def site_domains(domains: Sequence[str]) -> List[str]:
    """Tên miền cho bộ lọc site: – bỏ tên miền con đã có tên miền cha trong danh sách (vanban.chinhphu.vn ⊂ chinhphu.vn)."""
    return [d for d in domains if not any(o != d and _host_in(d, o) for o in domains)]


_INTERNAL_SUFFIXES = (".local", ".internal", ".lan", ".home", ".localdomain", ".intranet", ".corp")


def _private_ip(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return a.is_private or a.is_loopback or a.is_link_local or a.is_reserved or a.is_multicast or a.is_unspecified


def internal_host(host: str) -> bool:
    """Địa chỉ trong mạng nội bộ / trên chính máy chủ: không bao giờ được đọc bằng công cụ web."""
    host = (host or "").lower().rstrip(".")
    if not host or host == "localhost" or host.endswith(_INTERNAL_SUFFIXES):
        return True
    if _private_ip(host.strip("[]")):
        return True
    try:                                   # IP viết dạng số khác (2130706433, 0x7f.1) cũng là IP
        ipaddress.ip_address(host.strip("[]"))
        return False
    except ValueError:
        pass
    return "." not in host                 # tên máy trong mạng docker / nội bộ: qdrant, ollama, mongodb…


def resolves_internal(host: str) -> bool:
    """Tên miền công khai nhưng trỏ về IP nội bộ (DNS rebinding) → chặn. Không phân giải được thì để lớp tải trang báo lỗi."""
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, OSError):
        return False
    return any(_private_ip(str(info[4][0]).split("%")[0]) for info in infos)


def host_allowed(url: str, domains: Sequence[str]) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if internal_host(host):
        return False
    if not domains:
        return bool(host)
    return any(_host_in(host, d) for d in domains)


# ---------------------------------------------------------------- HTML → chữ
class _TextParser(HTMLParser):
    # không bỏ <form>: trang ASP.NET (vanban.chinhphu.vn, thuvienphapluat.vn) bọc cả nội dung trong một <form>
    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "svg", "iframe", "select", "button"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "article"}
    # khối có thể là nội dung chính; theo dõi đóng/mở để biết chữ nằm trong khối nào
    CONTAINER = {"div", "section", "article", "main", "td"}
    MAIN_HINT = re.compile(r"(?i)content|noi[-_]?dung|toan[-_]?van|vbpq|fulltext|detail|chi[-_]?tiet")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.main: List[str] = []            # chữ nằm trong <main>/<article>/khối có id, class gợi ý nội dung
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._stack: List[tuple] = []         # (thẻ, là khối nội dung chính)
        self._in_main = 0
        self.links: List[Tuple[str, str]] = []   # (href, chữ của liên kết)
        self._href: Optional[str] = None
        self._link_text: List[str] = []

    def _emit(self, text: str) -> None:
        self.parts.append(text)
        if self._in_main:
            self.main.append(text)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href") or None
            self._link_text = []
        if tag in self.SKIP:
            self._skip += 1
            return
        if tag == "title":
            self._in_title = True
            return
        if tag in self.CONTAINER:
            hint = " ".join(v or "" for k, v in attrs if k in ("id", "class"))
            is_main = tag in ("main", "article") or bool(self.MAIN_HINT.search(hint))
            self._stack.append((tag, is_main))
            self._in_main += is_main
        if tag in self.BLOCK:
            self._emit("\n")

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join("".join(self._link_text).split())))
            self._href = None
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if tag == "title":
            self._in_title = False
            return
        if tag in self.CONTAINER and any(t == tag for t, _ in self._stack):
            while self._stack:                # HTML thực tế hay thiếu thẻ đóng: đóng tới thẻ cùng tên gần nhất
                t, is_main = self._stack.pop()
                self._in_main -= is_main
                if t == tag:
                    break
        if tag in self.BLOCK:
            self._emit("\n")

    def handle_data(self, data):
        if self._href is not None:
            self._link_text.append(data)
        if self._in_title:
            self.title += data
        elif not self._skip:
            self._emit(data)


MAIN_MIN_CHARS = 300


def _clean(parts: Sequence[str]) -> str:
    lines = (" ".join(line.split()) for line in "".join(parts).splitlines())
    return "\n".join(line for line in lines if line)


def _parse(html: str) -> _TextParser:
    p = _TextParser()
    p.feed(html)
    return p


def _text_of(p: _TextParser) -> Tuple[str, str]:
    main = _clean(p.main)
    return " ".join(p.title.split()), main if len(main) >= MAIN_MIN_CHARS else _clean(p.parts)


def html_text(html: str) -> Tuple[str, str]:
    """(tiêu đề, chữ). Có khối nội dung chính đủ dài thì chỉ lấy khối đó: trang cổng thông tin để menu, thời tiết, tin
    liên quan trước phần toàn văn, cắt theo WEB_FETCH_MAX_CHARS thì mất hết phần cần đọc."""
    return _text_of(_parse(html))


_RX_PDF = re.compile(r"(?i)\.pdf(?:$|[?#])")
MAX_ATTACHMENTS = 5


def pdf_attachments(links: Sequence[Tuple[str, str]], base_url: str, domains: Sequence[str]) -> List[Tuple[str, str]]:
    """Tệp PDF đính kèm trên trang (toàn văn luật, thông tư thường nằm ở đây): chỉ địa chỉ thuộc trang được phép."""
    out, seen = [], set()
    for href, label in links:
        url = urljoin(base_url, href.strip())
        if url in seen or not (_RX_PDF.search(url) or _RX_PDF.search(label + "#")) or not host_allowed(url, domains):
            continue
        seen.add(url)
        out.append((label or urlparse(url).path.rsplit("/", 1)[-1], url))
        if len(out) >= MAX_ATTACHMENTS:
            break
    return out


MAX_LINKS = 150


def page_links(links: Sequence[Tuple[str, str]], base_url: str, domains: Sequence[str]) -> List[Tuple[str, str]]:
    """Liên kết trên trang (chữ, địa chỉ tuyệt đối): agent được đọc tiếp các trang này (không tự ghép địa chỉ)."""
    out, seen = [], {base_url.split("#")[0]}
    for href, label in links:
        href = (href or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        url = urljoin(base_url, href).split("#")[0]
        if url in seen or not host_allowed(url, domains):
            continue
        seen.add(url)
        out.append((" ".join(label.split())[:120], url))
        if len(out) >= MAX_LINKS:
            break
    return out


def pdf_pages(data: bytes) -> List[str]:
    import fitz
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            return [page.get_text() for page in doc]
    except Exception as e:                      # file hỏng / không phải PDF
        raise WebUnavailable(f"Không đọc được file PDF: {type(e).__name__}") from e


# ---------------------------------------------------------------- tải trang bằng máy chủ của mình
USER_AGENT = "Mozilla/5.0 (compatible; HanoiMetroAssistant/1.0; +https://hanoimetro.net.vn)"


class _PageFetcher:
    """Tải trang HTML / PDF, kiểm tra trang được phép ở MỌI bước chuyển hướng, nhớ trang đã tải theo địa chỉ (cache_seconds)
    để câu hỏi sau / người khác đọc lại cùng trang không phải tải lại."""

    def _setup_fetch(self, allowed_domains: Sequence[str], timeout: float, max_chars: int, max_bytes: int,
                     max_pdf_bytes: int, client: Optional[httpx.Client], cache_seconds: float,
                     clock: Callable[[], float], check_dns: bool) -> None:
        self.domains = [d.strip().lower() for d in allowed_domains if d.strip()]
        self.max_chars = max_chars
        self.max_bytes = max_bytes
        self.max_pdf_bytes = max_pdf_bytes
        # dịch vụ API (Tavily / Exa) gọi bằng thời gian chờ riêng (_post); tải trang thì chờ ngắn: trang chậm chuyển ngay
        # sang nhờ dịch vụ trích thay vì bắt người hỏi đợi
        self.page_timeout = httpx.Timeout(min(timeout, 8.0), connect=5.0)
        self.page_deadline = 10.0                    # tổng thời gian tối đa tải một trang / tệp từ máy chủ gốc
        self.http = client or httpx.Client(timeout=timeout, headers={"User-Agent": USER_AGENT})
        self.cache_seconds = cache_seconds
        self._clock = clock
        self.check_dns = check_dns
        self._pages: dict = {}
        self._pages_lock = threading.Lock()

    def _allowed(self, url: str) -> bool:
        if not host_allowed(url, self.domains):
            return False
        return not (self.check_dns and resolves_internal((urlparse(url).hostname or "").lower()))

    def fetch(self, url: str) -> WebPage:
        with self._pages_lock:
            cached = self._pages.get(url)
        if cached and self._clock() - cached[0] < self.cache_seconds:
            return cached[1]
        page = self._download(url)
        with self._pages_lock:
            if len(self._pages) >= 64:
                self._pages.clear()
            self._pages[url] = (self._clock(), page)
        return page

    def _get(self, url: str, deadline: float) -> httpx.Response:
        """Tải có hạn TỔNG thời gian (page_deadline): máy chủ trả dữ liệu nhỏ giọt (PDF lớn, trang chậm) không giữ cả câu
        hỏi hàng chục giây – quá hạn thì báo lỗi để công cụ chuyển sang bản dịch vụ tìm kiếm đã lưu."""
        limit = max(self.max_pdf_bytes, self.max_bytes) + 1
        with self.http.stream("GET", url, follow_redirects=False, timeout=self.page_timeout) as r:
            buf = bytearray()
            for chunk in r.iter_bytes():
                buf += chunk
                if time.monotonic() > deadline:
                    raise WebUnavailable(f"Trang tải quá chậm (quá {self.page_deadline:.0f} s).")
                if len(buf) >= limit:
                    break
            return httpx.Response(r.status_code, headers=r.headers, content=bytes(buf), request=r.request)

    def _download(self, url: str) -> WebPage:
        if not self._allowed(url):
            raise QueryRejected("Địa chỉ này không thuộc danh sách trang được phép đọc.")
        current = url
        deadline = time.monotonic() + self.page_deadline
        try:
            for _ in range(5):                       # tự theo chuyển hướng để kiểm tra từng bước còn trong danh sách cho phép
                r = self._get(current, deadline)
                if r.is_redirect:
                    current = urljoin(current, r.headers.get("location", ""))
                    if not self._allowed(current):
                        raise QueryRejected("Trang chuyển hướng sang địa chỉ ngoài danh sách được phép.")
                    continue
                r.raise_for_status()
                break
            else:
                raise WebUnavailable("Trang chuyển hướng quá nhiều lần.")
        except httpx.HTTPStatusError as e:
            raise WebUnavailable(f"Trang trả lỗi HTTP {e.response.status_code}") from e
        except httpx.HTTPError as e:
            raise WebUnavailable(f"Không đọc được trang: {type(e).__name__}") from e
        kind = r.headers.get("content-type", "").lower()
        if "pdf" in kind or ("octet-stream" in kind and _RX_PDF.search(current)):
            if len(r.content) > self.max_pdf_bytes:
                raise WebUnavailable(f"File PDF lớn hơn {self.max_pdf_bytes // 1_000_000} MB.")
            from src.files.scan import scan_pages
            pages = pdf_pages(r.content)
            name = urlparse(current).path.rsplit("/", 1)[-1]
            return WebPage(current, name, "", pages=pages, scan_pages=scan_pages(pages), data=r.content)
        if "html" not in kind and "text/plain" not in kind:
            raise WebUnavailable(f"Chưa hỗ trợ đọc loại nội dung '{kind.split(';')[0] or 'không rõ'}' (chỉ đọc HTML, PDF).")
        raw = r.text[: self.max_bytes]
        if "html" not in kind:
            return WebPage(current, "", raw[: self.max_chars], len(raw) > self.max_chars)
        parsed = _parse(raw)
        title, text = _text_of(parsed)
        return WebPage(current, title, text[: self.max_chars], len(text) > self.max_chars,
                       attachments=pdf_attachments(parsed.links, current, self.domains),
                       links=page_links([(h, t) for h, t in parsed.links], current, self.domains))


def _hits_from(items: Sequence[Tuple[str, str, str, str]], domains: Sequence[str], limit: int,
               snippet_chars: int) -> List[WebHit]:
    hits: List[WebHit] = []
    seen = set()
    for title, url, snippet, published in items:
        if not url or url in seen or not host_allowed(url, domains):
            continue
        seen.add(url)
        hits.append(WebHit(" ".join(str(title or "").split()) or url, url,
                           " ".join(str(snippet or "").split())[:snippet_chars], str(published or "")[:40]))
    if domains:                                  # nguồn chính thức lên trước; cùng mức giữ thứ tự liên quan (sort ổn định)
        hits.sort(key=lambda h: domain_rank(h.url, domains))
    return hits[:limit]


class _ApiSearch(_PageFetcher):
    """Phần chung của dịch vụ tìm kiếm có khóa API: nhớ kết quả câu tìm trùng, lỗi khóa / hết hạn mức → thông báo rõ."""
    name = ""
    parallel = True          # chịu được nhiều câu tìm cùng lúc (SearXNG thì không: máy tìm phía sau chặn CAPTCHA)

    def _setup_api(self, api_key: str, max_results: int, deep_results: int, snippet_chars: int) -> None:
        if not api_key:
            raise ValueError(f"Chưa đặt khóa API cho {self.name}.")
        self.api_key = api_key
        self.max_results = max_results
        self.deep_results = max(deep_results, max_results)
        self.snippet_chars = snippet_chars
        self._cache: dict = {}
        self._cache_lock = threading.Lock()

    def search(self, query: str, deep: bool = False) -> List[WebHit]:
        key = (" ".join(query.lower().split()), deep)
        with self._cache_lock:
            cached = self._cache.get(key)
        if cached and self._clock() - cached[0] < self.cache_seconds:
            return list(cached[1])
        hits = _hits_from(self._results(query, deep), self.domains,
                          self.deep_results if deep else self.max_results, self.snippet_chars)
        if hits:
            with self._cache_lock:
                if len(self._cache) >= 500:
                    self._cache.clear()
                self._cache[key] = (self._clock(), hits)
        return hits

    def _post(self, path: str, body: dict, headers: dict, timeout: Optional[float] = None) -> dict:
        try:
            r = self.http.post(f"{self.api_base}{path}", json=body, headers=headers,
                               **({"timeout": timeout} if timeout else {}))
        except httpx.HTTPError as e:
            raise WebUnavailable(f"{self.name} không phản hồi: {type(e).__name__}") from e
        if r.status_code in (401, 403):
            raise WebUnavailable(f"{self.name} từ chối khóa API (HTTP {r.status_code}).")
        if r.status_code in (402, 429, 432, 433):
            raise WebBlocked(f"{self.name} báo hết hạn mức hoặc gọi quá nhanh (HTTP {r.status_code}).")
        if r.status_code >= 400:
            raise WebUnavailable(f"{self.name} lỗi HTTP {r.status_code}.")
        try:
            return r.json()
        except ValueError as e:
            raise WebUnavailable(f"{self.name} trả dữ liệu không đọc được.") from e

    def _results(self, query: str, deep: bool) -> List[Tuple[str, str, str, str]]:
        raise NotImplementedError

    def extract(self, url: str) -> WebPage:
        raise NotImplementedError


class TavilyClient(_ApiSearch):
    """Tavily (https://docs.tavily.com): /search `basic` 1 credit, `advanced` 2 credit; /extract 1 credit mỗi 5 trang."""
    name = "Tavily"
    api_base = "https://api.tavily.com"

    def __init__(self, api_key: str, allowed_domains: Sequence[str] = (), max_results: int = 6, deep_results: int = 8,
                 timeout: float = 20.0, max_chars: int = 400_000, max_bytes: int = 3_000_000,
                 max_pdf_bytes: int = 20_000_000, client: Optional[httpx.Client] = None,
                 cache_seconds: float = 6 * 3600, clock: Callable[[], float] = time.monotonic, check_dns: bool = True,
                 snippet_chars: int = 700):
        self._setup_fetch(allowed_domains, timeout, max_chars, max_bytes, max_pdf_bytes, client, cache_seconds, clock,
                          check_dns)
        self._setup_api(api_key, max_results, deep_results, snippet_chars)

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _results(self, query: str, deep: bool) -> List[Tuple[str, str, str, str]]:
        body = {"query": query, "search_depth": "advanced" if deep else "basic", "chunks_per_source": 3,
                "max_results": min(20, (self.deep_results if deep else self.max_results) + 2),
                "include_published_date": True}
        if self.domains:
            body["include_domains"] = site_domains(self.domains)
        data = self._post("/search", body, self._headers)
        return [(i.get("title"), str(i.get("url") or ""), i.get("content"), i.get("published_date"))
                for i in data.get("results") or [] if isinstance(i, dict)]

    def extract(self, url: str) -> WebPage:
        if not self._allowed(url):
            raise QueryRejected("Địa chỉ này không thuộc danh sách trang được phép đọc.")
        data = self._post("/extract", {"urls": [url], "format": "text", "extract_depth": "advanced"}, self._headers,
                          timeout=25.0)
        for item in data.get("results") or []:
            text = str(item.get("raw_content") or "").strip()
            if text:
                return WebPage(str(item.get("url") or url), "", text[: self.max_chars], len(text) > self.max_chars,
                               via="tavily")
        fails = data.get("failed_results") or []
        reason = str(fails[0].get("error") or "") if fails and isinstance(fails[0], dict) else ""
        raise WebUnavailable(f"Tavily không trích được nội dung trang{': ' + reason[:120] if reason else ''}.")


class ExaClient(_ApiSearch):
    """Exa (https://exa.ai/docs): /search `auto` $7/1.000 lượt, `deep-lite` $12/1.000; /contents $1/1.000 trang."""
    name = "Exa"
    api_base = "https://api.exa.ai"

    def __init__(self, api_key: str, allowed_domains: Sequence[str] = (), max_results: int = 6, deep_results: int = 8,
                 timeout: float = 30.0, max_chars: int = 400_000, max_bytes: int = 3_000_000,
                 max_pdf_bytes: int = 20_000_000, client: Optional[httpx.Client] = None,
                 cache_seconds: float = 6 * 3600, clock: Callable[[], float] = time.monotonic, check_dns: bool = True,
                 snippet_chars: int = 700):
        self._setup_fetch(allowed_domains, timeout, max_chars, max_bytes, max_pdf_bytes, client, cache_seconds, clock,
                          check_dns)
        self._setup_api(api_key, max_results, deep_results, snippet_chars)

    @property
    def _headers(self) -> dict:
        return {"x-api-key": self.api_key}

    def _results(self, query: str, deep: bool) -> List[Tuple[str, str, str, str]]:
        body = {"query": query, "type": "deep-lite" if deep else "auto",
                "numResults": self.deep_results if deep else self.max_results,
                "contents": {"highlights": {"maxCharacters": self.snippet_chars}}}
        if self.domains:
            body["includeDomains"] = site_domains(self.domains)
        data = self._post("/search", body, self._headers, timeout=60.0 if deep else None)
        out = []
        for i in data.get("results") or []:
            if not isinstance(i, dict):
                continue
            snippet = " … ".join(str(h) for h in i.get("highlights") or []) or str(i.get("text") or "")
            out.append((i.get("title"), str(i.get("url") or ""), snippet, str(i.get("publishedDate") or "")[:10]))
        return out

    def highlights(self, url: str, query: str, max_chars: int = 7000) -> WebPage:
        """Đoạn NGUYÊN VĂN liên quan tới `query` trong trang, do Exa chọn từ bản trang họ đã lưu (không tải trang gốc):
        < 1 s, $1/1.000 trang. Có thể sót đoạn ở xa (bảng số, định nghĩa) – khi đó đọc đầy đủ (fetch + con đọc)."""
        if not self._allowed(url):
            raise QueryRejected("Địa chỉ này không thuộc danh sách trang được phép đọc.")
        key = (url, " ".join(query.split()), max_chars)
        with self._cache_lock:
            cached = self._cache.get(("hl",) + key)
        if cached and self._clock() - cached[0] < self.cache_seconds:
            return cached[1]
        data = self._post("/contents", {"urls": [url], "highlights": {"query": query, "maxCharacters": max_chars}},
                          self._headers, timeout=20.0)
        for item in data.get("results") or []:
            parts = [" ".join(str(h).split()) for h in item.get("highlights") or [] if str(h).strip()]
            text = "\n…\n".join(parts)
            if text:
                page = WebPage(str(item.get("url") or url), str(item.get("title") or ""), text, False, via="exa-doan")
                with self._cache_lock:
                    self._cache[("hl",) + key] = (self._clock(), page)
                return page
        raise WebUnavailable("Exa không có đoạn liên quan cho trang này.")

    def extract(self, url: str) -> WebPage:
        if not self._allowed(url):
            raise QueryRejected("Địa chỉ này không thuộc danh sách trang được phép đọc.")
        data = self._post("/contents", {"urls": [url], "text": {"maxCharacters": self.max_chars}}, self._headers,
                          timeout=25.0)
        for item in data.get("results") or []:
            text = str(item.get("text") or "").strip()
            if text:
                return WebPage(str(item.get("url") or url), str(item.get("title") or ""), text[: self.max_chars],
                               len(text) >= self.max_chars, via="exa")
        raise WebUnavailable("Exa không trích được nội dung trang.")


# ---------------------------------------------------------------- SearXNG
class SearxngClient(_PageFetcher):
    def __init__(self, base_url: str, allowed_domains: Sequence[str], max_results: int = 5, timeout: float = 10.0,
                 max_chars: int = 400_000, max_bytes: int = 3_000_000, max_pdf_bytes: int = 20_000_000,
                 client: Optional[httpx.Client] = None, min_interval: float = 1.5, cache_seconds: float = 6 * 3600,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 check_dns: bool = False):
        self.base_url = base_url.rstrip("/")
        self.max_results = max_results
        self._setup_fetch(allowed_domains, timeout, max_chars, max_bytes, max_pdf_bytes, client, cache_seconds, clock,
                          check_dns)
        # máy tìm kiếm phía sau SearXNG chặn khi nhận nhiều yêu cầu dồn dập (agent gọi 4 câu tìm cùng lúc, nhiều người hỏi
        # lại cùng câu): giãn cách các lần gửi và dùng lại kết quả câu tìm trùng thay vì gửi lại
        self.min_interval = min_interval
        self._sleep = sleep
        self._lock = threading.Lock()
        self._last = float("-inf")
        self._cache: dict = {}

    def search(self, query: str, deep: bool = False) -> List[WebHit]:
        key = " ".join(query.lower().split())
        cached = self._cache.get(key)
        if cached and self._clock() - cached[0] < self.cache_seconds:
            return list(cached[1])
        data = self._query(query)
        hits = self._hits(data)
        if not hits and data.get("unresponsive_engines"):
            reasons = sorted({str(e[1]) if isinstance(e, (list, tuple)) and len(e) > 1 else str(e)
                              for e in data["unresponsive_engines"]})
            raise WebBlocked("máy tìm kiếm tạm chặn: " + "; ".join(reasons)[:200])
        if hits:                                   # không nhớ kết quả rỗng: lần sau có thể đã hết bị chặn
            if len(self._cache) >= 500:
                self._cache.clear()
            self._cache[key] = (self._clock(), hits)
        return hits

    def _query(self, query: str) -> dict:
        # SearXNG lọc theo trang bằng cú pháp site: của từng máy tìm; vẫn lọc lại kết quả vì không phải máy nào cũng hiểu
        sites = " OR ".join(f"site:{d}" for d in site_domains(self.domains)[:8])
        q = f"{query} ({sites})" if sites else query
        with self._lock:                            # tuần tự + giãn cách, kể cả khi LLM gọi nhiều câu tìm một lượt
            wait = self._last + self.min_interval - self._clock()
            if wait > 0:
                self._sleep(wait)
            try:
                r = self.http.get(f"{self.base_url}/search", params={"q": q, "format": "json", "language": "vi"})
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, ValueError) as e:
                raise WebUnavailable(f"SearXNG lỗi: {type(e).__name__}") from e
            finally:
                self._last = self._clock()

    def _hits(self, data: dict) -> List[WebHit]:
        items = [(i.get("title"), str(i.get("url") or ""), i.get("content"), i.get("publishedDate"))
                 for i in data.get("results") or [] if isinstance(i, dict)]
        return _hits_from(items, self.domains, self.max_results, 400)


# ---------------------------------------------------------------- sổ kiểm soát dữ liệu ra ngoài
class WebAuditLog:
    def __init__(self, path: Optional[Path], clock: Callable[[], float] = time.time):
        self.path = path
        self.clock = clock
        self._lock = threading.Lock()

    def write(self, user: str, kind: str, target: str, status: str, results: int = 0) -> None:
        if self.path is None:
            return
        row = {"thoi_gian": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.clock())), "nguoi": user or "-",
               "loai": kind, "noi_dung": target, "trang_thai": status, "so_ket_qua": results}
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as e:
            logger.error(f"Không ghi được sổ tra cứu web {self.path}: {e}")
