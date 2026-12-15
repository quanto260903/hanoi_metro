"""
Hanoi Metro AI Agent - Tìm kiếm web cho vòng lặp agent (src/agent/loop.py).

Máy tìm kiếm: SearXNG tự cài trên máy chủ (WEB_SEARCH_URL, API JSON `/search?format=json`). Câu tìm kiếm và địa chỉ trang
là thứ DUY NHẤT rời mạng nội bộ ở bước này, nên đi qua ba lớp chặn:

1. `QueryGuard`: câu tìm kiếm ngắn (WEB_QUERY_MAX_WORDS), không chứa email, số điện thoại, doc_id, tên file, và mọi số hiệu
   trong câu phải do cơ quan nhà nước ban hành (WEB_PUBLIC_ISSUERS: -CP, -TTg, QH, -BGTVT, -BXD…). Số hiệu văn bản nội bộ
   ("916/CV-VT&QLPT", "45/TTr-HMC") bị từ chối: chỉ văn bản pháp luật công khai mới được tra ngoài.
2. Danh sách trang cho phép (WEB_ALLOWED_DOMAINS): kết quả tìm và trang được đọc phải thuộc các trang này, kể cả sau
   chuyển hướng. Để trống = mọi trang (không khuyến nghị cho văn bản pháp luật).
3. `WebAuditLog`: ghi ai tra gì, lúc nào (câu tìm kiếm / địa chỉ, số kết quả, trạng thái) – đây là sổ kiểm soát dữ liệu
   ra ngoài. Câu hỏi gốc của người dùng KHÔNG được ghi.

Lỗi mạng / SearXNG tắt → `WebUnavailable`; công cụ trả lời bằng chữ để agent nói rõ "không tra được web", không làm hỏng
cả câu trả lời.
"""

import json
import logging
import re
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

    @property
    def is_pdf(self) -> bool:
        return self.data is not None


class WebSearch(Protocol):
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


class QueryGuard:
    def __init__(self, public_issuers: Sequence[str], max_words: int = 20):
        self.public = {i.strip().upper() for i in public_issuers if i.strip()}
        self.max_words = max_words

    def check(self, query: str) -> str:
        """Trả câu tìm kiếm đã chuẩn hóa; vi phạm → QueryRejected (lý do bằng lời để agent viết lại câu)."""
        q = " ".join((query or "").split())
        if not q:
            raise QueryRejected("Câu tìm kiếm trống.")
        if len(q.split()) > self.max_words:
            raise QueryRejected(f"Câu tìm kiếm dài quá {self.max_words} từ; chỉ ghi tên / số hiệu văn bản pháp luật cần tra.")
        if _RX_EMAIL.search(q) or _RX_PHONE.search(q):
            raise QueryRejected("Câu tìm kiếm có email hoặc số điện thoại; không được gửi thông tin cá nhân ra ngoài.")
        if _RX_DOC_ID.search(q) or _RX_FILE.search(q):
            raise QueryRejected("Câu tìm kiếm có mã hoặc tên file nội bộ; không được gửi ra ngoài.")
        for code in _RX_CODE.findall(q):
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


def host_allowed(url: str, domains: Sequence[str]) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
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


def pdf_pages(data: bytes) -> List[str]:
    import fitz
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            return [page.get_text() for page in doc]
    except Exception as e:                      # file hỏng / không phải PDF
        raise WebUnavailable(f"Không đọc được file PDF: {type(e).__name__}") from e


# ---------------------------------------------------------------- SearXNG
class SearxngClient:
    def __init__(self, base_url: str, allowed_domains: Sequence[str], max_results: int = 5, timeout: float = 10.0,
                 max_chars: int = 400_000, max_bytes: int = 3_000_000, max_pdf_bytes: int = 20_000_000,
                 client: Optional[httpx.Client] = None, min_interval: float = 1.5, cache_seconds: float = 6 * 3600,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.base_url = base_url.rstrip("/")
        self.domains = [d.strip().lower() for d in allowed_domains if d.strip()]
        self.max_results = max_results
        self.max_chars = max_chars
        self.max_bytes = max_bytes
        self.max_pdf_bytes = max_pdf_bytes
        self.http = client or httpx.Client(timeout=timeout, headers={"User-Agent": "hanoi-metro-agent"})
        # máy tìm kiếm phía sau SearXNG chặn khi nhận nhiều yêu cầu dồn dập (agent gọi 4 câu tìm cùng lúc, nhiều người hỏi
        # lại cùng câu): giãn cách các lần gửi và dùng lại kết quả câu tìm trùng thay vì gửi lại
        self.min_interval = min_interval
        self.cache_seconds = cache_seconds
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._last = float("-inf")
        self._cache: dict = {}

    def search(self, query: str) -> List[WebHit]:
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
        hits: List[WebHit] = []
        seen = set()
        for item in data.get("results") or []:
            url = str(item.get("url") or "")
            if not url or url in seen or not host_allowed(url, self.domains):
                continue
            seen.add(url)
            hits.append(WebHit(" ".join(str(item.get("title") or "").split()), url,
                               " ".join(str(item.get("content") or "").split())[:400]))
        # nguồn chính thức lên trước; cùng mức ưu tiên giữ thứ tự liên quan của máy tìm (sort ổn định)
        hits.sort(key=lambda h: domain_rank(h.url, self.domains))
        return hits[: self.max_results]

    def fetch(self, url: str) -> WebPage:
        if not host_allowed(url, self.domains):
            raise QueryRejected("Địa chỉ này không thuộc danh sách trang được phép đọc.")
        current = url
        try:
            for _ in range(4):                       # tự theo chuyển hướng để kiểm tra từng bước còn trong danh sách cho phép
                r = self.http.get(current, follow_redirects=False)
                if r.is_redirect:
                    current = urljoin(current, r.headers.get("location", ""))
                    if not host_allowed(current, self.domains):
                        raise QueryRejected("Trang chuyển hướng sang địa chỉ ngoài danh sách được phép.")
                    continue
                r.raise_for_status()
                break
            else:
                raise WebUnavailable("Trang chuyển hướng quá nhiều lần.")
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
                       attachments=pdf_attachments(parsed.links, current, self.domains))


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
