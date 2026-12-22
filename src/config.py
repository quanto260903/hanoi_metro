"""
Hanoi Metro AI Agent - Central Configuration Module.
Tải cấu hình từ file .env theo chuẩn OpenAI-compatible API cho VLM, LLM, Embedding, và Qdrant.
Hỗ trợ chuyển đổi liền mạch giữa Cloud API và Local Host (Ollama / vLLM).
"""

import os
import sys
import logging
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

# Nạp file .env từ thư mục gốc dự án
try:
    from dotenv import load_dotenv
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    _ENV_FILE = _PROJECT_ROOT / ".env"
    if _ENV_FILE.exists():
        load_dotenv(dotenv_path=_ENV_FILE)
    else:
        load_dotenv()
except ImportError:
    pass


class VLMConfig(BaseModel):
    """Cấu hình VLM qua API tương thích OpenAI (CloudVLMParser: đọc trang scan, có hạn mức chi phí)."""
    provider: str = Field(
        default_factory=lambda: os.getenv("VLM_PROVIDER", "ollama"),
        description="Nhà cung cấp VLM: 'ollama' (tự host) hoặc 'openai'"
    )
    base_url: str = Field(
        default_factory=lambda: os.getenv("VLM_BASE_URL", "http://127.0.0.1:11434"),
        description="Base URL cho VLM (Mặc định: http://localhost:11434 của Ollama)"
    )
    api_key: str = Field(
        default_factory=lambda: os.getenv("VLM_API_KEY", "ollama"),
        description="API Key cho VLM"
    )
    model_name: str = Field(
        default_factory=lambda: os.getenv("VLM_MODEL_NAME", "qwen2.5vl:3b"),
        description="Tên mô hình VLM tự host trên Ollama"
    )
    max_tokens: int = Field(
        default_factory=lambda: int(os.getenv("VLM_MAX_TOKENS", "16384")),
        description="Số token tối đa cho kết quả trả về của VLM (trang bảng rất dày có thể cần tới 16.384)"
    )
    timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("VLM_TIMEOUT_SECONDS", "180")),
        description="Thời gian timeout khi gọi VLM tự host"
    )
    budget_usd: float = Field(
        default_factory=lambda: float(os.getenv("VLM_BUDGET_USD", "1.0")),
        description="Hạn mức chi phí VLM API đã duyệt (USD, cộng dồn mọi lần chạy); chạm hạn mức thì pipeline dừng"
    )
    strips: int = Field(
        default_factory=lambda: int(os.getenv("VLM_STRIPS", "1")),
        description="Số dải ngang cắt mỗi trang gửi VLM API (1 = cả trang một ảnh, dùng cho OpenAI; Gemini: 3)"
    )
    image_detail: str = Field(
        default_factory=lambda: os.getenv("VLM_IMAGE_DETAIL", "high"),
        description="'high' cho OpenAI (giữ độ phân giải ảnh); đặt trống khi dùng Gemini"
    )
    batch_discount: float = Field(
        default_factory=lambda: float(os.getenv("VLM_BATCH_DISCOUNT", "0.5")),
        description="Hệ số giá Batch API so với gọi thường (OpenAI, Gemini: 0.5)"
    )
    # Giá tham khảo gpt-6-luna (USD/1M token) – đối chiếu bảng giá chính thức rồi đặt lại trong .env
    price_in_per_m: float = Field(default_factory=lambda: float(os.getenv("VLM_PRICE_IN_PER_M", "0.10")))
    price_out_per_m: float = Field(default_factory=lambda: float(os.getenv("VLM_PRICE_OUT_PER_M", "0.50")))
    reasoning_effort: str = Field(
        default_factory=lambda: os.getenv("VLM_REASONING_EFFORT", ""),
        description="Trống = không gửi tham số; 'none' tắt thinking khi dùng Gemini 2.5 Flash (token suy luận tính theo giá đầu ra)"
    )

    @property
    def is_cloud(self) -> bool:
        """VLM qua API đám mây (Gemini / OpenAI-compatible): dùng CloudVLMParser có hạn mức và kiểm tra tài liệu mật."""
        return self.provider.lower() in ("gemini", "cloud", "openai")


class LLMConfig(BaseModel):
    """Cấu hình kết nối Large Language Model cho tác vụ lập báo cáo và reasoning."""
    base_url: str = Field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    )
    api_key: str = Field(
        default_factory=lambda: os.getenv("LLM_API_KEY", "ollama")
    )
    model_name: str = Field(
        default_factory=lambda: os.getenv("LLM_MODEL_NAME", "qwen2.5:14b")
    )
    temperature: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )
    max_tokens: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "10000"))
    )
    timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("LLM_TIMEOUT_SECONDS", "90"))
    )


class EmbeddingConfig(BaseModel):
    """Cấu hình kết nối Embedding Model để vector hóa tài liệu."""
    base_url: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_BASE_URL", "http://127.0.0.1:11434/v1")
    )
    api_key: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_API_KEY", "ollama")
    )
    model_name: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "bge-m3")
    )
    dimension: int = Field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "1024"))
    )
    timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "45"))
    )
    engine: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_ENGINE", "api").lower(),
        description="api: dense qua EMBEDDING_BASE_URL + sparse BM25 (cách chỉ mục hiện tại được dựng); "
                    "flag_embedding: bge-m3 trong tiến trình (sparse khác loại – phải dựng lại chỉ mục). "
                    "Câu hỏi phải mã hóa giống chỉ mục, nên không tự đổi theo thư viện đang cài"
    )


class QdrantConfig(BaseModel):
    """Cấu hình kết nối cơ sở dữ liệu vector Qdrant."""
    host: str = Field(default_factory=lambda: os.getenv("QDRANT_HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.getenv("QDRANT_PORT", "6333")))
    api_key: Optional[str] = Field(default_factory=lambda: os.getenv("QDRANT_API_KEY", "") or None)
    # tìm kiếm thường < 1 s; lệnh bảo trì (đồng bộ nhãn trên kho lớn, máy chậm) cần dài hơn: đặt riêng khi chạy lệnh đó
    timeout_seconds: float = Field(default_factory=lambda: float(os.getenv("QDRANT_TIMEOUT_SECONDS", "10")))

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class IngestionConfig(BaseModel):
    """Cấu hình thư mục dữ liệu bóc tách và độ phân giải ảnh gửi VLM."""
    processed_md_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("PROCESSED_MD_DIR", "data/processed_md"))
    )
    state_db_path: Path = Field(
        default_factory=lambda: Path(os.getenv("STATE_DB_PATH", "data/state.db"))
    )
    log_level: str = Field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )

    image_dpi_vlm: int = Field(
        default_factory=lambda: int(os.getenv("IMAGE_DPI_VLM", "150")),
        description="Độ phân giải render ảnh PDF gửi cho VLM API (150 DPI, detail=high với OpenAI)"
    )


class ChunkingConfig(BaseModel):
    """Tham số chunking theo hồ sơ (Mục 4.4 đề xuất); đơn vị là token ước lượng."""
    h1_single_max: int = Field(default_factory=lambda: int(os.getenv("CHUNK_H1_SINGLE_MAX", "1000")))
    child_min: int = Field(default_factory=lambda: int(os.getenv("CHUNK_CHILD_MIN", "250")))
    child_max: int = Field(default_factory=lambda: int(os.getenv("CHUNK_CHILD_MAX", "500")))
    parent_max: int = Field(default_factory=lambda: int(os.getenv("CHUNK_PARENT_MAX", "2000")))
    overlap: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "60")))
    h2_article_max: int = Field(default_factory=lambda: int(os.getenv("CHUNK_H2_ARTICLE_MAX", "800")))
    table_single_max: int = Field(default_factory=lambda: int(os.getenv("CHUNK_TABLE_SINGLE_MAX", "600")))
    table_rows: int = Field(default_factory=lambda: int(os.getenv("CHUNK_TABLE_ROWS", "20")))


class RetrievalConfig(BaseModel):
    """Cấu hình tìm kiếm lai 2 nhánh (Qdrant + từ khóa) và kho văn bản."""
    keyword_backend: str = Field(
        default_factory=lambda: os.getenv("KEYWORD_BACKEND", "sqlite"),
        description="'sqlite' (thử nghiệm, một máy) hoặc 'postgres' (triển khai)"
    )
    sqlite_path: Path = Field(default_factory=lambda: Path(os.getenv("SQLITE_INDEX_PATH", "data/index.sqlite")))
    postgres_dsn: str = Field(default_factory=lambda: os.getenv("POSTGRES_DSN", ""))
    chunks_collection: str = Field(default_factory=lambda: os.getenv("QDRANT_CHUNKS_COLLECTION", "hanoi_metro_chunks"))
    qdrant_local_path: Path = Field(
        default_factory=lambda: Path(os.getenv("QDRANT_LOCAL_PATH", "data/qdrant_local")),
        description="Qdrant nhúng khi không kết nối được Qdrant server (chỉ một tiến trình được mở)"
    )
    synonym_dict_path: Path = Field(default_factory=lambda: Path(os.getenv("SYNONYM_DICT_PATH", "data/dictionaries/synonym_dict.json")))
    blocklist_dir: Optional[Path] = Field(
        default_factory=lambda: Path(os.getenv("BLOCKLIST_DIR")) if os.getenv("BLOCKLIST_DIR") else None,
        description="Thư mục kết quả page_router chứa restricted_md5.txt, blocklist_md5.txt, allowlist_md5.txt"
    )
    rrf_k: int = Field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    rrf_weights: str = Field(
        default_factory=lambda: os.getenv("RRF_WEIGHTS", ""),
        description="Trọng số nhánh khi gộp RRF, dạng 'keyword=0.5,vector=1' (trống = bằng nhau). Chọn theo src/eval/bakeoff"
    )
    branch_k: int = Field(default_factory=lambda: int(os.getenv("SEARCH_BRANCH_K", "50")))
    keyword_when: str = Field(
        default_factory=lambda: os.getenv("KEYWORD_BRANCH", "codes").lower(),
        description="codes: nhánh từ khóa SQLite chỉ chạy khi câu có số hiệu/mã (Qdrant đã có sparse theo từ ngữ); "
                    "always: luôn chạy song song với nhánh vector như trước 04/12"
    )
    max_chunks_per_doc: int = Field(default_factory=lambda: int(os.getenv("SEARCH_MAX_CHUNKS_PER_DOC", "3")))
    final_k: int = Field(default_factory=lambda: int(os.getenv("SEARCH_FINAL_K", "16")))
    parent_expand: int = Field(default_factory=lambda: int(os.getenv("SEARCH_PARENT_EXPAND", "16")))
    rerank: str = Field(
        default_factory=lambda: os.getenv("RERANK", "off"),
        description="'off' (mặc định: trên CPU ~27 s/câu, đo 04/12), 'llm' (chấm lại qua API, RERANK_MODEL), 'auto' (bật khi có bge-reranker-v2-m3 qua "
                    "FlagEmbedding), 'on'"
    )
    rerank_model: str = Field(
        default_factory=lambda: os.getenv("RERANK_MODEL", ""),
        description="RERANK=llm: mô hình chấm lại (trống = LLM_MODEL_NAME)"
    )
    rerank_effort: str = Field(
        default_factory=lambda: os.getenv("RERANK_EFFORT", "none"),
        description="RERANK=llm: mức suy luận khi chấm lại (none = nhanh nhất)"
    )
    rerank_max_chars: int = Field(
        default_factory=lambda: int(os.getenv("RERANK_MAX_CHARS", "700")),
        description="RERANK=llm: số ký tự mỗi đoạn gửi đi chấm"
    )
    rerank_top: int = Field(
        default_factory=lambda: int(os.getenv("RERANK_TOP", "30")),
        description="Số đoạn ứng viên đưa vào chấm lại"
    )
    entity_map: bool = Field(
        default_factory=lambda: os.getenv("ENTITY_MAP", "on").lower() not in ("off", "0", "false"),
        description="Tra bản đồ thực thể trước khi tìm kiếm (src.map). Bản đồ chưa dựng thì không ảnh hưởng."
    )
    map_config_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("MAP_CONFIG_DIR", "config/map")),
        description="Thư mục danh mục bản đồ: linh_vuc.yaml, thuc_the.yaml"
    )
    map_max_docs: int = Field(
        default_factory=lambda: int(os.getenv("ENTITY_MAP_MAX_DOCS", "1500")),
        description="Bản đồ chỉ ra nhiều văn bản hơn số này thì không thu hẹp phạm vi tìm (quá rộng, không có ích)"
    )
    map_interleave: bool = Field(
        default_factory=lambda: os.getenv("MAP_INTERLEAVE", "on").strip().lower() not in ("off", "0", "false"),
        description="Xen kẽ 1–1 kết quả trong phạm vi bản đồ với kết quả toàn kho; off = chia chỗ theo MAP_GLOBAL_SLOTS"
    )
    period_prefer: bool = Field(
        default_factory=lambda: os.getenv("PERIOD_PREFER", "on").strip().lower() not in ("off", "0", "false"),
        description="Câu nêu kỳ (tháng, quý, khoảng ngày): xen kẽ kết quả trong văn bản của đúng kỳ đó với kết quả toàn kho"
    )
    recency_prefer: bool = Field(
        default_factory=lambda: os.getenv("RECENCY_PREFER", "on").strip().lower() not in ("off", "0", "false"),
        description="Câu không nêu thời gian: trong các kết quả cùng loại, cùng chủ đề, văn bản mới đứng trước văn bản cũ"
    )
    map_global_slots: int = Field(
        default_factory=lambda: int(os.getenv("MAP_GLOBAL_SLOTS", "1")),
        description="Khi bản đồ thu hẹp phạm vi: số kết quả (trong SEARCH_FINAL_K) luôn lấy từ toàn kho; 0 = như cũ"
    )
    clarify_terms: bool = Field(
        default_factory=lambda: os.getenv("CLARIFY_TERMS", "on").lower() not in ("off", "0", "false"),
        description="Hỏi lại người dùng khi câu hỏi có viết tắt lạ (không có trong bản đồ, từ điển, kho văn bản) thay vì đoán"
    )
    clarify_suggestions: int = Field(
        default_factory=lambda: int(os.getenv("CLARIFY_SUGGESTIONS", "3")),
        description="Số thực thể gần giống được gợi ý khi hỏi lại một viết tắt lạ"
    )
    clarify_ignore: str = Field(
        default_factory=lambda: os.getenv("CLARIFY_IGNORE") or CLARIFY_IGNORE_DEFAULT,
        description="Viết tắt (cách nhau bởi dấu phẩy) không bao giờ hỏi lại"
    )
    clarify_max_words: int = Field(
        default_factory=lambda: int(os.getenv("CLARIFY_MAX_WORDS", "40")),
        description="Tin nhắn dài hơn số từ này là nội dung dán vào (bảng, văn bản), không hỏi lại từ lạ trong đó (0 = luôn hỏi)"
    )
    term_review_path: Path = Field(
        default_factory=lambda: Path(os.getenv("TERM_REVIEW_PATH", "data/map/ten_cho_duyet.sqlite")),
        description="Sổ cách viết người dùng xác nhận khi được hỏi lại; chỉ dùng chung sau khi cán bộ duyệt (python -m src.map cho-duyet)"
    )
    scope_router: bool = Field(
        default_factory=lambda: os.getenv("SCOPE_ROUTER", "on").lower() not in ("off", "0", "false"),
        description="Từ chối lịch sự câu hỏi ngoài phạm vi kho (thời tiết, kiến thức chung…) bằng vector câu hỏi, không gọi LLM"
    )
    scope_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("SCOPE_EXAMPLES_DIR", "config/scope")),
        description="Thư mục câu mẫu trong_pham_vi.txt / ngoai_pham_vi.txt của bộ định tuyến phạm vi"
    )
    scope_margin: float = Field(
        default_factory=lambda: float(os.getenv("SCOPE_MARGIN", "0.01")),
        description="Câu hỏi ngoài phạm vi khi điểm giống câu ngoài lề vượt điểm giống câu nội bộ ít nhất mức này "
                    "(đo: python -m src.eval.scope_eval)"
    )
    scope_unsure_band: float = Field(
        default_factory=lambda: float(os.getenv("SCOPE_UNSURE_BAND", "0.05")),
        description="Điểm cách ngưỡng SCOPE_MARGIN không quá mức này là chưa chắc: để LLM (QUERY_PLANNER) quyết định phạm vi"
    )
    scope_cache: Path = Field(
        default_factory=lambda: Path(os.getenv("SCOPE_CACHE_PATH", "data/scope/vectors.npz")),
        description="Cache vector câu mẫu phạm vi (tự tính lại khi sửa câu mẫu hoặc đổi mô hình embedding)"
    )


# Viết tắt tiếng Anh phổ thông, một nghĩa: không hỏi lại dù không có trong phần kho người hỏi được xem.
# Không đưa viết tắt chuyên ngành đường sắt nhiều nghĩa (PSD, ATS, OCC…) vào đây: những từ đó phải hiểu theo kho/từ điển.
CLARIFY_IGNORE_DEFAULT = ",".join([
    "AI", "PDF", "DOCX", "XLSX", "WORD", "EXCEL", "OK", "ID", "CSV", "URL", "FAQ", "LLM", "VLM", "OCR", "IT", "ICT", "API", "SQL", "HTML", "HTTP", "DNS", "IP",
    "LAN", "WAN", "VPN", "WIFI", "USB", "GPS", "IOT", "CPU", "GPU", "RAM", "SSD", "HDD", "LED", "LCD", "UPS", "HVAC", "CCTV",
    "QR", "NFC", "EMV", "OTP", "SMS", "SIM", "CEO", "CFO", "HR", "QA", "QC", "KPI", "ISO", "ERP", "CRM", "SLA", "RFP", "RFQ",
    "BOQ", "TOR", "NDA", "OEM", "PO", "VAT", "GDP", "CPI", "FDI", "ASEAN", "ESG", "GIS", "CAD", "BIM", "EPC", "BOT", "PPP",
    "FIDIC", "ODA", "ADB", "AFD", "EIB", "JICA", "WB",
])


# vòng lặp agent tra web (src/agent/web.py): nơi ban hành văn bản công khai và trang được phép đọc
DEFAULT_PUBLIC_ISSUERS = (
    "CP,TTG,CTN,QH,UBTVQH,VPCP,UBND,HĐND,HDND,NHNN,KTNN,TANDTC,VKSNDTC,"
    "BGTVT,BXD,BTC,BKHĐT,BKHDT,BCA,BQP,BLĐTBXH,BLDTBXH,BTNMT,BCT,BNV,BTP,BYT,BTTTT,BKHCN,BNNPTNT,BGDĐT,BGDDT,BVHTTDL"
)
# thứ tự = thứ tự ưu tiên khi xếp kết quả tìm: nguồn chính thức của Nhà nước trước (Công báo, Cổng TTĐT Chính phủ)
DEFAULT_ALLOWED_DOMAINS = "vanban.chinhphu.vn,congbao.chinhphu.vn,datafiles.chinhphu.vn,chinhphu.vn,moc.gov.vn,mt.gov.vn,hanoi.gov.vn,vbpl.vn,thuvienphapluat.vn"
# trang chặn chương trình tự động (thuvienphapluat.vn: Cloudflare "Just a moment…") hoặc tải nội dung bằng JavaScript
# (vbpl.vn): chỉ dùng tiêu đề + đoạn trích trong kết quả tìm, không gửi yêu cầu đọc trang
DEFAULT_SNIPPET_ONLY_DOMAINS = "thuvienphapluat.vn,vbpl.vn"


class AgentConfig(BaseModel):
    """Cấu hình trợ lý (hỏi đáp, tóm tắt, lập báo cáo) và MCP server cho LibreChat."""
    mcp_host: str = Field(default_factory=lambda: os.getenv("MCP_HOST", "127.0.0.1"))
    mcp_port: int = Field(default_factory=lambda: int(os.getenv("MCP_PORT", "8765")))
    gateway_host: str = Field(default_factory=lambda: os.getenv("GATEWAY_HOST", "127.0.0.1"))
    gateway_port: int = Field(default_factory=lambda: int(os.getenv("GATEWAY_PORT", "8766")))
    gateway_api_key: str = Field(
        default_factory=lambda: os.getenv("GATEWAY_API_KEY", ""),
        description="Khóa LibreChat gửi trong header Authorization khi gọi dịch vụ hỏi đáp 1 lượt"
    )
    doc_link_base_url: str = Field(
        default_factory=lambda: os.getenv("DOC_LINK_BASE_URL", ""),
        description="Địa chỉ trình duyệt người dùng dùng để mở tài liệu gốc qua gateway; trống = http://<GATEWAY_HOST>:<GATEWAY_PORT>"
    )
    doc_link_secret: str = Field(
        default_factory=lambda: os.getenv("DOC_LINK_SECRET", "") or os.getenv("GATEWAY_API_KEY", ""),
        description="Khóa ký liên kết mở tài liệu gốc (mặc định suy ra từ GATEWAY_API_KEY); trống = tắt liên kết"
    )
    doc_roots: str = Field(
        default_factory=lambda: os.getenv("DOC_ROOTS", "D:/40GB;data/raw_pdfs"),
        description="Các thư mục (cách nhau bởi ;) chứa file gốc được phép mở từ trích dẫn"
    )
    doc_path_map: str = Field(
        default_factory=lambda: os.getenv("DOC_PATH_MAP", ""),
        description="Đổi tiền tố đường dẫn file gốc lưu trong chỉ mục khi chạy ở máy khác, dạng 'cũ=mới;cũ2=mới2' "
                    "(vd. 'D:/40GB=data/goc'); trống = dùng nguyên đường dẫn trong chỉ mục"
    )
    access_control: bool = Field(
        default_factory=lambda: os.getenv("ACCESS_CONTROL", "off").strip().lower() in ("1", "on", "true", "bat"),
        description="Bật phân quyền theo phòng ban (src.access). Tắt = mọi người dùng xem toàn bộ kho như trước"
    )
    access_config_dir: str = Field(
        default_factory=lambda: os.getenv("ACCESS_CONFIG_DIR", "config/access"),
        description="Thư mục chứa phong_ban.yaml, vai_tro.yaml, nguoi_dung.csv, cap_rieng.csv"
    )
    access_user_header: str = Field(
        default_factory=lambda: os.getenv("ACCESS_USER_HEADER", "x-user-email"),
        description="Header LibreChat gửi email người dùng ({{LIBRECHAT_USER_EMAIL}}); chỉ tin khi kèm đúng GATEWAY_API_KEY"
    )
    access_log: str = Field(
        default_factory=lambda: os.getenv("ACCESS_LOG", "data/access_log.jsonl"),
        description="Nhật ký truy cập: ai, chức năng nào, được trả những văn bản nào (không ghi nội dung câu hỏi)"
    )
    access_registrations: str = Field(
        default_factory=lambda: os.getenv("ACCESS_REGISTRATIONS", "data/access/dang_ky.csv"),
        description="Sổ khai báo phòng ban (/phongban) và kết quả duyệt; người được duyệt được ghi vào nguoi_dung.csv"
    )
    doc_link_ttl_hours: float = Field(
        default_factory=lambda: float(os.getenv("DOC_LINK_TTL_HOURS", "24")),
        description="Khi bật phân quyền: liên kết mở file gắn với người dùng và hết hạn sau số giờ này (0 = không hết hạn)"
    )
    old_source_years: float = Field(
        default_factory=lambda: float(os.getenv("OLD_SOURCE_YEARS", "2")),
        description="Câu không nêu thời gian mà nguồn được trích ban hành từ số năm này trở lên: kèm ghi chú nguồn đã cũ (0 = tắt)"
    )
    low_read_ratio: float = Field(
        default_factory=lambda: float(os.getenv("ENRICH_LOW_READ_RATIO", "0.8")),
        description="Văn bản có tỷ lệ trang đọc được dưới ngưỡng này: câu trả lời kèm ghi chú nên xem bản gốc"
    )
    enrich_results_dir: str = Field(
        default_factory=lambda: os.getenv("CORPUS_RESULTS_DIR", r"D:\40GB\_phan_tich_chi_phi_VLM\ket_qua"),
        description="Thư mục kết quả page_router (pages_routed.csv) dùng để tính tỷ lệ trang scan"
    )
    enrich_ai_budget_usd: float = Field(
        default_factory=lambda: float(os.getenv("ENRICH_AI_BUDGET_USD", "1.0")),
        description="Hạn mức chi phí (USD, cộng dồn mọi lần chạy) cho bước AI của src.indexing.enrich --ai; riêng với VLM_BUDGET_USD"
    )
    enrich_price_in_per_m: float = Field(default_factory=lambda: float(os.getenv("ENRICH_PRICE_IN_PER_M", "0.10")))
    enrich_price_out_per_m: float = Field(default_factory=lambda: float(os.getenv("ENRICH_PRICE_OUT_PER_M", "0.50")))
    enrich_ai_ledger: str = Field(
        default_factory=lambda: os.getenv("ENRICH_AI_LEDGER", "data/enrich_ai_ledger.sqlite"),
        description="Sổ ghi các lượt gọi AI của bước bổ sung metadata (mỗi văn bản một lần; căn cứ hạn mức)"
    )
    mcp_api_key: str = Field(
        default_factory=lambda: os.getenv("MCP_API_KEY", "") or os.getenv("GATEWAY_API_KEY", ""),
        description="Khóa LibreChat gửi trong 'Authorization: Bearer …' khi gọi MCP (mặc định = GATEWAY_API_KEY); khi bật "
                    "phân quyền, header email người dùng chỉ được tin khi kèm đúng khóa này"
    )
    mcp_allowed_hosts: str = Field(
        default_factory=lambda: os.getenv("MCP_ALLOWED_HOSTS", "127.0.0.1:*,localhost:*,host.docker.internal:*"),
        description="Header Host được chấp nhận (chống DNS rebinding); LibreChat trong Docker gọi qua host.docker.internal"
    )
    context_budget_tokens: int = Field(
        default_factory=lambda: int(os.getenv("AGENT_CONTEXT_BUDGET_TOKENS", "15000")),
        description="Tổng token ngữ cảnh tài liệu đưa vào một lần gọi LLM"
    )
    summary_batch_tokens: int = Field(
        default_factory=lambda: int(os.getenv("AGENT_SUMMARY_BATCH_TOKENS", "3000")),
        description="Kích thước mỗi phần khi tóm tắt văn bản dài theo kiểu map-reduce"
    )
    summary_pick_candidates: int = Field(
        default_factory=lambda: int(os.getenv("SUMMARY_PICK_CANDIDATES", "3")),
        description="Yêu cầu tóm tắt chỉ có mô tả (không số hiệu): liệt kê tối đa ngần này văn bản khớp nhất để người dùng "
                    "chọn; 0 hoặc 1 = tự chọn văn bản khớp nhất như trước"
    )
    summary_confirm_calls: int = Field(
        default_factory=lambda: int(os.getenv("SUMMARY_CONFIRM_CALLS", "5")),
        description="Văn bản cần nhiều lượt gọi LLM hơn số này mới tóm tắt được → hỏi xác nhận trước; 0 = không hỏi"
    )
    report_templates: int = Field(
        default_factory=lambda: int(os.getenv("REPORT_TEMPLATES", "2")),
        description="Soạn thảo: số văn bản mẫu cùng loại (tờ trình / công văn / báo cáo) lấy trong kho để LLM học bố cục, "
                    "văn phong (src/agent/templates.py); 0 = không dùng mẫu như trước"
    )
    report_template_tokens: int = Field(
        default_factory=lambda: int(os.getenv("REPORT_TEMPLATE_TOKENS", "1400")),
        description="Tổng token khung văn bản mẫu đưa vào prompt soạn thảo (trừ vào AGENT_CONTEXT_BUDGET_TOKENS)"
    )
    report_template_max_pages: int = Field(
        default_factory=lambda: int(os.getenv("REPORT_TEMPLATE_MAX_PAGES", "15")),
        description="Chỉ chọn văn bản mẫu không dài hơn số trang này (văn bản dài thường là hồ sơ, phụ lục)"
    )
    intent_router: bool = Field(
        default_factory=lambda: os.getenv("INTENT_ROUTER", "on").lower() not in ("off", "0", "false"),
        description="Model hỏi đáp tự nhận ra câu yêu cầu tóm tắt / soạn thảo (không cần gõ /tomtat, /baocao); "
                    "off = mọi câu đi tra cứu như trước"
    )
    query_planner: bool = Field(
        default_factory=lambda: os.getenv("QUERY_PLANNER", "auto").strip().lower() in ("1", "on", "true", "bat"),
        description="Hỏi đáp: LLM phân tích MỌI câu hỏi trước khi tìm (src/agent/planner.py) – tách câu gộp nhiều ý thành các "
                    "truy vấn tìm riêng, viết lại câu nối tiếp cho tự đủ nghĩa; thêm một lượt gọi LLM mỗi câu"
    )
    query_planner_auto: bool = Field(
        default_factory=lambda: os.getenv("QUERY_PLANNER", "auto").strip().lower() == "auto",
        description="QUERY_PLANNER=auto (mặc định): chỉ gọi LLM phân tích khi bộ định tuyến phạm vi không đủ căn cứ – câu nối "
                    "tiếp, hoặc câu có điểm sát ranh giới (SCOPE_UNSURE_BAND). off = không gọi lượt nào"
    )
    query_planner_max: int = Field(
        default_factory=lambda: int(os.getenv("QUERY_PLANNER_MAX", "4")),
        description="Số ý tối đa tìm riêng trong một câu hỏi; ý thừa bị bỏ kèm ghi chú"
    )
    query_planner_scope: bool = Field(
        default_factory=lambda: os.getenv("QUERY_PLANNER_SCOPE", "off").strip().lower() in ("1", "on", "true", "bat"),
        description="Tin đánh giá ngoài phạm vi của bộ phân tích (thêm vào bộ định tuyến theo nghĩa): câu không có số hiệu "
                    "mà LLM cho là ngoài phạm vi → từ chối lịch sự. off = chỉ dùng bộ định tuyến theo nghĩa"
    )
    query_planner_model: str = Field(
        default_factory=lambda: os.getenv("QUERY_PLANNER_MODEL", ""),
        description="Model riêng cho bước phân tích (cùng nhà cung cấp với LLM_MODEL_NAME); trống = dùng LLM_MODEL_NAME"
    )
    agent_mode: bool = Field(
        default_factory=lambda: os.getenv("AGENT_MODE", "off").strip().lower() in ("1", "on", "true", "bat"),
        description="Model hỏi đáp: câu so sánh / đối chiếu với văn bản pháp luật bên ngoài (intent.needs_agent) đi vòng lặp "
                    "agent – LLM tự gọi công cụ tìm kho nội bộ và tìm web (src/agent/loop.py), nhiều lượt gọi LLM mỗi câu. "
                    "off = mọi câu đi luồng tra cứu một lượt như trước. Cần LLM API tương thích OpenAI (Ollama gốc chưa hỗ trợ)"
    )
    agent_max_steps: int = Field(
        default_factory=lambda: int(os.getenv("AGENT_MAX_STEPS", "6")),
        description="Số lượt LLM được gọi công cụ tối đa trong một câu; hết lượt thì trả lời bằng thông tin đã có"
    )
    web_search_url: str = Field(
        default_factory=lambda: os.getenv("WEB_SEARCH_URL", ""),
        description="Địa chỉ SearXNG tự cài (vd http://127.0.0.1:8888), cần bật định dạng json trong settings.yml của "
                    "SearXNG; trống = agent không tra web, chỉ dùng kho nội bộ"
    )
    web_allowed_domains: str = Field(
        default_factory=lambda: os.getenv("WEB_ALLOWED_DOMAINS", DEFAULT_ALLOWED_DOMAINS),
        description="Các trang (cách nhau bởi dấu phẩy, gồm cả tên miền con) agent được lấy kết quả và đọc nội dung; "
                    "thứ tự là thứ tự ưu tiên khi xếp kết quả tìm (đặt nguồn chính thức lên trước)"
    )
    web_snippet_only_domains: str = Field(
        default_factory=lambda: os.getenv("WEB_SNIPPET_ONLY_DOMAINS", DEFAULT_SNIPPET_ONLY_DOMAINS),
        description="Trang chỉ dùng tiêu đề + đoạn trích trong kết quả tìm, agent không đọc toàn văn (trang chặn chương "
                    "trình tự động hoặc nội dung tải bằng JavaScript); trống = đọc mọi trang được phép"
    )
    web_public_issuers: str = Field(
        default_factory=lambda: os.getenv("WEB_PUBLIC_ISSUERS", DEFAULT_PUBLIC_ISSUERS),
        description="Nơi ban hành được coi là văn bản công khai (phần cuối số hiệu: CP, TTg, QH, BGTVT…); câu tìm web có "
                    "số hiệu của nơi khác (văn bản nội bộ) bị từ chối"
    )
    web_max_results: int = Field(default_factory=lambda: int(os.getenv("WEB_MAX_RESULTS", "5")),
                                 description="Số kết quả web tối đa mỗi lần tìm")
    web_query_max_words: int = Field(default_factory=lambda: int(os.getenv("WEB_QUERY_MAX_WORDS", "20")),
                                     description="Câu tìm kiếm web dài hơn số từ này bị từ chối (chặn đưa nội dung ra ngoài)")
    web_timeout_seconds: float = Field(default_factory=lambda: float(os.getenv("WEB_TIMEOUT_SECONDS", "10")))
    web_fetch_max_chars: int = Field(default_factory=lambda: int(os.getenv("WEB_FETCH_MAX_CHARS", "8000")),
                                     description="Số ký tự tối đa mỗi lần đọc trang web / PDF đưa cho LLM (agent dùng "
                                                 "find, page để đọc tiếp phần cần thiết)")
    web_pdf_ocr: str = Field(
        default_factory=lambda: os.getenv("WEB_PDF_OCR", "off").strip().lower(),
        description="Đọc PDF scan tải từ web (luật, thông tư trên chinhphu.vn thường là bản scan): vlm (VLM_*, ~12 s/trang, "
                    "có sổ chi phí – đọc lại cùng file không tốn, tính vào VLM_BUDGET_USD), rapidocr (trên máy, mất dấu), "
                    "off = báo là bản scan, không đọc"
    )
    web_pdf_ocr_max_pages: int = Field(
        default_factory=lambda: int(os.getenv("WEB_PDF_OCR_MAX_PAGES", "40")),
        description="Số trang scan tối đa đọc trong một lần gọi web_fetch (đọc tiếp bằng page)"
    )
    web_search_provider: str = Field(
        default_factory=lambda: os.getenv("WEB_SEARCH_PROVIDER", "searxng").strip().lower(),
        description="Máy tìm kiếm của agent: searxng (WEB_SEARCH_URL, tự cài, hay bị CAPTCHA) | tavily (TAVILY_API_KEY) | "
                    "exa (EXA_API_KEY). Dịch vụ có khóa API có thêm mức tìm kỹ và trích nội dung trang khó tải"
    )
    tavily_api_key: str = Field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""), repr=False)
    exa_api_key: str = Field(default_factory=lambda: os.getenv("EXA_API_KEY", ""), repr=False)
    web_reader: bool = Field(
        default_factory=lambda: os.getenv("WEB_READER", "off").strip().lower() in ("1", "on", "true", "bat"),
        description="on = trang web giao cho con đọc riêng (src/agent/reader.py, cùng model LLM, context trống), con chính "
                    "chỉ nhận bản ghi chép có trích dẫn nguyên văn; dùng hướng dẫn agent kiểu trợ lý nghiên cứu "
                    "(prompts.AGENT_SYSTEM_OPEN). off = đưa đoạn chữ gốc (WEB_FETCH_MAX_CHARS) như cũ"
    )
    web_reader_max_chars: int = Field(default_factory=lambda: int(os.getenv("WEB_READER_MAX_CHARS", "60000")),
                                      description="Số ký tự mỗi phần trang đưa cho con đọc (trang dài chia phần)")
    web_reader_max_parts: int = Field(default_factory=lambda: int(os.getenv("WEB_READER_MAX_PARTS", "3")),
                                      description="Số phần tối đa của một trang được đọc (song song); dài hơn thì chọn "
                                                  "phần chứa nhiều từ của mục đích đọc nhất")
    web_reader_model: str = Field(
        default_factory=lambda: os.getenv("WEB_READER_MODEL", ""),
        description="Model riêng cho con đọc trang web (cùng nhà cung cấp với LLM_MODEL_NAME); trống = dùng LLM_MODEL_NAME"
    )
    web_reader_max_tokens: int = Field(default_factory=lambda: int(os.getenv("WEB_READER_MAX_TOKENS", "1800")),
                                       description="Trần token bản ghi chép của con đọc cho mỗi phần trang")
    web_deep_max: int = Field(default_factory=lambda: int(os.getenv("WEB_DEEP_MAX", "3")),
                              description="Số lần tìm kỹ (Tavily advanced / Exa deep-lite) tối đa mỗi câu hỏi")
    web_debug_log: bool = Field(
        default_factory=lambda: os.getenv("WEB_DEBUG_LOG", "off").strip().lower() in ("1", "on", "true", "bat"),
        description="CHỈ BẢN TEST: mỗi câu hỏi đi qua agent ghi một file Markdown (src/agent/webdebug.py) – câu tìm, trang "
                    "đọc, chữ con đọc nhận và ghi chép, thời gian từng bước, câu trả lời. CÓ ghi câu hỏi: mặc định tắt"
    )
    web_snippet_chars: int = Field(
        default_factory=lambda: int(os.getenv("WEB_SNIPPET_CHARS", "1500")),
        description="Exa: số ký tự đoạn liên quan trong MỖI kết quả tìm (bậc 1). Dài hơn → con chính thường đủ ý ngay sau lượt tìm, "
                    "bớt lượt đọc trang"
    )
    web_debug_dir: str = Field(default_factory=lambda: os.getenv("WEB_DEBUG_DIR", "data/web_kiem_tra"))
    agent_route: str = Field(
        default_factory=lambda: os.getenv("AGENT_ROUTE", "rules").strip().lower(),
        description="rules = chỉ câu khớp intent.needs_agent đi vòng lặp agent; wide = thêm câu nhắc tới tiêu chuẩn, văn "
                    "bản pháp luật, kiến thức / thị trường bên ngoài (intent.needs_web), và câu bị bộ định tuyến coi là "
                    "ngoài phạm vi kho cũng giao cho agent tự xét (tìm web) thay vì từ chối ngay"
    )
    web_audit_log: str = Field(
        default_factory=lambda: os.getenv("WEB_AUDIT_LOG", "data/web_search_log.jsonl"),
        description="Sổ tra cứu web: ai, lúc nào, câu tìm kiếm / địa chỉ gửi ra ngoài, trạng thái (không ghi câu hỏi gốc); "
                    "trống = không ghi"
    )
    organization: str = Field(default_factory=lambda: os.getenv("AGENT_ORGANIZATION", "CÔNG TY TNHH MTV ĐƯỜNG SẮT HÀ NỘI"))
    temperature: float = Field(
        default_factory=lambda: float(os.getenv("AGENT_TEMPERATURE", "0.1")),
        description="Nhiệt độ LLM cho hỏi đáp / tóm tắt / soạn thảo (thấp để bám sát tài liệu)"
    )
    files_enabled: bool = Field(
        default_factory=lambda: os.getenv("FILES_ENABLED", "on").strip().lower() in ("1", "on", "true", "bat"),
        description="Nhận file đính kèm từ LibreChat: phân tích văn bản PDF/DOCX, chuẩn hóa Excel theo mẫu (src/files)"
    )
    upload_max_mb: int = Field(
        default_factory=lambda: int(os.getenv("UPLOAD_MAX_MB", "20")),
        description="Dung lượng tối đa của mỗi file đính kèm (MB)"
    )
    upload_dir: str = Field(
        default_factory=lambda: os.getenv("UPLOAD_DIR", "data/uploads"),
        description="Thư mục lưu tạm file gửi lên và file kết quả (mỗi người dùng một thư mục, không lập chỉ mục)"
    )
    upload_ttl_hours: float = Field(
        default_factory=lambda: float(os.getenv("UPLOAD_TTL_HOURS", "24")),
        description="File tạm và liên kết tải file kết quả hết hạn sau số giờ này"
    )
    upload_ocr: str = Field(
        default_factory=lambda: os.getenv("UPLOAD_OCR", "vlm"),
        description="Đọc PDF scan gửi lên: vlm (dịch vụ đọc ảnh VLM_*, có soát dấu mật trước), rapidocr (trên máy, mất dấu), off"
    )
    upload_ocr_max_pages: int = Field(
        default_factory=lambda: int(os.getenv("UPLOAD_OCR_MAX_PAGES", "20")),
        description="Số trang scan tối đa được đọc mỗi file gửi lên"
    )
    review_max_sections: int = Field(
        default_factory=lambda: int(os.getenv("REVIEW_MAX_SECTIONS", "8")),
        description="Số mục tối đa được đối chiếu khi phân tích văn bản gửi lên (mỗi mục một lượt gọi LLM)"
    )
    excel_columns_path: str = Field(
        default_factory=lambda: os.getenv("EXCEL_COLUMNS_PATH", "config/excel/ten_cot.yaml"),
        description="Từ điển tên cột Excel dùng khi ghép cột theo mẫu (tầng 2)"
    )


class AppSettings:
    """Singleton quản lý toàn bộ cấu hình ứng dụng Hanoi Metro AI Agent."""
    def __init__(self):
        self.project_root = Path(__file__).resolve().parent.parent
        self.vlm = VLMConfig()
        self.llm = LLMConfig()
        self.embedding = EmbeddingConfig()
        self.qdrant = QdrantConfig()
        self.ingestion = IngestionConfig()
        self.chunking = ChunkingConfig()
        self.retrieval = RetrievalConfig()
        self.agent = AgentConfig()

        for attr in ("sqlite_path", "qdrant_local_path", "synonym_dict_path", "blocklist_dir", "term_review_path"):
            value = getattr(self.retrieval, attr)
            if value is not None and not value.is_absolute():
                setattr(self.retrieval, attr, self.project_root / value)

        # Chuẩn hóa đường dẫn tương đối theo project root
        if not self.ingestion.processed_md_dir.is_absolute():
            self.ingestion.processed_md_dir = self.project_root / self.ingestion.processed_md_dir
        if not self.ingestion.state_db_path.is_absolute():
            self.ingestion.state_db_path = self.project_root / self.ingestion.state_db_path

        # Tự động tạo thư mục làm việc nếu chưa tồn tại
        self._ensure_directories()
        self._setup_logging()

    def _ensure_directories(self) -> None:
        """Đảm bảo các thư mục dữ liệu cần thiết được khởi tạo."""
        self.ingestion.processed_md_dir.mkdir(parents=True, exist_ok=True)
        self.ingestion.state_db_path.parent.mkdir(parents=True, exist_ok=True)

    def _setup_logging(self) -> None:
        """Khởi tạo hệ thống logging đồng nhất cho toàn dự án."""
        level = getattr(logging, self.ingestion.log_level.upper(), logging.INFO)
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)

        root_logger = logging.getLogger("hanoi_metro")
        root_logger.setLevel(level)
        if not root_logger.handlers:
            root_logger.addHandler(handler)

    def get_vlm_client(self):
        """Khởi tạo OpenAI client cho VLM (tương thích OpenAI, vLLM, Ollama)."""
        from openai import OpenAI
        return OpenAI(
            base_url=self.vlm.base_url,
            api_key=self.vlm.api_key,
            timeout=float(self.vlm.timeout_seconds),
        )

    def get_llm_client(self):
        """Khởi tạo OpenAI client cho LLM."""
        from openai import OpenAI
        return OpenAI(
            base_url=self.llm.base_url,
            api_key=self.llm.api_key,
            timeout=float(self.llm.timeout_seconds),
        )

    def get_embedding_client(self):
        """Khởi tạo OpenAI client cho Embedding Model."""
        from openai import OpenAI
        return OpenAI(
            base_url=self.embedding.base_url,
            api_key=self.embedding.api_key,
            timeout=float(self.embedding.timeout_seconds),
        )

    def get_qdrant_client(self):
        """Khởi tạo Qdrant Client tương tác với Vector DB."""
        from qdrant_client import QdrantClient
        return QdrantClient(
            host=self.qdrant.host,
            port=self.qdrant.port,
            api_key=self.qdrant.api_key,
            timeout=self.qdrant.timeout_seconds,
        )


# Export singleton instance
settings = AppSettings()
