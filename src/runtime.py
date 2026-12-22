"""
Hanoi Metro AI Agent - Runtime Assembly.
Ghép các thành phần theo cấu hình .env: kho văn bản + nhánh từ khóa (SQLite/PostgreSQL), nhánh Qdrant
(server, hoặc Qdrant nhúng khi chưa chạy Docker), bộ máy tìm kiếm, trợ lý và bộ nạp chỉ mục.
"""

import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Optional

from src.config import AppSettings, settings as default_settings
from src.store.base import DocumentStore

logger = logging.getLogger("hanoi_metro.runtime")


@dataclass
class Runtime:
    settings: AppSettings

    @cached_property
    def store(self) -> DocumentStore:
        r = self.settings.retrieval
        if r.keyword_backend == "postgres":
            from src.store.postgres import PostgresStore
            if not r.postgres_dsn:
                raise RuntimeError("KEYWORD_BACKEND=postgres nhưng chưa đặt POSTGRES_DSN")
            return PostgresStore(r.postgres_dsn)
        from src.store.sqlite import SQLiteStore
        return SQLiteStore(r.sqlite_path)

    @cached_property
    def qdrant(self):
        from qdrant_client import QdrantClient
        try:
            client = self.settings.get_qdrant_client()
            client.get_collections()
            logger.info(f"Kết nối Qdrant server {self.settings.qdrant.url}")
            return client
        except Exception as e:
            path = self.settings.retrieval.qdrant_local_path
            path.mkdir(parents=True, exist_ok=True)
            logger.warning(f"Không kết nối được Qdrant server ({e}); dùng Qdrant nhúng tại {path} (một tiến trình).")
            client = QdrantClient(path=str(path))
            name = self.settings.retrieval.chunks_collection
            # bản nhúng thiếu dữ liệu thì nhánh vector im lặng trả gần như không gì – kết quả chỉ còn từ khóa mà không ai
            # biết (04/12: hai phép đo chạy nhầm trên bản nhúng 2 điểm khi Docker tắt). Báo lỗi rõ thay vì chạy tiếp.
            points = client.count(name).count if client.collection_exists(name) else 0
            chunks = self.store.stats().get("chunks", 0) if hasattr(self.store, "stats") else 0
            if points == 0 or points < chunks // 2:
                client.close()
                raise RuntimeError(f"Không kết nối được Qdrant server ({self.settings.qdrant.url}); Qdrant nhúng tại {path} "
                                   f"chỉ có {points} điểm (kho có {chunks} đoạn). Hãy bật Qdrant (Docker: hanoi_metro_qdrant).")
            return client

    @cached_property
    def vector(self):
        from src.indexing.embedder import HybridEmbedder
        from src.store.vector import QdrantBranch
        return QdrantBranch(
            self.qdrant,
            HybridEmbedder(strict=True),
            self.settings.retrieval.chunks_collection,
            prefetch=self.settings.retrieval.branch_k,
        )

    @cached_property
    def engine(self):
        from src.retrieval.engine import SearchConfig, SearchEngine
        from src.text.abbrev import AbbreviationDictionary
        r = self.settings.retrieval
        return SearchEngine(
            store=self.store,
            branches=[self.vector, self.store],
            abbrev=AbbreviationDictionary.load(r.synonym_dict_path),
            reranker=self._reranker(),
            config=SearchConfig(rrf_k=r.rrf_k, branch_k=r.branch_k, max_per_doc=r.max_chunks_per_doc,
                                final_k=r.final_k, parent_expand=r.parent_expand, weights=parse_weights(r.rrf_weights),
                                map_global_slots=r.map_global_slots, map_interleave=r.map_interleave, period_prefer=r.period_prefer,
                                recency_prefer=r.recency_prefer, keyword_when=r.keyword_when,
                                rerank_top=r.rerank_top),
            entity_map=self.entity_map,
        )

    @cached_property
    def entity_map(self):
        """Bản đồ thực thể (src.map); hiện chỉ có trên kho SQLite."""
        r = self.settings.retrieval
        if not r.entity_map or r.keyword_backend == "postgres":
            return None
        from src.map.lookup import EntityMap, unit_lines
        map_dir = r.map_config_dir if r.map_config_dir.is_absolute() else self.settings.project_root / r.map_config_dir
        return EntityMap(self.store, max_docs=r.map_max_docs, related=unit_lines(map_dir))

    @cached_property
    def clarifier(self):
        """Hỏi lại viết tắt lạ (src.map.clarify); cần bản đồ thực thể nên hiện chỉ có trên kho SQLite."""
        r = self.settings.retrieval
        if not r.clarify_terms or self.entity_map is None:
            return None
        from src.map.clarify import Clarifier, TermReview
        return Clarifier(self.entity_map, self.store, self.engine.abbrev, TermReview(r.term_review_path),
                         suggestions=r.clarify_suggestions, ignore=r.clarify_ignore.split(","),
                         max_words=r.clarify_max_words)

    def _reranker(self) -> Optional[object]:
        mode = self.settings.retrieval.rerank.lower()
        if mode == "off":
            return None
        if mode == "llm":
            return self._llm_reranker()
        from src.retrieval.rerank import BGEReranker
        try:
            return BGEReranker()
        except Exception as e:
            if mode == "on":
                raise RuntimeError(f"RERANK=on nhưng chưa cài FlagEmbedding / bge-reranker-v2-m3: {e}") from e
            logger.info(f"Không bật reranker ({e}).")
            return None

    def _llm_reranker(self):
        """RERANK=llm: chấm lại qua API OpenAI-compatible (RERANK_MODEL, mặc định mô hình LLM_MODEL_NAME, không suy luận)."""
        from src.agent.llm import token_limit_kwargs
        from src.retrieval.rerank import LLMReranker
        r, llm = self.settings.retrieval, self.settings.llm
        client = self.settings.get_llm_client()
        model = r.rerank_model or llm.model_name
        holder = {}

        def complete(system: str, user: str) -> str:
            resp = client.chat.completions.create(
                model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **token_limit_kwargs(llm.base_url, 400), **({"reasoning_effort": r.rerank_effort} if r.rerank_effort else {}))
            u = getattr(resp, "usage", None)
            holder["reranker"].last_usage = (int(u.prompt_tokens or 0), int(u.completion_tokens or 0)) if u else None
            return resp.choices[0].message.content or ""
        holder["reranker"] = LLMReranker(complete, max_chars=r.rerank_max_chars)
        return holder["reranker"]

    @cached_property
    def blocklist(self):
        from src.indexing.indexer import Blocklist
        return Blocklist.from_dir(self.settings.retrieval.blocklist_dir)

    @cached_property
    def assistant(self):
        from src.agent.assistant import DocumentAssistant
        from src.agent.llm import create_chat_model
        return DocumentAssistant(self.engine, self.store, create_chat_model(), self.settings.agent,
                                 outbound_guard=self.blocklist.assert_allowed, scope=self.scope, planner=self.planner,
                                 web=self.web)

    @cached_property
    def web(self):
        """Công cụ tìm web của vòng lặp agent (src/agent/web.py): SearXNG tự cài (WEB_SEARCH_URL) hoặc Tavily / Exa
        (WEB_SEARCH_PROVIDER + khóa API); None khi tắt agent hoặc thiếu cấu hình máy tìm kiếm."""
        a = self.settings.agent
        provider = a.web_search_provider
        if not a.agent_mode:
            return None
        if provider not in ("tavily", "exa") and not a.web_search_url:
            return None
        from src.agent.tools import WebTools
        from src.agent.web import ExaClient, QueryGuard, SearxngClient, TavilyClient, WebAuditLog
        log = Path(a.web_audit_log) if a.web_audit_log else None
        if log is not None and not log.is_absolute():
            log = self.settings.project_root / log
        ocr = None
        if a.web_pdf_ocr in ("vlm", "rapidocr"):
            from src.files.scan import ScanReader, vlm_factory
            ocr = ScanReader(a.web_pdf_ocr, max_pages=a.web_pdf_ocr_max_pages, vlm_factory=vlm_factory)
        domains = a.web_allowed_domains.split(",")
        if provider == "tavily":
            client = TavilyClient(a.tavily_api_key, domains, max_results=a.web_max_results,
                                  timeout=max(a.web_timeout_seconds, 20.0))
        elif provider == "exa":
            client = ExaClient(a.exa_api_key, domains, max_results=a.web_max_results,
                               timeout=max(a.web_timeout_seconds, 30.0), snippet_chars=a.web_snippet_chars)
        else:
            client = SearxngClient(a.web_search_url, domains, max_results=a.web_max_results,
                                   timeout=a.web_timeout_seconds)
        reader = None
        if a.web_reader:
            from src.agent.llm import create_chat_model
            from src.agent.reader import PageReader
            def reader_model(model=a.web_reader_model):
                llm = create_chat_model()
                if model:
                    llm.model = model
                return llm
            reader = PageReader(reader_model, a.organization, max_chars=a.web_reader_max_chars,
                                max_parts=a.web_reader_max_parts, max_tokens=a.web_reader_max_tokens)
        debug_dir = None
        if a.web_debug_log:
            debug_dir = Path(a.web_debug_dir)
            if not debug_dir.is_absolute():
                debug_dir = self.settings.project_root / debug_dir
            logger.warning(f"WEB_DEBUG_LOG bật: ghi nhật ký kiểm tra (có câu hỏi) vào {debug_dir} – chỉ dùng ở bản test.")
        logger.info(f"Tìm web: {provider}, trang được phép: {'mọi trang công khai' if not client.domains else len(client.domains)}"
                    f", con đọc trang: {(a.web_reader_model or 'cùng model chính') if reader else 'tắt'}.")
        return WebTools(
            client=client,
            guard=QueryGuard(a.web_public_issuers.split(","), max_words=a.web_query_max_words),
            audit=WebAuditLog(log),
            max_chars=a.web_fetch_max_chars,
            ocr=ocr,
            snippet_only=[d.strip().lower() for d in a.web_snippet_only_domains.split(",") if d.strip()],
            reader=reader,
            deep_max=a.web_deep_max,
            debug_dir=debug_dir,
        )

    @cached_property
    def planner(self):
        """Bộ phân tích câu hỏi bằng LLM (QUERY_PLANNER, src/agent/planner.py); None khi tắt."""
        a = self.settings.agent
        if not (a.query_planner or a.query_planner_auto):
            return None
        from src.agent.llm import create_chat_model
        from src.agent.planner import QueryPlanner
        llm = create_chat_model()
        if a.query_planner_model:
            llm.model = a.query_planner_model
        return QueryPlanner(llm, a.organization, max_queries=a.query_planner_max)

    @cached_property
    def scope(self):
        """Bộ định tuyến phạm vi (src.retrieval.scope): mã hóa câu hỏi bằng cache của nhánh vector, câu mẫu một lần."""
        r = self.settings.retrieval
        if not r.scope_router:
            return None
        from src.retrieval.scope import ScopeRouter
        folder = r.scope_dir if r.scope_dir.is_absolute() else self.settings.project_root / r.scope_dir
        embedder = self.vector.embedder
        return ScopeRouter.from_dir(folder, lambda texts: embedder.encode(texts)[0], self.vector.query_vector,
                                    margin=r.scope_margin, unsure_band=r.scope_unsure_band, cache=r.scope_cache, model=self.settings.embedding.model_name)

    @cached_property
    def indexer(self):
        from src.indexing.indexer import DocumentIndexer
        from src.indexing.structured import ChunkingParams, StructuredChunker
        params = ChunkingParams(**self.settings.chunking.model_dump())
        return DocumentIndexer(StructuredChunker(params), self.store, self.vector, self.blocklist)


def build_runtime(app_settings: Optional[AppSettings] = None) -> Runtime:
    return Runtime(app_settings or default_settings)


def parse_weights(text: str) -> dict:
    """'keyword=0.5, vector=1' → {'keyword': 0.5, 'vector': 1.0}; mục sai bị bỏ qua."""
    out = {}
    for item in (text or "").split(","):
        name, _, value = item.partition("=")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            continue
    return {k: v for k, v in out.items() if k}
