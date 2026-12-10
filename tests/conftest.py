import sys
from pathlib import Path
from typing import List, Optional, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.access.policy import load_policy  # noqa: E402
from src.indexing.document import Page, SourceDocument  # noqa: E402
from src.indexing.models import Chunk, DocRecord, ParentSection  # noqa: E402
from src.map.catalog import load_catalog  # noqa: E402
from src.indexing.structured import StructuredChunker  # noqa: E402
from src.store.sqlite import SQLiteStore  # noqa: E402
from src.text.abbrev import AbbreviationDictionary  # noqa: E402

PROCESSED = ROOT / "tests" / "fixtures" / "processed_md"  # đóng băng: không phụ thuộc lần bóc tách gần nhất
CV_916 = PROCESSED / "916.250926CV-VT&QLPT. Kế hoạch khảo sát hệ thống AFC.md"
BB_DUY_TAN = PROCESSED / "Biên bản thiết bị DC ở Duy Tân.md"
BB_ID = "e2311c730de842ef3c56314f98f4250e"  # doc_id của BB_DUY_TAN
SYNONYM_DICT = ROOT / "tests" / "fixtures" / "synonym_dict.json"  # đóng băng: không phụ thuộc data/ (gitignore)
ABBREV = AbbreviationDictionary.load(SYNONYM_DICT)
KEY = "test-key"  # khóa API giả của cổng


def make_doc(pages: List[str], name: str = "tai_lieu.pdf", doc_id: str = "a" * 32, path: str = "") -> SourceDocument:
    return SourceDocument(
        doc_id=doc_id,
        source_file=name,
        source_path=path or f"D:/kho/{name}",
        title=name.rsplit(".", 1)[0],
        pages=[Page(i + 1, "DIRECT_TEXT", text) for i, text in enumerate(pages)],
    )


class FakeLLM:
    """LLM là dịch vụ HTTP bên ngoài: thay bằng bản ghi lại prompt và trả lời theo kịch bản."""

    def __init__(self, reply: str = "Trả lời [1].", external: bool = False):
        self.reply = reply
        self.external = external
        self.calls: List[Tuple[str, str]] = []

    def complete(self, system: str, user: str, max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> str:
        self.calls.append((system, user))
        return self.reply(user) if callable(self.reply) else self.reply

    def stream(self, system: str, user: str, max_tokens: Optional[int] = None, temperature: Optional[float] = None):
        text = self.complete(system, user, max_tokens, temperature)
        for i in range(0, len(text), 7):
            yield text[i:i + 7]


@pytest.fixture
def store(tmp_path) -> SQLiteStore:
    return SQLiteStore(tmp_path / "index.sqlite")


@pytest.fixture
def indexed_store(store) -> SQLiteStore:
    chunker = StructuredChunker()
    for path in (CV_916, BB_DUY_TAN):
        doc, parents, chunks = chunker.chunk_file(path)
        store.upsert_document(doc, parents, chunks)
    return store


# ---------------------------------------------------------------- dùng chung cho test bản đồ, nhiệm vụ, quan hệ, tệp
@pytest.fixture(scope="module")
def catalog():
    policy = load_policy(ROOT / "config" / "access", enabled=False)
    return load_catalog(ROOT / "config" / "map", policy.departments)


def put(store, doc_id: str, pages: List[str], **meta) -> DocRecord:
    doc = DocRecord(doc_id=doc_id, source_file=meta.pop("source_file", f"{doc_id[:6]}.pdf"),
                    source_path=meta.pop("source_path", f"D:/kho/{doc_id[:6]}.pdf"), title=meta.pop("title", "Văn bản giả"),
                    total_pages=len(pages), **meta)
    parents, chunks = [], []
    for i, text in enumerate(pages, 1):
        pid = f"{doc_id}-p{i}"
        parents.append(ParentSection(pid, doc_id, "", text, i, i))
        ctx = f"[{doc.so_hieu} | {doc.trich_yeu}]"
        chunks.append(Chunk(f"{doc_id}-c{i}", doc_id, pid, i, i, i, "", ctx, text, f"{ctx} {text}"))
    store.upsert_document(doc, parents, chunks)
    return doc


def ids(n: int) -> str:
    return f"{n:032x}"


def _content(resp) -> str:
    """Nội dung trả lời từ phản hồi /v1/chat/completions."""
    return resp.json()["choices"][0]["message"]["content"]
