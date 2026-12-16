"""Nhánh vector: một câu hỏi tìm nhiều lượt cùng một câu thì chỉ mã hóa một lần."""
from qdrant_client import QdrantClient, models

from src.store.base import Filters, ParsedQuery
from src.store.vector import QdrantBranch


class _CountingEmbedder:
    dimension = 4

    def __init__(self):
        self.calls = 0

    def encode_query(self, text):
        self.calls += 1
        return [0.1, 0.2, 0.3, 0.4], models.SparseVector(indices=[1], values=[1.0])


def test_same_query_text_is_encoded_once():
    emb = _CountingEmbedder()
    branch = QdrantBranch(QdrantClient(location=":memory:"), emb, "khong_co")
    branch.client.create_collection(
        "khong_co",
        vectors_config={"dense": models.VectorParams(size=4, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    q = ParsedQuery(text="hạ tầng truyền dẫn")
    for f in (Filters(), Filters(doc_ids=["a"]), Filters()):
        branch.search(q, f, 5)
    assert emb.calls == 1
    branch.search(ParsedQuery(text="câu khác"), Filters(), 5)
    assert emb.calls == 2


# ---------------------------------------------------------------- bộ lọc quyền trên Qdrant (nhánh vector)
import pytest

from conftest import ids, put
from src.access.labels import cmd_sync_vector
from src.retrieval.engine import SearchEngine
from src.store.base import AccessScope
from src.text.abbrev import AbbreviationDictionary


class _FixedEmbedder:
    """Mọi đoạn và câu hỏi cùng một vector: kết quả chỉ còn phụ thuộc bộ lọc, đúng thứ cần kiểm."""
    dimension = 4

    def encode(self, texts):
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts], [models.SparseVector(indices=[1], values=[1.0]) for _ in texts]

    def encode_query(self, text):
        return [0.5, 0.5, 0.5, 0.5], models.SparseVector(indices=[1], values=[1.0])


LABELS = {1: ["KHDA"], 2: ["KHDA", "VP"], 3: ["BGD"], 4: []}      # 4: chưa gán nhãn


@pytest.fixture
def qdrant(store):
    branch = QdrantBranch(QdrantClient(location=":memory:"), _FixedEmbedder(), "thu")
    for n, phong in LABELS.items():
        doc = put(store, ids(n), [f"Văn bản thử số {n} về bảo dưỡng thang cuốn."], muc_mat=1 if n == 2 else 0)
        store.set_access_labels(ids(n), phong)
        branch.index(doc, store.get_document_chunks(ids(n)), phong)
    return branch


def _docs(branch, store, f):
    chunks = store.get_chunks([cid for cid, _ in branch.search(ParsedQuery(text="thang cuốn"), f, 20)])
    return {c.doc_id for c in chunks.values()}


def test_qdrant_filter_by_department_grant_and_secrecy(qdrant, store):
    everything = Filters(max_muc_mat=9)
    assert _docs(qdrant, store, everything) == {ids(1), ids(2), ids(3), ids(4)}
    khda = Filters(max_muc_mat=9, access=AccessScope(frozenset({"KHDA"})))
    assert _docs(qdrant, store, khda) == {ids(1), ids(2)}                  # văn bản chưa gán nhãn bị chặn
    granted = Filters(max_muc_mat=9, access=AccessScope(frozenset({"VP"}), frozenset({ids(3)})))
    assert _docs(qdrant, store, granted) == {ids(2), ids(3)}               # cấp riêng theo doc_id
    assert _docs(qdrant, store, Filters(max_muc_mat=9, access=AccessScope())) == set(), "phạm vi rỗng: không thấy gì"
    assert ids(2) not in _docs(qdrant, store, Filters(max_muc_mat=0, access=AccessScope(frozenset({"KHDA"}))))


def test_search_rechecks_store_labels_when_qdrant_payload_is_stale(qdrant, store):
    """Nhãn đổi trong kho mà payload Qdrant chưa đồng bộ (sự cố 09/12/2026): kết quả vector vẫn phải theo nhãn kho."""
    store.set_access_labels(ids(1), ["BGD"])                              # thu quyền KHDA, Qdrant vẫn ghi KHDA
    engine = SearchEngine(store, [qdrant], AbbreviationDictionary([]))
    khda = Filters(max_muc_mat=9, access=AccessScope(frozenset({"KHDA"})))
    assert ids(1) in _docs(qdrant, store, khda), "điều kiện thử: payload Qdrant đang cũ"
    found = {ev.doc.doc_id for ev in engine.search("thang cuốn", khda).evidence}
    assert ids(1) not in found and ids(2) in found


def test_sync_vector_reports_then_repairs_stale_payloads(qdrant, store):
    store.set_access_labels(ids(1), ["BGD"])                              # cho thêm phòng (KHDA) trong Qdrant
    store.set_access_labels(ids(4), ["VP"])                               # thiếu phòng trong Qdrant
    dry = cmd_sync_vector(store, qdrant)
    assert (dry["cho_them_phong"], dry["thieu_phong"], dry.get("da_ghi", 0)) == (1, 1, 0)
    assert qdrant.access_payloads()[ids(1)] == {"KHDA"}, "chạy thử không được ghi"
    done = cmd_sync_vector(store, qdrant, apply=True)
    assert done["da_ghi"] == 2 and qdrant.access_payloads()[ids(1)] == {"BGD"}
    assert cmd_sync_vector(store, qdrant)["khop"] == len(LABELS)


def test_idf_can_be_switched_on_existing_collection():
    from unittest.mock import MagicMock

    from qdrant_client import models

    from src.store.vector import QdrantBranch
    client, embedder = MagicMock(), MagicMock(engine="api")
    branch = QdrantBranch(client, embedder, "c")
    branch.set_idf(True)
    sent = client.update_collection.call_args.kwargs["sparse_vectors_config"]["sparse"]
    assert sent.modifier == models.Modifier.IDF
    branch.set_idf(False)
    assert client.update_collection.call_args.kwargs["sparse_vectors_config"]["sparse"].modifier == models.Modifier.NONE
    embedder.engine = "flag_embedding"
    with pytest.raises(ValueError):
        branch.set_idf(True)
