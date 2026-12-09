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
