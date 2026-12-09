"""Kho SQLite (src/store/sqlite.py) kiểm tra trực tiếp, không qua bộ tìm kiếm hay bản đồ."""
from src.store.base import AccessScope, Filters

from conftest import ids, put


def _count(store, table: str, doc_id: str) -> int:
    with store._conn() as c:
        return c.execute(f"SELECT COUNT(*) FROM {table} WHERE doc_id = ?", (doc_id,)).fetchone()[0]


def test_reindexing_replaces_document_and_delete_removes_everything(store):
    put(store, ids(1), ["trang một", "trang hai"], so_hieu="12/QĐ-ĐSHN")
    put(store, ids(1), ["chỉ còn một trang"], so_hieu="12/QĐ-ĐSHN")
    assert _count(store, "chunks", ids(1)) == 1 and _count(store, "parents", ids(1)) == 1
    assert store.indexed_version(ids(1)) is not None
    assert store.term_in_corpus("chỉ còn một trang") and not store.term_in_corpus("trang hai")

    store.delete_document(ids(1))
    assert store.get_document(ids(1)) is None and store.indexed_version(ids(1)) is None
    assert all(_count(store, t, ids(1)) == 0 for t in ("chunks", "parents", "chunk_codes", "documents"))
    assert not store.term_in_corpus("chỉ còn một trang")


def test_document_number_lookup_ignores_spacing_and_case(store):
    put(store, ids(1), ["nội dung"], so_hieu="916/CV-VT&QLPT")
    found = store.find_documents_by_code("916 / cv-vt&qlpt")
    assert [d.doc_id for d in found] == [ids(1)]


def test_access_scope_hides_unlabelled_and_other_departments(store):
    put(store, ids(1), ["bảo dưỡng thang cuốn"])        # nhãn KT
    put(store, ids(2), ["bảo dưỡng thang cuốn"])        # nhãn TC
    put(store, ids(3), ["bảo dưỡng thang cuốn"])        # chưa gán nhãn
    store.set_access_labels(ids(1), ["KT"])
    store.set_access_labels(ids(2), ["TC"])

    def visible(scope):
        docs, total = store.list_documents(Filters(access=scope))
        assert total == len(docs)
        return {d.doc_id for d in docs}

    assert visible(None) == {ids(1), ids(2), ids(3)}                       # không giới hạn
    assert visible(AccessScope(phong=frozenset({"KT"}))) == {ids(1)}       # chỉ phòng của mình, không lọt văn bản chưa nhãn
    assert visible(AccessScope(doc_ids=frozenset({ids(3)}))) == {ids(3)}   # được cấp riêng
    assert visible(AccessScope()) == set()                                 # phạm vi rỗng = chặn hết


def test_term_check_respects_access(store):
    put(store, ids(1), ["hệ thống SCADA tuyến 3"])
    store.set_access_labels(ids(1), ["KT"])
    assert store.term_in_corpus("SCADA", Filters(access=AccessScope(phong=frozenset({"KT"}))))
    assert not store.term_in_corpus("SCADA", Filters(access=AccessScope(phong=frozenset({"TC"}))))
