"""Bản đồ thực thể trên MongoDB phải trả đúng như SQLite (dữ liệu giả). Bỏ qua nếu máy không có MongoDB."""

import uuid

import pytest

pymongo = pytest.importorskip("pymongo")

from src.map.bench import fake, fault_test, load_sqlite
from src.map.lookup import EntityMap
from src.store.base import NGUON_AI, NGUON_DUYET, NGUON_LUAT, DocEntity, Entity
from src.store.mongo_map import MongoMapStore
from src.store.sqlite import SQLiteStore


@pytest.fixture()
def stores(tmp_path):
    try:
        client = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=800)
        client.admin.command("ping")
    except Exception:
        pytest.skip("không có MongoDB trên máy")
    docs_fn, ents = fake(400, seed=3)
    sq = SQLiteStore(tmp_path / "m.sqlite")
    mg = MongoMapStore(client=client, db=f"hm_test_{uuid.uuid4().hex[:8]}")
    load_sqlite(sq, docs_fn(), ents)
    mg.load(docs_fn(), ents)
    yield sq, mg
    mg.drop()


def _n(d):
    return {k: sorted(v) for k, v in d.items()}


def test_same_answers(stores):
    sq, mg = stores
    assert sq.map_stats() == mg.map_stats()
    for eid in ("tuyen:T1", "du_an:DA2_1", "don_vi:P03", "co_quan:auto-0000001", "linh_vuc:LV05"):
        assert _n(sq.docs_for_entities([eid])) == _n(mg.docs_for_entities([eid]))
        assert _n(sq.docs_for_entities([eid], ["ban_hanh", "noi_nhan"])) == _n(mg.docs_for_entities([eid], ["ban_hanh", "noi_nhan"]))
        assert _n(sq.docs_for_entities([eid], phong=["P01"])) == _n(mg.docs_for_entities([eid], phong=["P01"]))
        assert sq.entity_doc_counts(eid) == mg.entity_doc_counts(eid)
    assert sq.docs_for_entities(["tuyen:T1"], phong=[]) == mg.docs_for_entities(["tuyen:T1"], phong=[]) == {}
    assert sorted(sq.entity_aliases()) == sorted(mg.entity_aliases())
    assert sorted(sq.find_entities("Sở giả 3")) == sorted(mg.find_entities("Sở giả 3")) == ["co_quan:auto-0000003"]
    q = "văn bản do Cơ quan giả 1 ban hành liên quan Tuyến thử 2"
    a, b = EntityMap(sq).scope(q), EntityMap(mg).scope(q)
    assert a.doc_ids == b.doc_ids


def test_writes_follow_same_rules(stores):
    sq, mg = stores
    doc = "gia00000005"
    for st in stores:
        st.set_doc_entities(doc, [DocEntity("tuyen:T3", "thuoc_tuyen", nguon=NGUON_DUYET)], NGUON_DUYET)
        st.set_doc_entities(doc, [DocEntity("tuyen:T3", "thuoc_tuyen")], NGUON_LUAT)      # không đè cạnh đã duyệt
        st.set_doc_entities(doc, [DocEntity("don_vi:P07", "chu_tri")], NGUON_AI)
        st.upsert_entities([Entity("co_quan:auto-9999999", "co_quan", "Cơ quan mới", aliases=["CQ mới"])])
        st.add_alias("Tên khác", "co_quan:auto-0000002", NGUON_DUYET, "a@x")
    key = lambda xs: sorted((e.entity_id, e.vai_tro, e.nguon) for e in xs)
    assert key(sq.doc_entities([doc])) == key(mg.doc_entities([doc]))
    assert ("tuyen:T3", "thuoc_tuyen", NGUON_DUYET) in key(mg.doc_entities([doc]))
    n = sq.prune_entities()
    assert n == mg.prune_entities() and n >= 1                     # gồm thực thể mới không có cạnh
    assert "co_quan:auto-9999999" not in mg.entities(["co_quan:auto-9999999"])
    sq.merge_entities("co_quan:auto-0000004", "co_quan:auto-0000002", "a@x")
    mg.merge_entities("co_quan:auto-0000004", "co_quan:auto-0000002", "a@x")
    assert _n(sq.docs_for_entities(["co_quan:auto-0000002"])) == _n(mg.docs_for_entities(["co_quan:auto-0000002"]))
    assert "co_quan:auto-0000004" not in mg.entities(["co_quan:auto-0000004"])
    assert sorted(sq.find_entities("Tên khác")) == sorted(mg.find_entities("Tên khác"))


def test_interrupted_merge(stores):
    sq, mg = stores
    r = fault_test(sq, mg, "co_quan:auto-0000006", "co_quan:auto-0000008")
    assert r["sqlite_sau_loi"] == r["truoc"]                      # giao dịch: không đổi gì
    assert r["mongo_sau_loi"] != r["truoc"]                       # không giao dịch: dở dang
    assert r["mongo_sau_loi"]["nguon_con_hieu_luc"] is True
