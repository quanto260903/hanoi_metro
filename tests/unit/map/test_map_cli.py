"""Lệnh dòng lệnh bản đồ thực thể (python -m src.map): duyệt / từ chối viết tắt từ hỏi lại, gộp thực thể, thêm cách viết.
Kho, sổ chờ duyệt và từ điển đều là bản tạm; không chạm data/ thật."""

import json
import shutil
from types import SimpleNamespace

import pytest

import src.runtime
from src.config import settings
from src.map.__main__ import main
from src.map.build import build_map
from src.map.clarify import CHO_DUYET, DA_DUYET, THUC_THE, TU_CHOI, VIET_TAT, Resolution, TermReview
from src.map.lookup import alias_key
from src.store.base import NGUON_DUYET, Filters

from conftest import ROOT, ids, put

PERSON = "duyet@dshn.vn"


@pytest.fixture
def env(store, catalog, tmp_path, monkeypatch):
    put(store, ids(1), ["Kế hoạch bảo dưỡng đoàn tàu."], so_hieu="10/KH-ĐSHN", co_quan="SỞ XÂY DỰNG HÀ NỘI",
        kinh_gui=["Xí nghiệp Vận hành Tuyến 2A"], nam=2024)
    put(store, ids(2), ["Thông báo lịch họp."], so_hieu="11/TB-SXD", co_quan="SỞ XÂY DỰNG THÀNH PHỐ HÀ NỘI", nam=2024)
    build_map(store, store.list_documents(Filters(max_muc_mat=9))[0], catalog)
    review = TermReview(tmp_path / "ten_cho_duyet.sqlite")
    synonyms = tmp_path / "synonym_dict.json"
    shutil.copy(ROOT / "tests" / "fixtures" / "synonym_dict.json", synonyms)
    monkeypatch.setattr(settings.retrieval, "term_review_path", tmp_path / "ten_cho_duyet.sqlite")
    monkeypatch.setattr(settings.retrieval, "synonym_dict_path", synonyms)
    monkeypatch.setattr(src.runtime, "build_runtime", lambda: SimpleNamespace(store=store))
    return store, review, synonyms


def _alias_of(store, text):
    return dict(store.entity_aliases(NGUON_DUYET)).get(alias_key(text))


def _entries(path, abbr):
    return [e for e in json.loads(path.read_text(encoding="utf-8"))["entries"] if e.get("abbr") == abbr]


def test_approve_entity_term_writes_reviewed_alias(env):
    store, review, _ = env
    ma = review.record(Resolution("XNVH2A", THUC_THE, "don_vi:XN2", "Xí nghiệp 2A"), "a@dshn.vn")["ma"]
    assert _alias_of(store, "XNVH2A") is None
    assert main(["duyet-ten", ma, "--nguoi", PERSON]) == 0
    assert _alias_of(store, "XNVH2A") == "don_vi:XN2"
    item = review.get(ma)
    assert item["trang_thai"] == DA_DUYET and item["nguoi_duyet"] == PERSON


def test_approve_with_corrected_meaning_goes_to_dictionary_not_map(env):
    store, review, synonyms = env
    ma = review.record(Resolution("QZK", THUC_THE, "don_vi:XN2", "Xí nghiệp 2A"), "a@dshn.vn")["ma"]
    assert main(["duyet-ten", ma, "--nguoi", PERSON, "--nghia", "  quy trình khẩn  "]) == 0
    (entry,) = _entries(synonyms, "QZK")
    assert entry["expansions"] == ["quy trình khẩn"] and entry["approved"] is True
    assert _alias_of(store, "QZK") is None, "sửa thành nghĩa thì không được ghi thành tên thực thể"
    assert (review.get(ma)["loai"], review.get(ma)["dich"]) == (VIET_TAT, "quy trình khẩn")


def test_reject_changes_nothing_but_the_ledger(env):
    store, review, synonyms = env
    before = synonyms.read_bytes()
    ma = review.record(Resolution("QZK", VIET_TAT, "quy trình khẩn", "quy trình khẩn"), "a@dshn.vn")["ma"]
    assert main(["tu-choi-ten", ma, "--nguoi", PERSON, "--ly-do", "sai nghĩa"]) == 0
    assert review.get(ma)["trang_thai"] == TU_CHOI and synonyms.read_bytes() == before


def test_unknown_code_or_entity_leaves_item_pending(env):
    store, review, _ = env
    assert main(["duyet-ten", "khongco", "--nguoi", PERSON]) == 1
    ma = review.record(Resolution("XNVH2A", THUC_THE, "don_vi:XN2", "Xí nghiệp 2A"), "a@dshn.vn")["ma"]
    assert main(["duyet-ten", ma, "--nguoi", PERSON, "--thuc-the", "don_vi:KHONGCO"]) == 1
    assert review.get(ma)["trang_thai"] == CHO_DUYET and _alias_of(store, "XNVH2A") is None


def test_merge_and_add_alias_check_entities_exist(env):
    store, _, _ = env
    agencies = sorted(store.entities(loai=["co_quan"]))
    assert len(agencies) >= 2, agencies
    src, dst = agencies[:2]
    assert main(["gop", src, "don_vi:KHONGCO", "--nguoi", PERSON]) == 1
    assert src in store.entities([src]), "gộp vào thực thể không tồn tại: không đổi gì"
    assert main(["gop", src, dst, "--nguoi", PERSON]) == 0
    assert src not in store.entities([src]) and dst in store.entities([dst])
    assert main(["gop", src, dst, "--nguoi", PERSON]) == 1, "gộp lại lần hai báo lỗi, không làm hỏng dữ liệu"
    assert main(["them-ten", "don_vi:KHONGCO", "Tên lạ", "--nguoi", PERSON]) == 1
    assert main(["them-ten", dst, "Sở XD HN", "--nguoi", PERSON]) == 0 and _alias_of(store, "Sở XD HN") == dst
