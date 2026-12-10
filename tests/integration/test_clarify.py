"""Hỏi lại viết tắt lạ (src.map.clarify): mọi văn bản ở đây là dữ liệu giả."""

import json

import pytest
from starlette.testclient import TestClient

from src.agent.assistant import DocumentAssistant
from src.config import AgentConfig
from src.gateway.server import create_app
from src.indexing.indexer import Blocklist
from src.map.build import build_map
from src.map.clarify import CHO_DUYET, DA_DUYET, MARKER, THUC_THE, TU_CHOI, VIET_TAT, Clarifier, TermReview
from src.map.lookup import EntityMap
from src.retrieval.engine import SearchEngine
from src.store.base import Filters
from src.text.abbrev import AbbreviationDictionary

from conftest import ROOT, FakeLLM, ids, put

KEY = "test-key"
ABBREV = AbbreviationDictionary.load(ROOT / "tests" / "fixtures" / "synonym_dict.json")
QUESTION = "Tìm cho tôi thông tin văn bản của XNVH2A"


@pytest.fixture
def mapped(store, catalog):  # noqa: F811
    put(store, ids(1), ["Kế hoạch bảo dưỡng đoàn tàu tại depot Phú Lương, mã KTX9."], so_hieu="10/KH-ĐSHN",
        co_quan="CÔNG TY TNHH MTV ĐƯỜNG SẮT HÀ NỘI", trich_yeu="Kế hoạch bảo dưỡng đoàn tàu Tuyến 2A",
        kinh_gui=["Xí nghiệp Vận hành Tuyến 2A"], nam=2024, loai_vb="KH")
    put(store, ids(2), ["Hồ sơ mật về hệ thống QZM7."], so_hieu="12/BC-ĐSHN", nam=2024, loai_vb="BC", muc_mat=1)
    build_map(store, store.list_documents(Filters(max_muc_mat=9))[0], catalog)
    return store


@pytest.fixture
def review(tmp_path):
    return TermReview(tmp_path / "ten_cho_duyet.json")


@pytest.fixture
def clarifier(mapped, review):
    return Clarifier(EntityMap(mapped), mapped, ABBREV, review, ignore=["PDF"])


def _xn2(store) -> str:
    return store.entities(["don_vi:XN2"])["don_vi:XN2"].ten_chuan


def _client(store, clarifier):
    llm = FakeLLM("Kế hoạch bảo dưỡng [1].")
    engine = SearchEngine(store, [store], ABBREV, entity_map=clarifier.entity_map)
    assistant = DocumentAssistant(engine, store, llm, AgentConfig(), outbound_guard=Blocklist(set()).assert_allowed)
    return TestClient(create_app(lambda: assistant, KEY, clarifier=clarifier)), llm


def _chat(client, *messages, email="a@hanoimetro.vn"):
    body = {"model": "hanoi-metro-hoi-dap", "messages": [{"role": r, "content": c} for r, c in messages]}
    resp = client.post("/v1/chat/completions", json=body,
                       headers={"Authorization": f"Bearer {KEY}", "x-user-email": email})
    return resp.json()["choices"][0]["message"]["content"]


def test_unknown_abbreviation_is_asked_back_with_close_entities(mapped, clarifier):
    client, llm = _client(mapped, clarifier)
    reply = _chat(client, ("user", QUESTION))
    assert reply.startswith(f"{MARKER} `XNVH2A`")
    assert f"1. **{_xn2(mapped)}**" in reply
    assert llm.calls == []                      # không tìm, không gọi LLM khi chưa hiểu câu hỏi


def test_picked_option_is_used_now_and_waits_for_review(mapped, clarifier, review):
    client, llm = _client(mapped, clarifier)
    ask = _chat(client, ("user", QUESTION))
    answer = _chat(client, ("user", QUESTION), ("assistant", ask), ("user", "1"))
    assert f"{_xn2(mapped)} (XNVH2A)" in llm.calls[-1][1]
    assert "cán bộ chuyên môn duyệt" in answer
    (item,) = review.items()
    assert (item["tu"], item["loai"], item["dich"], item["trang_thai"]) == ("XNVH2A", THUC_THE, "don_vi:XN2", CHO_DUYET)
    assert item["nguoi_xac_nhan"] == ["a@hanoimetro.vn"]
    assert "Tìm cho tôi" not in json.dumps(item, ensure_ascii=False)   # sổ không ghi nội dung câu hỏi

    # câu hỏi sau trong cùng cuộc trò chuyện: không hỏi lại, không ghi thêm vào sổ
    _chat(client, ("user", QUESTION), ("assistant", ask), ("user", "1"), ("assistant", answer),
          ("user", "XNVH2A có văn bản nào năm 2024?"))
    assert f"{_xn2(mapped)} (XNVH2A)" in llm.calls[-1][1]
    assert review.items()[0]["so_lan"] == 1


def test_confirmation_by_other_users_is_counted_not_applied(mapped, clarifier, review):
    client, _ = _client(mapped, clarifier)
    ask = _chat(client, ("user", QUESTION))
    for email in ("a@hanoimetro.vn", "b@hanoimetro.vn"):
        _chat(client, ("user", QUESTION), ("assistant", ask), ("user", "Xí nghiệp vận hành tuyến 2A"), email=email)
    (item,) = review.items()
    assert item["so_lan"] == 2 and item["nguoi_xac_nhan"] == ["a@hanoimetro.vn", "b@hanoimetro.vn"]
    assert _chat(client, ("user", QUESTION), email="c@hanoimetro.vn").startswith(MARKER)   # chưa duyệt: vẫn hỏi


def test_approved_entity_is_shared_and_rejected_is_not(mapped, clarifier, review):
    client, llm = _client(mapped, clarifier)
    ask = _chat(client, ("user", QUESTION))
    _chat(client, ("user", QUESTION), ("assistant", ask), ("user", "1"))
    item = review.items()[0]
    review.decide(item["ma"], TU_CHOI, "duyet@hanoimetro.vn")
    assert _chat(client, ("user", QUESTION), email="c@hanoimetro.vn").startswith(MARKER)
    review.decide(item["ma"], DA_DUYET, "duyet@hanoimetro.vn")
    reply = _chat(client, ("user", QUESTION), email="c@hanoimetro.vn")
    assert not reply.startswith(MARKER)
    assert f"{_xn2(mapped)} (XNVH2A)" in llm.calls[-1][1]


def test_free_text_meaning_and_skip(mapped, clarifier, review):
    client, llm = _client(mapped, clarifier)
    q = "Quy định về hệ thống PTQX là gì"
    ask = _chat(client, ("user", q))
    assert ask.startswith(f"{MARKER} `PTQX`")
    answer = _chat(client, ("user", q), ("assistant", ask), ("user", "là phần mềm theo dõi quãng xe"))
    assert "Đã hiểu “PTQX” là phần mềm theo dõi quãng xe" in answer
    item = review.items()[0]
    assert (item["loai"], item["dich"]) == (VIET_TAT, "phần mềm theo dõi quãng xe")
    turns = clarifier.handle([("user", q), ("assistant", ask), ("user", "là phần mềm theo dõi quãng xe")]).turns
    assert turns == [("user", "Quy định về hệ thống phần mềm theo dõi quãng xe (PTQX) là gì")]

    reply = _chat(client, ("user", q), ("assistant", ask), ("user", "bỏ qua"))
    assert "đúng chữ “PTQX”" in reply
    assert clarifier.handle([("user", q), ("assistant", ask), ("user", "bỏ qua")]).turns == [("user", q)]
    assert review.items()[0]["so_lan"] == 2 and len(review.items()) == 1


def test_unusable_short_reply_repeats_question(mapped, clarifier, review):
    client, llm = _client(mapped, clarifier)
    ask = _chat(client, ("user", QUESTION))
    assert _chat(client, ("user", QUESTION), ("assistant", ask), ("user", "7")) == ask
    assert llm.calls == [] and review.items() == []
    # "ok", "vâng"… khi đang được hỏi lại: không phải nghĩa của viết tắt, cũng không bị coi là lời chào → hỏi lại
    for reply in ("ok", "Vâng", "cảm ơn"):
        assert _chat(client, ("user", QUESTION), ("assistant", ask), ("user", reply)) == ask, reply
    assert review.items() == [], "lời đáp xã giao không được ghi vào sổ chờ duyệt"


def test_known_names_codes_and_corpus_words_are_not_asked(mapped, clarifier):
    for text in ("Văn bản của XN2A", "văn bản gửi XN 2A", "Tóm tắt 916/CV-VT&QLPT", "Hệ thống AFC",
                 "mã KTX9 ở đâu", "gửi file PDF", "Tuyến T3 năm 2024"):
        assert clarifier.handle([("user", text)]).ask == "", text


def test_corpus_check_respects_what_the_user_may_see(mapped, clarifier):
    assert mapped.term_in_corpus("QZM7", Filters(max_muc_mat=9))
    assert clarifier.handle([("user", "hệ thống QZM7")], filters=Filters(max_muc_mat=0)).ask.startswith(MARKER)


def test_approved_meaning_is_written_to_dictionary_and_loads(tmp_path):
    path = tmp_path / "synonym_dict.json"
    path.write_text((ROOT / "tests" / "fixtures" / "synonym_dict.json").read_text(encoding="utf-8"), encoding="utf-8")
    before = len(json.loads(path.read_text(encoding="utf-8"))["entries"])
    AbbreviationDictionary.add_approved(path, "PTQX", "phần mềm theo dõi quãng xe")
    AbbreviationDictionary.add_approved(path, "XN", "xí nghiệp")          # mục có sẵn chưa duyệt → duyệt
    d = AbbreviationDictionary.load(path)
    assert d.knows("PTQX") and d.knows("XN")
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert len(raw["entries"]) == before + 1 and raw["_note"]


def test_company_names_and_pasted_content_are_not_asked(clarifier):
    for text in ("Hợp đồng với Công ty SAMAN về bảo trì", "văn bản gửi CÔNG TY SAMAN ABE VIỆT NAM",
                 "nhà thầu ABE Co., Ltd đề nghị gì", "Liên danh QZX – KLM nộp hồ sơ chưa", "SAMAN JSC có văn bản nào"):
        assert clarifier.handle([("user", text)]).ask == "", text
    pasted = "Danh sách: " + " ".join(f"Dòng {i} SAMAN ABE QWX{i} trích yếu" for i in range(20))
    assert clarifier.handle([("user", pasted)]).ask == ""


def test_short_question_with_unknown_abbreviation_is_still_asked(clarifier):
    assert clarifier.handle([("user", "ABE có văn bản nào năm 2024?")]).ask.startswith(f"{MARKER} `ABE`")


def _confirm_many(path, n, who):
    from src.map.clarify import Resolution, TermReview
    r = TermReview(path)
    for _ in range(n):
        r.record(Resolution("XNVH2A", "thuc_the", "don_vi:XN2", "Xí nghiệp 2A"), who)


def test_review_ledger_counts_concurrent_writers_and_migrates_json(tmp_path):
    """Nhiều tiến trình cùng ghi (gateway + lệnh duyệt) không mất lượt đếm; sổ JSON cũ được chuyển sang SQLite."""
    import json
    import multiprocessing as mp
    from src.map.clarify import TermReview
    old = tmp_path / "ten_cho_duyet.json"
    old.write_text(json.dumps({"muc": [{"ma": "abc12345", "tu": "PKT", "loai": "viet_tat", "dich": "phòng kỹ thuật",
                                        "ten_dich": "phòng kỹ thuật", "trang_thai": "cho_duyet", "so_lan": 3,
                                        "nguoi_xac_nhan": ["a@vidu.vn"], "tao_luc": "2026-12-01 08:00"}]},
                              ensure_ascii=False), encoding="utf-8")
    review = TermReview(old)
    assert review.path.suffix == ".sqlite" and review.get("abc12345")["so_lan"] == 3
    assert review.get("abc12345")["nguoi_xac_nhan"] == ["a@vidu.vn"]
    procs = [mp.Process(target=_confirm_many, args=(str(review.path), 25, f"u{i}@vidu.vn")) for i in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    (item,) = [i for i in review.items() if i["tu"] == "XNVH2A"]
    assert item["so_lan"] == 100 and len(item["nguoi_xac_nhan"]) == 4
    assert review.decide(item["ma"], "da_duyet", "duyet@vidu.vn")["trang_thai"] == "da_duyet"
    assert "XNVH2A" in {k.upper() for k in review.approved()}


def _chat_model(client, model, *messages):
    body = {"model": model, "messages": [{"role": r, "content": c} for r, c in messages]}
    resp = client.post("/v1/chat/completions", json=body,
                       headers={"Authorization": f"Bearer {KEY}", "x-user-email": "a@hanoimetro.vn"})
    return resp.json()["choices"][0]["message"]["content"]


def test_listing_summary_and_drafting_also_ask_back_then_run_original_command(mapped, clarifier, review):
    client, llm = _client(mapped, clarifier)
    ask = _chat(client, ("user", "/lietke văn bản gửi XNVH2A"))
    assert ask.startswith(f"{MARKER} `XNVH2A`") and llm.calls == []
    listing = _chat(client, ("user", "/lietke văn bản gửi XNVH2A"), ("assistant", ask), ("user", "1"))
    assert "10/KH-ĐSHN" in listing and llm.calls == []                # chạy lại đúng lệnh /lietke với nghĩa đã chọn
    for model, q in (("hanoi-metro-tom-tat", "kế hoạch bảo dưỡng của XNVH2A"),
                     ("hanoi-metro-soan-thao", "báo cáo công tác bảo dưỡng của XNVH2A")):
        assert _chat_model(client, model, ("user", q)).startswith(f"{MARKER} `XNVH2A`")
    assert llm.calls == []
    assert _chat(client, ("user", "/tomtat 10/KH-ĐSHN")).startswith(f"{MARKER}") is False  # số hiệu không bị hỏi lại


def test_serial_numbers_are_codes_not_abbreviations():
    from src.map.clarify import looks_abbreviation
    assert not looks_abbreviation("N3K93180") and not looks_abbreviation("SN2024001")
    assert looks_abbreviation("XNVH2A") and looks_abbreviation("TTDHVK7") and looks_abbreviation("PKT")


class _RecordingVector:
    """Nhánh vector giả: ghi lại mọi lượt gọi."""
    name = "vector"

    def __init__(self):
        self.calls = []

    def search(self, query, filters, k):
        self.calls.append(query.text)
        return []

    def index(self, doc, chunks):
        pass


def test_abbreviation_lookup_never_uses_the_vector_branch(mapped, review):
    """Bất biến: tra viết tắt chỉ dùng khóa chính xác (bộ nhớ / SQL); vector chỉ dùng ở bước tìm, khi đã biết nghĩa."""
    vector = _RecordingVector()
    entity_map = EntityMap(mapped)
    clarifier = Clarifier(entity_map, mapped, ABBREV, review, ignore=["PDF"])
    engine = SearchEngine(mapped, [vector, mapped], ABBREV, entity_map=entity_map)
    assistant = DocumentAssistant(engine, mapped, FakeLLM("Trả lời [1]."), AgentConfig(),
                                  outbound_guard=Blocklist(set()).assert_allowed)
    client = TestClient(create_app(lambda: assistant, KEY, clarifier=clarifier))
    ask = _chat(client, ("user", QUESTION))
    assert ask.startswith(MARKER) and vector.calls == [], "hỏi lại (từ lạ) không được chạm nhánh vector"
    for text in ("Văn bản của XN2A", "Hệ thống AFC", "mã KTX9 ở đâu", "hệ thống QZM7"):   # tên, từ điển, có trong kho
        clarifier.handle([("user", text)], filters=Filters(max_muc_mat=9))
    assert vector.calls == []
    _chat(client, ("user", QUESTION), ("assistant", ask), ("user", "1"))
    assert vector.calls, "sau khi đã hiểu nghĩa, bước tìm (Bước 5) mới dùng vector"
