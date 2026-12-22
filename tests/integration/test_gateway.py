import re
import json

import pytest
from starlette.testclient import TestClient

from src.agent.assistant import DocumentAssistant
from src.agent.prompts import OUT_OF_SCOPE_REPLY
from src.config import AgentConfig
from src.gateway.server import (ASK_WHICH_DOCUMENT, GREETING_REPLY, THANKS_REPLY, Turn, create_app, history_text,
                                search_query_for)
from src.indexing.indexer import Blocklist
from src.retrieval.engine import SearchEngine

from conftest import ABBREV, BB_ID, KEY, FakeLLM, _content


def _client(store, reply="Cisco Switch N3K93180 bị hỏng [1].", external=False, blocked=(), blocklist=None):
    llm = FakeLLM(reply, external=external)
    guard = (blocklist or Blocklist(set(blocked))).assert_allowed
    assistant = DocumentAssistant(SearchEngine(store, [store], ABBREV), store, llm, AgentConfig(), outbound_guard=guard)
    return TestClient(create_app(lambda: assistant, KEY)), llm


def _ask(client, text, model="hanoi-metro-hoi-dap", stream=False, history=()):
    messages = [{"role": r, "content": c} for r, c in history] + [{"role": "user", "content": text}]
    return client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
                       json={"model": model, "messages": messages, "stream": stream})


def test_rejects_missing_or_wrong_key(indexed_store):
    client, _ = _client(indexed_store)
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer sai"}).status_code == 401
    models = client.get("/v1/models", headers={"Authorization": f"Bearer {KEY}"}).json()["data"]
    assert {m["id"] for m in models} == {"hanoi-metro-hoi-dap", "hanoi-metro-tom-tat", "hanoi-metro-soan-thao"}


def test_question_uses_exactly_one_llm_call_and_appends_sources(indexed_store):
    client, llm = _client(indexed_store)
    text = _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert len(llm.calls) == 1
    assert text.startswith("Cisco Switch N3K93180 bị hỏng [1].")
    assert "- [1] Biên bản thiết bị DC ở Duy Tân.pdf, trang 1–2" in text


def test_streaming_follows_openai_sse_format(indexed_store):
    client, _ = _client(indexed_store)
    resp = _ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?", stream=True)
    events = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    joined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert "Cisco Switch" in joined and "**Nguồn:**" in joined


def test_commands_route_to_summary_and_listing(indexed_store):
    client, llm = _client(indexed_store, reply="Tóm tắt nội dung.")
    text = _content(_ask(client, "/tomtat 916/CV-VT&QLPT ngắn"))
    assert text.startswith("### Tóm tắt: CV 916/CV-VT&QLPT") and "3–5 câu" in llm.calls[0][1]
    listing = _content(_ask(client, "/lietke biên bản năm 2026"))
    assert "| 1 | — | 09/10/2026 | BB |" in listing and len(llm.calls) == 1


def test_report_model_detects_type_and_cited_document(indexed_store):
    client, llm = _client(indexed_store, reply="## 1. Căn cứ\nNội dung [1].")
    text = _content(_ask(client, "Tờ trình xin kinh phí khảo sát AFC theo 916/CV-VT&QLPT", model="hanoi-metro-soan-thao"))
    assert "<b>TỜ TRÌNH</b>" in text and "4. Kiến nghị" in llm.calls[0][1]
    assert "916.250926CV-VT&QLPT" in text


def test_chat_model_routes_natural_summary_and_draft_requests(indexed_store):
    """Model hỏi đáp: "tóm tắt…", "soạn…" đi vào chức năng tương ứng như /tomtat, /baocao; "tìm tờ trình…" vẫn tra cứu."""
    client, llm = _client(indexed_store, reply="## 1. Căn cứ\nNội dung [1].")
    summary = _content(_ask(client, "Tóm tắt giúp tôi công văn 916/CV-VT&QLPT thật ngắn"))
    assert summary.startswith("### Tóm tắt: CV 916/CV-VT&QLPT") and "3–5 câu" in llm.calls[-1][1]
    draft = _content(_ask(client, "Bạn ơi, soạn cho tôi tờ trình xin kinh phí khảo sát AFC"))
    assert "<b>TỜ TRÌNH</b><br><b>xin kinh phí khảo sát AFC</b>" in draft and "4. Kiến nghị" in llm.calls[-1][1]
    found = _content(_ask(client, "Tìm tờ trình về khảo sát AFC"))
    assert "<b>TỜ TRÌNH</b>" not in found and "**Nguồn:**" in found
    assert "soạn PHẦN NỘI DUNG" not in llm.calls[-1][0], "câu tìm văn bản không bị đưa sang soạn thảo"
    assert len(llm.calls) == 3


def test_summary_without_document_uses_previous_turn_or_asks(indexed_store):
    client, llm = _client(indexed_store, reply="Tóm tắt nội dung.")
    asked = _content(_ask(client, "tóm tắt giúp tôi"))
    assert asked == ASK_WHICH_DOCUMENT and llm.calls == []
    previous = [("user", "Công văn nào nói về thiết bị hỏng?"), ("assistant", "Xem công văn 916/CV-VT&QLPT [1].")]
    text = _content(_ask(client, "tóm tắt văn bản đó", history=previous))
    assert text.startswith("### Tóm tắt: CV 916/CV-VT&QLPT")


def test_out_of_scope_draft_request_is_refused(indexed_store):
    client, llm = _scoped_client(indexed_store, FakeScope(outside=("bài thơ",)))
    assert _content(_ask(client, "Viết cho tôi một bài thơ về mùa thu")) == OUT_OF_SCOPE_REPLY and llm.calls == []


def test_intent_router_can_be_switched_off(indexed_store):
    llm = FakeLLM("Trả lời [1].")
    assistant = DocumentAssistant(SearchEngine(indexed_store, [indexed_store], ABBREV), indexed_store, llm,
                                  AgentConfig(intent_router=False), outbound_guard=Blocklist(set()).assert_allowed)
    client = TestClient(create_app(lambda: assistant, KEY))
    text = _content(_ask(client, "Tóm tắt công văn 916/CV-VT&QLPT"))
    assert not text.startswith("### Tóm tắt") and "**Nguồn:**" in text


def test_external_llm_refuses_blocked_documents(indexed_store):
    client, llm = _client(indexed_store, external=True, blocked=[BB_ID])
    text = _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert llm.calls == []
    assert "dấu chỉ độ mật" in text


def test_external_llm_refused_when_blocklist_not_configured(indexed_store):
    unconfigured = Blocklist(set(), configured=False, problem="chưa đặt BLOCKLIST_DIR")
    client, llm = _client(indexed_store, external=True, blocklist=unconfigured)
    text = _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert llm.calls == []
    assert "BLOCKLIST_DIR" in text
    # LLM chạy nội bộ (không ra ngoài) vẫn trả lời bình thường
    client, llm = _client(indexed_store, external=False, blocklist=unconfigured)
    assert "[1]" in _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?")) and len(llm.calls) == 1


def test_short_follow_up_reuses_previous_question_for_search():
    turns = [Turn("user", "Thiết bị nào tại DC Duy Tân bị hỏng?"), Turn("assistant", "Cisco Switch [1]."), Turn("user", "còn thiết bị nào khác?")]
    assert search_query_for(turns).startswith("Thiết bị nào tại DC Duy Tân bị hỏng?")
    assert search_query_for([Turn("user", "Tờ trình 485/TT-KHDA")]) == "Tờ trình 485/TT-KHDA"
    # câu dài nhưng có đại từ chỉ văn bản trước → vẫn ghép; câu dài không đại từ, hoặc tự nêu số hiệu → không ghép
    prev = [Turn("user", "Văn bản nào thay thế 10/QĐ-ĐSHN?"), Turn("assistant", "Bảng quan hệ.")]
    long_ref = "vậy thì quyết định đó căn cứ vào những văn bản nào vậy?"
    assert search_query_for(prev + [Turn("user", long_ref)]).startswith("Văn bản nào thay thế 10/QĐ-ĐSHN?")
    new_topic = "cho tôi danh sách biên bản kiểm tra thiết bị tại depot Phú Lương năm 2026"
    assert search_query_for(prev + [Turn("user", new_topic)]) == new_topic
    assert search_query_for(prev + [Turn("user", "nó và 20/QĐ-ĐSHN khác nhau thế nào?")]).startswith("nó")


@pytest.mark.parametrize("text", ["hello", "Xin chào!", "chào bạn nhé", "HI", "Cảm ơn bạn nhiều", "ok", "bạn là ai?",
                                  "Bạn làm được gì"])
def test_small_talk_is_answered_without_search_or_llm(indexed_store, text):
    client, llm = _client(indexed_store, reply="Không được gọi [1].")
    reply = _content(_ask(client, text))
    assert llm.calls == [] and "**Nguồn:**" not in reply
    assert ".pdf" not in reply                             # không trích văn bản nào


class FakeScope:
    """Thay bộ định tuyến theo nghĩa (đo thật ở src/eval/scope_eval.py): ghi lại câu được xét, chặn câu có chữ đánh dấu."""
    def __init__(self, outside=("thời tiết", "thủ đô")):
        self.outside, self.seen = outside, []

    def inside(self, text):
        self.seen.append(text)
        return not any(w in text.lower() for w in self.outside)


def _scoped_client(store, scope):
    llm = FakeLLM("Tài liệu hiện có không đề cập [1].")
    assistant = DocumentAssistant(SearchEngine(store, [store], ABBREV), store, llm, AgentConfig(),
                                  outbound_guard=Blocklist(set()).assert_allowed, scope=scope)
    return TestClient(create_app(lambda: assistant, KEY)), llm


def test_out_of_scope_question_is_refused_politely_without_search_or_llm(indexed_store):
    """Ca người dùng gặp 10/12: "hello" rồi "thời tiết hôm nay thế nào" → trước đây "tài liệu không có thông tin"."""
    scope = FakeScope()
    client, llm = _scoped_client(indexed_store, scope)
    hello = [("user", "hello"), ("assistant", GREETING_REPLY)]
    reply = _content(_ask(client, "thời tiết hôm nay thế nào", history=hello))
    assert reply == OUT_OF_SCOPE_REPLY and llm.calls == []
    assert scope.seen == ["thời tiết hôm nay thế nào"]      # không ghép với "hello"
    # hỏi ngoài lề ngay sau một câu tra cứu: xét câu hiện tại, không xét câu đã ghép với câu tra cứu trước
    real = [("user", "Thiết bị nào tại DC Duy Tân bị hỏng?"), ("assistant", "Cisco Switch [1].")]
    assert _content(_ask(client, "thời tiết hôm nay thế nào", history=real)) == OUT_OF_SCOPE_REPLY
    # câu trong phạm vi và câu có số hiệu vẫn đi tìm như thường
    assert "**Nguồn:**" in _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?")) and len(llm.calls) == 1
    scope.seen.clear()
    _ask(client, "thời tiết trong công văn 916/CV-VT&QLPT")
    assert scope.seen == [] and len(llm.calls) == 2


def test_answer_prompt_tells_llm_how_to_refuse_what_slips_through(indexed_store):
    client, llm = _scoped_client(indexed_store, FakeScope(outside=()))
    _ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?")
    assert OUT_OF_SCOPE_REPLY in llm.calls[0][0]


def test_off_topic_turns_are_not_glued_to_the_next_question():
    hello = [Turn("user", "hello"), Turn("assistant", GREETING_REPLY)]
    assert search_query_for(hello + [Turn("user", "thiết bị nào bị hỏng?")]) == "thiết bị nào bị hỏng?"
    assert "Ví dụ" not in history_text(hello + [Turn("user", "thiết bị nào bị hỏng?")])
    assert "Nhiệm vụ được giao" not in history_text(hello + [Turn("user", "thiết bị nào bị hỏng?")])
    # lượt ngoài lề nhận ra qua câu đáp cố định trong lịch sử (gateway không giữ trạng thái)
    weather = [Turn("user", "thời tiết hôm nay thế nào"), Turn("assistant", OUT_OF_SCOPE_REPLY)]
    assert search_query_for(weather + [Turn("user", "còn thiết bị nào khác?")]) == "còn thiết bị nào khác?"
    # câu hỏi thật trước lời cảm ơn vẫn được ghép
    real = [Turn("user", "Thiết bị nào tại DC Duy Tân bị hỏng?"), Turn("assistant", "Cisco [1].")]
    turns = real + [Turn("user", "cảm ơn"), Turn("assistant", THANKS_REPLY), Turn("user", "còn thiết bị nào khác?")]
    assert search_query_for(turns).startswith("Thiết bị nào tại DC Duy Tân bị hỏng?")


def test_greeting_with_a_real_question_still_searches(indexed_store):
    client, llm = _client(indexed_store)
    reply = _content(_ask(client, "Chào bạn, thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert len(llm.calls) == 1 and "**Nguồn:**" in reply


def test_answer_without_citation_or_overlap_lists_no_sources(indexed_store):
    """LLM không trích [n] và câu trả lời không trùng từ nào với nguồn → không liệt kê nguồn (trước đây liệt kê tất cả)."""
    client, llm = _client(indexed_store, reply="Rất tiếc, mình chưa hiểu ý bạn, bạn nói rõ hơn được không?")
    reply = _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert len(llm.calls) == 1 and "**Nguồn:**" not in reply
    # câu trả lời thật quên ghi [n]: vẫn giữ đúng nguồn có nội dung trùng, không kéo theo văn bản không liên quan
    client, _ = _client(indexed_store, reply="Theo biên bản kiểm đếm thiết bị ngày 9/10/2026 tại Trung tâm dữ liệu "
                                             "DC số 17 Duy Tân, các thiết bị đã được kiểm đếm.")
    reply = _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert "Biên bản thiết bị DC ở Duy Tân.pdf" in reply and "916.250926" not in reply


def test_help_message_without_llm(indexed_store):
    client, llm = _client(indexed_store)
    assert "/tomtat" in _content(_ask(client, "/help")) and llm.calls == []


@pytest.mark.parametrize("bad", [None, []])
def test_empty_messages_return_help(indexed_store, bad):
    client, _ = _client(indexed_store)
    resp = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"}, json={"messages": bad})
    assert "Trợ lý tài liệu Hanoi Metro" in _content(resp)


def test_rate_limit_is_reported_clearly(indexed_store):
    from src.agent.llm import LLMError

    class QuotaLLM(FakeLLM):
        def stream(self, *args, **kwargs):
            raise LLMError("llm_rate_limited", "429 free tier, key=secret")
            yield ""

    llm = QuotaLLM()
    assistant = DocumentAssistant(SearchEngine(indexed_store, [indexed_store], ABBREV), indexed_store, llm, AgentConfig())
    client = TestClient(create_app(lambda: assistant, KEY))
    text = _content(_ask(client, "Thiết bị nào tại DC Duy Tân?"))
    assert "hạn mức gọi API" in text and "secret" not in text


def test_token_limit_parameter_matches_provider():
    from src.agent.llm import token_limit_kwargs
    assert token_limit_kwargs("https://api.openai.com/v1", 100) == {"max_completion_tokens": 100}
    assert token_limit_kwargs("https://generativelanguage.googleapis.com/v1beta/openai/", 100) == {"max_tokens": 100}
    assert token_limit_kwargs("http://127.0.0.1:11434/v1", 100) == {"max_tokens": 100}


# ---------------------------------------------------------------- mở tài liệu gốc từ trích dẫn
from dataclasses import replace as _replace
import html
from urllib.parse import parse_qs, urlsplit

from src.gateway.documents import DocumentLinks, first_page


def _linked_client(store, tmp_path, blocked=()):
    pdf = tmp_path / "goc" / "Biên bản thiết bị DC ở Duy Tân.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(b"%PDF-1.4 test")
    doc = store.get_documents([BB_ID])[BB_ID]
    with store._conn() as c:  # chỉ đổi đường dẫn file gốc của văn bản mẫu sang file tạm
        import json as _json
        c.execute("UPDATE documents SET meta_json=? WHERE doc_id=?",
                  (_json.dumps(_replace(doc, source_path=str(pdf)).to_dict(), ensure_ascii=False), BB_ID))
    links = DocumentLinks.create("bi-mat", "http://127.0.0.1:8766", [tmp_path / "goc"], Blocklist(set(blocked)).is_blocked)
    assistant = DocumentAssistant(SearchEngine(store, [store], ABBREV), store, FakeLLM("Cisco Switch N3K93180 bị hỏng [1]."),
                                  AgentConfig(), outbound_guard=Blocklist(set()).assert_allowed, linker=links.url)
    return TestClient(create_app(lambda: assistant, KEY, links)), links


def test_sources_link_to_original_file_at_cited_page(indexed_store, tmp_path):
    client, links = _linked_client(indexed_store, tmp_path)
    text = _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?"))
    url = re.search(r"\]\((http://127\.0\.0\.1:8766/tai-lieu/[^)]+)\)", text).group(1)
    assert f"/tai-lieu/{BB_ID}/" in url and "#page=" in url and " " not in url
    parts = urlsplit(url)
    # liên kết mở trang xem: tên tab = số hiệu + tên file (Title bên trong nhiều PDF lỗi bảng mã TCVN3)
    page = client.get(f"{parts.path}?{parts.query}")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    doc = indexed_store.get_documents([BB_ID])[BB_ID]
    title = re.search(r"<title>(.*?)</title>", page.text).group(1)
    want = "Biên bản thiết bị DC ở Duy Tân.pdf"
    assert html.unescape(title) == (f"{doc.so_hieu} – {want}" if doc.so_hieu else want)
    csp = page.headers["content-security-policy"]
    nonce = re.search(r"'nonce-([^']+)'", csp).group(1)
    assert f'<script nonce="{nonce}">' in page.text and "location.hash" in page.text, "giữ #page=N của liên kết"
    assert page.headers["referrer-policy"] == "no-referrer" and "no-store" in page.headers["cache-control"]
    # khung nhúng trỏ tới file gốc với cùng chữ ký + raw=1: trả nguyên byte
    raw = html.unescape(re.search(r'data-src="([^"]+)"', page.text).group(1))
    assert raw.startswith("?") and f"k={parse_qs(parts.query)['k'][0]}" in raw and raw.endswith("raw=1")
    resp = client.get(f"{parts.path}{raw}")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/pdf")
    assert resp.headers["content-disposition"].startswith("inline")
    assert resp.content == b"%PDF-1.4 test"


def test_raw_file_still_checks_signature(indexed_store, tmp_path):
    """?raw=1 không mở được bằng chữ ký sai: mỗi lần tải file gốc đều kiểm lại như liên kết chính."""
    client, links = _linked_client(indexed_store, tmp_path)
    assert client.get(f"/tai-lieu/{BB_ID}/x.pdf?k=sai&raw=1").status_code == 403
    assert client.get(f"/tai-lieu/{BB_ID}/x.pdf?raw=1").status_code == 403
    assert client.get(f"/tai-lieu/{BB_ID}/x.pdf?k={links.sign(BB_ID)}&raw=1").content == b"%PDF-1.4 test"


def test_viewer_page_escapes_document_names():
    from src.gateway.documents import viewer_page
    page = viewer_page('<script>alert(1)</script> "x"', '?k=a&raw=1', "n0")
    assert "<script>alert" not in page and "&lt;script&gt;" in page and "&quot;x&quot;" in page
    assert "<header" not in page, "không có thanh tên phía trên khung PDF"
    assert 'data-src="?k=a&amp;raw=1"' in page


def test_document_link_requires_valid_signature(indexed_store, tmp_path):
    client, links = _linked_client(indexed_store, tmp_path)
    assert client.get(f"/tai-lieu/{BB_ID}/x.pdf?k=sai").status_code == 403
    assert client.get(f"/tai-lieu/{BB_ID}/x.pdf").status_code == 403
    other = "0" * 32  # chữ ký đúng nhưng văn bản không có trong chỉ mục
    assert client.get(f"/tai-lieu/{other}/x.pdf?k={links.sign(other)}").status_code == 404
    assert client.get(f"/tai-lieu/..%2F..%2Fsecret/x.pdf?k=x").status_code in (403, 404)


def test_blocked_document_cannot_be_opened_even_with_old_link(indexed_store, tmp_path):
    client, links = _linked_client(indexed_store, tmp_path, blocked=(BB_ID,))
    assert client.get(f"/tai-lieu/{BB_ID}/x.pdf?k={links.sign(BB_ID)}").status_code == 403


def test_file_outside_allowed_roots_is_not_served(indexed_store, tmp_path):
    client, _ = _linked_client(indexed_store, tmp_path)
    links = DocumentLinks.create("bi-mat", "http://h", [tmp_path / "khac"], lambda _: False)
    status, path, _ = links.resolve(indexed_store, BB_ID, links.sign(BB_ID))
    assert status == 404 and path is None


def test_index_built_on_windows_opens_file_through_path_map(indexed_store, tmp_path):
    """Chỉ mục ghi đường dẫn Windows "D:\\40GB\\…"; máy chủ chép kho sang thư mục khác và đặt DOC_PATH_MAP."""
    from src.gateway.documents import parse_path_map
    pdf = tmp_path / "goc" / "VP" / "Biên bản.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"%PDF-1.4 test")
    doc = indexed_store.get_documents([BB_ID])[BB_ID]
    with indexed_store._conn() as c:
        import json as _json
        c.execute("UPDATE documents SET meta_json=? WHERE doc_id=?",
                  (_json.dumps(_replace(doc, source_path="D:\\40GB\\VP\\Biên bản.pdf").to_dict(), ensure_ascii=False),
                   BB_ID))
    mapping = [(old, tmp_path / new) for old, new in parse_path_map("d:/40gb=goc; ;sai")]
    links = DocumentLinks.create("bi-mat", "http://h", [tmp_path / "goc"], lambda _: False, mapping)
    status, path, _ = links.resolve(indexed_store, BB_ID, links.sign(BB_ID))
    assert status == 200 and path == pdf.resolve()
    assert links.local_path("D:/40GBX/a.pdf") != (tmp_path / "goc" / "X" / "a.pdf").resolve()  # chỉ khớp trọn tên thư mục
    no_map = DocumentLinks.create("bi-mat", "http://h", [tmp_path / "goc"], lambda _: False)
    assert no_map.resolve(indexed_store, BB_ID, no_map.sign(BB_ID))[0] == 404


def test_long_file_name_resolves_through_rename_table(tmp_path):
    from src.gateway.documents import RENAME_FILE
    goc = tmp_path / "goc" / "CV ĐI"
    goc.mkdir(parents=True)
    (goc / "Rất dài~.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "goc" / RENAME_FILE).write_text("tên_rút_gọn\ttên_gốc\nCV ĐI/Rất dài~.pdf\tCV ĐI/Rất dài thật dài.pdf\n",
                                                 encoding="utf-8")
    links = DocumentLinks.create("bi-mat", "http://h", [tmp_path / "goc"], lambda _: False, [("D:/40GB", tmp_path / "goc")])
    assert links.local_path("D:\\40GB\\CV ĐI\\Rất dài thật dài.pdf") == (goc / "Rất dài~.pdf").resolve()
    assert links.local_path("D:/40GB/CV ĐI/khác.pdf") == (goc / "khác.pdf").resolve()      # không có trong bảng: giữ nguyên
    from src.gateway.documents import _is_file
    assert _is_file(goc / ("dài" * 200 + ".pdf")) is False        # tên vượt giới hạn hệ điều hành: không ném lỗi


def test_links_disabled_without_secret_keep_plain_citations(indexed_store):
    assert DocumentLinks.create("", "http://h", [], lambda _: False) is None
    client, _ = _client(indexed_store)
    text = _content(_ask(client, "Thiết bị nào tại DC Duy Tân bị hỏng?"))
    assert "/tai-lieu/" not in text and "Duy Tân" in text


def test_first_page_parsing():
    assert first_page("3–5") == 3 and first_page("12") == 12 and first_page("") == 1


def test_refuses_to_start_on_network_without_api_key(monkeypatch):
    """Mở ra mạng (0.0.0.0) mà không có GATEWAY_API_KEY: từ chối khởi động, không dựng runtime."""
    import sys
    import pytest
    from src.config import settings
    from src.gateway import server
    monkeypatch.setattr(settings.agent, "gateway_api_key", "")
    monkeypatch.setattr(sys, "argv", ["server", "--host", "0.0.0.0", "--port", "8799"])
    monkeypatch.setattr("src.runtime.build_runtime", lambda: (_ for _ in ()).throw(AssertionError("không được dựng runtime")))
    with pytest.raises(SystemExit) as e:
        server.main()
    assert e.value.code == 2


def test_history_keeps_source_names_and_pages_without_links():
    from src.gateway.server import prior_documents
    answer = ("Có báo cáo về AI [1].\n\n**Nguồn:**\n- [1] [752/BC\\-SXD – Bao cao \\(1\\).pdf, trang 3–4]"
              "(http://x/tai-lieu/abc123/Bao%20cao.pdf?u=a&e=1&k=bimat#page=3)\n- [2] Khac.pdf, trang 7")
    turns = [Turn("user", "có báo cáo AI không"), Turn("assistant", answer), Turn("user", "ở trang bao nhiêu")]
    text = history_text(turns)
    assert "nguồn 1: 752/BC-SXD – Bao cao (1).pdf, trang 3–4; nguồn 2: Khac.pdf, trang 7" in text
    assert "http" not in text and "bimat" not in text and "[1]" not in text
    assert prior_documents(turns) == ["abc123"]
    assert prior_documents(turns[:1]) == []
