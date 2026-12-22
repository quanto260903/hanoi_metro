"""Cộng số tiền từ nhiều văn bản: LLM chỉ xếp loại, mã chương trình kiểm số và cộng."""
import json
from dataclasses import replace

import pytest

from src.agent.assistant import DocumentAssistant
from src.agent.totals import is_total_question
from src.config import AgentConfig
from src.indexing.models import Chunk, DocRecord, ParentSection
from src.retrieval.engine import SearchEngine
from src.store.base import AccessScope, Filters
from src.store.sqlite import SQLiteStore
from src.text.abbrev import AbbreviationDictionary
from tests.conftest import FakeLLM

ASK = "Tổng giá trúng thầu các gói với công ty Effect trong năm 2025 và 2026 là bao nhiêu?"


@pytest.fixture
def store(tmp_path):
    store = SQLiteStore(tmp_path / "i.sqlite")
    base = DocRecord(doc_id="", source_file="", source_path="", title="", total_pages=1)

    def put(n, so_hieu, loai, ngay, text, phong="KHDA"):
        doc = replace(base, doc_id=f"{n:032d}", source_file=f"{n}.pdf", title=f"{n}", so_hieu=so_hieu, loai_vb=loai,
                      ngay_ban_hanh=ngay, nam=int(ngay[:4]), trich_yeu="Phê duyệt kết quả chỉ định thầu")
        pid = f"{doc.doc_id}:p0"
        store.upsert_document(doc, [ParentSection(pid, doc.doc_id, "", text, 1, 1)], [Chunk(
            chunk_id=f"{doc.doc_id}:0", doc_id=doc.doc_id, parent_id=pid, seq=0, page_from=1, page_to=1, breadcrumb="", context="",
            text=text, search_text=text, codes=[], is_table=False, tokens=20)])
        store.set_access_labels(doc.doc_id, [phong])

    put(1, "325/QĐ-ĐSHN", "QĐ", "2025-03-11", "Công ty Effect. Giá trúng thầu: 1.878.822.000 đồng")
    put(2, "326/TB-ĐSHN", "TB", "2025-03-11", "Công ty Effect. Giá trúng thầu: 1.878.822.000 đồng")
    put(3, "704/QĐ-ĐSHN", "QĐ", "2026-03-26", "Công ty Effect. Giá trúng thầu: 471.074.000 đồng", phong="TCKT")
    put(4, "9/QĐ-ĐSHN", "QĐ", "2023-01-05", "Công ty Effect. Giá trúng thầu: 999.000.000 đồng")
    return store


def _plan(store, reply, filters=None):
    engine, llm = SearchEngine(store, [store], AbbreviationDictionary([])), FakeLLM(reply)
    return DocumentAssistant(engine, store, llm, AgentConfig()).plan_ask(ASK, filters), llm


def _by_code(wrong=None):
    """Trả JSON theo số thứ tự thật trong prompt."""
    def reply(prompt):
        at = {code: int(line[1:line.index("]")]) for line in prompt.splitlines() if line.startswith("[")
              for code in ("325/", "326/", "704/") if code in line}
        items = []
        if "325/" in at:
            items.append({"ten": "Mở rộng phần mềm", "so_tien": "1.878.822.000", "nguon": [at["325/"], at["326/"]]})
        if "704/" in at:
            items.append({"ten": "Nâng cấp", "so_tien": wrong or "471.074.000", "nguon": [at["704/"]]})
        return "```json\n" + json.dumps({"khoan": items, "loai_ra": []}, ensure_ascii=False) + "\n```"
    return reply


def test_question_must_ask_for_money_over_many_items():
    assert is_total_question(ASK)
    assert is_total_question("Cộng tổng chi phí các gói phần mềm năm 2025")
    assert not is_total_question("Tổng mức đầu tư dự án tuyến 3 là bao nhiêu?")
    assert not is_total_question("Tổng doanh thu năm 2026")
    assert not is_total_question("Tổng giá trị các hạng mục trong Quyết định 580/QĐ-ĐSHN")


def test_total_is_computed_by_code_and_every_item_is_listed(store):
    plan, llm = _plan(store, _by_code())
    assert "2.349.896.000 đồng" in plan.direct and "gồm 2 khoản" in plan.direct
    assert all(code in plan.direct for code in ("325/QĐ-ĐSHN", "326/TB-ĐSHN", "704/QĐ-ĐSHN"))
    assert "999.000.000" not in llm.calls[0][1], "ngoài khoảng năm được hỏi"


def test_amount_not_in_cited_document_is_never_added(store):
    plan, _ = _plan(store, _by_code(wrong="888.888.888"))
    assert "Tổng cộng: 1.878.822.000 đồng" in plan.direct and "888.888.888" not in plan.direct
    assert any("Không cộng" in n and "Nâng cấp" in n for n in plan.notes)
    assert "Có thể chưa đủ" in plan.direct and "năm 2026" in plan.direct


def test_total_respects_access(store):
    plan, llm = _plan(store, _by_code(), Filters(access=AccessScope(phong=frozenset({"KHDA"}))))
    assert "471.074.000" not in llm.calls[0][1] and "704/" not in plan.direct
    assert "không tìm thấy khoản nào của năm 2026" in plan.direct


@pytest.mark.parametrize("reply", ["không phải JSON", '{"khoan": []}', '{"khoan": "x"}', '[1]', '{"khoan": [{"nguon": [99], "so_tien": "1"}]}'])
def test_unusable_reply_falls_back_to_normal_answer(store, reply):
    plan, _ = _plan(store, reply)
    assert plan.system and not plan.direct
