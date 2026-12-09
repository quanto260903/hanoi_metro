"""Cách chấm điểm của bộ đo (src/eval): đo sai thì mọi kết luận đổi cấu hình đều sai theo."""
from types import SimpleNamespace

from src.eval.bakeoff import Question, first_hit, format_report, load_questions, run_bakeoff
from src.eval.review_eval import claims, judge
from src.retrieval.engine import SearchEngine

from conftest import ABBREV, BB_ID, FakeLLM


def _ev(doc_id: str, source_file: str, page_from: int, page_to: int):
    return SimpleNamespace(doc=SimpleNamespace(doc_id=doc_id, source_file=source_file),
                           chunk=SimpleNamespace(page_from=page_from, page_to=page_to))


def test_first_hit_matches_file_name_without_accents_and_page_range():
    evidence = [_ev("a", "Kế hoạch AFC.pdf", 1, 2), _ev("b", "Biên bản Duy Tân.pdf", 3, 5)]
    assert first_hit(evidence, [{"source_file": "bien ban duy tan"}]) == 2
    assert first_hit(evidence, [{"source_file": "Biên bản Duy Tân", "page": 4}]) == 2
    assert first_hit(evidence, [{"source_file": "Biên bản Duy Tân", "page": 9}]) is None   # đúng văn bản, sai trang
    assert first_hit(evidence, [{"doc_id": "a"}, {"doc_id": "b"}]) == 1


def test_question_file_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "cau_hoi.jsonl"
    path.write_text('// ghi chú\n\n{"id": "q1", "type": "ma_so", "question": "x", "answers": [{"doc_id": "a"}]}\n',
                    encoding="utf-8")
    assert [q.id for q in load_questions(path)] == ["q1"]


def test_bakeoff_scores_recall_and_mrr_per_question_type(indexed_store):
    engine = SearchEngine(indexed_store, [indexed_store], ABBREV)
    questions = [Question("q1", "ma_so", "Switch N3K93180 ở Duy Tân", [{"doc_id": BB_ID}]),
                 Question("q2", "ma_so", "Switch N3K93180 ở Duy Tân", [{"doc_id": "khong_co"}])]
    score = run_bakeoff(engine, questions, {"C2-keyword": ["keyword"]})["C2-keyword"]["TẤT CẢ"]
    assert score.hits10 == [1.0, 0.0] and score.rr[0] > 0 and score.rr[1] == 0
    assert "C2-keyword" in format_report({"C2-keyword": {"TẤT CẢ": score}})


def test_review_claims_need_citation_and_judge_maps_verdicts():
    text = "Hệ thống AFC được nghiệm thu năm 2024 [1][3]. Câu này không có trích dẫn. Ngắn [2]."
    assert claims(text) == [("Hệ thống AFC được nghiệm thu năm 2024 [1][3].", [1, 3])]
    assert judge(FakeLLM("MOT_PHAN"), "x", ["y"]) == "MOT_PHAN"
    assert judge(FakeLLM("CO"), "x", ["y"]) == "CO"
    assert judge(FakeLLM("không rõ"), "x", ["y"]) == "KHONG"
