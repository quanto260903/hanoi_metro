from src.retrieval.rerank import LLMReranker


def test_llm_reranker_orders_by_score_and_keeps_order_on_ties():
    rr = LLMReranker(lambda system, user: "[1]: 2\n2: 9\n[3] - 9")
    s = rr.compute_score("câu hỏi", ["a", "b", "c"])
    assert sorted(range(3), key=lambda i: -s[i]) == [1, 2, 0]


def test_llm_reranker_keeps_old_order_on_error_or_bad_reply():
    def boom(system, user):
        raise RuntimeError("api")
    for rr in (LLMReranker(boom), LLMReranker(lambda s, u: "không chấm được")):
        s = rr.compute_score("q", ["a", "b", "c", "d"])
        assert s == sorted(s, reverse=True)


def test_llm_reranker_prompt_truncates_passages():
    rr = LLMReranker(lambda s, u: "", max_chars=5)
    assert "[1] abcde" in rr.prompt("q", ["abcdefgh"]) and "fgh" not in rr.prompt("q", ["abcdefgh"])
