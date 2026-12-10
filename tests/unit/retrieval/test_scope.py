from typing import List

import numpy as np

from src.retrieval.scope import ScopeRouter, read_examples

# bộ mã hóa giả, tất định: mỗi chiều là một "chủ đề"; câu có từ của chủ đề nào thì nghiêng về chiều đó
TOPICS = [("thời tiết", "mưa", "nắng", "nhiệt độ"), ("phim", "bài hát", "chuyện cười"), ("thủ đô", "phát minh", "dân số"),
          ("quyết định", "công văn", "văn bản", "ký"), ("tàu", "ga", "depot", "thiết bị"), ("phòng", "nhiệm vụ", "giao")]


def fake_vector(text: str) -> List[float]:
    t = text.lower()
    return [0.05 + sum(w in t for w in words) for words in TOPICS]


INSIDE = ["Quyết định này do ai ký?", "Thiết bị nào tại depot bị hỏng?", "Nhiệm vụ giao cho phòng kế hoạch",
          "Công văn gửi Sở Xây dựng", "Lịch chạy tàu ở ga"]
OUTSIDE = ["Thời tiết hôm nay thế nào?", "Ngày mai có mưa không?", "Gợi ý một bộ phim hay", "Kể chuyện cười đi",
           "Thủ đô nước Pháp là gì?", "Ai phát minh ra bóng đèn?"]


class Counter:
    def __init__(self):
        self.batches = 0

    def many(self, texts):
        self.batches += 1
        return [fake_vector(t) for t in texts]


def router(tmp_path=None, counter=None, margin: float = 0.0) -> ScopeRouter:
    counter = counter or Counter()
    cache = tmp_path / "vec.npz" if tmp_path else None
    return ScopeRouter(counter.many, fake_vector, INSIDE, OUTSIDE, margin=margin, k=2, cache=cache, model="gia")


def test_meaning_not_keywords_decides_scope():
    r = router()
    assert not r.inside("hôm nay nắng hay mưa vậy")            # không trùng câu mẫu nào nhưng cùng nghĩa thời tiết
    assert not r.inside("dân số Việt Nam bao nhiêu")
    assert r.inside("văn bản về thiết bị ở ga Cát Linh")
    assert r.inside("mưa lớn thì tàu ở ga trên cao có phải dừng không")   # có chữ "mưa" nhưng là việc vận hành


def test_example_vectors_are_cached_and_recomputed_when_examples_change(tmp_path):
    c = Counter()
    router(tmp_path, c).inside("phim gì hay")
    assert c.batches == 2                                     # trong + ngoài, một lần
    router(tmp_path, c).inside("phim gì hay")
    assert c.batches == 2                                     # lần khởi động sau đọc cache
    changed = ScopeRouter(c.many, fake_vector, INSIDE + ["Hợp đồng bảo trì"], OUTSIDE, cache=tmp_path / "vec.npz", model="gia")
    changed.inside("phim gì hay")
    assert c.batches == 4                                     # sửa câu mẫu → tính lại


def test_encoder_failure_lets_question_through():
    def broken(_):
        raise ConnectionError("ollama tắt")
    r = ScopeRouter(broken, broken, INSIDE, OUTSIDE)
    assert r.inside("thời tiết hôm nay thế nào")


def test_margin_makes_router_more_conservative():
    text = "thời tiết ảnh hưởng thế nào đến tàu ở ga"       # nửa nội bộ nửa ngoài lề
    v = router().judge(text)
    assert router(margin=v.score_out - v.score_in + 0.01).inside(text)


def test_shipped_example_files_are_readable():
    from pathlib import Path
    folder = Path(__file__).resolve().parents[3] / "config" / "scope"
    inside, outside = read_examples(folder / "trong_pham_vi.txt"), read_examples(folder / "ngoai_pham_vi.txt")
    assert len(inside) >= 50 and len(outside) >= 50
    assert not any(x.startswith("#") for x in inside + outside)
    assert not set(inside) & set(outside)
    assert np.isfinite(np.asarray([fake_vector(x) for x in inside])).all()
