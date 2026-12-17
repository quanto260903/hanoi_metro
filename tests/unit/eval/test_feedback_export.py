"""Xuất góp ý của người dùng thử."""
from src.eval.feedback_export import to_rows

MESSAGE = {"messageId": "m1", "createdAt": "2026-12-17T07:19:33.755Z", "model": "hanoi-metro-hoi-dap", "text": "", "who": "a@b.vn",
           "content": [{"type": "think", "think": "x"}, {"type": "text", "text": "7.533,9 tỷ"}, {"type": "text", "text": {"value": "Nguồn"}}],
           "feedback": {"rating": "thumbsDown", "tag": "not_matched", "text": " =1+1 cần bản hiện hành "}, "asked": {"text": "Vốn điều lệ?"}}


def test_row_pairs_question_answer_and_expected_answer():
    row, = to_rows([MESSAGE])
    assert (row["danh_gia"], row["cau_hoi"], row["cau_tra_loi"]) == ("Chưa đúng", "Vốn điều lệ?", "7.533,9 tỷ\nNguồn")
    assert row["thoi_gian"] == "2026-12-17 07:19:33" and "nguoi" not in row
    assert row["mong_muon"].startswith("'=")


def test_person_only_on_request_and_missing_parts_do_not_fail():
    assert to_rows([MESSAGE], people=True)[0]["nguoi"] == "a@b.vn"
    assert to_rows([{"feedback": {"rating": "thumbsUp"}}])[0]["danh_gia"] == "Đúng ý"
