import pytest

from src.agent.intent import SOAN_THAO, TOM_TAT, TRA_CUU, detect, draft_topic


@pytest.mark.parametrize("text, kind", [
    # cùng chủ đề, khác ý định: động từ yêu cầu quyết định, không phải chủ đề (so vector cả câu nhầm chính ca này)
    ("Tìm tờ trình về chi phí sử dụng AI", TRA_CUU),
    ("Có tờ trình nào về chi phí sử dụng AI không", TRA_CUU),
    ("Tóm tắt tờ trình về chi phí sử dụng AI", TOM_TAT),
    ("Soạn tờ trình về chi phí sử dụng AI", SOAN_THAO),
    # lời nhờ, xưng hô đứng trước động từ
    ("Bạn ơi, giúp tôi soạn công văn gửi Sở Xây dựng", SOAN_THAO),
    ("Hãy viết báo cáo kết quả bảo trì năm 2026", SOAN_THAO),
    ("Nhờ bạn tóm tắt quyết định 123/QĐ-ĐSHN", TOM_TAT),
    ("Cho tôi bản tóm tắt của quy chế chi tiêu nội bộ", TOM_TAT),
    ("Văn bản 916 nói những gì, tóm tắt cho tôi", TOM_TAT),
    ("tóm tắt giúp tôi", TOM_TAT),
    # động từ nhiều nghĩa chỉ tính khi ngay sau là loại văn bản
    ("Lập báo cáo kết quả bảo trì thiết bị", SOAN_THAO),
    ("Làm giúp tôi tờ trình xin kinh phí", SOAN_THAO),
    ("Làm thế nào để đăng ký vé tháng", TRA_CUU),
    ("Chuẩn bị gì cho đợt kiểm tra an toàn", TRA_CUU),
    ("Tôi cần một tờ trình đề xuất ứng dụng AI", SOAN_THAO),
    # câu hỏi có chủ ngữ hoặc từ để hỏi vẫn là tra cứu
    ("Ai soạn tờ trình đầu tư camera giám sát", TRA_CUU),
    ("Phòng nào lập báo cáo an toàn quý 3", TRA_CUU),
    ("Cần lập kế hoạch ra sao để duy tu các công trình", TRA_CUU),
    ("Dự thảo quy định về thu chi cần góp ý những nội dung nào?", TRA_CUU),
    ("Bản tóm tắt dự án nằm ở đâu", TRA_CUU),
    ("Viết tắt PSD là gì", TRA_CUU),
    # "cho tôi công văn…" và "tôi cần công văn <số hiệu>" là tìm
    ("Cho tôi công văn về phòng cháy chữa cháy", TRA_CUU),
    ("Tôi cần công văn 916/CV-VT&QLPT", TRA_CUU),
])
def test_request_grammar_decides_intent(text, kind):
    assert detect(text).kind == kind


@pytest.mark.parametrize("text, topic", [
    ("Soạn cho tôi công văn về việc điều chỉnh giờ chạy tàu", "điều chỉnh giờ chạy tàu"),
    ("Soạn công văn trình báo giá thành chi phí sử dụng AI", "trình báo giá thành chi phí sử dụng AI"),
    ("Hãy giúp tôi viết một tờ trình xin kinh phí khảo sát AFC", "xin kinh phí khảo sát AFC"),
    ("Tôi cần một tờ trình đề xuất ứng dụng AI", "đề xuất ứng dụng AI"),
    ("Tờ trình xin kinh phí khảo sát AFC", "xin kinh phí khảo sát AFC"),          # model soạn thảo: không có động từ
    ("Chi phí bảo trì thang máy", "Chi phí bảo trì thang máy"),
])
def test_draft_topic_drops_request_words_and_document_type(text, topic):
    assert draft_topic(text) == topic


def test_summary_keeps_the_document_part():
    assert detect("Tóm tắt giúp tôi công văn 916/CV-VT&QLPT").rest == "giúp tôi công văn 916/CV-VT&QLPT"
    assert detect("Văn bản 916 nói những gì, tóm tắt cho tôi").rest == "Văn bản 916 nói những gì"
