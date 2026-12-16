"""
Hanoi Metro AI Agent - Phân tích câu hỏi bằng LLM trước khi tìm kiếm (QUERY_PLANNER).

Bộ tìm kiếm chỉ tìm được MỘT ý mỗi lượt: tin nhắn gộp hai câu hỏi độc lập ("…thang máy được phê duyệt bằng văn bản nào?
Có văn bản nào đề nghị lắp biển ở gầm ga Láng không?") được mã hóa thành một vectơ pha hai chủ đề, và bản đồ thực thể
thấy "ga Láng" thì dành gần hết chỗ cho văn bản ga Láng → ý kia mất hẳn. Bước này cho LLM đọc câu hỏi (kèm lịch sử để
hiểu câu nối tiếp) và trả về các câu truy vấn tự đủ nghĩa, mỗi ý một câu, để tìm riêng rồi gộp bằng chứng.

An toàn:
- Lỗi gọi LLM / JSON hỏng / kết quả bất thường → None: luồng tìm kiếm cũ chạy nguyên câu, không bao giờ đứng.
- Số hiệu văn bản trong câu hỏi phải còn nguyên trong các câu truy vấn (LLM không được làm rơi hay sửa số hiệu).
- Không ghi nội dung câu hỏi hay kế hoạch vào log: chỉ ghi số ý, thời gian, mã lỗi.
- Không động tới bộ lọc quyền: mỗi câu truy vấn vẫn tìm với đúng Filters của người hỏi.
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional

from src.agent.llm import ChatModel, LLMError
from src.text.codes import extract_codes, normalize_code

logger = logging.getLogger("hanoi_metro.planner")

PLANNER_SYSTEM = """Bạn là bộ phân tích câu hỏi cho hệ thống tra cứu kho văn bản nội bộ của {org} (đường sắt đô thị Hà Nội).
Nhiệm vụ: đọc CÂU HỎI HIỆN TẠI (và lịch sử nếu có) rồi viết lại thành các câu truy vấn để tìm trong kho. KHÔNG trả lời câu hỏi.

Quy tắc:
1. Mỗi ý hỏi độc lập (chủ đề / văn bản / sự việc khác nhau) là MỘT câu truy vấn riêng. Câu hỏi chỉ có một ý → đúng một câu truy vấn.
   Không tách một ý thành nhiều câu chỉ vì câu dài hay có nhiều chi tiết của cùng một sự việc.
2. Câu nối tiếp ("ai ký vậy?", "còn ga Cát Linh thì sao?", "nó có hiệu lực không?") → viết thành câu tự đủ nghĩa,
   lấy chủ đề / số hiệu từ lịch sử. Lịch sử chỉ dùng để hiểu câu hiện tại; không tạo truy vấn cho câu hỏi cũ.
3. Giữ NGUYÊN số hiệu văn bản, ngày tháng, năm, tên riêng (ga, tuyến, đơn vị, gói thầu). Không thêm chi tiết không có trong câu hỏi.
4. Viết tắt quen thuộc thì ghi kèm dạng đầy đủ, vd "TTTM (trung tâm thương mại)", "HMC (Công ty Đường sắt Hà Nội)";
   không chắc nghĩa thì giữ nguyên.
5. "pham_vi": false nếu câu hỏi rõ ràng không liên quan công việc, văn bản, dự án đường sắt đô thị của đơn vị
   (thời tiết, giải trí, kiến thức phổ thông, luật chung không gắn với công việc của đơn vị...). Phân vân → true.

Chỉ trả về JSON đúng dạng, không giải thích:
{{"truy_van": ["câu truy vấn 1", "câu truy vấn 2"], "pham_vi": true}}"""

PLANNER_USER = """{history}CÂU HỎI HIỆN TẠI:
{question}"""

_RX_JSON = re.compile(r"\{.*\}", re.S)


@dataclass
class QueryPlan:
    queries: List[str]                       # câu truy vấn tự đủ nghĩa, mỗi ý một câu (ít nhất 1)
    in_scope: bool = True                    # False: LLM cho là câu ngoài phạm vi kho
    notes: List[str] = field(default_factory=list)

    @property
    def split(self) -> bool:
        return len(self.queries) > 1


class QueryPlanner:
    def __init__(self, llm: ChatModel, organization: str, max_queries: int = 4, max_tokens: int = 1000):
        self.llm = llm
        self.organization = organization
        self.max_queries = max(1, max_queries)
        self.max_tokens = max_tokens

    def plan(self, question: str, history: str = "") -> Optional[QueryPlan]:
        """Kế hoạch tìm kiếm cho `question`; None = dùng luồng cũ (lỗi LLM, JSON hỏng, kết quả không tin được)."""
        started = time.perf_counter()
        system = PLANNER_SYSTEM.format(org=self.organization)
        hist = f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY (chỉ để hiểu câu hỏi):\n{history}\n\n" if history else ""
        try:
            raw = self.llm.complete(system, PLANNER_USER.format(history=hist, question=question),
                                    max_tokens=self.max_tokens, temperature=0.0)
        except LLMError as e:
            logger.warning(f"Phân tích câu hỏi lỗi ({e.code}); tìm nguyên câu như cũ.")
            return None
        plan = self.parse(raw, question)
        ms = (time.perf_counter() - started) * 1000
        if plan is None:
            logger.warning(f"Phân tích câu hỏi trả kết quả không dùng được; tìm nguyên câu như cũ ({ms:.0f} ms).")
        else:
            logger.info(f"Phân tích câu hỏi: {len(plan.queries)} ý, phạm vi={plan.in_scope} ({ms:.0f} ms).")
        return plan

    def parse(self, raw: str, question: str) -> Optional[QueryPlan]:
        m = _RX_JSON.search(raw or "")
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        items = data.get("truy_van")
        if not isinstance(items, list):
            return None
        queries = list(dict.fromkeys(" ".join(str(x).split())[:400] for x in items if isinstance(x, str) and x.strip()))
        if not queries:
            # câu ngoài lề: LLM thường để trống truy_van vì không có gì để tìm – vẫn là đánh giá dùng được
            return QueryPlan([question], in_scope=False) if data.get("pham_vi") is False else None
        notes: List[str] = []
        if len(queries) > self.max_queries:
            notes.append(f"Câu hỏi có nhiều hơn {self.max_queries} ý; chỉ tìm {self.max_queries} ý đầu – hãy hỏi tiếp các ý còn lại.")
            queries = queries[: self.max_queries]
        # số hiệu trong câu hỏi phải còn trong truy vấn: LLM làm rơi / sửa số hiệu thì không tin kế hoạch này
        joined = {normalize_code(c) for q in queries for c in extract_codes(q)}
        if any(normalize_code(c) not in joined for c in extract_codes(question)):
            return None
        in_scope = data.get("pham_vi", True) is not False
        return QueryPlan(queries, in_scope, notes)
