"""
Hanoi Metro AI Agent - Vòng lặp agent: LLM tự chọn công cụ, đọc kết quả, chọn bước tiếp, đến khi đủ thông tin để trả lời.

Dùng cho câu cần cả kho nội bộ lẫn văn bản pháp luật bên ngoài ("quy chế X của phòng Y có khớp thông tư hiện hành không",
`intent.needs_agent`, AGENT_MODE=on). Câu hỏi thường vẫn đi luồng tra cứu một lượt (`DocumentAssistant.plan_ask`).

    câu hỏi → [LLM] ─ gọi công cụ? ─có→ chạy công cụ (src/agent/tools.py) → kết quả → [LLM] … (tối đa AGENT_MAX_STEPS lượt)
                          └─không→ câu trả lời cuối → kiểm tra trích dẫn [n]/[Wn], số liệu → khối nguồn nội bộ + nguồn web

- Mỗi lượt gọi LLM đều qua `outbound` (danh sách chặn tài liệu mật) với mọi văn bản đã đưa vào ngữ cảnh.
- Hết số lượt: gọi LLM thêm một lần KHÔNG kèm công cụ, bảo trả lời bằng thông tin đã có.
- Trong lúc chạy, gateway nhận các dòng tiến độ ("> Tìm trong kho nội bộ: …") để người dùng không chờ trong im lặng.
- Nguồn chỉ gồm số được trích và có thật; số không có trong các nguồn đã đọc → ghi chú cần kiểm tra.
"""

import json
import logging
import re
import time
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

from src.agent import prompts
from src.agent.llm import ToolCall, ToolChatModel
from src.agent.tools import Toolbox

logger = logging.getLogger("hanoi_metro.loop")

_RX_INTERNAL = re.compile(r"\[(\d+)\]")
_RX_WEB = re.compile(r"\[W(\d+)\]")
WEB_NOTE = ("Thông tin từ web chỉ để tham khảo: kiểm tra hiệu lực và nội dung chính thức của văn bản pháp luật trên "
            "cổng thông tin của cơ quan ban hành trước khi sử dụng.")


def _progress(call: ToolCall) -> str:
    a = call.arguments
    text = {"search_internal": ("Tìm trong kho nội bộ", a.get("query")),
            "read_document": ("Đọc văn bản nội bộ", a.get("document")),
            "web_search": ("Tìm trên web", a.get("query")),
            "web_fetch": ("Đọc trang web", " ".join(x for x in (str(a.get("url") or ""),
                                                                  f"(tìm: {a['find']})" if a.get("find") else "",
                                                                  f"(từ trang {a['page']})" if a.get("page") else "") if x))
            }.get(call.name, ("Bước", call.name))
    detail = " ".join(str(text[1] or "").split())[:120]
    return f"> {text[0]}: {detail}\n" if detail else f"> {text[0]}\n"


def _call_message(content: str, calls: Sequence[ToolCall]) -> dict:
    return {"role": "assistant", "content": content or None, "tool_calls": [
        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
        for c in calls]}


class AgentRun:
    def __init__(self, llm: ToolChatModel, toolbox: Toolbox, question: str, organization: str, history: str = "",
                 max_steps: int = 6, temperature: Optional[float] = None,
                 outbound: Optional[Callable[[Sequence[str]], None]] = None, linker=None,
                 finish_notes: Optional[Callable[[List[str]], List[str]]] = None):
        self.llm = llm
        self.tools = toolbox
        self.question = question
        self.max_steps = max(1, max_steps)
        self.temperature = temperature
        self.outbound = outbound
        self.linker = linker
        self.finish_notes = finish_notes
        web = prompts.AGENT_WEB_TOOLS if toolbox.web is not None else prompts.AGENT_NO_WEB
        system = prompts.AGENT_SYSTEM.format(org=organization, web_tools=web, out_of_scope=prompts.OUT_OF_SCOPE_REPLY)
        user = f"CÂU HỎI: {question}"
        if history:
            user = f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY (chỉ để hiểu câu hỏi, không phải nguồn):\n{history}\n\n{user}"
        self.messages: List[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.steps = 0
        # chi phí của lượt chạy (không có nội dung): số lần gọi LLM, token vào/ra, số lần gọi công cụ, thời gian
        self.usage = {"llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "tool_calls": 0, "seconds": 0.0}

    def _chat(self, tools: Sequence[dict]):
        # nội dung văn bản nội bộ đã nằm trong self.messages: kiểm tra lại trước MỖI lần gửi ra LLM bên ngoài
        if self.outbound is not None and getattr(self.llm, "external", False) and self.tools.doc_ids:
            self.outbound(self.tools.doc_ids)
        turn = self.llm.chat(self.messages, tools, temperature=self.temperature)
        self.usage["llm_calls"] += 1
        used = getattr(self.llm, "last_usage", None)
        if used:
            self.usage["tokens_in"] += used[0]
            self.usage["tokens_out"] += used[1]
        return turn

    def stream(self) -> Iterator[str]:
        started = time.monotonic()
        try:
            yield from self._stream()
        finally:
            u = self.usage
            u["tool_calls"] = self.steps
            u["seconds"] = round(time.monotonic() - started, 1)
            logger.info(f"Agent: {u['llm_calls']} lượt gọi LLM, {u['tokens_in']} token vào, {u['tokens_out']} token ra, "
                        f"{u['tool_calls']} lần gọi công cụ, {u['seconds']} s")

    def _stream(self) -> Iterator[str]:
        body = ""
        for _ in range(self.max_steps):
            turn = self._chat(self.tools.specs)
            if not turn.calls:
                body = turn.content
                break
            self.messages.append(_call_message(turn.content, turn.calls))
            for call in turn.calls:
                self.steps += 1
                yield _progress(call)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": self.tools.call(call)})
        else:
            self.messages.append({"role": "user", "content": prompts.AGENT_LAST_STEP})
            body = self._chat([]).content
        if self.steps:
            yield "\n"
        yield self.finish(body)

    # ------------------------------------------------------------ hoàn thiện câu trả lời
    def finish(self, body: str) -> str:
        from src.agent.assistant import sources_block, unsupported_facts
        body = (body or "").strip() or "Chưa tổng hợp được câu trả lời từ các nguồn đã tra. Vui lòng hỏi lại cụ thể hơn."
        notes: List[str] = []
        internal = {s.n: s for s in self.tools.internal}
        web = {s.n: s for s in self.tools.web_sources}
        cited_in = [internal[n] for n in sorted({int(x) for x in _RX_INTERNAL.findall(body)}) if n in internal]
        unknown = sorted({f"[{x}]" for x in _RX_INTERNAL.findall(body) if int(x) not in internal}
                         | {f"[W{x}]" for x in _RX_WEB.findall(body) if int(x) not in web})
        body, cited_web = _renumber_web(body, web)
        if unknown:
            notes.append("Cần kiểm tra – trích dẫn không có trong các nguồn đã tra: " + ", ".join(unknown))
        facts = unsupported_facts(_RX_WEB.sub(" ", body), "\n".join(self.tools.context))
        if facts:
            notes.append("Cần kiểm tra – số liệu/mã không thấy trong tài liệu nguồn: " + ", ".join(facts[:10]))
        if self.tools.blocked:
            notes.append(f"{self.tools.blocked} kết quả là tài liệu có dấu chỉ độ mật nên không được dùng.")
        if cited_web:
            notes.append(WEB_NOTE)
        if self.finish_notes is not None:
            notes = self.finish_notes([s.doc_id for s in cited_in]) + notes
        parts = [body]
        if cited_in:
            parts.append(sources_block(cited_in, title="Nguồn nội bộ", linker=self.linker))
        if cited_web:
            parts.append("**Nguồn web:**\n" + "\n".join(f"- [W{n}] [{_md(s.title)}]({s.url})" for n, s in cited_web))
        text = "\n\n".join(parts)
        return text + ("\n\n" + "\n".join(f"> {n}" for n in notes) if notes else "")


def _renumber_web(body: str, web: dict) -> Tuple[str, List[Tuple[int, object]]]:
    """Đánh số lại nguồn web được trích theo thứ tự xuất hiện: mỗi lần tìm web đăng ký 5 kết quả nên câu trả lời hay trích
    [W1] rồi [W6]; người đọc tưởng thiếu W2–W5. Số không có thật giữ nguyên (đã ghi chú cần kiểm tra)."""
    order: dict = {}
    for x in _RX_WEB.findall(body):
        n = int(x)
        if n in web and n not in order:
            order[n] = len(order) + 1
    body = _RX_WEB.sub(lambda m: f"[W{order[int(m.group(1))]}]" if int(m.group(1)) in order else m.group(0), body)
    return body, [(new, web[old]) for old, new in order.items()]


def _md(text: str) -> str:
    return re.sub(r"([\\\[\]*_`])", r"\\\1", " ".join(text.split()))[:160]
