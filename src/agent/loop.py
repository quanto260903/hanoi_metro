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
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

from src.agent import prompts
from src.agent.llm import ToolCall, ToolChatModel
from src.agent.intent import formats_named, work_related
from src.agent.tools import MAX_FILES, PARALLEL_TOOLS, Toolbox
from src.text.normalize import fold

logger = logging.getLogger("hanoi_metro.loop")

_RX_INTERNAL = re.compile(r"\[(\d+)\]")
_RX_WEB = re.compile(r"\[W(\d+)\]")
# câu trả lời nói như đã có file mà thực tế chưa tạo (LLM hết lượt hoặc quên gọi tao_file)
_RX_FILE_PROMISE = re.compile(r"\b(?:da tao (?:xong )?(?:file|tep)|(?:file|tep) (?:da duoc tao|dinh kem|o (?:ben )?duoi)|"
                              r"lien ket tai (?:ve|file|tep))\b")
_RX_DEEP = re.compile(r"\b(?:tim ky|tra cuu ky|tim hieu ky|nghien cuu|tong hop (?:cac )?nguon|chi tiet day du|tim sau)\b")
WEB_NOTE = ("Thông tin từ web chỉ để tham khảo: kiểm tra hiệu lực và nội dung chính thức của văn bản pháp luật trên "
            "cổng thông tin của cơ quan ban hành trước khi sử dụng.")
WEB_NOTE_OPEN = ("Thông tin từ web chỉ để tham khảo: trước khi dùng chính thức, kiểm tra lại trên nguồn gốc (cơ quan ban "
                 "hành, tổ chức tiêu chuẩn, nhà sản xuất).")


def _progress(call: ToolCall) -> str:
    a = call.arguments
    text = {"search_internal": ("Tìm trong kho nội bộ", a.get("query")),
            "read_document": ("Đọc văn bản nội bộ", a.get("document")),
            "web_search": ("Tìm kỹ trên web" if str(a.get("muc_do") or "").lower() in ("ky", "kỹ") else "Tìm trên web",
                           a.get("query")),
            "web_fetch": ("Đọc kỹ trang web" if str(a.get("day_du")).lower() in ("true", "1") else "Đọc trang web", " ".join(x for x in (str(a.get("url") or ""),
                                                                  f"(tìm: {a['find']})" if a.get("find") else "",
                                                                  f"(từ trang {a['page']})" if a.get("page") else "") if x)),
            "tao_file": (("Tạo file " + {"docx": "Word", "doc": "Word", "word": "Word", "xlsx": "Excel", "xls": "Excel",
                                         "excel": "Excel", "pdf": "PDF"}.get(str(a.get("loai") or "").lower().strip(" ."),
                                                                             "")).strip(), a.get("tieu_de")),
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
                 finish_notes: Optional[Callable[[List[str]], List[str]]] = None, force_web: bool = False):
        self.llm = llm
        self.force_web = force_web and toolbox.web is not None   # nút "Web Search" đang bật: buộc tìm web
        self.called: set = set()                                  # tên công cụ đã gọi trong lượt chạy
        self.tools = toolbox
        self.question = question
        self.max_steps = max(1, max_steps)
        self.temperature = temperature
        self.outbound = outbound
        self.linker = linker
        self.finish_notes = finish_notes
        self.final = ""
        self.turn_log: List[Tuple[float, float, int, int, int, List[str]]] = []   # (bắt đầu, giây, vào, đệm, ra, công cụ)
        self._started = time.monotonic()
        toolbox._t0 = self._started
        asked_deep = bool(_RX_DEEP.search(fold(question)))
        if asked_deep:                           # người hỏi muốn tìm kỹ / nghiên cứu: ngân sách và đoạn trích lớn hơn
            toolbox.deep_mode = True
        # tìm kỹ trên web chỉ cho câu thuộc lĩnh vực công ty (xét cả các câu hỏi trước của người dùng, để câu nối tiếp
        # "còn tuyến 3 thì sao" vẫn được tính), hoặc khi người hỏi nói rõ muốn tìm kỹ. Ngoài lĩnh vực → code ép tìm thường.
        asked = "\n".join([question] + [ln for ln in (history or "").splitlines() if ln.startswith("Người dùng:")])
        toolbox.deep_allowed = asked_deep or work_related(asked)
        self.deep_allowed = toolbox.deep_allowed
        open_web = toolbox.web is not None and getattr(toolbox.web, "reader", None) is not None
        if open_web:          # tìm toàn web + con đọc trang: hướng dẫn kiểu trợ lý nghiên cứu (prompts.AGENT_SYSTEM_OPEN)
            system = prompts.AGENT_SYSTEM_OPEN.format(org=organization, out_of_scope=prompts.OUT_OF_SCOPE_REPLY,
                                                      today=time.strftime("%d/%m/%Y"))
        else:
            web = prompts.AGENT_WEB_TOOLS if toolbox.web is not None else prompts.AGENT_NO_WEB
            system = prompts.AGENT_SYSTEM.format(org=organization, web_tools=web, out_of_scope=prompts.OUT_OF_SCOPE_REPLY)
        if toolbox.files is not None:            # có công cụ tao_file
            system += "\n\n" + prompts.AGENT_FILE_RULES
        if self.force_web:
            system += "\n\n" + prompts.AGENT_FORCE_WEB
        self.history = history
        user = f"CÂU HỎI: {question}"
        if history:
            user = f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY (chỉ để hiểu câu hỏi, không phải nguồn):\n{history}\n\n{user}"
        self.messages: List[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.steps = 0
        # chi phí của lượt chạy (không có nội dung): số lần gọi LLM, token vào/ra, số lần gọi công cụ, thời gian
        self.usage = {"llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "tool_calls": 0, "seconds": 0.0}
        self.per_call: List[Tuple[int, int, int]] = []      # (token vào, token đệm, token ra) từng lượt gọi con chính

    def _chat(self, tools: Sequence[dict]):
        # nội dung văn bản nội bộ đã nằm trong self.messages: kiểm tra lại trước MỖI lần gửi ra LLM bên ngoài
        if self.outbound is not None and getattr(self.llm, "external", False) and self.tools.doc_ids:
            self.outbound(self.tools.doc_ids)
        t = time.monotonic()
        turn = self.llm.chat(self.messages, tools, temperature=self.temperature)
        self.usage["llm_calls"] += 1
        used = getattr(self.llm, "last_usage", None)
        cached = int(getattr(self.llm, "last_cached", 0) or 0) if used else 0
        if used:
            self.usage["tokens_in"] += used[0]
            self.usage["tokens_out"] += used[1]
            self.per_call.append((used[0], cached, used[1]))
        self.turn_log.append((round(t - self._started, 1), round(time.monotonic() - t, 1), used[0] if used else 0,
                              cached, used[1] if used else 0, [_progress(c).strip("> \n") for c in turn.calls]))
        return turn

    def stream(self) -> Iterator[str]:
        started = time.monotonic()
        try:
            yield from self._stream()
        finally:
            u = self.usage
            u["tool_calls"] = self.steps
            u["seconds"] = round(time.monotonic() - started, 1)
            cached = sum(c for _, c, _ in self.per_call)
            r = self.tools.reader_usage
            if cached:
                u["tokens_cached"] = cached
            if r["pages"]:
                u.update(reader_pages=r["pages"], reader_calls=r["llm_calls"], reader_tokens_in=r["tokens_in"],
                         reader_tokens_out=r["tokens_out"], reader_quotes=r["quotes"], reader_unverified=r["unverified"])
            steps = ", ".join(f"{i}" + (f"(đệm {c})" if c else "") for i, c, _ in self.per_call)
            reader = (f"; con đọc: {r['pages']} trang, {r['llm_calls']} lượt, {r['tokens_in']} token vào, "
                      f"{r['tokens_out']} token ra, {r['quotes']} trích dẫn ({r['unverified']} không khớp)"
                      if r["pages"] else "")
            logger.info(f"Agent: {u['llm_calls']} lượt gọi LLM, {u['tokens_in']} token vào (từng lượt: {steps}), "
                        f"{u['tokens_out']} token ra, {u['tool_calls']} lần gọi công cụ{reader}, {u['seconds']} s")
            web = self.tools.web
            if web is not None and getattr(web, "debug_dir", None) is not None:
                try:
                    from src.agent.webdebug import write_report
                    path = write_report(web.debug_dir, self.tools.user, self.question, u, self.turn_log,
                                        self.tools.trace, self.final)
                    logger.info(f"Nhật ký kiểm tra web: {path.name}")
                except Exception as e:           # ghi nhật ký lỗi không được làm hỏng câu trả lời
                    logger.warning(f"Không ghi được nhật ký kiểm tra web: {type(e).__name__}: {e}")

    def _run_calls(self, calls: Sequence[ToolCall]) -> List[str]:
        """Công cụ web (chỉ gọi mạng ra ngoài) chạy song song; công cụ nội bộ (SQLite, Qdrant) chạy lần lượt. Kết quả trả
        đúng thứ tự lệnh gọi."""
        out: List[Optional[str]] = [None] * len(calls)
        web = self.tools.web
        ok = web is not None and getattr(web.client, "parallel", False) is True
        parallel = [i for i, c in enumerate(calls) if c.name in PARALLEL_TOOLS and ok]
        if len(parallel) > 1:
            with ThreadPoolExecutor(max_workers=min(6, len(parallel))) as pool:
                futures = {i: pool.submit(self.tools.call, calls[i]) for i in parallel}
                for i, fut in futures.items():
                    out[i] = fut.result()
        for i, call in enumerate(calls):
            if out[i] is None:
                out[i] = self.tools.call(call)
        return [o or "" for o in out]

    def _missing_files(self) -> List[str]:
        """Loại file câu hỏi nêu mà chưa tạo – chỉ xét khi lượt này đã tạo ít nhất một file (chắc chắn là câu xin file)."""
        if self.tools.files is None or not self.tools.made or len(self.tools.made) >= MAX_FILES:
            return []
        made = {f.name.rsplit(".", 1)[-1] for f in self.tools.made}
        names = {"docx": "Word", "xlsx": "Excel", "pdf": "PDF"}
        return [names[k] for k in ("docx", "xlsx", "pdf") if k in formats_named(self.question) and k not in made]

    def _stream(self) -> Iterator[str]:
        body = ""
        nudged = web_nudged = False
        for _ in range(self.max_steps):
            turn = self._chat(self.tools.specs)
            if not turn.calls:
                if self.force_web and "web_search" not in self.called and not web_nudged \
                        and (turn.content or "").strip() != prompts.OUT_OF_SCOPE_REPLY:
                    web_nudged = True        # nút Web Search bật mà AI chưa tìm web: nhắc một lần
                    logger.info("Agent: Web Search bật nhưng chưa tìm web, nhắc tìm")
                    self.messages += [{"role": "assistant", "content": turn.content or ""},
                                      {"role": "user", "content": prompts.AGENT_MUST_WEB}]
                    continue
                missing = self._missing_files()
                if missing and not nudged:       # xin nhiều loại file mà AI mới tạo một phần: nhắc một lần
                    nudged = True
                    logger.info("Agent: còn thiếu file %s, nhắc tạo nốt", ", ".join(missing))
                    self.messages += [{"role": "assistant", "content": turn.content or ""},
                                      {"role": "user", "content": prompts.AGENT_MISSING_FILES.format(kinds=", ".join(missing))}]
                    continue
                body = turn.content
                break
            self.messages.append(_call_message(turn.content, turn.calls))
            for call in turn.calls:
                self.called.add(call.name)
                self.steps += 1
                yield _progress(call)
            for call, result in zip(turn.calls, self._run_calls(turn.calls)):
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        else:
            self.messages.append({"role": "user", "content": prompts.AGENT_LAST_STEP})
            body = self._chat([]).content
        if self.steps:
            yield "\n"
        self.final = self.finish(body)
        yield self.final

    # ------------------------------------------------------------ hoàn thiện câu trả lời
    def finish(self, body: str) -> str:
        from src.agent.assistant import sources_block, unsupported_facts
        body = (body or "").strip() or "Chưa tổng hợp được câu trả lời từ các nguồn đã tra. Vui lòng hỏi lại cụ thể hơn."
        body = normalize_citations(body)
        notes: List[str] = []
        internal = {s.n: s for s in self.tools.internal}
        web = {s.n: s for s in self.tools.web_sources}
        cited_in = [internal[n] for n in sorted({int(x) for x in _RX_INTERNAL.findall(body)}) if n in internal]
        unknown = sorted({f"[{x}]" for x in _RX_INTERNAL.findall(body) if int(x) not in internal}
                         | {f"[W{x}]" for x in _RX_WEB.findall(body) if int(x) not in web})
        body, cited_web = _renumber_web(body, web)
        if unknown:
            notes.append("Cần kiểm tra – trích dẫn không có trong các nguồn đã tra: " + ", ".join(unknown))
        # ngày hôm nay có trong hướng dẫn của con chính (không phải số liệu tra được): không báo; lịch sử hội thoại cũng là
        # nguồn hợp lệ (vd "xuất câu trả lời trên ra file" nhắc lại số liệu của lượt trước)
        facts = unsupported_facts(_RX_WEB.sub(" ", body), "\n".join(self.tools.context + [self.history,
                                                                                         time.strftime("%d/%m/%Y")]))
        if facts:
            notes.append("Cần kiểm tra – số liệu/mã không thấy trong tài liệu nguồn: " + ", ".join(facts[:10]))
        if self.tools.blocked:
            notes.append(f"{self.tools.blocked} kết quả là tài liệu có dấu chỉ độ mật nên không được dùng.")
        if cited_web:
            notes.append(WEB_NOTE_OPEN if getattr(self.tools.web, "reader", None) is not None else WEB_NOTE)
        if self.finish_notes is not None:
            notes = self.finish_notes([s.doc_id for s in cited_in]) + notes
        parts = [body]
        if self.tools.made:                      # liên kết do code gắn (ký theo người hỏi, có hạn), LLM không chép
            parts.append(files_block(self.tools.made))
        elif self.tools.files is not None and _RX_FILE_PROMISE.search(fold(body)):
            notes.append("Chưa tạo được file trong lượt này; hãy nhắn lại yêu cầu tạo file.")
        if cited_in:
            parts.append(sources_block(cited_in, title="Nguồn nội bộ", linker=self.linker))
        if cited_web:
            parts.append("**Nguồn web:**\n" + "\n".join(f"- [W{n}] [{_md(s.title)}]({s.url})" for n, s in cited_web))
        text = "\n\n".join(parts)
        return text + ("\n\n" + "\n".join(f"> {n}" for n in notes) if notes else "")


def files_block(made) -> str:
    """Khối "Tệp tải về": liên kết tải, liên kết xem trước (tab mới) và ảnh phần đầu trang 1 hiện ngay trong khung chat.
    Không dùng artifact của LibreChat: khung xem đó cần máy chạy Sandpack bên ngoài (bản test: TIME_OUT, khung đen)."""
    lines = ["**Tệp tải về** (liên kết riêng cho bạn, có hạn dùng):"]
    for f in made:
        pages = f" · {f.pages} trang khi in" if f.pages else ""
        view = f" · [Xem trước]({f.view})" if f.view else ""
        lines.append(f"- [{f.name}]({f.url}){view}{pages}")
    # cùng một nội dung xuất ra nhiều định dạng (Word + PDF + Excel): một ảnh là đủ
    seen, images = set(), []
    for f in made:
        if f.thumb and f.title not in seen:
            seen.add(f.title)
            images.append(f"![Xem trước {_md(f.title)} – trang 1]({f.thumb})")
    return "\n".join(lines) + ("\n\n" + "\n\n".join(images) if images else "")


# câu trả lời cũ (trước 21/12 tối) có khối artifact xem trước: bỏ khi đưa vào lịch sử
_RX_ARTIFACT = re.compile(r"\n*:::artifact\{[^\n]*\}\n(`{3,}).*?\n\1\n:::(?=\n|$)", re.S)


def strip_artifacts(text: str) -> str:
    """Bỏ khối artifact (bản xem trước HTML) khỏi câu trả lời cũ trước khi đưa vào lịch sử cho LLM."""
    return _RX_ARTIFACT.sub("", text or "") if ":::artifact" in (text or "") else (text or "")


_RX_CITE_GROUP = re.compile(r"\[((?:W?\d+)(?:\s*[,;]\s*W?\d+)*)(?:\s*[,;:]\s*([^\[\]\n]{1,80}?))?\]")


def normalize_citations(body: str) -> str:
    """LLM hay viết "[W13, Điều 52 khoản 6]" hoặc "[W1, W2]" / "[1; 3]": tách về dạng chuẩn "[W13] (Điều 52 khoản 6)",
    "[W1][W2]" để kiểm tra, đánh số lại và liệt kê nguồn đúng. Ngoặc vuông khác (không mở đầu bằng số nguồn) giữ nguyên."""
    def fix(m: "re.Match") -> str:
        refs = re.split(r"\s*[,;]\s*", m.group(1))
        out = "".join(f"[{r}]" for r in refs)
        return out + (f" ({m.group(2).strip()})" if m.group(2) else "")
    return _RX_CITE_GROUP.sub(fix, body)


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
