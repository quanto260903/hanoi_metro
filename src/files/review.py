"""
Hanoi Metro AI Agent - Phân tích văn bản người dùng gửi và cho ý kiến tham khảo.

Luồng (mỗi bước một lượt LLM, trừ bước tìm):
  1. đọc chữ của file (PDF có lớp chữ, DOCX)
  2. LLM rút tóm tắt, câu hỏi của người gửi, các mục chính, số hiệu được viện dẫn (JSON)
  3. tìm tài liệu nội bộ cho TỪNG mục bằng bộ tìm lai sẵn có (bản đồ + từ khóa + vector, RRF, lọc quyền);
     số hiệu được viện dẫn tra chính xác trong kho
  4. LLM đối chiếu từng mục: Phù hợp / Mâu thuẫn / Thiếu / Chưa có căn cứ trong kho, có trích dẫn [n]
  5. LLM viết rủi ro và ý kiến đề xuất từ bảng đối chiếu (không thêm căn cứ mới)
Trích dẫn [n] được đánh số chung cho cả câu trả lời; danh sách nguồn do code ghép.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

from src.agent import prompts
from src.agent.assistant import DocumentAssistant, Source, build_context, cited_sources, sources_block, unsupported_facts
from src.files.attachments import Attachment
from src.store.base import Filters
from src.text.codes import extract_codes, normalize_code

logger = logging.getLogger("hanoi_metro.review")

LABELS = ("Phù hợp", "Mâu thuẫn", "Thiếu", "Chưa có căn cứ trong kho")


@dataclass
class Section:
    name: str
    content: str


@dataclass
class Outline:
    summary: str = ""
    question: str = ""
    sections: List[Section] = field(default_factory=list)
    codes: List[str] = field(default_factory=list)
    date: str = ""                         # ngày văn bản gửi lên (YYYY-MM-DD) nếu đọc được


_RX_HEADING = re.compile(r"^\s*((?:\d+(?:\.\d+)*|[IVXLC]+|[a-zđ])[.)]\s+\S.{2,120})$", re.M)


def fallback_outline(text: str, max_sections: int) -> Outline:
    """LLM không trả JSON dùng được: tách mục theo dòng đánh số (1., 2.1., II., a)), không có thì cắt đều."""
    heads = list(_RX_HEADING.finditer(text))
    sections: List[Section] = []
    if len(heads) >= 2:
        for i, m in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            body = " ".join(text[m.end():end].split())[:1200]
            if body:
                sections.append(Section(m.group(1).strip()[:80], body))
    if not sections:
        words = text.split()
        size = max(200, len(words) // max_sections + 1)
        sections = [Section(f"Phần {k + 1}", " ".join(words[i:i + size])[:1500])
                    for k, i in enumerate(range(0, len(words), size))]
    return Outline(sections=sections[:max_sections], codes=[c for c in extract_codes(text) if "/" in c][:10])


def parse_outline(raw: str, text: str, max_sections: int) -> Outline:
    try:
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        sections = [Section(str(s.get("ten", "")).strip()[:80] or f"Mục {i + 1}", str(s.get("noi_dung", "")).strip())
                    for i, s in enumerate(data.get("muc") or []) if isinstance(s, dict) and s.get("noi_dung")]
        if not sections:
            raise ValueError("không có mục")
        # chỉ giữ số hiệu thật sự có trong văn bản: LLM có thể chép sai hoặc tự thêm
        in_text = set(extract_codes(text))
        codes = [c for c in dict.fromkeys(extract_codes(" ".join(map(str, data.get("so_hieu") or [])))) if c in in_text]
        codes += [c for c in extract_codes(text) if "/" in c and c not in codes]
        when = str(data.get("ngay", "")).strip()
        return Outline(str(data.get("tom_tat", "")).strip(), str(data.get("cau_hoi", "")).strip(),
                       sections[:max_sections], codes[:10], when if re.fullmatch(r"\d{4}-\d{2}-\d{2}", when) else "")
    except (ValueError, AttributeError, TypeError) as e:
        logger.info(f"Không đọc được dàn ý JSON ({e}); tách mục theo đánh số")
        return fallback_outline(text, max_sections)


class SourceRegistry:
    """Đánh số [n] chung cho cả câu trả lời: mỗi văn bản một số, dù được tìm thấy ở nhiều mục."""

    def __init__(self):
        self.sources: List[Source] = []
        self._by_doc: Dict[str, Source] = {}

    def add(self, src: Source) -> int:
        have = self._by_doc.get(src.doc_id)
        if have:
            return have.n
        g = Source(len(self.sources) + 1, src.citation, src.doc_id, src.chunk_id, src.source_file, src.pages,
                   src.body, src.anchor)
        self.sources.append(g)
        self._by_doc[src.doc_id] = g
        return g.n

    def renumber(self, body: str, local: List[Source]) -> str:
        mapping = {s.n: self.add(s) for s in local}
        return re.sub(r"\[(\d+)\]", lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else "",
                      body)


def _vn_date(iso: str) -> str:
    return "/".join(reversed(iso.split("-"))) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso or "") else (iso or "không rõ")


def _one_line(text: str) -> str:
    return " ".join(text.replace("|", "/").split())


class ReviewFlow:
    def __init__(self, assistant: DocumentAssistant, max_sections: int = 8, per_section_k: int = 5,
                 section_budget_tokens: int = 2500, max_input_chars: int = 30000):
        self.a = assistant
        self.max_sections = max_sections
        self.k = per_section_k
        self.budget = section_budget_tokens
        self.max_chars = max_input_chars

    def _complete(self, system: str, user: str, doc_ids: List[str]) -> str:
        self.a._check_outbound(doc_ids)
        return self.a.llm.complete(system, user, temperature=self.a.cfg.temperature)

    def _cited_codes(self, codes: List[str], filters: Optional[Filters], reg: SourceRegistry, exclude: set) -> List[str]:
        """Số hiệu được viện dẫn: có trong phần kho người hỏi được xem hay không (tra chính xác, không lấy gần đúng)."""
        f = filters or Filters()
        lines = []
        for code in codes:
            # find_documents_by_code có dò gần đúng ("340/TB-VP" ra cả "/TB-VP", "83/TB-VP"): chỉ giữ số hiệu khớp đúng
            docs = [d for d in self.a.store.find_documents_by_code(code)
                    if normalize_code(d.so_hieu or "") == normalize_code(code) and self.a._allowed(d, f)
                    and d.doc_id not in exclude]
            if docs:
                d = docs[0]
                head = f"{d.so_hieu} – " if d.so_hieu else ""
                body = "\n".join(ch.text for ch in self.a.store.get_document_chunks(d.doc_id)[:3])
                n = reg.add(Source(0, f"{head}{d.source_file}", d.doc_id, "", d.source_file, "1", body, anchor="1"))
                lines.append(f"- {code}: có trong kho [{n}]")
            else:
                lines.append(f"- {code}: không tìm thấy trong phần kho bạn được xem")
        return lines

    def _self_ids(self, att: Attachment) -> set:
        """Văn bản gửi lên đã có trong kho (doc_id = md5 file): loại chính nó và các file cùng số hiệu (phụ lục, bản ký)
        khỏi kết quả, để không đối chiếu văn bản với chính nó."""
        ids = {att.md5}
        doc = self.a.store.get_documents([att.md5]).get(att.md5)
        if doc and doc.so_hieu and "/" in doc.so_hieu and doc.so_hieu.split("/")[0].strip():
            ids |= {d.doc_id for d in self.a.store.find_documents_by_code(doc.so_hieu, limit=20)
                    if normalize_code(d.so_hieu or "") == normalize_code(doc.so_hieu)}
        return ids

    def stream(self, att: Attachment, text: str, request: str, filters: Optional[Filters],
               used_doc_ids: List[str]) -> Iterator[str]:
        """used_doc_ids: danh sách được bổ sung dần các văn bản đã gửi vào LLM (để gateway ghi nhật ký truy cập)."""
        org = self.a.cfg.organization
        upload = [att.md5]                                  # file gửi lên cũng qua bộ chặn (md5 trong danh sách mật)
        body = text[: self.max_chars]
        yield f"**Ý kiến tham khảo về `{att.name}`**\n\n"
        if len(text) > self.max_chars:
            yield f"> Văn bản dài, chỉ phân tích {self.max_chars:,} ký tự đầu.\n\n".replace(",", ".")

        raw = self._complete(prompts.REVIEW_EXTRACT_SYSTEM.format(max_sections=self.max_sections),
                             prompts.REVIEW_EXTRACT_USER.format(text=body), upload)
        outline = parse_outline(raw, body, self.max_sections)
        question = request.strip() or outline.question or "Nhận xét và cho ý kiến về văn bản này"
        if outline.summary:
            yield f"**Tóm tắt văn bản:** {outline.summary}\n\n"

        reg = SourceRegistry()
        context_parts: List[str] = [body]
        exclude = self._self_ids(att)
        doc_date = _vn_date(outline.date) or "không rõ"
        cited = self._cited_codes(outline.codes, filters, reg, exclude)
        if cited:
            yield "**Văn bản được viện dẫn:**\n" + "\n".join(cited) + "\n\n"
        used_doc_ids.extend(s.doc_id for s in reg.sources)

        yield "**Đối chiếu theo mục**\n\n| Mục | Nhận định |\n|---|---|\n"
        rows: List[Tuple[str, str]] = []
        for sec in outline.sections:
            query = f"{sec.name}. {sec.content}"[:600]
            res = self.a.engine.search(query, filters, k=self.k + 1)
            evidence = [ev for ev in res.evidence if ev.doc.doc_id not in exclude][: self.k]
            if not evidence:
                verdict = f"**{LABELS[3]}** – không tìm thấy tài liệu nội bộ liên quan."
            else:
                context, local = build_context(evidence, self.budget)
                dates = {ev.doc.doc_id: ev.doc.ngay_ban_hanh for ev in evidence}
                context += "\n\nNGÀY BAN HÀNH: " +"; ".join(f"[{s.n}] {_vn_date(dates.get(s.doc_id, ''))}" for s in local)
                doc_ids = [s.doc_id for s in local]
                used_doc_ids.extend(d for d in doc_ids if d not in used_doc_ids)
                answer = self._complete(prompts.REVIEW_COMPARE_SYSTEM.format(org=org),
                                        prompts.REVIEW_COMPARE_USER.format(name=sec.name, content=sec.content,
                                                                           context=context, date=doc_date),
                                        upload + doc_ids)
                verdict = reg.renumber(answer.strip(), local)
                context_parts.append(context)
            rows.append((sec.name, verdict))
            yield f"| {_one_line(sec.name)} | {_one_line(verdict)} |\n"

        table = "\n".join(f"- {name}: {_one_line(v)}" for name, v in rows)
        yield "\n"
        parts: List[str] = []
        self.a._check_outbound(upload + used_doc_ids)
        for piece in self.a.llm.stream(prompts.REVIEW_FINAL_SYSTEM.format(org=org),
                                       prompts.REVIEW_FINAL_USER.format(question=question, summary=outline.summary or "(không có)",
                                                                        table=table),
                                       temperature=self.a.cfg.temperature):
            parts.append(piece)
            yield piece
        final = "".join(parts)

        all_text = table + "\n" + final
        chosen = cited_sources(all_text, reg.sources) if re.search(r"\[\d+\]", all_text) else []
        block = sources_block(chosen, linker=self.a.linker)
        if block:
            yield "\n\n" + block
        notes = ["Đây là ý kiến tham khảo do trợ lý tổng hợp từ tài liệu nội bộ; quyết định thuộc người có thẩm quyền."]
        facts = unsupported_facts(final, "\n".join(context_parts))
        if facts:
            notes.append("Cần kiểm tra – số liệu/mã không thấy trong văn bản gửi lên và tài liệu nguồn: " + ", ".join(facts[:10]))
        yield "\n\n" + "\n".join(f"> {n}" for n in notes)
