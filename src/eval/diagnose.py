"""
Chẩn đoán MỘT câu hỏi được trả lời không đạt: chạy lại từng bước của luồng hỏi đáp với đúng quyền của người hỏi
và chỉ ra bước hỏng.

    python -m src.cli chan-doan "<câu hỏi>" --nguoi <email> [--dung <số hiệu hoặc doc_id> ...] [--tra-loi "<câu đã nhận>"]

Không gọi LLM, không ghi câu hỏi vào nhật ký. Câu hỏi chỉ được lưu khi người chạy lệnh chủ động dùng --luu
(thêm vào bộ câu hỏi đo, để mỗi lần sửa code đo lại được câu này).

Các bước kiểm tra (theo đúng thứ tự gateway xử lý):
  1. Người hỏi: có được dùng hỏi đáp không, được xem phòng nào.
  2. Hỏi lại từ lạ: câu có bị chặn ở "Cần làm rõ" không.
  3. Rẽ nhánh: câu có bị hiểu là câu hỏi nhiệm vụ / quan hệ văn bản / liệt kê không.
  4. Phân tích câu hỏi: số hiệu, viết tắt, năm, loại văn bản.
  5. Bản đồ thực thể: thu hẹp về phạm vi nào; so kết quả khi tắt bản đồ.
  6. Tìm kiếm: các đoạn tìm được, nhánh lỗi, văn bản liên quan nằm ngoài quyền xem.
  7. Văn bản đúng (khi có --dung): có trong kho không, người hỏi có quyền không, đọc được bao nhiêu trang,
     xếp hạng thứ mấy, có tới được LLM không.
  8. Câu trả lời (khi có --tra-loi): LLM có trích dẫn văn bản đúng không.
"""

import copy
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from src.access.policy import AccessPolicy, Principal
from src.agent.assistant import build_context
from src.indexing.models import DocRecord
from src.store.base import Filters
from src.text.codes import normalize_code
from src.text.normalize import fold

OK, THONG_TIN, CANH_BAO, LOI = "ok", "thong_tin", "canh_bao", "loi"
_ICON = {OK: "✓", THONG_TIN: "·", CANH_BAO: "!", LOI: "✗"}
_RX_DOC_ID = re.compile(r"^[0-9a-f]{32}$")
_NO_INFO = ("không có thông tin", "không tìm thấy", "không đề cập", "chưa có thông tin")


@dataclass
class Step:
    ten: str
    muc: str
    dong: List[str] = field(default_factory=list)


@dataclass
class Diagnosis:
    question: str
    steps: List[Step] = field(default_factory=list)
    causes: List[str] = field(default_factory=list)      # nguyên nhân, theo thứ tự bước
    expected_ids: List[str] = field(default_factory=list)

    def step(self, ten: str, muc: str, *dong: str, cause: str = "") -> Step:
        s = Step(ten, muc, [d for d in dong if d])
        self.steps.append(s)
        if cause:
            self.causes.append(cause)
        return s

    def report(self) -> str:
        lines = ["KẾT LUẬN"]
        if self.causes:
            lines += [f"  {i}. {c}" for i, c in enumerate(self.causes, 1)]
        else:
            lines.append("  Không thấy lỗi ở các bước trước LLM."
                         + ("" if self.expected_ids else " Cho biết văn bản đúng (--dung) để kiểm tra sâu hơn."))
        lines.append("")
        for i, s in enumerate(self.steps, 1):
            lines.append(f"[{_ICON[s.muc]}] {i}. {s.ten}")
            lines += [f"      {d}" for d in s.dong]
        return "\n".join(lines)

    def as_case(self, case_id: str) -> Optional[Dict]:
        """Dòng cho bộ câu hỏi đo (định dạng src/eval/bakeoff.py); None khi chưa biết văn bản đúng."""
        if not self.expected_ids:
            return None
        return {"id": case_id, "type": "chan_doan", "question": self.question,
                "answers": [{"doc_id": d} for d in self.expected_ids]}


def _doc_label(doc: DocRecord) -> str:
    head = f"{doc.so_hieu} – " if doc.so_hieu else ""
    return head + (doc.trich_yeu or doc.title or doc.source_file)[:90]


def _rank_of(evidence, doc_id: str) -> Optional[int]:
    return next((i for i, ev in enumerate(evidence, 1) if ev.doc.doc_id == doc_id), None)


def resolve_expected(store, ref: str) -> Optional[DocRecord]:
    """Số hiệu hoặc doc_id → văn bản trong kho (không lọc quyền: người chạy chẩn đoán là cán bộ kỹ thuật)."""
    ref = ref.strip()
    if _RX_DOC_ID.match(ref.lower()):
        return store.get_document(ref.lower())
    found = store.find_documents_by_code(ref, limit=5)
    exact = [d for d in found if d.so_hieu and normalize_code(d.so_hieu) == normalize_code(ref)]
    return (exact or found or [None])[0]


def diagnose(question: str, store, engine, *, policy: Optional[AccessPolicy] = None, email: str = "",
             clarifier=None, expected: Sequence[str] = (), answer: Optional[str] = None,
             budget_tokens: int = 6000, deep_k: int = 50) -> Diagnosis:
    d = Diagnosis(question)

    # 1 ---------------------------------------------------------------- người hỏi
    principal: Optional[Principal] = None
    filters: Optional[Filters] = None
    if policy is None or not policy.enabled:
        d.step("Người hỏi", THONG_TIN, "Phân quyền đang tắt: người hỏi xem toàn bộ kho.")
    else:
        principal = policy.resolve(email)
        filters = Filters(access=principal.scope)
        if "hoi_dap" not in principal.features:
            why = "chưa đăng ký hoặc chưa được duyệt" if not principal.registered else "vai trò không có chức năng hỏi đáp"
            d.step("Người hỏi", LOI, f"{email or '(không có email)'}: {why}.",
                   cause=f"Người hỏi không được dùng hỏi đáp ({why}): gateway trả lời từ chối, không tìm văn bản.")
        elif principal.scope is None:
            d.step("Người hỏi", OK, f"{email}: phòng {principal.phong or '-'}, được xem toàn bộ kho.")
        elif principal.scope.empty:
            d.step("Người hỏi", LOI, f"{email}: không được xem văn bản nào.",
                   cause="Người hỏi không được xem văn bản nào (phạm vi quyền rỗng).")
        else:
            extra = f", {len(principal.scope.doc_ids)} văn bản cấp riêng" if principal.scope.doc_ids else ""
            d.step("Người hỏi", OK, f"{email}: phòng {principal.phong or '-'}, xem nhãn "
                   f"{', '.join(sorted(principal.scope.phong)) or '-'}{extra}.")

    # 2 ---------------------------------------------------------------- hỏi lại từ lạ
    if clarifier is None:
        d.step("Hỏi lại từ lạ", THONG_TIN, "Bước hỏi lại đang tắt.")
    else:
        term = clarifier.unknown(question, set(clarifier.review.approved()), filters)
        if term:
            d.step("Hỏi lại từ lạ", CANH_BAO,
                   f"`{term}` không có trong bản đồ, từ điển và phần kho người hỏi được xem.",
                   "Các bước sau chạy như khi người dùng trả lời 'bỏ qua'.",
                   cause=f"Người dùng nhận câu 'Cần làm rõ' về `{term}` thay vì câu trả lời. Sửa: duyệt nghĩa "
                         f"(python -m src.map duyet-ten), thêm vào từ điển viết tắt, hoặc vào CLARIFY_IGNORE.")
        else:
            d.step("Hỏi lại từ lạ", OK, "Không có từ lạ: câu đi thẳng tới bước tìm kiếm.")

    # 3 ---------------------------------------------------------------- rẽ nhánh
    from src.agent.relations import parse_relation_question
    from src.agent.tasks import parse_task_question, unit_resolver
    routed = ""
    if hasattr(store, "tasks_query") and parse_task_question(question, unit_resolver(getattr(engine, "entity_map", None))):
        routed = "câu hỏi nhiệm vụ: tra bảng nhiệm vụ (doc_tasks), không tìm đoạn văn"
    elif hasattr(store, "doc_relations") and parse_relation_question(question):
        routed = "câu hỏi quan hệ văn bản (thay thế, căn cứ, hiệu lực): tra bảng doc_relations, không tìm đoạn văn"
    res = engine.search(question, filters)
    if not routed and res.query.listing and res.listing:
        routed = "yêu cầu liệt kê: trả danh sách văn bản, không gọi LLM"
    if routed:
        d.step("Rẽ nhánh", CANH_BAO, f"Câu được hiểu là {routed}.",
               cause=f"Câu được hiểu là {routed}. Nếu người hỏi không có ý đó thì câu trả lời lệch ngay từ đây.")
    else:
        d.step("Rẽ nhánh", OK, "Hỏi đáp thường: tìm đoạn văn rồi để LLM viết câu trả lời.")

    # 4 ---------------------------------------------------------------- phân tích câu hỏi
    q = res.query
    expansions = "; ".join(e.matched + " → " + ", ".join(e.alternatives) for e in q.expansions)
    info = [f"Số hiệu / mã: {', '.join(q.codes) or '-'}",
            f"Viết tắt mở rộng: {expansions or '-'}",
            f"Năm: {', '.join(map(str, q.years)) or '-'}; loại văn bản được hỏi: {', '.join(getattr(q, 'loai_hoi', []) or []) or '-'}"]
    if not q.terms and not q.codes:
        d.step("Phân tích câu hỏi", CANH_BAO, *info, "Không tách được từ nội dung nào.",
               cause="Câu hỏi không có từ nội dung (chỉ toàn từ dừng): tìm kiếm gần như ngẫu nhiên.")
    else:
        d.step("Phân tích câu hỏi", OK, *info)

    # 5 ---------------------------------------------------------------- bản đồ thực thể
    scope = res.map_scope
    plain_engine = None
    if getattr(engine, "entity_map", None) is None:
        d.step("Bản đồ thực thể", THONG_TIN, "Bản đồ thực thể đang tắt.")
    elif scope is None or not scope.hits:
        d.step("Bản đồ thực thể", THONG_TIN, "Không nhận ra đơn vị, tuyến, dự án… nào: tìm trên toàn kho.")
    else:
        plain_engine = copy.copy(engine)
        plain_engine.entity_map = None
        plain = plain_engine.search(question, filters)
        with_map = {ev.doc.doc_id for ev in res.evidence}
        kept = len(with_map & {ev.doc.doc_id for ev in plain.evidence})
        state = (f"quá rộng ({len(scope.doc_ids)} văn bản) nên không thu hẹp" if scope.too_broad
                 else f"thu hẹp về {len(scope.doc_ids)} văn bản")
        d.step("Bản đồ thực thể", OK, f"Nhận ra: {scope.describe(with_counts=True)}; {state}.",
               f"Tắt bản đồ thì {kept}/{len(with_map)} văn bản trong kết quả vẫn giữ nguyên.")

    # 6 ---------------------------------------------------------------- tìm kiếm
    context_ids: Dict[str, int] = {}
    if res.evidence:
        _, sources = build_context(res.evidence, budget_tokens)
        context_ids = {s.doc_id: s.n for s in sources}
    rows = [f"[{ev.rank}] {_doc_label(ev.doc)} (tr. {ev.pages}; nhánh {ev.branches})"
            + ("" if ev.doc.doc_id in context_ids else "  ← ngoài ngân sách ngữ cảnh") for ev in res.evidence]
    if res.degraded:
        d.step("Tìm kiếm", LOI, *rows, f"Nhánh lỗi: {', '.join(res.degraded)}.",
               cause=f"Nhánh tìm kiếm {', '.join(res.degraded)} đang lỗi: kết quả chỉ từ nhánh còn lại "
                     "(kiểm tra Qdrant / Ollama).")
    elif not res.evidence:
        d.step("Tìm kiếm", LOI, "Không tìm thấy đoạn nào trong phạm vi người hỏi được xem.",
               cause="Không tìm thấy đoạn nào trong phạm vi người hỏi được xem.")
    else:
        d.step("Tìm kiếm", OK, f"{len(res.evidence)} đoạn, {len(context_ids)} văn bản được đưa cho LLM:", *rows)
    if principal is not None and principal.scope is not None:
        unfiltered = engine.search(question, None)
        labels = store.access_labels([ev.doc.doc_id for ev in unfiltered.evidence])
        hidden = {ev.doc.doc_id for ev in unfiltered.evidence
                  if not AccessPolicy.can_view(principal, ev.doc.doc_id, labels.get(ev.doc.doc_id, []))}
        if hidden:
            msg = (f"Khi bỏ lọc quyền, {len(hidden)} văn bản trong kết quả đầu thuộc phạm vi người hỏi KHÔNG được xem "
                   "(không liệt kê ở đây).")
            d.step("Văn bản ngoài quyền", CANH_BAO, msg,
                   cause="Có văn bản liên quan nằm ngoài quyền xem của người hỏi: kiểm tra nhãn phòng của văn bản "
                         "hoặc quyền của người hỏi." if not res.evidence or len(hidden) * 2 >= len(unfiltered.evidence) else "")

    # 7 ---------------------------------------------------------------- văn bản đúng
    for ref in expected:
        doc = resolve_expected(store, ref)
        if doc is None:
            d.step(f"Văn bản đúng: {ref}", LOI, "Không có trong chỉ mục.",
                   cause=f"Văn bản {ref} không có trong chỉ mục (chưa nạp, hoặc là PDF scan chưa OCR).")
            continue
        d.expected_ids.append(doc.doc_id)
        lines = [_doc_label(doc), f"doc_id {doc.doc_id}"]
        name = f"Văn bản đúng: {ref}"
        if principal is not None:
            labels = store.access_labels([doc.doc_id]).get(doc.doc_id, [])
            if not AccessPolicy.can_view(principal, doc.doc_id, labels):
                d.step(name, LOI, *lines, f"Nhãn phòng: {', '.join(labels) or '(chưa gán)'}.",
                       cause=f"Người hỏi không có quyền xem {ref} (nhãn: {', '.join(labels) or 'chưa gán'}).")
                continue
        fields = store.doc_fields([doc.doc_id], ["ty_le_doc_duoc"]).get(doc.doc_id, {}) if hasattr(store, "doc_fields") else {}
        readable = fields.get("ty_le_doc_duoc")
        if readable is not None and float(readable.gia_tri or 1) < 0.9:
            lines.append(f"Mới đọc được {float(readable.gia_tri):.0%} số trang (phần còn lại là scan chưa OCR).")
            d.causes.append(f"{ref} mới đọc được {float(readable.gia_tri):.0%} số trang: nội dung cần có thể nằm "
                            "ở trang chưa đọc (cần đọc bù bằng VLM).")
        rank = _rank_of(res.evidence, doc.doc_id)
        if rank is not None and doc.doc_id in context_ids:
            lines.append(f"Hạng {rank}, đã đưa cho LLM với số [{context_ids[doc.doc_id]}].")
            muc = OK
        elif rank is not None:
            lines.append(f"Hạng {rank} nhưng không vừa ngân sách ngữ cảnh ({budget_tokens} token).")
            d.causes.append(f"{ref} tìm được (hạng {rank}) nhưng bị cắt vì ngân sách ngữ cảnh.")
            muc = LOI
        else:
            muc = LOI
            deep = engine.search(question, filters, k=deep_k)
            deep_rank = _rank_of(deep.evidence, doc.doc_id)
            free_rank = _rank_of(plain_engine.search(question, filters, k=deep_k).evidence, doc.doc_id) if plain_engine else None
            if free_rank is not None and (deep_rank is None or free_rank < deep_rank) and free_rank <= len(res.evidence):
                lines.append(f"Có bản đồ: hạng {deep_rank or f'>{deep_k}'}; tắt bản đồ: hạng {free_rank}.")
                d.causes.append(f"Bản đồ thực thể thu hẹp sai phạm vi: tắt bản đồ thì {ref} lên hạng {free_rank}.")
            elif deep_rank is not None:
                ev = deep.evidence[deep_rank - 1]
                lines.append(f"Hạng {deep_rank} (chỉ {len(res.evidence)} đoạn đầu được dùng); hạng theo nhánh: {ev.branches}.")
                d.causes.append(f"{ref} có trong kết quả nhưng xếp hạng thấp ({deep_rank}).")
            else:
                missing = _missing_terms(store, doc.doc_id, q.terms)
                lines.append(f"Không có trong {deep_k} kết quả đầu.")
                if missing:
                    lines.append(f"Từ trong câu hỏi không xuất hiện trong văn bản: {', '.join(missing)}.")
                d.causes.append(f"Tìm kiếm không thấy {ref}: câu hỏi dùng chữ khác nội dung văn bản"
                                + (f" ({', '.join(missing[:5])} không có trong văn bản)" if missing else "")
                                + ". Có thể thêm đồng nghĩa vào từ điển.")
        d.step(name, muc, *lines)

    # 8 ---------------------------------------------------------------- câu trả lời
    if answer is not None:
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        says_none = any(p in fold(answer) for p in map(fold, _NO_INFO))
        want = {context_ids[i] for i in d.expected_ids if i in context_ids}
        lines = [f"Trích dẫn trong câu trả lời: {', '.join(f'[{n}]' for n in sorted(cited)) or 'không có'}."]
        if want and not (want & cited):
            d.step("Câu trả lời", LOI, *lines,
                   cause="LLM đã có đoạn của văn bản đúng trong ngữ cảnh "
                         f"({', '.join(f'[{n}]' for n in sorted(want))}) nhưng không dùng: lỗi ở bước viết câu trả lời "
                         "(prompt / mô hình), hoặc đoạn được đưa vào không chứa ý cần.")
        elif says_none and res.evidence:
            d.step("Câu trả lời", CANH_BAO, *lines, "Câu trả lời nói không có thông tin dù đã tìm được đoạn.",
                   cause="LLM trả lời 'không có thông tin' dù đã tìm được đoạn: các đoạn tìm được không chứa ý cần "
                         "(lỗi tìm kiếm) hoặc LLM bỏ sót (thử --dung với văn bản đúng để phân biệt).")
        else:
            d.step("Câu trả lời", OK, *lines)
    return d


def _missing_terms(store, doc_id: str, terms: Sequence[str]) -> List[str]:
    text = fold(" ".join(c.text for c in store.get_document_chunks(doc_id)))
    return [t for t in dict.fromkeys(terms) if fold(t) not in text]
