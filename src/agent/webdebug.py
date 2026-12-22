"""
Hanoi Metro AI Agent - Nhật ký kiểm tra tìm / đọc web (WEB_DEBUG_LOG=on, CHỈ DÙNG Ở BẢN TEST).

Mỗi câu hỏi đi qua agent ghi một file Markdown vào WEB_DEBUG_DIR (mặc định data/web_kiem_tra/) để người kiểm tra đọc được:
agent tìm gì, chọn đọc trang nào, theo bậc nào, con đọc nhận chữ gì và ghi chép gì, mỗi bước mất bao lâu, câu trả lời cuối.

Khác quy tắc chung của hệ thống (nhật ký không ghi nội dung): file này CÓ ghi câu hỏi và câu trả lời, nên mặc định tắt và chỉ
bật ở bản test. Không ghi nội dung văn bản nội bộ (chỉ ghi câu tìm kho, không ghi kết quả). File cũ hơn KEEP_DAYS ngày tự xóa.
Toàn văn trang mà con đọc nhận (bậc 3) để ở file .txt cạnh file chính.
"""

import re
import time
from pathlib import Path
from typing import List, Optional, Sequence

KEEP_DAYS = 7
HEAD, TAIL = 2500, 1200          # số ký tự đầu / cuối trang in trong file chính


def _slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text or "an_danh")[:40]


def _cleanup(folder: Path) -> None:
    limit = time.time() - KEEP_DAYS * 86400
    for f in folder.glob("*"):
        try:
            if f.is_file() and f.stat().st_mtime < limit:
                f.unlink()
        except OSError:
            pass


def _block(text: str) -> str:
    return "```text\n" + (text or "").replace("```", "ʼʼʼ") + "\n```"


def write_report(folder: Path, user: str, question: str, usage: dict, turns: Sequence[tuple], trace: Sequence[dict],
                 answer: str, now: Optional[float] = None) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _cleanup(folder)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    base = f"{stamp}_{_slug(user)}"
    path = folder / f"{base}.md"
    searches = [e for e in trace if e.get("kind") == "tim"]
    reads = [e for e in trace if e.get("kind") not in ("tim", "kho", "tep")]
    tiers = {}
    for e in reads:
        tiers[str(e.get("tier", "?"))] = tiers.get(str(e.get("tier", "?")), 0) + 1
    lines: List[str] = [
        f"# Kiểm tra tìm / đọc web – {time.strftime('%d/%m/%Y %H:%M:%S', time.localtime(now))}",
        "",
        f"- **Tài khoản:** {user or '(không rõ)'}",
        f"- **Câu hỏi:** {question}",
        f"- **Tổng thời gian:** {usage.get('seconds')} s · **lượt gọi con chính:** {usage.get('llm_calls')} · "
        f"**token vào / đệm / ra:** {usage.get('tokens_in')} / {usage.get('tokens_cached', 0)} / {usage.get('tokens_out')}",
        f"- **Tìm web:** {len(searches)} lần · **đọc trang:** {len(reads)} lần "
        f"(bậc 2 – đoạn liên quan: {tiers.get('2', 0)}, bậc 3 – đọc cả trang: {tiers.get('3', 0)}, "
        f"trang ngắn đưa nguyên văn: {tiers.get('3_ngan', 0)}, nguyên văn: {tiers.get('nguyen_van', 0)})"
        + (f" · **con đọc:** {usage.get('reader_pages')} trang, {usage.get('reader_tokens_in')} token vào, "
           f"{usage.get('reader_tokens_out')} ra" if usage.get("reader_pages") else ""),
        "",
        "## Các lượt của con chính",
        "",
        "| # | bắt đầu (s) | mất (s) | token vào (đệm) | ra | quyết định |",
        "|---|---|---|---|---|---|",
    ]
    for i, (start, secs, tin, cached, tout, calls) in enumerate(turns, 1):
        what = "<br>".join(c.replace("|", "/") for c in calls) or "**viết câu trả lời**"
        lines.append(f"| {i} | {start} | {secs} | {tin} ({cached}) | {tout} | {what} |")
    lines += ["", "## Từng bước tìm / đọc (theo thời gian xong)", ""]
    full_texts: List[str] = []
    for n, e in enumerate(sorted(trace, key=lambda x: x.get("t", 0)), 1):
        if e.get("kind") == "tim":
            lines.append(f"### {n}. Tìm{' KỸ' if e.get('deep') else ''}: `{e.get('query')}` – xong lúc {e.get('t')} s"
                         f"{', mất ' + str(e.get('seconds')) + ' s' if e.get('seconds') is not None else ''} – {e.get('status')}")
            for label, title, url, date in e.get("hits") or []:
                lines.append(f"- [{label}] {title} {('(' + date + ')') if date else ''}  \n  {url}")
            lines.append("")
            continue
        if e.get("kind") in ("kho", "tep"):            # chỉ tên lệnh + thời gian, không ghi nội dung kho / nội dung file
            lines += [f"### {n}. {e.get('what')}: `{e.get('ref')}` – xong lúc {e.get('t')} s, mất {e.get('seconds')} s"
                      f" – {e.get('status')}", ""]
            continue
        tier = e.get("tier")
        name = {2: "bậc 2 – đoạn liên quan (Exa)", 3: "bậc 3 – con đọc đọc cả trang",
                "nguyen_van": "nguyên văn quanh từ khóa",
                "3_ngan": "bậc 3 – trang ngắn, đưa nguyên văn"}.get(tier, "")
        lines.append(f"### {n}. Đọc [{e.get('label', '?')}] {name} – xong lúc {e.get('t')} s"
                     f"{', mất ' + str(e.get('seconds')) + ' s' if e.get('seconds') is not None else ''} – {e.get('status')}")
        lines.append(f"- Địa chỉ: {e.get('url')}")
        if e.get("purpose"):
            lines.append(f"- Mục đích đọc: {e.get('purpose')}")
        if e.get("via"):
            lines.append(f"- Lấy nội dung: {e.get('via')}, tải mất {e.get('fetch_seconds')} s")
        if e.get("chars") is not None:
            lines.append(f"- Số ký tự đưa vào: {e.get('chars')}")
        if e.get("reader_seconds") is not None:
            tin, tout = e.get("reader_tokens") or (0, 0)
            lines.append(f"- Con đọc: {e.get('reader_seconds')} s, {tin} token vào, {tout} token ra, "
                         f"{e.get('unverified', 0)} trích dẫn không khớp")
        text = e.get("input")
        if text:
            if tier == 3 and len(text) > HEAD + TAIL:
                side = f"{base}_trang{n}.txt"
                (folder / side).write_text(text, encoding="utf-8")
                full_texts.append(side)
                lines += [f"- Chữ con đọc nhận (đầu {HEAD} + cuối {TAIL} ký tự; toàn văn: `{side}`):",
                          _block(text[:HEAD] + "\n\n[… lược …]\n\n" + text[-TAIL:])]
            else:
                lines += ["- Chữ đưa cho con chính / con đọc:", _block(text)]
        if e.get("notes"):
            lines += ["- **Bản ghi chép con đọc viết ra:**", _block(e["notes"])]
        lines.append("")
    lines += ["## Câu trả lời cuối", "", answer or "(không có)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
