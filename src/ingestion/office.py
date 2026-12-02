"""
Hanoi Metro AI Agent - Nạp file Word (.docx) và Excel (.xlsx) của kho vào cùng luồng với PDF.

Mỗi file được chuyển thành Markdown cùng định dạng bước ghép PDF sinh ra (frontmatter + thẻ <!-- TRANG n [LUỒNG] -->)
trong data/corpus_md/<md5>.md và ghi vào corpus.db (trạng thái "assembled"), nên các bước sau dùng nguyên:
    python -m src.ingestion.office chay            # chuyển (chạy trên máy, không gọi API)
    python -m src.cli index --dir data/corpus_md   # nạp chỉ mục (chỉ file mới/đổi)
    python -m src.indexing.enrich chay             # trường bổ sung theo luật
    python -m src.map dung                         # dựng lại bản đồ

- Word: đoạn văn, tiêu đề (kiểu Heading/Title) và bảng giữ cấu trúc; không có khái niệm trang nên cả file là trang 1.
- Excel: mỗi sheet là một "trang" (bảng Markdown, dòng đầu có dữ liệu làm tiêu đề), giới hạn dòng/cột mỗi sheet.
- An toàn: bỏ qua file trong danh sách chặn tài liệu mật và file có dòng dấu "MẬT/TỐI MẬT/TUYỆT MẬT" đứng riêng.
- Phạm vi mặc định: thư mục văn thư và "Nguồn cho AI" (như phần PDF), trừ thư mục thử nghiệm dùng một lần.
  Bản .doc/.xls định dạng cũ chưa đọc được (cần chuyển sang .docx/.xlsx).
"""

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

from src.text.normalize import fold

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
INCLUDE = ("ho so copy tu may van thu/", "nguon cho ai/")
EXCLUDE = ("nguon cho ai/test (dung 1 lan xong xoa)",)
MAX_ROWS, MAX_COLS, MAX_CELL = 3000, 40, 500
_RX_HEADING = re.compile(r"(heading|tieude|title|chuong|muc)\s*(\d?)", re.I)


def in_scope(rel: str) -> bool:
    f = fold(rel.replace("\\", "/"))
    return f.startswith(INCLUDE) and not f.startswith(EXCLUDE)


def _cell(text: str) -> str:
    text = " ".join(text.split())[:MAX_CELL]
    return text.replace("|", "\\|")


def _table(rows: Sequence[Sequence[str]]) -> str:
    rows = [list(r) for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    head, body = rows[0], rows[1:]
    out = ["| " + " | ".join(_cell(c) or " " for c in head) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in body]
    return "\n".join(out)


# ---------------------------------------------------------------------- Word
def _para_text(p: ET.Element) -> str:
    parts: List[str] = []
    for node in p.iter():
        if node.tag == W + "t":
            parts.append(node.text or "")
        elif node.tag == W + "tab":
            parts.append(" ")
        elif node.tag in (W + "br", W + "cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _heading_level(p: ET.Element) -> int:
    style = p.find(f"{W}pPr/{W}pStyle")
    m = _RX_HEADING.search(style.get(W + "val", "")) if style is not None else None
    return min(int(m.group(2) or 1), 4) if m else 0


def docx_markdown(data: bytes) -> str:
    with zipfile.ZipFile(_bytes_io(data)) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    blocks: List[str] = []
    for el in list(body) if body is not None else []:
        if el.tag == W + "p":
            text = _para_text(el)
            if text:
                level = _heading_level(el)
                blocks.append(f"{'#' * level} {text}" if level else text)
        elif el.tag == W + "tbl":
            rows = []
            for tr in el.iter(W + "tr"):
                rows.append(["<br>".join(t for t in (_para_text(p) for p in tc.iter(W + "p")) if t)
                             for tc in tr.findall(W + "tc")])
            table = _table(rows)
            if table:
                blocks.append(table)
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------- Excel
def xlsx_pages(data: bytes) -> List[str]:
    from openpyxl import load_workbook
    wb = load_workbook(_bytes_io(data), read_only=True, data_only=True)
    pages: List[str] = []
    try:
        for ws in wb.worksheets:
            rows: List[List[str]] = []
            for row in ws.iter_rows(max_col=MAX_COLS, values_only=True):
                cells = ["" if v is None else str(v) for v in row]
                if any(c.strip() for c in cells):
                    rows.append(cells)
                if len(rows) >= MAX_ROWS:
                    break
            if not rows:
                continue
            last = max(max((i for i, c in enumerate(r) if c.strip()), default=0) for r in rows) + 1
            pages.append(f"## Sheet: {ws.title}\n\n{_table([r[:last] for r in rows])}")
    finally:
        wb.close()
    return pages


def _bytes_io(data: bytes):
    import io
    return io.BytesIO(data)


# ---------------------------------------------------------------------- chuyển cả kho
@dataclass
class OfficeFile:
    rel: str
    md5: str
    kind: str          # DOCX | XLSX
    data: bytes


def scan(root: Path) -> Iterable[OfficeFile]:
    """File .docx/.xlsx trong phạm vi, mỗi nội dung (md5) một lần; bỏ file khóa tạm của Office (~$…)."""
    seen = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith("~$") or path.suffix.lower() not in (".docx", ".xlsx"):
            continue
        rel = path.relative_to(root).as_posix()
        if not in_scope(rel):
            continue
        data = path.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        if md5 in seen:
            continue
        seen.add(md5)
        yield OfficeFile(rel, md5, path.suffix.lower().lstrip(".").upper(), data)


def to_markdown(f: OfficeFile, root: Path) -> Tuple[str, int]:
    pages = [docx_markdown(f.data)] if f.kind == "DOCX" else xlsx_pages(f.data)
    pages = [p for p in pages if p.strip()]
    name = Path(f.rel).name
    head = [
        "---",
        f"title: {json.dumps(Path(name).stem, ensure_ascii=False)}",
        f"source_file: {json.dumps(name, ensure_ascii=False)}",
        f"source_path: {json.dumps((root / f.rel).as_posix(), ensure_ascii=False)}",
        f"md5_hash: \"{f.md5}\"",
        f"total_pages: {len(pages)}",
        f"processed_at: \"{datetime.now().isoformat(timespec='seconds')}\"",
        "vlm_model: \"office\"",
        "classification_summary:",
        f"  {f.kind}: {len(pages)}",
        "---",
    ]
    body = [f"<!-- TRANG {i} [{f.kind}] -->\n\n{p}" for i, p in enumerate(pages, start=1)]
    return "\n".join(head) + "\n\n" + "\n\n".join(body) + "\n", len(pages)


def convert(root: Path, out_dir: Path, is_blocked: Callable[[str], bool], is_secret: Callable[[str], bool],
            record: Optional[Callable[[str, str, str], None]] = None, force: bool = False,
            limit: Optional[int] = None, dry_run: bool = False) -> Dict[str, int]:
    stats = {"docx": 0, "xlsx": 0, "da_co": 0, "chan_mat": 0, "rong": 0, "loi": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for f in scan(root):
        if limit is not None and done >= limit:
            break
        out = out_dir / f"{f.md5}.md"
        if out.exists() and not force:
            stats["da_co"] += 1
            continue
        if is_blocked(f.md5):
            stats["chan_mat"] += 1
            continue
        try:
            md, n = to_markdown(f, root)
        except Exception as e:                  # file hỏng / có mật khẩu: bỏ qua, không dừng cả lượt
            stats["loi"] += 1
            print(f"  LỖI {f.rel}: {type(e).__name__}", file=sys.stderr)
            continue
        if not n:
            stats["rong"] += 1
            continue
        if is_secret(md):
            stats["chan_mat"] += 1
            continue
        done += 1
        stats[f.kind.lower()] += 1
        if not dry_run:
            out.write_text(md, encoding="utf-8")
            if record:
                record(f.md5, f.rel.replace("/", "\\"), str(out))
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chuyển file Word/Excel của kho thành Markdown để nạp chỉ mục")
    ap.add_argument("command", choices=["chay"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true", help="chuyển lại cả file đã có Markdown")
    ap.add_argument("--dry-run", action="store_true", help="chỉ đếm, không ghi file")
    args = ap.parse_args(argv)

    from src.config import settings
    from src.files.scan import has_secret_stamp
    from src.indexing.indexer import Blocklist
    from src.ingestion.corpus import CorpusStore

    root = Path(os.getenv("CORPUS_ROOT", r"D:\40GB"))          # cùng thư mục gốc và thư mục ra với bước ghép PDF
    out_dir = settings.project_root / os.getenv("CORPUS_MD_DIR", "data/corpus_md")
    blocklist = Blocklist.from_dir(settings.retrieval.blocklist_dir)
    if not blocklist.configured:
        print(f"Danh sách chặn tài liệu mật chưa cấu hình ({blocklist.problem}); dừng để không nạp nhầm tài liệu mật.")
        return 1
    store = CorpusStore(settings.project_root / "data" / "corpus.db")
    stats = convert(root, out_dir, blocklist.is_blocked,
                    lambda md: has_secret_stamp(md[:6000]),
                    record=lambda md5, rel, out: store.set_file(md5, rel, "assembled", out),
                    force=args.force, limit=args.limit, dry_run=args.dry_run)
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
