from src.indexing.document import pending_pages, read_frontmatter
from src.indexing.structured import StructuredChunker

MD = """---
title: "Báo cáo"
source_file: "bc.pdf"
md5_hash: "{md5}"
total_pages: 9
{extra}---

<!-- TRANG 1 [DIRECT_TEXT] -->

BÁO CÁO tình hình bảo trì thiết bị.
"""


def test_scanned_pages_waiting_for_vlm_are_recorded_on_the_document(tmp_path):
    partial = tmp_path / "a.md"
    partial.write_text(MD.format(md5="a" * 32, extra="pending_api_pages: 4\n"), encoding="utf-8")
    full = tmp_path / "b.md"
    full.write_text(MD.format(md5="b" * 32, extra=""), encoding="utf-8")
    assert read_frontmatter(partial)["md5_hash"] == "a" * 32 and pending_pages(read_frontmatter(partial)) == 4
    assert pending_pages(read_frontmatter(full)) == 0
    assert pending_pages({"pending_api_pages": "x"}) == 0
    chunker = StructuredChunker()
    assert chunker.chunk_file(partial)[0].pending_pages == 4
    assert chunker.chunk_file(full)[0].pending_pages == 0


def test_file_without_frontmatter_has_no_metadata(tmp_path):
    p = tmp_path / "c.md"
    p.write_text("# Không có frontmatter\n", encoding="utf-8")
    assert read_frontmatter(p) == {}
