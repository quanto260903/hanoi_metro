"""Mở rộng viết tắt / đồng nghĩa (src/text/abbrev.py)."""
from src.text.abbrev import AbbreviationDictionary, AbbreviationEntry


def test_full_form_expands_to_abbreviation_and_its_synonyms_only():
    d = AbbreviationDictionary([
        AbbreviationEntry("MOU", ["biên bản ghi nhớ", "thỏa thuận hợp tác"], "chung", True),
        AbbreviationEntry("VT", ["văn thư"], "van_thu", True),
        AbbreviationEntry("VT", ["vận tải"], "don_vi", True),
    ])
    (e,) = d.expand("thỏa thuận hợp tác với trường đại học")
    assert e.alternatives == ["MOU", "biên bản ghi nhớ"]
    (e,) = d.expand("bộ phận vận tải")
    assert e.alternatives == ["VT"]                    # không lan sang nghĩa khác của cùng viết tắt ("văn thư")
    (e,) = d.expand("tìm MOU với đại học")
    assert e.alternatives == ["biên bản ghi nhớ", "thỏa thuận hợp tác"]
