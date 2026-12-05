"""Parser tests: a small synthetic act for the rules, the real Act for the result."""

from __future__ import annotations

from pathlib import Path

import pytest

from copilot.ingest.loader import clean_pages
from copilot.ingest.parser import _split_points, parse_file, parse_lines, validate

# Two "pages" that exercise every structural rule the parser has.
MINI_ACT = [
    """Some resolution text that must be ignored
Whereas:
(1) First recital mentions the Council1, and
continues on a second line.
(2) Second recital refers to Article 2 of this Regulation and to
Article 9 of Regulation (EU) 2016/679.
1 OJ C 1, 1.1.2024, p. 1.
""",
    """HAVE ADOPTED THIS REGULATION:
CHAPTER I
GENERAL PROVISIONS
Article 1
Subject matter
1. First paragraph of the article that ends in the year
2. Second paragraph refers to Annex I.
Article 2
A long title that wraps
onto a second line
The only paragraph, without a number.
Done at Brussels,
ANNEX I
List of things
1. First item.
2. Second item.
""",
]

REAL_TEXT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai_act_en.txt"


@pytest.fixture(scope="module")
def mini() -> dict:
    chunks = parse_lines(clean_pages(MINI_ACT))
    return {c.chunk_id: c for c in chunks}


def test_mini_structure(mini: dict) -> None:
    assert list(mini) == [
        "Recital 1", "Recital 2", "Article 1(1)", "Article 1(2)", "Article 2", "Annex I",
    ]  # fmt: skip


def test_footnote_and_marker_are_removed(mini: dict) -> None:
    text = mini["Recital 1"].text
    assert "OJ C" not in text  # footnote block dropped
    assert "Council," in text  # in-text marker "Council1" cleaned
    assert text.endswith("continues on a second line.")  # wrapped line joined


def test_metadata(mini: dict) -> None:
    chunk = mini["Article 1(2)"]
    assert (chunk.title, chunk.chapter, chunk.chapter_title) == (
        "Subject matter", "I", "GENERAL PROVISIONS",
    )  # fmt: skip
    assert chunk.paragraph == "2" and chunk.page_start == 2
    assert mini["Article 2"].title == "A long title that wraps onto a second line"
    assert "Done at" not in mini["Article 2"].text


def test_refs_skip_other_legal_acts(mini: dict) -> None:
    assert mini["Recital 2"].refs == ["Article 2"]  # not Article 9 of the GDPR
    assert mini["Article 1(2)"].refs == ["Annex I"]


def test_roman_subpoints_are_not_letters() -> None:
    labels = ["a", "b", "i", "ii", "c", "d", "e", "f", "g", "h", "i", "j"]
    lines = clean_pages(["\n".join(f"({label}) text" for label in labels)])
    _, points = _split_points(lines)
    # The first "(i)" is a roman sub-point of (b); the second is the letter i.
    assert [label for label, _ in points] == list("abcdefghij")


def test_long_unit_is_split_by_points() -> None:
    body = "\n".join(f"({c}) " + "word " * 30 for c in "abc")
    page = (
        "Whereas:\n(1) Recital.\nHAVE ADOPTED THIS REGULATION:\nArticle 1\nTitle\n"
        f"1. The following is prohibited:\n{body}\nANNEX I\nTitle\nText."
    )
    chunks = {c.chunk_id: c for c in parse_lines(clean_pages([page]), max_words=50)}
    assert {"Article 1(1)(a)", "Article 1(1)(b)", "Article 1(1)(c)"} <= set(chunks)
    assert chunks["Article 1(1)(b)"].context == "1. The following is prohibited:"


@pytest.mark.skipif(not REAL_TEXT.exists(), reason="bundled Act text not present")
def test_real_act() -> None:
    chunks = parse_file(REAL_TEXT)
    assert validate(chunks) == []  # 180 recitals, 113 articles, 13 annexes
    by_id = {c.chunk_id: c for c in chunks}
    assert "subliminal" in by_id["Article 5(1)(a)"].text
    assert by_id["Article 5(1)(a)"].context == "1. The following AI practices shall be prohibited:"
    assert by_id["Article 6(2)"].refs == ["Annex III"]
    assert "‘provider’ means" in by_id["Article 3(3)"].text
    assert "recruitment" in by_id["Annex III(4)"].text
    assert by_id["Article 50(1)"].chapter == "IV"
    assert max(c.n_words for c in chunks) < 350  # fits the 512-token models
