"""Load the AI Act (PDF or pre-extracted text) and clean it into lines.

Output of this module is a flat list of :class:`Line` objects: cleaned
text plus the page it came from. The parser works only on that list, so
it does not care whether the source was a PDF or a text file.

Cleaning removes what is layout, not law:
  * revision marks and private-use glyphs left by the EP's PDF export,
  * page-number lines,
  * footnote blocks at the bottom of each page (and their in-text markers).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Line:
    """One cleaned, non-empty line of the document."""

    text: str
    page: int  # 1-based page number in the source PDF


# Characters that are artefacts of the PDF, mapped to their replacement.
_CHAR_MAP = {
    "▌": "",  # "▌" marks where text was deleted during negotiations
    "": "",  # private-use asterisk glyph
    "­": "",  # soft hyphen
    " ": " ",  # non-breaking space
    "\x02": "-",  # hyphen glyph some extractors emit as a control char
}
_CHAR_TABLE = str.maketrans(_CHAR_MAP)

# A footnote starts with its number, a space and a capitalised word:
# "12 Regulation (EU) 2016/679 of ...". Body paragraphs use "12. " (with a
# dot), so they never match.
_FOOTNOTE_START = re.compile(r"^(\d{1,3})\s+[A-Z]")
_PAGE_NUMBER = re.compile(r"^[-–\s]*\d{1,3}[-–\s]*$")
_RECITALS_START = "Whereas:"


def load_pages(path: Path) -> list[str]:
    """Return the raw text of each page.

    * ``.pdf``: extracted with pypdf (pure Python, permissive licence).
    * ``.txt``: pages separated by a form feed character (``\\f``).
    """
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # imported lazily: only needed for PDFs

        reader = PdfReader(str(path))
        return [page.extract_text() or "" for page in reader.pages]
    return path.read_text(encoding="utf-8").split("\f")


def _clean_line(raw: str) -> str:
    """Drop artefact characters and collapse whitespace."""
    return re.sub(r"\s+", " ", raw.translate(_CHAR_TABLE)).strip()


def _split_footnotes(
    lines: list[str], last_number: int, strict: bool
) -> tuple[list[str], list[int]]:
    """Separate a page into body lines and the numbers of its footnotes.

    Footnotes are numbered consecutively through the document, so a line
    only counts as a footnote start if its number continues the sequence.
    That check is what stops a wrapped body line such as
    "11 March 2008 on common rules ..." from being mistaken for one.

    Args:
        lines: cleaned lines of one page.
        last_number: number of the last footnote seen on earlier pages.
        strict: if False, the counter may restart at 1 (the EP resolution
            in front of the Act has its own footnote numbering).
    """
    for i, line in enumerate(lines):
        match = _FOOTNOTE_START.match(line)
        if not match:
            continue
        number = int(match.group(1))
        continues = last_number < number <= last_number + 3  # tolerate small gaps
        restarts = not strict and number == 1
        if not (continues or restarts):
            continue
        # Everything from here to the end of the page is footnote text.
        numbers = [number]
        for tail in lines[i + 1 :]:
            m = _FOOTNOTE_START.match(tail)
            if m and numbers[-1] < int(m.group(1)) <= numbers[-1] + 3:
                numbers.append(int(m.group(1)))
        return lines[:i], numbers
    return lines, []


def _strip_markers(line: str, numbers: list[int]) -> str:
    """Remove in-text footnote markers, e.g. 'the Council12,' -> 'the Council,'."""
    for number in numbers:
        line = re.sub(rf"(?<=[A-Za-z)’]){number}(?=[\s,;.:)]|$)", "", line)
    return line


def clean_pages(pages: list[str]) -> list[Line]:
    """Turn raw page texts into cleaned lines with page numbers."""
    out: list[Line] = []
    last_footnote = 0
    in_act = False  # becomes True once the recitals begin

    for page_no, page in enumerate(pages, start=1):
        lines = [c for c in (_clean_line(raw) for raw in page.splitlines()) if c]

        # Page numbers sit alone on the first or last line of a page.
        if lines and _PAGE_NUMBER.match(lines[0]):
            lines = lines[1:]
        if lines and _PAGE_NUMBER.match(lines[-1]):
            lines = lines[:-1]

        if not in_act and _RECITALS_START in lines:
            in_act = True
        lines, numbers = _split_footnotes(lines, last_footnote, strict=in_act)
        if numbers:
            last_footnote = numbers[-1]
            lines = [_strip_markers(line, numbers) for line in lines]

        out.extend(Line(text=line, page=page_no) for line in lines if line)
    return out


def load_lines(path: Path) -> list[Line]:
    """Convenience wrapper: file path -> cleaned lines."""
    return clean_pages(load_pages(path))
