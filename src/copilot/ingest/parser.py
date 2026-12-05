"""Parse the cleaned lines of the AI Act into structure-aware chunks.

The Act has three parts, and each is chunked along its own legal units:

  Recitals   "(12) ..."            -> one chunk per recital
  Articles   "Article 6" / "3. "   -> one chunk per numbered paragraph
  Annexes    "ANNEX III" / "4. "   -> one chunk per annex, section or item

A unit that is longer than ``max_words`` is split further, first along its
lettered points ("(a)", "(b)" - each keeps the introductory sentence as
``context``), and only as a last resort into sentence windows.

Why not fixed-size chunks? A legal citation has to point at a real unit
of the text ("Article 5(1)(a)"). Chunking along those units means every
retrieved passage *is* a citable provision, which is what makes citation
verification in Stage 2 possible.

All numbered markers are accepted only if they continue the expected
sequence (paragraph 3 must follow paragraph 2). This protects against
wrapped lines that happen to start with something like "13. ".
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

from copilot.ingest.loader import Line, load_lines
from copilot.ingest.models import Chunk, ChunkKind

# --------------------------------------------------------------------------
# Structural markers (matched against whole, already-cleaned lines)
# --------------------------------------------------------------------------
_RECITALS_START = "Whereas:"
_ENACTING_START = "HAVE ADOPTED THIS REGULATION:"
_SIGNATURE = re.compile(r"^Done at\b")

_CHAPTER = re.compile(r"^CHAPTER ([IVXL]+)$")
_SECTION = re.compile(r"^Section (\d+)$")
_ARTICLE = re.compile(r"^Article (\d{1,3})$")
_ANNEX = re.compile(r"^ANNEX ([IVXL]+)$")
# Annex sections: "Section A. Title", "Section B - Title" or a bare "Section 1".
_ANNEX_SECTION = re.compile(r"^Section ([A-Z]|\d+)(?:\s*[.\-–]\s*(.+))?$")

_PARAGRAPH = re.compile(r"^(\d{1,2})\.\s")  # "3. By derogation ..."
_NUM_POINT = re.compile(r"^\((\d{1,3})\)\s*")  # "(12) ..." recitals, definitions
_LETTER_POINT = re.compile(r"^\(([a-z]{1,4})\)\s*")  # "(a) ...", "(ii) ..."
# Lines that should start on their own row when a unit is rendered as text.
_STARTS_ITEM = re.compile(r"^(\((?:[a-z]{1,4}|\d{1,3})\)|[–—-]\s|\d{1,2}\.\s)")

_ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]

# Cross-references to other provisions of the Act ("Article 6(2)", "Annex III").
_REF = re.compile(r"\b(Article|Annex)\s+(\d{1,3}|[IVXL]+)\b((?:\(\w+\))*)")
# ... unless the reference points into a different legal act.
_EXTERNAL = re.compile(
    r"^(?:,?\s*(?:first|second|third)?\s*(?:sub)?paragraph\s*\w*|,?\s*points?\s*\(\w+\)"
    r"|\s*(?:and|or|to)\s*\(\w+\))*"
    r"\s*(?:of|to)\s+(?:Regulation|Directive|Decision|Council|Framework|the Treaty|"
    r"the Charter|TFEU|TEU|that (?:Regulation|Directive))"
)

# A heading line ending on one of these words continues on the next line.
_DANGLING = re.compile(r"\b(?:with|of|and|the|in|to|for|by|on)$")

# A chapeau longer than this is kept as its own chunk instead of being
# copied into every point as context.
_MAX_CONTEXT_WORDS = 80
# Minimum number of "(1) (2) (3) ..." markers for an article without
# numbered paragraphs to be treated as a list of definitions (Article 3).
_MIN_DEFINITIONS = 10


# --------------------------------------------------------------------------
# Intermediate representation
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    """A legal unit before size checks: metadata plus its raw lines."""

    citation: str
    kind: ChunkKind
    number: str
    lines: tuple[Line, ...]
    paragraph: str | None = None
    point: str | None = None
    title: str | None = None
    chapter: str | None = None
    chapter_title: str | None = None
    section: str | None = None
    section_title: str | None = None
    context: str | None = None


# --------------------------------------------------------------------------
# Small text helpers
# --------------------------------------------------------------------------
def _render(lines: tuple[Line, ...] | list[Line]) -> str:
    """Join wrapped lines into text, keeping list items on separate rows."""
    rows: list[str] = []
    for line in lines:
        text = line.text
        if not rows or _STARTS_ITEM.match(text):
            rows.append(text)
        elif re.search(r"[A-Za-z]-$", rows[-1]) and text[:1].islower():
            rows[-1] += text  # word hyphenated across a line break
        else:
            rows[-1] += " " + text
    return "\n".join(rows)


def _n_words(lines: tuple[Line, ...] | list[Line]) -> int:
    return sum(len(line.text.split()) for line in lines)


def _join_title(lines: list[Line], start: int) -> tuple[str, int]:
    """Read a heading that may wrap onto following lines.

    A continuation line starts with a lower-case letter or a dash, whereas
    body text starts with a capital, a number or a bracket.

    Returns the title and the index of the first line after it.
    """
    title = lines[start].text
    i = start + 1
    while i < len(lines) and (
        lines[i].text[:1].islower() or lines[i].text[:2] in ("- ", "– ")
    ):
        title += " " + lines[i].text
        i += 1
    return title, i


def _extract_refs(text: str, own: str) -> list[str]:
    """List the Act's own provisions that ``text`` refers to, in order."""
    refs: list[str] = []
    for match in _REF.finditer(text):
        if _EXTERNAL.match(text[match.end() :]):
            continue  # e.g. "Article 9 of Regulation (EU) 2016/679"
        ref = f"{match.group(1)} {match.group(2)}"
        if ref != own and ref not in refs:
            refs.append(ref)
    return refs


def _split_sequential(
    lines: list[Line], pattern: re.Pattern[str], first: tuple[int, ...] = (1,)
) -> tuple[list[Line], list[tuple[int, list[Line]]]]:
    """Split lines at numbered markers that form a consecutive sequence.

    Args:
        pattern: regex whose group 1 is the marker number.
        first: numbers allowed for the first marker (normally just 1).

    Returns:
        (lines before the first marker, [(number, lines of that item), ...])
    """
    preamble: list[Line] = []
    items: list[tuple[int, list[Line]]] = []
    for line in lines:
        match = pattern.match(line.text)
        number = int(match.group(1)) if match else None
        expected = (items[-1][0] + 1,) if items else first
        if number is not None and number in expected:
            items.append((number, [line]))
        elif items:
            items[-1][1].append(line)
        else:
            preamble.append(line)
    return preamble, items


def _split_points(lines: list[Line]) -> tuple[list[Line], list[tuple[str, list[Line]]]]:
    """Split a paragraph at its top-level lettered points (a), (b), (c) ...

    The tricky part is that sub-points use roman numerals, and "(i)" is
    both a roman numeral and the ninth letter. A marker "(i)" is read as
    roman if the next marker after it is "(ii)".
    """
    labels = [
        (idx, m.group(1))
        for idx, line in enumerate(lines)
        if (m := _LETTER_POINT.match(line.text))
    ]
    chapeau: list[Line] = []
    points: list[tuple[str, list[Line]]] = []
    starts: dict[int, str] = {}  # line index -> accepted top-level label
    roman_pos = -1  # position in _ROMAN of the last sub-point seen, -1 = none

    for k, (idx, label) in enumerate(labels):
        expected = chr(ord("a") + len(starts)) if len(starts) < 26 else ""
        next_label = labels[k + 1][1] if k + 1 < len(labels) else None
        continues_roman = (
            roman_pos >= 0
            and roman_pos + 1 < len(_ROMAN)
            and label == _ROMAN[roman_pos + 1]
        )
        if label == "i" and next_label == "ii":
            roman_pos = 0  # start of a roman sub-list
        elif continues_roman and not (label == expected and label not in ("v", "x")):
            roman_pos += 1
        elif label == expected:
            starts[idx] = label
            roman_pos = -1
        elif label == "i":
            roman_pos = 0  # single-item roman sub-list

    for idx, line in enumerate(lines):
        if idx in starts:
            points.append((starts[idx], [line]))
        elif points:
            points[-1][1].append(line)
        else:
            chapeau.append(line)
    return chapeau, points


def _sentence_windows(text: str, max_words: int) -> list[str]:
    """Cut text into roughly equal windows that end on sentence boundaries."""
    total = len(text.split())
    n_parts = math.ceil(total / max_words)
    target = math.ceil(total / n_parts)  # balanced, so no tiny last window
    sentences = re.split(r"(?<=[.;:])\s+", text)

    windows: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and count + words > target and len(windows) < n_parts - 1:
            windows.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += words
    if current:
        windows.append(" ".join(current))
    return windows


# --------------------------------------------------------------------------
# Unit -> chunks (applies the size rules)
# --------------------------------------------------------------------------
def _emit(unit: Unit, max_words: int) -> list[Chunk]:
    """Convert a unit into one or more chunks, splitting it if too long."""
    lines = list(unit.lines)
    if not lines:
        return []

    # 1) Too long and has lettered points -> one chunk per point.
    if _n_words(lines) > max_words and unit.point is None:
        chapeau, points = _split_points(lines)
        if len(points) >= 2:
            chunks: list[Chunk] = []
            context = unit.context
            if chapeau and _n_words(chapeau) <= _MAX_CONTEXT_WORDS:
                context = " ".join(filter(None, [unit.context, _render(chapeau)]))
            elif chapeau:
                chunks += _emit(replace(unit, lines=tuple(chapeau), point=""), max_words)
            for label, point_lines in points:
                sub = replace(
                    unit,
                    citation=f"{unit.citation}({label})",
                    point=label,
                    lines=tuple(point_lines),
                    context=context,
                )
                chunks += _emit(sub, max_words)
            return chunks

    # 2) Still too long -> sentence windows; otherwise a single chunk.
    text = _render(lines)
    parts = _sentence_windows(text, max_words) if _n_words(lines) > max_words else [text]
    return [
        Chunk(
            chunk_id=unit.citation if len(parts) == 1 else f"{unit.citation}#{i}",
            citation=unit.citation,
            kind=unit.kind,
            number=unit.number,
            paragraph=unit.paragraph,
            point=unit.point or None,
            title=unit.title,
            chapter=unit.chapter,
            chapter_title=unit.chapter_title,
            section=unit.section,
            section_title=unit.section_title,
            text=part,
            context=unit.context,
            refs=_extract_refs(part, own=f"{unit.kind.capitalize()} {unit.number}"),
            page_start=lines[0].page,
            page_end=lines[-1].page,
            part=i,
            n_parts=len(parts),
        )
        for i, part in enumerate(parts, start=1)
    ]


# --------------------------------------------------------------------------
# The three parts of the Act
# --------------------------------------------------------------------------
def _parse_recitals(lines: list[Line]) -> list[Unit]:
    """'(1) ...', '(2) ...' -> one unit per recital."""
    _, items = _split_sequential(lines, _NUM_POINT)
    return [
        Unit(citation=f"Recital {n}", kind="recital", number=str(n), lines=tuple(body))
        for n, body in items
    ]


def _article_units(base: Unit, body: list[Line]) -> list[Unit]:
    """Split one article's body into paragraph (or definition) units."""
    preamble, paragraphs = _split_sequential(body, _PARAGRAPH)
    if paragraphs:
        units = [
            replace(
                base,
                citation=f"{base.citation}({n})",
                paragraph=str(n),
                lines=tuple(para),
            )
            for n, para in paragraphs
        ]
        # Rare: text before paragraph 1 is kept under the bare article number.
        return ([replace(base, lines=tuple(preamble))] if preamble else []) + units

    # No numbered paragraphs. Article 3 is a list of numbered definitions.
    _, definitions = _split_sequential(body, _NUM_POINT)
    if len(definitions) >= _MIN_DEFINITIONS:
        return [
            replace(base, citation=f"{base.citation}({n})", point=str(n), lines=tuple(d))
            for n, d in definitions
        ]
    return [replace(base, lines=tuple(body))]


def _parse_articles(lines: list[Line]) -> list[Unit]:
    """Walk the enacting terms, tracking the current chapter and section."""
    units: list[Unit] = []
    chapter = chapter_title = section = section_title = None
    base: Unit | None = None  # article currently being read
    body: list[Line] = []
    next_article = 1

    def flush() -> None:
        if base is not None:
            units.extend(_article_units(base, body))

    def heading(start: int) -> tuple[str, int]:
        """Collect heading lines up to the next structural marker."""
        j = start
        while j < len(lines) and not (
            _SECTION.match(lines[j].text) or _ARTICLE.match(lines[j].text)
        ):
            j += 1
        return " ".join(line.text for line in lines[start:j]), j

    i = 0
    while i < len(lines):
        text = lines[i].text
        article = _ARTICLE.match(text)
        if _SIGNATURE.match(text):
            break  # "Done at ..." closes the last article
        if m := _CHAPTER.match(text):
            flush()
            base, body = None, []
            chapter, section, section_title = m.group(1), None, None
            chapter_title, i = heading(i + 1)
        elif (m := _SECTION.match(text)) and (base is None or body):
            flush()
            base, body = None, []
            section = m.group(1)
            section_title, i = heading(i + 1)
        elif article and int(article.group(1)) == next_article:
            flush()
            title, i = _join_title(lines, i + 1)
            base = Unit(
                citation=f"Article {next_article}",
                kind="article",
                number=str(next_article),
                lines=(),
                title=title,
                chapter=chapter,
                chapter_title=chapter_title,
                section=section,
                section_title=section_title,
            )
            body = []
            next_article += 1
        else:
            body.append(lines[i])
            i += 1
    flush()
    return units


def _parse_annex(number: str, lines: list[Line], max_words: int) -> list[Unit]:
    """Split one annex into section and item units."""
    title, start = _join_title(lines, 0)
    base = Unit(
        citation=f"Annex {number}", kind="annex", number=number, lines=(), title=title
    )

    # 1) Group the annex into blocks: text before any section, then sections.
    blocks: list[tuple[str | None, str | None, list[Line]]] = [(None, None, [])]
    i = start
    while i < len(lines):
        if m := _ANNEX_SECTION.match(lines[i].text):
            label, heading = m.group(1), m.group(2) or ""
            i += 1
            # A bare "Section 1" has its title on the next line; any title
            # may wrap. A wrapped title continues in lower case, or follows
            # a line that ends on a connecting word ("... accordance with").
            while i < len(lines) and (
                not heading
                or lines[i].text[:1].islower()
                or _DANGLING.search(heading)
            ):
                heading = f"{heading} {lines[i].text}".strip()
                i += 1
            blocks.append((label, heading or None, []))
        else:
            blocks[-1][2].append(lines[i])
            i += 1

    # 2) Small blocks stay whole; large ones are split at their numbered items.
    units: list[Unit] = []
    last_item = 0
    for label, heading, block in blocks:
        if not block:
            continue
        citation = base.citation + (f" Section {label}" if label else "")
        block_unit = replace(
            base, citation=citation, section=label, section_title=heading
        )
        # Item numbers restart at 1 in most sections but continue in Annex I.
        preamble, items = _split_sequential(block, _PARAGRAPH, first=(1, last_item + 1))
        if items:
            last_item = items[-1][0]
        if _n_words(block) <= max_words or len(items) < 2:
            units.append(replace(block_unit, lines=tuple(block)))
            continue
        context = None
        if preamble and _n_words(preamble) <= _MAX_CONTEXT_WORDS:
            context = _render(preamble)
        elif preamble:
            units.append(replace(block_unit, lines=tuple(preamble)))
        units += [
            replace(
                block_unit,
                citation=f"{citation}({n})",
                paragraph=str(n),
                lines=tuple(item),
                context=context,
            )
            for n, item in items
        ]
    return units


def _parse_annexes(lines: list[Line], max_words: int) -> list[Unit]:
    """Cut the tail of the document at each 'ANNEX <roman>' heading."""
    heads = [i for i, line in enumerate(lines) if _ANNEX.match(line.text)]
    units: list[Unit] = []
    for start, end in zip(heads, heads[1:] + [len(lines)]):
        number = _ANNEX.match(lines[start].text).group(1)  # type: ignore[union-attr]
        units += _parse_annex(number, lines[start + 1 : end], max_words)
    return units


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def parse_lines(lines: list[Line], max_words: int = 300) -> list[Chunk]:
    """Parse cleaned lines of the Act into chunks.

    Raises:
        ValueError: if the three landmark lines of the Act cannot be found
            (which means text extraction failed or this is another document).
    """
    texts = [line.text for line in lines]
    try:
        recitals_at = texts.index(_RECITALS_START)
        enacting_at = texts.index(_ENACTING_START)
        annexes_at = next(
            i for i in range(enacting_at, len(texts)) if _ANNEX.match(texts[i])
        )
    except (ValueError, StopIteration) as exc:
        raise ValueError(
            "Could not find the recitals, enacting terms or annexes. "
            "Is this the AI Act, and did text extraction work?"
        ) from exc

    units = (
        _parse_recitals(lines[recitals_at + 1 : enacting_at])
        + _parse_articles(lines[enacting_at + 1 : annexes_at])
        + _parse_annexes(lines[annexes_at:], max_words)
    )
    return [chunk for unit in units for chunk in _emit(unit, max_words)]


def parse_file(path: Path, max_words: int = 300) -> list[Chunk]:
    """File path (PDF or text) -> chunks."""
    return parse_lines(load_lines(path), max_words=max_words)


def validate(chunks: list[Chunk]) -> list[str]:
    """Sanity-check a parse against the known shape of the AI Act.

    Returns a list of problems; an empty list means the parse looks right.
    The Act has 180 recitals, 113 articles and 13 annexes.
    """
    problems: list[str] = []
    expected = {"recital": 180, "article": 113, "annex": 13}
    for kind, want in expected.items():
        got = len({c.number for c in chunks if c.kind == kind})
        if got != want:
            problems.append(f"expected {want} {kind}s, found {got}")
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        problems.append(f"duplicate chunk ids: {dupes[:5]}")
    if any(not c.text.strip() for c in chunks):
        problems.append("some chunks are empty")
    return problems
