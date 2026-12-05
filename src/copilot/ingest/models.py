"""Data model for one retrievable passage of the AI Act."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, Field

ChunkKind = Literal["recital", "article", "annex"]


class Chunk(BaseModel):
    """One legally meaningful unit of the Act plus the metadata to cite it.

    ``citation`` is the human legal reference ("Article 6(3)"); ``chunk_id``
    is unique and equals the citation unless a long unit had to be cut into
    windows ("Recital 53#2"). The agent cites by ``citation`` and the
    verifier (Stage 2) looks passages up by it.
    """

    chunk_id: str
    citation: str
    kind: ChunkKind

    # Position in the legal structure -------------------------------------
    number: str  # "6" (article), "III" (annex), "53" (recital)
    paragraph: str | None = None  # "3" in Article 6(3); annex item number
    point: str | None = None  # "a" in Article 5(1)(a); "3" in Article 3(3)
    title: str | None = None  # article or annex title
    chapter: str | None = None  # "III"
    chapter_title: str | None = None
    section: str | None = None  # "1", or "A" inside annexes
    section_title: str | None = None

    # Content ---------------------------------------------------------------
    text: str  # the passage itself, quoted verbatim in the UI
    context: str | None = None  # introductory sentence ("chapeau") if split off
    refs: list[str] = Field(default_factory=list)  # internal cross-references

    # Provenance ------------------------------------------------------------
    page_start: int
    page_end: int
    part: int = 1  # window index when a unit was cut by length
    n_parts: int = 1

    @property
    def header(self) -> str:
        """One-line breadcrumb, e.g. 'Article 6(3) | Classification rules ...'."""
        bits = [self.citation]
        if self.title:
            bits.append(self.title)
        if self.chapter:
            bits.append(f"Chapter {self.chapter}: {self.chapter_title}")
        if self.section and self.section_title:
            bits.append(f"Section {self.section}: {self.section_title}")
        return " | ".join(bits)

    @property
    def search_text(self) -> str:
        """Text that gets indexed: breadcrumb + chapeau + passage.

        Prepending the breadcrumb ("contextual chunk header") lets a
        paragraph that never repeats its article's topic still match
        queries about that topic.
        """
        parts = [self.header]
        if self.context:
            parts.append(self.context)
        parts.append(self.text)
        return "\n".join(parts)

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def save_chunks(chunks: Iterable[Chunk], path: Path) -> None:
    """Write chunks as JSON Lines (one chunk per line, diff-friendly)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    """Read chunks written by :func:`save_chunks`."""
    with path.open(encoding="utf-8") as fh:
        return [Chunk.model_validate_json(line) for line in fh if line.strip()]
