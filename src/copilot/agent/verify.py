"""Citation verification: check every claim against the retrieved text.

The language model must back each answer with (citation, verbatim quote)
pairs. This module checks them with plain string logic, no model:

  1. Does the citation name a passage that was actually shown to the
     model in this step?  If not -> removed.
       - a real provision that was not shown -> "not_in_context"
       - no such provision in the Act        -> "unknown_citation"
  2. Does the quote occur in that passage?   If not -> kept but flagged
     ("quote_mismatch"); otherwise "verified".

A "yes" answer survives only if at least one *verified* citation comes
from the provisions that can legally carry that answer (e.g. a point of
Article 5(1) for a prohibited practice). This is what turns "the model
says so" into "the text says so".
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Callable, Sequence

from copilot.agent.schemas import Evidence, EvidenceDraft
from copilot.ingest.models import Chunk
from copilot.retrieval.hybrid import normalise_citation

# A quote must cover at least this share of itself in one contiguous run
# of the passage. Below 1.0 to forgive dropped commas or a changed word.
_MIN_OVERLAP = 0.8
_MIN_QUOTE_WORDS = 3


def canonical(citation: str) -> str:
    """Normalise the ways a provision can be written.

    'Article 5(1), point (a)' -> 'article 5(1)(a)'
    'Annex III, point 4'      -> 'annex iii(4)'
    'Art. 6 (2)'              -> 'article 6(2)'
    """
    text = normalise_citation(citation).strip("[]. ")
    text = re.sub(r"^art\.?\s+", "article ", text)
    text = re.sub(r",?\s*(?:point|paragraph|para\.?)\s*\(?(\w+)\)?", r"(\1)", text)
    return text.replace(",", "")


def _normalise_text(text: str) -> str:
    """Lower-case, unify quote marks, collapse whitespace."""
    text = text.lower().translate(str.maketrans("‘’“”", "''\"\""))
    return re.sub(r"\s+", " ", text).strip()


def quote_in_text(quote: str, text: str) -> bool:
    """Is ``quote`` (near-)verbatim in ``text``?

    An ellipsis splits the quote into fragments that must each be found.
    """
    passage = _normalise_text(text)
    fragments = [
        f.strip(" .,;:\"'")
        for f in re.split(r"\.\.\.|…|\[\.\.\.\]", _normalise_text(quote))
    ]
    fragments = [f for f in fragments if f]
    if not fragments or sum(len(f.split()) for f in fragments) < _MIN_QUOTE_WORDS:
        return False  # too short to prove anything
    for fragment in fragments:
        if fragment in passage:
            continue
        match = SequenceMatcher(None, fragment, passage, autojunk=False).find_longest_match(
            0, len(fragment), 0, len(passage)
        )
        if match.size / len(fragment) < _MIN_OVERLAP:
            return False
    return True


def _resolve(citation: str, shown: dict[str, list[Chunk]]) -> str | None:
    """Map a model-written citation onto one of the shown passages.

    Accepts a more specific citation than the passage label: the model
    may cite 'Annex III(4)(a)' when it was shown 'Annex III(4)'.
    """
    key = canonical(citation)
    if key in shown:
        return key
    matches = [label for label in shown if key.startswith(label + "(")]
    return max(matches, key=len) if matches else None


def verify_evidence(
    drafts: Sequence[EvidenceDraft],
    shown_chunks: Sequence[Chunk],
    lookup: Callable[[str], list[Chunk]],
) -> tuple[list[Evidence], list[Evidence]]:
    """Check the model's citations against the passages it was shown.

    Args:
        drafts: (citation, quote) pairs written by the model.
        shown_chunks: passages that were in the model's prompt.
        lookup: corpus lookup by citation (``HybridRetriever.get``), used
            only to tell "real but not shown" from "does not exist".

    Returns:
        (kept, rejected): kept = verified or flagged; rejected = removed.
    """
    shown: dict[str, list[Chunk]] = {}
    for chunk in shown_chunks:
        shown.setdefault(canonical(chunk.citation), []).append(chunk)

    kept: list[Evidence] = []
    rejected: list[Evidence] = []
    seen: set[tuple[str, str]] = set()
    for draft in drafts:
        label = _resolve(draft.citation, shown)
        if label is None:
            status = "not_in_context" if lookup(canonical(draft.citation)) else "unknown_citation"
            rejected.append(Evidence(citation=draft.citation, quote=draft.quote, status=status))
            continue
        chunks = shown[label]
        citation = chunks[0].citation
        if (citation, draft.quote) in seen:
            continue  # model repeated itself
        seen.add((citation, draft.quote))
        # The chapeau counts as part of the passage (it was shown with it).
        found = any(
            quote_in_text(draft.quote, f"{c.context or ''} {c.text}") for c in chunks
        )
        kept.append(
            Evidence(
                citation=citation,
                quote=draft.quote,
                status="verified" if found else "quote_mismatch",
            )
        )
    return kept, rejected


def has_verified(evidence: Sequence[Evidence], decisive: Callable[[str], bool]) -> bool:
    """True if a verified citation comes from a decisive provision."""
    return any(e.status == "verified" and decisive(e.citation) for e in evidence)
