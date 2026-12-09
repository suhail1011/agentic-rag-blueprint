"""Paragraph-aware chunking that keeps section headings attached to their text."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .schemas import Chunk


def split_paragraphs(text: str) -> list[str]:
    """Split on blank lines and collapse internal whitespace."""
    return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split one oversized paragraph on sentence boundaries, falling back to hard cuts."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences = re.split(r"(?<=[.;:])\s+", paragraph)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > max_chars:
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


_SENTENCE_START = re.compile(r"(?<=[.;:!?])\s+|\n\n")


def _overlap_tail(body: str, overlap: int) -> str:
    """The text carried into the next chunk: whole sentences only, never a fragment.

    Takes the longest run of complete trailing sentences that fits in ``overlap`` characters; if the last
    sentence alone is longer, carries it whole when it is at most ``2 * overlap``, otherwise nothing.
    A fragment ("...of general-purpose AI models shall cooperate...") would invite quotes that the
    citation check rejects, because the chunk lacks the sentence's start.
    """
    if not overlap:
        return ""
    starts = [m.end() for m in _SENTENCE_START.finditer(body) if m.end() < len(body)]
    within = [i for i in starts if len(body) - i <= overlap]
    if within:
        return body[within[0] :].strip()
    if starts and len(body) - starts[-1] <= 2 * overlap:
        return body[starts[-1] :].strip()
    return ""


def chunk_section(
    *,
    doc_id: str,
    title: str,
    section: str,
    text: str,
    source_url: str = "",
    max_chars: int = 1500,
    overlap: int = 200,
    section_key: str | None = None,
) -> list[Chunk]:
    """Pack paragraphs into chunks of at most ``max_chars``, carrying ``overlap`` characters forward.

    Every chunk text starts with the section heading so the embedding and the LLM both see context.
    """
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    key = section_key or slugify(section or "body")
    header = f"{section}\n" if section else ""
    budget = max_chars - len(header)
    paragraphs = [piece for p in split_paragraphs(text) for piece in _split_long(p, budget)]

    bodies: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + 2 + len(paragraph) > budget:
            bodies.append(current)
            tail = _overlap_tail(current, overlap)
            current = f"{tail}\n\n{paragraph}".strip() if tail else paragraph
            if len(current) > budget:
                current = paragraph
        else:
            current = f"{current}\n\n{paragraph}".strip()
    if current:
        bodies.append(current)

    return [
        Chunk(
            id=f"{doc_id}:{key}:{i}",
            doc_id=doc_id,
            title=title,
            section=section,
            text=f"{header}{body}",
            source_url=source_url,
        )
        for i, body in enumerate(bodies)
    ]


def chunk_sections(
    sections: Iterable[tuple[str, str]],
    *,
    doc_id: str,
    title: str,
    source_url: str = "",
    max_chars: int = 1500,
    overlap: int = 200,
) -> list[Chunk]:
    """Chunk a document given as (section heading, section text) pairs."""
    chunks: list[Chunk] = []
    seen_keys: dict[str, int] = {}
    for heading, body in sections:
        key = slugify(heading or "body")
        seen_keys[key] = seen_keys.get(key, 0) + 1
        if seen_keys[key] > 1:
            key = f"{key}-{seen_keys[key]}"
        chunks.extend(
            chunk_section(
                doc_id=doc_id,
                title=title,
                section=heading,
                text=body,
                source_url=source_url,
                max_chars=max_chars,
                overlap=overlap,
                section_key=key,
            )
        )
    return chunks


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:60] or "section"
