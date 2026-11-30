import pytest

from agentic_rag.chunking import chunk_section, chunk_sections, slugify, split_paragraphs


def test_split_paragraphs_collapses_whitespace():
    assert split_paragraphs("a  b\nc\n\n\n d ") == ["a b c", "d"]


def test_short_section_is_one_chunk_with_heading():
    [c] = chunk_section(doc_id="d", title="T", section="Article 9 - Risk", text="Short text.")
    assert c.id == "d:article-9-risk:0"
    assert c.text.startswith("Article 9 - Risk\n")


def test_long_section_respects_max_chars_and_overlaps():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(12))
    chunks = chunk_section(doc_id="d", title="T", section="S", text=text, max_chars=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    # The tail of one chunk reappears at the start of the next.
    tail = chunks[0].text[-60:].split(" ", 1)[1]
    assert tail[:20] in chunks[1].text


def test_oversized_paragraph_is_split_on_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_section(doc_id="d", title="T", section="", text=text, max_chars=300, overlap=0)
    assert all(len(c.text) <= 300 for c in chunks)
    assert "".join(c.text for c in chunks).count("Sentence number") == 200


def test_duplicate_headings_get_unique_ids():
    chunks = chunk_sections([("Annex", "a"), ("Annex", "b")], doc_id="d", title="T")
    assert len({c.id for c in chunks}) == 2


def test_overlap_must_be_smaller_than_max():
    with pytest.raises(ValueError):
        chunk_section(doc_id="d", title="T", section="", text="x", max_chars=300, overlap=300)


def test_slugify():
    assert slugify("Article 5 – Prohibited AI practices") == "article-5-prohibited-ai-practices"
    assert slugify("!!!") == "section"
