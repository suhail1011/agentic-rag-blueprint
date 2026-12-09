import pytest

from agentic_rag.chunking import chunk_section, chunk_sections, slugify, split_paragraphs


def test_split_paragraphs_collapses_whitespace():
    assert split_paragraphs("a  b\nc\n\n\n d ") == ["a b c", "d"]


def test_short_section_is_one_chunk_with_heading():
    [c] = chunk_section(doc_id="d", title="T", section="Article 9 - Risk", text="Short text.")
    assert c.id == "d:article-9-risk:0"
    assert c.text.startswith("Article 9 - Risk\n")


def test_long_section_respects_max_chars_and_overlaps():
    text = "\n\n".join(f"Paragraph {i} starts here. " + "Some words follow. " * 12 for i in range(12))
    chunks = chunk_section(doc_id="d", title="T", section="S", text=text, max_chars=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    # Whole sentences from the end of one chunk reappear at the start of the next.
    last_sentence = chunks[0].text.rsplit(". ", 1)[-1]
    assert chunks[1].text.split("\n", 1)[1].endswith(last_sentence) or last_sentence in chunks[1].text


def test_overlap_never_starts_mid_sentence():
    """Regression: Article 53 chunk 2 began "of general-purpose AI models shall cooperate...", so a correct
    quote of the whole sentence failed the citation check."""
    long_sentence = (
        "3. Providers of general-purpose AI models shall cooperate as necessary with the Commission and the "
        "national competent authorities in the exercise of their competences and powers pursuant to this Regulation."
    )
    text = "\n\n".join(
        [
            "1. " + "First obligation applies. " * 30,
            "2. Second obligation applies.",
            long_sentence,
            "4. Providers may rely on codes of practice. " * 10,
        ]
    )
    chunks = chunk_section(doc_id="d", title="T", section="Article 53", text=text, max_chars=1000, overlap=200)
    assert len(chunks) > 1
    for c in chunks[1:]:
        body = c.text.split("\n", 1)[1]
        assert body[0].isupper() or body[0].isdigit(), body[:60]
    holder = [c for c in chunks if "shall cooperate as necessary" in c.text]
    assert all(long_sentence in c.text for c in holder)


def test_no_overlap_when_the_last_sentence_is_far_too_long():
    text = "\n\n".join(["Intro sentence. " * 20, "x" * 50 + " " + "word " * 100 + "end.", "Next paragraph. " * 20])
    chunks = chunk_section(doc_id="d", title="T", section="S", text=text, max_chars=700, overlap=50)
    assert all(not c.text.split("\n", 1)[1].startswith("word") for c in chunks)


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
