from agentic_rag.ingest.eu_ai_act import html_to_lines, split_articles
from agentic_rag.ingest.files import load_folder, split_markdown

# Mimics the structure of the EUR-Lex HTML (headings on their own lines); the text is invented.
HTML = """
<html><body>
<p>THE EUROPEAN PARLIAMENT AND THE COUNCIL</p>
<p>(1) A recital that should be skipped.</p>
<p>HAVE ADOPTED THIS REGULATION:</p>
<p>CHAPTER I</p><p>GENERAL PROVISIONS</p>
<p>Article 1</p><p>Subject matter</p>
<p>1. This Regulation sets rules.</p><p>2. It applies broadly.</p>
<p>Article 2</p><p>Scope</p>
<p>This Regulation applies to providers.</p>
<p>CHAPTER II</p><p>PROHIBITED PRACTICES</p>
<p>Article 5</p><p>Prohibited practices</p>
<p>The following practices shall be prohibited.</p>
<p>ANNEX III</p><p>High-risk systems</p>
<p>1. Biometrics.</p>
<script>var tracking = 1;</script>
</body></html>
"""


def test_split_articles_extracts_articles_and_annexes():
    sections = split_articles(html_to_lines(HTML))
    headings = [h for h, _ in sections]
    assert headings == [
        "Article 1 - Subject matter",
        "Article 2 - Scope",
        "Article 5 - Prohibited practices",
        "Annex III - High-risk systems",
    ]
    body = dict(sections)
    assert body["Article 1 - Subject matter"] == "1. This Regulation sets rules.\n\n2. It applies broadly."
    assert "PROHIBITED PRACTICES" not in body["Article 2 - Scope"]
    assert "recital" not in " ".join(body.values())
    assert "tracking" not in " ".join(body.values())


def test_split_articles_requires_article_one():
    import pytest

    with pytest.raises(ValueError):
        split_articles(["no articles here"])


def test_split_markdown_by_headings():
    sections = split_markdown("Intro text\n\n# Setup\nInstall it.\n\n## Usage ##\nRun it.\n# Empty\n")
    assert sections == [("", "Intro text"), ("Setup", "Install it."), ("Usage", "Run it.")]


def test_load_folder(tmp_path):
    (tmp_path / "guides").mkdir()
    (tmp_path / "guides" / "vpn-setup.md").write_text("# Install\nGet the client.")
    (tmp_path / "notes.txt").write_text("Plain notes.")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    docs = load_folder(tmp_path)
    assert [(d[0], d[1]) for d in docs] == [("guides-vpn-setup-md", "Vpn Setup"), ("notes-txt", "Notes")]
    assert docs[1][2] == [("", "Plain notes.")]
