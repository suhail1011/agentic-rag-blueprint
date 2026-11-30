"""Download Regulation (EU) 2024/1689 (the EU AI Act) from EUR-Lex and split it into articles and annexes."""

from __future__ import annotations

import re
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

DOC_ID = "eu-ai-act"
TITLE = "Regulation (EU) 2024/1689 (Artificial Intelligence Act)"
SOURCE_URL = "https://eur-lex.europa.eu/eli/reg/2024/1689/oj"
# Official sources, tried in order. The Publications Office (CELLAR) serves the Official Journal text via
# content negotiation on the ELI; EUR-Lex is a fallback (it sometimes answers automated clients with a bot check).
_CELLAR = "http://publications.europa.eu/resource"
SOURCES: list[tuple[str, dict[str, str]]] = [
    (f"{_CELLAR}/celex/32024R1689", {"Accept": "application/xhtml+xml", "Accept-Language": "eng"}),
    (f"{_CELLAR}/celex/32024R1689", {"Accept": "text/html", "Accept-Language": "eng"}),
    (f"{_CELLAR}/eli/reg/2024/1689/oj", {"Accept": "application/xhtml+xml", "Accept-Language": "eng"}),
    ("https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689", {"Accept": "text/html"}),
]


_ARTICLE = re.compile(r"^Article\s+(\d+[a-z]?)$")
_ANNEX = re.compile(r"^ANNEX\s+([IVXLC]+)$")
_STRUCTURE = re.compile(r"^(CHAPTER|SECTION)\s+[IVXLC\d]+$")


def _check(html: str) -> str | None:
    """Return None if the parsed text has the article structure we expect, else a short diagnostic."""
    lines = html_to_lines(html)
    if "Article 1" in lines and "Article 113" in lines:
        return None
    sample = [line for line in lines if line.lower().startswith("article")][:3]
    return f"{len(lines)} lines, article-like lines: {sample}"


def download_html(cache: Path | None = None, *, timeout: float = 90.0) -> str:
    if cache and cache.exists():
        return cache.read_text(encoding="utf-8")
    problems: list[str] = []
    with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": "agentic-rag-blueprint"}) as http:
        for url, headers in SOURCES:
            try:
                response = http.get(url, headers=headers)
            except httpx.HTTPError as exc:
                problems.append(f"{url}: {exc!r}")
                continue
            html = response.text
            problem = _check(html) if response.is_success else None
            if response.is_success and problem is None:
                if cache:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(html, encoding="utf-8")
                return html
            ctype = response.headers.get("content-type", "")
            problems.append(f"{url}: HTTP {response.status_code}, {ctype}, {len(html)} chars; {problem or ''}")
    raise RuntimeError("Could not download the EU AI Act:\n  " + "\n  ".join(problems))


def html_to_lines(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    text = soup.get_text("\n")
    return [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]


def split_articles(lines: list[str]) -> list[tuple[str, str]]:
    """Return (heading, body) pairs for every article and annex, e.g. ('Article 5 - Prohibited AI practices', ...).

    Recitals before Article 1 are skipped; CHAPTER/SECTION headings (and their title line) are dropped.
    """
    start = next((i for i, line in enumerate(lines) if line == "Article 1"), None)
    if start is None:
        raise ValueError("Could not find 'Article 1' in the document")

    sections: list[tuple[str, list[str]]] = []
    i = start
    while i < len(lines):
        line = lines[i]
        article = _ARTICLE.match(line)
        annex = _ANNEX.match(line)
        if article or annex:
            title = lines[i + 1] if i + 1 < len(lines) else ""
            label = f"Article {article.group(1)}" if article else f"Annex {annex.group(1)}"
            sections.append((f"{label} - {title}" if title else label, []))
            i += 2
            continue
        if _STRUCTURE.match(line):
            i += 2  # skip the heading and its title line
            continue
        if sections:
            sections[-1][1].append(line)
        i += 1

    return [(heading, "\n\n".join(body)) for heading, body in sections if body]


def load_sections(cache: Path | None = None) -> list[tuple[str, str]]:
    return split_articles(html_to_lines(download_html(cache)))
