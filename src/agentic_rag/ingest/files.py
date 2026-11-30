"""Load a folder of Markdown or plain-text files, one document per file, sections split on headings."""

from __future__ import annotations

import re
from pathlib import Path

from ..chunking import slugify

_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
SUFFIXES = {".md", ".markdown", ".txt"}


def split_markdown(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            sections.append((match.group(2), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def load_folder(folder: Path) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """Return (doc_id, title, sections) for each supported file under ``folder``."""
    docs = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file()):
        text = path.read_text(encoding="utf-8", errors="replace")
        sections = split_markdown(text) if path.suffix.lower() != ".txt" else [("", text)]
        if sections:
            docs.append((slugify(str(path.relative_to(folder))), path.stem.replace("-", " ").title(), sections))
    return docs
