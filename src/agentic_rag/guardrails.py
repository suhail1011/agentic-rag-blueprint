"""Cheap, deterministic guardrails that run before and after the LLM.

They are a first line of defence, not a complete solution: the agent prompt also fences retrieved text as
untrusted data, and the output validator refuses citations that are not grounded in retrieved chunks.
"""

from __future__ import annotations

import re

from .schemas import Answer, Chunk, GuardrailResult

MAX_QUESTION_CHARS = 2000

_INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,20}"
    r"\b(instructions?|prompts?|rules?|messages?)\b",
    r"\b(reveal|print|show|repeat|leak)\b.{0,30}\b(system|hidden|initial)\b.{0,10}\b(prompt|instructions?)\b",
    r"\byou are now\b",
    r"\b(developer|dan|jailbreak|god)\s+mode\b",
    r"\bact as (an? )?(unfiltered|unrestricted|uncensored)\b",
    r"</?(system|assistant|developer)>",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL)


def check_question(question: str) -> GuardrailResult:
    """Reject empty, oversized or obviously adversarial questions before spending tokens."""
    text = question.strip()
    if not text:
        return GuardrailResult(allowed=False, reason="The question is empty.")
    if len(text) > MAX_QUESTION_CHARS:
        return GuardrailResult(allowed=False, reason=f"The question exceeds {MAX_QUESTION_CHARS} characters.")
    if _INJECTION_RE.search(text):
        return GuardrailResult(allowed=False, reason="The question looks like a prompt-injection attempt.")
    return GuardrailResult(allowed=True)


def normalize(text: str) -> str:
    """Lowercase, unify quotes and dashes, collapse whitespace: tolerant matching for quotes."""
    text = text.lower()
    text = re.sub(r"[‘’‚′]", "'", text)
    text = re.sub(r"[“”„″]", '"', text)
    text = re.sub(r"[‐-―]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def find_grounding_errors(answer: Answer, seen: dict[str, Chunk]) -> list[str]:
    """Return problems with the answer's citations; an empty list means the answer is grounded."""
    if answer.in_scope and not answer.citations:
        return ["An in-scope answer must cite at least one chunk returned by search_documents."]
    errors: list[str] = []
    for citation in answer.citations:
        chunk = seen.get(citation.chunk_id)
        if chunk is None:
            errors.append(f"Citation '{citation.chunk_id}' was not returned by search_documents.")
        elif normalize(citation.quote) not in normalize(chunk.text):
            errors.append(f"The quote for '{citation.chunk_id}' is not a verbatim excerpt of that chunk.")
    return errors


def fence(text: str) -> str:
    """Neutralise tags that could close our document delimiters inside retrieved text."""
    return re.sub(r"</?\s*(document|documents|system|instructions?)\b[^>]*>", "[tag removed]", text, flags=re.I)
