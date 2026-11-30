from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A retrievable piece of a source document."""

    id: str = Field(description="Stable id, e.g. 'eu-ai-act:article-5:0'")
    doc_id: str
    title: str = Field(description="Document title")
    section: str = Field(default="", description="Section heading, e.g. 'Article 5 - Prohibited AI practices'")
    text: str
    source_url: str = ""


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class Citation(BaseModel):
    chunk_id: str = Field(description="Id of a chunk returned by search_documents")
    quote: str = Field(description="Short verbatim quote from that chunk that supports the answer", max_length=400)


class Answer(BaseModel):
    """Structured output the agent must return."""

    answer: str = Field(description="Answer in plain language, grounded only in the cited chunks")
    citations: list[Citation] = Field(default_factory=list)
    in_scope: bool = Field(description="False if the documents do not contain the answer")
    confidence: Literal["high", "medium", "low"]


class GuardrailResult(BaseModel):
    allowed: bool
    reason: str = ""


class RagResponse(BaseModel):
    """What the API and CLI return: the answer plus the sources it cites and the searches made."""

    question: str
    answer: str
    in_scope: bool
    confidence: Literal["high", "medium", "low"]
    citations: list[Citation] = Field(default_factory=list)
    sources: list[Chunk] = Field(default_factory=list)
    searches: list[str] = Field(default_factory=list)
    blocked: bool = False
