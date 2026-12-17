"""Gradio demo (used by the Hugging Face Space): ask questions about the EU AI Act.

Run locally with `uv run --extra demo python -m agentic_rag.demo`.

Set the Space secret HF_TOKEN (or RAG_LLM_API_KEY with RAG_LLM_BASE_URL / RAG_LLM_MODEL for another provider).
The index is built on first start from the official text and kept in the Space's local storage.
"""

from __future__ import annotations

import logging
import os

import gradio as gr
from pydantic_ai.exceptions import ModelAPIError

log = logging.getLogger(__name__)

if not os.getenv("RAG_LLM_API_KEY") and os.getenv("HF_TOKEN"):
    os.environ["RAG_LLM_API_KEY"] = os.environ["HF_TOKEN"]
os.environ.setdefault("RAG_QDRANT_PATH", "/tmp/qdrant_data")
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
# Fail fast in the UI: one retry, then the "busy, try again" message instead of minutes of waiting.
os.environ.setdefault("RAG_LLM_MAX_ATTEMPTS", "2")

from .config import get_settings  # noqa: E402
from .pipeline import build_pipeline, ingest_eu_ai_act  # noqa: E402

settings = get_settings()
pipeline = build_pipeline(settings)
if pipeline.store.count() == 0:
    print("Building the index from the official text of Regulation (EU) 2024/1689 ...")
    print(f"Indexed {ingest_eu_ai_act(pipeline.store, settings)} chunks")

EXAMPLES = [
    "Which AI practices are prohibited?",
    "Do people have to be told when they are talking to an AI chatbot?",
    "What are the maximum fines for using prohibited AI practices?",
    "What obligations do providers of general-purpose AI models have?",
    "What does the AI Act say about AI literacy?",
]


async def ask(question: str) -> tuple[str, str]:
    if not settings.llm_api_key.get_secret_value():
        return "This Space needs an `HF_TOKEN` secret to call the language model.", ""
    try:
        response = await pipeline.ask(question)
    except ModelAPIError as exc:
        log.exception("LLM request failed")
        status = getattr(exc, "status_code", None)
        if status in (402, 429):
            return "The language model provider is out of credits or rate-limited right now. Please try later.", ""
        return f"The language model request failed ({status or type(exc).__name__}). Please try again.", ""
    except ExceptionGroup as group:  # FallbackModel: every model failed
        log.exception("All models failed")
        statuses = {getattr(e, "status_code", None) for e in group.exceptions}
        if statuses & {402, 429}:
            return "The language model's free quota is busy right now. Please try again in a minute.", ""
        return "The language model is unavailable right now. Please try again later.", ""
    except Exception:
        log.exception("Question failed")
        return "Something went wrong while answering. Please try again.", ""
    answer = response.answer
    if not response.in_scope and not response.blocked:
        answer += "\n\n_The EU AI Act text doesn't appear to cover this._"
    sections = {s.id: s for s in response.sources}
    lines = []
    for c in response.citations:
        src = sections.get(c.chunk_id)
        label = src.section if src else c.chunk_id
        lines.append(f"**{label}**\n> {c.quote}")
    details = "\n\n".join(lines) if lines else "_No citations._"
    details += f"\n\n<sub>Searches: {', '.join(response.searches) or 'none'} · confidence: {response.confidence}</sub>"
    return answer, details


with gr.Blocks(title="EU AI Act: agentic RAG") as demo:
    gr.Markdown(
        "# Ask the EU AI Act\n"
        "Agentic RAG over Regulation (EU) 2024/1689 with **Pydantic AI** and **Qdrant**: hybrid search "
        "(dense + BM25), cross-encoder reranking, and answers whose citations are checked against the "
        "retrieved text. [Source code](https://github.com/suhail1011/agentic-rag-blueprint)\n\n"
        "_Not legal advice._"
    )
    question = gr.Textbox(label="Question", placeholder="Which AI practices are prohibited?", lines=2)
    submit = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    with gr.Accordion("Sources", open=True):
        sources = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=question)
    # Clicking Ask and pressing Enter are separate events: share one queue so only one question
    # calls the LLM at a time and concurrent users don't exhaust a per-minute free-tier quota.
    submit.click(ask, inputs=question, outputs=[answer, sources], concurrency_limit=1, concurrency_id="llm")
    question.submit(ask, inputs=question, outputs=[answer, sources], concurrency_limit=1, concurrency_id="llm")

if __name__ == "__main__":
    demo.launch()
