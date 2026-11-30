# agentic-rag-blueprint

[![CI](https://github.com/suhail1011/agentic-rag-blueprint/actions/workflows/ci.yml/badge.svg)](https://github.com/suhail1011/agentic-rag-blueprint/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-style **agentic RAG** service built with **Pydantic AI** and **Qdrant**. It answers questions about a document collection with citations that are *verified* against the retrieved text. The example corpus is the **EU AI Act** (Regulation (EU) 2024/1689), and any folder of Markdown or text files works too.

It's built the way I'd ship RAG at work: typed end to end, testable without network or API keys, with evals that run against the real corpus.

## What it does

- **Hybrid retrieval in Qdrant:** dense embeddings and BM25 sparse vectors in one collection, fused with Reciprocal Rank Fusion. Exact terms ("Article 50") and paraphrases both match.
- **Two-stage ranking:** 30 hybrid candidates are reranked by a cross-encoder down to the top 6.
- **An agent, not a chain:** a Pydantic AI agent decides what to search for, reformulates when results are weak, and works within a search budget.
- **Validated citations:** the agent must return a typed `Answer`. An output validator rejects any citation whose chunk wasn't retrieved, or whose quote isn't a verbatim excerpt, and makes the model retry.
- **Guardrails:** prompt-injection checks run before the model is called, and retrieved text is fenced and marked as untrusted data.
- **Honest scoping:** questions the corpus doesn't cover come back with `in_scope: false` instead of a guess.
- **Ops:** FastAPI service, CLI, Docker Compose with a Qdrant server, optional Pydantic Logfire tracing, and pydantic-evals.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> G{Input guardrails}
    G -- blocked --> R0[Refusal]
    G -- ok --> A[Pydantic AI agent]
    A -- "search_documents(query)" --> H
    subgraph Retrieval
        H[Hybrid query] --> D[Dense: bge-small]
        H --> S[Sparse: BM25]
        D --> F[RRF fusion in Qdrant]
        S --> F
        F --> X[Cross-encoder rerank]
    end
    X -- top chunks, fenced --> A
    A --> V{Output validator:<br/>chunk retrieved?<br/>quote verbatim?}
    V -- no: ModelRetry --> A
    V -- yes --> O[Answer + citations + sources]
```

## Quickstart

```bash
git clone https://github.com/suhail1011/agentic-rag-blueprint && cd agentic-rag-blueprint
uv sync
cp .env.example .env            # set RAG_LLM_API_KEY (a Hugging Face token works with the default router)

uv run rag ingest-eu-ai-act     # downloads the official text and indexes it locally
uv run rag ask "Which AI practices are prohibited?"
uv run rag serve                # http://127.0.0.1:8000/docs
```

Any OpenAI-compatible endpoint works: set `RAG_LLM_BASE_URL` and `RAG_LLM_MODEL` for Gemini, OpenAI, Azure OpenAI, vLLM or Ollama (see `.env.example`). `RAG_LLM_FALLBACK_MODELS` adds a Pydantic AI `FallbackModel`, so an overloaded primary model (429/503) falls through to the next one. Index your own documents with `uv run rag ingest ./docs`.

With Docker and a Qdrant server:

```bash
docker compose run --rm ingest
docker compose up api
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Do people have to be told when they talk to a chatbot?"}' | jq
```

### Example response (shape)

```json
{
  "question": "Do people have to be told when they talk to a chatbot?",
  "answer": "Yes. Providers must design AI systems that interact with people so that they are informed ...",
  "in_scope": true,
  "confidence": "high",
  "citations": [{ "chunk_id": "eu-ai-act:article-50-...:0", "quote": "..." }],
  "sources": [{ "section": "Article 50 - Transparency obligations for providers and deployers ...", "...": "..." }],
  "searches": ["transparency obligations AI systems interacting with natural persons"],
  "blocked": false
}
```

## Evaluation

| Layer | What is checked | Where |
| --- | --- | --- |
| Unit | Chunking, Qdrant hybrid search, reranking, guardrails, API | `tests/`, every push |
| Agent | Tool use, citation retry loop, search budget, injection blocking; scripted with `FunctionModel`, no API key | `tests/test_agent.py` |
| Retrieval | Real EU AI Act and real FastEmbed models: the expected article must be in the top 5 | `tests/test_integration.py`, CI job `integration` |
| End to end | 16 questions with pydantic-evals: section recall, scope correctness, citations present, optional LLM-as-judge faithfulness | `evals/run_evals.py`, workflow `Evals` |

```bash
uv run python evals/run_evals.py --judge --min-score 0.8
```

## Design decisions

- **Pydantic AI over a graph framework.** One agent with one tool and a typed output covers retrieve, reflect and answer. Retries come from `ModelRetry` in the output validator, so the control flow stays plain Python and is easy to test.
- **Citations as a contract.** The model can't cite what it didn't retrieve, and quotes are checked with whitespace- and quote-normalised matching. This turns "please cite sources" into something enforced.
- **Hybrid plus rerank.** Legal text mixes exact references and paraphrase. BM25 catches "Article 99", dense search catches "maximum penalties", and the cross-encoder settles the order.
- **Swappable backends behind protocols.** `DenseEmbedder`, `SparseEmbedder` and `Reranker` are protocols, so tests use deterministic hashing implementations, production uses FastEmbed (ONNX, CPU), and a GPU or hosted backend is a single class.
- **Embedded or server Qdrant.** The same code runs against `:memory:` in tests, an on-disk store locally, and a Qdrant server in Docker.

## Project layout

```
src/agentic_rag/
  agent.py          Pydantic AI agent, search tool, citation validator, answer_question()
  store.py          Qdrant collection with dense + sparse vectors, RRF hybrid search
  retriever.py      hybrid recall + cross-encoder rerank
  embeddings.py     FastEmbed backends and offline hashing stand-ins
  guardrails.py     injection checks, grounding checks, fencing
  chunking.py       paragraph-aware chunking with section headings
  ingest/           EU AI Act (Publications Office) and Markdown/text folder loaders
  api.py, cli.py    FastAPI service and `rag` command
evals/run_evals.py  pydantic-evals suite
space/              Hugging Face Space entry point (the app is agentic_rag/demo.py)
```

## Roadmap

- Streaming answers over Server-Sent Events
- Multilingual corpus (the AI Act in German) with a multilingual embedding model
- Query-time filters (by chapter or annex) exposed to the agent as tool arguments

## License

[MIT](LICENSE). The EU AI Act text is © European Union and reused under the Commission's reuse policy. Answers are not legal advice.
