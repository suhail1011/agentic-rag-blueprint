"""Command line: ingest documents, ask questions, or serve the API."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .config import get_settings


def _print_response(response) -> None:  # type: ignore[no-untyped-def]
    print(response.answer)
    if response.citations:
        print("\nSources:")
        sections = {s.id: s.section or s.title for s in response.sources}
        for c in response.citations:
            print(f'  [{sections.get(c.chunk_id, c.chunk_id)}] "{c.quote}"')
    print(f"\nin_scope={response.in_scope} confidence={response.confidence} searches={response.searches}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    eu = sub.add_parser("ingest-eu-ai-act", help="Download and index the EU AI Act from EUR-Lex")
    eu.add_argument("--cache", type=Path, default=Path("data/eu_ai_act.html"))
    eu.add_argument("--recreate", action="store_true", help="Drop and rebuild the collection")

    folder = sub.add_parser("ingest", help="Index a folder of .md/.txt files")
    folder.add_argument("path", type=Path)
    folder.add_argument("--recreate", action="store_true")

    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")

    serve = sub.add_parser("serve", help="Run the FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command in {"ingest-eu-ai-act", "ingest"}:
        from .pipeline import build_store, ingest_eu_ai_act, ingest_folder

        store = build_store(settings)
        store.ensure_collection(recreate=args.recreate)
        if args.command == "ingest":
            n = ingest_folder(store, settings, args.path)
        else:
            n = ingest_eu_ai_act(store, settings, args.cache)
        print(f"Indexed {n} chunks into '{settings.collection}' ({store.count()} total).")
        return 0

    if args.command == "ask":
        from .observability import setup_tracing
        from .pipeline import build_pipeline

        setup_tracing()
        pipeline = build_pipeline(settings)
        if pipeline.store.count() == 0:
            print("The index is empty. Run `rag ingest-eu-ai-act` first.", file=sys.stderr)
            return 1
        _print_response(asyncio.run(pipeline.ask(args.question)))
        return 0

    import uvicorn

    uvicorn.run("agentic_rag.api:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
