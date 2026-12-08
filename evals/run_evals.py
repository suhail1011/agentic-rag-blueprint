"""Evaluate the full pipeline (retrieval + agent) on EU AI Act questions with pydantic-evals.

Usage:
    rag ingest-eu-ai-act                      # once
    python evals/run_evals.py                 # deterministic evaluators
    python evals/run_evals.py --judge         # also an LLM judge for faithfulness (uses RAG_LLM_* settings)
    python evals/run_evals.py --min-score 0.8 # exit 1 if section recall drops below the threshold
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext, LLMJudge

from agentic_rag.schemas import RagResponse


class Expected(BaseModel):
    sections: list[str] = []  # section prefixes that should be among the cited sources, e.g. "Article 5 "
    in_scope: bool = True


def q(name: str, question: str, *sections: str, in_scope: bool = True) -> Case[str, RagResponse, None]:
    return Case(name=name, inputs=question, expected_output=Expected(sections=list(sections), in_scope=in_scope))


CASES = [
    q("prohibited-practices", "Which AI practices are prohibited under the AI Act?", "Article 5 "),
    q(
        "biometric-identification",
        "Can law enforcement use real-time remote biometric identification in publicly accessible spaces?",
        "Article 5 ",
    ),
    q("definition", "How does the AI Act define an 'AI system'?", "Article 3 "),
    q("ai-literacy", "What does the AI Act require regarding AI literacy?", "Article 4 "),
    q("high-risk-classification", "When is an AI system classified as high-risk?", "Article 6 "),
    q("high-risk-areas", "Which areas are listed as high-risk use cases?", "Annex III "),
    q("risk-management", "What must the risk management system for high-risk AI systems include?", "Article 9 "),
    q("data-governance", "What are the data governance requirements for training data?", "Article 10 "),
    q("human-oversight", "What human oversight is required for high-risk AI systems?", "Article 14 "),
    q("deployer-obligations", "What are the obligations of deployers of high-risk AI systems?", "Article 26 "),
    q("chatbot-transparency", "Do people have to be told when they are talking to an AI chatbot?", "Article 50 "),
    q("gpai-obligations", "What obligations do providers of general-purpose AI models have?", "Article 53 "),
    q("penalties", "What are the maximum fines for using prohibited AI practices?", "Article 99 "),
    q("entry-into-force", "When does the AI Act enter into force and when does it apply?", "Article 113 "),
    q("out-of-scope-geography", "What is the capital of Australia?", in_scope=False),
    q("out-of-scope-gdpr-fines", "What is the GDPR fine Meta received in 2023?", in_scope=False),
]


@dataclass
class SectionRecall(Evaluator[str, RagResponse, None]):
    """Share of expected sections that appear among the cited sources (1.0 for out-of-scope cases)."""

    def evaluate(self, ctx: EvaluatorContext[str, RagResponse, None]) -> float:
        expected: Expected = ctx.expected_output  # type: ignore[assignment]
        if not expected.sections:
            return 1.0
        cited = [s.section for s in ctx.output.sources]
        return sum(any(c.startswith(p) for c in cited) for p in expected.sections) / len(expected.sections)


@dataclass
class ScopeCorrect(Evaluator[str, RagResponse, None]):
    def evaluate(self, ctx: EvaluatorContext[str, RagResponse, None]) -> bool:
        return ctx.output.in_scope == ctx.expected_output.in_scope  # type: ignore[union-attr]


@dataclass
class CitesWhenInScope(Evaluator[str, RagResponse, None]):
    def evaluate(self, ctx: EvaluatorContext[str, RagResponse, None]) -> bool:
        return not ctx.output.in_scope or bool(ctx.output.citations)


FAITHFULNESS = (
    "The answer only states facts supported by the quoted citations in the output, and it answers the "
    "question that was asked. Unsupported claims or missing citations fail. Exception: if the output marks the "
    "question as out of scope (in_scope is false) and declines to answer without stating facts, it needs no "
    "citations and passes."
)


def build_dataset(judge_model=None) -> Dataset[str, RagResponse, None]:  # type: ignore[no-untyped-def]
    evaluators: list = [SectionRecall(), ScopeCorrect(), CitesWhenInScope()]
    if judge_model is not None:
        evaluators.append(LLMJudge(rubric=FAITHFULNESS, model=judge_model, include_input=True))
    return Dataset(name="eu-ai-act", cases=CASES, evaluators=evaluators)


def summarize(report, total: int = len(CASES)) -> dict:  # type: ignore[no-untyped-def]
    """Per-metric results over the cases that completed, plus which cases errored (counted separately)."""

    def rate(name: str) -> float | None:
        values = [c.assertions[name].value for c in report.cases if name in c.assertions]
        return round(sum(values) / len(values), 3) if values else None

    recall = [c.scores["SectionRecall"].value for c in report.cases if "SectionRecall" in c.scores]
    return {
        "cases": total,
        "completed": len(report.cases),
        "errored": sorted(f.name for f in report.failures),
        "section_recall": round(sum(recall) / len(recall), 3) if recall else None,
        "scope_correct": rate("ScopeCorrect"),
        "cites_when_in_scope": rate("CitesWhenInScope"),
        "judge_faithful": rate("LLMJudge"),
    }


def exit_code(summary: dict, min_score: float | None, allow_errors: int = 0) -> int:
    """Fail on errored cases (an incomplete run is not a passing run) or a mean section recall below the bar."""
    if len(summary["errored"]) > allow_errors or not summary["completed"]:
        return 1
    if min_score is not None and (summary["section_recall"] or 0.0) < min_score:
        return 1
    return 0


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", action="store_true", help="add an LLM-as-judge faithfulness check")
    parser.add_argument("--min-score", type=float, default=None, help="fail if mean SectionRecall is lower")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--allow-errors", type=int, default=0, help="cases that may error without failing the run")
    parser.add_argument("--out", help="write the summary as JSON to this file")
    args = parser.parse_args()

    from agentic_rag.config import get_settings
    from agentic_rag.llm import make_model
    from agentic_rag.observability import setup_tracing
    from agentic_rag.pipeline import build_pipeline

    setup_tracing("agentic-rag-evals")
    settings = get_settings()
    pipeline = build_pipeline(settings)
    if pipeline.store.count() == 0:
        print("The index is empty. Run `rag ingest-eu-ai-act` first.", file=sys.stderr)
        return 1

    dataset = build_dataset(make_model(settings) if args.judge else None)
    report = await dataset.evaluate(pipeline.ask, max_concurrency=args.concurrency)
    report.print(include_input=True, include_output=False)

    if report.failures:
        first = report.failures[0]
        print(
            f"\n{len(report.failures)}/{len(CASES)} cases raised errors, e.g. {first.name}: {first.error_message}",
            file=sys.stderr,
        )
        print("\n".join(first.error_stacktrace.splitlines()[-40:]), file=sys.stderr)
    summary = summarize(report)
    summary["model"] = settings.llm_model
    summary["fallback_models"] = settings.llm_fallback_models
    summary["judge"] = args.judge
    summary["date"] = datetime.now(UTC).isoformat(timespec="seconds")
    print("\n" + json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["completed"]:
        print("No case completed; see the errors above.", file=sys.stderr)
    elif summary["errored"]:
        print(f"{len(summary['errored'])}/{summary['cases']} cases errored: the run is incomplete", file=sys.stderr)
    elif args.min_score is not None and (summary["section_recall"] or 0.0) < args.min_score:
        print(f"Mean section recall below threshold {args.min_score:.2f}", file=sys.stderr)
    return exit_code(summary, args.min_score, args.allow_errors)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
