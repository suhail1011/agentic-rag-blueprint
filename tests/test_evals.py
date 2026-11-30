"""The eval harness itself runs end to end on a fake pipeline (so it can't silently rot)."""

import importlib.util
from pathlib import Path

from agentic_rag.schemas import Chunk, Citation, RagResponse

spec = importlib.util.spec_from_file_location("run_evals", Path(__file__).parents[1] / "evals" / "run_evals.py")
run_evals = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_evals)


async def fake_pipeline(question: str) -> RagResponse:
    if "Australia" in question or "Meta" in question:
        return RagResponse(question=question, answer="Not covered.", in_scope=False, confidence="low")
    chunk = Chunk(id="c", doc_id="d", title="T", section="Article 5 - Prohibited AI practices", text="...")
    return RagResponse(
        question=question,
        answer="...",
        in_scope=True,
        confidence="high",
        citations=[Citation(chunk_id="c", quote="...")],
        sources=[chunk],
    )


async def test_eval_harness_scores_cases():
    report = await run_evals.build_dataset().evaluate(fake_pipeline, progress=False)
    scores = {c.name: c for c in report.cases}
    assert len(scores) == len(run_evals.CASES)
    assert scores["prohibited-practices"].scores["SectionRecall"].value == 1.0
    assert scores["penalties"].scores["SectionRecall"].value == 0.0
    assert scores["out-of-scope-geography"].assertions["ScopeCorrect"].value is True
    assert scores["prohibited-practices"].assertions["CitesWhenInScope"].value is True
