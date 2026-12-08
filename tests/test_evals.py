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


async def test_errored_cases_are_reported_and_fail_the_run():
    async def flaky(question: str) -> RagResponse:
        if "biometric" in question:
            raise RuntimeError("429 Too Many Requests")
        return await fake_pipeline(question)

    report = await run_evals.build_dataset().evaluate(flaky, progress=False)
    summary = run_evals.summarize(report)
    assert summary["cases"] == len(run_evals.CASES)
    assert summary["completed"] == len(run_evals.CASES) - 1
    assert summary["errored"] == ["biometric-identification"]
    assert summary["scope_correct"] == 1.0 and summary["cites_when_in_scope"] == 1.0
    assert summary["judge_faithful"] is None
    assert 0 < summary["section_recall"] < 1
    assert run_evals.exit_code(summary, min_score=None) == 1  # incomplete runs do not pass
    assert run_evals.exit_code(summary, min_score=None, allow_errors=1) == 0
    assert run_evals.exit_code(summary, min_score=0.99, allow_errors=1) == 1
