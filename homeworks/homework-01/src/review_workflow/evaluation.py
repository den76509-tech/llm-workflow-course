"""Dataset evaluation, CSV export, and fault-injection experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

from .backends import FaultInjectingBackend, LLMBackend, MockBackend
from .models import PipelineRun, TestCase
from .workflows import analyze_one_shot, analyze_workflow


QUALITY_WEIGHTS = {
    "sentiment": 0.40,
    "category": 0.35,
    "urgency": 0.25,
}


def load_test_cases(path: str | Path) -> list[TestCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = [TestCase.model_validate(item) for item in raw]
    if len(cases) < 10:
        raise ValueError("The assignment requires at least 10 test cases")
    if sum(case.ambiguous for case in cases) < 2:
        raise ValueError("At least two cases must be ambiguous or non-standard")
    return cases


def quality_score(case: TestCase, run: PipelineRun) -> float:
    analysis = run.analysis
    score = 0.0
    score += QUALITY_WEIGHTS["sentiment"] * (
        analysis.sentiment == case.expected_sentiment
    )
    score += QUALITY_WEIGHTS["category"] * (
        analysis.category == case.expected_category
    )
    score += QUALITY_WEIGHTS["urgency"] * (
        analysis.urgency == case.expected_urgency
    )
    return round(float(score), 3)


def _row(case: TestCase, run: PipelineRun) -> dict[str, Any]:
    return {
        "case_id": case.id,
        "ambiguous": case.ambiguous,
        "architecture": run.architecture,
        "status": run.analysis.status,
        "expected_sentiment": case.expected_sentiment,
        "predicted_sentiment": run.analysis.sentiment,
        "expected_category": case.expected_category,
        "predicted_category": run.analysis.category,
        "expected_urgency": case.expected_urgency,
        "predicted_urgency": run.analysis.urgency,
        "quality_score": quality_score(case, run),
        "latency_s": run.metrics.latency_s,
        "llm_calls": run.metrics.llm_calls,
        "prompt_tokens": run.metrics.prompt_tokens,
        "completion_tokens": run.metrics.completion_tokens,
        "total_tokens": run.metrics.total_tokens,
        "cost_usd": round(run.metrics.cost_usd, 8),
        "warnings": " | ".join(run.analysis.warnings),
        "text": case.text,
    }


def _summarize(rows: list[dict[str, Any]], backend_name: str) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for architecture in ("one_shot", "workflow"):
        selected = [row for row in rows if row["architecture"] == architecture]
        summary.append(
            {
                "backend": backend_name,
                "architecture": architecture,
                "success_rate": round(
                    mean(row["status"] != "error" for row in selected), 3
                ),
                "quality_score": round(mean(row["quality_score"] for row in selected), 3),
                "avg_latency_s": round(mean(row["latency_s"] for row in selected), 6),
                "avg_llm_calls": round(mean(row["llm_calls"] for row in selected), 3),
                "avg_total_tokens": round(mean(row["total_tokens"] for row in selected), 1),
                "total_cost_usd": round(sum(row["cost_usd"] for row in selected), 8),
            }
        )
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_architectures(
    backend: LLMBackend,
    cases: list[TestCase],
    *,
    output_dir: str | Path | None = None,
    backend_name: str = "unknown",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        rows.append(_row(case, analyze_one_shot(case.id, case.text, backend)))
        rows.append(_row(case, analyze_workflow(case.id, case.text, backend)))
    summary = _summarize(rows, backend_name)
    if output_dir is not None:
        destination = Path(output_dir)
        _write_csv(destination / "detailed_results.csv", rows)
        _write_csv(destination / "comparison.csv", summary)
        metadata = {
            "backend": backend_name,
            "test_cases": len(cases),
            "ambiguous_cases": sum(case.ambiguous for case in cases),
            "quality_formula": "0.40*sentiment + 0.35*category + 0.25*urgency",
            "note": (
                "mock is a technical smoke test, not evidence of LLM quality"
                if backend_name == "mock"
                else "live OpenRouter experiment"
            ),
        }
        (destination / "run_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return rows, summary


def run_failure_demo(case: TestCase, *, fail_stage: str = "action") -> dict[str, Any]:
    backend = FaultInjectingBackend(MockBackend(), fail_stage=fail_stage)
    run = analyze_workflow(case.id, case.text, backend)
    return {
        "case_id": case.id,
        "failed_stage": fail_stage,
        "result_status": run.analysis.status,
        "fallback_urgency": run.analysis.urgency,
        "fallback_action": run.analysis.recommended_action,
        "warnings": run.analysis.warnings,
        "llm_calls": run.metrics.llm_calls,
        "conclusion": (
            "Pipeline returned a valid partial result and delegated the missing decision "
            "to manual review instead of crashing."
        ),
    }


def markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "(нет данных)"
    headers = list(rows[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[key]) for key in headers) + " |")
    return "\n".join(lines)
