"""Experiments required by homework 2: modes, invalid data and retry."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

from pydantic import ValidationError

from .models import GenerationMode, StructuredReview, TestCase
from .structured_outputs import (
    ScriptedTransport,
    StructuredGenerator,
    StructuredTransport,
    run_integrated_structured_workflow,
    sample_payload,
)


def load_invalid_responses(path: str | Path) -> list[dict[str, str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if len(raw) < 3:
        raise ValueError("The assignment requires at least three invalid responses")
    return raw


def validate_invalid_responses(samples: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        syntax_valid = False
        pydantic_valid = False
        error_type = ""
        error_message = ""
        try:
            parsed = json.loads(sample["raw_response"])
            syntax_valid = True
            StructuredReview.model_validate(parsed)
            pydantic_valid = True
        except json.JSONDecodeError as exc:
            error_type = "json_syntax"
            error_message = str(exc)
        except ValidationError as exc:
            error_type = "pydantic_validation"
            error_message = "; ".join(
                f"{'.'.join(str(item) for item in error['loc'])}: {error['msg']}"
                for error in exc.errors(include_url=False)
            )
        rows.append(
            {
                "sample_id": sample["id"],
                "description": sample["description"],
                "syntax_valid": syntax_valid,
                "pydantic_valid": pydantic_valid,
                "error_type": error_type,
                "error_message": error_message,
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_generation_modes(
    transport: StructuredTransport,
    cases: list[TestCase],
    *,
    output_dir: str | Path | None = None,
    backend_name: str,
    max_retries: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for mode in (GenerationMode.PROMPT_ONLY, GenerationMode.JSON_SCHEMA):
        generator = StructuredGenerator(transport, max_retries=max_retries)
        for case in cases:
            result = generator.generate(
                review_id=case.id,
                review_text=case.text,
                mode=mode,
            )
            first = result.attempts[0]
            rows.append(
                {
                    "case_id": case.id,
                    "mode": mode.value,
                    "success": result.success,
                    "first_attempt_json": first.syntax_valid,
                    "first_attempt_pydantic": first.pydantic_valid,
                    "attempts": len(result.attempts),
                    "retries": result.retry_count,
                    "llm_calls": result.usage.llm_calls,
                    "total_tokens": result.usage.total_tokens,
                    "latency_s": result.usage.latency_s,
                    "mode_used": result.attempts[-1].mode_used,
                    "provider_fallback": result.provider_fallback or "",
                    "final_error": result.final_error or "",
                }
            )

    summary: list[dict[str, Any]] = []
    for mode in (GenerationMode.PROMPT_ONLY, GenerationMode.JSON_SCHEMA):
        selected = [row for row in rows if row["mode"] == mode.value]
        summary.append(
            {
                "backend": backend_name,
                "mode": mode.value,
                "first_attempt_json_rate": round(
                    mean(row["first_attempt_json"] for row in selected), 3
                ),
                "first_attempt_pydantic_rate": round(
                    mean(row["first_attempt_pydantic"] for row in selected), 3
                ),
                "final_pydantic_rate": round(mean(row["success"] for row in selected), 3),
                "avg_retries": round(mean(row["retries"] for row in selected), 3),
                "avg_latency_s": round(mean(row["latency_s"] for row in selected), 6),
                "avg_total_tokens": round(mean(row["total_tokens"] for row in selected), 1),
                "total_llm_calls": sum(row["llm_calls"] for row in selected),
            }
        )

    if output_dir is not None:
        destination = Path(output_dir)
        _write_csv(destination / "mode_details.csv", rows)
        _write_csv(destination / "mode_comparison.csv", summary)
    return rows, summary


def run_retry_demonstrations() -> dict[str, Any]:
    review_id = "DEMO-1"
    review_text = "Деньги списали дважды, возврата нет. Нужна помощь срочно."
    valid_json = json.dumps(sample_payload(review_id, review_text), ensure_ascii=False)

    recover_transport = ScriptedTransport(
        [
            '{"review_id":"DEMO-1","sentiment":"negative"',
            valid_json,
        ]
    )
    recovered = run_integrated_structured_workflow(
        review_id,
        review_text,
        StructuredGenerator(recover_transport, max_retries=2),
        mode=GenerationMode.PROMPT_ONLY,
    )

    invalid_but_json = json.dumps(
        {
            **sample_payload("DEMO-2", review_text),
            "urgency": "high",
            "requires_human_review": False,
        },
        ensure_ascii=False,
    )
    exhausted_transport = ScriptedTransport([invalid_but_json] * 3)
    exhausted = run_integrated_structured_workflow(
        "DEMO-2",
        review_text,
        StructuredGenerator(exhausted_transport, max_retries=2),
        mode=GenerationMode.PROMPT_ONLY,
    )

    return {
        "retry_then_success": {
            "status": recovered.status,
            "attempts": len(recovered.generation.attempts),
            "errors": [item.error_type for item in recovered.generation.attempts],
            "feedback_sent_on_retry": "ОБРАТНАЯ СВЯЗЬ ВАЛИДАТОРА"
            in recover_transport.prompts[1],
            "downstream_executed": recovered.downstream_executed,
            "queue": recovered.decision.queue if recovered.decision else None,
        },
        "retry_exhausted": {
            "status": exhausted.status,
            "attempts": len(exhausted.generation.attempts),
            "errors": [item.error_type for item in exhausted.generation.attempts],
            "downstream_executed": exhausted.downstream_executed,
            "decision": exhausted.decision,
            "final_error": exhausted.generation.final_error,
        },
    }


def write_experiment_artifacts(
    *,
    output_dir: str | Path,
    invalid_rows: list[dict[str, Any]],
    retry_demo: dict[str, Any],
    backend_name: str,
    test_case_count: int,
) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    _write_csv(destination / "invalid_response_checks.csv", invalid_rows)
    (destination / "retry_demonstration.json").write_text(
        json.dumps(retry_demo, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    (destination / "structured_review_schema.json").write_text(
        json.dumps(StructuredReview.model_json_schema(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metadata = {
        "backend": backend_name,
        "test_cases": test_case_count,
        "generation_modes": [item.value for item in GenerationMode],
        "max_retries": 2,
        "invalid_response_samples": len(invalid_rows),
        "note": (
            "mock is a deterministic technical experiment, not evidence of LLM quality"
            if backend_name == "mock"
            else "live experiment using the same model and inputs for both modes"
        ),
    }
    (destination / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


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
