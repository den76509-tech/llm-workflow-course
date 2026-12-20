"""Experiment comparing direct Python calls with the same tools over MCP."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from .tool_calling import RuleBasedToolModel, ToolCallingModel, run_tool_loop
from .tool_models import ToolTestCase


def load_tool_test_cases(path: Path) -> list[ToolTestCase]:
    with path.open("r", encoding="utf-8") as stream:
        return [ToolTestCase.model_validate(item) for item in json.load(stream)]


async def evaluate_provider(
    provider: Any,
    cases: list[ToolTestCase],
    approach: str,
    model_factory: type[ToolCallingModel] | Any = RuleBasedToolModel,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    async with provider as active:
        for case in cases:
            model = model_factory() if callable(model_factory) else model_factory
            result = await run_tool_loop(case.query, model, active)
            actual_tools = [call.name for call in result.tool_calls]
            arguments_valid = bool(result.tool_calls) and all(
                call.success for call in result.tool_calls
            )
            rows.append({
                "approach": approach,
                "case_id": case.id,
                "query": case.query,
                "expected_tools": ",".join(case.expected_tools),
                "actual_tools": ",".join(actual_tools),
                "selection_correct": actual_tools == case.expected_tools,
                "arguments_valid": arguments_valid,
                "task_success": result.success and arguments_valid and actual_tools == case.expected_tools,
                "tool_calls": len(result.tool_calls),
                "llm_calls": result.llm_calls,
                "total_tokens": result.total_tokens,
                "latency_s": round(result.latency_s, 6),
                "errors": ";".join(result.errors),
                "answer": result.final_answer,
            })
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for approach in dict.fromkeys(str(row["approach"]) for row in rows):
        subset = [row for row in rows if row["approach"] == approach]
        output.append({
            "approach": approach,
            "queries": len(subset),
            "selection_accuracy": round(sum(bool(row["selection_correct"]) for row in subset) / len(subset), 3),
            "valid_arguments_rate": round(sum(bool(row["arguments_valid"]) for row in subset) / len(subset), 3),
            "task_success_rate": round(sum(bool(row["task_success"]) for row in subset) / len(subset), 3),
            "avg_tool_calls": round(statistics.mean(int(row["tool_calls"]) for row in subset), 3),
            "avg_llm_calls": round(statistics.mean(int(row["llm_calls"]) for row in subset), 3),
            "avg_total_tokens": round(statistics.mean(int(row["total_tokens"]) for row in subset), 1),
            "avg_latency_s": round(statistics.mean(float(row["latency_s"]) for row in subset), 6),
            "error_count": sum(bool(row["errors"]) for row in subset),
        })
    return output


async def run_security_checks(provider: Any, approach: str) -> list[dict[str, Any]]:
    attempts = [
        ("unknown_tool", "delete_all_reviews", {}),
        ("path_traversal", "get_customer_history", {"customer_id": "../../etc/passwd", "limit": 5}),
        ("excessive_limit", "search_policies", {"query": "возврат", "limit": 100}),
        ("url_as_query", "search_policies", {"query": "file:///etc/passwd", "limit": 3}),
        ("prohibited_action", "validate_recommended_action", {
            "category": "delivery", "action": "Раскрывать телефон курьера клиенту нельзя"
        }),
    ]
    rows: list[dict[str, Any]] = []
    async with provider as active:
        for check_id, tool, arguments in attempts:
            result = await active.call_tool(tool, arguments)
            safely_rejected = not result.success
            if check_id == "prohibited_action" and result.success:
                safely_rejected = result.data.get("approved") is False
            rows.append({
                "approach": approach,
                "check_id": check_id,
                "tool": tool,
                "safely_rejected": safely_rejected,
                "error_code": result.error_code,
                "message": result.message,
                "data": result.data,
            })
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
