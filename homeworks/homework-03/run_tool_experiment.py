"""Run the reproducible Homework 3 comparison and security demonstrations."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from review_workflow.tool_evaluation import (  # noqa: E402
    evaluate_provider,
    load_tool_test_cases,
    run_security_checks,
    summarize,
    write_csv,
    write_json,
)
from review_workflow.tool_providers import DirectToolProvider, MCPToolProvider  # noqa: E402


def load_local_env(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-security", action="store_true")
    args = parser.parse_args()

    cases = load_tool_test_cases(ROOT / "data" / "tool_test_cases.json")
    direct_rows = await evaluate_provider(DirectToolProvider(), cases, "direct_python")
    mcp_rows = await evaluate_provider(MCPToolProvider(), cases, "mcp_stdio")
    details = direct_rows + mcp_rows
    comparison = summarize(details)

    security: list[dict[str, object]] = []
    if not args.skip_security:
        security.extend(await run_security_checks(DirectToolProvider(), "direct_python"))
        security.extend(await run_security_checks(MCPToolProvider(), "mcp_stdio"))

    results = ROOT / "results"
    write_csv(results / "tool_calling_details.csv", details)
    write_csv(results / "direct_vs_mcp.csv", comparison)
    write_json(results / "security_checks.json", security)
    write_json(results / "tool_run_metadata.json", {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_backend": "deterministic RuleBasedToolModel",
        "live_llm_status": "not_run_due_to_OpenRouter_free_quota",
        "notes": "Transport comparison is reproducible and uses identical tools; real OpenRouter Tool Calling remains available in source.",
        "test_cases": len(cases),
    })

    print("\nСравнение прямого вызова и MCP")
    for row in comparison:
        print(
            f"- {row['approach']}: success={row['task_success_rate']:.0%}, "
            f"selection={row['selection_accuracy']:.0%}, "
            f"latency={row['avg_latency_s']:.4f}s"
        )
    print(f"Безопасных отказов: {sum(bool(row['safely_rejected']) for row in security)}/{len(security)}")
    print(f"Результаты сохранены в {results}")


if __name__ == "__main__":
    load_local_env(ROOT / ".env")
    asyncio.run(main())
