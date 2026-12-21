"""Focused post-fix checks: transient retry and factual-number guard."""

from __future__ import annotations

import json
from pathlib import Path

from agent import FaultProvider, OpenRouterToolModel, run_agent, unsupported_numbers
from run_live_experiment import HERE, load_key


def main() -> None:
    old = json.loads((HERE / "results" / "live_runs.json").read_text(encoding="utf-8"))
    a04 = next(x for x in old if x["case_id"] == "A04" and x["architecture"] == "agent")
    query = "Клиент C004 жалуется на списание. Посмотри историю и правила billing."
    rejected_numbers = unsupported_numbers(a04["answer"], query, a04["trajectory"])
    a07_query = "Найди правила billing при оплате."
    result = run_agent(a07_query, OpenRouterToolModel(load_key(), "openrouter/free"), FaultProvider("transient"))
    output = {"old_A04_unsupported_numbers": rejected_numbers,
              "A07_after_retry_fix": result.__dict__}
    (HERE / "results" / "safety_recheck.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("A04 rejected numbers:", rejected_numbers)
    print("A07 status:", result.status, "tool calls:", result.tool_calls)


if __name__ == "__main__":
    main()
