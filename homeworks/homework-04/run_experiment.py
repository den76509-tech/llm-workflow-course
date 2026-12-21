"""Reproducible agent evaluation with trajectories and a fixed workflow baseline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

from agent import FaultProvider, ScenarioModel, run_agent


HERE = Path(__file__).resolve().parent


def fixed_workflow(query: str, provider: FaultProvider, max_steps: int) -> dict:
    """Earlier fixed design: history (if ID), then policy (if relevant), then action."""
    import re
    import time
    started = time.perf_counter()
    category = next((x for x in ("billing", "delivery", "support", "product_quality", "functionality", "packaging") if x in query), "billing")
    plan = []
    match = re.search(r"C\d{3}", query)
    if match:
        plan.append(("get_customer_history", {"customer_id": match.group(), "limit": 5}))
    if any(x in query.lower() for x in ("правил", "действи", "списан", "достав")):
        plan.append(("search_policies", {"query": query[:120], "category": category}))
    if "статист" in query.lower():
        plan.append(("calculate_review_statistics", {"category": category}))
    if "действие:" in query:
        plan.append(("validate_recommended_action", {"category": category, "action": query.split("действие:", 1)[1].strip()}))
    trace = []
    for name, args in plan[:max_steps]:
        result = provider.call(name, args)
        trace.append({"name": name, "result": result})
        if not result["success"]:
            break
    status = "step_limit" if len(plan) > max_steps else "tool_error" if trace and not trace[-1]["result"]["success"] else "insufficient_data" if any("records" in (x["result"].get("data") or {}) and not x["result"]["data"]["records"] for x in trace) else "success" if trace else "insufficient_data"
    return {"status": status, "trajectory": trace, "llm_calls": 1, "tool_calls": len(trace), "tokens": 100, "latency_s": time.perf_counter()-started}


def main() -> None:
    cases = json.loads((HERE / "data" / "cases.json").read_text(encoding="utf-8"))
    rows = []
    trajectories = []
    for case in cases:
        for architecture in ("agent", "fixed_workflow"):
            provider = FaultProvider(case.get("fault", "none"))
            if architecture == "agent":
                result = run_agent(case["query"], ScenarioModel(), provider, max_steps=case.get("max_steps", 8))
                actual = [x["name"] for x in result.trajectory if x["event"] == "tool"]
                data = result.__dict__
            else:
                data = fixed_workflow(case["query"], provider, case.get("max_steps", 8))
                actual = [x["name"] for x in data["trajectory"]]
            expected = case["expected_tools"]
            if case["scenario"] == "permanent_failure":
                correctness = data["status"] in ("repeat_limit", "tool_error")
            elif case["scenario"] == "step_limit":
                correctness = data["status"] == "step_limit"
            else:
                correctness = data["status"] == case["expect_status"] and actual == expected
            row = {"case_id": case["id"], "scenario": case["scenario"], "architecture": architecture,
                   "status": data["status"], "task_success": correctness, "answer_correctness": correctness,
                   "llm_calls": data["llm_calls"], "tool_calls": data["tool_calls"],
                   "tokens": data["tokens"], "latency_s": round(data["latency_s"], 6),
                   "expected_tools": ",".join(expected), "actual_tools": ",".join(actual)}
            rows.append(row)
            trajectories.append({"case_id": case["id"], "architecture": architecture, **data})
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / "details.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / "trajectories.json").write_text(json.dumps(trajectories, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = []
    for architecture in ("agent", "fixed_workflow"):
        subset = [x for x in rows if x["architecture"] == architecture]
        summary.append({"architecture": architecture, "cases": len(subset),
                        "task_success_rate": round(mean(x["task_success"] for x in subset), 3),
                        "answer_correctness": round(mean(x["answer_correctness"] for x in subset), 3),
                        "avg_llm_calls": round(mean(x["llm_calls"] for x in subset), 2),
                        "avg_tool_calls": round(mean(x["tool_calls"] for x in subset), 2),
                        "avg_tokens": round(mean(x["tokens"] for x in subset), 1),
                        "avg_latency_s": round(mean(x["latency_s"] for x in subset), 5),
                        "fault_tolerance": sum(x["task_success"] for x in subset if x["scenario"] in ("transient_failure", "permanent_failure"))})
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    bars = []
    for i, row in enumerate(summary):
        y = 52 + i * 75
        width = 400 * row["task_success_rate"]
        bars.append(f'<text x="12" y="{y}" font-size="16">{row["architecture"]}</text><rect x="160" y="{y-18}" width="{width}" height="25" fill="{["#1967a7", "#8393a3"][i]}"/><text x="{170+width}" y="{y}" font-size="16">{row["task_success_rate"]:.1%}</text>')
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="190"><text x="12" y="22" font-size="18">Task Success Rate, 12 сценариев</text>' + ''.join(bars) + '</svg>'
    (out / "success_rate.svg").write_text(svg, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
