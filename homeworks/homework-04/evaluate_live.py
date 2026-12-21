"""Summarize real OpenRouter runs with separate task and factual-quality labels."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def main() -> None:
    runs = json.loads((HERE / "results" / "live_runs.json").read_text(encoding="utf-8"))
    review = json.loads((HERE / "results" / "live_review_labels.json").read_text(encoding="utf-8"))
    rows = []
    for run in runs:
        task, factual = review["labels"][run["case_id"]][run["architecture"]]
        trace = run.get("trajectory", [])
        names = [x.get("name") for x in trace if x.get("event") == "tool" or run["architecture"] == "fixed_workflow"]
        rows.append({"case_id": run["case_id"], "scenario": run["scenario"],
                     "architecture": run["architecture"], "status": run["status"],
                     "task_success": task, "factual_correctness": factual,
                     "llm_calls": run.get("llm_calls", 0), "tool_calls": run.get("tool_calls", 0),
                     "tokens": run.get("tokens", 0), "latency_s": round(run.get("latency_s", 0), 3),
                     "tools": ",".join(str(x) for x in names)})
    with (HERE / "results" / "live_details.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = []
    for architecture in ("agent", "fixed_workflow"):
        subset = [x for x in rows if x["architecture"] == architecture]
        summary.append({"architecture": architecture, "cases": len(subset),
                        "task_success_rate": round(mean(x["task_success"] for x in subset), 3),
                        "factual_correctness": round(mean(x["factual_correctness"] for x in subset), 3),
                        "avg_llm_calls": round(mean(x["llm_calls"] for x in subset), 2),
                        "avg_tool_calls": round(mean(x["tool_calls"] for x in subset), 2),
                        "avg_tokens": round(mean(x["tokens"] for x in subset), 1),
                        "avg_latency_s": round(mean(x["latency_s"] for x in subset), 2),
                        "recoveries_from_transient_fault": int(next(x for x in subset if x["case_id"] == "A07")["task_success"])})
    with (HERE / "results" / "live_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    bars = []
    for i, row in enumerate(summary):
        y = 55 + i * 70
        width = 400 * row["task_success_rate"]
        color = "#1967a7" if i == 0 else "#8393a3"
        bars.append(f'<text x="12" y="{y}" font-size="16">{row["architecture"]}</text>'
                    f'<rect x="160" y="{y-18}" width="{width}" height="25" fill="{color}"/>'
                    f'<text x="{170+width}" y="{y}" font-size="16">{row["task_success_rate"]:.0%}</text>')
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="185"><text x="12" y="22" font-size="18">Живой прогон: решение задачи, 10 сценариев</text>' + ''.join(bars) + '</svg>'
    (HERE / "results" / "live_success_rate.svg").write_text(svg, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
