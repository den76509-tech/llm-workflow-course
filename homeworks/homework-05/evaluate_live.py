"""Summarize manually reviewed live RAG answers with citation validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def main() -> None:
    runs = json.loads((HERE / "results" / "live_answers.json").read_text(encoding="utf-8"))
    review = json.loads((HERE / "results" / "live_review_labels.json").read_text(encoding="utf-8"))
    cases = json.loads((HERE / "data" / "queries.json").read_text(encoding="utf-8"))
    if {r["id"] for r in runs} != {c["id"] for c in cases}:
        raise RuntimeError("Not all annotated queries have live answers")
    rows = []
    for run in runs:
        label = review["labels"][run["id"]]
        citations_valid = bool(run.get("verified")) and set(run.get("sources", [])) <= set(run["retrieved"])
        rows.append({"id": run["id"], "answerable": bool(run["expected_docs"]),
                     "correct": label["correct"], "complete": label["complete"],
                     "grounded": label["grounded"] and citations_valid,
                     "citation_valid": citations_valid, "abstained": bool(run.get("abstained")),
                     "tokens": int((run.get("usage") or {}).get("total_tokens") or 0)})
    with (HERE / "results" / "live_quality.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    answerable = [x for x in rows if x["answerable"]]
    unknown = [x for x in rows if not x["answerable"]]
    summary = {"answerable_cases": len(answerable), "unanswerable_cases": len(unknown),
               "correctness": round(mean(x["correct"] for x in answerable), 3),
               "completeness": round(mean(x["complete"] for x in answerable), 3),
               "groundedness": round(mean(x["grounded"] for x in answerable), 3),
               "correct_refusal": round(mean(x["abstained"] for x in unknown), 3),
               "citation_validity": round(mean(x["citation_valid"] for x in rows), 3),
               "avg_llm_tokens_answerable": round(mean(x["tokens"] for x in answerable), 1)}
    (HERE / "results" / "live_quality_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
