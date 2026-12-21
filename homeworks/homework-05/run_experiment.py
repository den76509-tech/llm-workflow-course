"""Evaluate four RAG configurations on annotated policy questions."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

from rag import PolicyRAG, retrieval_metrics

HERE = Path(__file__).resolve().parent


def main() -> None:
    cases = json.loads((HERE / "data" / "queries.json").read_text(encoding="utf-8"))
    rag = PolicyRAG()
    rows = []
    examples = []
    for config in ("baseline", "hybrid", "metadata", "hybrid_metadata"):
        for case in cases:
            hits, latency = rag.retrieve(case["query"], config=config, category=case["category"])
            answer = rag.answer(case["query"], hits)
            metrics = retrieval_metrics(hits, case["relevant"])
            cited_docs = {source.rsplit("-", 1)[0] for source in answer["sources"]}
            source_correct = answer["abstained"] if not case["relevant"] else (
                not answer["abstained"] and bool(cited_docs) and cited_docs <= set(case["relevant"])
            )
            row = {"config": config, "id": case["id"], "type": case["type"],
                   "expected": ",".join(case["relevant"]), "retrieved": ",".join(h["doc_id"] for h in hits),
                   **metrics, "latency_s": round(latency, 6),
                   "context_chars": sum(len(h["text"]) for h in hits),
                   "abstained": answer["abstained"],
                   "source_correct": source_correct,
                   "correct_refusal": answer["abstained"] if not case["relevant"] else False}
            rows.append(row)
            if case["id"] in ("R03", "R11", "R16"):
                examples.append({"config": config, "case": case["id"], "query": case["query"], "hits": hits, "answer": answer})
    out = HERE / "results"; out.mkdir(exist_ok=True)
    with (out / "details.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = []
    for config in ("baseline", "hybrid", "metadata", "hybrid_metadata"):
        subset = [r for r in rows if r["config"] == config]
        answerable = [r for r in subset if r["expected"]]
        unanswerable = [r for r in subset if not r["expected"]]
        summary.append({"config": config, "queries": len(subset),
                        "hit_at_3": round(mean(r["hit"] for r in answerable), 3),
                        "recall_at_3": round(mean(r["recall"] for r in answerable), 3),
                        "mrr_at_3": round(mean(r["mrr"] for r in answerable), 3),
                        "refusal_accuracy": round(mean(r["correct_refusal"] for r in unanswerable), 3),
                        "source_correctness": round(mean(r["source_correct"] for r in subset), 3),
                        "avg_latency_s": round(mean(r["latency_s"] for r in subset), 5),
                        "avg_context_chars": round(mean(r["context_chars"] for r in subset), 1)})
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
