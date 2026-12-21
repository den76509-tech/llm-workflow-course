"""Resumable live RAG generation on the full annotated query set."""

from __future__ import annotations

import json
import os
from pathlib import Path

from rag import PolicyRAG, generate_llm_answer


HERE = Path(__file__).resolve().parent


def load_key() -> str:
    value = os.getenv("OPENROUTER_API_KEY")
    if value:
        return value
    path = HERE.parent / "homework-03" / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.partition("=")[2].strip().strip('"').strip("'")
    raise RuntimeError("OPENROUTER_API_KEY is missing")


def main() -> None:
    os.environ["OPENROUTER_API_KEY"] = load_key()
    cases = json.loads((HERE / "data" / "queries.json").read_text(encoding="utf-8"))
    target = HERE / "results" / "live_answers.json"
    rows = json.loads(target.read_text(encoding="utf-8")) if target.exists() else []
    completed = {row["id"] for row in rows}
    rag = PolicyRAG()
    for case in cases:
        if case["id"] in completed:
            continue
        hits, latency = rag.retrieve(case["query"], config="hybrid_metadata", category=case["category"])
        try:
            answer = generate_llm_answer(case["query"], hits)
        except Exception as exc:
            print(case["id"], "provider_error", type(exc).__name__, flush=True)
            break
        row = {"id": case["id"], "query": case["query"], "expected_docs": case["relevant"],
               "retrieved": [h["chunk_id"] for h in hits], "retrieval_latency_s": latency,
               **answer}
        rows.append(row)
        target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(case["id"], "verified", answer.get("verified"), "abstained", answer.get("abstained", False), flush=True)


if __name__ == "__main__":
    main()
