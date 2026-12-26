"""Reproducible offline memory comparison on identical customer-service queries."""

from __future__ import annotations

import csv
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from memory_agent import MemoryAgent, MemoryStore

HERE = Path(__file__).resolve().parent
QUERY = "Какие правила billing? Укажи канал связи для ответа."


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    scenarios = json.loads((HERE / "data" / "scenarios.json").read_text(encoding="utf-8"))
    rows = []
    demonstrations = []
    with tempfile.TemporaryDirectory(prefix="hw6_memory_") as temp:
        for case in scenarios:
            path = Path(temp) / f"{case['id']}.sqlite"
            store = MemoryStore(path)
            changes = []
            for event in case["events"]:
                if event[0] == "remember":
                    changes.append(store.remember(event[1], event[2], event[3], explicit_consent=True))
                else:
                    changes.append("deleted" if store.forget(event[1], event[2]) else "absent")
            del store
            # A new store and a new session simulate an application restart.
            store = MemoryStore(path)
            answers = {}
            for mode in ("without_memory", "with_memory"):
                agent = MemoryAgent(store, use_memory=mode == "with_memory")
                result = agent.ask(case["user_id"], "S002", case["query"])
                correct = result.status == "success" and f": {case['expected']}" in result.answer
                row = {"case_id": case["id"], "scenario": case["name"], "mode": mode,
                       "correct": int(correct), "status": result.status,
                       "input_context_tokens_est": result.context_tokens_est,
                       "llm_calls": result.llm_calls, "tool_calls": result.tool_calls,
                       "model_tokens_est": result.model_tokens_est,
                       "latency_s": round(result.latency_s, 6),
                       "retrieved_keys": ",".join(result.memory_keys), "answer": result.answer}
                rows.append(row)
                answers[mode] = asdict(result)
            demonstrations.append({"case_id": case["id"], "events": case["events"],
                                   "event_results": changes, "expected": case["expected"],
                                   "answers": answers})

        path = Path(temp) / "long_dialogue.sqlite"
        store = MemoryStore(path)
        store.remember("C001", "contact_channel", "chat", explicit_consent=True)
        long_rows = []
        for history_mode in ("full", "window"):
            agent = MemoryAgent(MemoryStore(path), use_memory=True, history_mode=history_mode,
                                max_history_tokens=180)
            for turn in range(12):
                agent.ask("C001", "S009", f"Какие правила billing? Укажи канал связи для ответа. Обращение {turn + 1}.")
            final = agent.ask("C001", "S009", QUERY)
            long_rows.append({"history_mode": history_mode, "previous_turns": 12,
                              "input_context_tokens_est": final.context_tokens_est,
                              "history_tokens_est": final.history_tokens_est,
                              "correct": int(": чат" in final.answer and final.status == "success"),
                              "llm_calls": final.llm_calls, "latency_s": round(final.latency_s, 6),
                              "answer": final.answer})

    summary = []
    for mode in ("without_memory", "with_memory"):
        selected = [x for x in rows if x["mode"] == mode]
        summary.append({"mode": mode, "scenarios": len(selected),
                        "correct_rate": round(mean(x["correct"] for x in selected), 3),
                        "avg_input_context_tokens_est": round(mean(x["input_context_tokens_est"] for x in selected), 1),
                        "avg_llm_calls": round(mean(x["llm_calls"] for x in selected), 2),
                        "avg_tool_calls": round(mean(x["tool_calls"] for x in selected), 2),
                        "avg_latency_s": round(mean(x["latency_s"] for x in selected), 6)})
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    write_csv(out / "comparison.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "long_dialogue.csv", long_rows)
    (out / "demonstrations.json").write_text(json.dumps(demonstrations, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "long_dialogue": long_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
