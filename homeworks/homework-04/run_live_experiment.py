"""Comparable live agent/fixed-plan experiment with resumable results."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from agent import FaultProvider, OpenRouterToolModel, run_agent
from run_experiment import HERE, fixed_workflow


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


def text_completion(key: str, model: str, query: str, trace: list[dict]) -> tuple[str, int, float]:
    facts = [x["result"] for x in trace]
    payload = json.dumps({"model": model, "messages": [
        {"role": "system", "content": "Ответь по-русски кратко, только на основе результатов инструментов. Если данных нет, честно сообщи об этом."},
        {"role": "user", "content": f"Запрос: {query}\nРезультаты инструментов: {json.dumps(facts, ensure_ascii=False)}"},
    ], "temperature": 0}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=90) as response:
        data = json.loads(response.read().decode("utf-8"))
    usage = data.get("usage") or {}
    return data["choices"][0]["message"]["content"] or "", int(usage.get("total_tokens") or 0), time.perf_counter()-started


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openrouter/free")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    key = load_key()
    cases = json.loads((HERE / "data" / "cases.json").read_text(encoding="utf-8"))[:args.limit]
    target = HERE / "results" / "live_runs.json"
    rows = json.loads(target.read_text(encoding="utf-8")) if target.exists() else []
    done = {(r["case_id"], r["architecture"]) for r in rows}
    for case in cases:
        for architecture in ("agent", "fixed_workflow"):
            if (case["id"], architecture) in done:
                continue
            provider = FaultProvider(case.get("fault", "none"))
            try:
                if architecture == "agent":
                    result = run_agent(case["query"], OpenRouterToolModel(key, args.model), provider,
                        max_steps=case.get("max_steps", 8))
                    value = result.__dict__
                else:
                    value = fixed_workflow(case["query"], provider, case.get("max_steps", 8))
                    if value["status"] == "success":
                        answer, tokens, latency = text_completion(key, args.model, case["query"], value["trajectory"])
                        value["answer"] = answer
                        value["tokens"] = tokens
                        value["latency_s"] += latency
                    else:
                        value["answer"] = "Подтверждённых данных недостаточно; нужна ручная проверка."
                        value["llm_calls"] = 0
                        value["tokens"] = 0
                rows.append({"case_id": case["id"], "scenario": case["scenario"],
                             "architecture": architecture, "model": args.model, **value})
                target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
                print(case["id"], architecture, value["status"], "llm", value["llm_calls"], "tools", value["tool_calls"], flush=True)
                if value["status"] == "model_error":
                    return
            except Exception as exc:
                rows.append({"case_id": case["id"], "scenario": case["scenario"], "architecture": architecture,
                             "status": "provider_error", "error_type": type(exc).__name__})
                target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
                print(case["id"], architecture, "provider_error", type(exc).__name__, flush=True)
                return


if __name__ == "__main__":
    run()
