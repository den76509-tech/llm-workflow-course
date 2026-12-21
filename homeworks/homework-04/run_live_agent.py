"""Optional live OpenRouter agent run; key comes from environment only."""

from __future__ import annotations

import argparse
import json
import os

from agent import FaultProvider, OpenRouterToolModel, run_agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="Клиент C004 жалуется на списание. Посмотри историю и правила billing.")
    parser.add_argument("--model", default="openrouter/free")
    args = parser.parse_args()
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Задайте OPENROUTER_API_KEY в переменной окружения.")
    result = run_agent(args.query, OpenRouterToolModel(key, args.model), FaultProvider())
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
