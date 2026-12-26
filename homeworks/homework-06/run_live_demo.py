"""Optional live OpenRouter run with the same memory-aware HW4 agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from memory_agent import HERE, MemoryAgent, MemoryStore

sys.path.insert(0, str(HERE.parent / "homework-03"))
from run_tool_experiment import load_local_env  # noqa: E402
from agent import OpenRouterToolModel  # noqa: E402


def main() -> None:
    load_local_env(HERE / ".env")
    load_local_env(HERE.parent / "homework-03" / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=HERE / "data" / "memory.sqlite")
    parser.add_argument("--user-id", default="C001")
    parser.add_argument("--session-id", default="S002")
    parser.add_argument("--remember-channel", choices=("chat", "email", "phone"))
    parser.add_argument("--forget-channel", action="store_true")
    parser.add_argument("--without-memory", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default=os.getenv("OPENROUTER_MODEL", "openrouter/free"))
    parser.add_argument("--query", default="Какие правила billing? Укажи канал связи для ответа.")
    args = parser.parse_args()
    if args.remember_channel and args.forget_channel:
        parser.error("Choose remember or forget")
    key = os.getenv("OPENROUTER_API_KEY", "")
    if not key:
        parser.error("OPENROUTER_API_KEY is missing; set it locally or create .env")
    store = MemoryStore(args.db)
    change = None
    if args.remember_channel:
        change = store.remember(args.user_id, "contact_channel", args.remember_channel,
                                explicit_consent=True)
    if args.forget_channel:
        change = "deleted" if store.forget(args.user_id, "contact_channel") else "absent"
    agent = MemoryAgent(MemoryStore(args.db), use_memory=not args.without_memory,
                        model=OpenRouterToolModel(key, args.model))
    result = agent.ask(args.user_id, args.session_id, args.query)
    payload = {"mode": "without_memory" if args.without_memory else "with_memory",
               "model": args.model, "memory_change": change, **result.__dict__}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
