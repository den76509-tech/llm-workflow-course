"""Use the audited version with the project's real OpenRouter adapter."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from audit_agent import AuditedAgent, MemoryStore
from agent import OpenRouterToolModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--db", required=True, type=Path, help="Local SQLite preferences from HW6")
    parser.add_argument("--user", default="C001", help="Synthetic profile selected by the operator")
    parser.add_argument("--session", default="S001")
    parser.add_argument("--model", default=os.environ.get("OPENROUTER_MODEL", "openrouter/free"))
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("Set OPENROUTER_API_KEY in the local environment")
    model = OpenRouterToolModel(key, args.model, timeout_s=30)
    agent = AuditedAgent(MemoryStore(args.db), model, improved=True)
    answer, trace = agent.ask(args.user, args.session, args.query)
    print(json.dumps({"result": asdict(answer), "trace": asdict(trace)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
