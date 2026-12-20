"""Optional live OpenRouter Tool Calling demo for either transport."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from review_workflow.tool_calling import OpenRouterToolModel, run_tool_loop  # noqa: E402
from review_workflow.tool_providers import DirectToolProvider, MCPToolProvider  # noqa: E402
from run_tool_experiment import load_local_env  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=("direct", "mcp"), default="direct")
    parser.add_argument("--model", default=os.getenv("OPENROUTER_MODEL", "openrouter/free"))
    parser.add_argument(
        "--query",
        default=(
            "Клиент C004 жалуется на двойное списание. Посмотри его историю и "
            "правила billing, затем проверь действие: проверить транзакции, "
            "отменить повторное списание и сообщить срок возврата."
        ),
    )
    args = parser.parse_args()
    key = os.getenv("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY не задан. Создайте локальный .env по .env.example.")
    provider = DirectToolProvider() if args.transport == "direct" else MCPToolProvider()
    model = OpenRouterToolModel(key, args.model)
    try:
        async with provider as active:
            result = await run_tool_loop(args.query, model, active)
    except Exception as exc:
        raise SystemExit(f"Живой вызов не выполнен: {exc}") from exc
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    load_local_env(ROOT / ".env")
    asyncio.run(main())
