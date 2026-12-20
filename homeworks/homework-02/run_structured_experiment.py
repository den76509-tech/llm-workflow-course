"""Run the homework 2 Structured Outputs experiment.

Examples:
    python run_structured_experiment.py --backend mock
    python run_structured_experiment.py --backend openrouter --model openrouter/free
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from review_workflow import (  # noqa: E402
    MockStructuredTransport,
    OpenRouterStructuredTransport,
    compare_generation_modes,
    load_invalid_responses,
    load_test_cases,
    run_retry_demonstrations,
    validate_invalid_responses,
    write_experiment_artifacts,
)
from review_workflow.structured_evaluation import markdown_table  # noqa: E402


def load_local_env(path: Path) -> None:
    """Load a gitignored local .env without adding another dependency."""

    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key in {"OPENROUTER_API_KEY", "OPENROUTER_MODEL"}:
            os.environ.setdefault(key, value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Structured Outputs modes")
    parser.add_argument(
        "--backend",
        choices=("auto", "openrouter", "mock"),
        default="auto",
        help="auto uses OpenRouter only when OPENROUTER_API_KEY is set",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
        help="OpenRouter model slug",
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "test_cases.json")
    parser.add_argument(
        "--invalid-data",
        type=Path,
        default=ROOT / "data" / "invalid_responses.json",
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    return parser.parse_args()


def main() -> int:
    load_local_env(ROOT / ".env")
    args = parse_args()
    selected = args.backend
    if selected == "auto":
        selected = "openrouter" if os.getenv("OPENROUTER_API_KEY") else "mock"

    if selected == "openrouter":
        transport = OpenRouterStructuredTransport(model=args.model)
        backend_name = f"openrouter:{args.model}"
    else:
        transport = MockStructuredTransport()
        backend_name = "mock"

    cases = load_test_cases(args.data)
    invalid_samples = load_invalid_responses(args.invalid_data)
    _, summary = compare_generation_modes(
        transport,
        cases,
        output_dir=args.results_dir,
        backend_name=backend_name,
        max_retries=2,
    )
    invalid_rows = validate_invalid_responses(invalid_samples)
    retry_demo = run_retry_demonstrations()
    write_experiment_artifacts(
        output_dir=args.results_dir,
        invalid_rows=invalid_rows,
        retry_demo=retry_demo,
        backend_name=backend_name,
        test_case_count=len(cases),
    )

    print(f"Backend: {backend_name}")
    print(f"Примеров: {len(cases)}")
    print("\nСравнение режимов:")
    print(markdown_table(summary))
    print("\nПроверка намеренно некорректных ответов:")
    print(markdown_table(invalid_rows))
    print("\nRetry и интеграция:")
    print(retry_demo)
    if selected == "mock":
        print(
            "\nВАЖНО: mock-прогон проверяет контракт, метрики и retry, но не оценивает "
            "качество реальной LLM. Для живого эксперимента используйте --backend openrouter."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
