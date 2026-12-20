"""Run the required comparison on the shared dataset.

Examples:
    python run_experiment.py --backend mock
    python run_experiment.py --backend openrouter --model openai/gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from review_workflow import (  # noqa: E402
    MockBackend,
    OpenRouterBackend,
    evaluate_architectures,
    load_test_cases,
    run_failure_demo,
)
from review_workflow.evaluation import markdown_table  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare one-shot and workflow")
    parser.add_argument(
        "--backend",
        choices=("auto", "openrouter", "mock"),
        default="auto",
        help="auto uses OpenRouter when OPENROUTER_API_KEY is set, otherwise mock",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        help="OpenRouter model slug",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "test_cases.json",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="optional smoke-test limit; use 0 for all cases required by the assignment",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = args.backend
    if selected == "auto":
        selected = "openrouter" if os.getenv("OPENROUTER_API_KEY") else "mock"

    if selected == "openrouter":
        backend = OpenRouterBackend(model=args.model)
        backend_name = f"openrouter:{args.model}"
    else:
        backend = MockBackend()
        backend_name = "mock"

    cases = load_test_cases(args.data)
    if args.limit > 0:
        cases = cases[: args.limit]
        if len(cases) < 10:
            print("ВНИМАНИЕ: --limit используется только для smoke-теста; это не полный эксперимент.")

    rows, summary = evaluate_architectures(
        backend,
        cases,
        output_dir=args.results_dir,
        backend_name=backend_name,
    )
    print(f"Backend: {backend_name}")
    print(f"Примеров: {len(cases)}")
    print(markdown_table(summary))

    differences = []
    by_case: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_case.setdefault(row["case_id"], {})[row["architecture"]] = row
    for case_id, pair in by_case.items():
        if pair["one_shot"]["quality_score"] != pair["workflow"]["quality_score"]:
            differences.append(
                {
                    "case_id": case_id,
                    "one_shot_quality": pair["one_shot"]["quality_score"],
                    "workflow_quality": pair["workflow"]["quality_score"],
                    "one_shot_category": pair["one_shot"]["predicted_category"],
                    "workflow_category": pair["workflow"]["predicted_category"],
                    "one_shot_sentiment": pair["one_shot"]["predicted_sentiment"],
                    "workflow_sentiment": pair["workflow"]["predicted_sentiment"],
                }
            )
    print("\nСлучаи расхождения:")
    print(markdown_table(differences) if differences else "Нет расхождений")

    failure = run_failure_demo(cases[0], fail_stage="action")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "failure_injection.json").write_text(
        json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nИскусственная ошибка этапа action:")
    print(json.dumps(failure, ensure_ascii=False, indent=2))
    if selected == "mock":
        print(
            "\nВАЖНО: mock-прогон проверяет код и метрики, но не является оценкой качества LLM. "
            "Перед сдачей запустите --backend openrouter."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
