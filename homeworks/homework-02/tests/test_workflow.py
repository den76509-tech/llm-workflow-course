"""Regression tests for the workflow contracts and error handling."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_workflow import (  # noqa: E402
    FaultInjectingBackend,
    MockBackend,
    analyze_one_shot,
    analyze_workflow,
    load_test_cases,
)
from review_workflow.backends import extract_json  # noqa: E402


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = load_test_cases(ROOT / "data" / "test_cases.json")

    def test_dataset_meets_assignment_minimum(self) -> None:
        self.assertGreaterEqual(len(self.cases), 10)
        self.assertGreaterEqual(sum(case.ambiguous for case in self.cases), 2)

    def test_json_extraction_accepts_fenced_object(self) -> None:
        self.assertEqual(extract_json('```json\n{"ok": true}\n```'), {"ok": True})

    def test_one_shot_uses_exactly_one_call(self) -> None:
        backend = MockBackend()
        run = analyze_one_shot("X", "Товар отличный.", backend)
        self.assertEqual(run.metrics.llm_calls, 1)
        self.assertEqual(backend.call_count, 1)
        self.assertEqual(run.analysis.status, "ok")

    def test_workflow_uses_three_calls_and_returns_comparable_schema(self) -> None:
        backend = MockBackend()
        run = analyze_workflow("X", "Деньги списали дважды.", backend)
        self.assertEqual(run.metrics.llm_calls, 3)
        self.assertEqual(backend.call_count, 3)
        data = run.analysis.model_dump()
        for field in (
            "sentiment",
            "category",
            "urgency",
            "aspects",
            "summary",
            "recommended_action",
            "confidence",
        ):
            self.assertIn(field, data)

    def test_failed_parallel_stage_returns_partial_valid_result(self) -> None:
        backend = FaultInjectingBackend(
            MockBackend(), fail_stage="action", times=1
        )
        run = analyze_workflow("X", "Товар отличный.", backend)
        self.assertEqual(run.analysis.status, "partial")
        self.assertEqual(run.analysis.urgency, "medium")
        self.assertIn("ручную проверку", run.analysis.recommended_action)
        self.assertTrue(any("Искусственная ошибка" in item for item in run.analysis.warnings))

    def test_test_data_is_valid_json(self) -> None:
        raw = json.loads((ROOT / "data" / "test_cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len(raw), len(self.cases))


if __name__ == "__main__":
    unittest.main(verbosity=2)
