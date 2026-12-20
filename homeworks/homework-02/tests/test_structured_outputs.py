"""Tests for the strict schema, feedback retry and workflow gate."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_workflow import (  # noqa: E402
    GenerationMode,
    MockStructuredTransport,
    ScriptedTransport,
    StructuredGenerator,
    StructuredReview,
    compare_generation_modes,
    load_invalid_responses,
    load_test_cases,
    run_integrated_structured_workflow,
    validate_invalid_responses,
)
from review_workflow.structured_outputs import (  # noqa: E402
    TransportError,
    _sanitize_provider_detail,
    sample_payload,
)


class StructuredOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.review_id = "T-01"
        self.review_text = "Деньги списали дважды, возврата нет. Нужна помощь срочно."
        self.valid = sample_payload(self.review_id, self.review_text)

    def test_schema_contains_required_constraints(self) -> None:
        schema = StructuredReview.model_json_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertGreaterEqual(len(schema["properties"]), 5)
        self.assertIn("anyOf", schema["properties"]["customer_request"])
        self.assertIn("customer_request", schema["required"])
        self.assertEqual(schema["properties"]["confidence"]["minimum"], 0.0)
        self.assertEqual(schema["properties"]["confidence"]["maximum"], 1.0)
        self.assertIn("enum", schema["properties"]["sentiment"])

    def test_extra_fields_are_forbidden(self) -> None:
        with self.assertRaises(ValidationError):
            StructuredReview.model_validate({**self.valid, "unexpected": True})

    def test_python_business_validator_rejects_high_without_review(self) -> None:
        invalid = {**self.valid, "urgency": "high", "requires_human_review": False}
        with self.assertRaises(ValidationError):
            StructuredReview.model_validate(invalid)

    def test_retry_uses_feedback_and_recovers(self) -> None:
        transport = ScriptedTransport(
            ["not json", json.dumps(self.valid, ensure_ascii=False)]
        )
        generator = StructuredGenerator(transport, max_retries=2)
        result = generator.generate(
            review_id=self.review_id,
            review_text=self.review_text,
            mode=GenerationMode.PROMPT_ONLY,
        )
        self.assertTrue(result.success)
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(result.attempts[0].error_type, "json_syntax")
        self.assertIn("ОБРАТНАЯ СВЯЗЬ ВАЛИДАТОРА", transport.prompts[1])

    def test_retry_is_limited_to_two_retries(self) -> None:
        transport = ScriptedTransport(["not json"] * 3)
        generator = StructuredGenerator(transport, max_retries=2)
        result = generator.generate(
            review_id=self.review_id,
            review_text=self.review_text,
            mode=GenerationMode.PROMPT_ONLY,
        )
        self.assertFalse(result.success)
        self.assertEqual(len(result.attempts), 3)
        self.assertEqual(transport.call_count, 3)

    def test_non_retryable_provider_error_stops_immediately(self) -> None:
        class DailyLimitTransport:
            def __init__(self) -> None:
                self.call_count = 0

            def generate(self, **kwargs):
                self.call_count += 1
                raise TransportError("daily limit", retryable=False)

        transport = DailyLimitTransport()
        result = StructuredGenerator(transport, max_retries=2).generate(
            review_id=self.review_id,
            review_text=self.review_text,
            mode=GenerationMode.JSON_SCHEMA,
        )
        self.assertFalse(result.success)
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(transport.call_count, 1)

    def test_provider_diagnostics_are_sanitized(self) -> None:
        fake_key = "sk-or-" + "v1-" + "secretvalue1234567890"
        raw = f'{{"user_id":"user_secret","key":"{fake_key}"}}'
        sanitized = _sanitize_provider_detail(raw)
        self.assertNotIn("user_secret", sanitized)
        self.assertNotIn(fake_key, sanitized)

    def test_invalid_result_never_reaches_downstream(self) -> None:
        invalid = json.dumps(
            {**self.valid, "requires_human_review": False}, ensure_ascii=False
        )
        run = run_integrated_structured_workflow(
            self.review_id,
            self.review_text,
            StructuredGenerator(ScriptedTransport([invalid] * 3), max_retries=2),
            mode=GenerationMode.PROMPT_ONLY,
        )
        self.assertEqual(run.status, "error")
        self.assertFalse(run.downstream_executed)
        self.assertIsNone(run.decision)

    def test_validated_result_reaches_downstream(self) -> None:
        valid = json.dumps(self.valid, ensure_ascii=False)
        run = run_integrated_structured_workflow(
            self.review_id,
            self.review_text,
            StructuredGenerator(ScriptedTransport([valid]), max_retries=2),
            mode=GenerationMode.JSON_SCHEMA,
        )
        self.assertEqual(run.status, "ok")
        self.assertTrue(run.downstream_executed)
        self.assertEqual(run.decision.queue, "finance")

    def test_invalid_dataset_contains_at_least_three_rejected_samples(self) -> None:
        samples = load_invalid_responses(ROOT / "data" / "invalid_responses.json")
        rows = validate_invalid_responses(samples)
        self.assertGreaterEqual(len(rows), 3)
        self.assertTrue(all(not row["pydantic_valid"] for row in rows))

    def test_same_dataset_is_compared_in_both_modes(self) -> None:
        cases = load_test_cases(ROOT / "data" / "test_cases.json")
        rows, summary = compare_generation_modes(
            MockStructuredTransport(), cases, backend_name="mock"
        )
        self.assertEqual(len(rows), len(cases) * 2)
        self.assertEqual({row["mode"] for row in rows}, {"prompt_only", "json_schema"})
        self.assertEqual(len(summary), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
