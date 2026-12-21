import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import FaultProvider, ScenarioModel, run_agent, unsupported_numbers
from review_workflow.tool_models import ModelResponse, ToolCallRequest


class RepeatedPolicyModel:
    def complete(self, messages, tools):
        calls = sum(m["role"] == "tool" for m in messages)
        if calls < 2:
            return ModelResponse(tool_calls=[ToolCallRequest(
                id=f"policy_{calls}", name="search_policies",
                arguments={"query": "оплата" if calls == 0 else "возврат", "category": "billing"})])
        return ModelResponse(content="Регламент P-BILL-01 найден.")


class AgentTests(unittest.TestCase):
    def test_transient_failure_is_retried_once(self):
        result = run_agent("Найди правила billing при оплате.", ScenarioModel(), FaultProvider("transient"))
        self.assertEqual(result.status, "success")
        self.assertEqual(result.tool_calls, 2)

    def test_successful_policy_lookup_is_cached(self):
        result = run_agent("Найди правила billing при оплате.", RepeatedPolicyModel(), FaultProvider())
        self.assertEqual(result.status, "success")
        self.assertEqual(result.tool_calls, 1)
        self.assertTrue(any(x["event"] == "cache" for x in result.trajectory))

    def test_invented_deadline_is_detected(self):
        trajectory = [{"event": "tool", "result": {"success": True, "data": {"sla_hours": 4}}}]
        self.assertIn("30", unsupported_numbers("Вернём деньги за 30 дней.", "Возврат", trajectory))

    def test_step_limit_stops_agent(self):
        result = run_agent("Найди правила billing при оплате.", ScenarioModel(), FaultProvider(), max_steps=1)
        self.assertEqual(result.status, "step_limit")


if __name__ == "__main__":
    unittest.main()
