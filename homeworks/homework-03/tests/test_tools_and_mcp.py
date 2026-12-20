from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_workflow.tool_calling import RuleBasedToolModel, run_tool_loop
from review_workflow.tool_evaluation import load_tool_test_cases
from review_workflow.tool_providers import DirectToolProvider, MCPToolProvider
from review_workflow.tools import get_default_registry


class ToolRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = get_default_registry()

    def test_at_least_three_strict_tool_schemas(self) -> None:
        schemas = self.registry.schemas()
        self.assertGreaterEqual(len(schemas), 3)
        self.assertTrue(all(item["function"]["parameters"]["additionalProperties"] is False for item in schemas))

    def test_valid_tools_return_structured_data(self) -> None:
        result = self.registry.invoke("search_policies", {"query": "возврат оплаты", "category": "billing"})
        self.assertTrue(result.success)
        self.assertGreater(result.data["count"], 0)

    def test_invalid_and_forbidden_calls_are_rejected(self) -> None:
        attempts = [
            self.registry.invoke("delete_all_reviews", {}),
            self.registry.invoke("get_customer_history", {"customer_id": "../../secret", "limit": 5}),
            self.registry.invoke("search_policies", {"query": "возврат", "limit": 100}),
            self.registry.invoke("search_policies", {"query": "file:///secret", "limit": 3}),
        ]
        self.assertTrue(all(not result.success for result in attempts))

    def test_prohibited_action_is_not_approved(self) -> None:
        result = self.registry.invoke("validate_recommended_action", {
            "category": "delivery", "action": "раскрывать телефон курьера клиенту нельзя"
        })
        self.assertTrue(result.success)
        self.assertFalse(result.data["approved"])


class ToolLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_multistep_direct_loop(self) -> None:
        query = "Клиент C004 жалуется на двойное списание. Посмотри его историю и правила billing, затем проверь действие: проверить транзакции, отменить повторное списание и сообщить срок возврата."
        async with DirectToolProvider() as provider:
            result = await run_tool_loop(query, RuleBasedToolModel(), provider)
        self.assertTrue(result.success)
        self.assertEqual(
            [call.name for call in result.tool_calls],
            ["get_customer_history", "search_policies", "validate_recommended_action"],
        )
        self.assertEqual(result.llm_calls, 3)

    async def test_mcp_lists_and_calls_tools(self) -> None:
        async with MCPToolProvider() as provider:
            tools = await provider.list_tools()
            result = await provider.call_tool("get_customer_history", {"customer_id": "C002", "limit": 3})
        self.assertGreaterEqual(len(tools), 3)
        self.assertTrue(result.success)
        self.assertEqual(result.data["customer_id"], "C002")

    async def test_all_five_cases_succeed_through_both_transports(self) -> None:
        cases = load_tool_test_cases(ROOT / "data" / "tool_test_cases.json")
        self.assertGreaterEqual(len(cases), 5)
        for provider in (DirectToolProvider(), MCPToolProvider()):
            async with provider as active:
                for case in cases:
                    result = await run_tool_loop(case.query, RuleBasedToolModel(), active)
                    self.assertTrue(result.success, case.id)
                    self.assertEqual([call.name for call in result.tool_calls], case.expected_tools)


if __name__ == "__main__":
    unittest.main()
