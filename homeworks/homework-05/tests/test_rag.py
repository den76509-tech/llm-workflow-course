import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import PolicyRAG, build_chunks, retrieval_metrics
from agent_integration import RAGAgentProvider, RAGScenarioModel, run_agent


class RAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = PolicyRAG()

    def test_chunks_have_stable_source_ids(self):
        chunks = build_chunks()
        self.assertEqual(len(chunks), 21)
        self.assertEqual(len({x.chunk_id for x in chunks}), 21)

    def test_annotated_queries_are_retrieved(self):
        cases = json.loads((Path(__file__).resolve().parents[1] / "data" / "queries.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 15)
        for case in cases:
            hits, _ = self.rag.retrieve(case["query"], config="hybrid_metadata", category=case["category"])
            if case["relevant"]:
                self.assertEqual(retrieval_metrics(hits, case["relevant"])["hit"], 1, case["id"])
            else:
                self.assertTrue(self.rag.answer(case["query"], hits)["abstained"])

    def test_agent_uses_rag_tool(self):
        result = run_agent("Что делать при двойном списании?", RAGScenarioModel(), RAGAgentProvider())
        self.assertEqual(result.status, "success")
        self.assertTrue(any(x.get("name") == "search_policy_knowledge" for x in result.trajectory))


if __name__ == "__main__":
    unittest.main()
