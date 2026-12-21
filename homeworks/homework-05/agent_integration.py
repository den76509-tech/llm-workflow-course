"""Expose the selected RAG configuration as a bounded tool for Homework 4 agent."""

from __future__ import annotations

import sys
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "homework-04"))

from agent import FaultProvider, run_agent  # noqa: E402
from review_workflow.tool_models import ModelResponse, ToolCallRequest  # noqa: E402
from rag import PolicyRAG  # noqa: E402


class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=3, max_length=200)
    category: str | None = None


class RAGAgentProvider(FaultProvider):
    def __init__(self) -> None:
        super().__init__()
        self.rag = PolicyRAG()

    def schemas(self) -> list[dict[str, Any]]:
        return super().schemas() + [{
            "type": "function", "function": {
                "name": "search_policy_knowledge",
                "description": "Search policy knowledge base using multilingual embeddings and hybrid retrieval, then return a source-grounded answer.",
                "parameters": SearchKnowledgeArgs.model_json_schema(),
            },
        }]

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name != "search_policy_knowledge":
            return super().call(name, args)
        try:
            parsed = SearchKnowledgeArgs.model_validate(args)
            if parsed.category and parsed.category not in {x.category for x in self.rag.chunks}:
                raise ValueError("Unknown category")
            hits, latency = self.rag.retrieve(parsed.query, config="hybrid_metadata", category=parsed.category)
            answer = self.rag.answer(parsed.query, hits)
            return {"success": True, "data": {"answer": answer, "hits": hits, "latency_s": latency}, "error_code": None, "message": None}
        except (ValidationError, ValueError) as exc:
            return {"success": False, "data": None, "error_code": "invalid_arguments", "message": str(exc)}


class RAGScenarioModel:
    """Offline decision stub for an end-to-end agent/RAG integration check."""

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        query = next(str(m["content"]) for m in messages if m["role"] == "user")
        responses = [m for m in messages if m["role"] == "tool" and m.get("name") == "search_policy_knowledge"]
        if not responses:
            return ModelResponse(tool_calls=[ToolCallRequest(id="rag_call_1", name="search_policy_knowledge",
                arguments={"query": query, "category": "billing" if "списан" in query.lower() else None})],
                prompt_tokens=30, completion_tokens=15)
        result = json.loads(responses[-1]["content"])
        answer = result["data"]["answer"]["answer"] if result["success"] else "Поиск не выполнен."
        return ModelResponse(content=answer, prompt_tokens=40, completion_tokens=len(answer)//4)


if __name__ == "__main__":
    result = run_agent("Что делать при двойном списании?", RAGScenarioModel(), RAGAgentProvider())
    print(result.status, result.answer)
