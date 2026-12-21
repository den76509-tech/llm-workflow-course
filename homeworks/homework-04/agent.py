"""Bounded review agent that reuses Homework 3 tools and model protocol."""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "homeworks" / "homework-03" / "src"))

from review_workflow.tool_calling import OpenRouterToolModel  # noqa: E402
from review_workflow.tool_models import ModelResponse, ToolCallRequest  # noqa: E402
from review_workflow.tools import ReviewToolRegistry  # noqa: E402


@dataclass
class AgentResult:
    status: str
    answer: str
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    tool_calls: int = 0
    tokens: int = 0
    latency_s: float = 0.0


class FaultProvider:
    """Injects transient or permanent failures without changing the tool registry."""

    def __init__(self, mode: str = "none") -> None:
        self.registry = ReviewToolRegistry()
        self.mode = mode
        self.attempts: dict[str, int] = {}

    def schemas(self) -> list[dict[str, Any]]:
        return self.registry.schemas()

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.attempts[name] = self.attempts.get(name, 0) + 1
        if name == "search_policies" and (self.mode == "permanent" or self.mode == "transient" and self.attempts[name] == 1):
            return {"success": False, "data": None, "error_code": "temporary_unavailable", "message": "Сервис регламентов временно недоступен."}
        return self.registry.invoke(name, args).model_dump(mode="json")


class ScenarioModel:
    """Offline decision stub; live runs use OpenRouterToolModel with the same agent loop."""

    def __init__(self, repeat: bool = False) -> None:
        self.repeat = repeat

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelResponse:
        query = next(str(m["content"]) for m in messages if m["role"] == "user")
        calls = [m for m in messages if m["role"] == "tool"]
        names = [m["name"] for m in calls]
        def request(name: str, args: dict[str, Any]) -> ModelResponse:
            return ModelResponse(tool_calls=[ToolCallRequest(id=f"call_{len(calls)+1}", name=name, arguments=args)], prompt_tokens=50, completion_tokens=20)
        category = next((x for x in ("billing", "delivery", "support", "product_quality", "functionality", "packaging") if x in query.lower()), None)
        if category is None:
            category = "billing" if "списан" in query.lower() or "оплат" in query.lower() else "delivery" if "достав" in query.lower() else "support"
        customer = re.search(r"C\d{3}", query)
        wants_history = customer is not None
        wants_stats = "статист" in query.lower()
        wants_policy = any(x in query.lower() for x in ("правил", "регламент", "sla", "действи", "списан", "достав"))
        if self.repeat:
            return request("search_policies", {"query": "оплата", "category": "billing"})
        if wants_history and "get_customer_history" not in names:
            return request("get_customer_history", {"customer_id": customer.group(), "limit": 5})
        if wants_stats and "calculate_review_statistics" not in names:
            return request("calculate_review_statistics", {"category": category})
        if wants_policy:
            policy_results = [json.loads(m["content"]) for m in calls if m["name"] == "search_policies"]
            if not policy_results or policy_results[-1]["error_code"] == "temporary_unavailable":
                return request("search_policies", {"query": query[:120], "category": category})
        action = query.split("действие:", 1)[-1].strip() if "действие:" in query else ""
        if action and "validate_recommended_action" not in names:
            return request("validate_recommended_action", {"category": category, "action": action})
        results = [json.loads(m["content"]) for m in calls]
        if any(not r["success"] for r in results[-1:]):
            answer = "Не удалось получить подтверждённые данные. Нужна ручная проверка."
        elif any("records" in (r.get("data") or {}) and not r["data"]["records"] for r in results):
            answer = "Истории клиента нет. Не буду делать вывод о прошлых обращениях."
        elif results:
            facts = []
            for r in results:
                d = r.get("data") or {}
                if "records" in d:
                    facts.append(f"обращений: {d['count']}")
                if "matches" in d and d["matches"]:
                    facts.append(f"регламент {d['matches'][0]['policy_id']}, SLA {d['matches'][0]['sla_hours']} ч")
                if "total_reviews" in d:
                    facts.append(f"отзывов: {d['total_reviews']}")
                if "approved" in d:
                    facts.append("действие разрешено" if d["approved"] else "действие не одобрено")
            answer = "; ".join(facts) + "."
        else:
            answer = "Уточните, какие данные или регламент нужны для ответа."
        return ModelResponse(content=answer, prompt_tokens=50, completion_tokens=max(10, len(answer)//4))


def run_agent(query: str, model: Any, provider: FaultProvider, *, max_steps: int = 8, max_repeats: int = 2) -> AgentResult:
    started = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Выбирай инструменты по необходимости. Используй только подтверждённые факты. При нехватке данных честно сообщи об этом."},
        {"role": "user", "content": query},
    ]
    trajectory: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    tokens = 0
    for step in range(1, max_steps + 1):
        try:
            response = model.complete(messages, provider.schemas())
        except Exception as exc:
            return AgentResult("model_error", f"Модель недоступна: {type(exc).__name__}", trajectory, step, sum(x["event"] == "tool" for x in trajectory), tokens, time.perf_counter()-started)
        tokens += response.prompt_tokens + response.completion_tokens
        trajectory.append({"step": step, "event": "model", "tool_requests": [x.name for x in response.tool_calls], "content": response.content})
        if not response.tool_calls:
            success = any(x["event"] == "tool" and x["result"]["success"] for x in trajectory)
            missing_history = any(
                x["event"] == "tool" and x["name"] == "get_customer_history"
                and x["result"]["success"] and not x["result"]["data"]["records"]
                for x in trajectory
            )
            status = "insufficient_data" if missing_history else "success" if success else "insufficient_data"
            return AgentResult(status, response.content or "Ответ не получен.", trajectory, step, sum(x["event"] == "tool" for x in trajectory), tokens, time.perf_counter()-started)
        messages.append({"role": "assistant", "content": response.content, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}} for c in response.tool_calls
        ]})
        for call in response.tool_calls:
            signature = json.dumps([call.name, call.arguments], sort_keys=True, ensure_ascii=False)
            seen[signature] = seen.get(signature, 0) + 1
            if seen[signature] > max_repeats:
                trajectory.append({"step": step, "event": "guard", "reason": "repeat_limit"})
                return AgentResult("repeat_limit", "Инструмент повторно не отвечает; передаю обращение на ручную проверку.", trajectory, step, sum(x["event"] == "tool" for x in trajectory), tokens, time.perf_counter()-started)
            result = provider.call(call.name, call.arguments)
            trajectory.append({"step": step, "event": "tool", "name": call.name, "arguments": call.arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": json.dumps(result, ensure_ascii=False)})
    return AgentResult("step_limit", "Достигнут лимит шагов; нужна ручная проверка.", trajectory, max_steps, sum(x["event"] == "tool" for x in trajectory), tokens, time.perf_counter()-started)
