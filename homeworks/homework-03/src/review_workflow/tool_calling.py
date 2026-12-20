"""Bounded multi-step tool-calling loop with offline and OpenRouter models."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Protocol

from .tool_models import (
    ModelResponse,
    ToolCallRecord,
    ToolCallRequest,
    ToolLoopResult,
)


class ToolProvider(Protocol):
    async def list_tools(self) -> list[dict[str, Any]]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...


class ToolCallingModel(Protocol):
    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse: ...


class RuleBasedToolModel:
    """Deterministic model double used to make the experiment reproducible offline."""

    @staticmethod
    def _called(messages: list[dict[str, Any]]) -> list[str]:
        return [str(item.get("name")) for item in messages if item.get("role") == "tool"]

    @staticmethod
    def _user_text(messages: list[dict[str, Any]]) -> str:
        return next(
            str(item["content"])
            for item in messages
            if item.get("role") == "user"
        )

    @staticmethod
    def _category(text: str) -> str | None:
        for value in (
            "billing", "delivery", "support", "product_quality",
            "functionality", "packaging", "other",
        ):
            if value in text.lower():
                return value
        if "оплат" in text.lower() or "списан" in text.lower():
            return "billing"
        return None

    @staticmethod
    def _call(name: str, arguments: dict[str, Any]) -> ToolCallRequest:
        return ToolCallRequest(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=arguments)

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        started = time.perf_counter()
        text = self._user_text(messages)
        lowered = text.lower()
        called = self._called(messages)
        calls: list[ToolCallRequest] = []
        category = self._category(text)

        needs_history = "истори" in lowered or (
            "клиент" in lowered and any(word in lowered for word in ("обращен", "последн"))
        )
        if needs_history and "get_customer_history" not in called:
            customer = re.search(r"\bC\d{3}\b", text, flags=re.IGNORECASE)
            calls.append(self._call("get_customer_history", {
                "customer_id": customer.group(0).upper() if customer else "C000", "limit": 5
            }))
        if any(word in lowered for word in ("правил", "регламент", "sla", "возврат")) and "search_policies" not in called:
            arguments: dict[str, Any] = {"query": text[:120], "limit": 3}
            if category:
                arguments["category"] = category
            calls.append(self._call("search_policies", arguments))
        if "статист" in lowered and "calculate_review_statistics" not in called:
            arguments = {}
            if category:
                arguments["category"] = category
            for sentiment, marker in (("negative", "негатив"), ("positive", "позитив"), ("neutral", "нейтраль")):
                if marker in lowered:
                    arguments["sentiment"] = sentiment
            calls.append(self._call("calculate_review_statistics", arguments))

        asks_validation = "проверь действие:" in lowered
        prerequisites_done = not any(
            call.name in {"search_policies", "get_customer_history"} for call in calls
        )
        if asks_validation and prerequisites_done and "validate_recommended_action" not in called:
            action = text[lowered.index("проверь действие:") + len("проверь действие:"):].strip()
            calls.append(self._call("validate_recommended_action", {
                "category": category or "other", "action": action
            }))

        prompt_tokens = max(1, sum(len(str(item)) for item in messages) // 4)
        if calls:
            return ModelResponse(
                tool_calls=calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=max(8, len(calls) * 18),
                latency_s=time.perf_counter() - started,
            )

        facts: list[dict[str, Any]] = []
        for message in messages:
            if message.get("role") == "tool":
                try:
                    facts.append(json.loads(str(message["content"])))
                except json.JSONDecodeError:
                    pass
        answer = self._human_answer(facts)
        return ModelResponse(
            content=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=max(15, len(answer) // 4),
            latency_s=time.perf_counter() - started,
        )

    @staticmethod
    def _human_answer(results: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for envelope in results:
            if not envelope.get("success"):
                parts.append("Один из шагов не выполнен: " + str(envelope.get("message")))
                continue
            data = envelope.get("data") or {}
            if "matches" in data:
                matches = data["matches"]
                if matches:
                    first = matches[0]
                    parts.append(f"Нашёл регламент «{first['title']}»: SLA — {first['sla_hours']} ч.")
                else:
                    parts.append("Подходящий регламент не найден.")
            elif "records" in data:
                parts.append(f"В истории клиента найдено обращений: {data['count']}.")
            elif "total_reviews" in data:
                parts.append(
                    f"По выбранному фильтру найдено {data['total_reviews']} отзывов; "
                    f"доля решённых — {data['resolution_rate']:.0%}."
                )
            elif "approved" in data:
                verdict = "соответствует регламенту" if data["approved"] else "требует ручной проверки"
                parts.append(f"Предложенное действие {verdict}.")
        return " ".join(parts) or "Не удалось получить факты для ответа."


class OpenRouterToolModel:
    """Real OpenAI-compatible Tool Calling through OpenRouter."""

    def __init__(self, api_key: str, model: str = "openrouter/free", timeout_s: float = 90) -> None:
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        started = time.perf_counter()
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0,
        }, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/den76509-tech/llm-workflow-course",
                "X-Title": "URFU LLM Workflow Homework 3",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"OpenRouter HTTP {exc.code}: {body}") from exc
        message = data["choices"][0]["message"]
        calls = []
        for item in message.get("tool_calls") or []:
            calls.append(ToolCallRequest(
                id=item["id"],
                name=item["function"]["name"],
                arguments=json.loads(item["function"]["arguments"]),
            ))
        usage = data.get("usage") or {}
        return ModelResponse(
            content=message.get("content"),
            tool_calls=calls,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=time.perf_counter() - started,
        )


async def run_tool_loop(
    query: str,
    model: ToolCallingModel,
    provider: ToolProvider,
    *,
    max_rounds: int = 6,
    max_tool_calls: int = 10,
) -> ToolLoopResult:
    started = time.perf_counter()
    tools = await provider.list_tools()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Use tools for facts. Never invent tool results. Answer briefly in Russian."},
        {"role": "user", "content": query},
    ]
    records: list[ToolCallRecord] = []
    errors: list[str] = []
    tokens = 0
    final_answer = ""

    for round_number in range(1, max_rounds + 1):
        response = model.complete(messages, tools)
        tokens += response.prompt_tokens + response.completion_tokens
        if not response.tool_calls:
            final_answer = response.content or "Модель завершила работу без текста."
            break
        if len(records) + len(response.tool_calls) > max_tool_calls:
            errors.append("tool_call_limit_exceeded")
            break
        messages.append({
            "role": "assistant",
            "content": response.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                }
                for call in response.tool_calls
            ],
        })
        for call in response.tool_calls:
            call_started = time.perf_counter()
            result = await provider.call_tool(call.name, call.arguments)
            latency = time.perf_counter() - call_started
            records.append(ToolCallRecord(
                round=round_number,
                name=call.name,
                arguments=call.arguments,
                success=result.success,
                latency_s=latency,
                error_code=result.error_code,
            ))
            if not result.success:
                errors.append(f"{call.name}:{result.error_code}")
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": result.model_dump_json(),
            })
    else:
        errors.append("max_rounds_exceeded")

    return ToolLoopResult(
        final_answer=final_answer or "Выполнение остановлено безопасным ограничителем.",
        success=bool(final_answer) and not errors,
        tool_calls=records,
        llm_calls=min(max_rounds, 1 + max((record.round for record in records), default=0)),
        total_tokens=tokens,
        latency_s=time.perf_counter() - started,
        errors=errors,
    )
