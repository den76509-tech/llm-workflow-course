"""OpenRouter and deterministic test backends.

The production backend uses only Python's standard library for HTTP, which
keeps the project small and makes the network boundary easy to audit.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .models import (
    ActionAnalysis,
    AnalysisPayload,
    RouteDecision,
    SemanticAnalysis,
    UsageMetrics,
)


T = TypeVar("T", bound=BaseModel)


@dataclass
class StageResponse:
    value: BaseModel | None
    usage: UsageMetrics
    errors: list[str] = field(default_factory=list)


class LLMBackend(Protocol):
    def complete_json(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> StageResponse:
        """Return a validated Pydantic model or a structured stage failure."""


def add_usage(*items: UsageMetrics) -> UsageMetrics:
    return UsageMetrics(
        llm_calls=sum(item.llm_calls for item in items),
        prompt_tokens=sum(item.prompt_tokens for item in items),
        completion_tokens=sum(item.completion_tokens for item in items),
        total_tokens=sum(item.total_tokens for item in items),
        cost_usd=sum(item.cost_usd for item in items),
        latency_s=sum(item.latency_s for item in items),
    )


def extract_json(text: str) -> dict[str, Any]:
    """Extract one JSON object from plain text or a fenced model response."""

    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.I)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM response does not contain a JSON object")
        parsed = json.loads(candidate[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


class OpenRouterBackend:
    """Minimal OpenRouter Chat Completions client with validation and retry."""

    endpoint = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 90.0,
        max_attempts: int = 2,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Use --backend mock for an offline smoke test."
            )
        self.model = model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        self.timeout_s = timeout_s
        self.max_attempts = max(1, max_attempts)

    @staticmethod
    def _message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        raise ValueError("Unexpected message content type")

    @staticmethod
    def _usage_from_response(data: dict[str, Any], latency_s: float) -> UsageMetrics:
        raw = data.get("usage") or {}
        prompt = int(raw.get("prompt_tokens", raw.get("input_tokens", 0)) or 0)
        completion = int(
            raw.get("completion_tokens", raw.get("output_tokens", 0)) or 0
        )
        total = int(raw.get("total_tokens", prompt + completion) or 0)
        cost = float(raw.get("cost", 0.0) or 0.0)
        return UsageMetrics(
            llm_calls=1,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            cost_usd=cost,
            latency_s=latency_s,
        )

    def complete_json(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> StageResponse:
        errors: list[str] = []
        accumulated = UsageMetrics()
        schema_name = re.sub(r"[^a-zA-Z0-9_-]", "_", stage)[:64]
        schema_hint = json.dumps(
            response_model.model_json_schema(), ensure_ascii=False, separators=(",", ":")
        )

        for attempt in range(self.max_attempts):
            attempt_recorded = False
            if attempt == 0:
                response_format: dict[str, Any] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": response_model.model_json_schema(),
                    },
                }
            else:
                # Compatibility fallback for models/providers without JSON Schema.
                response_format = {"type": "json_object"}

            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": f"{user_prompt}\n\nJSON_SCHEMA:\n{schema_hint}",
                    },
                ],
                "temperature": 0,
                "max_tokens": 700,
                "response_format": response_format,
                "usage": {"include": True},
            }
            request = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://localhost/urfu-llm-homework",
                    "X-OpenRouter-Title": "UrFU LLM Workflow Homework",
                },
                method="POST",
            )
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    body = response.read().decode("utf-8")
                latency = time.perf_counter() - started
                data = json.loads(body)
                usage = self._usage_from_response(data, latency)
                accumulated = add_usage(accumulated, usage)
                attempt_recorded = True
                content = self._message_text(data["choices"][0]["message"]["content"])
                value = response_model.model_validate(extract_json(content))
                accumulated.latency_s = round(accumulated.latency_s, 6)
                return StageResponse(value=value, usage=accumulated, errors=errors)
            except urllib.error.HTTPError as exc:
                latency = time.perf_counter() - started
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                accumulated = add_usage(
                    accumulated, UsageMetrics(llm_calls=1, latency_s=latency)
                )
                errors.append(f"HTTP {exc.code}: {detail}")
            except (
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
                ValidationError,
            ) as exc:
                latency = time.perf_counter() - started
                # If an answer was returned but failed validation, token usage may
                # already be present in accumulated. Otherwise count the attempt.
                if not attempt_recorded:
                    accumulated = add_usage(
                        accumulated, UsageMetrics(llm_calls=1, latency_s=latency)
                    )
                errors.append(f"{type(exc).__name__}: {exc}")

        accumulated.latency_s = round(accumulated.latency_s, 6)
        return StageResponse(value=None, usage=accumulated, errors=errors)


def _review_from_prompt(prompt: str) -> str:
    marker = "ОТЗЫВ:\n"
    if marker in prompt:
        return prompt.split(marker, 1)[1].strip()
    return prompt.strip()


def _route(text: str, *, baseline: bool = False) -> str:
    lower = text.lower()
    if any(word in lower for word in ("списал", "оплат", "деньг", "возврат")):
        return "billing"
    if any(word in lower for word in ("оператор", "поддерж", "ответил", "ответа")):
        return "support"
    if any(word in lower for word in ("вылет", "экспорт", "темн", "кнопк", "приложен")):
        return "functionality"
    if any(word in lower for word in ("упаков", "коробк")):
        return "packaging"
    if baseline and any(word in lower for word in ("достав", "курьер", "опоздал")):
        return "delivery"
    if any(word in lower for word in ("брак", "качест", "слом", "товар")):
        return "product_quality"
    if any(word in lower for word in ("достав", "курьер", "опоздал")):
        return "delivery"
    return "other"


def _sentiment(text: str, *, baseline: bool = False) -> str:
    lower = text.lower()
    if not baseline and "«прекрас" in lower and any(
        word in lower for word in ("снова", "вылет", "не работает")
    ):
        return "negative"
    positive_words = ("отлич", "доволен", "быстр", "вежлив", "идеаль", "супер")
    negative_words = (
        "брак",
        "опоздал",
        "не работает",
        "вылет",
        "списали дважды",
        "помят",
        "нет ответа",
        "третий день",
    )
    has_positive = any(word in lower for word in positive_words)
    has_negative = any(word in lower for word in negative_words)
    if baseline and "прекрас" in lower:
        has_positive = True
        has_negative = False
    if has_positive and has_negative:
        return "mixed"
    if has_negative:
        return "negative"
    if has_positive:
        return "positive"
    return "neutral"


def _urgency(text: str) -> str:
    lower = text.lower()
    if any(
        phrase in lower
        for phrase in (
            "списали дважды",
            "не работает",
            "снова вылет",
            "третий день",
            "нет ответа",
            "бракован",
            "на неделю",
        )
    ):
        return "high"
    if any(word in lower for word in ("помят", "добавьте", "хотелось", "просьб")):
        return "medium"
    return "low"


def _aspects(text: str, category: str) -> list[str]:
    mapping = {
        "billing": "оплата и возвраты",
        "support": "работа поддержки",
        "functionality": "функциональность приложения",
        "packaging": "состояние упаковки",
        "product_quality": "качество товара",
        "delivery": "срок и качество доставки",
        "other": "общее впечатление",
    }
    aspects = [mapping[category]]
    lower = text.lower()
    if "быстр" in lower and category != "delivery":
        aspects.append("скорость доставки")
    if "цен" in lower:
        aspects.append("цена")
    return aspects


def _action(category: str, urgency: str) -> str:
    actions = {
        "billing": "Проверить транзакции, отменить повторное списание и сообщить срок возврата.",
        "support": "Передать обращение старшему специалисту и дать клиенту конкретный срок ответа.",
        "functionality": "Зарегистрировать дефект или запрос функции и запросить данные для воспроизведения.",
        "packaging": "Проверить упаковочный процесс и предложить компенсацию при повреждении товара.",
        "product_quality": "Предложить замену или возврат и передать дефект в контроль качества.",
        "delivery": "Проверить трекинг, объяснить задержку и предложить компенсацию по правилам сервиса.",
        "other": "Уточнить детали и поблагодарить пользователя за обратную связь.",
    }
    prefix = "Обработать в приоритетном порядке. " if urgency == "high" else ""
    return prefix + actions[category]


class MockBackend:
    """Deterministic backend for tests and offline execution, not an LLM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.call_count = 0

    def complete_json(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> StageResponse:
        started = time.perf_counter()
        text = _review_from_prompt(user_prompt)
        with self._lock:
            self.call_count += 1

        if stage == "one_shot":
            category = _route(text, baseline=True)
            sentiment = _sentiment(text, baseline=True)
            urgency = _urgency(text)
            value: BaseModel = AnalysisPayload(
                sentiment=sentiment,
                category=category,
                urgency=urgency,
                aspects=_aspects(text, category),
                summary=f"Отзыв о категории {category}: {text[:180]}",
                recommended_action=_action(category, urgency),
                confidence=0.72,
            )
        elif stage == "route":
            category = _route(text)
            value = RouteDecision(
                category=category,
                focus=_aspects(text, category)[:4],
                rationale="Категория выбрана по основной проблеме и требуемому владельцу процесса.",
            )
        elif stage == "semantic":
            category = _route(text)
            value = SemanticAnalysis(
                sentiment=_sentiment(text),
                aspects=_aspects(text, category),
                summary=f"Пользователь сообщает: {text[:220]}",
                confidence=0.88,
            )
        elif stage == "action":
            category = _route(text)
            urgency = _urgency(text)
            value = ActionAnalysis(
                urgency=urgency,
                recommended_action=_action(category, urgency),
                confidence=0.86,
            )
        else:
            return StageResponse(
                value=None,
                usage=UsageMetrics(llm_calls=1),
                errors=[f"Unknown mock stage: {stage}"],
            )

        response_json = value.model_dump_json()
        prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        completion_tokens = max(1, len(response_json) // 4)
        latency = time.perf_counter() - started
        return StageResponse(
            value=response_model.model_validate(value.model_dump()),
            usage=UsageMetrics(
                llm_calls=1,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_s=round(latency, 6),
            ),
        )


class FaultInjectingBackend:
    """Decorator used to study how one failed stage affects the workflow."""

    def __init__(self, base: LLMBackend, *, fail_stage: str, times: int = 1) -> None:
        self.base = base
        self.fail_stage = fail_stage
        self.remaining = max(0, times)
        self._lock = threading.Lock()

    def complete_json(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> StageResponse:
        with self._lock:
            should_fail = stage == self.fail_stage and self.remaining > 0
            if should_fail:
                self.remaining -= 1
        if should_fail:
            return StageResponse(
                value=None,
                usage=UsageMetrics(llm_calls=1),
                errors=[f"Искусственная ошибка этапа '{stage}'"],
            )
        return self.base.complete_json(
            stage=stage,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
        )
