"""Reliable Structured Outputs with validation feedback and bounded retry."""

from __future__ import annotations

import json
import http.client
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from .backends import (
    _action,
    _aspects,
    _route,
    _sentiment,
    _urgency,
    add_usage,
)
from .models import (
    DownstreamDecision,
    GenerationMode,
    IntegratedWorkflowRun,
    StructuredAttempt,
    StructuredGenerationResult,
    StructuredReview,
    UsageMetrics,
)


STRUCTURED_SYSTEM_PROMPT = """Ты анализируешь пользовательские отзывы.
Верни один JSON-объект по заданному контракту. Не используй Markdown.
Не добавляй факты, которых нет в отзыве. Высокая срочность или уверенность
ниже 0.60 обязательно требуют requires_human_review=true."""


@dataclass
class RawLLMResponse:
    content: str
    usage: UsageMetrics
    mode_used: str
    fallback_reason: str | None = None


class StructuredTransport(Protocol):
    def generate(
        self,
        *,
        mode: GenerationMode,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> RawLLMResponse:
        """Return raw provider text without performing Pydantic validation."""


class TransportError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        usage: UsageMetrics | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.usage = usage or UsageMetrics(llm_calls=1)
        self.retryable = retryable


def _usage_from_provider(data: dict[str, Any], latency_s: float) -> UsageMetrics:
    raw = data.get("usage") or {}
    prompt = int(raw.get("prompt_tokens", raw.get("input_tokens", 0)) or 0)
    completion = int(raw.get("completion_tokens", raw.get("output_tokens", 0)) or 0)
    total = int(raw.get("total_tokens", prompt + completion) or 0)
    return UsageMetrics(
        llm_calls=1,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        cost_usd=float(raw.get("cost", 0.0) or 0.0),
        latency_s=round(latency_s, 6),
    )


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    raise ValueError("Unexpected message content type")


def _sanitize_provider_detail(detail: str) -> str:
    """Remove credentials and account identifiers from persisted diagnostics."""

    detail = re.sub(r"sk-or-v1-[A-Za-z0-9_-]+", "[redacted-api-key]", detail)
    detail = re.sub(
        r'"user_id"\s*:\s*"[^"]+"', '"user_id":"[redacted]"', detail
    )
    return detail


class OpenRouterStructuredTransport:
    """OpenAI-compatible transport for Prompt-only and native JSON Schema."""

    endpoint = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 90.0,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        self.model = model or os.getenv(
            "OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"
        )
        self.timeout_s = timeout_s

    def _request(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], UsageMetrics]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_tokens": 1000,
            "usage": {"include": True},
        }
        if response_format is not None:
            payload["response_format"] = response_format
            if response_format.get("type") == "json_schema":
                payload["provider"] = {"require_parameters": True}
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://localhost/urfu-llm-homework-2",
                "X-OpenRouter-Title": "UrFU Structured Outputs Homework",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = response.read().decode("utf-8")
            data = json.loads(body)
            return data, _usage_from_provider(data, time.perf_counter() - started)
        except urllib.error.HTTPError as exc:
            elapsed = time.perf_counter() - started
            detail = _sanitize_provider_detail(
                exc.read().decode("utf-8", errors="replace")[:800]
            )
            error = TransportError(
                f"HTTP {exc.code}: {detail}",
                usage=UsageMetrics(llm_calls=1, latency_s=round(elapsed, 6)),
                retryable=(
                    exc.code >= 500
                    or (
                        exc.code == 429
                        and "free-models-per-day" not in detail.lower()
                        and "daily_limit" not in detail.lower()
                    )
                ),
            )
            error.http_code = exc.code  # type: ignore[attr-defined]
            error.detail = detail  # type: ignore[attr-defined]
            raise error from exc
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            ConnectionError,
            OSError,
        ) as exc:
            elapsed = time.perf_counter() - started
            raise TransportError(
                f"{type(exc).__name__}: {exc}",
                usage=UsageMetrics(llm_calls=1, latency_s=round(elapsed, 6)),
            ) from exc

    def generate(
        self,
        *,
        mode: GenerationMode,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> RawLLMResponse:
        schema = response_model.model_json_schema()
        schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        prompted_user = f"{user_prompt}\n\nJSON_SCHEMA:\n{schema_text}"
        response_format: dict[str, Any] | None = None
        if mode == GenerationMode.JSON_SCHEMA:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_review",
                    "strict": True,
                    "schema": schema,
                },
            }
        try:
            data, usage = self._request(
                system_prompt=system_prompt,
                user_prompt=prompted_user,
                response_format=response_format,
            )
            content = _message_text(data["choices"][0]["message"]["content"])
            return RawLLMResponse(
                content=content,
                usage=usage,
                mode_used=mode.value,
            )
        except TransportError as exc:
            detail = str(getattr(exc, "detail", "")).lower()
            code = getattr(exc, "http_code", None)
            unsupported = mode == GenerationMode.JSON_SCHEMA and code in {400, 404, 422} and any(
                token in detail
                for token in ("json_schema", "response_format", "structured", "not support")
            )
            if not unsupported:
                raise
            fallback_data, fallback_usage = self._request(
                system_prompt=system_prompt,
                user_prompt=prompted_user,
                response_format={"type": "json_object"},
            )
            content = _message_text(
                fallback_data["choices"][0]["message"]["content"]
            )
            return RawLLMResponse(
                content=content,
                usage=add_usage(exc.usage, fallback_usage),
                mode_used="json_object",
                fallback_reason=(
                    "Provider/model rejected JSON Schema; JSON mode was used as the "
                    "documented compatibility fallback."
                ),
            )


def _review_parts(user_prompt: str) -> tuple[str, str]:
    id_match = re.search(r"ИДЕНТИФИКАТОР:\s*([^\n]+)", user_prompt)
    review_id = id_match.group(1).strip() if id_match else "UNKNOWN"
    marker = "ОТЗЫВ:\n"
    text = user_prompt.split(marker, 1)[1] if marker in user_prompt else user_prompt
    text = text.split("\n\nПРЕДЫДУЩИЙ ОТВЕТ:", 1)[0].strip()
    return review_id, text


def sample_payload(review_id: str, review_text: str) -> dict[str, Any]:
    """Create a deterministic valid payload for tests and the offline demo."""

    category = _route(review_text)
    urgency = _urgency(review_text)
    confidence = 0.86
    request_markers = ("?", "добавьте", "нужна помощь", "хотелось", "пожалуйста")
    customer_request = (
        review_text[:240]
        if any(marker in review_text.lower() for marker in request_markers)
        else None
    )
    return {
        "review_id": review_id,
        "sentiment": _sentiment(review_text),
        "category": category,
        "urgency": urgency,
        "aspects": _aspects(review_text, category),
        "summary": f"Пользователь сообщает: {review_text[:260]}",
        "customer_request": customer_request,
        "recommended_action": _action(category, urgency),
        "confidence": confidence,
        "requires_human_review": urgency == "high" or confidence < 0.60,
    }


class MockStructuredTransport:
    """Deterministic offline transport; not evidence of real LLM quality."""

    def __init__(self) -> None:
        self.call_count = 0
        self.prompts: list[str] = []
        self._attempts: dict[tuple[str, str], int] = {}

    def generate(
        self,
        *,
        mode: GenerationMode,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> RawLLMResponse:
        started = time.perf_counter()
        self.call_count += 1
        self.prompts.append(user_prompt)
        review_id, text = _review_parts(user_prompt)
        key = (mode.value, review_id)
        attempt = self._attempts.get(key, 0) + 1
        self._attempts[key] = attempt
        payload = sample_payload(review_id, text)

        if mode == GenerationMode.PROMPT_ONLY and attempt == 1 and review_id == "R08":
            content = '{"review_id":"R08","sentiment":"neutral"'
        elif mode == GenerationMode.PROMPT_ONLY and attempt == 1 and review_id == "R09":
            payload["unexpected_field"] = "must be rejected"
            content = json.dumps(payload, ensure_ascii=False)
        elif mode == GenerationMode.PROMPT_ONLY and attempt == 1 and review_id == "R11":
            payload["category"] = "feature_request"
            content = json.dumps(payload, ensure_ascii=False)
        else:
            content = json.dumps(payload, ensure_ascii=False)

        prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        completion_tokens = max(1, len(content) // 4)
        return RawLLMResponse(
            content=content,
            usage=UsageMetrics(
                llm_calls=1,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_s=round(time.perf_counter() - started, 6),
            ),
            mode_used=mode.value,
        )


class ScriptedTransport:
    """Transport for deterministic retry and exhaustion demonstrations."""

    def __init__(self, responses: list[str]) -> None:
        if not responses:
            raise ValueError("responses must not be empty")
        self.responses = list(responses)
        self.call_count = 0
        self.prompts: list[str] = []

    def generate(
        self,
        *,
        mode: GenerationMode,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> RawLLMResponse:
        index = min(self.call_count, len(self.responses) - 1)
        content = self.responses[index]
        self.call_count += 1
        self.prompts.append(user_prompt)
        prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        completion_tokens = max(1, len(content) // 4)
        return RawLLMResponse(
            content=content,
            usage=UsageMetrics(
                llm_calls=1,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_s=0.001,
            ),
            mode_used=mode.value,
        )


def _validation_feedback(exc: ValidationError) -> str:
    details: list[str] = []
    for error in exc.errors(include_url=False):
        location = ".".join(str(item) for item in error["loc"]) or "object"
        details.append(f"{location}: {error['msg']} [{error['type']}]")
    return "Исправь ошибки схемы: " + "; ".join(details)


class StructuredGenerator:
    """Validate every response and retry at most twice with explicit feedback."""

    def __init__(self, transport: StructuredTransport, *, max_retries: int = 2) -> None:
        if not 0 <= max_retries <= 2:
            raise ValueError("max_retries must be between 0 and 2")
        self.transport = transport
        self.max_retries = max_retries

    def generate(
        self,
        *,
        review_id: str,
        review_text: str,
        mode: GenerationMode,
    ) -> StructuredGenerationResult:
        base_prompt = f"ИДЕНТИФИКАТОР: {review_id}\nОТЗЫВ:\n{review_text}"
        previous = ""
        feedback_to_send = ""
        attempts: list[StructuredAttempt] = []
        total_usage = UsageMetrics()
        provider_fallback: str | None = None

        for number in range(1, self.max_retries + 2):
            user_prompt = base_prompt
            if feedback_to_send:
                user_prompt += (
                    f"\n\nПРЕДЫДУЩИЙ ОТВЕТ:\n{previous}"
                    f"\n\nОБРАТНАЯ СВЯЗЬ ВАЛИДАТОРА:\n{feedback_to_send}"
                    "\nВерни полностью исправленный JSON-объект."
                )
            raw_content = ""
            mode_used = mode.value
            attempt_usage = UsageMetrics()
            try:
                raw = self.transport.generate(
                    mode=mode,
                    system_prompt=STRUCTURED_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_model=StructuredReview,
                )
                raw_content = raw.content
                mode_used = raw.mode_used
                attempt_usage = raw.usage
                provider_fallback = provider_fallback or raw.fallback_reason
                total_usage = add_usage(total_usage, attempt_usage)
            except TransportError as exc:
                attempt_usage = exc.usage
                total_usage = add_usage(total_usage, attempt_usage)
                feedback_to_send = f"Ошибка провайдера: {exc}"
                attempts.append(
                    StructuredAttempt(
                        attempt=number,
                        requested_mode=mode,
                        mode_used=mode_used,
                        syntax_valid=False,
                        pydantic_valid=False,
                        error_type="transport_error",
                        error_message=str(exc),
                        feedback=feedback_to_send,
                        raw_response="",
                        usage=attempt_usage,
                    )
                )
                if not exc.retryable:
                    break
                continue

            try:
                parsed = json.loads(raw_content)
                if not isinstance(parsed, dict):
                    raise ValueError("top-level JSON value must be an object")
            except (json.JSONDecodeError, ValueError) as exc:
                feedback_to_send = (
                    f"Ответ не является корректным JSON-объектом: {exc}. "
                    "Не используй Markdown и верни ровно один объект."
                )
                attempts.append(
                    StructuredAttempt(
                        attempt=number,
                        requested_mode=mode,
                        mode_used=mode_used,
                        syntax_valid=False,
                        pydantic_valid=False,
                        error_type="json_syntax",
                        error_message=str(exc),
                        feedback=feedback_to_send,
                        raw_response=raw_content[:4000],
                        usage=attempt_usage,
                    )
                )
                previous = raw_content
                continue

            try:
                value = StructuredReview.model_validate(parsed)
            except ValidationError as exc:
                feedback_to_send = _validation_feedback(exc)
                attempts.append(
                    StructuredAttempt(
                        attempt=number,
                        requested_mode=mode,
                        mode_used=mode_used,
                        syntax_valid=True,
                        pydantic_valid=False,
                        error_type="pydantic_validation",
                        error_message=str(exc),
                        feedback=feedback_to_send,
                        raw_response=raw_content[:4000],
                        usage=attempt_usage,
                    )
                )
                previous = raw_content
                continue

            attempts.append(
                StructuredAttempt(
                    attempt=number,
                    requested_mode=mode,
                    mode_used=mode_used,
                    syntax_valid=True,
                    pydantic_valid=True,
                    raw_response=raw_content[:4000],
                    usage=attempt_usage,
                )
            )
            return StructuredGenerationResult(
                requested_mode=mode,
                success=True,
                value=value,
                attempts=attempts,
                usage=total_usage,
                provider_fallback=provider_fallback,
            )

        final_error = attempts[-1].error_message or attempts[-1].error_type
        return StructuredGenerationResult(
            requested_mode=mode,
            success=False,
            value=None,
            attempts=attempts,
            usage=total_usage,
            final_error=final_error,
            provider_fallback=provider_fallback,
        )


def run_integrated_structured_workflow(
    review_id: str,
    review_text: str,
    generator: StructuredGenerator,
    *,
    mode: GenerationMode = GenerationMode.JSON_SCHEMA,
) -> IntegratedWorkflowRun:
    """Execute the downstream component only after successful validation."""

    generation = generator.generate(
        review_id=review_id,
        review_text=review_text,
        mode=mode,
    )
    if not generation.success or generation.value is None:
        return IntegratedWorkflowRun(
            status="error",
            generation=generation,
            downstream_executed=False,
            decision=None,
        )

    value = generation.value
    queue_map = {
        "product_quality": "quality",
        "delivery": "logistics",
        "support": "support",
        "billing": "finance",
        "functionality": "product",
        "packaging": "operations",
        "other": "operations",
    }
    priority = {"low": 25, "medium": 60, "high": 90}[value.urgency]
    if value.requires_human_review:
        priority = min(100, priority + 10)
    decision = DownstreamDecision(
        source_review_id=value.review_id,
        queue=queue_map[value.category],
        priority_score=priority,
        action=value.recommended_action,
    )
    return IntegratedWorkflowRun(
        status="ok",
        generation=generation,
        downstream_executed=True,
        decision=decision,
    )
