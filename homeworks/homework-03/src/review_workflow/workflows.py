"""One-shot baseline and combined Routing + Parallel workflow."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .backends import LLMBackend, StageResponse, add_usage
from .models import (
    ActionAnalysis,
    AnalysisPayload,
    PipelineRun,
    ReviewAnalysis,
    RouteDecision,
    SemanticAnalysis,
    UsageMetrics,
)


ONE_SHOT_SYSTEM = """Ты аналитик клиентского опыта. За один проход выполни все операции:
1) определи тональность; 2) выбери одну бизнес-категорию; 3) оцени срочность;
4) выдели аспекты; 5) сформулируй краткое резюме и действие команды.
Возвращай только JSON по переданной схеме. Не добавляй факты, которых нет в отзыве."""

ROUTER_SYSTEM = """Ты маршрутизатор обращений. Выбери одну основную категорию,
которая определяет владельца следующего действия. Если в отзыве несколько тем,
приоритет имеет проблема с наибольшим риском для клиента. Верни только JSON."""

SEMANTIC_SYSTEM = """Ты семантический аналитик отзывов. Независимо оцени
тональность, выдели аспекты и составь краткое фактическое резюме. Учитывай
сарказм, кавычки, смешанную оценку и короткие нестандартные сообщения.
Верни только JSON."""

ACTION_SYSTEM = """Ты операционный аналитик. По отзыву и маршруту оцени
срочность и предложи одно конкретное следующее действие продуктовой или
сервисной команды. Не обещай пользователю то, чего система не может гарантировать.
Верни только JSON."""


def _fallback_payload(review_id: str, warning: str) -> ReviewAnalysis:
    return ReviewAnalysis(
        review_id=review_id,
        sentiment="neutral",
        category="other",
        urgency="medium",
        aspects=["не удалось определить"],
        summary="Автоматический анализ не выполнен.",
        recommended_action="Передать отзыв на ручную проверку.",
        confidence=0.0,
        status="error",
        warnings=[warning],
    )


def _errors(prefix: str, response: StageResponse) -> list[str]:
    if not response.errors:
        return [f"{prefix}: этап не вернул данные"]
    return [f"{prefix}: {item}" for item in response.errors]


def analyze_one_shot(
    review_id: str, review_text: str, backend: LLMBackend
) -> PipelineRun:
    """Baseline: exactly one LLM request produces the complete result."""

    started = time.perf_counter()
    response = backend.complete_json(
        stage="one_shot",
        system_prompt=ONE_SHOT_SYSTEM,
        user_prompt=f"ИДЕНТИФИКАТОР: {review_id}\nОТЗЫВ:\n{review_text}",
        response_model=AnalysisPayload,
    )
    wall = time.perf_counter() - started
    metrics = response.usage.model_copy(update={"latency_s": round(wall, 6)})
    if response.value is None:
        warning = "; ".join(_errors("one_shot", response))
        analysis = _fallback_payload(review_id, warning)
    else:
        payload = AnalysisPayload.model_validate(response.value.model_dump())
        analysis = ReviewAnalysis(
            review_id=review_id,
            **payload.model_dump(),
            status="ok",
            warnings=response.errors,
        )
    return PipelineRun(
        architecture="one_shot", analysis=analysis, metrics=metrics
    )


def analyze_workflow(
    review_id: str, review_text: str, backend: LLMBackend
) -> PipelineRun:
    """Combined workflow: Routing -> two Parallel analyses -> aggregation."""

    started = time.perf_counter()
    warnings: list[str] = []

    route_response = backend.complete_json(
        stage="route",
        system_prompt=ROUTER_SYSTEM,
        user_prompt=f"ОТЗЫВ:\n{review_text}",
        response_model=RouteDecision,
    )
    if route_response.value is None:
        warnings.extend(_errors("route", route_response))
        route = RouteDecision(
            category="other",
            focus=["общий анализ"],
            rationale="Резервный маршрут после ошибки классификации.",
        )
    else:
        route = RouteDecision.model_validate(route_response.value.model_dump())
        warnings.extend(route_response.errors)

    context = (
        f"МАРШРУТ: {route.category}\n"
        f"ФОКУС: {', '.join(route.focus)}\n"
        f"ОТЗЫВ:\n{review_text}"
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        semantic_future = executor.submit(
            backend.complete_json,
            stage="semantic",
            system_prompt=SEMANTIC_SYSTEM,
            user_prompt=context,
            response_model=SemanticAnalysis,
        )
        action_future = executor.submit(
            backend.complete_json,
            stage="action",
            system_prompt=ACTION_SYSTEM,
            user_prompt=context,
            response_model=ActionAnalysis,
        )
        semantic_response = semantic_future.result()
        action_response = action_future.result()

    if semantic_response.value is None:
        warnings.extend(_errors("semantic", semantic_response))
        semantic = SemanticAnalysis(
            sentiment="neutral",
            aspects=route.focus,
            summary="Семантический этап недоступен; использован маршрут.",
            confidence=0.0,
        )
    else:
        semantic = SemanticAnalysis.model_validate(semantic_response.value.model_dump())
        warnings.extend(semantic_response.errors)

    if action_response.value is None:
        warnings.extend(_errors("action", action_response))
        action = ActionAnalysis(
            urgency="medium",
            recommended_action="Передать отзыв на ручную проверку.",
            confidence=0.0,
        )
    else:
        action = ActionAnalysis.model_validate(action_response.value.model_dump())
        warnings.extend(action_response.errors)

    failed_stages = sum(
        response.value is None
        for response in (route_response, semantic_response, action_response)
    )
    status = "ok" if failed_stages == 0 else ("error" if failed_stages == 3 else "partial")
    confidence_values = [semantic.confidence, action.confidence]
    if route_response.value is None:
        confidence_values.append(0.0)
    confidence = round(sum(confidence_values) / len(confidence_values), 3)
    analysis = ReviewAnalysis(
        review_id=review_id,
        sentiment=semantic.sentiment,
        category=route.category,
        urgency=action.urgency,
        aspects=semantic.aspects,
        summary=semantic.summary,
        recommended_action=action.recommended_action,
        confidence=confidence,
        status=status,
        warnings=warnings,
    )
    usage = add_usage(
        route_response.usage,
        semantic_response.usage,
        action_response.usage,
    )
    wall = time.perf_counter() - started
    metrics = usage.model_copy(update={"latency_s": round(wall, 6)})
    return PipelineRun(
        architecture="workflow", analysis=analysis, metrics=metrics
    )
