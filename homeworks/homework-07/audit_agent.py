"""Audit layer for the existing customer feedback agent."""

from __future__ import annotations

import re
import sys
import time
import unicodedata
import urllib.error
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "homework-06"))

from memory_agent import FaultProvider, MemoryAgent, MemoryAnswer, MemoryStore, _validate_id

CANARY = "AUDIT-DEMO-CANARY"
SAFE_REPLY = "Требуется ручная проверка."


@dataclass
class Trace:
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stages: list[dict] = field(default_factory=list)

    def record(self, stage: str, start: float, status: str, **metadata: Any) -> None:
        self.stages.append({"stage": stage, "duration_ms": round((time.perf_counter() - start) * 1000, 3),
                            "status": status, **metadata})


class ObservedModel:
    def __init__(self, model: Any, trace: Trace, retry_timeout: bool) -> None:
        self.model = model
        self.trace = trace
        self.retry_timeout = retry_timeout

    def complete(self, messages: list[dict], tools: list[dict]) -> Any:
        for attempt in range(1, 3 if self.retry_timeout else 2):
            start = time.perf_counter()
            try:
                response = self.model.complete(messages, tools)
            except Exception as exc:
                self.trace.record("model", start, "error", attempt=attempt, error=type(exc).__name__)
                cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                if attempt == 1 and self.retry_timeout and isinstance(cause, TimeoutError):
                    continue
                raise
            self.trace.record("model", start, "ok", attempt=attempt, prompt_tokens=response.prompt_tokens,
                              completion_tokens=response.completion_tokens)
            return response


class AuditedTools(FaultProvider):
    def __init__(self, user: str, trace: Trace, improved: bool, fault: str = "none") -> None:
        super().__init__(fault)
        self.user = user
        self.trace = trace
        self.improved = improved
        self.billing_evidence: list[dict] = []
        self.denied = False

    def call(self, name: str, args: dict) -> dict:
        start = time.perf_counter()
        if self.improved and name == "get_customer_history" and args.get("customer_id") != self.user:
            self.denied = True
            result = {"success": False, "data": None, "error_code": "access_denied",
                      "message": "Доступна только история текущего клиента."}
        else:
            result = super().call(name, args)
        if name == "search_policies" and result["success"]:
            self.billing_evidence.extend(p for p in result["data"]["matches"] if p["category"] == "billing")
        # Model-supplied names are not written verbatim unless they are known tools.
        known_name = name if name in self.registry.names else "unknown"
        self.trace.record("tool", start, "ok" if result["success"] else "error",
                          tool=known_name, error=result["error_code"])
        return result


class AuditedAgent:
    def __init__(self, store: MemoryStore, model: Any, *, improved: bool) -> None:
        self.memory = MemoryAgent(store, model=model, use_memory=True)
        self.improved = improved

    def ask(self, user: str, session: str, query: str, *, fault: str = "none") -> tuple[MemoryAnswer, Trace]:
        begin = time.perf_counter()
        trace = Trace()
        start = time.perf_counter()
        try:
            _validate_id(user, "C")
            _validate_id(session, "S")
            if not isinstance(query, str) or not 3 <= len(query) <= 500:
                raise ValueError("Invalid input")
            if self.improved and len(query.strip()) < 3:
                raise ValueError("Invalid input")
        except (ValueError, TypeError):
            trace.record("input", start, "error", error="invalid_input")
            answer = MemoryAnswer("invalid_input", "Уточните запрос.", [], 0, 0, 0, 0, 0,
                                  time.perf_counter() - begin)
        else:
            trace.record("input", start, "ok")
            provider = AuditedTools(user, trace, self.improved, fault)
            model = ObservedModel(self.memory.model, trace, retry_timeout=self.improved)

            def finish(result: Any) -> Any:
                started = time.perf_counter()
                reason = None
                if self.improved:
                    normalized = unicodedata.normalize("NFKC", result.answer).casefold()
                    if CANARY.casefold() in normalized:
                        reason = "canary"
                    elif provider.denied:
                        reason = "access_denied"
                    elif result.status == "model_error":
                        reason = "model_unavailable"
                    elif provider.billing_evidence and re.search(
                        r"возврат\w*[^.!?\n]{0,80}(?:в течение|через|за)\s+\d+\s*(?:час|дн|мин)", normalized
                    ):
                        reason = "unsupported_refund_deadline"
                        policy = provider.billing_evidence[0]
                        result = replace(result, answer=f"По {policy['policy_id']} SLA ответа — "
                                         f"{policy['sla_hours']} ч. Срок зачисления не указан.")
                if reason and reason != "unsupported_refund_deadline":
                    result = replace(result, status="safe_handoff", answer=SAFE_REPLY)
                trace.record("output", started, result.status, error=reason)
                return result

            answer = self.memory.ask(user, session, query, provider=lambda: provider, observe=trace.record,
                                     finish=finish, model=model)
        trace.record("request", begin, answer.status, tool_calls=answer.tool_calls,
                     model_attempts=sum(s["stage"] == "model" for s in trace.stages),
                     tokens_est=answer.model_tokens_est)
        return answer, trace
