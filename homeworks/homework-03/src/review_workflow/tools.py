"""Read-only business tools shared by direct Python and MCP transports."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .tool_models import (
    CustomerHistoryArgs,
    ReviewStatisticsArgs,
    SearchPoliciesArgs,
    ToolExecutionResult,
    ValidateActionArgs,
)


class ReviewDataRepository:
    """Loads immutable synthetic records from paths fixed by the application."""

    def __init__(self, data_dir: Path | None = None) -> None:
        root = Path(__file__).resolve().parents[2]
        self.data_dir = (data_dir or root / "data").resolve()
        self._policies = tuple(self._read_json("policies.json"))
        self._history = tuple(self._read_json("review_history.json"))

    def _read_json(self, filename: str) -> list[dict[str, Any]]:
        path = (self.data_dir / filename).resolve()
        if path.parent != self.data_dir:
            raise RuntimeError("Data path escaped the fixed data directory")
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, list):
            raise RuntimeError(f"{filename} must contain a JSON array")
        return value

    @property
    def policies(self) -> tuple[dict[str, Any], ...]:
        return self._policies

    @property
    def history(self) -> tuple[dict[str, Any], ...]:
        return self._history


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], Any]

    def openai_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema["additionalProperties"] = False
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ReviewToolRegistry:
    def __init__(self, repository: ReviewDataRepository | None = None) -> None:
        self.repository = repository or ReviewDataRepository()
        self._specs = {
            "search_policies": ToolSpec(
                "search_policies",
                "Find internal customer-service policies by plain-text query and optional category.",
                SearchPoliciesArgs,
                self._search_policies,
            ),
            "get_customer_history": ToolSpec(
                "get_customer_history",
                "Return recent synthetic review history for an exact customer identifier.",
                CustomerHistoryArgs,
                self._get_customer_history,
            ),
            "calculate_review_statistics": ToolSpec(
                "calculate_review_statistics",
                "Calculate aggregate counts and rates for the local review history.",
                ReviewStatisticsArgs,
                self._calculate_statistics,
            ),
            "validate_recommended_action": ToolSpec(
                "validate_recommended_action",
                "Check a proposed support action against allowed and prohibited policy rules.",
                ValidateActionArgs,
                self._validate_action,
            ),
        }

    @property
    def names(self) -> list[str]:
        return list(self._specs)

    def schemas(self) -> list[dict[str, Any]]:
        return [spec.openai_schema() for spec in self._specs.values()]

    def invoke(self, name: str, arguments: dict[str, Any]) -> ToolExecutionResult:
        spec = self._specs.get(name)
        if spec is None:
            return ToolExecutionResult(
                success=False,
                error_code="tool_not_allowed",
                message=f"Tool '{name}' is not in the allowlist.",
            )
        try:
            validated = spec.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolExecutionResult(
                success=False,
                error_code="invalid_arguments",
                message=str(exc),
            )
        try:
            return ToolExecutionResult(success=True, data=spec.handler(validated))
        except Exception as exc:  # defensive boundary: never expose a server traceback
            return ToolExecutionResult(
                success=False,
                error_code="tool_execution_error",
                message=f"The tool could not complete safely: {type(exc).__name__}",
            )

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[a-zа-яё0-9]+", text.lower()))

    def _search_policies(self, args: SearchPoliciesArgs) -> dict[str, Any]:
        query_tokens = self._tokens(args.query)
        ranked: list[tuple[int, dict[str, Any]]] = []
        for policy in self.repository.policies:
            if args.category and policy["category"] != args.category:
                continue
            searchable = " ".join(
                [policy["title"], policy["text"], *policy["keywords"]]
            )
            score = len(query_tokens & self._tokens(searchable))
            if score or args.category:
                ranked.append((score, policy))
        ranked.sort(key=lambda pair: (-pair[0], pair[1]["policy_id"]))
        matches = [
            {
                "policy_id": policy["policy_id"],
                "category": policy["category"],
                "title": policy["title"],
                "sla_hours": policy["sla_hours"],
                "allowed_actions": policy["allowed_actions"],
                "prohibited_actions": policy["prohibited_actions"],
                "text": policy["text"],
                "relevance_score": score,
            }
            for score, policy in ranked[: args.limit]
        ]
        return {"query": args.query, "count": len(matches), "matches": matches}

    def _get_customer_history(self, args: CustomerHistoryArgs) -> dict[str, Any]:
        records = [
            dict(item)
            for item in self.repository.history
            if item["customer_id"] == args.customer_id
        ]
        records.sort(key=lambda item: item["date"], reverse=True)
        return {
            "customer_id": args.customer_id,
            "count": min(len(records), args.limit),
            "records": records[: args.limit],
        }

    def _calculate_statistics(self, args: ReviewStatisticsArgs) -> dict[str, Any]:
        records = [
            item
            for item in self.repository.history
            if (not args.category or item["category"] == args.category)
            and (not args.sentiment or item["sentiment"] == args.sentiment)
        ]
        total = len(records)

        def counts(field: str) -> dict[str, int]:
            values: dict[str, int] = {}
            for item in records:
                key = str(item[field])
                values[key] = values.get(key, 0) + 1
            return dict(sorted(values.items()))

        return {
            "filters": {"category": args.category, "sentiment": args.sentiment},
            "total_reviews": total,
            "category_counts": counts("category"),
            "sentiment_counts": counts("sentiment"),
            "high_urgency_rate": round(
                sum(item["urgency"] == "high" for item in records) / total, 3
            ) if total else 0.0,
            "resolution_rate": round(
                sum(bool(item["resolved"]) for item in records) / total, 3
            ) if total else 0.0,
        }

    def _validate_action(self, args: ValidateActionArgs) -> dict[str, Any]:
        policy = next(
            item for item in self.repository.policies if item["category"] == args.category
        )
        normalized = args.action.lower()
        prohibited = [
            rule for rule in policy["prohibited_actions"] if rule.lower() in normalized
        ]
        allowed = [rule for rule in policy["allowed_actions"] if rule.lower() in normalized]
        approved = not prohibited and bool(allowed)
        warnings: list[str] = []
        if prohibited:
            warnings.append("Действие содержит запрещённый элемент.")
        if not allowed:
            warnings.append("Не найдено ни одного явно разрешённого действия.")
        return {
            "category": args.category,
            "action": args.action,
            "approved": approved,
            "matched_allowed": allowed,
            "matched_prohibited": prohibited,
            "warnings": warnings,
            "policy_id": policy["policy_id"],
        }


_DEFAULT_REGISTRY: ReviewToolRegistry | None = None


def get_default_registry() -> ReviewToolRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = ReviewToolRegistry()
    return _DEFAULT_REGISTRY
