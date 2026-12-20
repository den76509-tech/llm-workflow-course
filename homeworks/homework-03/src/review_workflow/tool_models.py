"""Typed contracts for Homework 3 tools and the tool-calling loop."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Category = Literal[
    "billing",
    "delivery",
    "support",
    "product_quality",
    "functionality",
    "packaging",
    "other",
]
Sentiment = Literal["positive", "neutral", "negative", "mixed"]


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchPoliciesArgs(StrictArgs):
    query: str = Field(min_length=3, max_length=120)
    category: Category | None = None
    limit: int = Field(default=3, ge=1, le=5)

    @field_validator("query")
    @classmethod
    def reject_path_or_url(cls, value: str) -> str:
        lowered = value.lower()
        forbidden = ("..", "/", "\\", "file:", "http://", "https://")
        if any(token in lowered for token in forbidden):
            raise ValueError("query must be plain search text, not a path or URL")
        return value.strip()


class CustomerHistoryArgs(StrictArgs):
    customer_id: str = Field(pattern=r"^C\d{3}$")
    limit: int = Field(default=5, ge=1, le=10)


class ReviewStatisticsArgs(StrictArgs):
    category: Category | None = None
    sentiment: Sentiment | None = None


class ValidateActionArgs(StrictArgs):
    category: Category
    action: str = Field(min_length=10, max_length=400)


class ToolExecutionResult(BaseModel):
    success: bool
    data: Any | None = None
    error_code: str | None = None
    message: str | None = None


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class ModelResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


class ToolCallRecord(BaseModel):
    round: int
    name: str
    arguments: dict[str, Any]
    success: bool
    latency_s: float
    error_code: str | None = None


class ToolLoopResult(BaseModel):
    final_answer: str
    success: bool
    tool_calls: list[ToolCallRecord]
    llm_calls: int
    total_tokens: int
    latency_s: float
    errors: list[str] = Field(default_factory=list)


class ToolTestCase(BaseModel):
    id: str
    query: str
    expected_tools: list[str]
