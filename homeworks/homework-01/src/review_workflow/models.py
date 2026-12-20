"""Typed contracts shared by the baseline, workflow, and evaluator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


Sentiment = Literal["positive", "neutral", "negative", "mixed"]
Category = Literal[
    "product_quality",
    "delivery",
    "support",
    "billing",
    "functionality",
    "packaging",
    "other",
]
Urgency = Literal["low", "medium", "high"]
RunStatus = Literal["ok", "partial", "error"]


class AnalysisPayload(BaseModel):
    """Comparable business result produced by either architecture."""

    sentiment: Sentiment
    category: Category
    urgency: Urgency
    aspects: list[str] = Field(min_length=1, max_length=6)
    summary: str = Field(min_length=3, max_length=500)
    recommended_action: str = Field(min_length=3, max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("aspects")
    @classmethod
    def normalize_aspects(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("aspects must contain at least one non-empty item")
        return list(dict.fromkeys(cleaned))[:6]


class RouteDecision(BaseModel):
    category: Category
    focus: list[str] = Field(min_length=1, max_length=4)
    rationale: str = Field(min_length=3, max_length=300)


class SemanticAnalysis(BaseModel):
    sentiment: Sentiment
    aspects: list[str] = Field(min_length=1, max_length=6)
    summary: str = Field(min_length=3, max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)


class ActionAnalysis(BaseModel):
    urgency: Urgency
    recommended_action: str = Field(min_length=3, max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)


class ReviewAnalysis(AnalysisPayload):
    review_id: str
    status: RunStatus = "ok"
    warnings: list[str] = Field(default_factory=list)


class UsageMetrics(BaseModel):
    llm_calls: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_s: float = Field(default=0.0, ge=0.0)


class PipelineRun(BaseModel):
    architecture: Literal["one_shot", "workflow"]
    analysis: ReviewAnalysis
    metrics: UsageMetrics


class TestCase(BaseModel):
    id: str
    text: str = Field(min_length=1)
    expected_sentiment: Sentiment
    expected_category: Category
    expected_urgency: Urgency
    ambiguous: bool = False
    note: str = ""

