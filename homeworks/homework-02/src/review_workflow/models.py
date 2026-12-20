"""Typed contracts shared by the baseline, workflow, and evaluator."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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


class GenerationMode(str, Enum):
    """Two Structured Outputs modes compared in homework 2."""

    PROMPT_ONLY = "prompt_only"
    JSON_SCHEMA = "json_schema"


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


class StructuredReview(BaseModel):
    """Strict contract for the validated review-analysis stage.

    JSON Schema describes the types, enums, required fields and Field bounds.
    The cross-field business rules in ``validate_risk_flags`` are Python-only
    checks and therefore still run after every provider response.
    """

    model_config = ConfigDict(extra="forbid")

    review_id: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-zА-Яа-я0-9_-]+$")
    sentiment: Sentiment
    category: Category
    urgency: Urgency
    aspects: list[str] = Field(min_length=1, max_length=6)
    summary: str = Field(min_length=10, max_length=300)
    customer_request: str | None = Field(max_length=240)
    recommended_action: str = Field(min_length=10, max_length=400)
    confidence: float = Field(ge=0.0, le=1.0)
    requires_human_review: bool

    @field_validator("aspects")
    @classmethod
    def normalize_structured_aspects(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("aspects must contain at least one non-empty item")
        if any(len(item) > 80 for item in cleaned):
            raise ValueError("each aspect must be at most 80 characters")
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def validate_risk_flags(self) -> "StructuredReview":
        if self.urgency == "high" and not self.requires_human_review:
            raise ValueError("high urgency requires human review")
        if self.confidence < 0.60 and not self.requires_human_review:
            raise ValueError("confidence below 0.60 requires human review")
        return self


class StructuredAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(ge=1, le=3)
    requested_mode: GenerationMode
    mode_used: Literal["prompt_only", "json_schema", "json_object"]
    syntax_valid: bool
    pydantic_valid: bool
    error_type: str | None = None
    error_message: str | None = None
    feedback: str | None = None
    raw_response: str
    usage: UsageMetrics


class StructuredGenerationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requested_mode: GenerationMode
    success: bool
    value: StructuredReview | None
    attempts: list[StructuredAttempt] = Field(min_length=1, max_length=3)
    usage: UsageMetrics
    final_error: str | None = None
    provider_fallback: str | None = None

    @property
    def retry_count(self) -> int:
        return max(0, len(self.attempts) - 1)


class DownstreamDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_review_id: str
    queue: Literal[
        "quality", "logistics", "support", "finance", "product", "operations"
    ]
    priority_score: int = Field(ge=0, le=100)
    action: str = Field(min_length=10, max_length=400)


class IntegratedWorkflowRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "error"]
    generation: StructuredGenerationResult
    downstream_executed: bool
    decision: DownstreamDecision | None = None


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
