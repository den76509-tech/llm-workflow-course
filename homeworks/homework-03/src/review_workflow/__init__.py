"""LLM workflow for structured analysis of customer reviews."""

from .backends import FaultInjectingBackend, MockBackend, OpenRouterBackend
from .evaluation import evaluate_architectures, load_test_cases, run_failure_demo
from .models import GenerationMode, StructuredReview
from .structured_evaluation import (
    compare_generation_modes,
    load_invalid_responses,
    run_retry_demonstrations,
    validate_invalid_responses,
    write_experiment_artifacts,
)
from .structured_outputs import (
    MockStructuredTransport,
    OpenRouterStructuredTransport,
    ScriptedTransport,
    StructuredGenerator,
    run_integrated_structured_workflow,
)
from .workflows import analyze_one_shot, analyze_workflow
from .tool_calling import OpenRouterToolModel, RuleBasedToolModel, run_tool_loop
from .tool_providers import DirectToolProvider, MCPToolProvider
from .tools import ReviewToolRegistry, get_default_registry

__all__ = [
    "FaultInjectingBackend",
    "GenerationMode",
    "MockBackend",
    "MockStructuredTransport",
    "OpenRouterBackend",
    "OpenRouterStructuredTransport",
    "ScriptedTransport",
    "StructuredGenerator",
    "StructuredReview",
    "analyze_one_shot",
    "analyze_workflow",
    "compare_generation_modes",
    "evaluate_architectures",
    "load_invalid_responses",
    "load_test_cases",
    "run_integrated_structured_workflow",
    "run_failure_demo",
    "run_retry_demonstrations",
    "validate_invalid_responses",
    "write_experiment_artifacts",
    "DirectToolProvider",
    "MCPToolProvider",
    "OpenRouterToolModel",
    "ReviewToolRegistry",
    "RuleBasedToolModel",
    "get_default_registry",
    "run_tool_loop",
]
