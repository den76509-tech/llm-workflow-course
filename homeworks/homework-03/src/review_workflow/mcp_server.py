"""MCP stdio server exposing the read-only review tools."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from .tool_models import Category, Sentiment
from .tools import get_default_registry


mcp = FastMCP("review-analysis-tools")
registry = get_default_registry()


def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return registry.invoke(name, arguments).model_dump(mode="json")


@mcp.tool()
def search_policies(query: str, category: Category | None = None, limit: int = 3) -> dict[str, Any]:
    """Find customer-service policies by text and optional category."""
    return _call(
        "search_policies", {"query": query, "category": category, "limit": limit}
    )


@mcp.tool()
def get_customer_history(customer_id: str, limit: int = 5) -> dict[str, Any]:
    """Return recent synthetic review history for an exact customer id."""
    return _call("get_customer_history", {"customer_id": customer_id, "limit": limit})


@mcp.tool()
def calculate_review_statistics(
    category: Category | None = None, sentiment: Sentiment | None = None
) -> dict[str, Any]:
    """Calculate aggregate statistics over synthetic review history."""
    return _call(
        "calculate_review_statistics",
        {"category": category, "sentiment": sentiment},
    )


@mcp.tool()
def validate_recommended_action(category: Category, action: str) -> dict[str, Any]:
    """Check a proposed support action against policy restrictions."""
    return _call("validate_recommended_action", {"category": category, "action": action})


if __name__ == "__main__":
    mcp.run(transport="stdio")
