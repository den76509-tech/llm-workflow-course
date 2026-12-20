"""Equivalent direct-Python and MCP transports for the same tool registry."""

from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .tool_models import ToolExecutionResult
from .tools import ReviewToolRegistry, get_default_registry


class DirectToolProvider:
    def __init__(self, registry: ReviewToolRegistry | None = None) -> None:
        self.registry = registry or get_default_registry()

    async def __aenter__(self) -> "DirectToolProvider":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def list_tools(self) -> list[dict[str, Any]]:
        return self.registry.schemas()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolExecutionResult:
        return self.registry.invoke(name, arguments)


class MCPToolProvider:
    """Starts the local MCP server over stdio with a fixed executable and module."""

    def __init__(self) -> None:
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def __aenter__(self) -> "MCPToolProvider":
        project_root = Path(__file__).resolve().parents[2]
        environment = dict(os.environ)
        current_pythonpath = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = str(project_root / "src") + (
            os.pathsep + current_pythonpath if current_pythonpath else ""
        )
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "review_workflow.mcp_server"],
            env=environment,
        )
        self._stack = AsyncExitStack()
        # Jupyter on Windows replaces sys.stderr with an object without fileno().
        # A real file handle keeps MCP subprocess startup portable and quiet.
        errlog = open(os.devnull, "w", encoding="utf-8")
        self._stack.callback(errlog.close)
        read_stream, write_stream = await self._stack.enter_async_context(
            stdio_client(parameters, errlog=errlog)
        )
        self._session = await self._stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self._session.initialize()
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._session = None

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError("MCPToolProvider must be used inside 'async with'.")
        return self._session

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self._require_session().list_tools()
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema,
                },
            }
            for tool in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolExecutionResult:
        response = await self._require_session().call_tool(name, arguments)
        structured = getattr(response, "structuredContent", None) or getattr(
            response, "structured_content", None
        )
        if isinstance(structured, dict):
            return ToolExecutionResult.model_validate(structured)
        for item in response.content:
            text = getattr(item, "text", None)
            if text:
                try:
                    return ToolExecutionResult.model_validate(json.loads(text))
                except (json.JSONDecodeError, ValueError):
                    continue
        return ToolExecutionResult(
            success=False,
            error_code="mcp_protocol_error",
            message="MCP server did not return a valid structured tool result.",
        )
