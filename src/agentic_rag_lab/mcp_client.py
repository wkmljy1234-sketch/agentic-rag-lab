from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters

from .config import PROJECT_ROOT


class MCPToolClient:
    """Persistent stdio MCP client used by the agents in one evaluation run."""

    def __init__(self, index_dir: Path, mode: str, top_k: int = 4) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PROJECT_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        self.parameters = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "agentic_rag_lab.mcp_server",
                "--index-dir",
                str(index_dir),
                "--mode",
                mode,
                "--top-k",
                str(top_k),
            ],
            env=env,
            cwd=str(PROJECT_ROOT),
        )
        self._client: Client | None = None
        self.tool_definitions: list[dict[str, Any]] = []

    async def __aenter__(self) -> "MCPToolClient":
        self._client = Client(self.parameters, raise_exceptions=False, read_timeout_seconds=180)
        await self._client.__aenter__()
        listed = await self._client.list_tools()
        self.tool_definitions = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
            for tool in listed.tools
        ]
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._client is not None:
            await self._client.__aexit__(exc_type, exc, traceback)
            self._client = None

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], float]:
        if self._client is None:
            raise RuntimeError("MCP client is not connected")
        started = time.perf_counter()
        result = await self._client.call_tool(name, arguments)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if result.is_error:
            raise RuntimeError(f"MCP tool {name} failed: {result.content}")
        if isinstance(result.structured_content, dict):
            return result.structured_content, elapsed_ms
        for block in result.content:
            text = getattr(block, "text", None)
            if text is not None:
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        return parsed, elapsed_ms
                except json.JSONDecodeError:
                    return {"text": text}, elapsed_ms
        return {}, elapsed_ms
