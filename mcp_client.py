"""Access to the external tools, exposed by three MCP servers.

Each server is loaded on first use and on its own, so a broken one
does not stop the others from working.
"""

import asyncio
import os
import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient

import config

WEATHER_SERVER_PATH = Path(__file__).resolve().parent / "custom_weather_mcp_server.py"


def _server_env(name: str, value: str | None) -> dict[str, str]:
    """Copy the whole environment (Windows needs it) and add one API key."""
    return {**os.environ, name: value or ""}


client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={config.TAVILY_API_KEY}",
        },
        "aviationstack": {
            "transport": "stdio",
            "command": "uvx",
            "args": ["aviationstack-mcp"],
            "env": _server_env("AVIATION_STACK_API_KEY", config.AVIATIONSTACK_API_KEY),
        },
        "weather": {
            "transport": "stdio",
            # The same Python environment that runs the application.
            "command": sys.executable,
            "args": [str(WEATHER_SERVER_PATH)],
            "env": _server_env("OPENWEATHER_API_KEY", config.OPENWEATHER_API_KEY),
        },
    }
)

# Tools already loaded, grouped by server: {server: {tool name: tool}}
_tools: dict[str, dict] = {}
_locks = {server: asyncio.Lock() for server in ("tavily", "aviationstack", "weather")}


async def _call_tool(server: str, tool_name: str, args: dict):
    """Run one tool, loading its server's tools the first time."""
    async with _locks[server]:
        if tool_name not in _tools.get(server, {}):
            loaded = await client.get_tools(server_name=server)
            _tools[server] = {tool.name: tool for tool in loaded}

    tool = _tools[server].get(tool_name)

    if tool is None:
        available = ", ".join(sorted(_tools[server])) or "none"
        raise ValueError(
            f"Tool '{tool_name}' was not found in the {server} MCP server. "
            f"Available tools: {available}"
        )

    return await tool.ainvoke(args)


async def tavily_mcp_search(query: str):
    return await _call_tool("tavily", "tavily_search", {"query": query})


async def aviation_mcp_call(tool_name: str, tool_args: dict | None = None):
    return await _call_tool("aviationstack", tool_name, tool_args or {})


async def weather_mcp_search(city: str):
    return await _call_tool("weather", "get_current_weather", {"city": city})


async def forecast_mcp_search(city: str):
    return await _call_tool("weather", "get_forecast", {"city": city})
