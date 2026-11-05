"""`ken mcp`: MCP stdio server exposing read-only retrieval tools (ken_search, ken_find_symbol, ken_status).

stdout belongs to the protocol. The SDK's stdio transport diverts fd 1 to stderr while serving, ken's
console is stderr in MCP mode (`log.configure(stdout_safe=True)`), and nothing here prints.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from ken import __version__
from ken.errors import KenError
from ken.log import get_logger
from ken.mcp import descriptions as d
from ken.mcp.service import MAX_FILTER_CHARS, MAX_K, MAX_QUERY_CHARS, KenService, ToolOutput

SERVER_NAME = "ken"
SymbolType = Literal["function", "method", "class", "module", "doc"]
DefinitionType = Literal["function", "method", "class", "module"]
_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_log = get_logger("mcp.server")


def build_server(service: KenService) -> MCPServer:
    server = MCPServer(SERVER_NAME, version=__version__, instructions=d.SERVER_INSTRUCTIONS)

    @server.tool(name="ken_search", description=d.SEARCH, annotations=_READ_ONLY, structured_output=False)
    def ken_search(
        query: Annotated[str, Field(description=d.SEARCH_QUERY, max_length=MAX_QUERY_CHARS)],
        k: Annotated[int, Field(description=d.SEARCH_K, ge=1, le=MAX_K)] = 5,
        lang: Annotated[str | None, Field(description=d.SEARCH_LANG, max_length=MAX_FILTER_CHARS)] = None,
        path_glob: Annotated[str | None, Field(description=d.SEARCH_PATH, max_length=MAX_FILTER_CHARS)] = None,
        symbol_type: Annotated[SymbolType | None, Field(description=d.SEARCH_TYPE)] = None,
    ) -> CallToolResult:
        return _call(lambda: service.search(query, k, lang, path_glob, symbol_type))

    @server.tool(name="ken_find_symbol", description=d.FIND_SYMBOL, annotations=_READ_ONLY, structured_output=False)
    def ken_find_symbol(
        name: Annotated[str, Field(description=d.FIND_SYMBOL_NAME, max_length=MAX_QUERY_CHARS)],
        symbol_type: Annotated[DefinitionType | None, Field(description=d.FIND_SYMBOL_TYPE)] = None,
    ) -> CallToolResult:
        return _call(lambda: service.find_symbol(name, symbol_type))

    @server.tool(name="ken_status", description=d.STATUS, annotations=_READ_ONLY, structured_output=False)
    def ken_status() -> CallToolResult:
        return _call(service.status)

    return server


def _call(fn: Callable[[], ToolOutput]) -> CallToolResult:
    """Run a tool; expected failures become readable tool errors the agent can act on."""
    try:
        out = fn()
    except KenError as exc:
        raise ToolError(f"{exc.message} Fix: {exc.fix}" if exc.fix else exc.message) from exc
    except Exception as exc:  # never crash the server; details go to .ken/debug.log (--debug)
        _log.exception("tool failed")
        raise ToolError(f"ken internal error ({type(exc).__name__}). Retry; if it persists run `ken status`.") from exc
    return CallToolResult(content=[TextContent(type="text", text=out.text)], structured_content=out.data)


def serve(service: KenService) -> None:
    """Block serving MCP over stdio until the client disconnects."""
    try:
        build_server(service).run("stdio")
    finally:
        service.close()
