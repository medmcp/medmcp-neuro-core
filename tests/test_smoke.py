"""Smoke tests — the template must pass CI out of the box."""

import pytest

from medmcp_neuro_core import __version__
from medmcp_neuro_core.server import mcp


def test_version_is_string() -> None:
    """The package exposes a ``__version__`` string."""
    assert isinstance(__version__, str)
    assert __version__


def test_version_comes_from_pyproject() -> None:
    """pyproject.toml is the single source of the version; nothing restates it."""
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert __version__ == tomllib.loads(pyproject.read_text())["project"]["version"]


def test_server_reports_the_stack_version() -> None:
    """The MCP handshake names this stack's version, not the mcp library's."""
    options = mcp._mcp_server.create_initialization_options()  # pyright: ignore[reportPrivateUsage]
    assert options.server_version == __version__


@pytest.mark.asyncio
async def test_server_has_tools() -> None:
    """The MCP server exposes at least one registered tool."""
    tools = await mcp.list_tools()
    assert len(tools) > 0, "No tools registered on the MCP server"
