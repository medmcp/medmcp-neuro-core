"""Every tool declares its effect for MedMCP's approval card.

The tools are listed through a real MCP client session (in memory), so the test
sees what the core sees: ``_meta["org.medmcp/effect"]`` and the matching
``readOnlyHint`` / ``destructiveHint``. ``server.py`` registers each effect; a
change of one shows up here as a diff.
"""

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import Tool

from medmcp_neuro_core.effects import DEVICE_META_KEY, EFFECT_META_KEY, Device, Effect
from medmcp_neuro_core.server import mcp

EXPECTED: dict[str, Effect] = {
    "skull_strip": "writes_new",
    "warmup": "read_only",
    "register_to_template": "writes_new",
    "coregister": "writes_new",
    "apply_transform": "writes_new",
    "average_repeats": "writes_new",
    "segment_brain": "writes_new",
    "list_brain_segmentation_labels": "read_only",
    "select_mask_of_interest": "writes_new",
    "super_resolve": "writes_new",
    "list_atlases": "read_only",
    "lesion_load_by_atlas": "writes_new",
    "lesion_frequency_map": "writes_new",
    "run_recon_all": "writes_new",
    "recon_all_status": "read_only",
    "freesurfer_stats": "writes_new",
}

# Where each tool works, for MedMCP's batch replay; a tool not named declares none.
DEVICES: dict[str, Device] = {
    "skull_strip": "gpu",
    "register_to_template": "cpu",
    "coregister": "cpu",
    "apply_transform": "cpu",
    "average_repeats": "cpu",
    "segment_brain": "gpu",
    "list_brain_segmentation_labels": "cpu",
    "select_mask_of_interest": "cpu",
    "super_resolve": "gpu",
    "list_atlases": "cpu",
    "lesion_load_by_atlas": "cpu",
    "lesion_frequency_map": "cpu",
    "run_recon_all": "cpu",
    "recon_all_status": "cpu",
    "freesurfer_stats": "cpu",
}

# effect: (readOnlyHint, destructiveHint)
_HINTS: dict[str, tuple[bool, bool]] = {
    "read_only": (True, False),
    "writes_new": (False, False),
    "destructive": (False, True),
}


def _listed_tools() -> dict[str, Tool]:
    """The tools as an MCP client lists them (tools/list over a session)."""

    async def run() -> list[Tool]:
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:  # pyright: ignore[reportPrivateUsage]
            return (await client.list_tools()).tools

    return {tool.name: tool for tool in anyio.run(run)}


def test_every_listed_tool_is_pinned() -> None:
    """A new tool must get its effect decided here, not go without one."""
    assert set(_listed_tools()) == set(EXPECTED)
    assert set(DEVICES) <= set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_tool_declares_its_effect(name: str) -> None:
    """The effect (and device) in ``_meta`` and the two hints that follow from the effect."""
    tool = _listed_tools()[name]
    effect = EXPECTED[name]
    device = DEVICES.get(name)
    assert tool.meta == {EFFECT_META_KEY: effect, **({DEVICE_META_KEY: device} if device else {})}
    assert tool.annotations is not None
    read_only, destructive = _HINTS[effect]
    assert tool.annotations.readOnlyHint is read_only
    assert tool.annotations.destructiveHint is destructive
