"""The workspace, and keeping every path a tool touches inside it.

A stack container gets exactly one bind mount from the core, the workspace
(``-v <ws>:<ws>``), and no environment. A host-native install inherits
``MEDMCP_WORKSPACE`` from the core instead. Either way every input the tools read
and every output they write must lie inside it.
"""

from pathlib import Path

# The workspace is found the same way MedMCP's file convention finds it (one module,
# copied unchanged from medmcp-template); re-exported here for the FreeSurfer tools.
from medmcp_neuro_core._outputs import detect_workspace_mount, workspace_root

__all__ = ["detect_workspace_mount", "resolve_inside", "workspace_root"]


def resolve_inside(path: str | Path, what: str, workspace: Path | None = None) -> Path:
    """Resolve *path* (absolute) and check that it lies inside the workspace.

    Args:
        path: The path as given in the tool call.
        what: What the path is, for the error message (``"t1_path"``).
        workspace: The workspace root; detected when omitted. When no workspace can
            be determined (a host-native development install) nothing is enforced.

    Raises:
        ValueError: the path is relative, or outside the workspace.
    """
    raw = Path(path).expanduser()
    if not raw.is_absolute():
        raise ValueError(f"{what} must be an absolute path, got {str(path)!r}")
    resolved = raw.resolve()
    ws = workspace if workspace is not None else workspace_root()
    if ws is not None and not resolved.is_relative_to(ws):
        raise ValueError(f"{what} {resolved} is outside the workspace {ws}")
    return resolved
