"""``licence_status``: whether the user's FreeSurfer licence file is usable, without reading it out.

The same check the FreeSurfer tools make before they start (see
:mod:`medmcp_neuro_core.tools.freesurfer._license`): the file exists, can be read and
has a licence's structure. Nothing of its content is returned, logged or kept.
"""

from typing import Any

from medmcp_neuro_core.tools.freesurfer._license import (
    DEFAULT_RELATIVE,
    LicenseError,
    LicenseMissingError,
    find_license,
)
from medmcp_neuro_core.tools.freesurfer._workspace import workspace_root

NEEDS_LICENCE = [
    "run_samseg_long",
    "segment_brain_batch(method='samseg_long')",
    "run_recon_all",
    "segment_brain(surfaces=True)",
]
NO_LICENCE = ["segment_brain", "segment_brain_batch(method='fastsurfer' or 'samseg')", "run_samseg"]


def licence_status(license_path: str | None = None) -> dict[str, Any]:
    """Check the user's FreeSurfer licence file: found, missing or invalid. Starts nothing.

    Call this before planning work that needs the licence (run_samseg_long,
    segment_brain_batch with method='samseg_long', run_recon_all,
    segment_brain(surfaces=True)) instead of assuming it is missing or present. It
    looks at ``<workspace>/.medmcp-workspace/licenses/freesurfer.txt`` unless ``license_path``
    is given, and checks that the file exists, can be read and has a licence's
    structure (an email address, a number, a key). Nothing of the file's content is
    returned. Never copy, move, chmod, open or print the licence file yourself.

    Args:
        license_path: A licence file inside the workspace, if not at the default place.

    Returns:
        ``status`` (``found`` / ``missing`` / ``invalid``), ``path`` (the file checked),
        ``default_path``, ``message`` (what is wrong and what the user should do),
        ``needs_licence`` and ``no_licence_needed`` (which tools need it).
    """
    ws = workspace_root()
    default = str(ws / DEFAULT_RELATIVE) if ws is not None else None
    checked = license_path.strip() if license_path and license_path.strip() else default
    try:
        path = find_license(license_path)
    except LicenseError as exc:
        status = "missing" if isinstance(exc, LicenseMissingError) else "invalid"
        message = str(exc)
    else:
        status, message, checked = "found", "A usable FreeSurfer licence file is there.", str(path)
    return {
        "status": status,
        "path": checked,
        "default_path": default,
        "message": message,
        "needs_licence": NEEDS_LICENCE,
        "no_licence_needed": NO_LICENCE,
        "_render": (
            "DISPLAY RULES:\n"
            "Say in one line whether the FreeSurfer licence was found, is missing or is "
            "invalid, and the path checked. If missing or invalid, give message in plain "
            "words (how to get and place the file). Never ask for the licence's contents; "
            "never copy, move, chmod, open or print the file.\n"
            "NEXT ACTION: If found, go on with the planned tool that needs it. If missing "
            "or invalid, offer what works without it (no_licence_needed) and wait for the "
            "user to place the file; then check again."
        ),
    }
