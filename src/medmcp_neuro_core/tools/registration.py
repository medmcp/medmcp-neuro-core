"""Image registration tools using ANTsPy."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal, TypedDict

from medmcp_neuro_core import _outputs
from medmcp_neuro_core.tools._neuro import nii_stem, require_image, sidecar
from medmcp_neuro_core.tools._template import TemplateName, get_mni152_1mm

#: The ``desc-`` of everything ANTs registers or resamples (MedMCP's file convention).
DESC = "ants"

_TIMEOUT_FAST = 3600  # rigid / similarity / affine / synquick (≤1 h)
_TIMEOUT_SYN = 7200  # full SyN                               (≤2 h)
_TRANSFORM_MAP: dict[str, str] = {
    "rigid": "Rigid",
    "similarity": "Similarity",
    "affine": "Affine",
    # ANTsPy has no "SyNQuick"; its quick SyN is antsRegistrationSyNQuick[s] (ANTs' script
    # of that name, rigid+affine+SyN with reduced iterations).
    "synquick": "antsRegistrationSyNQuick[s]",
    "syn": "SyN",
}
TransformType = Literal["rigid", "similarity", "affine", "synquick", "syn"]


# ── TypedDicts ─────────────────────────────────────────────────────────────────


class RegisterToTemplateResult(TypedDict):
    """Successful template-space normalization result."""

    registered_path: str
    transform_prefix: str
    forward_transforms: list[str]
    transform_paths: list[str]
    sidecar_paths: list[str]
    inverse_transforms: list[str]
    inverse_invert_flags: list[bool]
    template_path: str
    transform_type: str
    _render: str


class CoregisterResult(TypedDict):
    """Successful within-subject coregistration result."""

    registered_paths: list[str]
    transform_prefixes: list[str]
    forward_transforms_list: list[list[str]]
    transform_paths: list[str]
    sidecar_paths: list[str]
    inverse_transforms_list: list[list[str]]
    inverse_invert_flags_list: list[list[bool]]
    fixed_path: str
    transform_type: str
    _render: str


class ApplyTransformResult(TypedDict):
    """Successful transform-application result."""

    output_path: str
    sidecar_path: str
    _render: str


# ── helpers ────────────────────────────────────────────────────────────────────


def _space_label(path: Path) -> str:
    """The space an image is in, from its file name, for ``space-``/``to-`` in a name.

    Its own ``space-X`` part if it has one (``T1w_space-MNI152NLin2009cAsym_desc-ants``
    is in MNI152NLin2009cAsym); else a TemplateFlow template's ``tpl-X`` part
    (``tpl-MNIPediatricAsym_res-01_T1w``); else its last part that is not a
    ``key-value`` pair (the BIDS suffix: ``sub-01_T1w_desc-hdbet`` is a ``T1w``); else
    its whole name.
    """
    parts = nii_stem(path).split("_")
    for key in ("space-", "tpl-"):
        values = [p.removeprefix(key) for p in parts if p.startswith(key)]
        if values and values[-1]:
            return values[-1]
    plain = [p for p in parts if p and "-" not in p]
    return plain[-1] if plain else nii_stem(path)


def _transform_target(ants_file: Path, moving: Path, space: str, output_dir: Path | None) -> Path:
    """Where a transform ANTs wrote under a scratch prefix goes (MedMCP's file convention).

    ``<stem>_to-<space>_desc-ants_xfm.mat`` (the affine), ``<stem>_to-<space>_desc-
    ants_warp.nii.gz`` (the SyN warp field) and ``<stem>_from-<space>_desc-ants_warp
    .nii.gz`` (its inverse, template → native), beside the moving image. *moving*
    is the path the outputs are named after (see ``_register_pair``'s ``name_as``).
    """
    name = ants_file.name
    if name.endswith("InverseWarp.nii.gz"):
        entities, suffix, ext = {"from": space}, "warp", ".nii.gz"
    elif name.endswith("Warp.nii.gz"):
        entities, suffix, ext = {"to": space}, "warp", ".nii.gz"
    elif name.endswith(".mat"):
        entities, suffix, ext = {"to": space}, "xfm", ".mat"
    else:  # not written by ants.registration today; keep it apart from the others
        step, ext = _outputs.split_extension(name)
        entities, suffix = {"to": space, "part": step or "x"}, "xfm"
    return _outputs.derived_path(
        moving, desc=DESC, suffix=suffix, entities=entities, ext=ext, output_dir=output_dir
    )


def _register_pair(
    fixed: Path,
    moving: Path,
    space: str,
    ants_type: str,
    timeout: int,
    output_dir: Path | None,
    tool: str,
    parameters: dict[str, object],
    name_as: Path | None = None,
) -> dict[str, object]:
    """Register *moving* to *fixed* and put every output where the convention says.

    The outputs are named after *name_as* (a path in *moving*'s folder) when given,
    else after *moving*.

    ANTs writes its transforms under a scratch prefix beside the outputs; they are
    then renamed (``_transform_target``) and every file gets its sidecar.
    """
    named = name_as if name_as is not None else moving
    out_registered = _outputs.derived_path(
        named, desc=DESC, space=space, ext=".nii.gz", output_dir=output_dir
    )
    folder = out_registered.parent
    with tempfile.TemporaryDirectory(dir=folder, prefix=".ants-") as tmp:
        run_result = _run_antspy(
            {
                "operation": "register",
                "fixed_path": str(fixed),
                "moving_path": str(moving),
                "out_registered": str(out_registered),
                "outprefix": str(Path(tmp) / "xfm_"),
                "type_of_transform": ants_type,
            },
            timeout,
        )
        if not out_registered.exists():
            raise RuntimeError(f"Registration completed but output not found: {out_registered}")
        moved: dict[str, str] = {}
        for raw in [
            *_str_list(run_result.get("fwdtransforms")),
            *_str_list(run_result.get("invtransforms")),
        ]:
            if raw in moved or not Path(raw).exists():
                continue
            target = _transform_target(Path(raw), named, space, output_dir)
            shutil.move(raw, target)
            moved[raw] = str(target)

    fwd = [moved.get(t, t) for t in _str_list(run_result.get("fwdtransforms"))]
    inv = [moved.get(t, t) for t in _str_list(run_result.get("invtransforms"))]
    sources = [str(moving), str(fixed)]
    sidecars = [sidecar(out_registered, tool, sources, parameters)]
    sidecars += [sidecar(Path(t), tool, sources, parameters) for t in moved.values()]
    return {
        "registered": str(out_registered),
        "prefix": str(folder / f"{nii_stem(named)}_to-{_outputs.entity_value(space)}_desc-{DESC}"),
        "fwd": fwd,
        "inv": inv,
        # Affines (.mat) in the inverse chain are inverted when applied; warp fields
        # (.nii.gz) are the inverse field itself.
        "inv_flags": [t.endswith(".mat") for t in inv],
        "transforms": list(moved.values()),
        "sidecars": sidecars,
    }


def _check_antspy() -> None:
    """Raise RuntimeError with install instructions if antspyx is not importable."""
    if importlib.util.find_spec("ants") is None:
        raise RuntimeError(
            "antspyx is not installed. Install it with:\n"
            "  pip install antspyx\n"
            "or in a uv environment:\n"
            "  uv add antspyx"
        )


def _run_antspy(payload: dict[str, object], timeout: int) -> dict[str, object]:
    """Call _run_ants.py in an isolated subprocess and return the parsed result dict."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        result_path = tf.name

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "medmcp_neuro_core.tools._run_ants"],
            input=json.dumps({**payload, "result_path": result_path}),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            sys.stderr.flush()
        try:
            with open(result_path) as f:
                result: dict[str, object] = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            result = {}

        # The child writes its error to the result file before exiting non-zero; read it
        # first so the real message ("SyNQuick does not exist") reaches the user, not
        # only an exit code and a traceback tail.
        if not result.get("ok"):
            detail = result.get("error") or proc.stderr.strip()[-2000:] or "unknown"
            raise RuntimeError(f"ANTsPy failed (exit {proc.returncode}): {detail}")

        return result
    finally:
        Path(result_path).unlink(missing_ok=True)


def _str_list(val: object) -> list[str]:
    if not isinstance(val, list):
        return []
    return [str(v) for v in val]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]


def _bool_list(val: object) -> list[bool]:
    if not isinstance(val, list):
        return []
    return [bool(v) for v in val]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]


# ── register_to_template ───────────────────────────────────────────────────────


def register_to_template(
    input_path: Path,
    transform_type: TransformType,
    skull_stripped: bool,
    output_dir: Path | None = None,
    template_path: Path | None = None,
    template_name: TemplateName = "MNI152NLin2009cAsym",
) -> RegisterToTemplateResult:
    """Register a structural NIfTI image to a standard-space template (default: MNI152).

    Load the ``registration`` skill before calling this tool. Do not prompt the user
    for parameters or make any decisions before the skill is loaded — it defines what
    to ask, in what order, and what to confirm.

    Normalizes a 3-D structural volume to a standard-space template using ANTsPy
    (the Python interface to ANTs — installed automatically as a package dependency,
    no separate binary install required). Bundled 1 mm MNI152 templates
    (``"MNI152NLin2009cAsym"`` or ``"MNI152NLin6Asym"``) are read from
    ``~/.medmcp_neuro_core/templates/``, which the container image populates at build
    time; running from source they are downloaded from the templateflow S3 bucket on
    first use and cached there. A custom template can be supplied via ``template_path``.

    Timing varies with image size and hardware; ``syn`` is significantly slower than the others.

    Outputs go beside the input (MedMCP's file convention), each with a ``.json``
    sidecar saying what made it:
        - ``{stem}_space-{space}_desc-ants.nii.gz`` — the registered image.
        - ``{stem}_to-{space}_desc-ants_xfm.mat`` — affine/rigid transform.
        - ``{stem}_to-{space}_desc-ants_warp.nii.gz`` — SyN warp field (syn/synquick only).
        - ``{stem}_from-{space}_desc-ants_warp.nii.gz`` — inverse warp (syn/synquick only).

    Args:
        input_path: Absolute path to the structural NIfTI (.nii or .nii.gz).
        transform_type: Registration transform chosen by the user. Options:
            ``"rigid"`` — 6 DOF (translation + rotation).
            ``"similarity"`` — 7 DOF (rigid + uniform scaling); accounts for
            scanner-dependent size differences.
            ``"affine"`` — 12 DOF (scaling, rotation, shear).
            ``"synquick"`` — affine + fast SyN deformable warp; corrects non-linear
            differences.
            ``"syn"`` — affine + full SyN deformable warp; highest accuracy, slowest.
        skull_stripped: Set to ``True`` when ``input_path`` has already been skull-stripped
            (e.g. output of ``skull_strip``). Selects the brain-extracted
            (``desc-brain``) MNI152 template so that skull tissue in the reference
            does not degrade registration quality. Ignored when ``template_path`` is
            provided explicitly.
        output_dir: A folder the user asked for; used as given, the files keep their
            names. Leave empty to write beside the input.
        template_path: Custom reference template. Overrides ``template_name``.
        template_name: Built-in MNI152 1 mm template to register to when
            ``template_path`` is omitted: ``"MNI152NLin2009cAsym"`` (default) or
            ``"MNI152NLin6Asym"``. Ignored when ``template_path`` is provided explicitly.

    Returns:
        ``RegisterToTemplateResult`` on success, with every file written
        (``registered_path``, ``transform_paths``, ``sidecar_paths``). Pass
        ``forward_transforms`` directly to ``apply_transform`` to warp additional
        images into template space. For native space, pass ``inverse_transforms``
        with ``invert_flags=inverse_invert_flags``.

    Raises:
        FileNotFoundError: If ``input_path`` or the resolved template does not exist.
        ValueError: If ``input_path`` is truncated/corrupt or ``template_name`` is invalid.
        RuntimeError: If antspyx is not installed or registration fails.
    """
    _check_antspy()
    require_image(input_path)

    if template_path is not None:
        tmpl = template_path
    else:
        tmpl = get_mni152_1mm(skull_stripped=skull_stripped, name=template_name)
    if not tmpl.exists():
        raise FileNotFoundError(f"Template not found: {tmpl}")

    space = template_name if template_path is None else _space_label(tmpl)
    ants_type = _TRANSFORM_MAP[transform_type]
    timeout = _TIMEOUT_SYN if transform_type == "syn" else _TIMEOUT_FAST

    print(
        f"[medmcp-neuro-core] register_to_template: ANTsPy {ants_type} …",
        file=sys.stderr,
        flush=True,
    )
    reg = _register_pair(
        tmpl,
        input_path,
        space,
        ants_type,
        timeout,
        output_dir,
        "register_to_template",
        {
            "transform_type": transform_type,
            "template": str(tmpl) if template_path is not None else template_name,
            "skull_stripped_template": skull_stripped if template_path is None else None,
        },
    )

    result: RegisterToTemplateResult = {
        "registered_path": str(reg["registered"]),
        "transform_prefix": str(reg["prefix"]),
        "forward_transforms": _str_list(reg["fwd"]),
        "transform_paths": _str_list(reg["transforms"]),
        "sidecar_paths": _str_list(reg["sidecars"]),
        "inverse_transforms": _str_list(reg["inv"]),
        "inverse_invert_flags": _bool_list(reg["inv_flags"]),
        "template_path": str(tmpl),
        "transform_type": transform_type,
        "_render": (
            "DISPLAY RULES — follow exactly:\n"
            "Report as a compact key-value list:\n"
            "  Input:      <input_path> (from call arguments)\n"
            "  Registered: <registered_path>\n"
            "  Template:   <template_path>\n"
            "  Type:       <transform_type>\n"
            "Substitute actual values from the result dict.\n"
            "NEXT ACTION: Tell the user the registered image path. Ask if they want\n"
            "to apply the same warp to additional images (masks, parcellations, lesion\n"
            "maps) via apply_transform:\n"
            "  - native→template: transforms=forward_transforms (no invert_flags needed)\n"
            "  - template→native: transforms=inverse_transforms, "
            "invert_flags=inverse_invert_flags\n"
            f'When the reference is the MNI template, set output_space="{space}".\n'
            "Otherwise ask what processing step to run next."
        ),
    }
    return result


# ── coregister ─────────────────────────────────────────────────────────────────


def _naming_sources(moving_paths: list[Path], output_dir: Path | None) -> list[Path]:
    """The path each moving image's outputs are named after.

    The image itself, unless two moving images would write the same file (same
    file name in different folders, all written to one ``output_dir``): those are
    named as ``<folder>_<file name>`` in their own folder, so nothing is overwritten.
    """
    keys = [
        (_outputs.derived_folder(m, output_dir).resolve(), _outputs.source_stem(m))
        for m in moving_paths
    ]
    dup = {k for k in keys if keys.count(k) > 1}
    out = [
        m.with_name(f"{m.parent.name}_{m.name}") if k in dup else m
        for m, k in zip(moving_paths, keys, strict=True)
    ]
    final = [
        (_outputs.derived_folder(m, output_dir).resolve(), _outputs.source_stem(n))
        for m, n in zip(moving_paths, out, strict=True)
    ]
    if len(set(final)) != len(final):
        raise ValueError(
            "moving_paths contains images whose file and folder names are identical; "
            "their outputs would overwrite each other. Rename or copy them first."
        )
    return out


def coregister(
    fixed_path: Path,
    moving_paths: list[Path],
    transform_type: TransformType,
    output_dir: Path | None = None,
    output_space: str | None = None,
) -> CoregisterResult:
    """Align multiple images of the same subject to a common reference image.

    Load the ``registration`` skill before calling this tool. Do not prompt the user
    for parameters or make any decisions before the skill is loaded — it defines what
    to ask, in what order, and what to confirm.

    Registers each moving image to the fixed reference using ANTsPy. Intended for
    within-subject multi-contrast alignment (e.g. FLAIR or T2w to T1w, DWI b0 to T1w,
    or T1w, FLAIR and SWI to a QSM map's first-echo magnitude). Every registered image is
    written on the fixed image's grid (same shape, voxel size and affine), so the outputs
    can be stacked as model input channels. Linear types use mutual information, which
    works across contrasts.

    Timing varies with image size and hardware; ``syn`` is significantly slower than the others.

    Outputs go beside each moving image (MedMCP's file convention), each with a
    ``.json`` sidecar; ``{fixed_label}`` is the fixed image's space (its BIDS suffix,
    e.g. ``T1w``, or ``output_space``):
        - ``{moving_stem}_space-{fixed_label}_desc-ants.nii.gz`` — the aligned image.
        - ``{moving_stem}_to-{fixed_label}_desc-ants_xfm.mat`` — transform (linear types).
        - ``{moving_stem}_to-{fixed_label}_desc-ants_warp.nii.gz`` — warp field
          (syn/synquick only; its inverse is ``..._from-{fixed_label}_desc-ants_warp``).
    Moving images whose outputs would land in one folder under one name (same file
    name in different folders, with an ``output_dir``) get their folder name in front
    of the stem, so outputs never overwrite each other.

    To apply the same transform to additional images, call ``apply_transform`` with
    the ``forward_transforms_list`` or ``inverse_transforms_list`` entries returned here.

    Args:
        fixed_path: Reference image (e.g. T1w skull-stripped volume).
        moving_paths: Images to align to the fixed reference (e.g. FLAIR, T2w, b0).
        transform_type: Registration transform chosen by the user. Options:
            ``"rigid"`` — 6 DOF (translation + rotation).
            ``"similarity"`` — 7 DOF (rigid + uniform scaling); accounts for
            scanner-dependent size differences.
            ``"affine"`` — 12 DOF (scaling, rotation, shear).
            ``"synquick"`` — affine + fast SyN deformable warp; corrects non-linear
            differences including EPI distortion.
            ``"syn"`` — affine + full SyN deformable warp; highest accuracy, slowest.
        output_dir: A folder the user asked for; used as given, the files keep their
            names. Leave empty to write beside each moving image.
        output_space: Space label for the output names (e.g. ``"QSM"``). Defaults to the
            fixed image's space from its file name (``sub-01_T1w`` -> ``T1w``).

    Returns:
        ``CoregisterResult`` on success, with every file written (``registered_paths``,
        ``transform_paths``, ``sidecar_paths``).

    Raises:
        FileNotFoundError: If ``fixed_path`` or any entry in ``moving_paths`` is missing.
        ValueError: If ``moving_paths`` is empty, or an image is truncated or corrupt.
        RuntimeError: If antspyx is not installed or registration fails.
    """
    _check_antspy()
    if not fixed_path.exists():
        raise FileNotFoundError(f"Fixed image not found: {fixed_path}")
    if not moving_paths:
        raise ValueError("moving_paths must not be empty")
    missing = [str(p) for p in moving_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Moving image(s) not found: {', '.join(missing)}")
    require_image(fixed_path, "Fixed image")
    for moving in moving_paths:
        require_image(moving, "Moving image")

    ants_type = _TRANSFORM_MAP[transform_type]
    space = output_space or _space_label(fixed_path)
    timeout = _TIMEOUT_SYN if transform_type == "syn" else _TIMEOUT_FAST
    naming = _naming_sources(moving_paths, output_dir)

    registered_paths: list[str] = []
    transform_prefixes: list[str] = []
    forward_transforms_list: list[list[str]] = []
    inverse_transforms_list: list[list[str]] = []
    inverse_invert_flags_list: list[list[bool]] = []
    transform_paths: list[str] = []
    sidecar_paths: list[str] = []

    for moving, name_as in zip(moving_paths, naming, strict=True):
        print(
            f"[medmcp-neuro-core] coregister: {moving.name} → {fixed_path.name} …",
            file=sys.stderr,
            flush=True,
        )
        reg = _register_pair(
            fixed_path,
            moving,
            space,
            ants_type,
            timeout,
            output_dir,
            "coregister",
            {"transform_type": transform_type, "fixed_space": space},
            name_as=name_as,
        )
        registered_paths.append(str(reg["registered"]))
        transform_prefixes.append(str(reg["prefix"]))
        forward_transforms_list.append(_str_list(reg["fwd"]))
        inverse_transforms_list.append(_str_list(reg["inv"]))
        inverse_invert_flags_list.append(_bool_list(reg["inv_flags"]))
        transform_paths += _str_list(reg["transforms"])
        sidecar_paths += _str_list(reg["sidecars"])

    reg_list = "\n".join(f"  {p}" for p in registered_paths)
    fwd_lines = "\n".join(
        f"  [{moving_path}]: {', '.join(fwd)}"
        for moving_path, fwd in zip(registered_paths, forward_transforms_list, strict=True)
    )

    result: CoregisterResult = {
        "registered_paths": registered_paths,
        "transform_prefixes": transform_prefixes,
        "forward_transforms_list": forward_transforms_list,
        "transform_paths": transform_paths,
        "sidecar_paths": sidecar_paths,
        "inverse_transforms_list": inverse_transforms_list,
        "inverse_invert_flags_list": inverse_invert_flags_list,
        "fixed_path": str(fixed_path),
        "transform_type": transform_type,
        "_render": (
            "DISPLAY RULES — follow exactly:\n"
            "Report as:\n"
            "  Fixed:  <fixed_path>\n"
            "  Type:   <transform_type>\n"
            "  Registered images:\n"
            f"{reg_list}\n"
            "Substitute actual values from the result dict.\n"
            "Forward transforms per image (pass to apply_transform to warp additional "
            "images into fixed space):\n"
            f"{fwd_lines}\n"
            "For inverse (warp back to moving space): use inverse_transforms_list with "
            "the corresponding inverse_invert_flags_list entry.\n"
            "NEXT ACTION: Confirm all images aligned correctly. Ask what to do next\n"
            "(e.g. registration to MNI template, tissue segmentation, lesion analysis)."
        ),
    }
    return result


# ── apply_transform ────────────────────────────────────────────────────────────


def apply_transform(
    input_path: Path,
    reference_path: Path,
    transforms: list[str],
    output_dir: Path | None = None,
    interpolation: Literal["Linear", "NearestNeighbor", "BSpline"] = "Linear",
    output_space: str | None = None,
    invert_flags: list[bool] | None = None,
) -> ApplyTransformResult:
    """Apply a pre-computed ANTs transform to an image.

    Warps ``input_path`` to the space defined by ``reference_path`` using a
    pre-computed transform chain. Typically used after ``register_to_template``
    or ``coregister`` to bring additional images (brain masks, lesion maps,
    parcellations) into the same space without re-running registration.

    Compose transform chains by passing the list of transform files in application
    order. Pass ``forward_transforms`` from a ``register_to_template`` result to
    warp from native into template space; pass ``inverse_transforms`` together with
    ``invert_flags=inverse_invert_flags`` to go back into native space.

    The output goes beside the input as ``{stem}_space-{space}_desc-ants.nii.gz``,
    with a ``.json`` sidecar (MedMCP's file convention).

    Args:
        input_path: Image to transform (.nii or .nii.gz).
        reference_path: Defines the output grid (space, resolution, field of view).
        transforms: Ordered list of transform file paths from a prior registration.
            Pass ``forward_transforms`` or ``inverse_transforms`` from
            ``register_to_template`` or ``coregister`` directly.
        output_dir: A folder the user asked for; used as given, the file keeps its
            name. Leave empty to write beside the input.
        interpolation: Resampling method. Use ``"NearestNeighbor"`` for integer
            labels (brain masks, atlas parcellations). Defaults to ``"Linear"``.
        output_space: Space label for the output's ``space-`` part. Inferred from
            ``reference_path`` if omitted (its ``space-`` part, else its BIDS suffix).
            Pass explicitly when the reference is a template (e.g.
            ``output_space="MNI152NLin2009cAsym"``).
        invert_flags: Per-transform inversion flags (one ``bool`` per entry in
            ``transforms``). Required when applying ``inverse_transforms`` from a
            rigid or affine registration — pass ``inverse_invert_flags`` from the
            registration result directly.

    Returns:
        ``ApplyTransformResult`` with the transformed image (``output_path``) and its
        ``sidecar_path``.

    Raises:
        FileNotFoundError: If ``input_path`` or ``reference_path`` does not exist.
        ValueError: If either image is truncated or corrupt.
        RuntimeError: If antspyx is not installed or the transform fails.
    """
    _check_antspy()
    require_image(input_path)
    require_image(reference_path, "Reference")

    space = output_space if output_space is not None else _space_label(reference_path)
    out_path = _outputs.derived_path(
        input_path, desc=DESC, space=space, ext=".nii.gz", output_dir=output_dir
    )

    payload: dict[str, object] = {
        "operation": "apply_transforms",
        "input_path": str(input_path),
        "reference_path": str(reference_path),
        "transforms": transforms,
        "out_path": str(out_path),
        "interpolator": interpolation,
    }
    if invert_flags is not None:
        payload["invert_flags"] = invert_flags

    print(
        f"[medmcp-neuro-core] apply_transform: {input_path.name} → {space} space …",
        file=sys.stderr,
        flush=True,
    )
    _run_antspy(payload, _TIMEOUT_FAST)

    if not out_path.exists():
        raise RuntimeError(f"apply_transform completed but output not found: {out_path}")
    side = sidecar(
        out_path,
        "apply_transform",
        [str(input_path), str(reference_path), *transforms],
        {"interpolation": interpolation, "space": space, "invert_flags": invert_flags},
    )

    result: ApplyTransformResult = {
        "output_path": str(out_path),
        "sidecar_path": side,
        "_render": (
            "DISPLAY RULES — follow exactly:\n"
            "Report as a compact key-value list:\n"
            "  Input:  <input_path> (from call arguments)\n"
            "  Output: <output_path>\n"
            "Substitute actual values from the result dict.\n"
            "NEXT ACTION: Confirm the transformed image exists and ask the user what to do next."
        ),
    }
    return result
