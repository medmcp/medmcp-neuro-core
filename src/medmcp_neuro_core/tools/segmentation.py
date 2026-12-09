"""Brain segmentation tool using FastSurfer (FastSurferVINN, segmentation-only).

Runs FastSurfer's deep-learning whole-brain segmentation (``aparc.DKTatlas+aseg``)
*without* the surface pipeline, so **no FreeSurfer license is required** (the
``--fs_license`` flag only gates surface reconstruction, which we do not run).

With ``surfaces=True`` it also starts FastSurfer's surface pipeline (cortical
surfaces and thickness, see :mod:`medmcp_neuro_core.tools.freesurfer.surfaces`) as a
background job; that part runs FreeSurfer's programs and needs the user's
FreeSurfer licence.

Produces a discrete label map (FreeSurfer ``.mgz``, rendered natively by the
workspace viewer) with its ``_dseg.tsv`` label table beside the input, the same
labels as NIfTI on the input's voxel grid (for NIfTI tools such as a segmentation
QC), plus a per-structure volume CSV in ``results/medmcp/neuro-core/`` derived from FastSurfer's own
``segstats`` (no ``mri_segstats``/FreeSurfer dependency). GPU-accelerated through
torch (CUDA, or Apple MPS); falls back to CPU when no accelerator is present.

FastSurfer shares FreeSurfer's label conventions, so the structure names below
match the aseg / DKT-atlas names that appear in the stats output.
"""

import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, TypedDict

from medmcp_neuro_core import _outputs
from medmcp_neuro_core.tools._neuro import (
    STACK,
    Device,
    cuda_unavailable_note,
    find_binary,
    labels_to_nifti,
    nii_stem,
    require_image,
    resolve_device,
    sidecar,
)
from medmcp_neuro_core.tools.freesurfer import _jobs
from medmcp_neuro_core.tools.freesurfer import surfaces as _surf
from medmcp_neuro_core.tools.freesurfer._license import LicenseError
from medmcp_neuro_core.tools.freesurfer.recon import (
    JOB_NOTE,
    RESEARCH_NOTE,
    SESSION_WARNING,
    SLOT_REFUSAL_HINT,
    WAITING,
    core_runs_jobs,
    launch_job,
    slot_busy_note,
    watch_startup,
)

#: The ``desc-`` of FastSurfer's label map, and the start of its volume table's name.
DESC = "fastsurfer"
#: What FastSurfer's segmentation does not give: an intracranial volume. Said in every
#: segment_brain / segment_brain_batch(method="fastsurfer") result.
HEAD_SIZE_NOTE = (
    "This segmentation contains no intracranial volume (ICV) estimate. BrainSegVol is "
    "the volume of the segmented brain, which shrinks with atrophy: it is NOT a "
    "head-size normaliser. For head-size normalisation use SAMSEG's intracranial "
    "volume sbTIV (run_samseg or run_samseg_long, read with samseg_stats; no licence "
    "needed for run_samseg)."
)

# --- input sanity thresholds ---------------------------------------------------
# FastSurferVINN conforms inputs to ~1mm internally and handles ~0.7-1.0mm native,
# so these guard against pathological *clinical* inputs (thick-slice 2D), not normal
# 1mm variation. Mildly-off resolution is a warning; strongly anisotropic or
# thick-slice data is a hard error (overridable with force=True).
_VOXEL_TARGET_MM: tuple[float, float] = (0.7, 1.3)  # comfortable band; outside -> warn
_VOXEL_BLOCK_MM: float = 2.0  # any voxel dim at/above this -> block (thick slices)
_ANISO_WARN: float = 1.5  # max/min zoom ratio above this -> warn
_ANISO_BLOCK: float = 2.0  # ...at/above this -> block

# Filename tokens that name a non-T1w contrast. NIfTI headers carry no contrast /
# sequence field (unlike DICOM), so a BIDS-style filename suffix is the only signal
# we have for modality — hence a warning, never a hard block.
_NON_T1W_TOKENS: frozenset[str] = frozenset(
    {"flair", "t2w", "t2star", "t2", "dwi", "dti", "swi", "pd", "pdw", "bold", "asl", "angio", "ct"}
)

# Non-cortical structures FastSurfer segments — the 33 non-cortical classes of the
# aseg/DKT label set (subcortical nuclei, ventricles, cerebellum, white matter, CSF).
# These are the *exact* StructName strings FastSurfer writes to the stats file, and
# therefore the exact values in the "structure" column of the volume CSV (see
# _parse_aseg_stats — it emits StructName verbatim). Listed in FastSurfer ColorLUT
# order. There is deliberately no whole-hemisphere cerebral-cortex label (cortex lives
# in the ctx-*-* parcels below) and no intracranial-volume row (eTIV is a derived
# measure, not a segmented structure). 33 here + 31*2 cortical = FastSurfer's 95 classes.
_SUBCORTICAL_LABELS: list[str] = [
    "Left-Cerebral-White-Matter",
    "Left-Lateral-Ventricle",
    "Left-Inf-Lat-Vent",
    "Left-Cerebellum-White-Matter",
    "Left-Cerebellum-Cortex",
    "Left-Thalamus",
    "Left-Caudate",
    "Left-Putamen",
    "Left-Pallidum",
    "3rd-Ventricle",
    "4th-Ventricle",
    "Brain-Stem",
    "Left-Hippocampus",
    "Left-Amygdala",
    "CSF",
    "Left-Accumbens-area",
    "Left-VentralDC",
    "Left-choroid-plexus",
    "Right-Cerebral-White-Matter",
    "Right-Lateral-Ventricle",
    "Right-Inf-Lat-Vent",
    "Right-Cerebellum-White-Matter",
    "Right-Cerebellum-Cortex",
    "Right-Thalamus",
    "Right-Caudate",
    "Right-Putamen",
    "Right-Pallidum",
    "Right-Hippocampus",
    "Right-Amygdala",
    "Right-Accumbens-area",
    "Right-VentralDC",
    "Right-choroid-plexus",
    "WM-hypointensities",
]

# Cortical parcels (Desikan-Killiany-Tourville), one stem per region. In the stats
# file / volume CSV each appears per hemisphere as ctx-lh-<stem> / ctx-rh-<stem>.
# The DKT atlas has 31 regions per hemisphere: it merges away the three
# highly-variable-boundary regions of the Desikan-Killiany atlas (bankssts,
# frontalpole, temporalpole), so those are deliberately not listed here.
_CORTICAL_PARCEL_NAMES: list[str] = [
    "caudalanteriorcingulate",
    "caudalmiddlefrontal",
    "cuneus",
    "entorhinal",
    "fusiform",
    "inferiorparietal",
    "inferiortemporal",
    "isthmuscingulate",
    "lateraloccipital",
    "lateralorbitofrontal",
    "lingual",
    "medialorbitofrontal",
    "middletemporal",
    "parahippocampal",
    "paracentral",
    "parsopercularis",
    "parsorbitalis",
    "parstriangularis",
    "pericalcarine",
    "postcentral",
    "posteriorcingulate",
    "precentral",
    "precuneus",
    "rostralanteriorcingulate",
    "rostralmiddlefrontal",
    "superiorfrontal",
    "superiorparietal",
    "superiortemporal",
    "supramarginal",
    "transversetemporal",
    "insula",
]


class SegmentResult(TypedDict):
    """Brain segmentation result.

    ``surfaces`` and ``medmcp_job`` are null unless ``surfaces=True`` was asked for:
    then ``surfaces`` says what became of the surface run, and ``medmcp_job`` (when
    MedMCP runs it as a background job) is the request to the core, replaced by the
    core with what it did about it.
    """

    seg_path: str
    seg_nifti_path: str | None
    labels_path: str
    volumes_path: str
    sidecar_paths: list[str]
    input_path: str
    device: str
    warnings: list[str]
    head_size_note: str
    surfaces: dict[str, Any] | None
    medmcp_job: dict[str, Any] | None
    _render: str


class LabelListResult(TypedDict):
    """Available segmentation labels for a given FastSurfer configuration."""

    parc: bool
    total_structures: int
    subcortical_and_global: list[str]
    cortical_parcels: list[str]
    _render: str


def _find_fastsurfer() -> str:
    """Return the absolute path to FastSurfer's ``run_fastsurfer.sh``.

    Checks, in order: $RUN_FASTSURFER override, $FASTSURFER_HOME/run_fastsurfer.sh,
    PATH, and common install locations. The Docker image installs FastSurfer at
    /opt/FastSurfer with FASTSURFER_HOME set.

    Raises:
        RuntimeError: If run_fastsurfer.sh cannot be located.
    """
    binary = find_binary("run_fastsurfer.sh", "RUN_FASTSURFER")
    if binary is None:
        for home in [
            os.environ.get("FASTSURFER_HOME"),
            "/opt/FastSurfer",
            str(Path.home() / "FastSurfer"),
        ]:
            if not home:
                continue
            candidate = Path(home) / "run_fastsurfer.sh"
            if candidate.is_file() and os.access(str(candidate), os.X_OK):
                return str(candidate)
        raise RuntimeError(
            "run_fastsurfer.sh not found. The medmcp-neuro-core image installs FastSurfer "
            "at /opt/FastSurfer; set $FASTSURFER_HOME or $RUN_FASTSURFER otherwise."
        )
    return binary


def find_fastsurfer() -> str:
    """Public alias of :func:`_find_fastsurfer` (for the job entrypoint)."""
    return _find_fastsurfer()


def fastsurfer_python() -> str | None:
    """Public alias of :func:`_fastsurfer_python` (for the job entrypoint)."""
    return _fastsurfer_python()


def _fastsurfer_python() -> str | None:
    """Return the interpreter to run FastSurfer with (``run_fastsurfer.sh --py``).

    FastSurfer pins torch==2.7.1, the same version the app venv uses, so its seg deps
    are installed into that one venv and the container points ``$FASTSURFER_PYTHON`` at
    it. Returns that override, or ``None`` to fall back to run_fastsurfer.sh's own
    interpreter detection (e.g. in tests / non-container installs).
    """
    return os.environ.get("FASTSURFER_PYTHON") or None


# Corpus-callosum SegIds (CC_Posterior..CC_Anterior). FastSurfer's seg-only segstats
# requests these with --empty, but the labels are only populated by the surface
# pipeline (--seg_only uses aseg.auto_noCCseg.mgz, "without corpus callosum labels"),
# so they always come back as 0-voxel / 0-volume rows. Dropping them keeps the CSV to
# structures that were actually measured (and matches list_brain_segmentation_labels).
_CC_SEGIDS: frozenset[int] = frozenset({251, 252, 253, 254, 255})


def _parse_aseg_rows(stats_path: Path) -> list[tuple[int, str, float]]:
    """Parse a FreeSurfer/FastSurfer .stats file into (SegId, StructName, Volume_mm3).

    Stats data lines are whitespace-separated with the columns described in the
    ``# ColHeaders`` line (Index SegId NVoxels Volume_mm3 StructName ...). Comment
    lines start with '#'. The always-empty corpus-callosum rows (see ``_CC_SEGIDS``)
    are skipped. The volumes CSV and the label table are both cut from these rows, so
    they always name the same structures.
    """
    rows: list[tuple[int, str, float]] = []
    with open(stats_path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.split()
            if len(cols) < 5:
                continue
            try:
                seg_id = int(cols[1])
                volume = float(cols[3])
            except ValueError:
                continue
            if seg_id in _CC_SEGIDS:  # always 0 in seg-only mode
                continue
            rows.append((seg_id, cols[4], volume))
    return rows


def _parse_aseg_stats(stats_path: Path) -> list[tuple[str, float]]:
    """(structure, volume_mm3) rows of a .stats file — the volumes CSV."""
    return [(name, volume) for _, name, volume in _parse_aseg_rows(stats_path)]


def _parse_aseg_labels(stats_path: Path) -> list[tuple[int, str]]:
    """(label id, structure) rows of a .stats file — the label table."""
    return [(seg_id, name) for seg_id, name, _ in _parse_aseg_rows(stats_path)]


def _write_label_table(stats_path: Path, seg_path: Path) -> Path:
    """Write ``<seg stem>.tsv`` (``index``, ``name``) beside the label map.

    MedMCP's label-table convention (BIDS ``_dseg.tsv``); the workspace viewer reads
    it to name the labels in its legend.
    """
    return _outputs.write_label_table(seg_path, dict(_parse_aseg_labels(stats_path)))


def _parse_measure(stats_path: Path, short_name: str) -> float | None:
    """Return a global ``# Measure`` value from a FastSurfer/FreeSurfer stats file.

    Measure lines have the form::

        # Measure BrainSeg, BrainSegVol, Brain Segmentation Volume, 1272111.098385, mm^3

    i.e. ``# Measure <key>, <short_name>, <description>, <value>, <unit>`` — the value
    is the 4th comma-separated field. Unlike the segmented structures, these are
    derived whole-brain measures computed without Talairach registration (so no
    FreeSurfer license is needed).

    Args:
        stats_path: Path to the .stats file.
        short_name: The measure's short name to match (e.g. ``"BrainSegVol"``).

    Returns:
        The measure value in mm³, or ``None`` if the measure is absent/unparseable.
    """
    prefix = "# Measure "
    with open(stats_path) as fh:
        for line in fh:
            if not line.startswith(prefix):
                continue
            fields = [f.strip() for f in line[len(prefix) :].split(",")]
            if len(fields) >= 4 and fields[1] == short_name:
                try:
                    return float(fields[3])
                except ValueError:
                    return None
    return None


def _read_voxel_zooms(input_path: Path) -> tuple[float, ...]:
    """Return the voxel sizes (mm) from a NIfTI header.

    Isolates the nibabel access: ``load`` carries untyped ``**kwargs`` and the base
    ``FileBasedImage`` doesn't statically expose ``get_zooms``, so we narrow to a
    SpatialImage (which all NIfTIs are) to keep the rest of the module strictly typed.

    Raises:
        ValueError: If the file is not a spatial image (no voxel geometry).
    """
    import nibabel as nib
    from nibabel.spatialimages import SpatialImage

    img = nib.load(str(input_path))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(img, SpatialImage):
        msg = f"{input_path} is not a spatial image (no voxel geometry)"
        raise ValueError(msg)
    return tuple(float(z) for z in img.header.get_zooms())


def _check_input(input_path: Path, force: bool) -> list[str]:
    """Sanity-check the input image before handing it to FastSurfer.

    FastSurfer is trained on T1-weighted MRI and conforms inputs to ~1mm, but it
    does not validate contrast or resolution itself. This guards the two failure
    modes we can detect:

    * **Modality** — NIfTI headers carry no contrast field, so we can only flag a
      *filename* that names a non-T1w contrast (BIDS suffix). Always a warning,
      never a block: a file named ``sub01.nii.gz`` is not necessarily wrong.
    * **Resolution** — voxel zooms live in the header. Mildly-off resolution or
      mild anisotropy is a warning; strongly anisotropic or thick-slice data
      (typical of 2D clinical acquisitions) is a hard error unless ``force=True``,
      because conforming it to 1mm yields a garbage segmentation.

    Args:
        input_path: NIfTI file to inspect.
        force: Downgrade the pathological-resolution error to a warning and run anyway.

    Returns:
        Non-fatal warnings to surface to the caller (empty when the input looks fine).

    Raises:
        ValueError: On pathological resolution unless ``force`` is True.
    """
    warnings: list[str] = []

    # Modality: filename heuristic only (header has no contrast field). Split the
    # stem into BIDS-style fields so we match suffixes, not stray substrings.
    fields = {f for f in re.split(r"[^a-z0-9]+", nii_stem(input_path).lower()) if f}
    contrast = sorted(fields & _NON_T1W_TOKENS)
    if contrast:
        warnings.append(
            f"Filename names a non-T1w contrast ({', '.join(contrast)}); FastSurfer is "
            "trained on T1-weighted MRI and results on other contrasts are unreliable. "
            "Contrast cannot be confirmed from the NIfTI header, so this is a warning only."
        )

    # Resolution: read voxel zooms from the header.
    try:
        zooms = _read_voxel_zooms(input_path)[:3]
    except Exception as exc:  # unreadable/odd header: skip the check, don't fail the run
        warnings.append(
            f"Could not read voxel resolution from the header ({exc}); skipping resolution check."
        )
        return warnings

    if len(zooms) < 3 or any(z <= 0 for z in zooms):
        warnings.append(f"Unexpected voxel dimensions {zooms}; skipping resolution check.")
        return warnings

    lo, hi = min(zooms), max(zooms)
    aniso = hi / lo
    res_str = "x".join(f"{z:.2f}" for z in zooms) + " mm"

    if hi >= _VOXEL_BLOCK_MM or aniso >= _ANISO_BLOCK:
        msg = (
            f"Input voxel resolution {res_str} (anisotropy {aniso:.1f}x) is outside "
            "FastSurfer's supported range — strongly anisotropic or thick-slice data "
            "(typical of 2D clinical acquisitions) conforms to a garbage segmentation."
        )
        if not force:
            raise ValueError(f"{msg} Pass force=True to run anyway.")
        warnings.append(
            f"{msg} Running anyway because force=True; quality may be severely degraded."
        )
    elif aniso >= _ANISO_WARN or not (_VOXEL_TARGET_MM[0] <= lo and hi <= _VOXEL_TARGET_MM[1]):
        warnings.append(
            f"Input resolution {res_str} (anisotropy {aniso:.1f}x) is outside FastSurfer's "
            f"ideal ~{_VOXEL_TARGET_MM[0]:g}-{_VOXEL_TARGET_MM[1]:g} mm isotropic band; "
            "results may be less accurate."
        )

    return warnings


def prepare_segment_surfaces(
    input_path: Path,
    output_dir: Path | None = None,
    device: Device = "auto",
    threads: int = 4,
    force: bool = False,
    surfaces: bool = False,
    license_path: str | None = None,
) -> dict[str, Any]:
    """Validate a ``segment_brain(surfaces=True)`` call for the job entrypoint.

    The same checks as segment_brain makes before it starts anything (readable image,
    resolution, licence, paths, a subject folder without a previous surface run), so
    the job refuses what the tool refuses.

    Raises:
        ValueError: ``surfaces`` is not True (only that call runs as a job), or the
            image or a path is refused.
        LicenseError: no usable FreeSurfer licence file.
        FileExistsError: the surface pipeline already ran in this subject folder.
    """
    if not surfaces:
        raise ValueError("segment_brain runs as a job only with surfaces=True")
    require_image(input_path)
    warnings = _check_input(input_path, force=force)
    request = _surf.prepare_surfaces(input_path, output_dir, device, threads, force, license_path)
    request["warnings"] = warnings
    return request


def _surfaces_licence_problem(exc: LicenseError) -> dict[str, Any]:
    return {
        "status": exc.status,
        "job_id": None,
        "subject_dir": None,
        "error": str(exc),
        "note": str(exc),
    }


def _surfaces_waiting(request: dict[str, Any], holder: dict[str, Any]) -> dict[str, Any]:
    """The surface run did not start: MedMCP's job slot is held by *holder*."""
    return {
        "status": WAITING,
        "job_id": None,
        "subject_dir": str(request["subject_dir"]),
        "error": None,
        "licence_ok": True,
        "note": slot_busy_note(holder, "FastSurfer's surface pipeline"),
        "running_job": holder,
        "retry_call": {"tool": "segment_brain", "arguments": _surf.job_arguments(request)},
    }


def _start_surfaces(request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Hand the surface run to the core (or start it here). Returns (surfaces, medmcp_job)."""
    jdir = _jobs.job_dir(Path(str(request["registry"])), str(request["job_id"]))
    info: dict[str, Any] = {
        "job_id": str(request["job_id"]),
        "subject_dir": str(request["subject_dir"]),
        "log": str(jdir / _jobs.LOG_FILE),
        "threads": int(request["threads"]),
        "error": None,
    }
    if core_runs_jobs():
        holder = _jobs.slot_holder(Path(str(request["registry"])), exclude=info["job_id"])
        if holder is not None:
            return _surfaces_waiting(request, _jobs.describe_job(holder)), None
        info["status"] = "requested"
        info["note"] = f"{JOB_NOTE} {_surf.TIME_NOTE}"
        return info, {"name": f"FastSurfer surfaces {request['subject_id']}"}
    proc = launch_job(request, "segment_brain", _surf.job_arguments(request))
    seen = watch_startup(request, proc)
    info["status"] = str(seen["status"])
    info["error"] = str(seen["error"]) if seen.get("error") else None
    info["note"] = f"{SESSION_WARNING} {_surf.TIME_NOTE}"
    return info, None


def segment_brain(
    input_path: Path,
    output_dir: Path | None = None,
    device: Device = "auto",
    threads: int = 4,
    force: bool = False,
    surfaces: bool = False,
    license_path: str | None = None,
) -> SegmentResult:
    """Segment brain structures from a NIfTI image using FastSurfer.

    Runs FastSurfer's deep-learning segmentation (FastSurferVINN, ``--seg_only``)
    to label 95 cortical and subcortical structures, including left/right thalamus
    and the other subcortical volumes. No FreeSurfer license is required. Accepts
    full-head or skull-stripped T1w images; skull stripping is not required first.

    Outputs (MedMCP's file convention), each with a ``.json`` sidecar:
        - ``<stem>_desc-fastsurfer_dseg.mgz`` beside the input: the label map, with
          ``<stem>_desc-fastsurfer_dseg.tsv`` (``index``, ``name``) naming its labels.
        - ``<stem>_res-native_desc-fastsurfer_dseg.nii.gz`` beside the input: the same
          labels as NIfTI on the input's voxel grid (``seg_nifti_path``: use it, with
          the input image, for NIfTI tools such as a segmentation QC), with its ``.tsv``.
        - ``<workspace>/results/medmcp/neuro-core/<the input's folders>/
          <stem>_desc-fastsurfer_volumes.csv``: one volume per structure.
    Call list_brain_segmentation_labels() to see the structures and CSV column names.
    The segmentation contains no intracranial volume estimate: the CSV's BrainSegVol is
    brain volume, NOT a head-size normaliser. For head-size normalisation use SAMSEG's
    sbTIV (run_samseg / run_samseg_long, then samseg_stats); ``head_size_note`` says so.
    For more than a few scans use segment_brain_batch: one background job for all of them.

    With ``surfaces=True`` it also starts FastSurfer's surface pipeline (cortical
    surfaces, cortical thickness and area per region, eTIV) as a background job of
    15 to 30 minutes; follow it with recon_all_status and read the results with
    freesurfer_stats. That part runs FreeSurfer's programs and needs the user's
    FreeSurfer licence (free registration), by default at
    ``<workspace>/.medmcp-workspace/licenses/freesurfer.txt`` (licence_status checks it
    without starting anything; do not assume it is missing). The tool checks it (exists,
    readable, shaped like a licence); when it cannot be used the segmentation still
    runs and ``surfaces.status`` is ``licence_required`` or ``licence_invalid`` with
    what to do. Pass the licence path as it is: never copy, move, chmod, open or print
    the file.

    MedMCP runs one background job at a time by default. When this stack's own job
    already fills that slot, the segmentation still runs and ``surfaces.status`` is
    ``waiting_for_job_slot`` with the running job and the call to make later. If
    MedMCP itself answers "MedMCP did not start the background job: ... already
    running", the slot is busy too (maybe with another stack's job) and the
    segmentation outputs are already written: that is NOT a
    licence problem; wait for the job to finish and make the same call again.

    The input is sanity-checked first (see _check_input): a filename that names a
    non-T1w contrast is flagged as a warning, and strongly anisotropic / thick-slice
    resolution is rejected unless ``force=True``. Non-fatal warnings are returned in
    the ``warnings`` field.

    Args:
        input_path: Absolute path to the input NIfTI file (.nii or .nii.gz).
        output_dir: A folder the user asked for: every output goes into it as is, with
            the names above. Leave empty for the default places above.
        device: 'auto' (default; cuda > mps > cpu), or force 'cuda' / 'mps' / 'cpu'.
        threads: CPU threads for pre/post-processing. Default 4.
        force: Run even when the input resolution is outside FastSurfer's supported
            range (otherwise such inputs raise ValueError). Default False.
        surfaces: Also run FastSurfer's surface pipeline (licence needed, 15 to 30
            minutes, background job). FastSurfer's subject folder (its own layout) is
            ``<output_dir>/fastsurfer/<subject>/``, or without output_dir
            ``<workspace>/results/medmcp/neuro-core/<the input's folders>/fastsurfer/
            <subject>/``. Default False.
        license_path: The FreeSurfer licence file for ``surfaces=True``, if not at the
            default location. Must be inside the workspace; pass the path as it is.

    Returns:
        SegmentResult with every path written (``seg_path`` and ``seg_nifti_path`` the
        label map as ``.mgz`` and NIfTI, ``labels_path`` the label table,
        ``volumes_path``, ``sidecar_paths``), plus any non-fatal input warnings.

    Raises:
        FileNotFoundError: If input_path does not exist.
        ValueError: If the input is truncated or corrupt, or its resolution is
            pathological and force is False.
        RuntimeError: If FastSurfer is not installed or segmentation fails.
    """
    require_image(input_path)

    warnings = _check_input(input_path, force=force)
    for warning in warnings:
        print(f"[medmcp-neuro-core] segment: WARNING: {warning}", file=sys.stderr, flush=True)

    surf_request: dict[str, Any] | None = None
    surf_info: dict[str, Any] | None = None
    medmcp_job: dict[str, Any] | None = None
    if surfaces:
        try:
            surf_request = _surf.prepare_surfaces(
                input_path, output_dir, device, threads, force, license_path
            )
        except LicenseError as exc:
            # The segmentation needs no licence: it still runs.
            surf_info = _surfaces_licence_problem(exc)
    if surf_request is not None:
        jdir = _jobs.job_dir(Path(str(surf_request["registry"])), str(surf_request["job_id"]))
        current = _jobs.read_state(jdir)
        if current is not None and _jobs.effective_status(current) in _jobs.ACTIVE:
            raise RuntimeError(
                f"FastSurfer's surface pipeline for {surf_request['subject_id']} is already "
                f"running (job {surf_request['job_id']}); use recon_all_status to follow it."
            )

    binary = _find_fastsurfer()
    resolved_device = resolve_device(device)

    stem = nii_stem(input_path)
    seg_path = _outputs.derived_path(
        input_path, desc=DESC, suffix="dseg", ext=".mgz", output_dir=output_dir
    )
    volumes_path = _outputs.result_path(
        STACK, f"desc-{DESC}_volumes", ".csv", source=input_path, output_dir=output_dir
    )
    params: dict[str, object] = {"device": resolved_device, "threads": threads, "force": force}

    if surf_request is not None:
        stats_path = _segment_into_subject(surf_request, binary, resolved_device, seg_path)
        labels_path = _write_volume_tables(stats_path, volumes_path, seg_path)
        seg_nifti = _seg_as_nifti(seg_path, input_path, output_dir, warnings)
        sidecars = _sidecars(seg_path, seg_nifti, volumes_path, input_path, params)
        surf_info, medmcp_job = _start_surfaces(surf_request)
        return _segment_result(
            seg_path,
            seg_nifti,
            labels_path,
            volumes_path,
            sidecars,
            input_path,
            resolved_device,
            warnings,
            surf_info,
            medmcp_job,
        )

    # FastSurfer writes into <sd>/<sid>/; use a scratch SUBJECTS_DIR and point the
    # seg + stats outputs at absolute paths, then surface them to out_dir.
    with tempfile.TemporaryDirectory() as sd:
        stats_path = Path(sd) / f"{stem}_aseg.stats"
        cmd = [
            binary,
            "--t1",
            str(input_path),
            "--sid",
            stem,
            "--sd",
            sd,
            "--seg_only",
            "--asegdkt_segfile",
            str(seg_path),
            "--asegdkt_statsfile",
            str(stats_path),
            "--device",
            resolved_device,
            "--threads",
            str(threads),
            # MedMCP launches stack containers as root; FastSurfer refuses root
            # unless explicitly allowed.
            "--allow_root",
        ]
        fs_python = _fastsurfer_python()
        if fs_python:
            cmd += ["--py", fs_python]
        print(
            f"[medmcp-neuro-core] segment: running FastSurfer on {input_path.name} "
            f"(device={resolved_device})...",
            file=sys.stderr,
            flush=True,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            sys.stderr.flush()
        # FastSurfer's seg-only stream can exit non-zero on a cosmetic final step
        # (symlinking the stats into the standard <sid>/stats/ dir) even when the
        # segmentation and stats were written. Treat the presence of both expected
        # outputs as the success signal rather than the exit code.
        if not seg_path.exists() or not stats_path.exists():
            note = cuda_unavailable_note() if resolved_device == "cuda" else ""
            raise RuntimeError(
                f"FastSurfer failed (exit {proc.returncode}): {proc.stderr.strip()}.{note}"
            )
        if proc.returncode != 0:
            print(
                f"[medmcp-neuro-core] segment: FastSurfer exited {proc.returncode} but the "
                "segmentation and stats were produced; continuing.",
                file=sys.stderr,
                flush=True,
            )

        labels_path = _write_volume_tables(stats_path, volumes_path, seg_path)

    seg_nifti = _seg_as_nifti(seg_path, input_path, output_dir, warnings)
    sidecars = _sidecars(seg_path, seg_nifti, volumes_path, input_path, params)
    return _segment_result(
        seg_path,
        seg_nifti,
        labels_path,
        volumes_path,
        sidecars,
        input_path,
        resolved_device,
        warnings,
        surf_info,
        None,
    )


def _seg_as_nifti(
    seg_path: Path, input_path: Path, output_dir: Path | None, warnings: list[str]
) -> Path | None:
    """The label map as NIfTI on the input's voxel grid; None (and a warning) if that fails.

    FastSurfer segments a conformed copy of the input (1 mm, 256 cube); the labels are
    put back onto the input's grid by nearest neighbour, beside the input as
    ``<stem>_res-native_desc-fastsurfer_dseg.nii.gz`` with the ``.mgz``'s label table.
    The volumes CSV stays FastSurfer's own (counted on its conformed grid).
    """
    try:
        dst = _outputs.derived_path(
            input_path,
            desc=DESC,
            suffix="dseg",
            entities={"res": "native"},
            ext=".nii.gz",
            output_dir=output_dir,
        )
        labels_to_nifti(seg_path, dst, reference=input_path)
        table = _outputs.label_table_path(seg_path)
        if table.exists():
            shutil.copyfile(table, _outputs.label_table_path(dst))
        return dst
    except Exception as exc:  # the .mgz and the volumes are there; only the copy failed
        warnings.append(f"The NIfTI copy of the label map could not be written ({exc}).")
        return None


def _sidecars(
    seg_path: Path,
    seg_nifti: Path | None,
    volumes_path: Path,
    input_path: Path,
    params: dict[str, object],
) -> list[str]:
    """The sidecars of the label map(s) (label tables included) and the volume CSV."""
    method = {"method": "FastSurferVINN", **params}
    out = [sidecar(seg_path, "segment_brain", [input_path], method)]
    if seg_nifti is not None:
        out.append(sidecar(seg_nifti, "segment_brain", [input_path, seg_path], method))
    out.append(sidecar(volumes_path, "segment_brain", [input_path, seg_path], params))
    return out


def _write_volume_tables(stats_path: Path, volumes_path: Path, seg_path: Path) -> Path:
    """The volumes CSV and the label map's ``.tsv``, from FastSurfer's own stats file.

    Returns the label table's path.
    """
    # Volume CSV from FastSurfer's own stats (no FreeSurfer mri_segstats). Append
    # BrainSegVol (total brain-segmentation volume) as a final row: a derived
    # whole-brain measure FastSurfer computes license-free. It is brain volume, not an
    # intracranial volume, so it is no head-size normaliser (see HEAD_SIZE_NOTE); eTIV
    # would need Talairach registration and a FreeSurfer licence, so none is computed.
    structure_rows = _parse_aseg_stats(stats_path)
    brain_seg_vol = _parse_measure(stats_path, "BrainSegVol")
    with open(volumes_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["structure", "volume_mm3"])
        writer.writerows(structure_rows)
        if brain_seg_vol is not None:
            writer.writerow(["BrainSegVol", brain_seg_vol])
    return _write_label_table(stats_path, seg_path)


def _segment_into_subject(
    request: dict[str, Any], binary: str, device: str, seg_path: Path
) -> Path:
    """FastSurfer's segmentation into the subject folder recon-surf will build on.

    Returns the segmentation's stats file; the label map is copied to *seg_path* (the
    same output a segment_brain call without surfaces writes).

    Raises:
        RuntimeError: the segmentation did not produce what recon-surf needs.
    """
    subject = Path(str(request["subject_dir"]))
    Path(str(request["subjects_dir"])).mkdir(parents=True, exist_ok=True)
    cmd = _surf.seg_command(request, binary, _fastsurfer_python(), device)
    print(
        f"[medmcp-neuro-core] segment: running FastSurfer on {Path(cmd[2]).name} "
        f"(device={device}, into {subject} for the surface pipeline)...",
        file=sys.stderr,
        flush=True,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
        sys.stderr.flush()
    stats_path = subject / "stats" / "aseg+DKT.VINN.stats"
    deep_seg = subject / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
    # As above, the exit code is not the success signal: FastSurfer can exit non-zero
    # on an optional last step (the corpus-callosum shape measures) after writing
    # everything. What recon-surf needs, and the stats, must be there.
    if not _surf.segmentation_present(subject) or not stats_path.is_file():
        note = cuda_unavailable_note() if device == "cuda" else ""
        tail = (proc.stdout or "")[-1500:].strip()
        raise RuntimeError(
            f"FastSurfer failed (exit {proc.returncode}): {proc.stderr.strip()} {tail}.{note}"
        )
    shutil.copyfile(deep_seg, seg_path)
    return stats_path


_SURFACES_RENDER = (
    "\nSURFACES (only if 'surfaces' is not null):\n"
    "If surfaces.status is licence_required or licence_invalid: say the segmentation above "
    "is done, but the surface pipeline was NOT started because of the user's FreeSurfer "
    "licence file; tell the user surfaces.note in plain words. Never ask for the "
    "licence's contents, and never copy, move, chmod, open or print the licence file "
    "yourself or retry with a copy of it.\n"
    "If surfaces.status is waiting_for_job_slot: say the segmentation above is done, but "
    "the surface pipeline was NOT started because another background job "
    "(surfaces.running_job) is still running; this is NOT a licence problem, the licence "
    "file is fine and must not be touched. Tell the user surfaces.note, and offer "
    "recon_all_status(surfaces.running_job.job_id) and to make surfaces.retry_call again "
    "once that job is done. Do not retry now.\n"
    "If medmcp_job is present: only if it says started: true was the surface pipeline "
    "started; then say so, give surfaces.job_id and surfaces.subject_dir, and say it takes "
    "15 to 30 minutes and keeps running in the background (surfaces.note). If medmcp_job does "
    "not say started: true, the surfaces were NOT started; say so plainly. "
    + SLOT_REFUSAL_HINT
    + "\n"
    "Otherwise give surfaces.status and surfaces.note (if failed, surfaces.error).\n"
    "NEXT ACTION for surfaces: the user can ask for progress at any time "
    "(recon_all_status with surfaces.job_id), also from a new chat; when it is done, "
    "freesurfer_stats(surfaces.subject_dir) gives cortical thickness, area and eTIV. Do "
    "not poll in a loop unless asked. Mention once: " + RESEARCH_NOTE
)


def _segment_result(
    seg_path: Path,
    seg_nifti: Path | None,
    labels_path: Path,
    volumes_path: Path,
    sidecar_paths: list[str],
    input_path: Path,
    device: str,
    warnings: list[str],
    surfaces: dict[str, Any] | None,
    medmcp_job: dict[str, Any] | None,
) -> SegmentResult:
    result: SegmentResult = {
        "seg_path": str(seg_path),
        "seg_nifti_path": str(seg_nifti) if seg_nifti is not None else None,
        "labels_path": str(labels_path),
        "volumes_path": str(volumes_path),
        "sidecar_paths": sidecar_paths,
        "input_path": str(input_path),
        "device": device,
        "warnings": warnings,
        "head_size_note": HEAD_SIZE_NOTE,
        "surfaces": surfaces,
        "medmcp_job": medmcp_job,
        "_render": (
            "DISPLAY RULES — follow exactly:\n"
            "If 'warnings' is non-empty, surface each warning to the user FIRST — the "
            "input may not be ideal for FastSurfer (wrong contrast or off resolution).\n"
            "Report the segmentation result as a compact key-value list:\n"
            "  Input:      <input_path>\n"
            "  Seg labels: <seg_path>\n"
            "  Seg NIfTI:  <seg_nifti_path> (on the input's grid; for QC)\n"
            "  Labels:     <labels_path>\n"
            "  Device:     <device>\n"
            "  Volumes:    <volumes_path>\n"
            "Substitute values from the result dict. Omit internal keys.\n"
            "For a visual or automatic QC with NIfTI tools (e.g. qc_segmentation), give "
            "seg_nifti_path together with input_path; the .mgz is for the workspace "
            "viewer.\n"
            "NEXT ACTION: Tell the user the output paths. If they want a specific "
            "structure (e.g. thalamus), read the CSV at volumes_path and report the "
            "matching row(s) — the 'structure' column uses FastSurfer StructNames such "
            "as Left-Thalamus / Right-Thalamus, and ctx-lh-<parcel> / ctx-rh-<parcel> for "
            "cortex (call list_brain_segmentation_labels for the exact names). The CSV also "
            "has a final 'BrainSegVol' row (total brain-segmentation volume, mm3). When "
            "volumes are compared across people or normalised, say head_size_note: never "
            "divide by BrainSegVol as if it were head size; offer run_samseg for SAMSEG's "
            "intracranial volume (sbTIV). If "
            "the image was registered to a template, offer to warp the label map using "
            "apply_transform with interpolation=NearestNeighbor."
            + (_SURFACES_RENDER if surfaces is not None else "")
        ),
    }
    return result


def list_brain_segmentation_labels(parc: bool = True) -> LabelListResult:
    """List the structures FastSurfer segments and their volume-CSV names.

    Args:
        parc: Include the cortical DKT parcels (default True). When False, only the
            subcortical and global structures are listed.

    Returns:
        LabelListResult with the structure names as they appear in the volumes CSV.
    """
    cortical = _CORTICAL_PARCEL_NAMES if parc else []
    total = len(_SUBCORTICAL_LABELS) + (2 * len(cortical) if parc else 0)
    result: LabelListResult = {
        "parc": parc,
        "total_structures": total,
        "subcortical_and_global": _SUBCORTICAL_LABELS,
        "cortical_parcels": cortical,
        "_render": (
            "DISPLAY RULES — follow exactly:\n"
            f"State that FastSurfer labels {total} structures "
            f"({'with' if parc else 'without'} cortical parcellation).\n"
            "The names in 'subcortical_and_global' are the exact, case-sensitive "
            "FastSurfer StructNames as they appear in the volume CSV (e.g. Left-Thalamus, "
            "Right-Hippocampus, CSF, Brain-Stem) — match them verbatim when searching "
            "volumes_path.\n"
            "List a few relevant ones (e.g. Left-Thalamus / Right-Thalamus) rather than "
            "dumping the full list unless asked.\n"
            "Cortical parcels in 'cortical_parcels' are bare DKT region stems; in the CSV "
            "each appears per hemisphere as ctx-lh-<stem> / ctx-rh-<stem> "
            "(e.g. ctx-lh-superiorfrontal)."
        ),
    }
    return result
