"""SynthSeg and SynthSR: brain MRI of any contrast and resolution, at 1 mm.

Both are FreeSurfer 8.2.0's own programs (``mri_synthseg``, ``mri_synthsr``; Billot,
Iglesias et al.), run unmodified from the image's ``/opt/synth``: the two scripts at the
commit the official 8.2.0 package was built from, the model files SHA-256-checked, and
FreeSurfer's colour table. They run in their own environment, ``/opt/synth/venv``:
TensorFlow 2.20 (official builds with CUDA for x86-64 and aarch64) and tf-keras, the
Keras 2 these models need. On FreeSurfer's sample subject that gives, on the CPU, the
same segmentation voxel for voxel as FreeSurfer 8.2.0's own TensorFlow 2.13; on a GPU
99.97 % of its voxels, volumes within 0.5 %.

* **SynthSeg** (Billot et al., Med Image Anal 2023; robust: PNAS 2023) segments the
  brain from a scan of any contrast (T1w, T2w, FLAIR, PD, CT, ...) and any resolution,
  including thick-slice clinical scans, and always returns the segmentation at 1 mm
  isotropic, with volumes (total intracranial volume among them) and QC scores.
* **SynthSR** (Iglesias et al., Sci Adv 2023) turns such a scan into a synthetic 1 mm
  isotropic T1-weighted (MP-RAGE-like) image, for viewing and for tools that need a
  1 mm T1w. It is a network's estimate, not a measured image.

No FreeSurfer licence is needed. ``device="auto"`` runs on the NVIDIA GPU with the most
free memory if it has about 34 GB free (SynthSeg about 30 s, SynthSR about 13 s on an
RTX A6000), else on the CPU (about 2.5 min and 1 min with 8 threads). cuDNN autotuning
is off: it tries every algorithm for each new 3-D shape, and made a run as slow as on
the CPU. A run that fails on the GPU (e.g. out of memory) runs again on the CPU.
scripts/bench_synth.py measures a machine.
"""

import csv
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Literal, TypedDict

from medmcp_neuro_core import _outputs
from medmcp_neuro_core.tools._neuro import STACK, require_image, sidecar

# Where the image installs the scripts, models and colour table (a minimal
# FREESURFER_HOME for these two programs); overridable for a host install.
HOME_ENV = "MEDMCP_SYNTH_HOME"
DEFAULT_HOME = Path("/opt/synth")

SYNTHSEG_DESC = "synthseg"
SYNTHSR_DESC = "synthsr"
# SynthSeg's QC scores range 0-1; its authors flag a structure group below 0.65.
QC_THRESHOLD = 0.65
_SUFFIXES: tuple[str, ...] = (".nii.gz", ".nii", ".mgz", ".mgh")
_TIMEOUT_SEC = 3600
_LOG_TAIL_LINES = 40
_TOTAL_ICV_COLUMN = "total intracranial"

SynthDevice = Literal["auto", "cuda", "cpu"]
# GPU memory a run needs: SynthSeg (robust, parcellation) and SynthSR peaked at 32.8 GB
# on FreeSurfer's bert (256 mm field of view) on an RTX A6000, with memory growth on.
GPU_MEMORY_GB = 34.0

RESEARCH_NOTE = (
    "SynthSeg and SynthSR are research software, not approved for clinical use; their "
    "volumes and images are not a diagnosis."
)
SYNTHSR_NOTE = (
    "The SynthSR image is synthesised by a network: a plausible 1 mm T1-weighted image, "
    "not a measurement. Use it for viewing and as input to tools that need 1 mm T1w, "
    "never to read findings from."
)


class SynthSegResult(TypedDict):
    """SynthSeg result."""

    segmentation_path: str
    volumes_csv_path: str
    qc_csv_path: str | None
    sidecar_paths: list[str]
    input_path: str
    input_voxel_size_mm: list[float]
    output_voxel_size_mm: list[float]
    robust: bool
    parcellation: bool
    ct: bool
    total_intracranial_cm3: float | None
    qc_scores: dict[str, float]
    qc_below_threshold: list[str]
    device: str
    threads: int
    runtime_sec: float
    warnings: list[str]
    research_note: str
    _render: str


class SynthSRResult(TypedDict):
    """SynthSR result."""

    output_path: str
    sidecar_path: str
    input_path: str
    input_voxel_size_mm: list[float]
    output_voxel_size_mm: list[float]
    ct: bool
    lowfield: bool
    sharpen: bool
    device: str
    threads: int
    runtime_sec: float
    warnings: list[str]
    note: str
    research_note: str
    _render: str


def synth_home() -> Path:
    """The scripts, models and colour table (``$MEDMCP_SYNTH_HOME``, else ``/opt/synth``)."""
    override = os.environ.get(HOME_ENV, "").strip()
    return Path(override) if override else DEFAULT_HOME


# ── inputs ──────────────────────────────────────────────────────────────────────


def _check_input(input_path: Path) -> tuple[list[float], list[str]]:
    """Validate one input scan; return its voxel sizes (mm) and warnings.

    Raises:
        FileNotFoundError: If it does not exist.
        ValueError: If it is not a readable 3-D NIfTI/MGZ volume.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if not input_path.name.lower().endswith(_SUFFIXES):
        raise ValueError(
            f"{input_path.name}: expected a NIfTI (.nii, .nii.gz) or MGZ (.mgz) volume. "
            "Convert DICOM first (e.g. with the DICOM stack)."
        )
    require_image(input_path)
    import nibabel as nib
    from nibabel.spatialimages import SpatialImage

    img = nib.load(str(input_path))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(img, SpatialImage):
        raise ValueError(f"{input_path} is not a spatial image (no voxel geometry)")
    shape = [int(s) for s in img.shape]
    if len(shape) == 4 and shape[3] == 1:
        shape = shape[:3]
    if len(shape) != 3:
        raise ValueError(
            f"Expected one 3-D volume, got shape {tuple(shape)}. Split 4-D series into "
            "3-D volumes first."
        )
    zooms = [round(float(z), 4) for z in img.header.get_zooms()[:3]]
    if any(z <= 0 for z in zooms):
        raise ValueError(f"Invalid voxel sizes {zooms} in the header of {input_path.name}.")
    warnings: list[str] = []
    if max(zooms) > 10:
        warnings.append(
            f"Very coarse voxels ({' x '.join(f'{z:g}' for z in zooms)} mm): results at "
            "this resolution are uncertain; check the output carefully."
        )
    return zooms, warnings


def _threads(threads: int) -> tuple[int, list[str]]:
    if threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    cpus = cpus or 1
    if threads > cpus:
        return cpus, [f"threads={threads} is more than the {cpus} CPUs available; using {cpus}."]
    return threads, []


def free_gpus() -> list[tuple[int, float]]:
    """(index, free GB) of each NVIDIA GPU this process may use; empty without one.

    Asks nvidia-smi, so this process opens no CUDA context of its own. Indices are
    nvidia-smi's (PCI bus order), which the child gets with CUDA_DEVICE_ORDER=PCI_BUS_ID.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[tuple[int, float]] = []
    for line in out.splitlines():
        try:
            index, free = (int(float(v)) for v in line.split(","))
        except ValueError:
            continue
        gpus.append((index, free / 1024))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        ids = [v.strip() for v in visible.split(",") if v.strip()]
        if not ids or ids == ["-1"]:
            return []
        if all(v.isdigit() for v in ids):
            gpus = [g for g in gpus if str(g[0]) in ids]
    return gpus


def _pick_device(device: str) -> tuple[str, int | None, list[str]]:
    """The device to run on: ("cuda", GPU index, warnings) or ("cpu", None, warnings).

    Raises:
        ValueError: An unknown device.
        RuntimeError: ``device="cuda"`` without a visible NVIDIA GPU.
    """
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {device!r}")
    if device == "cpu":
        return "cpu", None, []
    gpus = free_gpus()
    if not gpus:
        if device == "cuda":
            raise RuntimeError("device='cuda' but no NVIDIA GPU is visible; use 'auto' or 'cpu'.")
        return "cpu", None, []
    index, free = max(gpus, key=lambda g: g[1])
    if free >= GPU_MEMORY_GB:
        return "cuda", index, []
    short = (
        f"GPU {index}, the one with the most free memory, has {free:.0f} GB free; "
        f"SynthSeg and SynthSR need about {GPU_MEMORY_GB:.0f} GB"
    )
    if device == "cuda":
        return "cuda", index, [f"{short}. Trying it anyway, with the CPU as fallback."]
    return "cpu", None, [f"{short}, so this ran on the CPU (about 4 times slower)."]


# ── running ─────────────────────────────────────────────────────────────────────


def _program(name: str) -> tuple[str, str]:
    """The Python interpreter and the script for one of the two programs.

    Raises:
        RuntimeError: If the image's installation is missing.
    """
    python = synth_home() / "venv" / "bin" / "python"
    script = synth_home() / "bin" / name
    for path in (python, script):
        if not path.exists():
            raise RuntimeError(
                f"{path} not found: {name} is installed in the medmcp-neuro-core image "
                f"(set ${HOME_ENV} for a host install)."
            )
    return str(python), str(script)


def _env(threads: int, gpu: int | None) -> dict[str, str]:
    """The child's environment: the minimal FreeSurfer home, Keras 2, one GPU or none."""
    env = dict(os.environ)
    env.update(
        {
            "FREESURFER_HOME": str(synth_home()),
            "TF_USE_LEGACY_KERAS": "1",
            "TF_CPP_MIN_LOG_LEVEL": "3",
            "OMP_NUM_THREADS": str(threads),
            "PYTHONUNBUFFERED": "1",
            "MPLBACKEND": "Agg",
        }
    )
    if gpu is None:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        env.update(
            {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "TF_CUDNN_USE_AUTOTUNE": "0",
                "TF_FORCE_GPU_ALLOW_GROWTH": "true",
            }
        )
    return env


def _log_tail(log_path: Path, n: int) -> str:
    with open(log_path, errors="replace") as fh:
        lines = (seg.rstrip() for line in fh for seg in line.split("\r"))
        return "\n".join(deque((ln for ln in lines if ln), maxlen=n))


def _run(cmd: list[str], log_path: Path, threads: int, gpu: int | None, label: str) -> None:
    """Run one program, its output to *log_path*; raise with the log's tail on failure."""
    where = "the CPU" if gpu is None else f"GPU {gpu}"
    print(f"[medmcp-neuro-core] {label} on {where} ...", file=sys.stderr, flush=True)
    with open(log_path, "a") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=_env(threads, gpu),
                timeout=_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{label} timed out after {_TIMEOUT_SEC} s.") from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {proc.returncode}):\n{_log_tail(log_path, _LOG_TAIL_LINES)}"
        )


def _run_with_fallback(
    cmd: list[str],
    log_path: Path,
    threads: int,
    device: str,
    gpu: int | None,
    label: str,
    warnings: list[str],
) -> str:
    """Run on *device*; a run that fails on the GPU runs again on the CPU. The device used."""
    if device == "cuda":
        try:
            _run(cmd, log_path, threads, gpu, label)
            return "cuda"
        except RuntimeError as exc:
            reason = str(exc).strip().splitlines()[-1][-200:]
            warnings.append(f"{label} failed on GPU {gpu} ({reason}); ran it on the CPU instead.")
    _run([*cmd, "--cpu"], log_path, threads, None, label)
    return "cpu"


def _voxel_size(path: Path) -> list[float]:
    import nibabel as nib
    from nibabel.spatialimages import SpatialImage

    img = nib.load(str(path))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(img, SpatialImage):
        raise RuntimeError(f"{path} is not a spatial image")
    return [round(float(z), 4) for z in img.header.get_zooms()[:3]]


def _read_row(csv_path: Path) -> dict[str, float]:
    """The one subject row of a SynthSeg volumes/QC CSV, as {column: value}."""
    with open(csv_path, newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        raise RuntimeError(f"{csv_path.name} holds no result row")
    header, row = rows[0], rows[1]
    out: dict[str, float] = {}
    for key, value in zip(header[1:], row[1:], strict=False):
        try:
            out[key.strip()] = float(value)
        except ValueError:
            continue
    return out


def _with_input_column(csv_path: Path, input_path: Path) -> None:
    """Name the input file in SynthSeg's ``subject`` column (it writes a temp name)."""
    with open(csv_path, newline="") as fh:
        rows = list(csv.reader(fh))
    for row in rows[1:]:
        if row:
            row[0] = input_path.name
    with open(csv_path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)


# ── display ─────────────────────────────────────────────────────────────────────


def _render_synthseg(warnings: list[str]) -> str:
    warn = "Surface every entry in 'warnings' to the user FIRST.\n" if warnings else ""
    return (
        "DISPLAY RULES — follow exactly:\n"
        f"{warn}"
        "Report as a compact key-value list:\n"
        "  Input:        <input_path>  (<input_voxel_size_mm> mm)\n"
        "  Segmentation: <segmentation_path>  (<output_voxel_size_mm> mm)\n"
        "  Volumes:      <volumes_csv_path>\n"
        "  QC:           <qc_csv_path>; name any group in qc_below_threshold\n"
        "  Intracranial volume: <total_intracranial_cm3> cm3\n"
        "  Runtime:      <runtime_sec> s\n"
        "Substitute values from the result dict. Omit internal keys. Say research_note.\n"
        "NEXT ACTION: Offer to open the segmentation over the image. If a QC group is "
        "below 0.65, recommend checking those structures before using their volumes."
    )


def _render_synthsr(warnings: list[str]) -> str:
    warn = "Surface every entry in 'warnings' to the user FIRST.\n" if warnings else ""
    return (
        "DISPLAY RULES — follow exactly:\n"
        f"{warn}"
        "Report as a compact key-value list:\n"
        "  Input:   <input_path>  (<input_voxel_size_mm> mm)\n"
        "  Output:  <output_path>  (<output_voxel_size_mm> mm, synthetic T1w)\n"
        "  Runtime: <runtime_sec> s\n"
        "Substitute values from the result dict. Omit internal keys. Say note and "
        "research_note.\n"
        "NEXT ACTION: Offer to open it beside the input, or a tool that needs a 1 mm T1w "
        "(segment_brain, registration). For volumes from the original scan, prefer "
        "run_synthseg on the original over segmenting the SynthSR image."
    )


# ── tools ───────────────────────────────────────────────────────────────────────


def run_synthseg(
    input_path: Path,
    output_dir: Path | None = None,
    robust: bool = True,
    parcellation: bool = False,
    qc: bool = True,
    ct: bool = False,
    keep_input_grid: bool = False,
    threads: int = 8,
    device: SynthDevice = "auto",
) -> SynthSegResult:
    """Segment a brain scan of any contrast and resolution with SynthSeg, at 1 mm.

    Load the ``segmentation`` skill first: it says when SynthSeg is the right choice
    over FastSurfer (``segment_brain``) or SAMSEG.

    SynthSeg (FreeSurfer 8.2.0's ``mri_synthseg``) needs no retraining or
    preprocessing and works on T1w, T2w, FLAIR, PD, CT and on thick-slice clinical
    scans; the segmentation always comes out at 1 mm isotropic (whole-brain labels as
    FreeSurfer's aseg). Writes, beside the input: ``{stem}_desc-synthseg_dseg.nii.gz``,
    and under ``results/medmcp/neuro-core/``: ``{stem}_desc-synthseg_volumes.csv``
    (volumes in mm3 per structure, with total intracranial volume) and
    ``{stem}_desc-synthseg_qc.csv`` (QC scores 0-1 per structure group). About 30 s
    per scan on a GPU with about 34 GB free, else 2-3 min with 8 threads on the CPU (up
    to about 18 GB of memory). No FreeSurfer licence. Many scans: segment_brain_batch
    with method="synthseg", one background job.

    Args:
        input_path: Absolute path to one 3-D brain scan (.nii, .nii.gz or .mgz).
        output_dir: A folder the user asked for; leave empty for the defaults above.
        robust: SynthSeg-robust (default): recommended for clinical scans (low
            resolution, low contrast); slower. ``False`` for the faster standard model.
        parcellation: Also parcellate the cortex (Desikan-Killiany labels 1000s/2000s).
        qc: Also write SynthSeg's QC scores (default).
        ct: The scan is CT in Hounsfield units (clipped to 0-80 HU first).
        keep_input_grid: Write the segmentation on the input's voxel grid instead of
            1 mm (thick slices stay thick; for overlaying on the original).
        threads: CPU threads (default 8).
        device: ``"auto"`` (default): the NVIDIA GPU with the most free memory if it
            has about 34 GB free, else the CPU; ``"cuda"`` or ``"cpu"`` to choose.

    Returns:
        ``SynthSegResult`` with the output paths, voxel sizes, total intracranial
        volume (cm3), QC scores and the groups below 0.65, runtime and warnings.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
        ValueError: If it is not a readable 3-D volume, or a parameter is invalid.
        RuntimeError: If SynthSeg fails or times out.
    """
    start = time.monotonic()
    in_zooms, warnings = _check_input(input_path)
    threads, thread_warnings = _threads(threads)
    warnings += thread_warnings
    run_on, gpu, device_warnings = _pick_device(device)
    warnings += device_warnings
    python, script = _program("mri_synthseg")

    seg_path = _outputs.derived_path(
        input_path, desc=SYNTHSEG_DESC, suffix="dseg", ext=".nii.gz", output_dir=output_dir
    )
    volumes_path = _outputs.result_path(
        STACK, f"desc-{SYNTHSEG_DESC}_volumes", ".csv", source=input_path, output_dir=output_dir
    )
    qc_path = (
        _outputs.result_path(
            STACK, f"desc-{SYNTHSEG_DESC}_qc", ".csv", source=input_path, output_dir=output_dir
        )
        if qc
        else None
    )

    with tempfile.TemporaryDirectory(dir=seg_path.parent, prefix=".synthseg-") as tmp:
        work = Path(tmp)
        log_path = work / "mri_synthseg.log"
        tmp_seg, tmp_vol, tmp_qc = work / "seg.nii.gz", work / "volumes.csv", work / "qc.csv"
        cmd = [python, script, "--i", str(input_path), "--o", str(tmp_seg)]
        cmd += ["--vol", str(tmp_vol), "--threads", str(threads)]
        if robust:
            cmd.append("--robust")
        if parcellation:
            cmd.append("--parc")
        if qc:
            cmd += ["--qc", str(tmp_qc)]
        if ct:
            cmd.append("--ct")
        if keep_input_grid:
            cmd.append("--keepgeom")
        used = _run_with_fallback(
            cmd, log_path, threads, run_on, gpu, f"SynthSeg on {input_path.name}", warnings
        )
        for made in [tmp_seg, tmp_vol] + ([tmp_qc] if qc else []):
            if not made.exists():
                raise RuntimeError(
                    f"SynthSeg finished but wrote no {made.name}:\n"
                    f"{_log_tail(log_path, _LOG_TAIL_LINES)}"
                )
        _with_input_column(tmp_vol, input_path)
        os.replace(tmp_seg, seg_path)
        os.replace(tmp_vol, volumes_path)
        if qc_path is not None:
            _with_input_column(tmp_qc, input_path)
            os.replace(tmp_qc, qc_path)

    volumes = _read_row(volumes_path)
    icv_mm3 = volumes.get(_TOTAL_ICV_COLUMN)
    qc_scores = _read_row(qc_path) if qc_path is not None else {}
    below = [k for k, v in qc_scores.items() if v < QC_THRESHOLD]
    if below:
        warnings.append(
            f"SynthSeg QC below {QC_THRESHOLD} for: {', '.join(below)}. Check these "
            "structures before using their volumes."
        )
    params: dict[str, object] = {
        "robust": robust,
        "parcellation": parcellation,
        "qc": qc,
        "ct": ct,
        "keep_input_grid": keep_input_grid,
        "threads": threads,
        "device": used,
        "program": "mri_synthseg (FreeSurfer 8.2.0)",
    }
    sidecars = [sidecar(seg_path, "run_synthseg", [input_path], params)]
    sidecars.append(sidecar(volumes_path, "run_synthseg", [input_path, seg_path], params))
    if qc_path is not None:
        sidecars.append(sidecar(qc_path, "run_synthseg", [input_path, seg_path], params))
    return {
        "segmentation_path": str(seg_path),
        "volumes_csv_path": str(volumes_path),
        "qc_csv_path": str(qc_path) if qc_path is not None else None,
        "sidecar_paths": sidecars,
        "input_path": str(input_path),
        "input_voxel_size_mm": in_zooms,
        "output_voxel_size_mm": _voxel_size(seg_path),
        "robust": robust,
        "parcellation": parcellation,
        "ct": ct,
        "total_intracranial_cm3": round(icv_mm3 / 1000, 1) if icv_mm3 is not None else None,
        "qc_scores": qc_scores,
        "qc_below_threshold": below,
        "device": used,
        "threads": threads,
        "runtime_sec": round(time.monotonic() - start, 1),
        "warnings": warnings,
        "research_note": RESEARCH_NOTE,
        "_render": _render_synthseg(warnings),
    }


def run_synthsr(
    input_path: Path,
    output_dir: Path | None = None,
    ct: bool = False,
    lowfield: bool = False,
    sharpen: bool = True,
    threads: int = 8,
    device: SynthDevice = "auto",
) -> SynthSRResult:
    """Turn a brain scan of any contrast and resolution into a synthetic 1 mm T1w (SynthSR).

    Load the ``super-resolution`` skill first: it says when SynthSR is the right
    choice over ``super_resolve`` (ECLARE/SMORE) and what its output may be used for.

    SynthSR (FreeSurfer 8.2.0's ``mri_synthsr``) predicts a 1 mm isotropic
    MP-RAGE-like T1-weighted image from a scan of any contrast (T2w, FLAIR, PD, CT,
    low-field) and resolution, e.g. a 5 mm clinical FLAIR. Pretrained, so no per-image
    training: about 13 s per scan on a GPU with about 34 GB free, else about 1 min with
    8 threads on the CPU (up to about 14 GB of memory).
    Writes ``{stem}_desc-synthsr.nii.gz`` beside the input. The output is synthesised,
    not measured: for viewing and for tools that need a 1 mm T1w, not for reading
    findings. No FreeSurfer licence.

    Args:
        input_path: Absolute path to one 3-D brain scan (.nii, .nii.gz or .mgz).
        output_dir: A folder the user asked for; leave empty to write beside the input.
        ct: The scan is CT in Hounsfield units.
        lowfield: Use the model for low-field scans (e.g. Hyperfine Swoop, 0.064 T).
        sharpen: Upstream's unsharp masking of the output (default on).
        threads: CPU threads (default 8).
        device: ``"auto"`` (default): the NVIDIA GPU with the most free memory if it
            has about 34 GB free, else the CPU; ``"cuda"`` or ``"cpu"`` to choose.

    Returns:
        ``SynthSRResult`` with the output path, voxel sizes, runtime and warnings.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
        ValueError: If it is not a readable 3-D volume, or a parameter is invalid.
        RuntimeError: If SynthSR fails or times out.
    """
    if ct and lowfield:
        raise ValueError("ct and lowfield cannot be combined: pick the one that fits the scan.")
    start = time.monotonic()
    in_zooms, warnings = _check_input(input_path)
    threads, thread_warnings = _threads(threads)
    warnings += thread_warnings
    run_on, gpu, device_warnings = _pick_device(device)
    warnings += device_warnings
    python, script = _program("mri_synthsr")

    out_path = _outputs.derived_path(
        input_path, desc=SYNTHSR_DESC, ext=".nii.gz", output_dir=output_dir
    )
    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".synthsr-") as tmp:
        work = Path(tmp)
        log_path = work / "mri_synthsr.log"
        tmp_out = work / "synthsr.nii.gz"
        cmd = [python, script, "--i", str(input_path), "--o", str(tmp_out)]
        cmd += ["--threads", str(threads)]
        if ct:
            cmd.append("--ct")
        if lowfield:
            cmd.append("--lowfield")
        if not sharpen:
            cmd.append("--disable_sharpening")
        used = _run_with_fallback(
            cmd, log_path, threads, run_on, gpu, f"SynthSR on {input_path.name}", warnings
        )
        if not tmp_out.exists():
            raise RuntimeError(
                f"SynthSR finished but wrote no output:\n{_log_tail(log_path, _LOG_TAIL_LINES)}"
            )
        os.replace(tmp_out, out_path)

    params: dict[str, object] = {
        "ct": ct,
        "lowfield": lowfield,
        "sharpen": sharpen,
        "threads": threads,
        "device": used,
        "program": "mri_synthsr (FreeSurfer 8.2.0)",
        "synthetic": True,
    }
    return {
        "output_path": str(out_path),
        "sidecar_path": sidecar(out_path, "run_synthsr", [input_path], params),
        "input_path": str(input_path),
        "input_voxel_size_mm": in_zooms,
        "output_voxel_size_mm": _voxel_size(out_path),
        "ct": ct,
        "lowfield": lowfield,
        "sharpen": sharpen,
        "device": used,
        "threads": threads,
        "runtime_sec": round(time.monotonic() - start, 1),
        "warnings": warnings,
        "note": SYNTHSR_NOTE,
        "research_note": RESEARCH_NOTE,
        "_render": _render_synthsr(warnings),
    }
