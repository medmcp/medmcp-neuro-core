"""SAMSEG (Sequence-Adaptive Multimodal SEGmentation) as a background job.

SAMSEG segments the whole head from one or more MRI contrasts of any sequence and
writes structure volumes and an intracranial volume estimate (sbTIV) computed from
the segmentation, so it needs no Talairach registration. With ``lesion=True`` it
also segments white-matter lesions (the lesion model uses TensorFlow).

The image carries the standalone ``samseg`` package, MIT-licensed, at the commit
FreeSurfer 8.2.0 pins (``python/requirements-samseg.txt``), built for this
architecture in a virtual environment of its own (``/opt/samseg``). Its programs:

- ``run_samseg`` (cross-sectional) is pure SAMSEG: it reads and writes images itself
  and runs no FreeSurfer program, so it needs **no FreeSurfer licence**. Several
  contrasts of one session are rigidly co-registered to the first by SAMSEG itself
  (``--coregister``).
- ``run_samseg_long`` needs its time points in one space. As FreeSurfer's
  ``samseg-long`` does, the job first registers them with FreeSurfer's programs
  (``mri_coreg`` within a time point, ``mri_robust_template`` for an unbiased base
  across time points, ``mri_vol2vol`` to resample into it). Those programs read
  images through FreeSurfer's I/O, which refuses to run without a licence, so the
  longitudinal tool **needs the user's FreeSurfer licence**.

The output folder holds SAMSEG's own files: ``seg.mgz`` (labels),
``samseg.stats`` / ``sbtiv.stats`` (``# Measure <structure>, <mm3>, mm^3``) and
``samseg.csv``; longitudinally one ``tpNNN/`` folder per time point and ``base/``.
:func:`samseg_stats` reads them back verbatim.

Where it lies follows MedMCP's file convention, as for recon-all: the run's folder
keeps SAMSEG's own layout; unless the user names a folder it lies in
``<workspace>/results/medmcp/neuro-core/<the first image's folders>/samseg/``. The
job records are workspace state (``.medmcp-workspace/jobs/freesurfer/``, see
:mod:`._jobs`); samseg_stats' tables go to ``results/medmcp/neuro-core/`` with a
``.json`` sidecar each.
"""

import csv
import os
import re
from pathlib import Path
from typing import Any

from medmcp_neuro_core import _outputs
from medmcp_neuro_core.tools._neuro import STACK, sidecar
from medmcp_neuro_core.tools.freesurfer import _jobs
from medmcp_neuro_core.tools.freesurfer._env import freesurfer_env, freesurfer_home
from medmcp_neuro_core.tools.freesurfer._inputs import (
    check_subject_id,
    default_subject_id,
    image_header,
    image_stem,
)
from medmcp_neuro_core.tools.freesurfer._license import find_license
from medmcp_neuro_core.tools.freesurfer._workspace import resolve_inside, workspace_root

JsonDict = dict[str, Any]

KIND = "samseg"
KIND_LONG = "samseg-long"
KINDS = frozenset({KIND, KIND_LONG})
PIPELINES = {KIND: "SAMSEG", KIND_LONG: "SAMSEG longitudinal"}

# Where the image installs SAMSEG's virtual environment; overridable for a host install.
HOME_ENV = "MEDMCP_SAMSEG_HOME"
DEFAULT_HOME = Path("/opt/samseg")

# FreeSurfer's lookup table names lesions "Lesions" in samseg.stats.
LESION_STRUCTURE = "Lesions"
SBTIV_MEASURE = "Intra-Cranial"

_SUFFIXES: tuple[str, ...] = (".nii.gz", ".nii", ".mgz", ".mgh")
_CONTRAST_RE = re.compile(r"^[A-Za-z0-9]{1,20}$")
# File-name tokens that name a contrast, and the name SAMSEG's outputs get for it.
_CONTRAST_TOKENS: dict[str, str] = {
    "t1w": "t1w",
    "t1": "t1w",
    "mprage": "t1w",
    "t2w": "t2w",
    "t2": "t2w",
    "flair": "flair",
    "pd": "pd",
    "pdw": "pd",
}
# Contrasts in which white-matter lesions are brighter than cortex. With lesion=True
# their lesion mask pattern defaults to +1 (lesion voxels must be brighter than the
# cortex mean), every other contrast to 0 (no constraint), as FreeSurfer's SAMSEG
# documentation recommends for T1w + FLAIR (``--lesion-mask-pattern 0 1``).
_BRIGHT_LESION_CONTRASTS = frozenset({"flair", "t2w"})
_MAX_CONTRASTS = 6
_MAX_TIMEPOINTS = 10
_VOXEL_WARN_MM = 3.0

RESEARCH_NOTE = (
    "SAMSEG is research software, not approved for clinical use; its volumes are not a diagnosis."
)
TIME_NOTE = (
    "SAMSEG takes a few minutes for one T1w scan with 8 threads, about 15 to 50 minutes "
    "with lesion segmentation, and about an hour for two or three time points "
    "longitudinally. It can use up to about 20 GB of memory on sub-millimetre scans."
)


def samseg_home() -> Path:
    """SAMSEG's environment (``$MEDMCP_SAMSEG_HOME``, else ``/opt/samseg``)."""
    override = os.environ.get(HOME_ENV, "").strip()
    return Path(override) if override else DEFAULT_HOME


def samseg_program(name: str) -> str:
    """Absolute path of a SAMSEG program (``run_samseg``, ``run_samseg_long``)."""
    return str(samseg_home() / "bin" / name)


# ── inputs ──────────────────────────────────────────────────────────────────────


def _contrast_from_name(path: Path) -> str | None:
    fields = [f for f in re.split(r"[^a-z0-9]+", image_stem(path).lower()) if f]
    for f in reversed(fields):
        if f in _CONTRAST_TOKENS:
            return _CONTRAST_TOKENS[f]
    return None


def _check_image(path: Path, what: str) -> list[str]:
    """A readable 3D NIfTI/MGZ image; returns warnings (very coarse voxels)."""
    if not path.is_file():
        raise FileNotFoundError(f"{what} {path} does not exist")
    if not path.name.lower().endswith(_SUFFIXES):
        raise ValueError(
            f"{path.name}: expected a NIfTI (.nii, .nii.gz) or MGZ (.mgz) image; convert "
            "DICOM series to NIfTI first."
        )
    try:
        shape, zooms = image_header(path)
    except Exception as exc:
        raise ValueError(f"{path.name} could not be read as an image: {exc}") from exc
    if len(shape) < 3 or any(s != 1 for s in shape[3:]):
        raise ValueError(f"{path.name} has shape {shape}; SAMSEG needs one 3D volume per input.")
    if zooms[:3] and max(zooms[:3]) >= _VOXEL_WARN_MM:
        res = "x".join(f"{z:.2f}" for z in zooms[:3])
        return [
            f"{path.name} has {res} mm voxels. SAMSEG adapts to any contrast and "
            "resolution, but thick slices make small structures and lesion volumes "
            "less accurate."
        ]
    return []


def _contrasts(paths: list[Path], contrasts: list[str] | None) -> list[str]:
    """One plain contrast name per input: given, else from the file names."""
    if contrasts is not None:
        if len(contrasts) != len(paths):
            raise ValueError(
                f"contrasts has {len(contrasts)} names for {len(paths)} images; give one "
                "name per image, in the same order (e.g. ['t1w', 'flair'])."
            )
        names = [c.strip().lower() for c in contrasts]
    else:
        names = [_contrast_from_name(p) or f"mode{i + 1:02d}" for i, p in enumerate(paths)]
    for n in names:
        if not _CONTRAST_RE.match(n):
            raise ValueError(f"contrast name {n!r} must be letters and digits only (e.g. 'flair')")
    # SAMSEG names its per-contrast outputs after these: make them unique.
    seen: dict[str, int] = {}
    unique: list[str] = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        unique.append(n if seen[n] == 1 else f"{n}{seen[n]}")
    return unique


def _mask_pattern(
    names: list[str], lesion: bool, pattern: list[int] | None
) -> tuple[list[int] | None, list[str]]:
    """The lesion mask pattern for these contrasts, and warnings."""
    if not lesion:
        if pattern is not None:
            raise ValueError("lesion_mask_pattern applies only with lesion=True")
        return None, []
    warnings: list[str] = []
    if pattern is None:
        pattern = [1 if n in _BRIGHT_LESION_CONTRASTS else 0 for n in names]
    elif len(pattern) != len(names) or any(v not in (-1, 0, 1) for v in pattern):
        raise ValueError(
            "lesion_mask_pattern needs one value per contrast, each -1 (lesions darker "
            "than cortex), 0 (no constraint) or 1 (lesions brighter than cortex), e.g. "
            "[0, 1] for T1w + FLAIR."
        )
    if not any(n in _BRIGHT_LESION_CONTRASTS for n in names):
        warnings.append(
            "Lesion segmentation without a FLAIR or T2w contrast: SAMSEG's lesion model "
            "is far less reliable on T1w alone. Add the FLAIR of the same session if "
            "there is one."
        )
    return pattern, warnings


def _threads(threads: int) -> tuple[int, list[str]]:
    from medmcp_neuro_core.tools.freesurfer.recon import available_threads

    if threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    cpus = available_threads()
    if threads > cpus:
        return cpus, [f"threads={threads} is more than the {cpus} CPUs available; using {cpus}."]
    return threads, []


#: The folder SAMSEG runs go into when the user named none, inside the first image's
#: case folder in the results (see default_subjects_dir).
SUBJECTS_FOLDER = "samseg"


def default_subjects_dir(first: Path, workspace: Path | None) -> Path:
    """``<workspace>/results/medmcp/neuro-core/<the first image's folders>/samseg``.

    A SAMSEG run's folder keeps SAMSEG's own layout (as a FreeSurfer subject folder
    does); only where it lies follows MedMCP's file convention: under the first
    image's folders in the results, so two cases whose images share a file name (and
    so a default run name) never collide.
    """
    return (
        _outputs.results_root(workspace) / STACK / _outputs.case_folder(first, workspace)
    ) / SUBJECTS_FOLDER


def _output_folder(
    output_dir: str | None, subject_id: str | None, first: Path, ws: Path | None
) -> Path:
    out = (
        resolve_inside(output_dir, "output_dir", ws)
        if output_dir is not None and str(output_dir).strip()
        else default_subjects_dir(first, ws)
    )
    if out.exists() and not out.is_dir():
        raise ValueError(f"output_dir {out} exists and is not a folder")
    sid = check_subject_id(subject_id.strip() if subject_id else default_subject_id(first))
    subject_dir = out / sid
    if subject_dir.exists():
        raise FileExistsError(
            f"{subject_dir} already exists. SAMSEG does not write over an earlier run; "
            "choose another subject_id or output_dir (or remove the old folder yourself)."
        )
    return subject_dir


def prepare_samseg(
    input_paths: list[str],
    output_dir: str | None = None,
    contrasts: list[str] | None = None,
    subject_id: str | None = None,
    lesion: bool = False,
    lesion_mask_pattern: list[int] | None = None,
    threads: int = 8,
) -> JsonDict:
    """Validate a run_samseg call and return the job request.

    Shared by the tool and the job entrypoint, so the job refuses what the tool refuses.

    Raises:
        FileNotFoundError: an input image does not exist.
        FileExistsError: the output folder already exists.
        ValueError: a path outside the workspace, an unreadable or non-3D image, or
            inconsistent contrasts / lesion settings.
    """
    if not input_paths:
        raise ValueError("input_paths needs at least one image (a T1w, optionally a FLAIR, ...)")
    if len(input_paths) > _MAX_CONTRASTS:
        raise ValueError(f"at most {_MAX_CONTRASTS} contrasts per run")
    ws = workspace_root()
    paths = [resolve_inside(p, "input_paths", ws) for p in input_paths]
    warnings: list[str] = []
    for p in paths:
        warnings += _check_image(p, "input image")
    names = _contrasts(paths, contrasts)
    pattern, lesion_warnings = _mask_pattern(names, lesion, lesion_mask_pattern)
    warnings += lesion_warnings
    subject_dir = _output_folder(output_dir, subject_id, paths[0], ws)
    threads, thread_warnings = _threads(threads)
    warnings += thread_warnings
    return {
        "kind": KIND,
        "input_paths": [str(p) for p in paths],
        "contrasts": names,
        "lesion": lesion,
        "lesion_mask_pattern": pattern,
        "subjects_dir": str(subject_dir.parent),
        "subject_id": subject_dir.name,
        "subject_dir": str(subject_dir),
        "threads": threads,
        "warnings": warnings,
        "job_id": _jobs.job_id_for(subject_dir),
        "registry": str(_jobs.registry(subject_dir.parent)),
    }


def prepare_samseg_long(
    timepoints: list[list[str]],
    output_dir: str | None = None,
    contrasts: list[str] | None = None,
    subject_id: str | None = None,
    lesion: bool = False,
    lesion_mask_pattern: list[int] | None = None,
    threads: int = 8,
    license_path: str | None = None,
) -> JsonDict:
    """Validate a run_samseg_long call and return the job request.

    Raises:
        LicenseMissingError / LicenseInvalidError: no usable FreeSurfer licence (the
            registration of the time points runs FreeSurfer's programs).
        FileNotFoundError: an input image does not exist.
        FileExistsError: the output folder already exists.
        ValueError: fewer than two time points, time points with different numbers of
            contrasts, a path outside the workspace, or an unreadable image.
    """
    if len(timepoints) < 2:
        raise ValueError(
            "run_samseg_long needs at least two time points (one list of images per "
            "session); for a single session use run_samseg."
        )
    if len(timepoints) > _MAX_TIMEPOINTS:
        raise ValueError(f"at most {_MAX_TIMEPOINTS} time points per run")
    n_modes = len(timepoints[0])
    if n_modes == 0 or any(len(tp) != n_modes for tp in timepoints):
        raise ValueError(
            "every time point needs the same contrasts in the same order (e.g. "
            "[[t1_1, flair_1], [t1_2, flair_2]])."
        )
    if n_modes > _MAX_CONTRASTS:
        raise ValueError(f"at most {_MAX_CONTRASTS} contrasts per time point")
    ws = workspace_root()
    paths = [[resolve_inside(p, "timepoints", ws) for p in tp] for tp in timepoints]
    flat = [p for tp in paths for p in tp]
    if len(set(flat)) != len(flat):
        raise ValueError("the same image appears twice; each time point needs its own scans")
    warnings: list[str] = []
    for p in flat:
        warnings += _check_image(p, "input image")
    names = _contrasts(paths[0], contrasts)
    pattern, lesion_warnings = _mask_pattern(names, lesion, lesion_mask_pattern)
    warnings += lesion_warnings
    subject_dir = _output_folder(output_dir, subject_id, paths[0][0], ws)
    threads, thread_warnings = _threads(threads)
    warnings += thread_warnings
    licence = find_license(license_path)
    return {
        "kind": KIND_LONG,
        "timepoints": [[str(p) for p in tp] for tp in paths],
        "contrasts": names,
        "lesion": lesion,
        "lesion_mask_pattern": pattern,
        "subjects_dir": str(subject_dir.parent),
        "subject_id": subject_dir.name,
        "subject_dir": str(subject_dir),
        "license_path": str(licence),
        "threads": threads,
        "warnings": warnings,
        "job_id": _jobs.job_id_for(subject_dir),
        "registry": str(_jobs.registry(subject_dir.parent)),
    }


def job_arguments(request: JsonDict) -> JsonDict:
    """The ``call run_samseg`` / ``call run_samseg_long`` arguments for a request."""
    args: JsonDict = {
        "output_dir": request["subjects_dir"],
        "contrasts": request["contrasts"],
        "subject_id": request["subject_id"],
        "lesion": request["lesion"],
        "lesion_mask_pattern": request["lesion_mask_pattern"],
        "threads": request["threads"],
    }
    if request["kind"] == KIND_LONG:
        return {
            "timepoints": request["timepoints"],
            **args,
            "license_path": request["license_path"],
        }
    return {"input_paths": request["input_paths"], **args}


# ── commands ────────────────────────────────────────────────────────────────────


def _lesion_args(request: JsonDict) -> list[str]:
    args: list[str] = []
    if request["lesion"]:
        args += [
            "--lesion",
            "--lesion-mask-pattern",
            *[str(v) for v in request["lesion_mask_pattern"]],
        ]
    # SAMSEG's advice: keep the pallidum out of the white-matter class with T2w/FLAIR.
    if any(n in _BRIGHT_LESION_CONTRASTS for n in request["contrasts"]):
        args.append("--pallidum-separate")
    return args


def samseg_command(request: JsonDict) -> list[str]:
    """The run_samseg command line for a validated cross-sectional request."""
    inputs: list[str] = list(request["input_paths"])
    cmd = [
        samseg_program("run_samseg"),
        "--input",
        *inputs,
        "--output",
        str(request["subject_dir"]),
        "--mode",
        *request["contrasts"],
        "--threads",
        str(request["threads"]),
    ]
    if len(inputs) > 1:
        cmd.append("--coregister")
    return cmd + _lesion_args(request)


def _preproc(request: JsonDict) -> Path:
    return Path(str(request["subject_dir"])) / "preproc"


def _tp(n: int) -> str:
    return f"tp{n + 1:03d}"


def resampled_inputs(request: JsonDict) -> list[list[str]]:
    """Each time point's contrasts, resampled into the base (what run_samseg_long reads)."""
    pre = _preproc(request)
    return [
        [str(pre / _tp(t) / f"{name}.base.mgz") for name in request["contrasts"]]
        for t in range(len(request["timepoints"]))
    ]


def long_steps(request: JsonDict) -> list[tuple[str, list[str]]]:
    """(step name, command) for a validated longitudinal request, in order.

    As FreeSurfer's samseg-long: the first contrast is each time point's reference;
    the others are registered to it (mri_coreg, rigid); mri_robust_template builds
    an unbiased base from the references (median, outlier sensitivity 4.685 and
    intensity scaling, as fsr-longpreproc); every contrast is resampled into the
    base (cubic); SAMSEG's longitudinal model then runs on the resampled time points.
    """
    pre = _preproc(request)
    threads = str(request["threads"])
    tps: list[list[str]] = request["timepoints"]
    names: list[str] = request["contrasts"]
    steps: list[tuple[str, list[str]]] = []
    for t, tp in enumerate(tps):
        for m in range(1, len(names)):
            steps.append(
                (
                    f"register {names[m]} to {names[0]} ({_tp(t)})",
                    [
                        "mri_coreg",
                        "--mov",
                        tp[m],
                        "--ref",
                        tp[0],
                        "--reg",
                        str(pre / _tp(t) / f"{names[m]}_to_{names[0]}.lta"),
                        "--dof",
                        "6",
                        "--threads",
                        threads,
                    ],
                )
            )
    steps.append(
        (
            "base template (mri_robust_template)",
            [
                "mri_robust_template",
                "--mov",
                *[tp[0] for tp in tps],
                "--lta",
                *[str(pre / _tp(t) / "to_base.lta") for t in range(len(tps))],
                "--template",
                str(pre / "base.mgz"),
                "--average",
                "1",
                "--sat",
                "4.685",
                # Intensity scaling between sessions, as fsr-longpreproc: without it the
                # registration of sessions from different scanners can fail outright.
                "--iscale",
                "--iscaleout",
                *[str(pre / _tp(t) / "to_base.scale") for t in range(len(tps))],
                "--allow-diff-vox-size",
            ],
        )
    )
    resampled = resampled_inputs(request)
    for t, tp in enumerate(tps):
        for m, name in enumerate(names):
            lta = str(pre / _tp(t) / "to_base.lta")
            if m > 0:
                combined = str(pre / _tp(t) / f"{name}_to_base.lta")
                steps.append(
                    (
                        f"combine registrations {name} ({_tp(t)})",
                        [
                            "mri_concatenate_lta",
                            str(pre / _tp(t) / f"{name}_to_{names[0]}.lta"),
                            lta,
                            combined,
                        ],
                    )
                )
                lta = combined
            steps.append(
                (
                    f"resample {name} into the base ({_tp(t)})",
                    [
                        "mri_vol2vol",
                        "--mov",
                        tp[m],
                        "--targ",
                        str(pre / "base.mgz"),
                        "--lta",
                        lta,
                        "--o",
                        resampled[t][m],
                        "--interp",
                        "cubic",
                    ],
                )
            )
    cmd = [samseg_program("run_samseg_long"), "--output", str(request["subject_dir"])]
    for tp in resampled:
        cmd += ["--timepoint", *tp]
    cmd += ["--mode", *names, "--threads", threads, *_lesion_args(request)]
    steps.append(("SAMSEG longitudinal", cmd))
    return steps


def samseg_env(base: dict[str, str], request: JsonDict) -> dict[str, str]:
    """The environment for SAMSEG's job steps.

    SAMSEG's ``bin/`` comes first on ``PATH``. The longitudinal job also gets
    FreeSurfer's environment with the licence path (its registration programs need
    it). The cross-sectional job gets only ``FREESURFER_HOME`` (SAMSEG then also
    writes a Talairach transform from fsaverage), never a licence.
    """
    threads = int(request["threads"])
    if request["kind"] == KIND_LONG:
        env = freesurfer_env(
            base,
            license_path=str(request["license_path"]),
            subjects_dir=str(request["subjects_dir"]),
            threads=threads,
        )
    else:
        env = dict(base)
        env.pop("FS_LICENSE", None)
        home = freesurfer_home()
        if (home / "subjects" / "fsaverage").is_dir():
            env["FREESURFER_HOME"] = str(home)
        env["OMP_NUM_THREADS"] = str(threads)
        env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(threads)
    env["PATH"] = f"{samseg_home() / 'bin'}{os.pathsep}{env.get('PATH', os.defpath)}"
    # TensorFlow (lesion model) on the CPU, quietly; the GPU stays with the other tools.
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    return env


def job_steps(request: JsonDict) -> list[tuple[str, list[str]]]:
    """(step name, command) pairs the job runs for a validated request."""
    if request["kind"] == KIND_LONG:
        pre = _preproc(request)
        for t in range(len(request["timepoints"])):
            (pre / _tp(t)).mkdir(parents=True, exist_ok=True)
        return long_steps(request)
    return [("SAMSEG", samseg_command(request))]


# ── progress ────────────────────────────────────────────────────────────────────


def stats_files(subject_dir: Path, kind: str, n_timepoints: int | None = None) -> list[Path]:
    """The samseg.stats files a finished run has (one, or one per time point)."""
    if kind == KIND_LONG:
        n = n_timepoints if n_timepoints else len(list(subject_dir.glob("tp[0-9][0-9][0-9]")))
        return [subject_dir / _tp(t) / "samseg.stats" for t in range(n)]
    return [subject_dir / "samseg.stats"]


def progress(state: JsonDict | None, subject_dir: Path) -> JsonDict:
    """What SAMSEG's files say about a run (as ``_jobs.fs_progress``; no percentage)."""
    kind = str(state.get("kind")) if state else KIND
    request: JsonDict = state.get("request", {}) if state else {}
    n = len(request.get("timepoints", [])) or None
    files = stats_files(subject_dir, kind, n)
    done = bool(files) and all(f.is_file() for f in files)
    return {
        "fs_status": "done" if done else ("not started" if not subject_dir.exists() else "running"),
        "current_step": (state.get("step") if state else None) or None,
        "steps_done": None,
        "fraction": 1.0 if done else None,
        "runtime_hours": None,
        "error_lines": [],
    }


def errors(log_path: Path, limit: int = 6) -> list[str]:
    """SAMSEG's own error lines at the end of the job log (Python or FreeSurfer)."""
    text = _jobs.read_tail(log_path, 20000)
    hits = [
        ln.strip()
        for ln in text.splitlines()
        if re.search(r"(Error|ERROR|error:|Traceback|Killed)", ln)
    ]
    return hits[-limit:]


# ── reading the results ─────────────────────────────────────────────────────────


def read_samseg_stats(path: Path) -> list[tuple[str, float, str]]:
    """``(structure, value, unit)`` for each ``# Measure`` line of samseg.stats, in order.

    SAMSEG writes ``# Measure <name>, <value>, <unit>`` (three fields, unlike
    mri_segstats' five). The first line is ``Intra-Cranial`` (sbTIV).

    Raises:
        FileNotFoundError: no such file.
        ValueError: no measure line in it.
    """
    rows: list[tuple[str, float, str]] = []
    with path.open(errors="replace") as fh:
        for raw in fh:
            if not raw.startswith("# Measure "):
                continue
            fields = [f.strip() for f in raw[len("# Measure ") :].split(",")]
            if len(fields) != 3:
                continue
            try:
                rows.append((fields[0], float(fields[1]), fields[2]))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"{path} has no '# Measure' lines; not a SAMSEG stats file")
    return rows


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _stats_folder(run: Path, ws: Path | None) -> Path | None:
    """Where a run's tables go when the user named no folder (``None``: the default).

    The default is the run folder's own folders under ``results/medmcp/neuro-core/``
    (MedMCP's file convention for one case's results). A run that already lies there
    (run_samseg's default) gets its tables beside it instead of under a second
    ``results/medmcp/neuro-core/`` inside the first.
    """
    in_results = (_outputs.results_root(ws) / STACK).resolve()
    return run.parent if run.resolve().is_relative_to(in_results) else None


def samseg_stats(samseg_dir: str, output_dir: str | None = None) -> JsonDict:
    """Read the volumes, intracranial volume (sbTIV) and lesion volume of a finished SAMSEG run.

    Reads SAMSEG's own ``samseg.stats`` (every structure's volume in mm3, first the
    intracranial volume sbTIV) and writes two CSV files: every structure per time
    point, and a summary per time point (sbTIV, lesion volume when lesions were
    segmented). Numbers are SAMSEG's, unchanged.

    Args:
        samseg_dir: The run's folder (absolute path): ``subject_dir`` of run_samseg or
            run_samseg_long, with the run finished.
        output_dir: A folder the user asked for (in the workspace); used as given.
            Leave empty for ``<workspace>/results/medmcp/neuro-core/<the run folder's
            folders>/``, or, for a run that is already in the results (run_samseg's
            default), the folder the run lies in.

    The files are named after the run (``<run>_samseg_volumes.csv``,
    ``<run>_samseg_summary.csv``), each with a ``.json`` sidecar (MedMCP's file
    convention). The run's folder itself is not touched.

    Returns:
        ``volumes_csv`` (timepoint, structure, volume_mm3) and ``summary_csv``
        (timepoint, sbtiv_mm3, lesion_volume_mm3), their ``sidecar_paths``,
        ``timepoints`` with each time point's sbTIV and lesion volume, and
        ``volumes_mm3`` with every structure's volume (for a longitudinal run, per time
        point).
    """
    ws = workspace_root()
    run = resolve_inside(samseg_dir, "samseg_dir", ws)
    if (run / "samseg.stats").is_file():
        labels, files = ["cross-sectional"], [run / "samseg.stats"]
    else:
        tps = sorted(p for p in run.glob("tp[0-9][0-9][0-9]") if p.is_dir())
        labels, files = [p.name for p in tps], [p / "samseg.stats" for p in tps]
    missing = [str(f) for f in files if not f.is_file()]
    if not files or missing:
        raise FileNotFoundError(
            f"{run} has no {'samseg.stats' if not files else ', '.join(missing)}: SAMSEG has "
            "not finished here (check recon_all_status), or it is not a SAMSEG output folder."
        )
    out_dir = resolve_inside(output_dir, "output_dir", ws) if output_dir else None
    folder = out_dir if out_dir is not None else _stats_folder(run, ws)

    volume_rows: list[list[Any]] = []
    summary_rows: list[list[Any]] = []
    per_tp: list[JsonDict] = []
    volumes: dict[str, dict[str, float]] = {}
    lesions_seen = False
    for label, f in zip(labels, files, strict=True):
        measures = read_samseg_stats(f)
        values = {name: value for name, value, _ in measures}
        for name, value, unit in measures:
            if name != SBTIV_MEASURE and unit == "mm^3":
                volume_rows.append([label, name, value])
        lesion = values.get(LESION_STRUCTURE)
        lesions_seen = lesions_seen or lesion is not None
        summary_rows.append([label, values.get(SBTIV_MEASURE), lesion])
        per_tp.append(
            {
                "timepoint": label,
                "sbtiv_mm3": values.get(SBTIV_MEASURE),
                "lesion_volume_mm3": lesion,
            }
        )
        volumes[label] = {n: v for n, v, u in measures if n != SBTIV_MEASURE and u == "mm^3"}
    volumes_csv = _outputs.result_path(
        STACK, "samseg_volumes", ".csv", source=run, output_dir=folder
    )
    _write_csv(volumes_csv, ["timepoint", "structure", "volume_mm3"], volume_rows)
    summary_csv = _outputs.result_path(
        STACK, "samseg_summary", ".csv", source=run, output_dir=folder
    )
    _write_csv(summary_csv, ["timepoint", "sbtiv_mm3", "lesion_volume_mm3"], summary_rows)
    sources = [str(f) for f in files]
    sidecars = [
        sidecar(volumes_csv, "samseg_stats", sources),
        sidecar(summary_csv, "samseg_stats", sources),
    ]

    longitudinal = labels != ["cross-sectional"]
    return {
        "samseg_dir": str(run),
        "longitudinal": longitudinal,
        "volumes_csv": str(volumes_csv),
        "summary_csv": str(summary_csv),
        "sidecar_paths": sidecars,
        "timepoints": per_tp,
        "volumes_mm3": volumes if longitudinal else volumes[labels[0]],
        "_render": (
            "DISPLAY RULES:\n"
            "1. sbTIV per time point (mm3; also in litres, divided by 10^6) from "
            "'timepoints'; lesion_volume_mm3 too when it is not null (lesion mode).\n"
            "2. If the user asked about specific structures, their volumes from "
            "'volumes_mm3' (SAMSEG's names, e.g. Left-Hippocampus); for a longitudinal "
            "run, per time point in order.\n"
            "3. The CSV paths.\n"
            "Report numbers as given (SAMSEG's own values, posterior-weighted volumes); do "
            "not recompute them. sbTIV is SAMSEG's intracranial volume: use it, not "
            "FastSurfer's BrainSegVol, to normalise for head size. Say once: "
            + RESEARCH_NOTE
            + "\nNEXT ACTION: Offer to normalise structure volumes by sbTIV or to compare "
            "time points (with the stats tools if available)."
        ),
    }


# ── the tools ───────────────────────────────────────────────────────────────────


def _not_started(status: str, message: str, render: str, **extra: Any) -> JsonDict:
    return {
        "status": status,
        "job_id": None,
        "subject_dir": None,
        "command": None,
        "threads": None,
        "warnings": [],
        "log": None,
        "error": message if status.startswith("licence") else None,
        "note": message,
        "_render": render,
        **extra,
    }


def _start(request: JsonDict, tool: str) -> JsonDict:
    """Hand a validated request to the core as a job, or start it here."""
    from medmcp_neuro_core.tools.freesurfer.recon import (
        JOB_NOTE,
        SESSION_WARNING,
        SLOT_REFUSAL_HINT,
        WAITING,
        core_runs_jobs,
        launch_job,
        slot_busy_note,
        watch_startup,
    )

    pipeline = PIPELINES[str(request["kind"])]
    reg = Path(str(request["registry"]))
    jdir = _jobs.job_dir(reg, str(request["job_id"]))
    current = _jobs.read_state(jdir)
    if current is not None and _jobs.effective_status(current) in _jobs.ACTIVE:
        raise RuntimeError(
            f"{pipeline} for {request['subject_id']} is already running (job "
            f"{request['job_id']}); use recon_all_status to follow it."
        )
    as_job = core_runs_jobs()
    if as_job:
        holder = _jobs.slot_holder(reg, exclude=str(request["job_id"]))
        if holder is not None:
            note = slot_busy_note(_jobs.describe_job(holder), pipeline)
            return _not_started(
                WAITING,
                note,
                "DISPLAY RULES:\n"
                f"{pipeline} was NOT started because another background job is running. "
                "Tell the user this note in plain words: " + note + "\n"
                "NEXT ACTION: Offer to check the running job (recon_all_status with "
                "running_job.job_id) and to make retry_call again once it is done. Do not "
                "poll in a loop unless the user asks you to wait.",
                subject_dir=str(request["subject_dir"]),
                warnings=list(request["warnings"]),
                running_job=_jobs.describe_job(holder),
                retry_call={"tool": tool, "arguments": job_arguments(request)},
            )
    Path(str(request["subjects_dir"])).mkdir(parents=True, exist_ok=True)
    if as_job:
        seen: JsonDict = {"status": "requested", "error": None}
    else:
        proc = launch_job(request, tool, job_arguments(request))
        seen = watch_startup(request, proc)

    common = (
        "Report: job_id, subject_dir and threads. If 'warnings' is non-empty, show each "
        "warning FIRST.\n"
    )
    nxt = (
        "NEXT ACTION: Tell the user they can ask for progress at any time "
        "(recon_all_status with the job_id), also from a new chat, and that samseg_stats "
        "reads the volumes and sbTIV once it is done. Do not poll in a loop unless the "
        "user asks you to wait."
    )
    if as_job:
        render = (
            "DISPLAY RULES:\n" + common + "Look at medmcp_job: only if it says started: "
            f"true was {pipeline} started. Then say so and repeat this note verbatim: "
            + JOB_NOTE
            + "\nIf medmcp_job does not say started: true, nothing was started; say that "
            "plainly.\n" + SLOT_REFUSAL_HINT + "\nMention once: " + RESEARCH_NOTE + "\n" + nxt
        )
        note = JOB_NOTE
    else:
        render = (
            "DISPLAY RULES:\n" + common + "If status is failed, show error and stop. "
            f"Otherwise say {pipeline} was started in the background and repeat this note "
            "verbatim: " + SESSION_WARNING + "\nMention once: " + RESEARCH_NOTE + "\n" + nxt
        )
        note = SESSION_WARNING
    steps = job_steps(request) if request["kind"] == KIND else long_steps(request)
    result: JsonDict = {
        "status": str(seen["status"]),
        "job_id": str(request["job_id"]),
        "subject_dir": str(request["subject_dir"]),
        "command": " ".join(steps[-1][1]),
        "threads": int(request["threads"]),
        "contrasts": list(request["contrasts"]),
        "lesion_mask_pattern": request["lesion_mask_pattern"],
        "warnings": list(request["warnings"]),
        "log": str(jdir / _jobs.LOG_FILE),
        "error": str(seen["error"]) if seen.get("error") else None,
        "note": note + " " + TIME_NOTE,
        "_render": render,
    }
    if as_job:
        result["medmcp_job"] = {"name": f"{pipeline} {request['subject_id']}"}
    return result


def run_samseg(
    input_paths: list[str],
    output_dir: str | None = None,
    contrasts: list[str] | None = None,
    subject_id: str | None = None,
    lesion: bool = False,
    lesion_mask_pattern: list[int] | None = None,
    threads: int = 8,
) -> JsonDict:
    """Start SAMSEG whole-brain segmentation of one session, in the background.

    SAMSEG (FreeSurfer's Sequence-Adaptive Multimodal SEGmentation) segments about
    40 structures from one or more contrasts of any MRI sequence, and estimates the
    intracranial volume (sbTIV) from the segmentation. With ``lesion=True`` it also
    segments white-matter lesions (MS); use a T1w and a FLAIR of the same session.
    Takes a few minutes (15 to 50 with lesions); returns at once with a ``job_id``
    for recon_all_status. Read the results with samseg_stats when it is done. Needs
    no FreeSurfer licence. For many scans use segment_brain_batch(method="samseg"):
    one job for all of them, one volumes table.

    Args:
        input_paths: The images of one session (absolute paths, NIfTI or MGZ), the
            first one the reference (usually the T1w), e.g. [t1w, flair]. SAMSEG
            co-registers the others to the first.
        output_dir: A folder the user asked for, in the workspace (absolute path); used
            as given, created if missing. Leave empty for
            ``results/medmcp/neuro-core/<the first image's folders>/samseg/``. The run
            goes to ``<output_dir>/<subject_id>/`` in SAMSEG's own layout.
        contrasts: One name per image, e.g. ['t1w', 'flair']. Default: from the file
            names (t1w, t2w, flair, pd), else mode01, mode02, ...
        subject_id: Name of the run's folder. Default: from the first file name. Must
            not exist yet.
        lesion: Also segment white-matter lesions (SAMSEG's lesion model).
        lesion_mask_pattern: With lesion=True, one value per image: 1 = lesions are
            brighter than cortex in it, -1 = darker, 0 = no constraint. Default: 1 for
            FLAIR and T2w, 0 for the others ([0, 1] for T1w + FLAIR).
        threads: CPU threads (default 8).

    Returns:
        ``status`` (``requested`` when MedMCP runs the job, else ``starting`` /
        ``running`` / ``failed``; ``waiting_for_job_slot`` when another job is
        running), ``job_id``, ``subject_dir``, the SAMSEG ``command``, the
        ``contrasts`` and ``lesion_mask_pattern`` used, input ``warnings`` and a
        ``note``.
    """
    request = prepare_samseg(
        input_paths, output_dir, contrasts, subject_id, lesion, lesion_mask_pattern, threads
    )
    return _start(request, "run_samseg")


def run_samseg_long(
    timepoints: list[list[str]],
    output_dir: str | None = None,
    contrasts: list[str] | None = None,
    subject_id: str | None = None,
    lesion: bool = False,
    lesion_mask_pattern: list[int] | None = None,
    threads: int = 8,
    license_path: str | None = None,
) -> JsonDict:
    """Start longitudinal SAMSEG on two or more sessions of one person, in the background.

    Registers the sessions to an unbiased base (FreeSurfer's mri_robust_template),
    then segments all of them jointly with SAMSEG's longitudinal model, which gives
    more consistent volumes over time than separate runs: use it for brain-volume
    change. With ``lesion=True`` it also segments white-matter lesions at each time
    point. Takes about an hour for two or three time points; returns at once with a ``job_id``
    for recon_all_status. Read the results with samseg_stats when it is done.

    Needs the user's FreeSurfer licence file (the registration runs FreeSurfer's
    programs), by default at ``<workspace>/.medmcp-workspace/licenses/freesurfer.txt``
    (licence_status checks it without starting anything: check, do not assume it is
    missing). When it cannot be used nothing is started and ``status`` is
    ``licence_required`` or ``licence_invalid``. Pass the licence path as it is: never
    copy, move, chmod, open or print the file. For many subjects use
    segment_brain_batch(method="samseg_long"): one job, one run per subject.

    Args:
        timepoints: One list of images per session, in time order, each with the
            same contrasts in the same order, e.g. [[t1_1, flair_1], [t1_2, flair_2]]
            (absolute paths, NIfTI or MGZ; the first image of each session is its
            reference).
        output_dir: A folder the user asked for, in the workspace (absolute path); used
            as given, created if missing. Leave empty for
            ``results/medmcp/neuro-core/<the first image's folders>/samseg/``. The run
            goes to ``<output_dir>/<subject_id>/tp001``, ``tp002``... (SAMSEG's layout).
        contrasts: One name per image of a session, e.g. ['t1w', 'flair']. Default:
            from the first session's file names.
        subject_id: Name of the run's folder. Default: from the first file name. Must
            not exist yet.
        lesion: Also segment white-matter lesions.
        lesion_mask_pattern: As in run_samseg (default 1 for FLAIR and T2w, else 0).
        threads: CPU threads (default 8).
        license_path: The FreeSurfer licence file, if not at the default location.
            Must be inside the workspace; pass the path as it is.

    Returns:
        As run_samseg; also ``licence_required`` / ``licence_invalid`` when nothing
        was started for want of a usable licence.
    """
    from medmcp_neuro_core.tools.freesurfer._license import LicenseError

    try:
        request = prepare_samseg_long(
            timepoints,
            output_dir,
            contrasts,
            subject_id,
            lesion,
            lesion_mask_pattern,
            threads,
            license_path,
        )
    except LicenseError as exc:
        message = str(exc)
        return _not_started(
            exc.status,
            message,
            "DISPLAY RULES:\n"
            "Longitudinal SAMSEG was NOT started: its registration step runs FreeSurfer's "
            "programs, which need the user's licence file. Tell the user exactly this, in "
            "plain words: " + message + "\n"
            "Do not ask the user to paste the licence into the chat. Never copy, move, "
            "chmod, open or print the licence file yourself.\n"
            "NEXT ACTION: Wait for the user to fix the file, then call run_samseg_long "
            "again with the same arguments. (Cross-sectional run_samseg per session needs "
            "no licence, but gives less consistent volumes over time.)",
        )
    return _start(request, "run_samseg_long")
