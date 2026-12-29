"""Brain segmentation over many scans, as one background job.

``segment_brain_batch`` takes the scans (a confirmed selection, a table or a list),
checks them and starts one background job that segments them one after the other:

- ``method="fastsurfer"``: FastSurfer's segmentation per scan (as segment_brain);
- ``method="samseg"``: cross-sectional SAMSEG per scan (as run_samseg, T1w only),
  with the intracranial volume sbTIV;
- ``method="samseg_long"``: longitudinal SAMSEG per subject over all of its sessions
  (as run_samseg_long; needs the FreeSurfer licence for its registration step);
- ``method="synthseg"``: SynthSeg-robust per scan (as run_synthseg), for scans of any
  contrast and resolution, with total intracranial volume; on the GPU when one has
  enough free memory, else on the CPU.

Where the job runs is the same as for the other background runs (see
:mod:`medmcp_neuro_core.tools.freesurfer.recon`): with a core that runs stack jobs the
tool answers with a ``medmcp_job`` request (one approval for the whole batch);
otherwise the job is a detached process in this container.

Each case (a scan, or a subject for ``samseg_long``) runs in a child process of its
own into ``<output_dir>/<case_id>/`` and ends with a ``case.json`` record (done or
failed, with the reason). A failing case is recorded and the batch goes on. Calling
the tool again with the same arguments continues: finished cases are skipped, failed
ones are tried again. ``<output_dir>/brain_volumes.csv`` (one row per scan: ids,
status, sbTIV or BrainSegVol, every structure's volume, the label map as ``.mgz`` and
as NIfTI, the image to QC it against) is rewritten as cases finish, with a ``.json``
sidecar (MedMCP's file convention). The batch's folder is one the user names (a
group's results); FastSurfer's files per case follow segment_brain's naming inside
``<case_id>/``, SAMSEG's keep SAMSEG's layout in ``<case_id>/samseg[_long]/``. The job
record is workspace state (``.medmcp-workspace/jobs/freesurfer/``).
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal, cast

from medmcp_neuro_core import _outputs
from medmcp_neuro_core.tools import _cases
from medmcp_neuro_core.tools._neuro import STACK
from medmcp_neuro_core.tools.freesurfer import _jobs
from medmcp_neuro_core.tools.freesurfer._workspace import resolve_inside, workspace_root

JsonDict = dict[str, Any]
Method = Literal["fastsurfer", "samseg", "samseg_long", "synthseg"]
METHODS: tuple[str, ...] = ("fastsurfer", "samseg", "samseg_long", "synthseg")
TOOL = "segment_brain_batch"

SUMMARY_FILE = "brain_volumes.csv"
CASE_RECORD = "case.json"
# The validated request, written by the job for its per-case child processes.
REQUEST_FILE = "request.json"
SAMSEG_DIR = {"samseg": "samseg", "samseg_long": "samseg_long"}
_SUFFIXES = (".nii.gz", ".nii", ".mgz", ".mgh")
_MAX_TIMEPOINTS = 10

# Minutes per scan, measured on this stack's reference machine (DGX Spark, GB10 GPU
# shared with other work, 8 threads; T1w of about 1 mm, see the README's Validation
# sections): FastSurfer 48 s, SAMSEG 105-113 s per scan, longitudinal SAMSEG 9.2 min for
# a subject with two sessions. Rough: scans and CPUs vary.
# SynthSeg (robust, FreeSurfer's bert, RTX A6000 workstation): 30 s on a GPU with
# about 34 GB free, 2.5 min on the CPU with 8 threads; the estimate takes the CPU.
MINUTES_PER_SCAN = {"fastsurfer": 1.0, "samseg": 2.0, "samseg_long": 5.0, "synthseg": 2.5}
TIME_NOTE = {
    "fastsurfer": "FastSurfer takes about 1 min per scan on the GPU.",
    "samseg": "SAMSEG (T1w) takes about 2 min per scan with 8 threads.",
    "samseg_long": (
        "Longitudinal SAMSEG takes about 10 min per subject with two T1w sessions "
        "(8 threads), about 5 min more per further session."
    ),
    "synthseg": (
        "SynthSeg takes about 30 s per scan on a GPU with about 34 GB free, about 2.5 min "
        "on the CPU (8 threads); the estimate assumes the CPU."
    ),
}

FIXED_COLUMNS = [
    "case_id",
    "collection",
    "subject_id",
    "session_id",
    "timepoint",
    "status",
    "method",
    "sbtiv_mm3",
    "brain_seg_vol_mm3",
]
TAIL_COLUMNS = [
    "seg",
    "seg_nifti",
    "qc_image",
    "image",
    "volumes_csv",
    "device",
    "seconds",
    "warnings",
    "error",
]

JOB_NOTE = (
    "MedMCP runs this as one background job in a container of its own. It keeps running "
    "when this chat is idle or closed and when MedMCP restarts, until every case is done "
    "or it is stopped (stop_brain_batch, or Stop in the Tool stacks window)."
)
SESSION_NOTE = (
    "This runs in the background inside the neuro tool container, which MedMCP removes "
    "about two minutes after the last neuro tool call: it only keeps running while "
    "brain_batch_status is called now and then. Finished cases are kept; calling "
    "segment_brain_batch again with the same arguments continues with the rest."
)
RESEARCH_NOTE = (
    "FastSurfer, SAMSEG and SynthSeg are research software, not approved for clinical use; "
    "their volumes are not a diagnosis."
)


# ── the request ─────────────────────────────────────────────────────────────────


def _settings(method: str) -> JsonDict:
    """What makes two runs of a case comparable (a finished case is reused only if equal)."""
    return {"method": method}


def _image_problem(path: str, ws: Path | None) -> str | None:
    """Why an input image cannot be used, or None."""
    try:
        p = resolve_inside(path, "image", ws)
    except ValueError as exc:
        return str(exc)
    if not p.is_file():
        return f"image not found: {p}"
    if not p.name.lower().endswith(_SUFFIXES):
        return f"not a NIfTI or MGZ image: {p.name}"
    return None


def read_case(case_dir: Path) -> JsonDict | None:
    """A case's ``case.json``, or None."""
    try:
        data: object = json.loads((case_dir / CASE_RECORD).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return cast("JsonDict", data) if isinstance(data, dict) else None


def fingerprint(path: str) -> JsonDict:
    """What identifies an input file: resolved path, size, mtime_ns and sha256.

    Hashing a T1w (5-25 MB compressed) takes milliseconds, so every input is hashed.
    """
    p = Path(path).resolve()
    st = p.stat()
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return {
        "path": str(p),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def _same_input(old: JsonDict, path: str) -> bool:
    """Whether *path* is still the input recorded as *old* (path, size, then content)."""
    try:
        p = Path(path).resolve()
        st = p.stat()
    except OSError:
        return False
    if str(p) != old.get("path") or st.st_size != old.get("size"):
        return False
    if st.st_mtime_ns == old.get("mtime_ns"):
        return True
    # Rewritten or touched: the same content still counts as unchanged.
    return fingerprint(path)["sha256"] == old.get("sha256")


def inputs_changed(rec: JsonDict, case: JsonDict) -> bool:
    """Whether the case's input images differ from those its record was made from."""
    old: list[JsonDict] = list(rec.get("inputs") or [])
    images = _scan_images(case)
    if len(old) != len(images):
        return True
    return not all(_same_input(o, i) for o, i in zip(old, images, strict=True))


def case_state(case_dir: Path, settings: JsonDict, case: JsonDict) -> str:
    """``done`` (reuse it), ``inputs_changed`` (done from other inputs: run again) or ``to_run``."""
    rec = read_case(case_dir)
    if not rec or rec.get("status") != "done" or rec.get("settings") != settings:
        return "to_run"
    rows: list[JsonDict] = list(rec.get("rows") or [])
    if not rows or not all(r.get("seg") and Path(str(r["seg"])).is_file() for r in rows):
        return "to_run"
    return "inputs_changed" if inputs_changed(rec, case) else "done"


def case_done(case_dir: Path, settings: JsonDict, case: JsonDict) -> bool:
    """Whether the case finished with these settings from these unchanged inputs."""
    return case_state(case_dir, settings, case) == "done"


def _scan_images(case: JsonDict) -> list[str]:
    sessions: list[JsonDict] = list(case.get("sessions") or [])
    return [str(s.get("image")) for s in sessions] if sessions else [str(case.get("image"))]


def job_id_for(output_dir: Path) -> str:
    """Deterministic job id for one output folder, so a re-run finds the same record."""
    digest = hashlib.sha1(str(output_dir).encode()).hexdigest()[:8]
    return f"brainbatch-{_cases.clean_id(output_dir.name)[:40]}-{digest}"


def prepare_brain_batch(
    output_dir: str,
    cases_path: str | None = None,
    cases: list[dict[str, Any]] | None = None,
    method: Method = "fastsurfer",
    role: str | None = None,
    subject_column: str | None = None,
    session_column: str | None = None,
    image_column: str | None = None,
    device: str = "auto",
    threads: int = 8,
    force: bool = False,
    license_path: str | None = None,
) -> JsonDict:
    """Validate a segment_brain_batch call and return the job request.

    Shared by the tool and the job entrypoint, so the job refuses what the tool refuses.

    Raises:
        LicenseMissingError / LicenseInvalidError: ``samseg_long`` without a usable
            FreeSurfer licence.
        ValueError: A path outside the workspace, an unknown method or device, columns
            or roles that cannot be found, or an output folder holding cases finished
            with another method.
        FileNotFoundError: The cases table does not exist.
    """
    from medmcp_neuro_core.tools.freesurfer._license import find_license
    from medmcp_neuro_core.tools.freesurfer.recon import available_threads

    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if device not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError("device must be 'auto', 'cuda', 'mps' or 'cpu'")
    if threads < 1:
        raise ValueError("threads must be at least 1")
    threads = min(threads, available_threads())
    ws = workspace_root()
    out = resolve_inside(output_dir, "output_dir", ws)
    if out.exists() and not out.is_dir():
        raise ValueError(f"output_dir {out} exists and is not a folder")
    table = resolve_inside(cases_path, "cases_path", ws) if cases_path else None
    found = _cases.find_scans(
        cases_path=table,
        cases=cases,
        role=role,
        subject_column=subject_column,
        session_column=session_column,
        image_column=image_column,
    )
    problems = [dict(p) for p in found.problems]
    scans: list[_cases.Scan] = []
    for scan in found.scans:
        why = _image_problem(scan.image, ws)
        if why:
            problems.append({"case_id": scan.case_id, "reason": why})
        else:
            scans.append(scan)
    runnable: list[JsonDict] = []
    if method == "samseg_long":
        for subject, members in _cases.by_subject(scans).items():
            if len(members) < 2:
                problems.append(
                    {
                        "case_id": subject,
                        "reason": "one session only; longitudinal SAMSEG needs two or more "
                        "(run method='samseg' for single sessions, in another output_dir)",
                    }
                )
                continue
            if len(members) > _MAX_TIMEPOINTS:
                problems.append(
                    {"case_id": subject, "reason": f"more than {_MAX_TIMEPOINTS} sessions"}
                )
                continue
            if len({m.image for m in members}) != len(members):
                problems.append({"case_id": subject, "reason": "the same image in two sessions"})
                continue
            runnable.append(
                {
                    "case_id": subject,
                    "subject_id": members[0].subject_id,
                    "collection": members[0].collection,
                    "sessions": [m.as_dict() for m in members],
                }
            )
    else:
        runnable = [s.as_dict() for s in scans]
    settings = _settings(method)
    other = [
        str(c["case_id"])
        for c in runnable
        if (rec := read_case(out / str(c["case_id"]))) is not None
        and rec.get("status") == "done"
        and rec.get("settings") != settings
    ]
    if other:
        raise ValueError(
            f"{out} holds {len(other)} case(s) finished with another method (e.g. "
            f"{other[0]}); choose another output_dir so the batch is one method"
        )
    licence = str(find_license(license_path)) if method == "samseg_long" else None
    states = {str(c["case_id"]): case_state(out / str(c["case_id"]), settings, c) for c in runnable}
    done = [k for k, v in states.items() if v == "done"]
    changed = [k for k, v in states.items() if v == "inputs_changed"]
    return {
        "kind": _jobs.BATCH_KIND,
        "output_dir": str(out),
        "source": found.source,
        "method": method,
        "settings": settings,
        "device": device,
        "threads": threads,
        "force": force,
        "license_path": licence,
        "cases": runnable,
        "problems": problems,
        "already_done": done,
        "inputs_changed": changed,
        "job_id": job_id_for(out),
        "registry": str(_jobs.registry(out)),
    }


# ── one case (runs in its own process, see medmcp_neuro_core.job) ─────────────────


def _read_volumes_csv(path: Path) -> tuple[dict[str, float], float | None]:
    """(structure -> mm3, BrainSegVol) from segment_brain's volumes CSV."""
    volumes: dict[str, float] = {}
    brain: float | None = None
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                value = float(row["volume_mm3"])
            except (KeyError, TypeError, ValueError):
                continue
            if row.get("structure") == "BrainSegVol":
                brain = value
            elif row.get("structure"):
                volumes[str(row["structure"])] = value
    return volumes, brain


def _samseg_measures(stats: Path) -> tuple[dict[str, float], float | None]:
    """(structure -> mm3, sbTIV) from SAMSEG's samseg.stats."""
    from medmcp_neuro_core.tools.freesurfer.samseg import SBTIV_MEASURE, read_samseg_stats

    rows = read_samseg_stats(stats)
    sbtiv = next((v for n, v, _ in rows if n == SBTIV_MEASURE), None)
    return {n: v for n, v, u in rows if n != SBTIV_MEASURE and u == "mm^3"}, sbtiv


def _run_steps(steps: list[tuple[str, list[str]]], env: dict[str, str], cwd: Path) -> None:
    """Run each program in turn (output to this process's log).

    Raises:
        RuntimeError: a program is missing or exits non-zero.
    """
    for name, cmd in steps:
        print(f"[medmcp-neuro-core] {name}: {' '.join(cmd)}", flush=True)
        if shutil.which(cmd[0], path=env.get("PATH")) is None:
            raise RuntimeError(
                f"{cmd[0]} is not installed here. The medmcp-neuro-core image has it."
            )
        code = subprocess.run(
            cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, check=False
        ).returncode
        if code != 0:
            raise RuntimeError(f"{name} exited with code {code} (details in the job log)")


def _run_fastsurfer(
    request: JsonDict, case: JsonDict, case_dir: Path
) -> tuple[list[JsonDict], JsonDict]:
    from medmcp_neuro_core.tools.segmentation import segment_brain

    res = segment_brain(
        Path(str(case["image"])),
        output_dir=case_dir,
        device=request["device"],
        threads=int(request["threads"]),
        force=bool(request["force"]),
    )
    volumes, brain = _read_volumes_csv(Path(res["volumes_path"]))
    row: JsonDict = {
        "case_id": case["case_id"],
        "session_id": case.get("session_id", ""),
        "timepoint": "",
        "volumes": volumes,
        "brain_seg_vol_mm3": brain,
        "sbtiv_mm3": None,
        "seg": res["seg_path"],
        "seg_nifti": res["seg_nifti_path"],
        "qc_image": str(case["image"]),
        "image": str(case["image"]),
        "volumes_csv": res["volumes_path"],
    }
    return [row], {"device": res["device"], "warnings": list(res["warnings"])}


def _run_samseg(
    request: JsonDict, case: JsonDict, case_dir: Path
) -> tuple[list[JsonDict], JsonDict]:
    from medmcp_neuro_core.tools._neuro import image_to_nifti, labels_to_nifti
    from medmcp_neuro_core.tools.freesurfer import samseg

    long = request["method"] == "samseg_long"
    name = SAMSEG_DIR[str(request["method"])]
    # A folder left by an earlier, unfinished attempt at this case: SAMSEG starts afresh.
    shutil.rmtree(case_dir / name, ignore_errors=True)
    if long:
        sessions: list[JsonDict] = list(case["sessions"])
        req = samseg.prepare_samseg_long(
            [[str(s["image"])] for s in sessions],
            str(case_dir),
            contrasts=["t1w"],
            subject_id=name,
            threads=int(request["threads"]),
            license_path=request["license_path"],
        )
    else:
        sessions = [case]
        req = samseg.prepare_samseg(
            [str(case["image"])],
            str(case_dir),
            contrasts=["t1w"],
            subject_id=name,
            threads=int(request["threads"]),
        )
    for warning in req["warnings"]:
        print(f"[medmcp-neuro-core] input warning: {warning}", flush=True)
    env = samseg.samseg_env(dict(os.environ), req)
    _run_steps(samseg.job_steps(req), env, case_dir)
    subject_dir = Path(str(req["subject_dir"]))
    rows: list[JsonDict] = []
    resampled = samseg.resampled_inputs(req) if long else []
    for t, session in enumerate(sessions):
        tp = f"tp{t + 1:03d}" if long else ""
        folder = subject_dir / tp if long else subject_dir
        volumes, sbtiv = _samseg_measures(folder / "samseg.stats")
        seg = folder / "seg.mgz"
        seg_nifti = labels_to_nifti(seg, folder / "seg.nii.gz")
        if long:
            # The time point's image as SAMSEG saw it: resampled into the base space.
            qc_image = str(image_to_nifti(Path(resampled[t][0]), folder / "t1w.base.nii.gz"))
        else:
            qc_image = str(session["image"])
        rows.append(
            {
                "case_id": session["case_id"],
                "session_id": session.get("session_id", ""),
                "timepoint": tp,
                "volumes": volumes,
                "brain_seg_vol_mm3": None,
                "sbtiv_mm3": sbtiv,
                "seg": str(seg),
                "seg_nifti": str(seg_nifti),
                "qc_image": qc_image,
                "image": str(session["image"]),
                "volumes_csv": str(folder / "samseg.stats"),
            }
        )
    return rows, {"device": "cpu", "warnings": list(req["warnings"])}


def _run_synthseg(
    request: JsonDict, case: JsonDict, case_dir: Path
) -> tuple[list[JsonDict], JsonDict]:
    from medmcp_neuro_core.tools.freesurfer.synth import run_synthseg

    image = Path(str(case["image"]))
    device = str(request["device"])
    res = run_synthseg(
        image,
        output_dir=case_dir,
        device=device if device in ("auto", "cuda", "cpu") else "auto",  # type: ignore[arg-type]
        threads=int(request["threads"]),
    )
    volumes: dict[str, float] = {}
    with Path(res["volumes_csv_path"]).open(newline="") as fh:
        for name, value in next(csv.DictReader(fh)).items():
            with contextlib.suppress(TypeError, ValueError):
                if name != "subject":
                    volumes[name] = float(value)
    seg = res["segmentation_path"]
    row: JsonDict = {
        "case_id": case["case_id"],
        "session_id": case.get("session_id", ""),
        "timepoint": "",
        "volumes": volumes,
        "brain_seg_vol_mm3": None,
        "sbtiv_mm3": None,
        "seg": seg,
        "seg_nifti": seg,
        "qc_image": str(_on_grid_of(image, Path(seg), case_dir)),
        "image": str(image),
        "volumes_csv": res["volumes_csv_path"],
    }
    return [row], {"device": res["device"], "warnings": list(res["warnings"])}


def _on_grid_of(image: Path, seg: Path, case_dir: Path) -> Path:
    """The input resampled (linear) onto SynthSeg's 1 mm grid, to QC the label map on."""
    import nibabel as nib
    from nibabel.processing import resample_from_to  # pyright: ignore[reportUnknownVariableType]

    out = _outputs.derived_path(
        image, desc="synthseg", suffix="qcimage", ext=".nii.gz", output_dir=case_dir
    )
    img = nib.load(str(image))  # pyright: ignore[reportUnknownMemberType]
    ref = nib.load(str(seg))  # pyright: ignore[reportUnknownMemberType]
    resampled = resample_from_to(img, ref, order=1)  # pyright: ignore[reportUnknownVariableType, reportArgumentType]
    nib.save(resampled, str(out))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    return out


def short_error(exc: BaseException) -> str:
    """The reason a case failed, in one line (the whole output stays in the job log)."""
    lines = [ln.strip() for ln in str(exc).strip().splitlines() if ln.strip()]
    text = lines[-1] if lines else ""
    return f"{type(exc).__name__}: {text[-400:]}"


def run_case(request: JsonDict, case: JsonDict) -> JsonDict:
    """Segment one case into ``<output_dir>/<case_id>/`` and write its ``case.json``.

    Never raises for a failing case: the reason goes into the record.
    """
    case_dir = Path(str(request["output_dir"])) / str(case["case_id"])
    case_dir.mkdir(parents=True, exist_ok=True)
    record: JsonDict = {
        **case,
        "status": "failed",
        "settings": request["settings"],
        "device": None,
        "rows": [],
        "warnings": [],
        "error": None,
        "started_at": time.time(),
    }
    t0 = time.monotonic()
    try:
        ws = workspace_root()
        for image in _scan_images(case):
            if why := _image_problem(image, ws):
                raise FileNotFoundError(why)
        # Before the run: a file changed while it runs then counts as changed next time.
        record["inputs"] = [fingerprint(image) for image in _scan_images(case)]
        runners = {"fastsurfer": _run_fastsurfer, "synthseg": _run_synthseg}
        runner = runners.get(str(request["method"]), _run_samseg)
        rows, extra = runner(request, case, case_dir)
        record.update({"status": "done", "rows": rows, **extra})
    except Exception as exc:
        record["error"] = short_error(exc)
    record["seconds"] = round(time.monotonic() - t0, 1)
    record["finished_at"] = time.time()
    _jobs.write_json(case_dir / CASE_RECORD, record)
    return record


# ── the summary table ──────────────────────────────────────────────────────────


def _scan_rows(request: JsonDict, case: JsonDict) -> list[JsonDict]:
    """One row per scan of a case (pending until its record says otherwise)."""
    rec = read_case(Path(str(request["output_dir"])) / str(case["case_id"])) or {}
    if rec and (rec.get("settings") != request["settings"] or inputs_changed(rec, case)):
        rec = {}
    sessions: list[JsonDict] = list(case.get("sessions") or [case])
    rec_rows: list[JsonDict] = list(rec.get("rows") or [])
    done_rows: dict[str, JsonDict] = {str(r["case_id"]): r for r in rec_rows}
    rows: list[JsonDict] = []
    for session in sessions:
        got = done_rows.get(str(session["case_id"]), {})
        rows.append(
            {
                "case_id": session["case_id"],
                "collection": session.get("collection", ""),
                "subject_id": session.get("subject_id", ""),
                "session_id": session.get("session_id", ""),
                "timepoint": got.get("timepoint", ""),
                "status": rec.get("status", "pending"),
                "method": request["method"],
                "sbtiv_mm3": got.get("sbtiv_mm3"),
                "brain_seg_vol_mm3": got.get("brain_seg_vol_mm3"),
                "volumes": got.get("volumes") or {},
                "seg": got.get("seg"),
                "seg_nifti": got.get("seg_nifti"),
                "qc_image": got.get("qc_image"),
                "image": session.get("image"),
                "volumes_csv": got.get("volumes_csv"),
                "device": rec.get("device"),
                "seconds": rec.get("seconds"),
                "warnings": "; ".join(rec.get("warnings") or []),
                "error": rec.get("error"),
            }
        )
    return rows


def summary_rows(request: JsonDict) -> list[JsonDict]:
    """One row per scan of the request (input problems included), in request order."""
    rows = [row for case in request["cases"] for row in _scan_rows(request, case)]
    for problem in request["problems"]:
        rows.append(
            {
                "case_id": problem["case_id"],
                "status": "input_problem",
                "method": request["method"],
                "error": problem["reason"],
            }
        )
    return rows


def write_summary(request: JsonDict) -> Path:
    """Rewrite ``<output_dir>/brain_volumes.csv`` from the case records."""
    out = Path(str(request["output_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(request)
    structures: dict[str, None] = {}
    for row in rows:
        volumes: dict[str, Any] = dict(row.get("volumes") or {})
        for name in volumes:
            structures.setdefault(name, None)
    columns = [*FIXED_COLUMNS, *structures, *TAIL_COLUMNS]
    path = out / SUMMARY_FILE
    tmp = out / f".{SUMMARY_FILE}.{os.getpid()}.tmp"
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat: JsonDict = {**row, **dict(row.get("volumes") or {})}
            writer.writerow({k: ("" if flat.get(k) is None else flat.get(k)) for k in columns})
    tmp.replace(path)
    images = [image for case in request["cases"] for image in _scan_images(case)]
    _outputs.write_sidecar(
        path,
        stack=STACK,
        tool=TOOL,
        sources=images,
        parameters={"method": request["method"], "source": request["source"]},
    )
    return path


# ── the tools ──────────────────────────────────────────────────────────────────


def _head_size_note(method: object) -> str | None:
    """FastSurfer gives no intracranial volume: say so (None for the SAMSEG methods)."""
    from medmcp_neuro_core.tools.segmentation import HEAD_SIZE_NOTE

    return HEAD_SIZE_NOTE if method == "fastsurfer" else None


def _arguments(**kwargs: Any) -> JsonDict:
    """The tool call's arguments as the job gets them (no None values)."""
    return {k: v for k, v in kwargs.items() if v is not None}


def _not_started(status: str, message: str, render: str, **extra: Any) -> JsonDict:
    return {"status": status, "job_id": None, "note": message, "_render": render, **extra}


def segment_brain_batch(
    output_dir: str,
    cases_path: str | None = None,
    cases: list[dict[str, Any]] | None = None,
    method: Method = "fastsurfer",
    role: str | None = None,
    subject_column: str | None = None,
    session_column: str | None = None,
    image_column: str | None = None,
    device: str = "auto",
    threads: int = 8,
    force: bool = False,
    license_path: str | None = None,
) -> dict[str, Any]:
    """Segment the brains of many scans as ONE background job (one approval), with a volumes table.

    Use this instead of calling segment_brain or run_samseg once per scan. Returns at
    once with a ``job_id``; follow it with brain_batch_status, stop it with
    stop_brain_batch. Start it first, then prepare tables while it runs.

    Methods (one per output_dir):

    - ``"fastsurfer"`` (default): FastSurfer per scan, as segment_brain (about 1 min
      per scan on the GPU). Volumes and BrainSegVol; no intracranial volume estimate:
      BrainSegVol is brain volume, NOT a head-size normaliser (``head_size_note``). For
      head-size normalisation use SAMSEG's sbTIV (``"samseg"`` / ``"samseg_long"``,
      or run_samseg / run_samseg_long with samseg_stats).
    - ``"samseg"``: cross-sectional SAMSEG per scan on the T1w, as run_samseg (about 2 min
      per scan, CPU). Volumes and the intracranial volume sbTIV. No licence.
    - ``"samseg_long"``: longitudinal SAMSEG per subject over all its sessions in time
      order, as run_samseg_long (about 10 min per subject with two sessions, CPU):
      the most consistent volumes for change over time, with sbTIV. Needs the
      FreeSurfer licence; call licence_status first instead of assuming it is missing.
      Subjects with one session are listed as problems.
    - ``"synthseg"``: SynthSeg-robust per scan, as run_synthseg: scans of any contrast
      and resolution (thick-slice clinical T2w/FLAIR, CT), segmentation at 1 mm,
      volumes with ``total intracranial`` (mm³), and a warning per scan whose QC score
      is below 0.65. About 30 s per scan on a GPU with about 34 GB free, else about
      2.5 min on the CPU (decided per scan; column ``device``). No licence. Its
      ``qc_image`` is the input resampled onto the 1 mm label map.

    The scans come from one of:

    - ``cases_path``: a confirmed selection (medmcp-cohort confirm_selection's
      ``confirmed_path``: columns subject_id, session_id, path, role; session_index /
      days_since_first_session order the sessions). The T1 role is found by name or is
      the only role; pass ``role`` when it is not clear.
    - ``cases_path``: a table with one row per scan: subject, optional session, image
      path (columns found by usual names, or name them with ``*_column``).
    - ``cases``: a list of ``{"subject_id", "session_id"?, "image"}`` (absolute paths).

    Each case goes to ``<output_dir>/<case_id>/`` (case_id = subject[_session]; the
    subject for samseg_long) with ``case.json``. ``<output_dir>/brain_volumes.csv`` (with a
    ``.json`` sidecar) has
    one row per scan: case_id, subject_id, session_id, timepoint, status, sbtiv_mm3 or
    brain_seg_vol_mm3, one column per structure (mm³, the pipeline's own names, e.g.
    Left-Hippocampus), the label map (``seg``, ``.mgz``), ``seg_nifti`` and the image it
    lies on (``qc_image``) for NIfTI QC tools, and the error of a failed case. It is
    rewritten as cases finish. A failing case is recorded and the batch goes on. Calling
    again with the same arguments continues: finished cases are skipped, failed ones
    retried, and a finished case whose input files changed since (path, size, content:
    each case.json records path, size, mtime_ns and sha256 per input) runs again;
    ``n_rerun_inputs_changed`` counts those.

    Args:
        output_dir: Folder for the batch's results, in the workspace (absolute path);
            used as given. Name one per study and method under
            ``<workspace>/results/medmcp/neuro-core/`` unless the user names another.
        cases_path: The scan list as CSV/TSV (a confirmed selection or one row per scan).
        cases: The scan list given directly, instead of cases_path.
        method: "fastsurfer" (default), "samseg", "samseg_long" or "synthseg".
        role: The T1 role label of a confirmed selection, if not found by name.
        subject_column: Subject column of a one-row-per-scan table.
        session_column: Session column of that table (optional).
        image_column: Image path column of that table.
        device: FastSurfer and SynthSeg: "auto" (default), "cuda" or "cpu"; FastSurfer
            also "mps".
        threads: CPU threads per case (default 8).
        force: FastSurfer: run on thick-slice scans it otherwise refuses.
        license_path: samseg_long: the FreeSurfer licence file, if not at the default
            place (``<workspace>/.medmcp-workspace/licenses/freesurfer.txt``). Pass it as it is.

    Returns:
        ``job_id``, ``status`` (``requested`` when MedMCP runs the job, else ``starting``
        / ``running`` / ``failed``; ``nothing_to_do`` when every case is done;
        ``waiting_for_job_slot`` when another job of this stack runs;
        ``licence_required`` / ``licence_invalid`` for samseg_long without a usable
        licence), ``n_cases``, ``n_already_done``, ``n_to_run``, ``problems``,
        ``estimated_time``, ``summary_csv`` and a ``note`` on where the job runs.
    """
    from medmcp_neuro_core.tools.freesurfer._license import LicenseError
    from medmcp_neuro_core.tools.freesurfer.recon import (
        SLOT_REFUSAL_HINT,
        WAITING,
        core_runs_jobs,
        launch_job,
        slot_busy_note,
        watch_startup,
    )

    arguments = _arguments(
        output_dir=output_dir,
        cases_path=cases_path,
        cases=cases,
        method=method,
        role=role,
        subject_column=subject_column,
        session_column=session_column,
        image_column=image_column,
        device=device,
        threads=threads,
        force=force,
        license_path=license_path,
    )
    try:
        request = prepare_brain_batch(**arguments)
    except LicenseError as exc:
        message = str(exc)
        return _not_started(
            exc.status,
            message,
            "DISPLAY RULES:\nThe batch was NOT started: longitudinal SAMSEG's registration "
            "runs FreeSurfer's programs, which need the user's licence file. Tell the user "
            "exactly this, in plain words: " + message + "\nNever ask for the licence's "
            "contents; never copy, move, chmod, open or print the file.\nNEXT ACTION: Offer "
            "method='samseg' (cross-sectional, no licence, less consistent over time) or "
            "wait for the user to place the file and call again.",
        )
    reg = Path(str(request["registry"]))
    job_id = str(request["job_id"])
    jdir = _jobs.job_dir(reg, job_id)
    current = _jobs.read_state(jdir)
    if current is not None and _jobs.effective_status(current) in _jobs.ACTIVE:
        raise RuntimeError(
            f"This batch is already running (job {job_id}); follow it with brain_batch_status."
        )
    n_cases = len(request["cases"])
    n_done = len(request["already_done"])
    n_run = n_cases - n_done
    summary = write_summary(request)
    problems: list[JsonDict] = list(request["problems"])
    to_run = [c for c in request["cases"] if str(c["case_id"]) not in request["already_done"]]
    n_scans = sum(len(c.get("sessions") or [c]) for c in to_run)
    minutes = n_scans * MINUTES_PER_SCAN[method]
    base: JsonDict = {
        "job_id": job_id,
        "output_dir": request["output_dir"],
        "source": request["source"],
        "method": method,
        "n_cases": n_cases,
        "n_already_done": n_done,
        "n_rerun_inputs_changed": len(request["inputs_changed"]),
        "rerun_inputs_changed": list(request["inputs_changed"])[:20],
        "n_to_run": n_run,
        "n_problems": len(problems),
        "problems": problems[:20],
        "estimated_time": (
            f"about {_jobs.fmt_minutes(minutes * 60)} ({TIME_NOTE[method]})" if n_run else None
        ),
        "summary_csv": str(summary),
        "log": str(jdir / _jobs.LOG_FILE),
        "head_size_note": _head_size_note(method),
    }
    report = (
        "method, n_cases (scans; subjects for samseg_long), n_already_done, n_to_run "
        "(of which n_rerun_inputs_changed were done before from input files that have "
        "changed since, so they run again), "
        "estimated_time and output_dir; then every entry of problems (case_id and reason) as "
        "cases that will NOT run; if head_size_note is not null, say it once"
    )
    if n_run == 0:
        return {
            **base,
            "status": "nothing_to_do",
            "note": "Every runnable case is already done; nothing was started.",
            "_render": (
                "DISPLAY RULES:\nSay that every runnable case is already done and nothing "
                f"was started. Report: {report}.\nNEXT ACTION: offer summary_csv (one row "
                "per scan) and a QC of the label maps (seg_nifti on qc_image)."
            ),
        }
    nxt = (
        "NEXT ACTION: tell the user the job_id and that brain_batch_status(job_id) shows "
        "progress at any time (also from a new chat), and that brain_volumes.csv fills as "
        "cases finish. While it runs, prepare what comes next (tables, analysis plan). Do "
        "not poll in a loop unless asked."
    )
    if core_runs_jobs():
        holder = _jobs.slot_holder(reg, exclude=job_id)
        if holder is not None:
            note = slot_busy_note(_jobs.describe_job(holder), "The segmentation batch")
            return {
                **base,
                "job_id": None,  # nothing started: no id that looks like a queued job
                "status": WAITING,
                "note": note,
                "running_job": _jobs.describe_job(holder),
                "retry_call": {"tool": TOOL, "arguments": arguments},
                "_render": (
                    "DISPLAY RULES:\nThe batch was NOT started because another background "
                    "job is running. Tell the user this note in plain words: " + note + "\n"
                    "NEXT ACTION: offer to check the running job and to make retry_call "
                    "again once it is done. Do not poll in a loop."
                ),
            }
        _jobs.clear_stop(jdir)
        return {
            **base,
            "status": "requested",
            "note": JOB_NOTE,
            "medmcp_job": {"name": f"Brain segmentation ({method}) {n_run} cases"},
            "_render": (
                f"DISPLAY RULES:\nReport: {report}.\nLook at medmcp_job: only if it says "
                "started: true was the batch started; then say so and repeat note. If it "
                "does not say started: true, the batch was NOT started; say that plainly. "
                + SLOT_REFUSAL_HINT
                + f"\nMention once: {RESEARCH_NOTE}\n"
                + nxt
            ),
        }
    _jobs.clear_stop(jdir)
    proc = launch_job(request, TOOL, arguments)
    seen = watch_startup(request, proc)
    return {
        **base,
        "status": seen["status"],
        "error": seen.get("error"),
        "note": SESSION_NOTE,
        "_render": (
            f"DISPLAY RULES:\nReport: {report}, and status. If status is failed, show error "
            "and stop. Otherwise say the batch runs in the background and repeat note.\n"
            f"Mention once: {RESEARCH_NOTE}\n" + nxt
        ),
    }


def _elapsed(state: JsonDict, status: str) -> float | None:
    started = state.get("started_at")
    if not isinstance(started, (int, float)):
        return None
    end = state.get("finished_at")
    if not isinstance(end, (int, float)):
        beat = state.get("heartbeat_at")
        end = beat if status == "interrupted" and isinstance(beat, (int, float)) else time.time()
    return max(0.0, float(end) - float(started))


def _summary(state: JsonDict, *, detailed: bool) -> JsonDict:
    status = _jobs.effective_status(state)
    progress: JsonDict = dict(state.get("progress") or {})
    request: JsonDict = dict(state.get("request") or {})
    total = int(progress.get("total") or len(request.get("cases", [])))
    finished = int(progress.get("finished") or 0)
    mean = progress.get("case_sec_mean")
    elapsed = _elapsed(state, status)
    out: JsonDict = {
        "job_id": state.get("job_id"),
        "status": status,
        "method": request.get("method"),
        "output_dir": request.get("output_dir"),
        "cases": total,
        "finished": finished,
        "done": int(progress.get("done") or 0),
        "skipped_already_done": int(progress.get("skipped") or 0),
        "rerun_inputs_changed": int(progress.get("rerun_inputs_changed") or 0),
        "failed": int(progress.get("failed") or 0),
        "input_problems": len(request.get("problems") or []),
        "current_case": progress.get("current") if status in _jobs.ACTIVE else None,
        "elapsed": _jobs.fmt_minutes(elapsed) if elapsed is not None else None,
        "estimated_remaining": (
            _jobs.fmt_minutes(max(0, total - finished) * float(mean))
            if status in _jobs.ACTIVE and isinstance(mean, (int, float))
            else None
        ),
        "runs_in": "MedMCP background job" if state.get("core_job_id") else "tool container",
    }
    if detailed:
        outdir = Path(str(request.get("output_dir") or "."))
        failed_cases: list[JsonDict] = []
        request_cases: list[JsonDict] = list(request.get("cases") or [])
        for case in request_cases:
            rec = read_case(outdir / str(case["case_id"]))
            if rec and rec.get("status") == "failed":
                failed_cases.append({"case_id": case["case_id"], "error": rec.get("error")})
        out["failed_cases"] = failed_cases[:50]
        out["problems"] = list(request.get("problems") or [])[:50]
        out["summary_csv"] = str(outdir / SUMMARY_FILE)
        out["head_size_note"] = _head_size_note(request.get("method"))
        out["error"] = state.get("error")
        out["log"] = str(Path(str(state.get("job_dir", ""))) / _jobs.LOG_FILE)
        if status in {"failed", "interrupted", "stopped"}:
            out["log_tail"] = _jobs.read_tail(Path(out["log"]), 1500)
    return out


def _registry_here() -> Path:
    ws = workspace_root()
    return _jobs.registry(ws if ws is not None else Path.cwd())


def _batches(reg: Path) -> list[JsonDict]:
    return [s for s in _jobs.all_states(reg) if s.get("kind") == _jobs.BATCH_KIND]


def brain_batch_status(job_id: str | None = None) -> dict[str, Any]:
    """Report the progress of a brain segmentation batch (segment_brain_batch).

    Reads only files in the workspace, so it works from any chat, also after the chat
    that started the batch is closed. A batch whose process is gone is ``interrupted``;
    calling segment_brain_batch again with the same arguments continues it.

    Args:
        job_id: The batch's job_id. Omit to list every batch in this workspace.

    Returns:
        For one batch: status, cases, finished, done, failed (with the reason per case),
        skipped (already done before), the current case, elapsed and estimated
        remaining time, and the summary CSV. Without job_id: ``jobs``, short summaries.
    """
    reg = _registry_here()
    if job_id is None:
        return {
            "jobs": [_summary(s, detailed=False) for s in _batches(reg)],
            "_render": (
                "DISPLAY RULES:\nOne line per batch: job_id, method, status, finished/cases, "
                "failed, elapsed. Say 'no segmentation batches' if empty.\nNEXT ACTION: offer "
                "details for one batch (brain_batch_status with its job_id)."
            ),
        }
    jdir = _jobs.job_dir(reg, job_id)
    state = _jobs.read_state(jdir)
    if state is None or state.get("kind") != _jobs.BATCH_KIND:
        raise FileNotFoundError(f"No segmentation batch {job_id!r} under {reg}")
    state.setdefault("job_dir", str(jdir))
    summary = _summary(state, detailed=True)
    summary["_render"] = (
        "DISPLAY RULES:\nReport status, method, finished/cases, done, failed, "
        "skipped_already_done, rerun_inputs_changed (done before from input files that "
        "changed since, so run again), current_case, elapsed and (about) "
        "estimated_remaining; omit "
        "null fields. List every failed case with its error, and every input problem with "
        "its reason.\nIf failed: show error and the relevant part of log_tail. If "
        "interrupted or stopped: calling segment_brain_batch again with the same arguments "
        "continues with the cases not yet done.\nIf head_size_note is not null, say it "
        "once.\nNEXT ACTION: when done, give summary_csv "
        "(one row per scan) and offer a QC of the label maps (columns seg_nifti on "
        "qc_image) before any analysis; do not poll repeatedly unless asked to wait."
    )
    return summary


def stop_brain_batch(job_id: str) -> dict[str, Any]:
    """Stop a running brain segmentation batch.

    Cases already finished stay; the case running now is ended and not recorded.
    Calling segment_brain_batch again with the same arguments continues.

    Args:
        job_id: The batch's job_id (from segment_brain_batch or brain_batch_status).

    Returns:
        ``job_id`` and the status after the stop attempt.
    """
    reg = _registry_here()
    jdir = _jobs.job_dir(reg, job_id)
    state = _jobs.read_state(jdir)
    if state is None or state.get("kind") != _jobs.BATCH_KIND:
        raise FileNotFoundError(f"No segmentation batch {job_id!r} under {reg}")
    status = _jobs.effective_status(state)
    if status in _jobs.ACTIVE:
        _jobs.request_stop(jdir)
        pid = state.get("pid")
        if _jobs.pid_alive_here(state) and isinstance(pid, int):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + _jobs.HEARTBEAT_SEC * 3
        while time.monotonic() < deadline:
            state = _jobs.read_state(jdir) or state
            if _jobs.effective_status(state) not in _jobs.ACTIVE:
                break
            time.sleep(0.5)
        status = _jobs.effective_status(state)
    shown = "stop requested" if status in _jobs.ACTIVE else status
    return {
        "job_id": job_id,
        "status": shown,
        "_render": (
            "DISPLAY RULES:\nReport job_id and status.\nNEXT ACTION: say that finished cases "
            "are kept and that segment_brain_batch with the same arguments continues with "
            "the rest."
        ),
    }


def run_one_case(jdir: Path, case_id: str) -> int:
    """The job's ``case`` subcommand: one case of the batch whose request is in *jdir*."""
    request: JsonDict = json.loads((jdir / REQUEST_FILE).read_text())
    case = next((c for c in request["cases"] if str(c["case_id"]) == case_id), None)
    if case is None:
        print(f"no case {case_id!r} in the request", file=sys.stderr)
        return 2
    rec = run_case(request, case)
    return 0 if rec.get("status") == "done" else 1
