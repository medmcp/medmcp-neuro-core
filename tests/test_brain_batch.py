"""The segmentation batch, its status and stop, licence_status and the NIfTI label map.

FastSurfer, SAMSEG and FreeSurfer's registration programs are stand-in scripts that
write what the real programs write and the stack reads (a label map, a stats file), so
the whole batch life cycle runs without them. Every number is made up.
"""

import csv
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from medmcp_neuro_core.tools import _cases
from medmcp_neuro_core.tools._neuro import labels_to_nifti
from medmcp_neuro_core.tools.brain_batch import (
    brain_batch_status,
    prepare_brain_batch,
    segment_brain_batch,
    stop_brain_batch,
)
from medmcp_neuro_core.tools.freesurfer import _jobs
from medmcp_neuro_core.tools.freesurfer.licence import licence_status
from tests.conftest import FAKE_LICENCE, write_fake_licence, write_running_job
from tests.images import write_label_map, write_nifti

FAKE_FASTSURFER = """#!/usr/bin/env bash
# Stand-in for run_fastsurfer.sh --seg_only: the label map and the stats file.
while [ $# -gt 0 ]; do
  case "$1" in
    --t1) t1="$2"; shift ;;
    --asegdkt_segfile) seg="$2"; shift ;;
    --asegdkt_statsfile) stats="$2"; shift ;;
  esac
  shift
done
case "$t1" in *broken*) echo "RuntimeError: CUDA out of memory" >&2; exit 1 ;; esac
cp "$FAKE_SEG" "$seg"
printf '# Measure BrainSeg, BrainSegVol, Brain Segmentation Volume, 1200000.5, mm^3\\n' > "$stats"
printf '  1  17  4000  4012.5  Left-Hippocampus  70.0\\n' >> "$stats"
printf '  2  53  4100  4105.0  Right-Hippocampus  70.0\\n' >> "$stats"
"""

# SAMSEG and FreeSurfer's registration programs: what the batch reads afterwards.
FAKE_SAMSEG = """#!/usr/bin/env bash
while [ $# -gt 0 ]; do case "$1" in --output) o="$2"; shift ;; esac; shift; done
write() {
  mkdir -p "$1"; cp "$FAKE_SEG" "$1/seg.mgz"
  printf '# Measure Intra-Cranial, 1500000.0, mm^3\\n' > "$1/samseg.stats"
  printf '# Measure Left-Hippocampus, 4100.25, mm^3\\n' >> "$1/samseg.stats"
}
case "$(basename "$0")" in
  run_samseg) write "$o" ;;
  run_samseg_long) write "$o/tp001"; write "$o/tp002"; mkdir -p "$o/base" ;;
esac
"""
FAKE_FS_PROGRAM = """#!/usr/bin/env bash
case "$(basename "$0")" in
  mri_robust_template)
    while [ $# -gt 0 ]; do
      case "$1" in
        --template) touch "$2"; shift ;;
        --lta) shift
          while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do touch "$1"; shift; done
          continue ;;
      esac
      shift
    done ;;
  mri_vol2vol) while [ $# -gt 0 ]; do [ "$1" = --o ] && cp "$FAKE_SEG" "$2"; shift; done ;;
esac
"""


def _script(folder: Path, name: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.fixture
def fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand-in FastSurfer, SAMSEG and FreeSurfer programs, and a label map they copy."""
    seg = write_label_map(tmp_path / "fake_seg.mgz")
    monkeypatch.setenv("FAKE_SEG", str(seg))
    monkeypatch.setenv(
        "RUN_FASTSURFER", str(_script(tmp_path / "fs", "run_fastsurfer.sh", FAKE_FASTSURFER))
    )
    for name in ("run_samseg", "run_samseg_long"):
        _script(tmp_path / "samseg" / "bin", name, FAKE_SAMSEG)
    monkeypatch.setenv("MEDMCP_SAMSEG_HOME", str(tmp_path / "samseg"))
    for name in ("mri_robust_template", "mri_vol2vol"):
        _script(tmp_path / "freesurfer" / "bin", name, FAKE_FS_PROGRAM)
    monkeypatch.setenv("MEDMCP_FREESURFER_HOME", str(tmp_path / "freesurfer"))
    return tmp_path


def _dataset(workspace: Path, subjects: Mapping[str, list[str]]) -> Path:
    """A BIDS-like dataset with one T1w per session, and a confirmed selection of them."""
    root = workspace / "ds"
    rows: list[dict[str, str]] = []
    for subject, sessions in subjects.items():
        for i, session in enumerate(sessions):
            rel = f"{subject}/{session}/anat/{subject}_{session}_T1w.nii.gz"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            write_nifti(root / rel)
            rows.append(
                {
                    "dataset": "ds",
                    "subject_id": subject,
                    "session_id": session,
                    "session_index": str(i + 1),
                    "path": rel,
                    "role": "T1w",
                }
            )
    manifest = root / ".medmcp" / "t1_confirmed.csv"
    manifest.parent.mkdir(parents=True)
    with manifest.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def _job(arguments: Mapping[str, object]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "medmcp_neuro_core.job",
            "call",
            "segment_brain_batch",
            json.dumps(arguments),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ),
    )


def _summary(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


# ── cases ───────────────────────────────────────────────────────────────────────


def test_selection_paths_roles_and_order(workspace: Path) -> None:
    """Relative paths against the dataset, the only role taken, sessions in time order."""
    manifest = _dataset(workspace, {"sub-01": ["ses-2", "ses-10", "ses-1"]})
    found = _cases.find_scans(cases_path=manifest, cases=None)
    assert [s.case_id for s in found.scans] == ["sub-01_ses-2", "sub-01_ses-10", "sub-01_ses-1"]
    assert found.scans[0].image == str(workspace / "ds/sub-01/ses-2/anat/sub-01_ses-2_T1w.nii.gz")
    # session_index (1, 2, 3 as written) orders them, not the names.
    groups = _cases.by_subject(found.scans)
    assert [s.session_id for s in groups["sub-01"]] == ["ses-2", "ses-10", "ses-1"]
    for scan in found.scans:
        scan.session_index = None
    assert [s.session_id for s in _cases.by_subject(found.scans)["sub-01"]] == [
        "ses-1",
        "ses-2",
        "ses-10",
    ]


def test_selection_with_several_roles_needs_the_t1_role(workspace: Path) -> None:
    """The unenhanced T1 role is found by name; two plain T1 roles need role=."""
    manifest = workspace / "sel_confirmed.csv"
    manifest.write_text(
        "subject_id,session_id,path,role\ns1,a,/x/t1.nii.gz,T1-contrast\n"
        "s1,a,/x/fl.nii.gz,FLAIR\ns1,a,/x/t1c.nii.gz,T1+contrast\n"
    )
    found = _cases.find_scans(cases_path=manifest, cases=None)
    assert [s.image for s in found.scans] == ["/x/t1.nii.gz"]
    manifest.write_text("subject_id,path,role\ns1,/x/a.nii.gz,T1w\ns1,/x/b.nii.gz,MPRAGE\n")
    with pytest.raises(ValueError, match="name the T1 role"):
        _cases.find_scans(cases_path=manifest, cases=None)
    assert len(_cases.find_scans(cases_path=manifest, cases=None, role="T1w").scans) == 1
    with pytest.raises(ValueError, match="appear more than once"):
        _cases.find_scans(cases_path=None, cases=[{"subject_id": "s", "image": "/a"}] * 2)


def test_table_and_list(workspace: Path) -> None:
    """A one-row-per-scan table (usual column names) and a list in the call."""
    table = workspace / "scans.tsv"
    table.write_text("participant_id\tvisit\tt1w\nP1\t1\tP1_v1.nii.gz\nP2\t1\t\n")
    found = _cases.find_scans(cases_path=table, cases=None)
    assert [(s.case_id, s.image) for s in found.scans] == [
        ("P1_1", str(workspace / "P1_v1.nii.gz"))
    ]
    assert found.problems == [{"case_id": "P2_1", "reason": "no image"}]
    with pytest.raises(ValueError, match="absolute"):
        _cases.find_scans(cases_path=None, cases=[{"subject_id": "a", "image": "rel.nii.gz"}])
    with pytest.raises(ValueError, match="unknown key"):
        _cases.find_scans(cases_path=None, cases=[{"subject_id": "a", "flair": "/a.nii.gz"}])


# ── the label map as NIfTI ─────────────────────────────────────────────────────


def test_labels_to_nifti_lands_on_the_reference_grid(tmp_path: Path) -> None:
    """Nearest neighbour onto a coarser grid: only existing labels, in the right places."""
    seg = write_label_map(tmp_path / "seg.mgz")
    ref = tmp_path / "ref.nii.gz"
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), affine), str(ref))  # pyright: ignore[reportUnknownMemberType]
    out = labels_to_nifti(seg, tmp_path / "seg.nii.gz", reference=ref)
    img = nib.load(str(out))  # pyright: ignore[reportUnknownMemberType]
    data: np.ndarray = np.asarray(img.dataobj)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue, reportUnknownArgumentType]
    assert data.shape == (4, 4, 4)
    assert np.allclose(img.affine, affine)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue, reportUnknownArgumentType]
    assert set(np.unique(data).tolist()) == {0, 17, 53}
    assert data[1, 1, 1] == 17 and data[2, 2, 2] == 53  # 2 mm voxel i is 1 mm voxel 2i


# ── licence_status ─────────────────────────────────────────────────────────────


def test_licence_status_never_shows_the_content(workspace: Path) -> None:
    """Missing / found / invalid, and never a line of the file in the result."""
    missing = licence_status()
    assert missing["status"] == "missing"
    default = workspace / ".medmcp-workspace" / "licenses" / "freesurfer.txt"
    assert missing["path"] == str(default)
    write_fake_licence(default)
    found = licence_status()
    assert found["status"] == "found"
    bad = write_fake_licence(workspace / "other.txt")
    bad.write_text("not a licence\n")
    invalid = licence_status(str(bad))
    assert invalid["status"] == "invalid"
    for result in (missing, found, invalid):
        text = json.dumps(result)
        for line in FAKE_LICENCE.split():
            assert line not in text


# ── the batch ──────────────────────────────────────────────────────────────────


def test_fastsurfer_batch_runs_records_and_resumes(workspace: Path, fakes: Path) -> None:
    """Every scan in one job; a failing scan is recorded; a second call skips the done ones."""
    manifest = _dataset(workspace, {"sub-01": ["ses-1", "ses-2"], "sub-02": ["ses-1"]})
    broken = workspace / "ds" / "sub-02" / "ses-1" / "anat" / "sub-02_ses-1_T1w.nii.gz"
    broken.rename(broken.with_name("broken_T1w.nii.gz"))
    text = manifest.read_text().replace("sub-02_ses-1_T1w.nii.gz", "broken_T1w.nii.gz")
    manifest.write_text(text)
    out = workspace / "batch"
    args = {"output_dir": str(out), "cases_path": str(manifest), "device": "cpu"}
    done = _job(args)
    assert done.returncode == 0, done.stderr
    rows = {r["case_id"]: r for r in _summary(out / "brain_volumes.csv")}
    assert rows["sub-01_ses-1"]["status"] == "done"
    assert rows["sub-01_ses-1"]["Left-Hippocampus"] == "4012.5"
    assert rows["sub-01_ses-1"]["brain_seg_vol_mm3"] == "1200000.5"
    case_dir = out / "sub-01_ses-1"
    assert rows["sub-01_ses-1"]["seg"] == str(
        case_dir / "sub-01_ses-1_T1w_desc-fastsurfer_dseg.mgz"
    )
    seg_nifti = Path(rows["sub-01_ses-1"]["seg_nifti"])
    assert seg_nifti == case_dir / "sub-01_ses-1_T1w_res-native_desc-fastsurfer_dseg.nii.gz"
    assert rows["sub-01_ses-1"]["volumes_csv"] == str(
        case_dir / "sub-01_ses-1_T1w_desc-fastsurfer_volumes.csv"
    )
    side = json.loads((out / "brain_volumes.json").read_text())
    assert side["GeneratedBy"][0]["Tool"] == "segment_brain_batch"
    assert side["Parameters"]["method"] == "fastsurfer"
    assert len(side["Sources"]) == 3
    assert seg_nifti.is_file() and nib.load(str(seg_nifti)).shape == (4, 4, 4)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
    assert rows["sub-02_ses-1"]["status"] == "failed"
    assert rows["sub-02_ses-1"]["error"]

    status = brain_batch_status()
    assert len(status["jobs"]) == 1 and status["jobs"][0]["status"] == "done"
    from medmcp_neuro_core.tools.freesurfer.recon import recon_all_status

    assert recon_all_status(status["jobs"][0]["job_id"])["done"] == 2
    one = brain_batch_status(status["jobs"][0]["job_id"])
    assert one["done"] == 2 and one["failed"] == 1
    assert one["failed_cases"][0]["case_id"] == "sub-02_ses-1"
    # FastSurfer gives no intracranial volume: the result says so and points to sbTIV.
    note = str(one["head_size_note"])
    assert "no intracranial volume" in note and "NOT a head-size normaliser" in note
    assert "sbTIV" in note and "head_size_note" in str(one["_render"])

    # Again with the same arguments: the done scans are skipped, the failed one retried.
    again = prepare_brain_batch(**args)  # pyright: ignore[reportArgumentType]
    assert sorted(again["already_done"]) == ["sub-01_ses-1", "sub-01_ses-2"]
    rerun = _job(args)
    assert rerun.returncode == 0
    one = brain_batch_status(status["jobs"][0]["job_id"])
    assert one["skipped_already_done"] == 2 and one["failed"] == 1


def test_samseg_batch_gives_sbtiv(workspace: Path, fakes: Path) -> None:
    """Cross-sectional SAMSEG per scan: sbTIV and volumes in the table."""
    manifest = _dataset(workspace, {"sub-01": ["ses-1"]})
    out = workspace / "samseg_batch"
    done = _job({"output_dir": str(out), "cases_path": str(manifest), "method": "samseg"})
    assert done.returncode == 0, done.stderr
    (row,) = _summary(out / "brain_volumes.csv")
    assert row["status"] == "done", row["error"]
    assert row["sbtiv_mm3"] == "1500000.0" and row["Left-Hippocampus"] == "4100.25"
    assert Path(row["seg_nifti"]).is_file() and row["qc_image"] == row["image"]
    (job,) = brain_batch_status()["jobs"]
    assert brain_batch_status(str(job["job_id"]))["head_size_note"] is None  # SAMSEG: sbTIV
    # Another method into the same folder is refused.
    with pytest.raises(ValueError, match="another method"):
        prepare_brain_batch(str(out), str(manifest), method="fastsurfer")


FAKE_SYNTHSEG = """
# Stand-in for mri_synthseg: a 1 mm label map, the volumes and the QC CSV.
import sys
import numpy as np
import nibabel as nib

args = sys.argv[1:]
arg = lambda flag: args[args.index(flag) + 1]
data = np.zeros((8, 8, 8), dtype=np.int32)
data[1:3, 1:3, 1:3] = 17
nib.save(nib.Nifti1Image(data, np.eye(4)), arg("--o"))
with open(arg("--vol"), "w") as fh:
    fh.write("subject,total intracranial,left hippocampus\\ntmp.nii.gz,1450000.0,3900.5\\n")
with open(arg("--qc"), "w") as fh:
    fh.write("subject,general white matter,hippocampus+amygdala\\ntmp.nii.gz,0.81,0.52\\n")
"""


def test_synthseg_batch_gives_icv_and_qc_warnings(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SynthSeg per scan: total intracranial volume as a column, low QC as a warning."""
    home = tmp_path / "synth"
    _script(home / "venv" / "bin", "python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    _script(home / "bin", "mri_synthseg", FAKE_SYNTHSEG)
    monkeypatch.setenv("MEDMCP_SYNTH_HOME", str(home))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")  # no GPU: the CPU path, on any machine
    manifest = _dataset(workspace, {"sub-01": ["ses-1"]})
    out = workspace / "synthseg_batch"
    done = _job({"output_dir": str(out), "cases_path": str(manifest), "method": "synthseg"})
    assert done.returncode == 0, done.stderr
    (row,) = _summary(out / "brain_volumes.csv")
    assert row["status"] == "done", row["error"]
    assert row["total intracranial"] == "1450000.0" and row["left hippocampus"] == "3900.5"
    assert row["device"] == "cpu" and "hippocampus+amygdala" in row["warnings"]
    assert row["seg"] == row["seg_nifti"] and Path(row["seg"]).is_file()
    qc_image = nib.load(row["qc_image"])  # pyright: ignore[reportUnknownMemberType]
    assert qc_image.shape == (8, 8, 8)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    (job,) = brain_batch_status()["jobs"]
    assert brain_batch_status(str(job["job_id"]))["head_size_note"] is None


def test_samseg_long_batch_per_subject(workspace: Path, fakes: Path, licence: Path) -> None:
    """One longitudinal run per subject; one row per session; single-session subjects listed."""
    manifest = _dataset(workspace, {"sub-01": ["ses-1", "ses-2"], "sub-02": ["ses-1"]})
    out = workspace / "long"
    req = prepare_brain_batch(str(out), str(manifest), method="samseg_long")
    assert [c["case_id"] for c in req["cases"]] == ["sub-01"]
    assert req["problems"][0]["case_id"] == "sub-02"
    assert req["license_path"] == str(licence)
    done = _job({"output_dir": str(out), "cases_path": str(manifest), "method": "samseg_long"})
    assert done.returncode == 0, done.stderr
    rows = _summary(out / "brain_volumes.csv")
    assert [(r["case_id"], r["timepoint"], r["status"]) for r in rows] == [
        ("sub-01_ses-1", "tp001", "done"),
        ("sub-01_ses-2", "tp002", "done"),
        ("sub-02", "", "input_problem"),
    ]
    assert rows[0]["sbtiv_mm3"] == "1500000.0"
    assert Path(rows[1]["qc_image"]).name == "t1w.base.nii.gz"


def test_samseg_long_without_licence_starts_nothing(workspace: Path, fakes: Path) -> None:
    """No licence: nothing starts, licence_required comes back."""
    manifest = _dataset(workspace, {"sub-01": ["ses-1", "ses-2"]})
    result = segment_brain_batch(str(workspace / "long"), str(manifest), method="samseg_long")
    assert result["status"] == "licence_required"
    assert result["job_id"] is None
    assert not (workspace / "long").exists()


def test_core_job_request_and_busy_slot(
    workspace: Path, fakes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With MEDMCP_JOBS=1: one job request for all scans, or waiting when the slot is taken."""
    monkeypatch.setenv("MEDMCP_JOBS", "1")
    manifest = _dataset(workspace, {"sub-01": ["ses-1", "ses-2"]})
    result = segment_brain_batch(str(workspace / "b"), str(manifest), device="cpu")
    assert result["status"] == "requested"
    assert result["n_to_run"] == 2 and result["medmcp_job"]["name"].endswith("2 cases")
    assert "about 2 min" in result["estimated_time"]
    busy = write_running_job(workspace)
    waiting = segment_brain_batch(str(workspace / "b"), str(manifest), device="cpu")
    assert waiting["status"] == "waiting_for_job_slot"
    assert waiting["job_id"] is None  # nothing started, so no id to follow
    assert waiting["running_job"]["job_id"] == busy
    assert waiting["retry_call"]["tool"] == "segment_brain_batch"


def test_stop_an_ended_batch_and_unknown_ids(workspace: Path) -> None:
    """Stopping a finished batch changes nothing; unknown ids are refused."""
    reg = workspace / ".medmcp" / "freesurfer" / "jobs"
    _jobs.write_state(
        reg / "brainbatch-x-1",
        {"job_id": "brainbatch-x-1", "kind": "brain-batch", "status": "done"},
    )
    assert stop_brain_batch("brainbatch-x-1")["status"] == "done"
    with pytest.raises(FileNotFoundError):
        brain_batch_status("nope")
    with pytest.raises(FileNotFoundError):
        stop_brain_batch("nope")


def test_resume_reuses_a_case_only_with_unchanged_inputs(workspace: Path, fakes: Path) -> None:
    """Unchanged (even touched) -> skipped; rewritten or another path -> run again, counted."""
    manifest = _dataset(workspace, {"sub-01": ["ses-1", "ses-2", "ses-3"]})
    out = workspace / "resume"
    args = {"output_dir": str(out), "cases_path": str(manifest), "device": "cpu"}
    assert _job(args).returncode == 0
    rec = json.loads((out / "sub-01_ses-1" / "case.json").read_text())
    (fp,) = rec["inputs"]
    assert set(fp) == {"path", "size", "mtime_ns", "sha256"} and len(fp["sha256"]) == 64

    anat = workspace / "ds" / "sub-01"
    # ses-1: touched only (new mtime, same content) -> still done.
    t1 = anat / "ses-1" / "anat" / "sub-01_ses-1_T1w.nii.gz"
    os.utime(t1, ns=(fp["mtime_ns"] + 10**9, fp["mtime_ns"] + 10**9))
    # ses-2: the same path rewritten with other content.
    write_nifti(anat / "ses-2" / "anat" / "sub-01_ses-2_T1w.nii.gz", zooms=(1.0, 1.0, 1.1))
    # ses-3: the same case id, another file.
    other = anat / "ses-3" / "anat" / "sub-01_ses-3_run-2_T1w.nii.gz"
    write_nifti(other)
    manifest.write_text(manifest.read_text().replace("sub-01_ses-3_T1w", "sub-01_ses-3_run-2_T1w"))

    req = prepare_brain_batch(**args)  # pyright: ignore[reportArgumentType]
    assert req["already_done"] == ["sub-01_ses-1"]
    assert sorted(req["inputs_changed"]) == ["sub-01_ses-2", "sub-01_ses-3"]
    # The table does not show stale volumes for the changed cases.
    from medmcp_neuro_core.tools.brain_batch import summary_rows

    status = {r["case_id"]: r["status"] for r in summary_rows(req)}
    assert status == {"sub-01_ses-1": "done", "sub-01_ses-2": "pending", "sub-01_ses-3": "pending"}

    assert _job(args).returncode == 0
    (job,) = brain_batch_status()["jobs"]
    assert job["skipped_already_done"] == 1 and job["rerun_inputs_changed"] == 2
    assert job["done"] == 2
    rec3 = json.loads((out / "sub-01_ses-3" / "case.json").read_text())
    assert rec3["inputs"][0]["path"] == str(other)
    assert prepare_brain_batch(**args)["inputs_changed"] == []  # pyright: ignore[reportArgumentType]


def test_tool_reports_reruns(workspace: Path, fakes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool result counts cases that run again because their inputs changed."""
    manifest = _dataset(workspace, {"sub-01": ["ses-1"]})
    out = workspace / "r2"
    assert (
        _job({"output_dir": str(out), "cases_path": str(manifest), "device": "cpu"}).returncode == 0
    )
    write_nifti(workspace / "ds/sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz", zooms=(1.0, 1.0, 1.2))
    monkeypatch.setenv("MEDMCP_JOBS", "1")
    result = segment_brain_batch(str(out), str(manifest), device="cpu")
    assert result["n_rerun_inputs_changed"] == 1 and result["n_to_run"] == 1
    assert result["rerun_inputs_changed"] == ["sub-01_ses-1"]
