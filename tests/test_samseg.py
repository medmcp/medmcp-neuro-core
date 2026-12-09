"""run_samseg / run_samseg_long / samseg_stats, with stand-in SAMSEG and FreeSurfer programs.

The stand-ins write what SAMSEG writes that the stack reads (``samseg.stats``,
``sbtiv.stats``), so the whole job life cycle runs without SAMSEG or FreeSurfer. The
volumes are made-up numbers in SAMSEG's exact file format.
"""

import csv
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from medmcp_neuro_core.tools.freesurfer import _jobs
from medmcp_neuro_core.tools.freesurfer.recon import recon_all_status
from medmcp_neuro_core.tools.freesurfer.samseg import (
    long_steps,
    prepare_samseg,
    prepare_samseg_long,
    read_samseg_stats,
    run_samseg,
    run_samseg_long,
    samseg_command,
    samseg_stats,
)
from tests.conftest import write_fs_nifti, write_running_job

# SAMSEG's samseg.stats layout: three fields per line, sbTIV first.
SAMSEG_STATS = """\
# Measure Intra-Cranial, {icv}, mm^3
# Measure Unknown, 4200000.000000, mm^3
# Measure Left-Cerebral-White-Matter, 240000.500000, mm^3
# Measure Left-Hippocampus, 4100.250000, mm^3
# Measure Right-Hippocampus, 4200.750000, mm^3
# Measure Lesions, {lesions}, mm^3
"""

FAKE_RUN_SAMSEG = """#!/usr/bin/env bash
# Stand-in for run_samseg / run_samseg_long: --output <dir> ...
while [ $# -gt 0 ]; do case "$1" in --output) o="$2"; shift ;; esac; shift; done
mkdir -p "$o"
echo "$FS_LICENSE" > "$o/fs_license_seen.txt"
echo "$OMP_NUM_THREADS" > "$o/omp_threads.txt"
if [ -n "$FAKE_FAIL" ]; then echo "ValueError: images have different shapes"; exit 1; fi
write() { mkdir -p "$1"; printf '{stats}' > "$1/samseg.stats"; }
case "$(basename "$0")" in
  run_samseg) write "$o" ;;
  run_samseg_long) write "$o/tp001"; write "$o/tp002"; mkdir -p "$o/base" ;;
esac
""".replace("{stats}", SAMSEG_STATS.format(icv="1500000.0", lesions="12000.5").replace("\n", "\\n"))

# FreeSurfer's registration programs: each writes the file its last path argument names.
FAKE_FS_PROGRAM = """#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$(dirname "$0")/calls.txt"
for a in "$@"; do last="$a"; done
case "$(basename "$0")" in
  mri_coreg) while [ $# -gt 0 ]; do [ "$1" = --reg ] && touch "$2"; shift; done ;;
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
  mri_vol2vol) while [ $# -gt 0 ]; do [ "$1" = --o ] && touch "$2"; shift; done ;;
  *) touch "$last" ;;
esac
"""


@pytest.fixture
def fake_samseg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in SAMSEG environment (``MEDMCP_SAMSEG_HOME``)."""
    home = tmp_path / "samseg-home"
    (home / "bin").mkdir(parents=True)
    for name in ("run_samseg", "run_samseg_long"):
        script = home / "bin" / name
        script.write_text(FAKE_RUN_SAMSEG)
        script.chmod(0o755)
    monkeypatch.setenv("MEDMCP_SAMSEG_HOME", str(home))
    return home


@pytest.fixture
def fake_fs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in FreeSurfer tree (``MEDMCP_FREESURFER_HOME``) with the registration programs."""
    home = tmp_path / "fs-home"
    (home / "bin").mkdir(parents=True)
    for name in ("mri_coreg", "mri_robust_template", "mri_concatenate_lta", "mri_vol2vol"):
        script = home / "bin" / name
        script.write_text(FAKE_FS_PROGRAM)
        script.chmod(0o755)
    monkeypatch.setenv("MEDMCP_FREESURFER_HOME", str(home))
    return home


def _scan(workspace: Path, name: str) -> Path:
    return write_fs_nifti(workspace / name, (32, 32, 24), (1.0, 1.0, 1.0))


def _job(
    tool: str, arguments: Mapping[str, object], **env: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "medmcp_neuro_core.job", "call", tool, json.dumps(arguments)],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, **env},
    )


def test_cross_sectional_command(workspace: Path) -> None:
    """T1w + FLAIR: contrasts from the file names, co-registration, lesion pattern 0 1."""
    t1, flair = _scan(workspace, "sub-01_T1w.nii.gz"), _scan(workspace, "sub-01_FLAIR.nii.gz")
    req = prepare_samseg([str(t1), str(flair)], str(workspace / "samseg"), lesion=True, threads=2)
    assert req["contrasts"] == ["t1w", "flair"]
    assert req["lesion_mask_pattern"] == [0, 1]
    assert req["subject_dir"] == str(workspace / "samseg" / "sub-01_T1w")
    assert "license_path" not in req
    cmd = samseg_command(req)
    assert cmd[0].endswith("/bin/run_samseg")
    assert cmd[1:] == [
        "--input",
        str(t1),
        str(flair),
        "--output",
        req["subject_dir"],
        "--mode",
        "t1w",
        "flair",
        "--threads",
        "2",
        "--coregister",
        "--lesion",
        "--lesion-mask-pattern",
        "0",
        "1",
        "--pallidum-separate",
    ]


def test_single_t1_without_lesions(workspace: Path) -> None:
    """One T1: no co-registration, no lesion or pallidum options."""
    t1 = _scan(workspace, "IXI002-Guys-0828-T1.nii.gz")
    req = prepare_samseg([str(t1)], str(workspace / "out"), subject_id="ixi002")
    assert req["contrasts"] == ["t1w"] and req["lesion_mask_pattern"] is None
    cmd = samseg_command(req)
    assert "--coregister" not in cmd and "--lesion" not in cmd
    assert "--pallidum-separate" not in cmd


def test_input_checks(workspace: Path) -> None:
    """Contrast names, lesion pattern and existing folders are checked before anything runs."""
    t1, flair = _scan(workspace, "a_T1w.nii.gz"), _scan(workspace, "a_FLAIR.nii.gz")
    out = str(workspace / "out")
    with pytest.raises(ValueError, match="one name per image"):
        prepare_samseg([str(t1), str(flair)], out, contrasts=["t1w"])
    with pytest.raises(ValueError, match="only with lesion=True"):
        prepare_samseg([str(t1)], out, lesion_mask_pattern=[0])
    with pytest.raises(ValueError, match="one value per contrast"):
        prepare_samseg([str(t1), str(flair)], out, lesion=True, lesion_mask_pattern=[0, 2])
    with pytest.raises(ValueError, match="outside the workspace"):
        prepare_samseg([str(t1)], "/etc/out")
    with pytest.raises(FileNotFoundError):
        prepare_samseg([str(workspace / "missing.nii.gz")], out)
    (workspace / "out" / "a_T1w").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        prepare_samseg([str(t1)], out)
    # T1w only with lesions: allowed, with a warning.
    req = prepare_samseg([str(t1)], out, subject_id="b", lesion=True)
    assert req["lesion_mask_pattern"] == [0]
    assert any("FLAIR" in w for w in req["warnings"])


def test_core_job_request(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With MEDMCP_JOBS=1 the tool only validates and asks the core for a job."""
    monkeypatch.setenv("MEDMCP_JOBS", "1")
    t1 = _scan(workspace, "s1_T1w.nii.gz")
    result = run_samseg([str(t1)], str(workspace / "samseg"))
    assert result["status"] == "requested"
    assert result.get("medmcp_job") == {"name": "SAMSEG s1_T1w"}
    assert not (workspace / "samseg" / "s1_T1w").exists()


def test_busy_job_slot_waits(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another job of this stack holds the slot: nothing requested, a retry_call given."""
    monkeypatch.setenv("MEDMCP_JOBS", "1")
    busy = write_running_job(workspace)
    t1 = _scan(workspace, "s1_T1w.nii.gz")
    result = run_samseg([str(t1)], str(workspace / "samseg"))
    assert result["status"] == "waiting_for_job_slot"
    assert result["running_job"]["job_id"] == busy
    assert result["retry_call"]["tool"] == "run_samseg"
    assert result["retry_call"]["arguments"]["input_paths"] == [str(t1)]
    assert "medmcp_job" not in result


def test_job_runs_samseg_without_licence(workspace: Path, fake_samseg: Path) -> None:
    """The cross-sectional job runs with no licence anywhere and records done."""
    t1, flair = _scan(workspace, "p1_T1w.nii.gz"), _scan(workspace, "p1_FLAIR.nii.gz")
    args = {
        "input_paths": [str(t1), str(flair)],
        "output_dir": str(workspace / "samseg"),
        "lesion": True,
        "threads": 1,
    }
    proc = _job("run_samseg", args, FS_LICENSE="/nowhere/license.txt")
    assert proc.returncode == 0, proc.stderr + proc.stdout
    run = workspace / "samseg" / "p1_T1w"
    assert (run / "fs_license_seen.txt").read_text().strip() == ""
    assert (run / "omp_threads.txt").read_text().strip() == "1"
    status = recon_all_status(_jobs.job_id_for(run))
    assert status["pipeline"] == "SAMSEG"
    assert status["status"] == "done"
    assert status["recon_all_log"] is None

    stats = samseg_stats(str(run))
    assert stats["longitudinal"] is False
    assert stats["timepoints"] == [
        {"timepoint": "cross-sectional", "sbtiv_mm3": 1500000.0, "lesion_volume_mm3": 12000.5}
    ]
    assert stats["volumes_mm3"]["Left-Hippocampus"] == 4100.25
    with open(stats["summary_csv"]) as fh:
        assert list(csv.reader(fh)) == [
            ["timepoint", "sbtiv_mm3", "lesion_volume_mm3"],
            ["cross-sectional", "1500000.0", "12000.5"],
        ]


def test_job_records_samseg_failure(workspace: Path, fake_samseg: Path) -> None:
    """A failing SAMSEG is reported with its own error line."""
    t1 = _scan(workspace, "p2_T1w.nii.gz")
    proc = _job(
        "run_samseg", {"input_paths": [str(t1)], "output_dir": str(workspace / "s")}, FAKE_FAIL="1"
    )
    assert proc.returncode == 1
    status = recon_all_status("p2_T1w")
    assert status["status"] == "failed"
    assert "different shapes" in status["error"]


def test_longitudinal_needs_the_licence(workspace: Path) -> None:
    """No licence: licence_required, nothing created."""
    tps = [[str(_scan(workspace, f"tp{i}_T1w.nii.gz"))] for i in (1, 2)]
    result = run_samseg_long(tps, str(workspace / "long"))
    assert result["status"] == "licence_required"
    assert "registration" in (result["error"] or "")
    assert not (workspace / "long").exists()


def test_longitudinal_steps(workspace: Path, licence: Path) -> None:
    """Within-session registration, an unbiased base, resampling, then SAMSEG long."""
    tps = [
        [str(_scan(workspace, f"s{i}_T1w.nii.gz")), str(_scan(workspace, f"s{i}_FLAIR.nii.gz"))]
        for i in (1, 2)
    ]
    req = prepare_samseg_long(tps, str(workspace / "long"), subject_id="pt", threads=2)
    assert req["license_path"] == str(licence)
    steps = long_steps(req)
    programs = [cmd[0].rsplit("/", 1)[-1] for _, cmd in steps]
    assert programs == [
        "mri_coreg",
        "mri_coreg",
        "mri_robust_template",
        "mri_vol2vol",
        "mri_concatenate_lta",
        "mri_vol2vol",
        "mri_vol2vol",
        "mri_concatenate_lta",
        "mri_vol2vol",
        "run_samseg_long",
    ]
    last = steps[-1][1]
    pre = workspace / "long" / "pt" / "preproc"
    assert last[last.index("--timepoint") + 1 : last.index("--timepoint") + 3] == [
        str(pre / "tp001" / "t1w.base.mgz"),
        str(pre / "tp001" / "flair.base.mgz"),
    ]
    assert last[-6:] == ["--mode", "t1w", "flair", "--threads", "2", "--pallidum-separate"]
    with pytest.raises(ValueError, match="same contrasts"):
        prepare_samseg_long([tps[0], tps[1][:1]], str(workspace / "long"))
    with pytest.raises(ValueError, match="at least two"):
        prepare_samseg_long(tps[:1], str(workspace / "long"))


def test_longitudinal_job(workspace: Path, licence: Path, fake_samseg: Path, fake_fs: Path) -> None:
    """The longitudinal job runs every registration step with the licence, then SAMSEG."""
    tps = [[str(_scan(workspace, f"v{i}_T1w.nii.gz"))] for i in (1, 2)]
    args = {"timepoints": tps, "output_dir": str(workspace / "long"), "threads": 1}
    proc = _job("run_samseg_long", args)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    run = workspace / "long" / "v1_T1w"
    calls = (fake_fs / "bin" / "calls.txt").read_text().splitlines()
    assert [c.split()[0] for c in calls] == ["mri_robust_template", "mri_vol2vol", "mri_vol2vol"]
    assert (run / "fs_license_seen.txt").read_text().strip() == str(licence)
    status = recon_all_status(str(run))
    assert status["pipeline"] == "SAMSEG longitudinal" and status["status"] == "done"

    stats = samseg_stats(str(run))
    assert stats["longitudinal"] is True
    assert [t["timepoint"] for t in stats["timepoints"]] == ["tp001", "tp002"]
    assert stats["volumes_mm3"]["tp002"]["Right-Hippocampus"] == 4200.75


def test_stats_reader_and_unfinished_run(workspace: Path, tmp_path: Path) -> None:
    """samseg.stats is read verbatim; an unfinished run says so."""
    f = tmp_path / "samseg.stats"
    f.write_text(SAMSEG_STATS.format(icv="1400000.5", lesions="0.0"))
    rows = read_samseg_stats(f)
    assert rows[0] == ("Intra-Cranial", 1400000.5, "mm^3")
    assert ("Lesions", 0.0, "mm^3") in rows
    (workspace / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="not finished"):
        samseg_stats(str(workspace / "empty"))


def test_default_place_and_stats_follow_the_convention(workspace: Path, fake_samseg: Path) -> None:
    """Without output_dir the run lies in the results; its tables beside it, with sidecars."""
    t1 = _scan(workspace, "p3_T1w.nii.gz")
    (workspace / "ds" / "sub-03").mkdir(parents=True)
    t1 = t1.rename(workspace / "ds" / "sub-03" / t1.name)
    req = prepare_samseg([str(t1)], threads=1)
    subjects = workspace / "results" / "medmcp" / "neuro-core" / "ds" / "sub-03" / "samseg"
    assert req["subject_dir"] == str(subjects / "p3_T1w")
    proc = _job("run_samseg", {"input_paths": [str(t1)], "threads": 1})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    stats = samseg_stats(req["subject_dir"])
    assert stats["volumes_csv"] == str(subjects / "p3_T1w_samseg_volumes.csv")
    assert stats["summary_csv"] == str(subjects / "p3_T1w_samseg_summary.csv")
    assert stats["sidecar_paths"] == [
        str(subjects / "p3_T1w_samseg_volumes.json"),
        str(subjects / "p3_T1w_samseg_summary.json"),
    ]
    side = json.loads((subjects / "p3_T1w_samseg_summary.json").read_text())
    assert side["GeneratedBy"][0]["Tool"] == "samseg_stats"
    assert side["Sources"] == [str(subjects / "p3_T1w" / "samseg.stats")]


def test_stats_of_a_run_outside_the_results(workspace: Path, fake_samseg: Path) -> None:
    """A run in a folder the user named: its tables go to the results, under its folders."""
    t1 = _scan(workspace, "p4_T1w.nii.gz")
    args = {"input_paths": [str(t1)], "output_dir": str(workspace / "mine"), "threads": 1}
    proc = _job("run_samseg", args)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    stats = samseg_stats(str(workspace / "mine" / "p4_T1w"))
    results = workspace / "results" / "medmcp" / "neuro-core" / "mine"
    assert stats["volumes_csv"] == str(results / "p4_T1w_samseg_volumes.csv")
