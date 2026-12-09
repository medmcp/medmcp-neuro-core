"""Shared fixtures: a workspace, synthetic images and synthetic FreeSurfer outputs.

Nothing here comes from a real scan. The stats files are made-up numbers in
FreeSurfer's exact file format, so the parsers are tested against the format and
the tests carry no third-party data.
"""

import socket
import time
from collections.abc import Iterator
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ASEG_STATS = """\
# Title Segmentation Statistics
#
# generating_program mri_segstats
# subjectname synth01
# Measure BrainSeg, BrainSegVol, Brain Segmentation Volume, 1100000.000000, mm^3
# Measure BrainSegNotVent, BrainSegVolNotVent, Brain Seg Volume Without Ventricles, 1090000.0, mm^3
# Measure Cortex, CortexVol, Total cortical gray matter volume, 450000.500000, mm^3
# Measure TotalGray, TotalGrayVol, Total gray matter volume, 610000.250000, mm^3
# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total Intracranial Vol, 1500000.125, mm^3
# NTableCols 10
# ColHeaders Index SegId NVoxels Volume_mm3 StructName normMean normStdDev normMin normMax normRange
1 4 4000 4100.5 Left-Lateral-Ventricle 38.0000 13.0000 11.0000 92.0000 81.0000
2 17 3900 3950.3 Left-Hippocampus 74.0000 7.0000 20.0000 100.0000 80.0000
3 53 4000 4050.0 Right-Hippocampus 74.0000 6.0000 43.0000 97.0000 54.0000
4 72 0 0.0 5th-Ventricle 0.0000 0.0000 0.0000 0.0000 0.0000
"""

APARC_TEMPLATE = """\
# Table of FreeSurfer cortical parcellation anatomical statistics
#
# generating_program mris_anatomical_stats
# hemi {hemi}
# Measure Cortex, NumVert, Number of Vertices, {nvert}, unitless
# Measure Cortex, WhiteSurfArea, White Surface Total Area, {area}, mm^2
# Measure Cortex, MeanThickness, Mean Thickness, {thick}, mm
# NTableCols 10
# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd
bankssts 1500 1000 2300 2.370 0.430 0.090 0.015 9 1.0
entorhinal 600 400 1700 3.100 0.810 0.099 0.019 3 0.5
"""


def write_stats(subject: Path) -> Path:
    """Write synthetic aseg/lh.aparc/rh.aparc stats files into ``subject/stats``."""
    stats = subject / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    (stats / "aseg.stats").write_text(ASEG_STATS)
    (stats / "lh.aparc.stats").write_text(
        APARC_TEMPLATE.format(hemi="lh", nvert=120000, area="80000.5", thick="2.51234")
    )
    (stats / "rh.aparc.stats").write_text(
        APARC_TEMPLATE.format(hemi="rh", nvert=121000, area="81000.25", thick="2.52345")
    )
    return subject


def write_fs_nifti(path: Path, shape: tuple[int, ...], zooms: tuple[float, ...]) -> Path:
    """A small NIfTI with the given shape and voxel sizes (data: zeros)."""
    affine = np.diag([*zooms[:3], 1.0])
    img = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine)
    img.header.set_zooms(zooms)
    nib.save(img, str(path))  # pyright: ignore[reportUnknownMemberType]
    return path


@pytest.fixture(autouse=True)
def _default_workspace(  # pyright: ignore[reportUnusedFunction]
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every test runs in a workspace (``tmp_path``) unless it names another.

    Where outputs go depends on the workspace (MedMCP's file convention); without
    this, the host's own mounts would decide it.
    """
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A workspace root (``MEDMCP_WORKSPACE``) with no licence in it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(ws))
    monkeypatch.delenv("MEDMCP_JOBS", raising=False)
    yield ws


# A made-up licence in FreeSurfer's license.txt layout (email, number, key, key).
# Not a real key: tests never touch a real licence file.
FAKE_LICENCE = "synthetic.user@example.org\n00000\n *FAKEKEYNOTREAL\n FSFAKEFAKEFAKE\n"


def write_fake_licence(path: Path) -> Path:
    """Write the synthetic licence to *path* (creating its folder)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(FAKE_LICENCE)
    return path


@pytest.fixture
def licence(workspace: Path) -> Path:
    """A synthetic licence file at the default location (not a real key)."""
    return write_fake_licence(workspace / ".medmcp-workspace" / "licenses" / "freesurfer.txt")


@pytest.fixture
def t1(workspace: Path) -> Path:
    """A 1 mm isotropic 3D T1 in the workspace."""
    return write_fs_nifti(workspace / "sub-01_T1w.nii.gz", (64, 64, 48), (1.0, 1.0, 1.0))


def write_running_job(workspace: Path, subject_id: str = "busy01", kind: str = "recon-all") -> str:
    """Record a job of this stack that is running elsewhere (fresh heartbeat).

    Returns its job id. Nothing runs: only the record a real job keeps in the workspace.
    """
    from medmcp_neuro_core.tools.freesurfer import _jobs

    subject = workspace / "subjects" / subject_id
    job_id = _jobs.job_id_for(subject)
    _jobs.write_state(
        workspace / ".medmcp-workspace" / "jobs" / "freesurfer" / job_id,
        {
            "job_id": job_id,
            "kind": kind,
            "status": "running",
            "hostname": socket.gethostname() + "-job-container",
            "pid": 1,
            "started_at": time.time() - 600,
            "heartbeat_at": time.time(),
            "subject_id": subject_id,
            "subject_dir": str(subject),
        },
    )
    return job_id
