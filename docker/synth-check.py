"""Build-time check of SynthSeg and SynthSR (run in the synth stage).

Runs FreeSurfer's mri_synthseg (robust, parcellation, volumes, QC) and mri_synthsr
(standard and low-field) on a synthetic thick-slice head, as tools/freesurfer/synth.py
starts them: /opt/synth/venv's Python, FREESURFER_HOME=/opt/synth. On the CPU by
default (the image build has no GPU); SYNTH_CHECK_DEVICE=cuda runs it on the first GPU,
to check a built image on a GPU machine. Fails here, not in the middle of a run, if a model
file, the colour table or a dependency is missing or stops fitting. The image is
synthetic (nested ellipsoids), so only that the programs run and what they write is
checked, not how good the segmentation is.
"""

import csv
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

HOME = Path(os.environ.get("MEDMCP_SYNTH_HOME", "/opt/synth"))
PYTHON = sys.executable
DEVICE = os.environ.get("SYNTH_CHECK_DEVICE", "cpu")


def head(path: Path) -> None:
    """A 1 x 1 x 5 mm volume of nested ellipsoids: scalp, CSF, grey and white matter."""
    shape, zooms = (128, 128, 30), (1.0, 1.0, 5.0)
    grid = np.meshgrid(
        *[(np.arange(n) - n / 2) * z for n, z in zip(shape, zooms, strict=True)], indexing="ij"
    )
    r = np.sqrt((grid[0] / 70) ** 2 + (grid[1] / 85) ** 2 + (grid[2] / 65) ** 2)
    img = np.select([r < 0.55, r < 0.75, r < 0.82, r < 0.95], [110.0, 70.0, 20.0, 90.0], 0.0)
    img += np.random.default_rng(0).normal(0, 3, shape)
    affine = np.diag([*zooms, 1.0])
    affine[:3, 3] = -np.array(shape) * np.array(zooms) / 2
    nib.save(nib.Nifti1Image(img.astype(np.float32), affine), str(path))  # pyright: ignore


def run(script: str, *args: str) -> None:
    """Run one program as tools/freesurfer/synth.py does; exit with its log on failure."""
    env = dict(os.environ)
    env.update(
        FREESURFER_HOME=str(HOME),
        TF_USE_LEGACY_KERAS="1",
        TF_CPP_MIN_LOG_LEVEL="3",
        TF_CUDNN_USE_AUTOTUNE="0",
        TF_FORCE_GPU_ALLOW_GROWTH="true",
        CUDA_VISIBLE_DEVICES="-1" if DEVICE == "cpu" else "0",
    )
    cpu = ["--cpu"] if DEVICE == "cpu" else []
    cmd = [PYTHON, str(HOME / "bin" / script), *args, *cpu, "--threads", "4"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        # Diagnosis of an intermittent std::bad_alloc on amd64 CI runners (not memory: the check
        # peaks at ~5 GB with 12 GB free): run it once more without TensorFlow's oneDNN kernels and
        # report the outcome, but fail the build either way, since the tool runs with the defaults.
        retry = subprocess.run(
            cmd, env={**env, "TF_ENABLE_ONEDNN_OPTS": "0"}, capture_output=True, text=True
        )
        outcome = "succeeds" if retry.returncode == 0 else "fails too"
        sys.exit(
            f"{script} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}\n"
            f"diagnosis: with TF_ENABLE_ONEDNN_OPTS=0 the same run {outcome}\n{machine()}"
        )


def machine() -> str:
    """CPU model, flags of interest and free memory, for a failure report."""
    info = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    model = next(
        (
            line.split(":", 1)[1].strip()
            for line in info.splitlines()
            if line.startswith("model name")
        ),
        "?",
    )
    flags = next(
        (line.split(":", 1)[1].split() for line in info.splitlines() if line.startswith("flags")),
        [],
    )
    wanted = [f for f in flags if f.startswith(("avx512", "amx")) or f in ("avx2", "fma")]
    meminfo = (
        Path("/proc/meminfo").read_text().splitlines() if Path("/proc/meminfo").exists() else []
    )
    keys = ("MemTotal", "MemAvailable", "CommitLimit", "Committed_AS")
    mem = [line for line in meminfo if line.startswith(keys)]
    for knob in ("overcommit_memory", "overcommit_ratio"):
        path = Path("/proc/sys/vm") / knob
        mem.append(f"vm.{knob} = {path.read_text().strip() if path.exists() else '?'}")
    mem.append(f"RLIMIT_AS = {resource.getrlimit(resource.RLIMIT_AS)}")
    return f"cpu: {model}; {os.cpu_count()} cpus; flags: {' '.join(wanted)}\n" + "\n".join(mem)


def one_mm(path: Path) -> np.ndarray:
    """The voxels of an output, after checking it is 1 mm isotropic."""
    img = nib.load(str(path))  # pyright: ignore
    zooms = [round(float(z), 3) for z in img.header.get_zooms()[:3]]  # pyright: ignore
    assert zooms == [1.0, 1.0, 1.0], (path.name, zooms)
    return np.asarray(img.dataobj)  # pyright: ignore


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    head(d / "head.nii.gz")

    run(
        "mri_synthseg",
        "--i", str(d / "head.nii.gz"), "--o", str(d / "seg.nii.gz"),
        "--robust", "--parc", "--vol", str(d / "vol.csv"), "--qc", str(d / "qc.csv"),
    )  # fmt: skip
    labels = set(np.unique(one_mm(d / "seg.nii.gz")).astype(int).tolist())
    assert labels <= set(range(0, 3000)) and len(labels) > 1, labels
    with open(d / "vol.csv") as fh:
        header = next(csv.reader(fh))
    assert "total intracranial" in header, header
    with open(d / "qc.csv") as fh:
        assert "general white matter" in next(csv.reader(fh))

    for extra in ([], ["--lowfield"]):
        out = d / f"sr{len(extra)}.nii.gz"
        run("mri_synthsr", "--i", str(d / "head.nii.gz"), "--o", str(out), *extra)
        assert np.isfinite(one_mm(out)).all()

print(f"synthseg/synthsr ok ({DEVICE})")
print(machine())
