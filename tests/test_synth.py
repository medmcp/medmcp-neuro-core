"""Tests for run_synthseg / run_synthsr (FreeSurfer's mri_synthseg / mri_synthsr mocked)."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import nibabel as nib
import numpy as np
import pytest

from medmcp_neuro_core.tools.freesurfer import synth
from medmcp_neuro_core.tools.freesurfer.synth import run_synthseg, run_synthsr

_RUN = "medmcp_neuro_core.tools.freesurfer.synth.subprocess.run"
_GPUS = "medmcp_neuro_core.tools.freesurfer.synth.free_gpus"

_VOLUMES = (
    "subject,total intracranial,left cerebral white matter,left hippocampus\n"
    "/tmp/x/input.nii.gz,1500000.0,250000.0,4000.0\n"
)
_QC = (
    "subject,general white matter,general grey matter,hippocampus+amygdala\n"
    "/tmp/x/input.nii.gz,0.84,0.73,0.61\n"
)


def _no_gpus() -> list[tuple[int, float]]:
    return []


@pytest.fixture(autouse=True)
def _installation(  # pyright: ignore[reportUnusedFunction]
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fake /opt/synth (the tools check its files exist), and no GPU unless a test says so."""
    home = tmp_path / "opt-synth"
    (home / "bin").mkdir(parents=True)
    (home / "venv" / "bin").mkdir(parents=True)
    for f in (
        home / "venv" / "bin" / "python",
        home / "bin" / "mri_synthseg",
        home / "bin" / "mri_synthsr",
    ):
        f.write_text("")
    monkeypatch.setenv("MEDMCP_SYNTH_HOME", str(home))
    monkeypatch.setattr(synth, "free_gpus", _no_gpus)
    monkeypatch.chdir(tmp_path)


def _write_nifti(
    path: Path, zooms: tuple[float, ...] = (1.0, 1.0, 5.0), shape: tuple[int, ...] = (8, 8, 4)
) -> Path:
    img = nib.Nifti1Image(np.ones(shape, dtype=np.float32), np.diag([*zooms[:3], 1.0]))
    img.header.set_zooms(zooms)
    nib.save(img, str(path))  # pyright: ignore[reportUnknownMemberType]
    return path


def _arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def _fake_run(cmd: list[str], **kwargs: Any) -> MagicMock:
    """Write what mri_synthseg / mri_synthsr would write, at 1 mm."""
    _write_nifti(Path(_arg(cmd, "--o")), (1.0, 1.0, 1.0), (8, 8, 20))
    if "--vol" in cmd:
        Path(_arg(cmd, "--vol")).write_text(_VOLUMES)
    if "--qc" in cmd:
        Path(_arg(cmd, "--qc")).write_text(_QC)
    kwargs["stdout"].write("done\n")
    proc = MagicMock()
    proc.returncode = 0
    return proc


def _synthseg(
    inp: Path, side_effect: Any = _fake_run, **kwargs: Any
) -> tuple[dict[str, Any], MagicMock]:
    with patch(_RUN, side_effect=side_effect) as run:
        result = run_synthseg(inp, **kwargs)
    return dict(result), run


def _synthsr(
    inp: Path, side_effect: Any = _fake_run, **kwargs: Any
) -> tuple[dict[str, Any], MagicMock]:
    with patch(_RUN, side_effect=side_effect) as run:
        result = run_synthsr(inp, **kwargs)
    return dict(result), run


# --- inputs ---


def test_missing_input_raises(tmp_path: Path) -> None:
    """FileNotFoundError when the input does not exist."""
    with pytest.raises(FileNotFoundError, match="Input not found"):
        run_synthseg(tmp_path / "missing.nii.gz")


def test_non_image_extension_raises(tmp_path: Path) -> None:
    """A file that is not NIfTI/MGZ is refused before anything runs."""
    f = tmp_path / "scan.dcm"
    f.write_bytes(b"x")
    with pytest.raises(ValueError, match="NIfTI"):
        run_synthsr(f)


def test_4d_input_raises(tmp_path: Path) -> None:
    """A 4-D series is refused: one 3-D volume per call."""
    inp = _write_nifti(tmp_path / "bold.nii.gz", (2.0, 2.0, 2.0, 1.0), (4, 4, 4, 3))
    with pytest.raises(ValueError, match="3-D"):
        run_synthseg(inp)


def test_unknown_device_raises(tmp_path: Path) -> None:
    """Only auto, cuda and cpu: TensorFlow has no Apple MPS build here."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with pytest.raises(ValueError, match="device"):
        run_synthseg(inp, device="mps")  # pyright: ignore[reportArgumentType]


def test_cuda_without_gpu_raises(tmp_path: Path) -> None:
    """An explicit device="cuda" with no visible GPU is an error, not a silent CPU run."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with pytest.raises(RuntimeError, match="no NVIDIA GPU"):
        run_synthsr(inp, device="cuda")


def test_bad_threads_raise(tmp_path: Path) -> None:
    """A thread count below 1 is refused."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with pytest.raises(ValueError, match="threads"):
        run_synthsr(inp, threads=0)


def test_ct_and_lowfield_together_raise(tmp_path: Path) -> None:
    """SynthSR has one model per scan type; ct and lowfield exclude each other."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with pytest.raises(ValueError, match="ct and lowfield"):
        run_synthsr(inp, ct=True, lowfield=True)


def test_missing_installation_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing /opt/synth is reported, not a bare FileNotFoundError from subprocess."""
    monkeypatch.setenv("MEDMCP_SYNTH_HOME", str(tmp_path / "nowhere"))
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with pytest.raises(RuntimeError, match="mri_synthseg"):
        run_synthseg(inp)


# --- SynthSeg ---


def test_synthseg_default_command(tmp_path: Path) -> None:
    """Defaults: robust model, volumes, QC, CPU without a GPU, the threads; nothing optional."""
    inp = _write_nifti(tmp_path / "sub-01_FLAIR.nii.gz")
    _, run = _synthseg(inp, threads=1)
    cmd = run.call_args.args[0]
    assert cmd[0].endswith("opt-synth/venv/bin/python")
    assert cmd[1].endswith("opt-synth/bin/mri_synthseg")
    assert _arg(cmd, "--i") == str(inp)
    assert {"--robust", "--cpu", "--vol", "--qc"} <= set(cmd)
    assert not {"--parc", "--ct", "--keepgeom"} & set(cmd)
    assert _arg(cmd, "--threads") == "1"


def test_synthseg_optional_flags(tmp_path: Path) -> None:
    """parcellation, ct and keep_input_grid map to --parc, --ct, --keepgeom."""
    inp = _write_nifti(tmp_path / "ct.nii.gz")
    _, run = _synthseg(
        inp, robust=False, parcellation=True, qc=False, ct=True, keep_input_grid=True, threads=1
    )
    cmd = run.call_args.args[0]
    assert {"--parc", "--ct", "--keepgeom"} <= set(cmd)
    assert not {"--robust", "--qc"} & set(cmd)


def test_synthseg_child_environment(tmp_path: Path) -> None:
    """The child gets the minimal FreeSurfer home, Keras 2 and no GPU."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    _, run = _synthseg(inp, threads=1)
    env = run.call_args.kwargs["env"]
    assert env["FREESURFER_HOME"].endswith("opt-synth")
    assert env["TF_USE_LEGACY_KERAS"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"


def test_synthseg_outputs(tmp_path: Path) -> None:
    """Names follow the MedMCP convention; the CSV names the input; ICV in cm3."""
    inp = _write_nifti(tmp_path / "sub-01_FLAIR.nii.gz")
    result, _ = _synthseg(inp, threads=1)
    seg = Path(result["segmentation_path"])
    assert seg == tmp_path / "sub-01_FLAIR_desc-synthseg_dseg.nii.gz"
    assert seg.exists() and seg.with_name(seg.name.replace(".nii.gz", ".json")).exists()
    assert result["input_voxel_size_mm"] == [1.0, 1.0, 5.0]
    assert result["output_voxel_size_mm"] == [1.0, 1.0, 1.0]
    vol = Path(result["volumes_csv_path"])
    assert vol.name == "sub-01_FLAIR_desc-synthseg_volumes.csv"
    assert vol.read_text().splitlines()[1].startswith("sub-01_FLAIR.nii.gz,")
    assert result["total_intracranial_cm3"] == 1500.0
    assert len(result["sidecar_paths"]) == 3
    assert not list(tmp_path.glob(".synthseg-*"))


def test_synthseg_qc_below_threshold_warns(tmp_path: Path) -> None:
    """A QC group below 0.65 is listed and warned about."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    result, _ = _synthseg(inp, threads=1)
    assert result["qc_scores"]["hippocampus+amygdala"] == 0.61
    assert result["qc_below_threshold"] == ["hippocampus+amygdala"]
    assert any("hippocampus+amygdala" in w for w in result["warnings"])
    assert "warnings" in result["_render"]


def test_synthseg_without_qc(tmp_path: Path) -> None:
    """qc=False writes no QC CSV and no QC sidecar."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    result, _ = _synthseg(inp, qc=False, threads=1)
    assert result["qc_csv_path"] is None
    assert result["qc_scores"] == {}
    assert len(result["sidecar_paths"]) == 2


def test_synthseg_failure_raises_with_log_tail(tmp_path: Path) -> None:
    """A failed run raises with the end of the upstream log."""

    def fail(cmd: list[str], **kwargs: Any) -> MagicMock:
        kwargs["stdout"].write("Traceback: model file missing\n")
        proc = MagicMock()
        proc.returncode = 1
        return proc

    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with pytest.raises(RuntimeError, match="model file missing"):
        _synthseg(inp, side_effect=fail, threads=1)


def test_synthseg_missing_output_raises(tmp_path: Path) -> None:
    """A run that exits 0 without output is an error, not a silent success."""

    def no_output(cmd: list[str], **kwargs: Any) -> MagicMock:
        proc = MagicMock()
        proc.returncode = 0
        return proc

    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with pytest.raises(RuntimeError, match="wrote no"):
        _synthseg(inp, side_effect=no_output, threads=1)


# --- SynthSR ---


def test_synthsr_default_command_and_output(tmp_path: Path) -> None:
    """Defaults: CPU, sharpening on; output beside the input with a sidecar."""
    inp = _write_nifti(tmp_path / "sub-01_T2w.nii.gz")
    result, run = _synthsr(inp, threads=1)
    cmd = run.call_args.args[0]
    assert cmd[1].endswith("opt-synth/bin/mri_synthsr")
    assert "--cpu" in cmd
    assert not {"--ct", "--lowfield", "--disable_sharpening"} & set(cmd)
    out = Path(result["output_path"])
    assert out == tmp_path / "sub-01_T2w_desc-synthsr.nii.gz"
    assert out.exists() and Path(result["sidecar_path"]).exists()
    assert result["output_voxel_size_mm"] == [1.0, 1.0, 1.0]
    assert "synthesised" in result["note"]


def test_synthsr_optional_flags(tmp_path: Path) -> None:
    """The options lowfield and sharpen=False map to --lowfield and --disable_sharpening."""
    inp = _write_nifti(tmp_path / "swoop.nii.gz")
    _, run = _synthsr(inp, lowfield=True, sharpen=False, threads=1)
    cmd = run.call_args.args[0]
    assert {"--lowfield", "--disable_sharpening"} <= set(cmd)


def test_synthsr_output_dir(tmp_path: Path) -> None:
    """An output_dir the user asked for is used as given."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    result, _ = _synthsr(inp, output_dir=tmp_path / "out", threads=1)
    assert Path(result["output_path"]).parent == tmp_path / "out"


# --- devices ---


def test_auto_uses_the_gpu_with_most_free_memory(tmp_path: Path) -> None:
    """auto: the GPU with the most free memory if it has enough; autotuning off; no --cpu."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with patch(_GPUS, return_value=[(0, 10.0), (1, 46.0)]):
        result, run = _synthseg(inp, threads=1)
    cmd, env = run.call_args.args[0], run.call_args.kwargs["env"]
    assert "--cpu" not in cmd
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["TF_CUDNN_USE_AUTOTUNE"] == "0"
    assert result["device"] == "cuda"
    assert not [w for w in result["warnings"] if "GPU" in w or "CPU" in w]


def test_auto_with_too_little_gpu_memory_runs_on_cpu(tmp_path: Path) -> None:
    """auto: a GPU short of memory (e.g. the language model holds it) means the CPU, said so."""
    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with patch(_GPUS, return_value=[(0, 12.0)]):
        result, run = _synthsr(inp, threads=1)
    assert "--cpu" in run.call_args.args[0]
    assert result["device"] == "cpu"
    assert any("12 GB free" in w and "CPU" in w for w in result["warnings"])


def test_gpu_failure_falls_back_to_cpu(tmp_path: Path) -> None:
    """A run that fails on the GPU (e.g. out of memory) runs again on the CPU, with a warning."""
    calls: list[list[str]] = []

    def oom_then_ok(cmd: list[str], **kwargs: Any) -> MagicMock:
        calls.append(cmd)
        if "--cpu" not in cmd:
            kwargs["stdout"].write("ResourceExhaustedError: OOM when allocating tensor\n")
            proc = MagicMock()
            proc.returncode = 1
            return proc
        return _fake_run(cmd, **kwargs)

    inp = _write_nifti(tmp_path / "t2.nii.gz")
    with patch(_GPUS, return_value=[(0, 40.0)]):
        result, _ = _synthseg(inp, side_effect=oom_then_ok, threads=1)
    assert len(calls) == 2 and "--cpu" in calls[1]
    assert result["device"] == "cpu"
    assert any("OOM" in w and "CPU instead" in w for w in result["warnings"])
    assert Path(result["segmentation_path"]).exists()


def test_free_gpus_respects_cuda_visible_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """nvidia-smi's GPUs, restricted to CUDA_VISIBLE_DEVICES; none when it hides them all."""
    out = MagicMock(stdout="0, 2048\n1, 40960\n")
    monkeypatch.undo()  # the real free_gpus, not the autouse stand-in
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with patch(_RUN, return_value=out):
        assert synth.free_gpus() == [(1, 40.0)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with patch(_RUN, return_value=out):
        assert synth.free_gpus() == []
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with patch(_RUN, side_effect=FileNotFoundError("nvidia-smi")):
        assert synth.free_gpus() == []
