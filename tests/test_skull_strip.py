"""Tests for skull_strip tool."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from medmcp_neuro_core.tools._neuro import Device
from medmcp_neuro_core.tools.skull_strip import skull_strip
from tests.images import write_nifti

_SUBPROCESS_RUN = "medmcp_neuro_core.tools.skull_strip.subprocess.run"


def _mock_subprocess_run(
    cmd: list[str],
    *,
    input: str,
    capture_output: bool,
    text: bool,
    timeout: int,
) -> MagicMock:
    """Fake subprocess.run: touch brain_path and write ok result to result_path."""
    args = json.loads(input)
    Path(args["brain_path"]).touch()
    Path(args["result_path"]).write_text(json.dumps({"ok": True}))
    result = MagicMock()
    result.returncode = 0
    result.stdout = ""
    result.stderr = ""
    return result


def _run_with_mock(
    tmp_path: Path,
    device: Device = "cpu",
    filename: str = "sub-01_T1w.nii.gz",
) -> tuple[dict[str, object], MagicMock]:
    """Run skull_strip with subprocess.run mocked; return (result, mock_run)."""
    inp = tmp_path / filename
    write_nifti(inp)
    with patch(_SUBPROCESS_RUN, side_effect=_mock_subprocess_run) as mock_run:
        result = skull_strip(inp, device=device)
    return result, mock_run  # type: ignore[return-value]


# --- input validation ---


def test_missing_input_raises(tmp_path: Path) -> None:
    """FileNotFoundError when input_path does not exist."""
    with pytest.raises(FileNotFoundError, match="Input not found"):
        skull_strip(tmp_path / "nonexistent.nii.gz")


def test_truncated_input_is_refused(tmp_path: Path) -> None:
    """A .nii.gz cut short keeps its header; HD-BET must not run on it."""
    whole = write_nifti(tmp_path / "whole.nii.gz").read_bytes()
    inp = tmp_path / "sub-01_T1w.nii.gz"
    inp.write_bytes(whole[: len(whole) // 2])
    with (
        patch(_SUBPROCESS_RUN, side_effect=_mock_subprocess_run) as run,
        pytest.raises(ValueError, match="truncated or corrupt"),
    ):
        skull_strip(inp, device="cpu")
    run.assert_not_called()


# --- output location ---


def test_output_written_next_to_input_by_default(tmp_path: Path) -> None:
    """When output_dir is omitted, skull-stripped file is written next to the input."""
    inp = tmp_path / "brain.nii.gz"
    write_nifti(inp)
    with patch(_SUBPROCESS_RUN, side_effect=_mock_subprocess_run):
        result = skull_strip(inp)
    assert Path(result["brain_path"]).parent == tmp_path


def test_output_written_to_output_dir(tmp_path: Path) -> None:
    """When output_dir is given, skull-stripped file is written there."""
    inp = tmp_path / "brain.nii.gz"
    write_nifti(inp)
    out_dir = tmp_path / "stripped"
    with patch(_SUBPROCESS_RUN, side_effect=_mock_subprocess_run):
        result = skull_strip(inp, output_dir=out_dir)
    assert result["brain_path"] == str(out_dir / "brain_desc-hdbet.nii.gz")
    assert out_dir.exists()


# --- subprocess arguments ---


def test_cpu_disables_tta(tmp_path: Path) -> None:
    """Subprocess receives use_tta=False when device is cpu."""
    _, mock_run = _run_with_mock(tmp_path, device="cpu")
    call_args = json.loads(mock_run.call_args[1]["input"])
    assert call_args["use_tta"] is False


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_accelerator_enables_tta(tmp_path: Path, device: Device) -> None:
    """Subprocess receives use_tta=True for GPU/MPS devices."""
    _, mock_run = _run_with_mock(tmp_path, device=device)
    call_args = json.loads(mock_run.call_args[1]["input"])
    assert call_args["use_tta"] is True


def test_auto_resolves_to_accelerator_and_enables_tta(tmp_path: Path) -> None:
    """device='auto' resolves via resolve_device; an accelerator enables TTA and is reported."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    with (
        patch("medmcp_neuro_core.tools.skull_strip.resolve_device", return_value="cuda"),
        patch(_SUBPROCESS_RUN, side_effect=_mock_subprocess_run) as mock_run,
    ):
        result = skull_strip(inp, device="auto")
    assert result["device"] == "cuda"
    assert json.loads(mock_run.call_args[1]["input"])["use_tta"] is True


def test_auto_resolving_to_cpu_disables_tta(tmp_path: Path) -> None:
    """device='auto' resolving to cpu disables TTA and reports the resolved device."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    with (
        patch("medmcp_neuro_core.tools.skull_strip.resolve_device", return_value="cpu"),
        patch(_SUBPROCESS_RUN, side_effect=_mock_subprocess_run) as mock_run,
    ):
        result = skull_strip(inp, device="auto")
    assert result["device"] == "cpu"
    assert json.loads(mock_run.call_args[1]["input"])["use_tta"] is False


def test_subprocess_receives_correct_stem(tmp_path: Path) -> None:
    """Subprocess receives the NIfTI stem without extension."""
    _, mock_run = _run_with_mock(tmp_path, filename="sub-01_T1w.nii.gz")
    call_args = json.loads(mock_run.call_args[1]["input"])
    assert call_args["stem"] == "sub-01_T1w"


def test_subprocess_receives_result_path(tmp_path: Path) -> None:
    """Subprocess receives a result_path for writing the outcome JSON."""
    _, mock_run = _run_with_mock(tmp_path)
    call_args = json.loads(mock_run.call_args[1]["input"])
    assert "result_path" in call_args


# --- return dict ---


def test_return_keys(tmp_path: Path) -> None:
    """Return dict contains required keys."""
    result, _ = _run_with_mock(tmp_path, filename="sub-01_T1w.nii.gz")
    assert result["brain_path"]
    assert result["input_path"]
    assert result["device"]
    assert result["_render"]


def test_return_paths_naming(tmp_path: Path) -> None:
    """brain_path is <stem>_desc-hdbet.nii.gz beside the input, with its sidecar."""
    result, _ = _run_with_mock(tmp_path, filename="sub-01_T1w.nii.gz")
    assert result["brain_path"] == str(tmp_path / "sub-01_T1w_desc-hdbet.nii.gz")
    assert result["sidecar_path"] == str(tmp_path / "sub-01_T1w_desc-hdbet.json")
    side = json.loads((tmp_path / "sub-01_T1w_desc-hdbet.json").read_text())
    assert side["GeneratedBy"][0] == {
        "Name": "medmcp-neuro-core",
        "Tool": "skull_strip",
        "Version": side["GeneratedBy"][0]["Version"],
    }
    assert side["Sources"] == [str(tmp_path / "sub-01_T1w.nii.gz")]
    assert side["Parameters"] == {
        "method": "HD-BET",
        "device": "cpu",
        "test_time_augmentation": False,
    }


def test_uncompressed_input_gives_compressed_output(tmp_path: Path) -> None:
    """HD-BET writes .nii.gz, whatever the input's extension."""
    result, _ = _run_with_mock(tmp_path, filename="scan.nii")
    assert result["brain_path"] == str(tmp_path / "scan_desc-hdbet.nii.gz")


def test_source_folder_outside_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source outside the workspace: derivatives go to results/medmcp/derived/."""
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(ws))
    (tmp_path / "data").mkdir()
    result, _ = _run_with_mock(tmp_path / "data", filename="sub-01_T1w.nii.gz")
    rel = (tmp_path / "data").resolve().relative_to("/")
    expected = ws / "results" / "medmcp" / "derived" / rel / "sub-01_T1w_desc-hdbet.nii.gz"
    assert result["brain_path"] == str(expected)


def test_render_contains_next_action(tmp_path: Path) -> None:
    """_render includes NEXT ACTION directive."""
    result, _ = _run_with_mock(tmp_path)
    assert "NEXT ACTION" in str(result["_render"])
