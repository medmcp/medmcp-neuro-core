"""Tests for registration tools."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from medmcp_neuro_core.tools.registration import (
    ApplyTransformResult,
    CoregisterResult,
    RegisterToTemplateResult,
    TransformType,
    apply_transform,
    coregister,
    register_to_template,
)
from tests.images import write_nifti

_SUBPROCESS_RUN = "medmcp_neuro_core.tools.registration.subprocess.run"
_GET_TEMPLATE = "medmcp_neuro_core.tools.registration.get_mni152_1mm"
_CHECK_ANTSPY = "medmcp_neuro_core.tools.registration._check_antspy"


def _mock_register(cmd: list[str], *, input: str, **_kwargs: object) -> MagicMock:
    """Simulate _run_ants.py: touch output files and write result to result_path."""
    args: dict[str, object] = json.loads(input)
    outprefix = str(args["outprefix"])
    ants_type = str(args["type_of_transform"])
    out_registered = str(args["out_registered"])
    result_path = str(args["result_path"])

    Path(out_registered).touch()
    Path(outprefix + "0GenericAffine.mat").touch()
    fwd: list[str] = [outprefix + "0GenericAffine.mat"]
    inv: list[str] = [outprefix + "0GenericAffine.mat"]
    inv_flags: list[bool] = [True]

    if ants_type in ("SyN", "antsRegistrationSyNQuick[s]"):
        Path(outprefix + "1Warp.nii.gz").touch()
        Path(outprefix + "1InverseWarp.nii.gz").touch()
        fwd = [outprefix + "1Warp.nii.gz", outprefix + "0GenericAffine.mat"]
        inv = [outprefix + "0GenericAffine.mat", outprefix + "1InverseWarp.nii.gz"]
        inv_flags = [True, False]

    Path(result_path).write_text(
        json.dumps(
            {
                "ok": True,
                "fwdtransforms": fwd,
                "invtransforms": inv,
                "inverse_invert_flags": inv_flags,
            }
        )
    )
    mock = MagicMock()
    mock.returncode = 0
    mock.stderr = ""
    mock.stdout = ""
    return mock


def _mock_apply(cmd: list[str], *, input: str, **_kwargs: object) -> MagicMock:
    """Simulate _run_ants.py apply_transforms: touch the output file."""
    args: dict[str, object] = json.loads(input)
    Path(str(args["out_path"])).touch()
    Path(str(args["result_path"])).write_text(json.dumps({"ok": True}))
    mock = MagicMock()
    mock.returncode = 0
    mock.stderr = ""
    mock.stdout = ""
    return mock


# ── register_to_template ───────────────────────────────────────────────────────


def _run_register(
    tmp_path: Path,
    filename: str = "sub-01_T1w.nii.gz",
    transform_type: TransformType = "syn",
    template_name: str | None = None,
    output_dir: Path | None = None,
    skull_stripped: bool = False,
) -> RegisterToTemplateResult:
    inp = tmp_path / filename
    write_nifti(inp)
    tmpl = tmp_path / (template_name or "MNI152.nii.gz")
    write_nifti(tmpl)
    out = output_dir if output_dir is not None else tmp_path / "out"
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        return register_to_template(
            inp, transform_type=transform_type, skull_stripped=skull_stripped, output_dir=out
        )


def test_register_to_template_missing_input_raises(tmp_path: Path) -> None:
    """FileNotFoundError when input_path does not exist."""
    with (
        patch(_CHECK_ANTSPY),
        pytest.raises(FileNotFoundError, match="Input not found"),
    ):
        register_to_template(
            tmp_path / "nonexistent.nii.gz", transform_type="rigid", skull_stripped=False
        )


def test_register_to_template_missing_template_raises(tmp_path: Path) -> None:
    """FileNotFoundError when the resolved template does not exist."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmp_path / "missing.nii.gz"),
        pytest.raises(FileNotFoundError, match="Template not found"),
    ):
        register_to_template(inp, transform_type="syn", skull_stripped=False)


def test_register_to_template_bids_output_name(tmp_path: Path) -> None:
    """Registered image is named {stem}_space-MNI152NLin2009cAsym_desc-ants.nii.gz."""
    result = _run_register(tmp_path, filename="sub-01_T1w.nii.gz", transform_type="syn")
    assert result["registered_path"].endswith(
        "sub-01_T1w_space-MNI152NLin2009cAsym_desc-ants.nii.gz"
    )


def test_register_to_template_names_every_file(tmp_path: Path) -> None:
    """ANTs' transforms get the convention's names; every file has a sidecar."""
    out = tmp_path / "out"
    result = _run_register(tmp_path, transform_type="syn", output_dir=out)
    space = "MNI152NLin2009cAsym"
    affine = out / f"sub-01_T1w_to-{space}_desc-ants_xfm.mat"
    warp = out / f"sub-01_T1w_to-{space}_desc-ants_warp.nii.gz"
    inverse = out / f"sub-01_T1w_from-{space}_desc-ants_warp.nii.gz"
    assert result["forward_transforms"] == [str(warp), str(affine)]
    assert result["inverse_transforms"] == [str(affine), str(inverse)]
    assert sorted(result["transform_paths"]) == sorted([str(affine), str(warp), str(inverse)])
    registered = out / f"sub-01_T1w_space-{space}_desc-ants.nii.gz"
    assert sorted(p.name for p in out.iterdir()) == sorted(
        p.name
        for p in (
            registered,
            affine,
            warp,
            inverse,
            out / f"sub-01_T1w_space-{space}_desc-ants.json",
            out / f"sub-01_T1w_to-{space}_desc-ants_xfm.json",
            out / f"sub-01_T1w_to-{space}_desc-ants_warp.json",
            out / f"sub-01_T1w_from-{space}_desc-ants_warp.json",
        )
    ), "ANTs' scratch folder must be gone"
    assert len(result["sidecar_paths"]) == 4
    side = json.loads((out / f"sub-01_T1w_space-{space}_desc-ants.json").read_text())
    assert side["GeneratedBy"][0]["Tool"] == "register_to_template"
    assert side["Sources"] == [str(tmp_path / "sub-01_T1w.nii.gz"), str(tmp_path / "MNI152.nii.gz")]
    assert side["Parameters"]["transform_type"] == "syn"
    assert result["transform_prefix"] == str(out / f"sub-01_T1w_to-{space}_desc-ants")


def test_register_to_template_default_output_dir(tmp_path: Path) -> None:
    """When output_dir is omitted, output is written next to the input file."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    tmpl = tmp_path / "MNI152.nii.gz"
    write_nifti(tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = register_to_template(inp, transform_type="rigid", skull_stripped=False)
    assert Path(result["registered_path"]).parent == tmp_path


def test_register_to_template_synquick_payload(tmp_path: Path) -> None:
    """``synquick`` sends ANTsPy's name for it, antsRegistrationSyNQuick[s]."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    tmpl = tmp_path / "MNI152.nii.gz"
    write_nifti(tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register) as mock_run,
    ):
        register_to_template(inp, transform_type="synquick", skull_stripped=False)
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["type_of_transform"] == "antsRegistrationSyNQuick[s]"


def test_register_to_template_syn_payload(tmp_path: Path) -> None:
    """``syn`` sends type_of_transform=SyN to the subprocess."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    tmpl = tmp_path / "MNI152.nii.gz"
    write_nifti(tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register) as mock_run,
    ):
        register_to_template(inp, transform_type="syn", skull_stripped=False)
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["type_of_transform"] == "SyN"


def test_register_to_template_syn_forward_transforms(tmp_path: Path) -> None:
    """SyN forward_transforms contains warp then affine."""
    result = _run_register(tmp_path, transform_type="syn")
    fwd = result["forward_transforms"]
    assert any(t.endswith("_warp.nii.gz") for t in fwd)
    assert any(t.endswith("_xfm.mat") for t in fwd)
    warp_idx = next(i for i, t in enumerate(fwd) if t.endswith("_warp.nii.gz"))
    affine_idx = next(i for i, t in enumerate(fwd) if t.endswith("_xfm.mat"))
    assert warp_idx < affine_idx


def test_register_to_template_syn_inverse_transforms(tmp_path: Path) -> None:
    """SyN inverse_transforms contains affine and InverseWarp."""
    result = _run_register(tmp_path, transform_type="syn")
    inv = result["inverse_transforms"]
    assert any(t.endswith("_to-MNI152NLin2009cAsym_desc-ants_xfm.mat") for t in inv)
    assert any(t.endswith("_from-MNI152NLin2009cAsym_desc-ants_warp.nii.gz") for t in inv)


def test_register_to_template_syn_inverse_invert_flags(tmp_path: Path) -> None:
    """SyN inverse_invert_flags: True for affine, False for InverseWarp."""
    result = _run_register(tmp_path, transform_type="syn")
    assert result["inverse_invert_flags"] == [True, False]


def test_register_to_template_affine_transforms(tmp_path: Path) -> None:
    """Affine: single mat file in forward_transforms; inverse_invert_flags=[True]."""
    result = _run_register(tmp_path, transform_type="affine")
    assert len(result["forward_transforms"]) == 1
    assert result["forward_transforms"][0].endswith("_desc-ants_xfm.mat")
    assert result["inverse_invert_flags"] == [True]


def test_register_to_template_similarity_payload(tmp_path: Path) -> None:
    """Similarity sends type_of_transform=Similarity to the subprocess."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    tmpl = tmp_path / "MNI152.nii.gz"
    write_nifti(tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register) as mock_run,
    ):
        register_to_template(inp, transform_type="similarity", skull_stripped=False)
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["type_of_transform"] == "Similarity"


def test_register_to_template_custom_template_space_label(tmp_path: Path) -> None:
    """Space label is derived from a custom template's filename."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    custom_tmpl = tmp_path / "tpl_MNIPediatricAsym.nii.gz"
    write_nifti(custom_tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = register_to_template(
            inp, transform_type="rigid", skull_stripped=False, template_path=custom_tmpl
        )
    assert "MNIPediatricAsym" in result["registered_path"]


def test_register_to_template_templateflow_name_gives_the_space(tmp_path: Path) -> None:
    """A TemplateFlow file name (tpl-X_..._T1w) is in space X, not 'T1w'."""
    inp = write_nifti(tmp_path / "T1w.nii.gz")
    custom_tmpl = write_nifti(tmp_path / "tpl-MNIPediatricAsym_res-01_T1w.nii.gz")
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = register_to_template(
            inp, transform_type="rigid", skull_stripped=False, template_path=custom_tmpl
        )
    assert result["registered_path"] == str(
        tmp_path / "T1w_space-MNIPediatricAsym_desc-ants.nii.gz"
    )
    assert result["transform_paths"] == [
        str(tmp_path / "T1w_to-MNIPediatricAsym_desc-ants_xfm.mat")
    ]


def test_register_to_template_render_has_next_action(tmp_path: Path) -> None:
    """_render contains NEXT ACTION directive."""
    result = _run_register(tmp_path)
    assert "NEXT ACTION" in result["_render"]


def test_register_to_template_skull_stripped_calls_brain_template(tmp_path: Path) -> None:
    """skull_stripped=True passes skull_stripped=True to get_mni152_1mm."""
    inp = tmp_path / "sub-01_T1w_desc-brain.nii.gz"
    write_nifti(inp)
    tmpl = tmp_path / "MNI152_brain.nii.gz"
    write_nifti(tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl) as mock_tmpl,
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        register_to_template(
            inp, transform_type="rigid", output_dir=tmp_path / "out", skull_stripped=True
        )
    mock_tmpl.assert_called_once_with(skull_stripped=True, name="MNI152NLin2009cAsym")


def test_register_to_template_no_skull_stripped_calls_full_template(tmp_path: Path) -> None:
    """skull_stripped=False passes skull_stripped=False to get_mni152_1mm."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    tmpl = tmp_path / "MNI152.nii.gz"
    write_nifti(tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl) as mock_tmpl,
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        register_to_template(
            inp, transform_type="rigid", skull_stripped=False, output_dir=tmp_path / "out"
        )
    mock_tmpl.assert_called_once_with(skull_stripped=False, name="MNI152NLin2009cAsym")


def test_register_to_template_nlin6asym_template_name(tmp_path: Path) -> None:
    """template_name='MNI152NLin6Asym' resolves that template and sets BIDS space."""
    inp = tmp_path / "sub-01_T1w_desc-brain.nii.gz"
    write_nifti(inp)
    tmpl = tmp_path / "MNI152NLin6Asym_res-01_desc-brain_T1w.nii.gz"
    write_nifti(tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl) as mock_tmpl,
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = register_to_template(
            inp,
            transform_type="rigid",
            skull_stripped=True,
            output_dir=tmp_path / "out",
            template_name="MNI152NLin6Asym",
        )
    mock_tmpl.assert_called_once_with(skull_stripped=True, name="MNI152NLin6Asym")
    assert result["registered_path"].endswith(
        "sub-01_T1w_desc-brain_space-MNI152NLin6Asym_desc-ants.nii.gz"
    )
    assert 'output_space="MNI152NLin6Asym"' in result["_render"]


def test_register_to_template_custom_template_ignores_skull_stripped(tmp_path: Path) -> None:
    """When template_path is provided, skull_stripped has no effect on template selection."""
    inp = tmp_path / "sub-01_T1w_desc-brain.nii.gz"
    write_nifti(inp)
    custom_tmpl = tmp_path / "tpl_custom_brain.nii.gz"
    write_nifti(custom_tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE) as mock_tmpl,
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = register_to_template(
            inp,
            transform_type="rigid",
            output_dir=tmp_path / "out",
            template_path=custom_tmpl,
            skull_stripped=True,
        )
    mock_tmpl.assert_not_called()
    assert result["template_path"] == str(custom_tmpl)


def test_register_to_template_subprocess_receives_result_path(tmp_path: Path) -> None:
    """Subprocess payload includes result_path for writing the outcome JSON."""
    inp = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    tmpl = tmp_path / "MNI152.nii.gz"
    write_nifti(tmpl)
    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register) as mock_run,
    ):
        register_to_template(inp, transform_type="rigid", skull_stripped=False)
    payload = json.loads(mock_run.call_args[1]["input"])
    assert "result_path" in payload


# ── coregister ─────────────────────────────────────────────────────────────────


def _run_coregister(
    tmp_path: Path,
    fixed_name: str = "sub-01_T1w.nii.gz",
    moving_names: list[str] | None = None,
    transform_type: str = "rigid",
    output_dir: Path | None = None,
) -> CoregisterResult:
    if moving_names is None:
        moving_names = ["sub-01_FLAIR.nii.gz"]
    fixed = tmp_path / fixed_name
    write_nifti(fixed)
    moving = [tmp_path / n for n in moving_names]
    for m in moving:
        write_nifti(m)
    out = output_dir if output_dir is not None else tmp_path / "out"
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        return coregister(fixed, moving, transform_type=transform_type, output_dir=out)  # type: ignore[arg-type]


def test_coregister_missing_fixed_raises(tmp_path: Path) -> None:
    """FileNotFoundError when fixed_path does not exist."""
    moving = tmp_path / "sub-01_FLAIR.nii.gz"
    write_nifti(moving)
    with (
        patch(_CHECK_ANTSPY),
        pytest.raises(FileNotFoundError, match="Fixed image not found"),
    ):
        coregister(tmp_path / "nonexistent.nii.gz", [moving], transform_type="rigid")


def test_coregister_missing_moving_raises(tmp_path: Path) -> None:
    """FileNotFoundError when a moving image does not exist."""
    fixed = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(fixed)
    with (
        patch(_CHECK_ANTSPY),
        pytest.raises(FileNotFoundError, match="Moving image"),
    ):
        coregister(fixed, [tmp_path / "nonexistent.nii.gz"], transform_type="rigid")


def test_coregister_empty_moving_raises(tmp_path: Path) -> None:
    """ValueError when moving_paths is empty."""
    fixed = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(fixed)
    with (
        patch(_CHECK_ANTSPY),
        pytest.raises(ValueError, match="moving_paths must not be empty"),
    ):
        coregister(fixed, [], transform_type="rigid")


def test_coregister_bids_output_name(tmp_path: Path) -> None:
    """Registered image is named {moving_stem}_space-{fixed_label}_desc-ants.nii.gz."""
    result = _run_coregister(
        tmp_path,
        fixed_name="sub-01_T1w.nii.gz",
        moving_names=["sub-01_FLAIR.nii.gz"],
    )
    assert result["registered_paths"][0].endswith("sub-01_FLAIR_space-T1w_desc-ants.nii.gz")


def test_coregister_fixed_label_of_a_derivative(tmp_path: Path) -> None:
    """A skull-stripped fixed image is still a T1w: its BIDS suffix, not desc-hdbet."""
    result = _run_coregister(
        tmp_path,
        fixed_name="sub-01_T1w_desc-hdbet.nii.gz",
        moving_names=["sub-01_FLAIR.nii.gz"],
    )
    assert result["registered_paths"][0].endswith("sub-01_FLAIR_space-T1w_desc-ants.nii.gz")
    assert result["transform_paths"] == [
        str(tmp_path / "out" / "sub-01_FLAIR_to-T1w_desc-ants_xfm.mat")
    ]


def test_coregister_writes_beside_each_moving_image(tmp_path: Path) -> None:
    """Without output_dir each aligned image goes beside its own source, not the fixed one."""
    (tmp_path / "anat").mkdir()
    (tmp_path / "flair").mkdir()
    fixed = write_nifti(tmp_path / "anat" / "sub-01_T1w.nii.gz")
    moving = write_nifti(tmp_path / "flair" / "sub-01_FLAIR.nii.gz")
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = coregister(fixed, [moving], transform_type="rigid")
    assert result["registered_paths"] == [
        str(tmp_path / "flair" / "sub-01_FLAIR_space-T1w_desc-ants.nii.gz")
    ]
    assert (tmp_path / "flair" / "sub-01_FLAIR_to-T1w_desc-ants_xfm.json").is_file()
    assert sorted(p.name for p in (tmp_path / "anat").iterdir()) == ["sub-01_T1w.nii.gz"]


def test_coregister_default_output_dir(tmp_path: Path) -> None:
    """When output_dir is omitted, output is written next to the fixed image."""
    fixed = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(fixed)
    moving = tmp_path / "sub-01_FLAIR.nii.gz"
    write_nifti(moving)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = coregister(fixed, [moving], transform_type="rigid")
    assert Path(result["registered_paths"][0]).parent == tmp_path


def test_coregister_multiple_moving(tmp_path: Path) -> None:
    """All moving images produce registered outputs and transform prefixes."""
    result = _run_coregister(
        tmp_path,
        moving_names=["sub-01_FLAIR.nii.gz", "sub-01_T2w.nii.gz", "sub-01_b0.nii.gz"],
    )
    assert len(result["registered_paths"]) == 3
    assert len(result["transform_prefixes"]) == 3


def test_coregister_rigid_payload(tmp_path: Path) -> None:
    """Rigid sends type_of_transform=Rigid in subprocess payload."""
    fixed = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(fixed)
    moving = tmp_path / "sub-01_FLAIR.nii.gz"
    write_nifti(moving)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register) as mock_run,
    ):
        coregister(fixed, [moving], transform_type="rigid")
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["type_of_transform"] == "Rigid"


def test_coregister_affine_payload(tmp_path: Path) -> None:
    """Affine sends type_of_transform=Affine in subprocess payload."""
    fixed = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(fixed)
    moving = tmp_path / "sub-01_FLAIR.nii.gz"
    write_nifti(moving)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register) as mock_run,
    ):
        coregister(fixed, [moving], transform_type="affine")
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["type_of_transform"] == "Affine"


def test_coregister_render_has_next_action(tmp_path: Path) -> None:
    """_render contains NEXT ACTION directive."""
    result = _run_coregister(tmp_path)
    assert "NEXT ACTION" in result["_render"]


def test_coregister_render_lists_registered_paths(tmp_path: Path) -> None:
    """_render embeds the actual registered image paths."""
    result = _run_coregister(tmp_path, moving_names=["sub-01_FLAIR.nii.gz", "sub-01_T2w.nii.gz"])
    for p in result["registered_paths"]:
        assert p in result["_render"]


def test_coregister_similarity_payload(tmp_path: Path) -> None:
    """Similarity sends type_of_transform=Similarity in subprocess payload."""
    fixed = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(fixed)
    moving = tmp_path / "sub-01_FLAIR.nii.gz"
    write_nifti(moving)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register) as mock_run,
    ):
        coregister(fixed, [moving], transform_type="similarity")
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["type_of_transform"] == "Similarity"


def test_coregister_syn_forward_transforms(tmp_path: Path) -> None:
    """SyN coregister captures warp + affine in forward_transforms_list."""
    result = _run_coregister(tmp_path, transform_type="syn")
    fwd = result["forward_transforms_list"][0]
    assert any(t.endswith("sub-01_FLAIR_to-T1w_desc-ants_warp.nii.gz") for t in fwd)
    assert any(t.endswith("sub-01_FLAIR_to-T1w_desc-ants_xfm.mat") for t in fwd)


def test_coregister_synquick_inverse_invert_flags(tmp_path: Path) -> None:
    """SyNQuick coregister has correct inverse_invert_flags_list."""
    result = _run_coregister(tmp_path, transform_type="synquick")
    assert result["inverse_invert_flags_list"][0] == [True, False]


def test_coregister_rigid_forward_transforms_list(tmp_path: Path) -> None:
    """Rigid coregister forward_transforms_list contains the affine mat."""
    result = _run_coregister(tmp_path, transform_type="rigid")
    fwd = result["forward_transforms_list"][0]
    assert len(fwd) == 1
    assert fwd[0].endswith("_to-T1w_desc-ants_xfm.mat")


def test_coregister_subprocess_receives_result_path(tmp_path: Path) -> None:
    """Subprocess payload includes result_path for writing the outcome JSON."""
    fixed = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(fixed)
    moving = tmp_path / "sub-01_FLAIR.nii.gz"
    write_nifti(moving)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register) as mock_run,
    ):
        coregister(fixed, [moving], transform_type="rigid")
    payload = json.loads(mock_run.call_args[1]["input"])
    assert "result_path" in payload


# ── apply_transform ────────────────────────────────────────────────────────────


def _run_apply(
    tmp_path: Path,
    input_name: str = "sub-01_brainmask.nii.gz",
    ref_name: str = "sub-01_T1w_space-MNI152NLin2009cAsym.nii.gz",
    transforms: list[str] | None = None,
    interpolation: str = "Linear",
    output_space: str | None = None,
    invert_flags: list[bool] | None = None,
    output_dir: Path | None = None,
) -> ApplyTransformResult:
    inp = tmp_path / input_name
    ref = tmp_path / ref_name
    write_nifti(inp)
    write_nifti(ref)
    tfs = transforms or ["/path/to/1Warp.nii.gz", "/path/to/0GenericAffine.mat"]
    out = output_dir if output_dir is not None else tmp_path / "out"
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_apply),
    ):
        return apply_transform(
            inp,
            ref,
            tfs,
            output_dir=out,
            interpolation=interpolation,  # type: ignore[arg-type]
            output_space=output_space,
            invert_flags=invert_flags,
        )


def test_apply_transform_missing_input_raises(tmp_path: Path) -> None:
    """FileNotFoundError when input_path does not exist."""
    ref = tmp_path / "ref.nii.gz"
    write_nifti(ref)
    with (
        patch(_CHECK_ANTSPY),
        pytest.raises(FileNotFoundError, match="Input not found"),
    ):
        apply_transform(tmp_path / "nonexistent.nii.gz", ref, [])


def test_apply_transform_missing_reference_raises(tmp_path: Path) -> None:
    """FileNotFoundError when reference_path does not exist."""
    inp = tmp_path / "sub-01_brainmask.nii.gz"
    write_nifti(inp)
    with (
        patch(_CHECK_ANTSPY),
        pytest.raises(FileNotFoundError, match="Reference not found"),
    ):
        apply_transform(inp, tmp_path / "nonexistent.nii.gz", [])


def test_apply_transform_bids_output_name_from_reference(tmp_path: Path) -> None:
    """Space label is inferred from the BIDS suffix of reference_path."""
    result = _run_apply(
        tmp_path,
        input_name="sub-01_brainmask.nii.gz",
        ref_name="sub-01_T1w.nii.gz",
    )
    assert result["output_path"].endswith("sub-01_brainmask_space-T1w_desc-ants.nii.gz")
    side = json.loads(Path(result["sidecar_path"]).read_text())
    assert side["GeneratedBy"][0]["Tool"] == "apply_transform"
    assert side["Parameters"]["interpolation"] == "Linear"


def test_apply_transform_space_from_a_registered_reference(tmp_path: Path) -> None:
    """A reference that is itself registered names its space- part."""
    result = _run_apply(
        tmp_path,
        input_name="sub-01_brainmask.nii.gz",
        ref_name="sub-01_T1w_space-MNI152NLin2009cAsym_desc-ants.nii.gz",
    )
    assert result["output_path"] == str(
        tmp_path / "out" / "sub-01_brainmask_space-MNI152NLin2009cAsym_desc-ants.nii.gz"
    )


def test_apply_transform_default_output_dir(tmp_path: Path) -> None:
    """When output_dir is omitted, output is written next to the input file."""
    result = _run_apply(tmp_path, output_dir=None)
    assert result["output_path"].startswith(str(tmp_path) + "/")


def test_apply_transform_explicit_output_space(tmp_path: Path) -> None:
    """Explicit output_space overrides filename-derived label."""
    result = _run_apply(
        tmp_path,
        ref_name="MNI152NLin2009cAsym_res-01_T1w.nii.gz",
        output_space="MNI152NLin2009cAsym",
    )
    assert "space-MNI152NLin2009cAsym" in result["output_path"]


def test_apply_transform_interpolation_in_payload(tmp_path: Path) -> None:
    """Interpolation is forwarded in the subprocess JSON payload."""
    inp = tmp_path / "sub-01_brainmask.nii.gz"
    ref = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    write_nifti(ref)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_apply) as mock_run,
    ):
        apply_transform(inp, ref, [], interpolation="NearestNeighbor")
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["interpolator"] == "NearestNeighbor"


def test_apply_transform_transforms_in_payload(tmp_path: Path) -> None:
    """Transform paths are forwarded in the subprocess JSON payload."""
    tfs = ["/warp/1Warp.nii.gz", "/warp/0GenericAffine.mat"]
    inp = tmp_path / "sub-01_brainmask.nii.gz"
    ref = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    write_nifti(ref)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_apply) as mock_run,
    ):
        apply_transform(inp, ref, tfs)
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["transforms"] == tfs


def test_apply_transform_invert_flags_in_payload(tmp_path: Path) -> None:
    """invert_flags are forwarded in the subprocess JSON payload."""
    inp = tmp_path / "sub-01_brainmask.nii.gz"
    ref = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    write_nifti(ref)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_apply) as mock_run,
    ):
        apply_transform(inp, ref, ["/t.mat"], invert_flags=[True])
    payload = json.loads(mock_run.call_args[1]["input"])
    assert payload["invert_flags"] == [True]


def test_apply_transform_no_invert_flags_omits_key(tmp_path: Path) -> None:
    """When invert_flags is None, the payload key is omitted."""
    inp = tmp_path / "sub-01_brainmask.nii.gz"
    ref = tmp_path / "sub-01_T1w.nii.gz"
    write_nifti(inp)
    write_nifti(ref)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_apply) as mock_run,
    ):
        apply_transform(inp, ref, [])
    payload = json.loads(mock_run.call_args[1]["input"])
    assert "invert_flags" not in payload


def test_apply_transform_render_has_next_action(tmp_path: Path) -> None:
    """_render contains NEXT ACTION directive."""
    result = _run_apply(tmp_path)
    assert "NEXT ACTION" in result["_render"]


def test_every_transform_name_is_one_ants_accepts() -> None:
    """Each mapped name passes ANTsPy's own check (``SyNQuick`` did not, in production)."""
    ants = pytest.importorskip("ants")
    import numpy as np

    from medmcp_neuro_core.tools import registration

    names: dict[str, str] = registration._TRANSFORM_MAP  # pyright: ignore[reportPrivateUsage]
    img = ants.from_numpy(np.zeros((8, 8, 8), dtype="float32"))
    for name in names.values():
        try:
            ants.registration(img, img, type_of_transform=name, verbose=False)
        except ValueError as exc:
            assert "does not exist" not in str(exc), name
        except Exception:  # an all-zero image may fail later; only the name check matters
            pass


def test_child_error_message_reaches_the_user(tmp_path: Path) -> None:
    """A failing child's own error text is raised, not only its exit code."""
    inp = write_nifti(tmp_path / "sub-01_T1w.nii.gz")
    tmpl = write_nifti(tmp_path / "MNI152.nii.gz")

    def fail(cmd: list[str], *, input: str, **_kwargs: object) -> MagicMock:
        result_path = str(json.loads(input)["result_path"])
        Path(result_path).write_text(json.dumps({"ok": False, "error": "SyNQuick does not exist"}))
        mock = MagicMock()
        mock.returncode = 1
        mock.stderr = "Traceback ...\nValueError"
        return mock

    with (
        patch(_CHECK_ANTSPY),
        patch(_GET_TEMPLATE, return_value=tmpl),
        patch(_SUBPROCESS_RUN, side_effect=fail),
        pytest.raises(RuntimeError, match="does not exist"),
    ):
        register_to_template(inp, transform_type="synquick", skull_stripped=False)


def _two_same_named(tmp_path: Path) -> tuple[Path, list[Path]]:
    fixed = tmp_path / "ref" / "sub-01_QSM.nii.gz"
    fixed.parent.mkdir()
    write_nifti(fixed)
    moving: list[Path] = []
    for folder in ("t1", "flair"):
        (tmp_path / folder).mkdir()
        moving.append(tmp_path / folder / "image.nii.gz")
        write_nifti(moving[-1])
    return fixed, moving


def test_coregister_same_name_in_two_folders_does_not_overwrite(tmp_path: Path) -> None:
    """t1/image.nii.gz and flair/image.nii.gz into one output_dir: folder name in front."""
    fixed, moving = _two_same_named(tmp_path)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = coregister(fixed, moving, transform_type="rigid", output_dir=tmp_path / "out")
    names = [Path(p).name for p in result["registered_paths"]]
    assert names == [
        "t1_image_space-QSM_desc-ants.nii.gz",
        "flair_image_space-QSM_desc-ants.nii.gz",
    ]
    assert sorted(Path(p).name for p in result["transform_paths"]) == [
        "flair_image_to-QSM_desc-ants_xfm.mat",
        "t1_image_to-QSM_desc-ants_xfm.mat",
    ]
    assert len(set(result["sidecar_paths"])) == 4
    assert all(Path(p).exists() for p in result["sidecar_paths"])


def test_coregister_same_name_in_two_folders_beside_each_source(tmp_path: Path) -> None:
    """Without output_dir each output lies beside its own moving image, named as usual."""
    fixed, moving = _two_same_named(tmp_path)
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = coregister(fixed, moving, transform_type="rigid")
    assert result["registered_paths"] == [
        str(tmp_path / "t1" / "image_space-QSM_desc-ants.nii.gz"),
        str(tmp_path / "flair" / "image_space-QSM_desc-ants.nii.gz"),
    ]


def test_coregister_identical_paths_refused(tmp_path: Path) -> None:
    """The same file twice would write one output twice: refused with a clear message."""
    fixed = tmp_path / "sub-01_QSM.nii.gz"
    write_nifti(fixed)
    moving = tmp_path / "image.nii.gz"
    write_nifti(moving)
    with patch(_CHECK_ANTSPY), pytest.raises(ValueError, match="overwrite each other"):
        coregister(fixed, [moving, moving], transform_type="rigid")


def test_coregister_output_space(tmp_path: Path) -> None:
    """output_space names the space when the fixed file name does not."""
    _run_coregister(tmp_path, fixed_name="mag_e1.nii.gz")  # writes the input files
    fixed = tmp_path / "mag_e1.nii.gz"
    with (
        patch(_CHECK_ANTSPY),
        patch(_SUBPROCESS_RUN, side_effect=_mock_register),
    ):
        result = coregister(
            fixed,
            [tmp_path / "sub-01_FLAIR.nii.gz"],
            transform_type="rigid",
            output_dir=tmp_path / "out2",
            output_space="QSM",
        )
    assert result["registered_paths"][0].endswith("sub-01_FLAIR_space-QSM_desc-ants.nii.gz")
