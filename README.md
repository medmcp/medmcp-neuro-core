# medmcp-neuro-core

Neuroimaging tools for the [medmcp](https://github.com/medmcp) ecosystem. Exposes an **MCP (Model Context Protocol) server** over stdio that an LLM agent can invoke to perform brain extraction, image registration, whole-brain segmentation, intracranial volume and MS-lesion-aware, longitudinal segmentation (SAMSEG), cortical surfaces and thickness (FastSurfer, FreeSurfer), lesion load per atlas region or tract, super-resolution of thick-slice MRI, and related neuroimaging operations (averaging repeated scans, selecting labels from a segmentation).

<p align="center">
  <a href="https://medmcp.ai"><b>medmcp.ai</b></a> ·
  <a href="https://github.com/medmcp/medmcp">Main repository</a>
</p>

> [!NOTE]
> **This repository is for developers** who build, extend, or run the neuro stack from source. **If you just want to use MedMCP, you don't need this repo** — install the MedMCP app and add this stack through the workspace UI (one-click install). See [medmcp.ai](https://medmcp.ai) or the [main repository](https://github.com/medmcp/medmcp) to get started.

> [!WARNING]
> MedMCP and its ecosystem are research software under active development and are **not licensed for clinical use**.

> [!IMPORTANT]
> The image contains **FreeSurfer 8.2.0 in a modified form** (pruned on both
> architectures, `talairach_avi` added, and on **arm64 built from source by MedMCP**,
> as FreeSurfer has no official Linux arm64 build). It is not the original FreeSurfer
> distribution and is not endorsed by MGH or the FreeSurfer developers. See
> [FreeSurfer in the image](#freesurfer-in-the-image). The FreeSurfer tools need
> **your own FreeSurfer licence** (free registration); none ships with the image.

---

## Tool inventory

| Tool name | Description | Inputs | Outputs |
|---|---|---|---|
| `skull_strip` | Brain extraction using HD-BET. `device` follows the shared convention — `auto` (default) picks cuda > mps > cpu, or force `cuda`/`mps`/`cpu`; the resolved device is reported | `input_path: Path`, `output_dir: Path \| None = None`, `device: str = "auto"` | `{"brain_path": "...", "sidecar_path": "...", "input_path": "...", "device": "...", "_render": "..."}` |
| `warmup` | Loads the HD-BET model ahead of time so the first `skull_strip` is already fast (MedMCP calls it when the stack is activated); best-effort, writes nothing | `device: str = "auto"` | `{"ok": bool, "device": "...", "warmed": bool}` |
| `register_to_template` | Normalize a structural image to MNI152NLin2009cAsym (default), MNI152NLin6Asym (brain-tumour workflows) or a custom template; the MNI templates are baked into the container image, and downloaded on first use when running from source. Selects the brain-extracted template variant when `skull_stripped=True`. | `input_path: Path`, `transform_type: "rigid"\|"similarity"\|"affine"\|"synquick"\|"syn"`, `skull_stripped: bool`, `output_dir: Path \| None = None`, `template_path: Path \| None = None`, `template_name: "MNI152NLin2009cAsym"\|"MNI152NLin6Asym" = "MNI152NLin2009cAsym"` | `{"registered_path": "...", "transform_prefix": "...", "forward_transforms": [...], "transform_paths": [...], "sidecar_paths": [...], "inverse_transforms": [...], "inverse_invert_flags": [...], "template_path": "...", "transform_type": "...", "_render": "..."}` |
| `coregister` | Align multiple same-subject images to a common reference (e.g. FLAIR, T2w, b0 → T1w). Ask the user which transform type to use before calling | `fixed_path: Path`, `moving_paths: list[Path]`, `transform_type: "rigid"\|"similarity"\|"affine"\|"synquick"\|"syn"`, `output_dir: Path \| None = None` | `{"registered_paths": [...], "transform_prefixes": [...], "forward_transforms_list": [[...]], "transform_paths": [...], "sidecar_paths": [...], "inverse_transforms_list": [[...]], "inverse_invert_flags_list": [[...]], "fixed_path": "...", "transform_type": "...", "_render": "..."}` |
| `apply_transform` | Apply a pre-computed ANTs transform to additional images (brain masks, lesion maps, parcellations) without re-running registration | `input_path: Path`, `reference_path: Path`, `transforms: list[str]`, `output_dir: Path \| None = None`, `interpolation: "Linear"\|"NearestNeighbor"\|"BSpline" = "Linear"`, `output_space: str \| None = None`, `invert_flags: list[bool] \| None = None` | `{"output_path": "...", "sidecar_path": "...", "_render": "..."}` |
| `average_repeats` | Average repeated scans of one session (mpr-1..4, run-01/02) into one image; plain mean on an identical grid (default) or rigid alignment first (FreeSurfer `mri_robust_template`, ANTsPy fallback); flags a scan that differs | `input_paths: list[str]` or `folder` + `pattern` or `groups`, `register: "none"\|"rigid" = "none"`, `output_path`/`output_dir`, `exclude`, `normalise_intensity: bool = False`, `overwrite: bool = False` | `{"tell_the_user": [...], "written": [...], "groups": [...], ...}` |
| `segment_brain` | Whole-brain segmentation using FastSurfer (FastSurferVINN, seg-only — **no FreeSurfer license**). T1w only; accepts full-head or skull-stripped input. Outputs a `.mgz` label map with its `_dseg.tsv` (`index`, `name`) naming its ids, the same labels as NIfTI on the input's voxel grid (`seg_nifti_path`, for NIfTI QC tools), and a per-structure volume CSV. Sanity-checks contrast/resolution (returns warnings; blocks strongly anisotropic/thick-slice data unless `force=True`). With `surfaces=True` it segments into a FastSurfer subject folder (`<output_dir>/fastsurfer/<scan>/`, by default under `results/medmcp/neuro-core/<the input's folders>/`) and starts FastSurfer's surface pipeline (recon-surf: surfaces, cortical thickness, parcellation stats, eTIV) as a **background job** (15-30 min with 8 threads); that part needs your FreeSurfer licence — without a usable one the segmentation still runs and `surfaces.status` is `licence_required` or `licence_invalid`. While another background job holds MedMCP's job slot, `surfaces.status` is `waiting_for_job_slot` with the call to retry. | `input_path: Path`, `output_dir: Path \| None = None`, `device: str = "auto"`, `threads: int = 4`, `force: bool = False`, `surfaces: bool = False`, `license_path: str \| None = None` | `{"seg_path": "...", "seg_nifti_path": "...", "labels_path": "...", "volumes_path": "...", "sidecar_paths": [...], "input_path": "...", "device": "...", "warnings": [...], "head_size_note": "...", "surfaces": null \| {"status", "job_id", "subject_dir", "log", "error", "note"}, "medmcp_job": null \| {...}, "_render": "..."}` |
| `list_brain_segmentation_labels` | List all brain structures measured by `segment_brain`. Returns the exact structure names used in the volume CSV for a given `parc` setting. | `parc: bool = True` | `{"parc": ..., "total_structures": ..., "subcortical_and_global": [...], "cortical_parcels": [...], "_render": "..."}` |
| `select_mask_of_interest` | Select one or more positive integer label IDs from a segmentation or lesion instance map (`.nii`, `.nii.gz`, or `.mgz`) while preserving original label IDs (no binarization or merging). Optionally overlays the selected mask onto a separate multi-class segmentation map on the same voxel grid (e.g. isolating a specific lesion instance while preserving its tumor subregion classes). | `label_path: Path`, `label_ids: list[int] \| int`, `overlay_label_path: Path \| None = None`, `output_dir: Path \| None = None` | `{"selected_mask_path": "...", "overlaid_mask_path": "..." \| null, "label_table_paths": [...], "sidecar_paths": [...], "label_path": "...", "overlay_label_path": "..." \| null, "selected_label_ids": [...], "voxel_count": ..., "_render": "..."}` |
| `super_resolve` | Super-resolve an anisotropic, thick-slice (2D-acquired) MRI volume to isotropic at the in-plane resolution with **ECLARE** (default) or **SMORE** v4. Self-supervised: no pretrained weights, a network is trained on each image (~30 min ECLARE / ~1.5 h SMORE per volume on an NVIDIA GB10 at default settings). Writes `{stem}_desc-eclare.nii.gz` / `{stem}_desc-smore.nii.gz`; (near-)isotropic input is skipped with a warning. Needs a CUDA GPU (`auto` refuses to fall back to CPU, `cpu` must be explicit; no MPS). | `input_path: Path`, `method: "eclare"\|"smore" = "eclare"`, `output_dir: Path \| None = None`, `device: "auto"\|"cuda"\|"cpu" = "auto"`, `slice_thickness_mm: float \| None = None`, `n_patches: int \| None = None` | `{"output_path": "..." \| null, "sidecar_path": "..." \| null, "input_path": "...", "method": "...", "device": "...", "skipped": ..., "input_voxel_size_mm": [...], "output_voxel_size_mm": [...], "input_shape": [...], "output_shape": [...], "through_plane_axis": ..., "n_patches": ..., "runtime_sec": ..., "warnings": [...], "_render": "..."}` |
| `list_atlases` | List the bundled, redistributable atlases (tract atlases `pandora_tractseg`, `hcp1065`; cortical `schaefer2018_100/200/400`) with kind, space and licence | — | `{"atlases": [{"name", "kind", "title", "space", "licence"}], "_render": "..."}` |
| `lesion_load_by_atlas` | Lesion volume per atlas region or white-matter tract (e.g. corticospinal tract) by voxel counting. The atlas is warped into the mask's space with ANTs (nearest-neighbour for labels, linear for tract probability maps); the mask is never resampled, so volumes are native mm³ from its header. Tract atlases report thresholded (`probability_threshold`, default 0.25) and probability-weighted volumes and % of tract. Writes a CSV; the result carries the atlas attribution. | `lesion_mask_path: Path`, `atlas: str`, `inverse_transforms: list[str] \| None`, `inverse_invert_flags: list[bool] \| None`, `mask_in_template_space: bool = False`, `probability_threshold: float = 0.25`, `output_dir: Path \| None = None`, `save_warped_atlas: bool = False` | `{"csv_path", "warped_atlas_path", "label_table_path", "sidecar_paths", "lesion_volume_mm3", "rows_with_lesion": [...], "corticospinal_rows": [...], "method", "attribution", "_render", ...}` |
| `lesion_frequency_map` | Cohort lesion-frequency map in MNI152NLin2009cAsym (voxel count / n) plus a nilearn figure over the template. Masks already in template space, or native masks with per-mask `forward_transforms` (warped nearest-neighbour). Counting only. | `lesion_mask_paths: list[Path]`, `output_dir: Path \| None = None`, `forward_transforms_list: list[list[str]] \| None = None`, `output_prefix: str = "cohort"` | `{"frequency_map_path", "count_map_path", "figure_path", "template_space_masks", "sidecar_paths", "n_masks", "max_frequency", "voxels_with_any_lesion", "_render", ...}` |
| `run_recon_all` | Validates one T1 scan (3D, resolution, field of view, contrast hint, workspace paths, existing subject folder) and your FreeSurfer licence, then runs FreeSurfer `recon-all -all -no-v8 -parallel -openmp <threads>` as a **background job** (about 1 h per scan). Without a usable licence nothing starts (`licence_required` / `licence_invalid`, with what to do); while another background job runs, nothing starts and the result is `waiting_for_job_slot` with the call to retry. | `t1_path`, `output_dir=None` (the subjects folder; default `results/medmcp/neuro-core/<the T1's folders>/freesurfer/`), `subject_id=None`, `license_path=None`, `threads=8`, `pipeline="classic"`, `force=False` | `status`, `job_id`, `subject_dir`, `command`, input `warnings`, `medmcp_job` (job request to the core) |
| `recon_all_status` | Progress of one background run -- recon-all, FastSurfer surfaces or SAMSEG -- (pipeline, current step, rough % and time left for recon-all), or a list of all runs; reads only files in the workspace, so it works from any chat | `job_or_subject=None` (job id, subject folder or subject id) | `pipeline`, `status` (running / done / failed / interrupted), `current_step`, `percent_done`, `elapsed`, `estimated_remaining`, `runtime_hours`, `error`, log paths |
| `run_samseg` | SAMSEG (FreeSurfer 8.2.0's Sequence-Adaptive Multimodal SEGmentation) on one session as a **background job** (minutes; longer with lesions): whole-head segmentation from one or more contrasts of any sequence (the others co-registered to the first by SAMSEG), intracranial volume **sbTIV**, and with `lesion=True` white-matter lesions (T1w + FLAIR). **No FreeSurfer licence.** While another background job runs, nothing starts (`waiting_for_job_slot`). | `input_paths: list[str]`, `output_dir=None` (default `results/medmcp/neuro-core/<the first image's folders>/samseg/`), `contrasts=None` (from the file names), `subject_id=None`, `lesion=False`, `lesion_mask_pattern=None` (default 1 for FLAIR/T2w, else 0), `threads=8` | `status`, `job_id`, `subject_dir`, `command`, `contrasts`, `lesion_mask_pattern`, input `warnings`, `medmcp_job` |
| `run_samseg_long` | Longitudinal SAMSEG on two or more sessions as a **background job**: registers the sessions to an unbiased base (FreeSurfer `mri_coreg`, `mri_robust_template`, `mri_vol2vol`, as `samseg-long` does), then SAMSEG's longitudinal model (optionally with lesions). Needs your FreeSurfer licence (its registration programs); without a usable one nothing starts (`licence_required` / `licence_invalid`). | `timepoints: list[list[str]]` (one list per session, same contrasts), `output_dir=None`, `contrasts=None`, `subject_id=None`, `lesion=False`, `lesion_mask_pattern=None`, `threads=8`, `license_path=None` | as `run_samseg` |
| `samseg_stats` | SAMSEG's own numbers from a finished run, as CSV: every structure's volume per time point, sbTIV and lesion volume | `samseg_dir`, `output_dir=None` | `volumes_csv` (`<run>_samseg_volumes.csv`: timepoint, structure, volume_mm3), `summary_csv` (`<run>_samseg_summary.csv`: timepoint, sbtiv_mm3, lesion_volume_mm3), `sidecar_paths`, `timepoints`, `volumes_mm3` |
| `run_synthseg` | SynthSeg (FreeSurfer 8.2.0's `mri_synthseg`) on one brain scan of **any contrast and resolution** (T1w, T2w, FLAIR, PD, CT, thick-slice clinical scans, low-field): a 1 mm isotropic segmentation (aseg labels; `parcellation=True` adds DK cortical parcels), a volumes CSV with total intracranial volume, and QC scores (warns below 0.65). On the NVIDIA GPU with the most free memory if it has about 34 GB free (about 30 s; cuDNN autotuning off), else on the CPU (about 2-3 min with 8 threads, up to about 18 GB of memory); a run that fails on the GPU runs again on the CPU. Synchronous; many scans: `segment_brain_batch(method="synthseg")`. No licence. Writes `{stem}_desc-synthseg_dseg.nii.gz`, `{stem}_desc-synthseg_volumes.csv`, `{stem}_desc-synthseg_qc.csv` | `input_path: Path`, `output_dir: Path \| None = None`, `robust: bool = True`, `parcellation: bool = False`, `qc: bool = True`, `ct: bool = False`, `keep_input_grid: bool = False`, `threads: int = 8`, `device: "auto"\|"cuda"\|"cpu" = "auto"` | `{"segmentation_path": "...", "volumes_csv_path": "...", "qc_csv_path": "..." \| null, "sidecar_paths": [...], "input_voxel_size_mm": [...], "output_voxel_size_mm": [...], "total_intracranial_cm3": ..., "qc_scores": {...}, "qc_below_threshold": [...], "runtime_sec": ..., "warnings": [...], "research_note": "...", "_render": "..."}` |
| `run_synthsr` | SynthSR (FreeSurfer 8.2.0's `mri_synthsr`): a **synthetic** 1 mm isotropic MP-RAGE-like T1w from a brain scan of any contrast and resolution (`lowfield=True` for low-field, `ct=True` for CT); pretrained, no per-image training. For viewing and tools that need a 1 mm T1w, never for reading findings. On a GPU with about 34 GB free about 13 s, else about 1 min with 8 threads on the CPU (up to about 14 GB of memory). No licence. Writes `{stem}_desc-synthsr.nii.gz` | `input_path: Path`, `output_dir: Path \| None = None`, `ct: bool = False`, `lowfield: bool = False`, `sharpen: bool = True`, `threads: int = 8`, `device: "auto"\|"cuda"\|"cpu" = "auto"` | `{"output_path": "...", "sidecar_path": "...", "input_voxel_size_mm": [...], "output_voxel_size_mm": [...], "runtime_sec": ..., "warnings": [...], "note": "...", "research_note": "...", "_render": "..."}` |
| `segment_brain_batch` | Brain segmentation of many scans as **one background job** (one approval): `method="fastsurfer"` (as `segment_brain`, about 1 min per scan on the GPU), `"samseg"` (cross-sectional SAMSEG on the T1w, sbTIV, a few minutes per scan, no licence) `"samseg_long"` (longitudinal SAMSEG per subject over its sessions in time order; needs your FreeSurfer licence) or `"synthseg"` (SynthSeg-robust per scan for scans of any contrast and resolution, with total intracranial volume and QC warnings; about 30 s per scan on a GPU with about 34 GB free, else about 2.5 min on the CPU, decided per scan). Scans from a medmcp-cohort confirmed selection, a one-row-per-scan table or a list. One case after the other, each in its own process; a failing case is recorded and the batch goes on; the same call again continues (finished cases skipped). Writes `<output_dir>/<case_id>/` per case and `brain_volumes.csv` (one row per scan: ids, status, sbTIV or BrainSegVol, every structure's volume, the `.mgz` and NIfTI label map and the image to QC it on). | `output_dir`, `cases_path=None` or `cases=None`, `method="fastsurfer"`, `role=None`, `subject_column`/`session_column`/`image_column=None`, `device="auto"`, `threads=8`, `force=False`, `license_path=None` | `status` (`requested` / `running` / `nothing_to_do` / `waiting_for_job_slot` / `licence_required` / `licence_invalid`), `job_id`, `n_cases`, `n_already_done`, `n_to_run`, `problems`, `estimated_time`, `summary_csv`, `head_size_note` (FastSurfer: no ICV, use sbTIV), `medmcp_job` |
| `brain_batch_status` | Progress of a segmentation batch (cases finished, done, failed with reasons, current case, time left), or a list of batches; reads only files in the workspace | `job_id=None` | `status`, `cases`, `finished`, `done`, `failed`, `failed_cases`, `skipped_already_done`, `current_case`, `elapsed`, `estimated_remaining`, `summary_csv` |
| `stop_brain_batch` | Stop a running segmentation batch; finished cases stay, the same `segment_brain_batch` call continues later | `job_id` | `job_id`, `status` |
| `licence_status` | Check the FreeSurfer licence file (`found` / `missing` / `invalid`) without starting anything and without ever showing its content; lists which tools need it | `license_path=None` | `status`, `path`, `default_path`, `message`, `needs_licence`, `no_licence_needed` |
| `freesurfer_stats` | FreeSurfer's own numbers from a finished recon-all or FastSurfer-surface subject, as CSV, plus a QC image | `subject_dir`, `output_dir=None`, `qc_snapshot=True` | `volumes_csv` (aseg.stats), `parcels_csv` (lh/rh.aparc.stats: thickness, area, volume per region), `measures_csv` (eTIV, totals, mean thickness), `qc_png`, `sidecar_paths`, per-hemisphere mean thickness and white-surface area |

### Where outputs go

The tools follow MedMCP's file convention ([`NAMING.md` in medmcp-template](https://github.com/medmcp/medmcp-template/blob/main/NAMING.md);
the module is `src/medmcp_neuro_core/_outputs.py`, copied unchanged):

- **Images derived from an image go beside it**, named
  `<source stem>[_space-X][_<key>-X][_label-X]_desc-<method>[_<suffix>]`:
  `T1w_desc-hdbet.nii.gz` (skull_strip), `T1w_space-MNI152NLin2009cAsym_desc-ants.nii.gz`
  and `T1w_to-MNI152NLin2009cAsym_desc-ants_xfm.mat` / `_warp.nii.gz`, `T1w_from-..._warp.nii.gz`
  (registration), `T1w_desc-fastsurfer_dseg.mgz` + `.tsv` (segment_brain),
  `FLAIR_desc-eclare.nii.gz` (super_resolve), `<map>_label-17and53_desc-select_dseg.nii.gz`
  (select_mask_of_interest), `<stem>_desc-average.nii.gz` (average_repeats).
- **Everything else goes to `<workspace>/results/medmcp/neuro-core/`**: tables,
  figures, logs; one case's under its source's folders
  (`results/medmcp/neuro-core/IXI/IXI002/T1w_desc-fastsurfer_volumes.csv`), a cohort's
  directly (`cohort_lesionfreq.png`).
- **Every output has a `.json` sidecar** (sources, tool, version, settings).
- **A folder or file name the user asks for wins** (`output_dir`, `output_path`).
- **FreeSurfer and FastSurfer subject folders** keep FreeSurfer's own layout; unless
  a folder is named they lie under the T1's results folder
  (`.../freesurfer/<subject_id>/`, `.../fastsurfer/<scan>/`), never in a data folder
  (FreeSurfer adds its own entries, such as `fsaverage`, to a subjects folder). SAMSEG
  runs likewise keep SAMSEG's layout in `.../samseg/<subject_id>/` under the first
  image's results folder; `samseg_stats` writes `<run>_samseg_volumes.csv` and
  `<run>_samseg_summary.csv` beside the run.
- **A segmentation batch** writes into the folder named in the call: per case
  `<case_id>/` (FastSurfer files named as by `segment_brain`, SAMSEG runs in their own
  layout) and `brain_volumes.csv` with its sidecar.
- **Workspace state** lives in `<workspace>/.medmcp-workspace/`: the FreeSurfer
  licence (`licenses/freesurfer.txt`) and the job records (`jobs/freesurfer/`);
  their older places under `<workspace>/.medmcp/` are moved there on first use.

## Skill inventory

Skills are SKILL.md files the agent loads on demand to follow multi-step workflows. They are bundled under `src/medmcp_neuro_core/skills/` and discovered automatically via `server_config()`.

| Skill name | Description |
|---|---|
| `registration` | Workflow for template normalization and within-subject coregistration. Instructs the agent to confirm the template (MNI152NLin2009cAsym by default, MNI152NLin6Asym for brain-tumour workflows) and its skull-stripped variant, to present all transform options and wait for the user to choose; covers native↔template warping, the two-step multi-contrast workflow (coregister→apply_transform), transform composition, and label interpolation. |
| `segmentation` | Workflow for whole-brain segmentation and structure volumetry (e.g. thalamic volume) with FastSurfer, and the choice between the FastSurfer segmentation (fast, no licence), SAMSEG (intracranial volume, several contrasts, MS lesions, longitudinal change), FastSurfer surfaces and FreeSurfer recon-all (cortical thickness; licence, about an hour, background job). Covers many scans in one `segment_brain_batch` job (started first, tables prepared while it runs, with time estimates), checking the licence with `licence_status` instead of assuming, longitudinal change normalised to head size (`samseg_long`, or FastSurfer volumes with SAMSEG's sbTIV), QC on the NIfTI label map, confirming T1w input, not skull-stripping first, reading a specific structure's volume out of the CSV, head-size normalisation (SAMSEG's sbTIV without a licence, eTIV from the surface pipelines; why `BrainSegVol` is not an ICV), the licence instructions, following a background run and reading its stats. SynthSeg for clinical scans of any contrast and resolution. |
| `super-resolution` | Workflow for super-resolving thick-slice MRI with ECLARE or SMORE. Covers when it applies (one coarse through-plane axis, 2D acquisitions), choosing the method, setting runtime expectations before starting (per-image training), the optional acquired slice thickness, output naming, and the caveat that through-plane detail is synthesized. Also SynthSR, a synthetic 1 mm T1w from any brain scan (pretrained, CPU), and when to prefer it. |
| `atlas` | Workflow for lesion load per atlas region/tract (e.g. corticospinal tract) and cohort lesion-frequency maps. Covers getting the template→native transforms (incl. FLAIR masks via coregistration), choosing an atlas, the threshold, and wording results as atlas overlap rather than clinical claims. |

---

### Bundled tools, models & templates

`medmcp-neuro-core` wraps established third-party neuroimaging tools and redistributes some of their weights/checkpoints (baked into the container image). Each is used under its own license:

| Tool / template | Used by | Source | License |
|---|---|---|---|
| HD-BET (nnU-Net-based brain extraction) | `skull_strip` | weights downloaded via `hd-bet` to `~/hd-bet_params/` (baked into the image) | [Apache 2.0](https://github.com/MIC-DKFZ/HD-BET/blob/master/LICENSE) |
| ANTs / ANTsPy | `register_to_template`, `coregister`, `apply_transform`, `average_repeats` | [`antspyx`](https://github.com/ANTsX/ANTsPy) package dependency | [Apache 2.0](https://github.com/ANTsX/ANTsPy/blob/master/LICENSE) |
| FastSurfer (FastSurferVINN segmentation, corpus-callosum module, recon-surf) | `segment_brain` | checkpoints downloaded from the [FastSurfer](https://github.com/Deep-MI/FastSurfer) repo (VINN and CC; baked into the image) | [Apache 2.0](https://github.com/Deep-MI/FastSurfer/blob/stable/LICENSE) |
| FreeSurfer 8.2.0 (programs, scripts, atlases, fsaverage), **modified** | `run_recon_all`, `freesurfer_stats`, `average_repeats(register="rigid")`, `segment_brain(surfaces=True)` (recon-surf runs FreeSurfer's programs) | amd64: official `freesurfer_ubuntu24-8.2.0_amd64.deb` (SHA-256 pinned); arm64: built from [github.com/freesurfer/freesurfer](https://github.com/freesurfer/freesurfer) v8.2.0 (commit d932c45b) with the package's data; both pruned, see [FreeSurfer in the image](#freesurfer-in-the-image) | [FreeSurfer Software License](licenses/FreeSurfer-LICENSE.txt), prefaced as its Part B requires (in the image: `/opt/freesurfer/LICENSE-FreeSurfer.txt`) |
| SAMSEG (`samseg` package, commit 2ce2b6b, the one FreeSurfer 8.2.0 pins) with its atlas and lesion model, built with ITK 5.4.0 (static) and pybind11, gzstream as a shared library; TensorFlow 2.17 (CPU) and its other pinned dependencies in `/opt/samseg` | `run_samseg`, `run_samseg_long` | built from [github.com/freesurfer/samseg](https://github.com/freesurfer/samseg) for both architectures ([`docker/samseg-requirements.txt`](docker/samseg-requirements.txt)) | MIT (samseg, per its package metadata); ITK Apache-2.0, pybind11 BSD-3, gzstream LGPL-2.1, TensorFlow Apache-2.0 (`/opt/samseg/licenses/`) |
| SynthSeg and SynthSR (FreeSurfer 8.2.0's `mri_synthseg`, `mri_synthsr`, unmodified) with their models; TensorFlow 2.20 with NVIDIA's CUDA wheels, tf-keras 2.20.1 | `run_synthseg`, `run_synthsr` | scripts and label files from FreeSurfer's git at the 8.2.0 commit, models from FreeSurfer's public git-annex, SHA-256 checked ([`docker/synth-models.txt`](docker/synth-models.txt)); in `/opt/synth`, with their own environment `/opt/synth/venv` (TensorFlow 2.20, CUDA on amd64 and arm64; hash-pinned in [`docker/synth-requirements.txt`](docker/synth-requirements.txt)) | FreeSurfer Software License; TensorFlow and tf-keras Apache-2.0; NVIDIA CUDA/cuDNN wheels under NVIDIA's licences |
| talairach_avi and 4dfp atlases | recon-all's Talairach step | built from the same FreeSurfer source; atlas images from FreeSurfer's public git-annex, SHA-256 checked | FreeSurfer Software License |
| ITK 5.4.0 (arm64 only, linked statically) / ITK 5.3 runtime (amd64 only, Ubuntu `libinsighttoolkit5.3`) | FreeSurfer programs | [InsightSoftwareConsortium/ITK](https://github.com/InsightSoftwareConsortium/ITK) | Apache-2.0 (`/opt/freesurfer/docs/license.itk.txt`, `notice.itk.txt`) |
| Third-party code inside FreeSurfer (VXL, NetCDF, libjpeg, dcm2niix, ...); reference BLAS/LAPACK (arm64, static) | FreeSurfer programs | FreeSurfer distribution; Ubuntu packages | their own licences, in `/opt/freesurfer/docs/license.*.txt` |
| ECLARE | `super_resolve` (`method="eclare"`) | [`eclare`](https://pypi.org/project/eclare/) 1.0.1 package dependency ([source](https://github.com/sremedios/ECLARE)); self-supervised, no weights | [GPL-3.0](https://github.com/sremedios/ECLARE/blob/main/LICENSE). Runs as its own program (`run-eclare` subprocess) and is never imported |
| SMORE v4 | `super_resolve` (`method="smore"`) | [`smore`](https://gitlab.com/iacl/smore) v4.0.5 git dependency, with its [`resize`](https://gitlab.com/iacl/resize) and [`degrade`](https://gitlab.com/iacl/degrade) helpers; self-supervised, no weights | Apache 2.0 (declared in [`setup.py`](https://gitlab.com/iacl/smore/-/blob/v4.0.5/setup.py); the repo ships no LICENSE file); `resize`/`degrade` [MIT](https://gitlab.com/iacl/degrade/-/blob/v0.4.0/LICENSE.txt) |
| MNI152NLin2009cAsym template | `register_to_template` | retrieved from [TemplateFlow](https://github.com/templateflow/tpl-MNI152NLin2009cAsym) (baked into the image) | [template license](https://github.com/templateflow/tpl-MNI152NLin2009cAsym/blob/master/LICENSE) |
| MNI152NLin6Asym template | `register_to_template` (`template_name="MNI152NLin6Asym"`) | retrieved from [TemplateFlow](https://github.com/templateflow/tpl-MNI152NLin6Asym) (baked into the image) | [FSL atlas terms](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/Atlases) |
| Pandora white-matter atlas, TractSeg set (72 bundles incl. CST) | `lesion_load_by_atlas` | [MASILab/Pandora-WhiteMatterAtlas](https://github.com/MASILab/Pandora-WhiteMatterAtlas), pinned commit (baked into the image, split into 3-D maps) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| HCP1065 population-probability tract atlas (64 tracts) | `lesion_load_by_atlas` | [frankyeh/data-atlas](https://github.com/frankyeh/data-atlas/releases/tag/hcp1065) (baked into the image, unmodified) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (atlas files only) |
| Schaefer 2018 cortical parcellations (100/200/400, 7 networks) | `lesion_load_by_atlas` | [TemplateFlow](https://github.com/templateflow/tpl-MNI152NLin2009cAsym) MNI152NLin2009cAsym versions (baked into the image) | [MIT](https://github.com/ThomasYeoLab/CBIG/blob/master/LICENSE.md) |

### FreeSurfer in the image

FreeSurfer is built in its own stages of the [`Dockerfile`](Dockerfile) (scripts in
[`docker/`](docker/)) and copied into the image as `/opt/freesurfer`. It is **not on
the image-wide `PATH`** and `FREESURFER_HOME` is not set image-wide: the tools give
FreeSurfer's environment only to the recon-all and recon-surf processes they start,
so FastSurfer's segmentation, ANTs and HD-BET see the same environment as before.

| | linux/amd64 | linux/arm64 |
|---|---|---|
| FreeSurfer programs | official 8.2.0 binaries, unchanged | aarch64 build from the 8.2.0 source by MedMCP (modified: x86-only compiler flags removed, FreeSurfer's `-DARM64` switch set, Fortran kept on with GCC 13 legacy flags, a Martinos-internal post-build step disabled, stripped) |
| talairach_avi | built from source by MedMCP (missing from the official package) | same |
| Removed (both) | GUIs and viewers (freeview, tk*), MATLAB-runtime tools, diffusion/tractography, FS-FAST, bundled FSL/AFNI/DCMTK, the Python 3.8 environment and deep-learning models (v8 stream; SynthSeg/SynthSR's are installed separately in `/opt/synth`, see Bundled tools), MNI/MINC tools, group-analysis atlases, subjects other than fsaverage | same |
| Marked as modified | `/opt/freesurfer/MEDMCP-MODIFIED.txt`, `build-stamp.txt` and recon-all's version string end in `-medmcp-modified`, image label `org.medmcp.freesurfer.modified=true`, [`NOTICE`](NOTICE) | same |

Consequences: only the classic stream (`recon-all -all -no-v8`) is supported; there is
no viewer (the QC image is a quick check, not a surface review); and recon-all's
last-resort Talairach fallback (MINC `mritotal`) is not available. FastSurfer 2.5.4 is
written against FreeSurfer 7.4.1; the surface pipeline runs it on 8.2.0 with
`--ignore_fs_version`.

**Licence key.** FreeSurfer's programs need the user's own licence file (free
registration at <https://surfer.nmr.mgh.harvard.edu/registration.html>), saved in the
workspace as `.medmcp-workspace/licenses/freesurfer.txt` (or passed as `license_path`;
a licence at the older place, `.medmcp/licenses/freesurfer.txt`, is moved there on
first use, unless it is bind-mounted, when it is used where it is). The
tools check it once per call (it exists, can be read, and has a licence's structure:
an email address, a number, a key; checked in memory, nothing kept) and hand its
*path* to FreeSurfer as `FS_LICENSE`; they never copy, move, log or print it or change
its permissions, no error message contains any of it, and no image or repository
contains one. A licence problem is reported as `licence_required` /
`licence_invalid`, never confused with a busy background-job slot
(`waiting_for_job_slot`).

**Notices.** The FreeSurfer Software License Agreement, prefaced with MGH's sentence
as its Part B.1(b) requires, is [`licenses/FreeSurfer-LICENSE.txt`](licenses/FreeSurfer-LICENSE.txt)
and `/opt/freesurfer/LICENSE-FreeSurfer.txt` in the image; FreeSurfer's own
copyright notices and the third-party licences it ships (VXL, NetCDF, ...) are kept in
`/opt/freesurfer/docs/`, with ITK's and BLAS/LAPACK's beside them on arm64; what was
changed is in `/opt/freesurfer/MEDMCP-MODIFIED.txt` and [`NOTICE`](NOTICE).

### Citation

These are third-party scientific methods. **If you use `medmcp-neuro-core` results in research, please cite the underlying tools:**

- **HD-BET** — Isensee F, et al. Automated brain extraction of multi-sequence MRI using artificial neural networks. *Human Brain Mapping* (2019). [doi:10.1002/hbm.24750](https://doi.org/10.1002/hbm.24750)
- **ANTs / ANTsPy** — Tustison NJ, et al. The ANTsX ecosystem for quantitative biological and medical imaging. *Scientific Reports* 11, 9068 (2021). [doi:10.1038/s41598-021-87564-6](https://doi.org/10.1038/s41598-021-87564-6)
- **FastSurfer** — Henschel L, et al. FastSurfer – A fast and accurate deep learning based neuroimaging pipeline. *NeuroImage* 219, 117012 (2020). [doi:10.1016/j.neuroimage.2020.117012](https://doi.org/10.1016/j.neuroimage.2020.117012). FastSurferVINN — Henschel L, et al. *NeuroImage* 251, 118933 (2022). [doi:10.1016/j.neuroimage.2022.118933](https://doi.org/10.1016/j.neuroimage.2022.118933)
- **FreeSurfer** (`run_recon_all`, and the FreeSurfer programs behind FastSurfer's surface pipeline) — Fischl B. FreeSurfer. *NeuroImage* 62(2), 774–781 (2012). [doi:10.1016/j.neuroimage.2012.01.021](https://doi.org/10.1016/j.neuroimage.2012.01.021). Cortical surfaces — Dale AM, Fischl B, Sereno MI. *NeuroImage* 9(2), 179–194 (1999). [doi:10.1006/nimg.1998.0395](https://doi.org/10.1006/nimg.1998.0395). Cortical thickness — Fischl B, Dale AM. *PNAS* 97(20), 11050–11055 (2000). [doi:10.1073/pnas.200033797](https://doi.org/10.1073/pnas.200033797). Subcortical segmentation — Fischl B, et al. *Neuron* 33(3), 341–355 (2002). [doi:10.1016/S0896-6273(02)00569-X](https://doi.org/10.1016/S0896-6273(02)00569-X). Desikan-Killiany atlas — Desikan RS, et al. *NeuroImage* 31(3), 968–980 (2006). [doi:10.1016/j.neuroimage.2006.01.021](https://doi.org/10.1016/j.neuroimage.2006.01.021)
- **SAMSEG** (`run_samseg`, `run_samseg_long`) — Puonti O, Iglesias JE, Van Leemput K. Fast and sequence-adaptive whole-brain segmentation using parametric Bayesian modeling. *NeuroImage* 143, 235–249 (2016). [doi:10.1016/j.neuroimage.2016.09.011](https://doi.org/10.1016/j.neuroimage.2016.09.011). Lesions — Cerri S, et al. A contrast-adaptive method for simultaneous whole-brain and lesion segmentation in multiple sclerosis. *NeuroImage* 225, 117471 (2021). [doi:10.1016/j.neuroimage.2020.117471](https://doi.org/10.1016/j.neuroimage.2020.117471). Longitudinal — Cerri S, et al. An open-source tool for longitudinal whole-brain and white matter lesion segmentation. *NeuroImage: Clinical* 38, 103354 (2023). [doi:10.1016/j.nicl.2023.103354](https://doi.org/10.1016/j.nicl.2023.103354)
- **SynthSeg** (`run_synthseg`) — Billot B, et al. SynthSeg: Segmentation of brain MRI scans of any contrast and resolution without retraining. *Medical Image Analysis* 86, 102789 (2023). [doi:10.1016/j.media.2023.102789](https://doi.org/10.1016/j.media.2023.102789); robust model: Billot B, et al. *PNAS* 120(9), e2216399120 (2023). [doi:10.1073/pnas.2216399120](https://doi.org/10.1073/pnas.2216399120)
- **SynthSR** (`run_synthsr`) — Iglesias JE, et al. SynthSR: A public AI tool to turn heterogeneous clinical brain scans into high-resolution T1-weighted images for 3D morphometry. *Science Advances* 9(5), eadd3607 (2023). [doi:10.1126/sciadv.add3607](https://doi.org/10.1126/sciadv.add3607); low-field: Iglesias JE, et al. *Radiology* 306(3), e220522 (2023). [doi:10.1148/radiol.220522](https://doi.org/10.1148/radiol.220522)
- **ECLARE** — Remedios SW, et al. ECLARE: efficient cross-planar learning for anisotropic resolution enhancement. *Journal of Medical Imaging* 13(2), 024001 (2026). [doi:10.1117/1.JMI.13.2.024001](https://doi.org/10.1117/1.JMI.13.2.024001)
- **SMORE** — Zhao C, et al. SMORE: A Self-Supervised Anti-Aliasing and Super-Resolution Algorithm for MRI Using Deep Learning. *IEEE Transactions on Medical Imaging* 40(3), 805–817 (2021). [doi:10.1109/TMI.2020.3037187](https://doi.org/10.1109/TMI.2020.3037187). SMORE v4 (the bundled version) — Remedios SW, et al. Self-supervised super-resolution for anisotropic MR images with and without slice gap. *SASHIMI 2023*, LNCS, 118–128 (2023). [doi:10.1007/978-3-031-44689-4_12](https://doi.org/10.1007/978-3-031-44689-4_12)
- **MNI152NLin2009cAsym template** — Fonov V, et al. Unbiased average age-appropriate atlases for pediatric studies. *NeuroImage* 54(1), 313–327 (2011). [doi:10.1016/j.neuroimage.2010.07.033](https://doi.org/10.1016/j.neuroimage.2010.07.033). Retrieved via TemplateFlow — Ciric R, et al. *Nature Methods* 19, 1568–1571 (2022). [doi:10.1038/s41592-022-01681-2](https://doi.org/10.1038/s41592-022-01681-2)
- **MNI152NLin6Asym template** (FSL's MNI ICBM 152 non-linear 6th generation) — Evans AC, Janke AL, Collins DL, Baillet S. Brain templates and atlases. *NeuroImage* 62(2), 911–922 (2012). [doi:10.1016/j.neuroimage.2012.01.024](https://doi.org/10.1016/j.neuroimage.2012.01.024). Retrieved via TemplateFlow (see above)

- **Pandora atlas** — Hansen CB, Yang Q, et al. Pandora: 4-D white matter bundle population-based atlases derived from diffusion MRI fiber tractography. *Neuroinformatics* 19, 447–460 (2021). [doi:10.1007/s12021-020-09497-1](https://doi.org/10.1007/s12021-020-09497-1)
- **HCP1065 atlas** — Yeh FC. Population-based tract-to-region connectome of the human brain and its hierarchical topology. *Nature Communications* 13, 4933 (2022). [doi:10.1038/s41467-022-32595-4](https://doi.org/10.1038/s41467-022-32595-4)
- **Schaefer 2018** — Schaefer A, et al. Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI. *Cerebral Cortex* 28(9), 3095–3114 (2018). [doi:10.1093/cercor/bhx179](https://doi.org/10.1093/cercor/bhx179)

Full third-party attribution is in [`NOTICE`](NOTICE).

### Hardware requirements

`skull_strip` supports CPU (TTA disabled) and GPU (`device="cuda"` for NVIDIA, `device="mps"` for Apple Silicon), and is substantially faster on GPU. `register_to_template`, `coregister`, and `apply_transform` call ANTsPy, which is installed automatically as a package dependency and is CPU-only; registration time varies with image size and hardware — `syn` is significantly slower than the other transform types. `segment_brain` (FastSurfer) auto-detects the device (`device="auto"`) and is substantially faster on a GPU (`cuda`/`mps`) than on CPU. `super_resolve` (ECLARE/SMORE) trains a network per image and in practice needs an NVIDIA GPU (see the `super-resolution` skill for measured runtimes). CPU has to be requested explicitly and takes many hours. Apple MPS is not supported upstream. `run_recon_all` (about 1 h per scan with 8 threads) and FastSurfer's surface pipeline (`segment_brain(surfaces=True)`, 15-30 min after the one-minute GPU segmentation) are CPU-only (see Validation below); peak memory about 3 GB per run, about 0.3 GB of disk per subject. SAMSEG (`run_samseg`, `run_samseg_long`) is CPU-only: minutes for one T1w scan, up to about an hour with lesions or longitudinally, up to about 20 GB of memory on sub-millimetre scans (see Validation (SAMSEG)). `average_repeats` is CPU-only: seconds for a plain mean, minutes for `register="rigid"`. SynthSeg and SynthSR (`run_synthseg`, `run_synthsr`, `segment_brain_batch(method="synthseg")`) run on an NVIDIA GPU on amd64 and arm64 when one has about 34 GB free (about 30 s and 13 s per scan on an RTX A6000), else on the CPU (about 2-3 min and 1 min with 8 threads, up to about 18 and 14 GB of memory). On a GPU shared with a language model that usually means the CPU; a batch job on a free GPU is the fast way for a cohort. `scripts/bench_synth.py` measures a machine.

### Background jobs

recon-all, FastSurfer's surface pipeline and SAMSEG never run inside a tool call. With
a MedMCP core that runs stack jobs, the core reads the image label's `job` entry and
runs `medmcp-neuro-core-job call run_recon_all '<approved arguments>'` (or
`call segment_brain '<arguments with surfaces=true>'`, `call run_samseg ...`,
`call run_samseg_long ...`, `call segment_brain_batch ...`) in a container of its own (no
network, the workspace as its only mount), so the run survives an idle or closed chat
and a core restart; the job validates the arguments exactly as the tool does. With an
older core the job runs as a detached process in the stack container, which the core
removes when idle; the result says so. Job records live in
`<workspace>/.medmcp-workspace/jobs/freesurfer/<job_id>/` (`state.json`, `job.log`;
records of older versions in `<workspace>/.medmcp/freesurfer/jobs/` are moved there).

`segment_brain_batch` is one such job for many scans: the job runs the cases one after
the other, each in a child process of its own (`medmcp-neuro-core-job case <job_dir>
<case_id>`, own process group, so `stop_brain_batch` ends the running program and a
crash in one case does not end the batch). Each case ends with
`<output_dir>/<case_id>/case.json` (done or failed, with the reason) and
`brain_volumes.csv` is rewritten after each case. Calling the tool again with the same
arguments continues: a case whose record says done (same method, label map still
there) is skipped only if its input files are unchanged. `case.json` records each input's
resolved path, size, `mtime_ns` and sha256 (milliseconds for a T1w); a different path,
size or content runs the case again (a file only touched, same content, does not), and
the result counts these in `n_rerun_inputs_changed`.

MedMCP runs one background job at a time by default and does not queue. While one of
this stack's runs holds that slot, a new run is not started: the result is
`waiting_for_job_slot` with the running job and a `retry_call` (for `segment_brain`
the segmentation itself is still done). This is reported separately from licence
problems (`licence_required` / `licence_invalid`).

### Validation (FreeSurfer tools)

One open scan, IXI002-Guys T1 (IXI dataset, CC BY-SA 3.0), on an NVIDIA DGX Spark
(arm64, 20 cores, shared with other work), each run exactly as a MedMCP core runs a
job (`--network none`, capabilities dropped, non-root, the licence mounted read-only,
`medmcp-neuro-core-job call ...`):

- **`run_recon_all`**: finished without error in 1.64 h (8 threads, busy host; 0.92 h
  measured on an idle host). All 19 stats files (aseg, wmparc, aparc, a2009s, DKT, BA,
  curvature, ...) have values identical to an earlier run of the same FreeSurfer build
  in the standalone research image. Mean cortical thickness 2.530 mm (lh) / 2.538 mm
  (rh); white-surface area 80,807 / 81,064 mm²; eTIV 1,545,281 mm³; hippocampus
  3,975 / 4,146 mm³.
- **`segment_brain(surfaces=True)`**: the tool's segmentation (GPU, about 1.5 min),
  then the job's recon-surf in 0.41 h (8 threads, busy host; 0.20 h when run alone);
  the same result when the job segments by itself. Mean cortical thickness 2.573 mm
  (lh) / 2.578 mm (rh), i.e. 0.043 / 0.040 mm above recon-all on this scan; eTIV
  1,553,473 mm³ (+0.5 %); hippocampus 4,123 / 4,264 mm³. FastSurfer's corpus-callosum
  shape measures (an optional step of its CC module) fail on this arm64 build (a
  Triangle meshing error); the CC segmentation recon-surf needs is written regardless.
- `freesurfer_stats` read both subjects (FastSurfer's DKT-mapped parcellation for the
  FastSurfer run) and wrote the CSVs and the QC image.

One subject, not a validation against the official x86_64 build: an amd64 run of the
same scan is the next comparison to make.

### Validation (SAMSEG)

Open data only, on the same DGX Spark (arm64; its cores differ in speed, so runtimes
vary about threefold), each run as a MedMCP core runs a job, 8 threads:

- **`run_samseg`, T1w only** (5 IXI scans, 4 OpenNeuro ds004869 scans): 2 to 3 min
  each. sbTIV 1.21 to 1.66 L, all in the adult range. Against FreeSurfer eTIV: IXI002
  -4.3 % (recon-all above); ds004869 +0.7, +4.4 and +5.3 % (FreeSurfer 7.4.1 eTIV from
  the dataset's derivatives); on its fourth scan the shipped eTIV is implausible
  (BrainSegVol-to-eTIV 1.02) and sbTIV is not. IXI002 hippocampus 4,051 / 4,116 mm³
  (recon-all 3,975 / 4,146).
- **`run_samseg(lesion=True)`, FLAIR + T1w** (open_ms_data cross-sectional,
  patients 1-6, against the consensus lesion masks): 11 to 46 min each. Lesion volume
  13.8, 0.15, 0.0, 13.1, 14.0, 28.1 mL against 31.5, 1.4, 1.1, 40.7, 30.2, 50.0 mL
  manual; Dice 0.51, 0.19, 0.00, 0.44, 0.63, 0.65. SAMSEG finds the large lesion loads
  at a third to a half of the manual volume and misses the small ones (repeatable:
  patient 5 rerun 14.05 mL, Dice 0.632). Peak memory up to about
  20 GB on these sub-millimetre scans.
- **`run_samseg_long(lesion=True)`**, T1w + FLAIR: open_ms_data longitudinal patients
  1 and 2 (2 sessions, 3-4 mm slices; 68 and 74 min) and MSLesSeg P1 (3 sessions;
  75 min). Brain volume (all tissue labels incl. lesions, without CSF, ventricles,
  choroid plexus, vessels) changed by -0.73 % (203 days) and +0.44 % (283 days), and
  -0.55 / -1.23 % over MSLesSeg P1's sessions; sbTIV moved by 0.3 to 1.0 % between
  sessions. MSLesSeg P1 lesion volume 20.5, 13.4, 14.7 mL against 20.7, 17.9, 15.5 mL
  manual; on the thick-slice open_ms_data scans SAMSEG found under 2.2 mL of lesions.
- `samseg_stats` and `recon_all_status` read every run above. Cross-sectional SAMSEG
  ran with no licence mounted.

---

### Validation (SynthSeg, SynthSR)

FreeSurfer's sample subject `bert` (no evaluation data), 1 mm T1w and a copy resampled
to 5 mm slices, on an amd64 workstation (RTX A6000), against FreeSurfer 8.2.0's own
environment (TensorFlow 2.13, CPU):

- **CPU**: the image's TensorFlow 2.20 gave the same segmentation, voxel for voxel,
  and the same volumes and QC scores; SynthSR differed by at most 1 grey level in 255.
- **GPU**: 99.975 % of the segmentation's voxels equal, volumes within 0.5 %, QC
  scores within 0.001; SynthSR within 3 grey levels (r = 0.999999).
- Time per scan (robust, parcellation, volumes, QC): SynthSeg 29-37 s on the GPU,
  125-160 s on the CPU (16-8 threads); SynthSR 12-13 s and 52-66 s. About 33 GB of GPU
  memory and up to 18 GB of RAM. With TensorFlow's default cuDNN autotuning the GPU
  took as long as the CPU (172 s); the tools turn it off.
- Dice against bert's recon-all aseg from the 5 mm copy: cerebral white matter 0.90,
  cortex 0.83, thalamus 0.91, putamen 0.87, hippocampus 0.82-0.86 (0.87-0.88 from the
  1 mm scan). QC scores 0.73-0.90, total intracranial volume 1525 mL.
- arm64 (aarch64) GPUs: not yet measured; `scripts/bench_synth.py` does it.

---

### Validation (segmentation batch)

Open data only, same DGX Spark (GPU shared with a local LLM), each batch run as a MedMCP
core runs a job (`medmcp-neuro-core-job call segment_brain_batch ...`, the workspace
the only mount), 8 threads:

- **`fastsurfer`**, OpenNeuro ds000220 (3 subjects, 7 T1w sessions, from a
  confirmed-selection CSV): 7/7 done in 5.6 min, 46-51 s per scan. A second call with
  the same arguments started nothing (`nothing_to_do`, 7 already done). The NIfTI label
  map is on the input's grid (same shape and affine; hippocampus voxel volumes within
  0.2 % of the `.mgz`), and tptbox `qc_segmentation` read it (alignment `ok`, same grid,
  nothing outside the anatomy).
- **`fastsurfer`** from a one-row-per-scan table (open_ms_data): two 0.43 x 0.43 x 0.82 mm
  T1w done (about 4 min each, sub-millimetre), one 3 mm thick-slice T1w recorded as
  failed with FastSurfer's resolution refusal while the batch went on.
- **`samseg`**, ds000220 sub-control01 (2 sessions): 105 and 113 s per scan; sbTIV
  1.564 and 1.555 L (0.55 % apart).
- **`samseg_long`**: sub-control01 (2 sessions) 9.2 min, sbTIV 1.5639 and 1.5646 L
  (0.05 % apart); sub-tbi04 (3 sessions) 13.6 min, sbTIV 1.738, 1.750, 1.733 L. The licence
  was found at the default place; tptbox `qc_segmentation` read a time point's
  `seg.nii.gz` on its `t1w.base.nii.gz` (alignment `ok`).
- Resume: two ds000220 scans run, the same call again skipped both (input fingerprints
  unchanged; sha256 of a 7.7 / 21.5 MB T1w took 13 / 10 ms). Records written before
  fingerprints existed count as changed and run again.
- `stop_brain_batch` stopped a running batch (FastSurfer process gone, the finished
  scan kept); the same call again continued with the 6 scans left.

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in PyCharm
(2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first start.
The dev container requests no GPU by default (so it starts anywhere); to run GPU
code from inside add `--device nvidia.com/gpu=all`, or build and run the image. See
the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
just test      # pytest only
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point. The local agent autodiscovers it on the next session — no manual config needed.

### Container image (deployment)

This stack also ships as a GPU container with a fixed environment:

```bash
just docker-build           # build medmcp-neuro-core:dev (FROM medmcp-base)
```

It is a stdio MCP server (`ENTRYPOINT ["tini", "--"]`, `CMD ["medmcp-neuro-core"]`; the
same image runs background jobs as `medmcp-neuro-core-job call <tool> '<arguments>'`). The medmcp
**core** launches it on demand via a `stacks.d/medmcp-neuro-core.toml` manifest
(`docker run -i --device nvidia.com/gpu=all …`, CDI/rootless), so deployment nodes
need no host Python install. torch is pinned to the **cu128 (CUDA 12.8)** build, so
the image runs on any host with NVIDIA driver **≥ R570** (Turing→Blackwell; newer
drivers via CUDA backward-compatibility). All tools — `skull_strip`, the registration
tools, `segment_brain`, and `super_resolve` — work in-container; `segment_brain` is backed by
**FastSurfer** (seg-only, no FreeSurfer license), whose seg dependencies share the
single application venv (torch is pinned to FastSurfer's `2.7.1`, so HD-BET, antspyx,
and FastSurfer all use one CUDA stack), with the FastSurferVINN and corpus-callosum
checkpoints baked at build.

CI publishes `ghcr.io/medmcp/neuro-core:main` (amd64 + arm64) on every merge to
`main`. A release tag `vX.Y.Z` (the version in `pyproject.toml`, with a matching
CHANGELOG section) also publishes `:X.Y.Z`, `:X.Y` and `:latest`, signed keylessly
with Sigstore, and opens a GitHub Release; the image's OCI labels and the MCP
handshake report that version. To verify a release image:

```bash
cosign verify ghcr.io/medmcp/neuro-core:X.Y.Z \
  --certificate-identity https://github.com/medmcp/medmcp-neuro-core/.github/workflows/images.yml@refs/tags/vX.Y.Z \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

FreeSurfer is built in Dockerfile stages that depend only on their own inputs (pinned
versions and checksums, `docker/`), so they are reused from the build cache until
FreeSurfer or its recipe changes. A **cold arm64 build** compiles ITK and FreeSurfer
(about 30 min to an hour on 20 cores, far longer on a 4-core runner); amd64
downloads and prunes the 8.9 GB official package. To reuse a local copy of the
package, serve it and pass
`--build-arg FS_DEB_URL=http://127.0.0.1:<port>/freesurfer_ubuntu24-8.2.0_amd64.deb`
with `--network host`; the SHA-256 is checked either way. CI keeps the FreeSurfer
stages in a registry cache of their own (`buildcache-freesurfer-<arch>`, mode=max).

End-to-end test with your own licence (mounted read-only into the workspace, never
copied):

```bash
docker run --rm --network none \
  -v "$WS:$WS" -v "$LICENCE:$WS/.medmcp-workspace/licenses/freesurfer.txt:ro" \
  medmcp-neuro-core:dev medmcp-neuro-core-job call run_recon_all \
  "{\"t1_path\": \"$WS/T1.nii.gz\", \"output_dir\": \"$WS/freesurfer\"}"
```

### Staying in sync with the template

Files shared with [medmcp-template](https://github.com/medmcp/medmcp-template) are
listed in `scripts/shared-files.txt`. The **Template drift** workflow reports when
one of them diverges; `./scripts/sync-from-template.sh` pulls them back. A change
that belongs in every stack goes in the template, not here.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://jqmcginnis.github.io/"><img src="https://avatars.githubusercontent.com/u/33037028?v=4?s=100" width="100px;" alt="Julian McGinnis"/><br /><sub><b>Julian McGinnis</b></sub></a><br /><a href="https://github.com/medmcp/medmcp-neuro-core/commits?author=jqmcginnis" title="Code">💻</a> <a href="https://github.com/medmcp/medmcp-neuro-core/commits?author=jqmcginnis" title="Documentation">📖</a> <a href="https://github.com/medmcp/medmcp-neuro-core/pulls?q=is%3Apr+reviewed-by%3Ajqmcginnis" title="Reviewed Pull Requests">👀</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://pfriedri.github.io"><img src="https://avatars.githubusercontent.com/u/101359393?v=4?s=100" width="100px;" alt="Paul Friedrich"/><br /><sub><b>Paul Friedrich</b></sub></a><br /><a href="https://github.com/medmcp/medmcp-neuro-core/commits?author=pfriedri" title="Code">💻</a> <a href="https://github.com/medmcp/medmcp-neuro-core/commits?author=pfriedri" title="Documentation">📖</a> <a href="https://github.com/medmcp/medmcp-neuro-core/pulls?q=is%3Apr+reviewed-by%3Apfriedri" title="Reviewed Pull Requests">👀</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/acerdur"><img src="https://avatars.githubusercontent.com/u/75073108?v=4?s=100" width="100px;" alt="Ayhan Can Erdur"/><br /><sub><b>Ayhan Can Erdur</b></sub></a><br /><a href="https://github.com/medmcp/medmcp-neuro-core/commits?author=acerdur" title="Code">💻</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

[Apache 2.0](LICENSE). Third-party tools, model weights, and templates bundled by this stack retain their own licenses and are attributed in [`NOTICE`](NOTICE). The published image also contains FreeSurfer, under the [FreeSurfer Software License Agreement](licenses/FreeSurfer-LICENSE.txt) (in the image as `/opt/freesurfer/LICENSE-FreeSurfer.txt`), in a modified form (see [FreeSurfer in the image](#freesurfer-in-the-image)). Using FreeSurfer requires your own licence key from <https://surfer.nmr.mgh.harvard.edu/registration.html>.
