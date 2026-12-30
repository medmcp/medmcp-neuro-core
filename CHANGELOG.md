# Changelog

Notable, user-visible changes to medmcp-neuro-core. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); entries land under
**Unreleased** as PRs merge and move under a version heading at release time.

## [Unreleased]

### Fixed

- Image build: the SynthSeg/SynthSR build check no longer runs out of memory on CI runners (`std::bad_alloc` in 2 of 3 amd64 builds). It now waits until SAMSEG's parallel ITK compile has finished instead of running beside it.

## [0.5.0] - 2026-12-30

### Added

- SynthSeg: `run_synthseg` segments a brain scan of any contrast and resolution (T2w, FLAIR, CT, 5 mm clinical slices, low-field) at 1 mm, with volumes including total intracranial volume and QC scores; FreeSurfer 8.2.0's `mri_synthseg`, unmodified, no licence. About 30 s on an NVIDIA GPU with about 34 GB free (amd64 and arm64), else 2-3 min on the CPU. Before, scans of 2 mm or coarser could only be segmented with SAMSEG or after super-resolution.
- `segment_brain_batch(method="synthseg")` runs SynthSeg over a cohort as one background job, with a `total intracranial` column and low QC scores as warnings. Before, a cohort of clinical scans had no batch segmentation.
- SynthSR: `run_synthsr` turns a brain scan of any contrast and resolution into a synthetic 1 mm T1w, about 13 s on a GPU or a minute on the CPU; FreeSurfer 8.2.0's `mri_synthsr`. Before, the only super-resolution was ECLARE/SMORE, which keep the contrast and train per image on a GPU for 30-90 min.
- Image: `/opt/synth` with FreeSurfer 8.2.0's SynthSeg/SynthSR scripts and SHA-256-checked models, and their own TensorFlow 2.20 environment with NVIDIA's CUDA libraries (about 6 GB more image). `scripts/bench_synth.py` measures them on a machine.
- arm64: SynthSeg and SynthSR are built and checked on the CPU for arm64 too; on an arm64 GPU (e.g. DGX Spark) they are not yet tested.

### Changed

- Image build: the HD-BET weights mirror is now a file of the release v0.4.1, so releases are named by version only; the release hdbet-weights-v1.5.0 remains a fallback.
- Skills: `segmentation` says when to use SynthSeg (clinical, thick-slice or non-T1 scans) and how to read its QC; `super-resolution` says when to use SynthSR instead of ECLARE/SMORE and that its output is synthesised, not measured.

## [0.4.1] - 2026-12-30

### Fixed

- Image build: HD-BET's weights no longer depend on Zenodo, which refuses automated downloads from CI and broke every build. The build still tries Zenodo first; if it refuses, it takes the same files from our mirror, the release `hdbet-weights-v1.5.0` (unchanged, CC BY 4.0, with attribution). Either way the files are checked against their SHA-256s.
- Atlases: TemplateFlow corrected the Schaefer 2018 region names on 2026-12-15 to those of CBIG, the atlas authors, which broke the image build (checksum mismatch). The image now uses the corrected tables: in atlas outputs, 19 of 100, 36 of 200 and 66 of 400 Schaefer region names change (e.g. `7Networks_LH_DorsAttn_FEF_1` is now `7Networks_LH_DorsAttn_PrCv_1`); index numbers, colours and the label images are unchanged. The Schaefer files are now pinned by their S3 version id as well as their SHA-256, so an upstream edit no longer breaks the build.
- NOTICE: HD-BET's weights are under CC BY 4.0, separate from HD-BET's Apache-2.0 code; the images have shipped them without saying so. NOTICE now credits them.

## [0.4.0] - 2026-12-09

### Added

- SAMSEG: `run_samseg` segments one session (any contrasts, e.g. T1w + FLAIR) and estimates intracranial volume (sbTIV) as a background job, without a FreeSurfer licence; `lesion=True` also segments MS lesions. Before, intracranial volume needed recon-all or FastSurfer surfaces and the licence.
- SAMSEG: `run_samseg_long` segments two or more sessions jointly for brain-volume and lesion change over time; needs the FreeSurfer licence for its registration step.
- SAMSEG: `samseg_stats` writes SAMSEG's volumes, sbTIV and lesion volume per time point to CSV.
- `segment_brain_batch` segments many scans (FastSurfer, SAMSEG, or longitudinal SAMSEG per subject) from a confirmed selection as one background job with one volumes CSV; `brain_batch_status` and `stop_brain_batch` follow and stop it; a re-run reuses a finished case only if its input files (path, size, content) are unchanged. Before, every scan was its own tool call and job.
- `licence_status` says whether the FreeSurfer licence file is found, missing or invalid, without starting anything or showing its content. Before, the licence was only checked when a run started.

### Changed

- `segment_brain` also writes the label map as NIfTI on the input's voxel grid (`seg_nifti_path`) for NIfTI QC tools. Before, it wrote only the FastSurfer `.mgz`.
- Skills: `segmentation` sends many scans to one `segment_brain_batch` job started first, names the paths to longitudinal change normalised by sbTIV with time estimates, and says to check the licence with `licence_status`. Before, it described one scan at a time.
- `recon_all_status` also follows SAMSEG runs. Before, it covered recon-all and FastSurfer surfaces only.
- Skills: `segmentation` says when to use SAMSEG and how to normalise by intracranial volume. Before, it recommended FastSurfer's `BrainSegVol`, a brain volume, as the head-size normaliser.
- Skills: `segmentation` says that white-matter lesions or tumours can be mislabelled by FastSurfer, recon-all and SAMSEG and bias tissue volumes, and points to SAMSEG lesion mode for MS. Before, volumes of such patients were reported without that caveat.
- `segment_brain` and `segment_brain_batch(method="fastsurfer")` say in `head_size_note` that their results hold no intracranial volume and that `BrainSegVol` is not a head-size normaliser; use SAMSEG's sbTIV. Before, the result offered `BrainSegVol` for head-size normalisation.

### Fixed

- `segment_brain_batch` returns no `job_id` when the job slot is busy and nothing was started. Before, the id made the agent describe the batch as queued.

## [0.3.0] - 2026-12-09

### Changed

- Outputs follow MedMCP's file convention (`_outputs.py` from medmcp-template): images derived from an image lie beside it as `<stem>[_space-X]…_desc-<method>[_<suffix>]`, tables, figures and logs go to `<workspace>/results/medmcp/neuro-core/` (one case's under its source's folders), and every output gets a `.json` sidecar. An `output_dir` or file name you give is used as given. Results now return every path they wrote (`sidecar_path(s)`, `transform_paths`, `label_table_path(s)`).
- Label maps get a `<name>_dseg.tsv` (`index`, `name`) instead of `<stem>_labels.csv`.
- `run_recon_all` and `lesion_frequency_map`: `output_dir` is optional.
- Workspace state moved to `<workspace>/.medmcp-workspace/`; the old places are moved on first use (a bind-mounted licence is used where it is).

| Tool | Before | After |
|---|---|---|
| `skull_strip` | `<stem>_skullstripped.nii.gz` | `<stem>_desc-hdbet.nii.gz` |
| `register_to_template`, `coregister` | `<stem>_space-<S>.nii.gz`, `<stem>_to_<S>_0GenericAffine.mat`, `_1Warp.nii.gz`, `_1InverseWarp.nii.gz` | `<stem>_space-<S>_desc-ants.nii.gz`, `<stem>_to-<S>_desc-ants_xfm.mat`, `<stem>_to-<S>_desc-ants_warp.nii.gz`, `<stem>_from-<S>_desc-ants_warp.nii.gz` |
| `coregister` (default place) | the fixed image's folder | beside each moving image; `<S>` is the fixed image's BIDS suffix, also for a derivative (`T1w_desc-hdbet` → `T1w`) |
| `apply_transform` | `<stem>_space-<S>.nii.gz` | `<stem>_space-<S>_desc-ants.nii.gz` (`<S>` from the reference's `space-` part when it has one) |
| `segment_brain` | `<stem>_dseg.mgz`, `<stem>_labels.csv`, `<stem>_volumes.csv` beside the input | `<stem>_desc-fastsurfer_dseg.mgz` + `.tsv` beside the input; `results/medmcp/neuro-core/<folders>/<stem>_desc-fastsurfer_volumes.csv` |
| `segment_brain(surfaces=True)` | `<input folder>/fastsurfer/<scan>/` | `results/medmcp/neuro-core/<folders>/fastsurfer/<scan>/` (with `output_dir`: unchanged) |
| `run_recon_all` | `output_dir` required | default `results/medmcp/neuro-core/<folders>/freesurfer/` |
| `freesurfer_stats` | `<subject>/medmcp_stats/aseg_volumes.csv`, … | `results/medmcp/neuro-core/<folders>/<subject>_aseg_volumes.csv`, `_aparc_cortical.csv`, `_global_measures.csv`, `_qc_aparc_aseg.png` |
| `select_mask_of_interest` | `<stem>_label-17-53_dseg.nii.gz`, `<stem>_label-…_overlay_dseg.nii.gz` | `<stem>_label-17and53_desc-select_dseg.nii.gz`, `<stem>_label-…_desc-selectoverlay_dseg.nii.gz` (+ `.tsv`) |
| `super_resolve` | `<stem>_eclare.nii.gz`, `<stem>_smore.nii.gz` | `<stem>_desc-eclare.nii.gz`, `<stem>_desc-smore.nii.gz` |
| `average_repeats` | `sub-01_ses-1_desc-average_T1w.nii.gz` / `<stem>_average.nii.gz`, PNG/log/QC beside it, `<stem>_from-<scan>.lta/.mat` | `<stem>_desc-average.nii.gz` beside the first scan; `results/medmcp/neuro-core/<folders>/<stem>_desc-average_snapshot.png`, `_log.json`, `_qc.csv`; `<scan>_to-average_desc-robusttemplate_xfm.lta` / `_desc-ants_xfm.mat` beside each scan |
| `lesion_load_by_atlas` | `<stem>_atlas-<atlas>_lesionload.csv`, `_dseg.nii.gz`, `_probseg/` beside the mask | `results/medmcp/neuro-core/<folders>/<stem>_atlas-<atlasName>_lesionload.csv`; `<stem>_atlas-<atlasName>_desc-ants_dseg.nii.gz` (+ `.tsv`) or `<stem>_atlas-<atlasName>_desc-ants/` beside the mask |
| `lesion_frequency_map` | all in `output_dir`; warped masks `<mask>_space-<S>.nii.gz` | cohort maps and figure in `results/medmcp/neuro-core/`; `<mask>_space-<S>_desc-ants.nii.gz` beside each mask |
| FreeSurfer licence | `.medmcp/licenses/freesurfer.txt` | `.medmcp-workspace/licenses/freesurfer.txt` |
| Job records | `.medmcp/freesurfer/jobs/` | `.medmcp-workspace/jobs/freesurfer/` |

### Fixed

- Output names: a source whose name ends in `_` or `-` (dcm2niix's `3000534_.nii.gz`) no longer gives a doubled separator (`3000534__desc-…`); `_outputs.py` from medmcp-template.


## [0.2.0] - 2026-11-30

### Added

- FreeSurfer: `run_recon_all` runs recon-all (FreeSurfer 8.2.0, in the image) as a background job, about an hour per scan; needs your free FreeSurfer licence.
- FreeSurfer: `segment_brain(surfaces=True)` adds FastSurfer's surface pipeline (cortical thickness, eTIV) as a 15-30 min background job.
- FreeSurfer: `recon_all_status` follows a run, also from a new chat; `freesurfer_stats` turns a finished run into CSVs and a QC image.
- Atlases: `lesion_load_by_atlas` measures lesion volume per brain region or white-matter tract (e.g. the corticospinal tract); `list_atlases` lists the bundled atlases.
- Atlases: `lesion_frequency_map` builds a cohort lesion-frequency map in MNI space, with a figure.
- Registration: `register_to_template` can also register to MNI152NLin6Asym (brain-tumour workflows); MNI152NLin2009cAsym stays the default.
- `average_repeats` averages repeated scans of one session (mpr-1..4, run-01/02) and flags a scan that moved.
- `select_mask_of_interest` keeps chosen labels of a segmentation or lesion map, optionally overlaid on a second map.
- `super_resolve` turns thick-slice MRI into isotropic images (ECLARE or SMORE; needs an NVIDIA GPU).
- Skills: `atlas` and `super-resolution`; `segmentation` now helps choose between segmentation, surfaces and recon-all.
- Approvals: every tool declares its effect (read-only, writes new files, destructive) for MedMCP's approval card.
- Viewer: `segment_brain` writes a label table, so the viewer names the structures in its legend.
- Releases: a `vX.Y.Z` tag publishes signed `:X.Y.Z`, `:X.Y` and `:latest` images with a GitHub Release; the server reports the stack's own version.

### Changed

- Background jobs: recon-all and surface runs start in their own container when the MedMCP core supports it.
- Image: starts through `tini`, ships `NOTICE`, and contains a modified FreeSurfer, marked as such; no licence key is ever included.
- Dependencies: ECLARE, SMORE and nilearn added.

### Fixed

- Background jobs: while another job runs, `segment_brain` still returns the segmentation and says the surfaces wait for a free slot, instead of failing as if the licence were missing.
- FreeSurfer licence: a missing or unusable licence gets one clear message (`licence_required` / `licence_invalid`); the file's content is never shown.
- Registration: `synquick` works again ("SyNQuick does not exist"), and ANTs errors are reported in full.
- Every tool refuses a truncated or corrupt image; `skull_strip` returned an empty brain from one.

## [0.1.0]

First release: brain extraction, registration and whole-brain segmentation as
MedMCP tools. Models and the template are baked into the image, so every tool runs
without network access. **Not licensed for clinical use.**

### Added

- `skull_strip` (HD-BET), and `warmup` to load the model before the first call; a GPU is used when available.
- `segment_brain` and `list_brain_segmentation_labels` (FastSurfer, no FreeSurfer licence needed): 95 brain structures and a volume table.
- `register_to_template`, `coregister` and `apply_transform` (ANTsPy), with the MNI152NLin2009cAsym template (full-head and skull-stripped) and a `registration` skill.
- Container image with the `org.medmcp.stack` label, for one-click install.
- Project scaffold: CI, contributor docs, all-contributors, the template-drift check, and `NOTICE` with licences and citations.
