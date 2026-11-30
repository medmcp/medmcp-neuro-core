# Changelog

Notable, user-visible changes to medmcp-neuro-core. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); entries land under
**Unreleased** as PRs merge and move under a version heading at release time.

## [Unreleased]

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
