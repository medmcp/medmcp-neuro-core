---
name: segmentation
description: Workflow for whole-brain segmentation and structure volumetry (e.g. thalamic volume) using FastSurfer, and for cortical surfaces and cortical thickness with FastSurfer's surface pipeline or FreeSurfer recon-all
---

# Brain segmentation & volumetry workflow

`segment_brain` runs FastSurfer's deep-learning segmentation (FastSurferVINN,
seg-only) to label cortical and subcortical structures and produce a per-structure
**volume CSV** — no FreeSurfer license required, GPU-accelerated.

## When to use

- The user wants a **volume** for a specific structure (e.g. *thalamic volume*,
  hippocampus, ventricles) or a whole-brain label map.
- The user wants subcortical/cortical morphometry on a T1w scan.

## Which pipeline: segmentation, FastSurfer surfaces, or FreeSurfer recon-all?

Decide before starting: two of the three run in the background for a while and need a licence.

| Need | Use | Time | Licence |
|---|---|---|---|
| Volumes of subcortical structures or DKT cortical parcels, a label map | `segment_brain(...)` (FastSurfer segmentation) | about 1 min on a GPU | none |
| Cortical **thickness**, surface area, surfaces, eTIV, quickly | `segment_brain(..., surfaces=True)` (FastSurfer segmentation + its surface pipeline, recon-surf) | segmentation now, then about **15-30 min** CPU in the background | FreeSurfer licence |
| The **reference FreeSurfer pipeline** (to match published FreeSurfer studies, or the user asks for FreeSurfer / recon-all) | `run_recon_all(t1_path)` | about **1 h** per scan (8 threads), background | FreeSurfer licence |

- Default to the plain segmentation for volumes. Offer the surface options only when
  the user needs thickness, area, surfaces or eTIV, or asks for FreeSurfer.
- FastSurfer surfaces and recon-all give comparable, not identical, thickness: do not
  mix the two pipelines, or either with the plain segmentation's volumes, within one
  comparison.
- **The licence** (both surface options): FreeSurfer's programs need the user's own
  licence file. It is free: register at
  https://surfer.nmr.mgh.harvard.edu/registration.html and save the emailed
  `license.txt` in the workspace as `.medmcp-workspace/licenses/freesurfer.txt` (a
  licence at the older place `.medmcp/licenses/freesurfer.txt` is moved there by the
  tools on first use; or pass
  `license_path` to a file inside the workspace). The tools check the file once per
  call (exists, readable, shaped like a licence). Without a usable one,
  `run_recon_all` starts nothing and `segment_brain(surfaces=True)` still segments;
  `status` / `surfaces.status` is `licence_required` (no file) or `licence_invalid`
  (unreadable, not a licence, outside the workspace) with the exact problem. Relay it
  and wait for the user to fix the file.
- **Hands off the licence file.** It is the user's personal key. Pass its path as it
  is. Never copy, move, rename, `chmod`, `cat`, open or print it, never make a copy
  elsewhere to retry with, and never ask the user to paste it into the chat. Only a
  `licence_required` / `licence_invalid` status means a licence problem; anything
  else is not.
- **Background jobs**: both surface runs return at once with a `job_id` and keep
  running when the chat is idle or closed. Tell the user so; they can ask for progress
  at any time, also from a new chat: `recon_all_status(job_id)` (or the subject
  folder, or no argument to list every run). Do not poll in a loop. When it is
  `done`, `freesurfer_stats(subject_dir)` gives per-hemisphere mean thickness and
  white-surface area, eTIV and the subcortical volumes, writes CSVs (volumes;
  thickness/area/volume per region; global measures) and a QC image. For a FastSurfer
  run the subject folder is `surfaces.subject_dir`.
- **Where things go** (MedMCP's file convention): the label map lies beside the T1;
  tables go to `results/medmcp/neuro-core/<the T1's folders>/`. FreeSurfer and
  FastSurfer subject folders keep FreeSurfer's own layout and lie, unless the user
  names a folder, under the same results folder: `.../freesurfer/<subject_id>/`
  (recon-all) and `.../fastsurfer/<scan>/` (FastSurfer surfaces). A folder the user
  names (`output_dir`) is used as given. Always pass on the paths the result gives.
- **Busy job slot is not a licence problem.** MedMCP runs one background job at a time
  by default and does not queue. When this stack's own run already holds the slot, the
  result says `waiting_for_job_slot` (`surfaces.status` for `segment_brain`, where the
  segmentation is still done) with `running_job` and the `retry_call` to make later.
  If instead the call fails with *MedMCP did not start the background job: … already
  running*, the slot is busy too (maybe a job of another stack); for
  `segment_brain` the segmentation files are already written. In both cases:
  tell the user a background job is running, offer `recon_all_status`, and make the
  same call again once it is done. Do not touch the licence, do not change other
  arguments, do not retry in a loop.
- recon-all runs FreeSurfer's classic stream (`recon-all -all -no-v8`); FreeSurfer 8's
  Synth* stream is not in the image. A subject folder is never overwritten: a second
  run needs a new `subject_id` / `output_dir`, and an interrupted run is started again,
  not resumed.
- Results are research use only (FreeSurfer is not approved for clinical use). Report
  FreeSurfer's numbers as given; normalising by eTIV is the user's call.

## Steps (segmentation)

1. **Confirm the input is T1w.** FastSurfer is trained on T1-weighted MRI (MPRAGE
   is the canonical sequence, but any T1w — MP2RAGE, SPGR, … — is fine; do **not**
   restrict to MPRAGE). `segment_brain` also checks this itself: a filename naming a
   non-T1w contrast (`FLAIR`, `T2w`, `dwi`, …) comes back in the `warnings` field.
   Note the header alone *cannot* confirm contrast (NIfTI has no sequence field), so
   this is a filename heuristic — relay the warning and offer to coregister a T1w
   instead. Do **not** silently run on non-T1w.
2. **Do not skull-strip first.** FastSurfer accepts full-head *and* skull-stripped
   input and does its own brain extraction. Running `skull_strip` beforehand is
   unnecessary (and harmless, but don't add the step on the user's behalf).
3. **Run `segment_brain`** with `device="auto"` (uses the GPU when available; falls
   back to CPU, which is much slower — tell the user if it resolves to CPU). If the
   image is strongly anisotropic or thick-slice (e.g. 1×1×5 mm 2D clinical scans),
   the call raises rather than producing a garbage segmentation; relay the error and
   only re-run with `force=True` if the user explicitly accepts degraded quality.
4. **Report the requested structure.** When the user asked for a specific volume,
   read the CSV at `volumes_path` and report the matching row(s) — e.g. for the
   thalamus, the `Left-Thalamus` and `Right-Thalamus` rows (values in **mm³**).
   Match the structure names verbatim (see below). Offer the full CSV for other
   structures rather than dumping every row.

## Getting a specific structure's volume

The volumes CSV has columns `structure,volume_mm3`. The `structure` column holds
FastSurfer's **exact StructNames** (case-sensitive, hyphenated): non-cortical
structures follow the aseg convention (`Left-Thalamus`, `Right-Hippocampus`, `CSF`,
`Brain-Stem`, …) and cortical parcels are `ctx-lh-<stem>` / `ctx-rh-<stem>`
(Desikan-Killiany-Tourville, e.g. `ctx-lh-superiorfrontal`). Match them verbatim — a
lowercased/spaced guess like `left thalamus` will not be found. Call
`list_brain_segmentation_labels()` to see the exact names before searching the CSV.

## Gotchas

- **Comparing volumes across subjects** — raw mm³ volumes scale with head size, so
  for cross-subject or cohort comparisons normalise by head size. The CSV's final
  `BrainSegVol` row (total brain-segmentation volume, mm³) is the normaliser to use:
  report each structure as a fraction of `BrainSegVol`. Note this is brain-segmentation
  volume, **not** eTIV/ICV — true eTIV needs a Talairach registration that requires a
  FreeSurfer license, which this license-free seg-only pipeline deliberately avoids;
  `BrainSegVol` is the license-free equivalent for head-size normalisation.
- **Output is a FreeSurfer `.mgz` label map** (`<stem>_desc-fastsurfer_dseg.mgz`)
  beside the input, with `<stem>_desc-fastsurfer_dseg.tsv` (`index`, `name`) and a
  `.json` sidecar beside it — the workspace viewer renders MGZ natively, names the
  legend from that table, and you can overlay it on the input by dragging it onto the
  image. The volume CSV (`<stem>_desc-fastsurfer_volumes.csv`) is in
  `results/medmcp/neuro-core/<the input's folders>/`. To warp it into template space, use `apply_transform` with
  `interpolation="NearestNeighbor"` (it's an integer label map).
- **Runtime** — segmentation is substantially faster on GPU than on CPU. The
  result reports which `device` was used.
- **T1w only** — FastSurfer is not contrast-agnostic. For heterogeneous/clinical
  multi-contrast cohorts, flag that a contrast-robust method may be more appropriate.
- **Resolution** — FastSurfer conforms to ~1 mm internally and handles ~0.7–1.0 mm
  native, so ordinary 1 mm variation is fine. `segment_brain` warns when resolution
  drifts outside ~0.7–1.3 mm or is mildly anisotropic, and **refuses** strongly
  anisotropic / thick-slice data (≥2 mm voxels or ≥2× anisotropy) unless `force=True`,
  because conforming such scans yields a meaningless segmentation. Always read back
  the `warnings` field and pass it on to the user.
