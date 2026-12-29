---
name: segmentation
description: Workflow for whole-brain segmentation and structure volumetry (e.g. thalamic or hippocampal volume) using FastSurfer, many scans or a whole cohort in one background batch job, intracranial volume (sbTIV), multi-contrast and MS-lesion-aware segmentation and longitudinal brain-volume change with SAMSEG, segmentation of clinical scans of any contrast and resolution (thick-slice T2w/FLAIR, CT) with SynthSeg, and cortical surfaces and thickness with FastSurfer's surface pipeline or FreeSurfer recon-all
---

# Brain segmentation & volumetry workflow

`segment_brain` runs FastSurfer's deep-learning segmentation (FastSurferVINN,
seg-only) to label cortical and subcortical structures and produce a per-structure
**volume CSV** — no FreeSurfer license required, GPU-accelerated.

## When to use

- The user wants a **volume** for a specific structure (e.g. *thalamic volume*,
  hippocampus, ventricles) or a whole-brain label map.
- The user wants subcortical/cortical morphometry on a T1w scan.

## Many scans: one batch job, started first

More than two or three scans (a cohort, all sessions of a study): use
`segment_brain_batch`, never one `segment_brain` / `run_samseg` call per scan and never a
script that loops over the tools. One call, one approval, one background job for all
scans; it runs them one after the other, records each scan's result, and
`brain_volumes.csv` (one row per scan) fills as they finish.

1. **Take the scans from the confirmed selection.** Pass `cases_path` = the
   `confirmed_path` of medmcp-cohort's `confirm_selection` (columns `subject_id`,
   `session_id`, `path`, `role`; `session_index` orders the sessions). Do not hard-code
   paths. Without a selection, a table with one row per scan (subject, session, image)
   or `cases=[{"subject_id", "session_id", "image"}, ...]` works too. Several roles
   (T1w, FLAIR, ...): the plain T1 role is found by name; else pass `role`.
2. **Choose the method** (one per `output_dir`):
   - `fastsurfer`: structure volumes (FastSurfer names, e.g. `Left-Hippocampus`) and
     `BrainSegVol` (brain volume, not an ICV). GPU.
   - `samseg`: SAMSEG on each T1w: volumes and sbTIV (intracranial volume). CPU, no
     licence.
   - `samseg_long`: longitudinal SAMSEG per subject over all its sessions (two or
     more; single-session subjects are listed as problems): the most consistent
     volumes over time, sbTIV per session. CPU; needs the FreeSurfer licence.
3. **Start the batch first, then prepare tables while it runs** (clinical table,
   session intervals, the analysis plan). Give the user `estimated_time` from the
   result, the `job_id`, and that `brain_batch_status(job_id)` shows progress from any
   chat. Do not poll in a loop.
4. **When done:** `brain_batch_status` lists failed scans with their reason (relay
   them; the same `segment_brain_batch` call again retries them and skips finished
   ones whose input files are unchanged; scans whose files changed since run again and
   are counted in `n_rerun_inputs_changed`: tell the user). Then QC the label maps before analysing: columns `seg_nifti` (NIfTI labels)
   on `qc_image` (the image they lie on) are what NIfTI QC tools such as
   `qc_segmentation` read; `seg` (`.mgz`) is for the workspace viewer.
5. Analyse `brain_volumes.csv` with the stats tools (one row per scan: `subject_id`,
   `session_id`, `timepoint`, `sbtiv_mm3` or `brain_seg_vol_mm3`, one column per
   structure in mm³). Rows with `status` other than `done` have no volumes.

**Time on this machine** (DGX Spark, GPU shared, 8 threads, T1w of about 1 mm; measured
on open data, rough):

| Method | Per | Time |
|---|---|---|
| `fastsurfer` | scan | about 1 min (48 s) |
| `samseg` | scan | about 2 min (105-113 s) |
| `samseg_long` | subject with 2 sessions | about 10 min (9.2 min); about 5 min more per further session |

So 26 subjects × 2 sessions (52 scans): about an hour with `fastsurfer`, under two
hours with `samseg`, about four to five hours with `samseg_long`. The result's
`estimated_time` gives the figure for the batch; say it before starting.

## Longitudinal change normalised to head size (e.g. hippocampal volume over time)

Pick one path before starting and say which:

- **Preferred: `segment_brain_batch(method="samseg_long")`**, one run per subject over
  all its sessions. Volumes and sbTIV come from one pipeline, and the joint model
  makes change over time more consistent than separate runs. Needs the licence.
- **Without a licence, or when FastSurfer's labels are wanted:** a `fastsurfer` batch
  for the volumes and a `samseg` batch (separate `output_dir`) for sbTIV; join the two
  CSVs on `case_id`. Say that volumes and ICV then come from two pipelines.
- **Within a person** the head does not change: compare raw volumes over time and use
  sbTIV (one value per subject, e.g. the mean over sessions, or the baseline) for
  comparisons between people. FastSurfer's `BrainSegVol` is no ICV: it shrinks with
  atrophy.

## The FreeSurfer licence: check, do not assume

Before planning anything that needs the licence (`samseg_long`, `run_samseg_long`,
`run_recon_all`, `segment_brain(surfaces=True)`), call `licence_status()`. It says
`found`, `missing` or `invalid` and where it looked (by default
`<workspace>/.medmcp-workspace/licenses/freesurfer.txt`), never the content. Do not skip a
licence-needing method because you guessed there is no licence, and do not look for
the file yourself.

## Which pipeline: segmentation, SAMSEG, FastSurfer surfaces, or FreeSurfer recon-all?

Decide before starting: all but the first run in the background, and some need a licence.

| Need | Use | Time | Licence |
|---|---|---|---|
| Volumes of subcortical structures or DKT cortical parcels, a label map | `segment_brain(...)` (FastSurfer segmentation) | about 1 min on a GPU | none |
| The same, or SAMSEG, for **many scans** (a cohort, all sessions) | `segment_brain_batch(output_dir, cases_path=<confirmed selection>, method=...)` | see "Many scans" above, background | only for `samseg_long` |
| **Intracranial volume** (sbTIV) for head-size normalisation, e.g. hippocampal volume / ICV | `run_samseg([t1w])`, then `samseg_stats` | a few minutes CPU, background | none |
| Segmentation from **several contrasts** or a non-T1 scan (T2w, FLAIR, clinical sequences) | `run_samseg([t1w, flair, ...])` | a few minutes, background | none |
| Volumes from **one clinical scan of any contrast or resolution** (thick-slice T2w/FLAIR, 5 mm, CT, low-field), with QC scores and total intracranial volume | `run_synthseg(path)`; a cohort: `segment_brain_batch(..., method="synthseg")` | about 30 s on a GPU with ~34 GB free, else 2-3 min CPU | none |
| **MS: brain volumes that lesions do not distort** (lesions not mislabelled as grey matter); not for lesion load, which is LST-AI's (`segment_ms_lesions`, neuro-ms stack) | `run_samseg([t1w, flair], lesion=True)` | 15-50 min, background | none |
| **Brain-volume change over time** (atrophy rate, e.g. MS) | `run_samseg_long([[t1w_1, flair_1], [t1w_2, flair_2]], lesion=True)` | about 1 h for 2-3 time points, background | FreeSurfer licence (its registration step) |
| Cortical **thickness**, surface area, surfaces, eTIV, quickly | `segment_brain(..., surfaces=True)` (FastSurfer segmentation + its surface pipeline, recon-surf) | segmentation now, then about **15-30 min** CPU in the background | FreeSurfer licence |
| The **reference FreeSurfer pipeline** (to match published FreeSurfer studies, or the user asks for FreeSurfer / recon-all) | `run_recon_all(t1_path)` | about **1 h** per scan (8 threads), background | FreeSurfer licence |

- Default to the plain segmentation for volumes of a 1 mm T1w. Offer SynthSeg for
  a clinical, thick-slice or non-T1 scan that `segment_brain` refuses. Offer SAMSEG when the user needs
  intracranial volume, works with MS lesions or several contrasts, or follows a patient
  over time; offer the surface options only when the user needs thickness, area or
  surfaces, or asks for FreeSurfer.
- **Do not mix pipelines within one comparison.** SAMSEG, FastSurfer and recon-all
  label the same structures with different methods; their volumes are comparable,
  not identical; so do SynthSeg's. Within one study, take every volume (and the ICV it
  is normalised by) from one pipeline.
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
- **Background jobs**: the surface runs and SAMSEG return at once with a `job_id` and keep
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
  (recon-all) and `.../fastsurfer/<scan>/` (FastSurfer surfaces). SAMSEG runs keep
  SAMSEG's layout in `.../samseg/<subject_id>/` under the first image's results folder. A folder the user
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
- When a SAMSEG run is `done`, `samseg_stats(subject_dir)` reads SAMSEG's own
  volumes: sbTIV and lesion volume per time point, every structure's volume, and two
  CSVs with a `.json` sidecar each, beside the run folder (`<run>_samseg_volumes.csv`:
  timepoint, structure, volume_mm3; `<run>_samseg_summary.csv`: timepoint, sbtiv_mm3,
  lesion_volume_mm3).
- recon-all runs FreeSurfer's classic stream (`recon-all -all -no-v8`); FreeSurfer 8's
  Synth* stream is not in the image. A subject folder is never overwritten: a second
  run needs a new `subject_id` / `output_dir`, and an interrupted run is started again,
  not resumed.
- Results are research use only (FreeSurfer is not approved for clinical use). Report
  FreeSurfer's numbers as given; normalising by eTIV is the user's call.

## SynthSeg: any contrast, any resolution

`run_synthseg` runs FreeSurfer 8.2.0's SynthSeg (Billot et al. 2023), a network trained
on synthetic images so that it segments a scan of **any contrast and resolution** without
preprocessing: T1w, T2w, FLAIR, PD, CT, low-field, also 5-7 mm clinical slices that
`segment_brain` refuses. The segmentation always comes out at **1 mm isotropic**
(whole-brain labels as FreeSurfer's aseg; `parcellation=True` adds cortical DK parcels),
with a volumes CSV including **total intracranial volume** and a QC CSV.

- `robust=True` (default) is SynthSeg-robust, made for clinical scans; keep it.
- **QC**: scores 0-1 per structure group; below 0.65 the tool warns. Relay it and say
  that those structures' volumes are not reliable. Check the segmentation over the
  image before reporting volumes of a scan with low QC.
- **Thick slices**: volumes from a 5 mm scan are estimates at the precision the scan
  allows; SynthSeg fills in plausible detail, it does not recover lost information.
  Say so when reporting them, and do not compare them with volumes from 1 mm scans of
  other pipelines.
- **Device**: `device="auto"` takes the NVIDIA GPU with the most free memory if it has
  about 34 GB free (about 30 s per scan), else the CPU (2-3 min with 8 threads, up to
  about 18 GB of RAM); the result's `device` and `warnings` say which. With a language
  model on the same GPU it is usually the CPU: say so when the user expects speed.
  GPU and CPU agree on 99.97 % of voxels, volumes within 0.5 %.
- **Many scans** (a cohort): one `segment_brain_batch(output_dir, cases_path=...,
  method="synthseg")` job, started first, not one `run_synthseg` per scan. Its table
  has a `total intracranial` column (mm³) for head-size normalisation, `device` per scan,
  and the low-QC groups in `warnings`; QC each label map on its `qc_image`.
- Not for: MS lesion-aware volumes (SAMSEG lesion mode), longitudinal change (SAMSEG
  longitudinal), thickness (surfaces). For a good 1 mm T1w, FastSurfer is the default.

## SAMSEG: intracranial volume, lesions, longitudinal change

- **Inputs.** One session's images, the reference first (usually the T1w):
  `run_samseg([t1w, flair])`. SAMSEG co-registers the others to the first
  itself. It accepts any contrast and resolution and needs no skull stripping (give it
  the full head: sbTIV needs the skull and CSF). Contrast names come from the file
  names (t1w, t2w, flair, pd) or `contrasts=['t1w', 'flair']`; check them in the result.
- **Lesions (MS).** `lesion=True` with a T1w and a FLAIR of the same session. The
  lesion mask pattern defaults to 1 for FLAIR/T2w (lesions brighter than cortex) and 0
  for the others, i.e. `[0, 1]` for T1w + FLAIR; change it only if the user asks.
  T1w alone works but is much less reliable (the result warns). The lesion volume is
  `lesion_volume_mm3` in samseg_stats, the label `Lesions` in the segmentation.
  **Do not use SAMSEG for lesion load.** Its lesion volumes underestimate: on open
  MS data (FLAIR + T1w, against expert consensus masks) Dice was 0 to 0.65 and the
  volume about half the manual one, and on thick-slice FLAIR (3 mm or more) small
  lesions are missed. For lesion load, counts and lesion masks use LST-AI
  (`segment_ms_lesions` in the neuro-ms stack). Use SAMSEG's lesion mode only so that
  lesions do not distort the tissue volumes and sbTIV; if its `lesion_volume_mm3` is
  reported at all, say that it underestimates.
- **Longitudinal.** `run_samseg_long(timepoints)` with one list per
  session, in time order, each with the same contrasts in the same order. It
  registers the sessions to an unbiased base and segments them jointly, which makes
  volume change more consistent than separate runs: prefer it to repeated
  `run_samseg` calls for atrophy. It needs the user's FreeSurfer licence (handled as
  for recon-all: `licence_required` / `licence_invalid` mean nothing started).
- **Status and results** as for the other background runs: `recon_all_status(job_id)`,
  then `samseg_stats(subject_dir)`.

## Head-size normalisation (ICV)

- Raw volumes scale with head size. For comparisons across people (e.g. hippocampal
  atrophy), normalise by intracranial volume: report `volume / ICV`, or use ICV as a
  covariate in the statistical model (the stats tools; do not compute statistics by
  hand).
- **Which ICV.** Prefer SAMSEG's **sbTIV** (`run_samseg` + `samseg_stats`): it needs no
  licence and no Talairach registration, works on any T1w (also clinical), and adults
  typically lie between about 1.2 and 1.8 litres. recon-all's and FastSurfer-surfaces'
  **eTIV** (`freesurfer_stats`) is the classic FreeSurfer estimate (licence, background
  run). FastSurfer's plain segmentation has **no ICV**: its `BrainSegVol` is brain
  volume, which shrinks with atrophy, so normalising an atrophy measure by it hides
  part of the atrophy: it is **not** a head-size normaliser. `segment_brain` and
  `segment_brain_batch(method="fastsurfer")` results say so in `head_size_note`; pass
  it on whenever their volumes are compared across people or normalised, and offer
  sbTIV (`run_samseg` / `run_samseg_long`, then `samseg_stats`) instead.
- Normalise by an ICV from the same pipeline as the volumes where possible, and say
  which ICV was used. sbTIV and eTIV differ by a few percent for the same head; never
  mix them within one comparison.
- **Normalised brain volume (MS).** SAMSEG's samseg.stats lists every structure's
  volume and the lesions. A brain parenchymal volume is a sum of tissue structures
  divided by sbTIV; which structures count is a definition the user should choose
  (state it). For change over time use run_samseg_long and report each time point's
  values; percent change between time points is then simple arithmetic on those
  values. Within one person the head does not change: sbTIV still varies by about 1 %
  between time points (measurement noise, the size of a year's atrophy), so for
  within-person change compare raw volumes, and use sbTIV for comparisons between
  people.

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

- **White-matter lesions and tumours bias tissue volumes.** FastSurfer, recon-all and
  SAMSEG without lesion mode can label MS lesions or a tumour as grey matter, ventricle
  or other tissue; when the scan is from such a patient, say so with the volumes.
  For MS use `run_samseg(..., lesion=True)` (or a lesion-filled T1w); a tumour has no
  such mode here, so name the bias.
- **Comparing volumes across subjects** — raw mm³ volumes scale with head size, so
  for cross-subject or cohort comparisons normalise by head size (see Head-size
  normalisation above). The CSV's final `BrainSegVol` row (total brain-segmentation
  volume, mm³) is brain volume, **not** ICV; for an intracranial volume without a
  licence run `run_samseg` and use its sbTIV.
- **Output is a FreeSurfer `.mgz` label map** (`<stem>_desc-fastsurfer_dseg.mgz`)
  beside the input, with `<stem>_desc-fastsurfer_dseg.tsv` (`index`, `name`) and a
  `.json` sidecar beside it — the workspace viewer renders MGZ natively, names the
  legend from that table, and you can overlay it on the input by dragging it onto the
  image. The volume CSV (`<stem>_desc-fastsurfer_volumes.csv`) is in
  `results/medmcp/neuro-core/<the input's folders>/`. The same labels are also written
  as NIfTI on the input's voxel grid (`<stem>_res-native_desc-fastsurfer_dseg.nii.gz`,
  `seg_nifti_path`): give that one, with the input image, to NIfTI tools such as a
  segmentation QC. The volumes CSV stays FastSurfer's own (counted on its internal 1 mm
  grid), so voxel counts on the NIfTI can differ slightly. To warp it into template
  space, use `apply_transform` with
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
