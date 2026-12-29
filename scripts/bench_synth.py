#!/usr/bin/env python3
"""Benchmark SynthSeg and SynthSR on CPU and GPU on this machine.

Measures what run_synthseg / run_synthsr and segment_brain_batch(method="synthseg")
take on a given machine (workstation, cluster node, x86-64 or aarch64, e.g. a DGX Spark).
Needs only Python 3.9+ and uv on PATH; sets up
everything else in --work:

* the image's environment for them (docker/synth-requirements.txt, hashes checked):
  TensorFlow 2.20 with NVIDIA's CUDA wheels and tf-keras, for the CPU and the GPU;
* FreeSurfer 8.2.0's mri_synthseg / mri_synthsr and label files from GitHub at the
  image's commit, and the model files from FreeSurfer's git-annex store, SHA-256
  checked against docker/synth-models.txt.

Input: FreeSurfer's sample subject bert ($FREESURFER_HOME/subjects/bert/mri/orig/001.mgz)
if FreeSurfer is installed, else --input. Use bert or another open scan that is no
evaluation data of a study. For each device it runs SynthSeg (robust, parcellation,
volumes, QC) and SynthSR --repeats times and records wall time, peak RAM, peak GPU
memory and whether the GPU segmentation equals the CPU one; plus a conv3d throughput
test (TFLOP/s). ``gpu`` runs with cuDNN autotuning off, ``gpu-autotune`` (on request)
with TensorFlow's default. Results: <work>/results-<host>-<time>/results.json and summary.md.

    uv run scripts/bench_synth.py                      # cpu, and gpu if nvidia-smi finds one
    uv run scripts/bench_synth.py --devices cpu --threads 8 16
    uv run scripts/bench_synth.py --input /data/open/sub-01_T1w.nii.gz --work /scratch/synth
On Slurm: request one GPU and enough memory (SynthSeg and SynthSR took about 33 GB of
GPU memory on an RTX A6000; 32 GB of RAM covers the CPU runs), e.g.
``srun --gres=gpu:1 --cpus-per-task=16 --mem=48G uv run scripts/bench_synth.py``.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FS_COMMIT = "d932c45b7941662ea380a05efef580568b98d41a"
RAW = f"https://raw.githubusercontent.com/freesurfer/freesurfer/{FS_COMMIT}"
ANNEX = "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/repo/annex.git/annex/objects"
SCRIPTS = ["mri_synthseg/mri_synthseg", "mri_synthsr/mri_synthsr"]
LUT = "distribution/FreeSurferColorLUT.txt"
NPY = [
    "synthseg_segmentation_labels_2.0.npy",
    "synthseg_denoiser_labels_2.0.npy",
    "synthseg_parcellation_labels.npy",
    "synthseg_qc_labels_2.0.npy",
    "synthseg_segmentation_names_2.0.npy",
    "synthseg_parcellation_names.npy",
    "synthseg_qc_names_2.0.npy",
    "synthseg_topological_classes_2.0.npy",
]

CONV3D = r"""
import os, sys, time, json
import tensorflow as tf
dev = sys.argv[1]
if dev != "cpu" and not tf.config.list_physical_devices("GPU"):
    print(json.dumps({"error": "TensorFlow sees no GPU"})); sys.exit()
with tf.device("/CPU:0" if dev == "cpu" else "/GPU:0"):
    n, c, k = 96, 24, 3
    x = tf.random.normal((1, n, n, n, c)); w = tf.random.normal((k, k, k, c, c))
    f = tf.function(lambda a: tf.nn.conv3d(a, w, [1] * 5, "SAME"))
    # Synchronise on a scalar: copying the 85 MB result to the host would dominate.
    float(tf.reduce_sum(f(x)))
    reps, t = 0, time.perf_counter()
    while time.perf_counter() - t < 5:
        float(tf.reduce_sum(f(x))); reps += 1
    dt = (time.perf_counter() - t) / reps
print(json.dumps({"tflops": round(2 * n**3 * c * c * k**3 / dt / 1e12, 3)}))
"""


def log(msg: str) -> None:
    """Print a progress line."""
    print(f"[bench] {msg}", flush=True)


def sh(cmd: list[str], **kw: object) -> str:
    """Run a command; its stdout."""
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout  # type: ignore[call-overload]


# ── setup ───────────────────────────────────────────────────────────────────────


def fetch(url: str, dest: Path, sha256: str | None = None, size: int | None = None) -> None:
    """Download url to dest (atomically, retried), checking size and SHA-256 if given."""
    if dest.exists() and (sha256 is None or _sha(dest) == sha256):
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            break
        except OSError as exc:
            if attempt == 4:
                raise
            log(f"retry {url}: {exc}")
            time.sleep(15 * (attempt + 1))
    if size is not None and tmp.stat().st_size != size:
        sys.exit(f"{dest.name}: size {tmp.stat().st_size}, expected {size}")
    if sha256 is not None and _sha(tmp) != sha256:
        sys.exit(f"{dest.name}: SHA-256 mismatch")
    tmp.replace(dest)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def synth_home(work: Path) -> Path:
    """A minimal FREESURFER_HOME like the image's /opt/synth."""
    home = work / "synth"
    (home / "bin").mkdir(parents=True, exist_ok=True)
    (home / "models").mkdir(exist_ok=True)
    for s in SCRIPTS:
        fetch(f"{RAW}/{s}", home / "bin" / Path(s).name)
    fetch(f"{RAW}/{LUT}", home / "FreeSurferColorLUT.txt")
    for n in NPY:
        fetch(f"{RAW}/mri_synthseg/{n}", home / "models" / n)
    for line in (REPO / "docker" / "synth-models.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, key = line.split()
        sha = key.split("--")[1].split(".")[0]
        size = int(key.split("--")[0].removeprefix("SHA256E-s"))
        h = hashlib.md5(key.encode()).hexdigest()
        log(f"model {name}")
        fetch(f"{ANNEX}/{h[:3]}/{h[3:6]}/{key}/{key}", home / "models" / name, sha, size)
    return home


def make_env(work: Path) -> Path:
    """Create (once) the image's SynthSeg/SynthSR environment; its python.

    docker/synth-requirements.txt, hashes checked: TensorFlow 2.20 with NVIDIA's CUDA
    wheels on x86-64 and aarch64, so one environment serves the CPU and the GPU.
    """
    env = work / "env-synth"
    py = env / "bin" / "python"
    if (env / ".ready").exists():
        return py
    log("creating the environment (about 6 GB, TensorFlow 2.20 with CUDA)")
    sh(["uv", "venv", "-q", "--clear", "-p", "3.12", str(env)])
    req = REPO / "docker" / "synth-requirements.txt"
    venv = {**os.environ, "VIRTUAL_ENV": str(env)}
    sh(["uv", "pip", "install", "-q", "--require-hashes", "-r", str(req)], env=venv)
    (env / ".ready").write_text("")
    return py


# ── measuring ───────────────────────────────────────────────────────────────────


def gpu_used_mib() -> list[int]:
    """Memory in use per GPU (MiB); empty without nvidia-smi."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if visible and all(v.isdigit() for v in visible.split(",")):
            cmd += ["-i", visible]  # only the GPUs this job may use
        out = sh(cmd)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [int(x) for x in out.split()]


def run_measured(cmd: list[str], env: dict[str, str], log_path: Path) -> dict[str, object]:
    """Wall time, peak RSS of the child, peak GPU memory above the baseline."""
    base = gpu_used_mib()
    peak = list(base)
    done = threading.Event()

    def poll() -> None:
        while not done.wait(0.5):
            for i, v in enumerate(gpu_used_mib()):
                if i < len(peak):
                    peak[i] = max(peak[i], v)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    start = time.perf_counter()
    with open(log_path, "w") as fh:
        proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
        _, status, rusage = os.wait4(proc.pid, 0)
    wall = time.perf_counter() - start
    done.set()
    t.join()
    code = os.waitstatus_to_exitcode(status)
    return {
        "exit": code,
        "wall_sec": round(wall, 1),
        "peak_rss_gb": round(rusage.ru_maxrss / 1024**2, 2),
        "peak_gpu_gb": round(
            max((p - b for p, b in zip(peak, base, strict=False)), default=0) / 1024, 2
        ),
    }


def agreement(py: Path, a: Path, b: Path) -> float | None:
    """Fraction of equal voxels of two segmentations."""
    code = (
        "import sys, nibabel as nib, numpy as np\n"
        "x = np.asarray(nib.load(sys.argv[1]).dataobj)\n"
        "y = np.asarray(nib.load(sys.argv[2]).dataobj)\n"
        "print(float((x == y).mean()) if x.shape == y.shape else -1)"
    )
    if not (a.exists() and b.exists()):
        return None
    return round(float(sh([str(py), "-c", code, str(a), str(b)])), 6)


def machine() -> dict[str, object]:
    """CPU, GPU and host facts for the report."""
    info: dict[str, object] = {
        "host": socket.gethostname(),
        "arch": platform.machine(),
        "cpus_usable": len(os.sched_getaffinity(0)),
        "python": platform.python_version(),
    }
    try:
        for line in sh(["lscpu"]).splitlines():
            if line.startswith("Model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        q = "--query-gpu=name,memory.total,driver_version,compute_cap"
        info["gpus"] = sh(["nvidia-smi", q, "--format=csv,noheader"]).strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        info["gpus"] = []
    return info


def main() -> None:
    """Set up, run every device and task, write results.json and summary.md."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, default=Path.cwd() / "synth-bench")
    ap.add_argument("--input", type=Path, help="an open brain scan (default: FreeSurfer's bert)")
    ap.add_argument(
        "--devices",
        nargs="+",
        choices=["cpu", "gpu", "gpu-autotune"],
        help="default: cpu, and gpu if found. gpu runs with cuDNN autotuning off "
        "(TF_CUDNN_USE_AUTOTUNE=0), gpu-autotune with TensorFlow's default (on)",
    )
    ap.add_argument("--threads", type=int, nargs="+", default=[8])
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    inp = args.input
    if inp is None:
        fs = os.environ.get("FREESURFER_HOME", "")
        inp = Path(fs) / "subjects" / "bert" / "mri" / "orig" / "001.mgz"
        if not fs or not inp.exists():
            sys.exit("No FreeSurfer bert found: pass --input <an open brain scan>.")
    if shutil.which("uv") is None:
        sys.exit("uv not found on PATH (https://docs.astral.sh/uv/).")
    devices = args.devices or (["cpu", "gpu"] if gpu_used_mib() else ["cpu"])

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    home = synth_home(work)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = work / f"results-{socket.gethostname()}-{stamp}"
    out.mkdir()
    results: dict[str, object] = {"machine": machine(), "input": str(inp), "runs": [], "conv3d": {}}
    runs: list[dict[str, object]] = results["runs"]  # type: ignore[assignment]
    log(f"input {inp}; devices {devices}; results in {out}")

    for device in devices:
        py = make_env(work)
        base_env = {
            **os.environ,
            "FREESURFER_HOME": str(home),
            "TF_USE_LEGACY_KERAS": "1",
            "TF_CPP_MIN_LOG_LEVEL": "2",
            "TF_FORCE_GPU_ALLOW_GROWTH": "true",
        }
        if device == "cpu":
            base_env["CUDA_VISIBLE_DEVICES"] = "-1"
        elif device == "gpu":
            # Autotuning tries every cuDNN algorithm for each new 3-D shape: on an RTX A6000
            # it made SynthSeg 172 s instead of 29 s, with the same segmentation.
            base_env["TF_CUDNN_USE_AUTOTUNE"] = "0"
        conv = subprocess.run(
            [str(py), "-c", CONV3D, device], env=base_env, capture_output=True, text=True
        )
        try:
            results["conv3d"][device] = json.loads(conv.stdout.strip().splitlines()[-1])  # type: ignore[index]
        except (IndexError, json.JSONDecodeError):
            results["conv3d"][device] = {"error": conv.stderr[-500:]}  # type: ignore[index]
        log(f"conv3d {device}: {results['conv3d'][device]}")  # type: ignore[index]
        for threads in args.threads if device == "cpu" else args.threads[:1]:
            env = {**base_env, "OMP_NUM_THREADS": str(threads)}
            dev_flags = ["--cpu"] if device == "cpu" else []
            for rep in range(args.repeats):
                tag = f"{device}-t{threads}-r{rep}"
                jobs = {
                    "synthseg": [
                        "mri_synthseg", "--i", str(inp), "--o", str(out / f"seg-{tag}.nii.gz"),
                        "--robust", "--parc", "--vol", str(out / f"vol-{tag}.csv"),
                        "--qc", str(out / f"qc-{tag}.csv"),
                    ],
                    "synthsr": [
                        "mri_synthsr", "--i", str(inp), "--o", str(out / f"sr-{tag}.nii.gz"),
                    ],
                }  # fmt: skip
                for task, (script, *rest) in jobs.items():
                    cmd = [str(py), str(home / "bin" / script), *rest, *dev_flags]
                    cmd += ["--threads", str(threads)]
                    r = run_measured(cmd, env, out / f"{task}-{tag}.log")
                    r.update(task=task, device=device, threads=threads, repeat=rep)
                    runs.append(r)
                    log(json.dumps(r))
    if "gpu" in devices and "cpu" in devices:
        t0 = args.threads[0]
        results["gpu_vs_cpu_seg_voxel_agreement"] = agreement(
            work / "env-synth" / "bin" / "python",
            out / f"seg-cpu-t{t0}-r0.nii.gz",
            out / f"seg-gpu-t{t0}-r0.nii.gz",
        )
    (out / "results.json").write_text(json.dumps(results, indent=1))

    lines = [f"# SynthSeg / SynthSR benchmark, {results['machine']['host']}", ""]  # type: ignore[index]
    lines += [f"- {k}: {v}" for k, v in results["machine"].items()]  # type: ignore[union-attr]
    lines += [f"- input: {inp}", f"- conv3d TFLOP/s: {results['conv3d']}"]
    if "gpu_vs_cpu_seg_voxel_agreement" in results:
        lines.append(
            f"- GPU vs CPU segmentation, voxels equal: {results['gpu_vs_cpu_seg_voxel_agreement']}"
        )
    lines += [
        "",
        "| task | device | threads | repeat | exit | wall s | peak RAM GB | peak GPU GB |",
    ]
    lines += ["|---|---|---|---|---|---|---|---|"]
    for r in runs:
        lines.append(
            f"| {r['task']} | {r['device']} | {r['threads']} | {r['repeat']} | {r['exit']} "
            f"| {r['wall_sec']} | {r['peak_rss_gb']} | {r['peak_gpu_gb']} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log(f"done: {out}/summary.md (outputs and logs beside it; send results.json)")


if __name__ == "__main__":
    main()
