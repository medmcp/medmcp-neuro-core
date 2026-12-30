"""Install HD-BET's weights at image build time, checked by SHA-256.

First from HD-BET's own source (Zenodo, through HD-BET's downloader). Since late
December 2026 Zenodo refuses automated downloads (403, or a reply without a
Content-Length that HD-BET's downloader cannot read), so if that fails the same
files are taken from the layer of medmcp-neuro-core 0.4.0 that holds them
(ghcr.io/medmcp/neuro-core:0.4.0, pinned by digest). Either way the four files
must match the SHA-256s below, which are those of HD-BET 2.0's release
(release_v1.5.0.zip on Zenodo record 14445620) as installed in 0.4.0.
"""

import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

from HD_BET.checkpoint_download import maybe_download_parameters
from HD_BET.paths import folder_with_parameter_files

EXPECTED = {
    "fold_all/checkpoint_final.pth": (
        "d31dc59b4c5fe0028070901870c44c0b526f48c507ce50804941344356df7b52"
    ),
    "plans.json": "c4994d570255573277d57dfd2789a4c5c25dfe6c4c050625f1d186adbbcf8811",
    "dataset.json": "aad907d0ec0abbd49da7eabacf640a768efd83e8e96e8b60322a2739b7de766a",
    "dataset_fingerprint.json": "4c94453a38206fe773cfb0a0223dbab39a495ae3bb9b8c485784ec86650825d7",
}
REPOSITORY = "medmcp/neuro-core"
# The amd64 layer of 0.4.0 made by `maybe_download_parameters()`; the arm64 layer
# holds the same files (same SHA-256s), so one layer serves both architectures.
LAYER = "sha256:3bd3ec34d612a5263fc3525eebbff27abfb00a1591f66823ccbcb2d6628bf193"
PREFIX = "root/hd-bet_params/release_2.0.0/"

target = Path(folder_with_parameter_files)


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified() -> bool:
    """Whether all four files are in place with the expected SHA-256."""
    for name, expected in EXPECTED.items():
        path = target / name
        if not path.is_file() or sha256(path) != expected:
            print(f"hdbet-weights: {name} missing or different", file=sys.stderr)
            return False
    return True


def from_zenodo() -> bool:
    """HD-BET's own downloader, twice."""
    for attempt in (1, 2):
        try:
            maybe_download_parameters()
            return verified()
        except Exception as error:  # any failure means: next source
            print(f"hdbet-weights: Zenodo attempt {attempt}: {error!r}", file=sys.stderr)
            time.sleep(15)
    return False


def get(url: str, headers: dict[str, str]) -> bytes:
    """GET with retries."""
    for attempt in range(1, 6):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=300) as response:
                return response.read()
        except Exception as error:
            if attempt == 5:
                raise
            print(f"hdbet-weights: {url} attempt {attempt}: {error!r}", file=sys.stderr)
            time.sleep(15 * attempt)
    raise AssertionError


def from_published_image() -> bool:
    """The files from the pinned layer of medmcp-neuro-core 0.4.0 on ghcr.io."""
    token_url = f"https://ghcr.io/token?scope=repository:{REPOSITORY}:pull"
    token = json.loads(get(token_url, {}))["token"]
    blob = get(
        f"https://ghcr.io/v2/{REPOSITORY}/blobs/{LAYER}",
        {"Authorization": f"Bearer {token}"},
    )
    if "sha256:" + hashlib.sha256(blob).hexdigest() != LAYER:
        print("hdbet-weights: layer digest differs", file=sys.stderr)
        return False
    shutil.rmtree(target, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as layer:
        for name in EXPECTED:
            member = layer.getmember(PREFIX + name)
            source = layer.extractfile(member)
            assert source is not None
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(source.read())
    return verified()


if __name__ == "__main__":
    if from_zenodo():
        print("hdbet-weights: from Zenodo, SHA-256 verified")
    elif from_published_image():
        print(f"hdbet-weights: from ghcr.io/{REPOSITORY}:0.4.0 layer, SHA-256 verified")
    else:
        sys.exit("hdbet-weights: no verified copy of HD-BET's weights")
