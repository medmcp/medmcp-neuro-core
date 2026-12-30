"""Install HD-BET's weights at image build time, checked by SHA-256.

First from HD-BET's own source (Zenodo, through HD-BET's downloader). Zenodo
refuses automated downloads from some networks, CI included (403, or a reply
without a Content-Length that HD-BET's downloader cannot read), so if that fails
the same files come from our mirror: the archive hdbet-weights-v1.5.0.zip, a file
of medmcp-neuro-core's release v0.4.1 (the files of Zenodo's release_v1.5.0.zip,
unchanged, CC BY 4.0, with their attribution). The release it was first published
in, hdbet-weights-v1.5.0, follows as a fallback (the same archive). Either way the four
files must match the SHA-256s below.
"""

import hashlib
import io
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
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
MIRRORS = [
    f"https://github.com/medmcp/medmcp-neuro-core/releases/download/{tag}/hdbet-weights-v1.5.0.zip"
    for tag in ("v0.4.1", "hdbet-weights-v1.5.0")
]
MIRROR_SHA256 = "f88d139cda5d948b15d29a8d7259f2b543f207602002ee263ea3678150b38eb8"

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
    """GET with retries; a 404 (no such release) fails at once."""
    for attempt in range(1, 6):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=300) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404 or attempt == 5:
                raise
            print(f"hdbet-weights: {url} attempt {attempt}: {error!r}", file=sys.stderr)
            time.sleep(15 * attempt)
        except Exception as error:
            if attempt == 5:
                raise
            print(f"hdbet-weights: {url} attempt {attempt}: {error!r}", file=sys.stderr)
            time.sleep(15 * attempt)
    raise AssertionError


def from_mirror() -> bool:
    """The files from our mirror archive, from the first release that serves it."""
    for url in MIRRORS:
        try:
            archive = get(url, {})
        except Exception as error:
            print(f"hdbet-weights: {url}: {error!r}", file=sys.stderr)
            continue
        if hashlib.sha256(archive).hexdigest() == MIRROR_SHA256:
            break
        print(f"hdbet-weights: {url}: archive SHA-256 differs", file=sys.stderr)
    else:
        return False
    shutil.rmtree(target, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        for name in EXPECTED:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(zipped.read(name))
    return verified()


if __name__ == "__main__":
    if from_zenodo():
        print("hdbet-weights: from Zenodo, SHA-256 verified")
    elif from_mirror():
        print("hdbet-weights: from our mirror, SHA-256 verified")
    else:
        sys.exit("hdbet-weights: no verified copy of HD-BET's weights")
