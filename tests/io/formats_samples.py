"""The public sample files of the ND2 and CZI tests (test_bioformats.py): Bio-Formats' sample
images from the Open Microscopy Environment's download server, CC BY 4.0. Credit: Aryeh Weiss
(ND2/aryeh), Maxime Woringer (ND2/maxime), Ledesma-Fernandez et al., Image Data Resource idr0011
(the CZI). Each source folder's readme.txt is fetched as README_<folder>.txt with the license
text, COPYING. Not in the repository: 84 MB.

``PETAKIT5D_FORMATS_SAMPLES`` names the folder that holds them, one file per subfolder
(``positions/``, ``timeseries/``, ``scenes/``, ``single/``): the oracle cases hash each
subfolder by its file names and sizes, so nothing else goes in them. Files missing there are
fetched into it, so the folder also serves as a cache: each download goes to ``.partial/`` under
a name of its own and is moved into its subfolder only once its size and SHA-256 are right, so
fills at once and killed fills leave the subfolders as they were. A file with other bytes than
listed fails. To fill a folder by hand: ``python tests/io/formats_samples.py <folder>``.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import warnings
from pathlib import Path

ENV = "PETAKIT5D_FORMATS_SAMPLES"
BASE = "https://downloads.openmicroscopy.org/images/"
PARTIAL = ".partial"

# subfolder -> (path on the server, size, SHA-256)
FILES = {
    "positions": (
        "ND2/aryeh/but3_cont200-1.nd2",
        16137019,
        "7e8dcd14c990aae7fe3d3a59be6b7db3f0e45e648948e47d5765ffe9f69003ce",
    ),
    "timeseries": (
        "ND2/aryeh/b16_14_12.nd2",
        24671709,
        "0ec63250700580fa2777d342aa85c0175259e127580ecc760c39e2fd78f0634b",
    ),
    "scenes": (
        "Zeiss-CZI/idr0011/Plate1-Blue-A_TS-Stinger/Plate1-Blue-A-02-Scene-1-P2-E1-01.czi",
        43560352,
        "494936fa5a8c2e53b73672980986e2c44f3779e9b709ebfd406ffda723336376",
    ),
    "single": (
        "ND2/maxime/BF007.nd2",
        270336,
        "e3f449796ac2ce82d5734a607d8899a3ec5a9a575161a3eded2e22eedc1dce92",
    ),
}
# the notices of the source folders: name in the samples folder -> path on the server
NOTICES = {
    "COPYING": "ND2/aryeh/COPYING",
    "README_aryeh.txt": "ND2/aryeh/readme.txt",
    "README_maxime.txt": "ND2/maxime/readme.txt",
    "README_idr0011.txt": "Zeiss-CZI/idr0011/readme.txt",
}
NOTICE_MAX = 1 << 20  # a notice is a few KB


class SampleError(Exception):
    """a sample file that has other bytes than listed, or a URL the server no longer serves"""


class ShortDownload(OSError):
    """the server ended the body before the listed size (as when offline: retried next run)"""


def _windows_retry(fn, tries: int = 50, wait: float = 0.1):
    """fn(), tried again while Windows refuses a file that another filler is replacing or
    reading (PermissionError), for up to tries * wait seconds; elsewhere fn() once"""
    for i in range(tries):
        try:
            return fn()
        except PermissionError:
            if os.name != "nt" or i == tries - 1:
                raise
            time.sleep(wait)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _download(
    url: str, dst: Path, size: int | None, sha: str | None, partial: Path, timeout: float
) -> None:
    """url to dst through partial/<random name>; with size and sha, dst is written only when
    both are right (ShortDownload for a short body, SampleError for other bytes). OSError when
    offline, SampleError for a URL the server answers with 4xx"""
    partial.mkdir(parents=True, exist_ok=True)
    tmp = partial / f"{dst.name}_{uuid.uuid4().hex}"
    limit = (size if size is not None else NOTICE_MAX) + 1
    try:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                n = 0
                while n < limit and (b := r.read(min(1 << 22, limit - n))):
                    f.write(b)
                    n += len(b)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise SampleError(f"{url}: HTTP {e.code} (has the file moved?)") from e
            raise
        except http.client.HTTPException as e:  # IncompleteRead and the like: cut short
            raise ShortDownload(f"{url}: {type(e).__name__}: {e}") from e
        got = tmp.stat().st_size
        if size is not None and got < size:
            raise ShortDownload(f"{url}: the server sent {got} of {size} bytes")
        if (size is not None and got != size) or (sha is not None and _sha256(tmp) != sha):
            raise SampleError(f"{url}: other bytes than listed (SHA-256 {sha})")
        if size is None and got >= limit:
            raise SampleError(f"{url}: more than {NOTICE_MAX} bytes for a notice")

        def place() -> None:
            try:
                os.replace(tmp, dst)
            except PermissionError:
                # Windows refuses to replace a file another filler placed first while a reader has
                # it open (a check of its SHA-256); that file is the same one if it is right
                if not dst.is_file() or (
                    size is not None
                    and (dst.stat().st_size != size or (sha is not None and _sha256(dst) != sha))
                ):
                    raise

        _windows_retry(place)
    finally:
        tmp.unlink(missing_ok=True)


def path(sub: str) -> Path:
    return Path(os.environ[ENV]) / sub / FILES[sub][0].rsplit("/", 1)[1]


def ensure(folder: str | os.PathLike, timeout: float = 120.0) -> list[str]:
    """fetch the files missing in folder and check every file's size and SHA-256, then fetch the
    missing notices (a failure there only warns); returns what was fetched. OSError: a fetch of
    a sample failed (offline, or cut short); SampleError: a file differs, or its URL is gone"""
    folder = Path(folder)
    partial = folder / PARTIAL
    fetched = []
    for sub, (rel, size, sha) in FILES.items():
        p = folder / sub / rel.rsplit("/", 1)[1]
        if not p.is_file():
            p.parent.mkdir(parents=True, exist_ok=True)
            _download(BASE + rel, p, size, sha, partial, timeout)
            fetched.append(f"{sub}/{p.name}")
        elif p.stat().st_size != size or _windows_retry(lambda q=p: _sha256(q)) != sha:
            raise SampleError(f"{p}: other bytes than {BASE + rel} (SHA-256 {sha}); delete it")
        others = sorted(set(os.listdir(p.parent)) - {p.name})
        if others:
            raise SampleError(f"{p.parent} holds other files too: {others}")
    for name, rel in NOTICES.items():
        if not (folder / name).is_file():
            try:
                _download(BASE + rel, folder / name, None, None, partial, timeout)
                fetched.append(name)
            except (OSError, SampleError) as e:
                warnings.warn(f"the notice {name} could not be fetched: {e}", stacklevel=2)
    return fetched


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: python {sys.argv[0]} <folder>")
    got = ensure(sys.argv[1])
    print(f"fetched {len(got)} files" + (f": {', '.join(got)}" if got else ""))
