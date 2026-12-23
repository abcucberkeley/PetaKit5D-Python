"""What a repeated call may take over from an earlier one: the work of the same settings only.

A large file is made in blocks: the tasks write into a temporary result and leave a flag each,
``zarr_flag/<name>_<id>/blocks_<i>_<j>.mat``, and a call that is started again goes on with the
blocks that have none. The flags hold batch numbers only, which are other regions, or other voxels,
with another batch size, PSF or crop. So the id is not the ``uuid`` alone, as in MATLAB, but
``<uuid>_<8 hex>``, where the 8 hex digits are a digest of everything that decides the result:

- the values of the function's parameters, but for those that only say how the work is run
  (``RESOURCES``: CPUs, jobs, logs, the cluster's files, and what a function names beside them): a
  parameter counts unless it is named there, so a new option can't be forgotten;
- the input: its path, size, class and the time its metadata were written, so that another input
  put under the same path counts as another (not its voxels: they would have to be read);
- the contents of small files it depends on (the PSF, masks), and values it computed from others;
- the package's version.

A call with other settings then works beside the earlier one instead of in its place. Nothing of
the earlier one is removed: its block jobs can still be queued or running, and would write their
blocks and flags into whatever has the folder's name. ``Resumable.start`` says in one line that
such work is there. ``settings.json`` in the flag folder holds what the digest was made of.

A retry of a call (a coordinating job that Slurm runs again) has the same settings, so it finds the
same id and goes on. Two processes of the same id at once share the temporary result: it is made
under a private name and renamed, so that only one of them makes it and neither empties the
other's (``createzarr`` removes a folder that exists).

A temporary result that is not there means that no flag is valid (the result was published and
removed since, say), so the flags are removed before a new one is put in place.

``whole_temporary`` is for results written in one piece, which leave no flags. Each writer has a
name of its own: an array that an earlier call left under a shared name can have another size,
chunks or class, and another process of the call (a job that Slurm started again) may still write
into it or publish it. A write that fails, or that the end of its job stops (SIGTERM, which the job
entry point makes an exception), removes its own array (``own_write``). What a killed writer leaves
is not removed, as nothing shows for certain that its process has ended; its name doesn't end with
``.zarr``, so the next step doesn't take it for data.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import secrets
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

__all__ = ["RESOURCES", "SETTINGS_NAME", "Resumable", "own_write", "same_array", "whole_temporary"]

SETTINGS_NAME = "settings.json"
# the parameters that say how the work is run, not what comes out of it
RESOURCES = frozenset(
    {
        "config_file",
        "cpus_per_task",
        "debug",
        "gpu_config_file",
        "job_log_dir",
        "master_compute",
        "mcc_mode",
        "parse_cluster",
        "parse_parfor",
        "uuid",
    }
)
_ID = re.compile(r"_[0-9a-f]{8}\Z")


class ResumeError(RuntimeError):
    def __init__(self, message: str, identifier: str):
        super().__init__(message)
        self.identifier = identifier


class Resumable:
    """The id of a call's temporary result and flags (``id``), of the call's ``uuid``.

    function : the function's name
    values   : its parameters (``dict(locals())`` as its first statement)
    ignore   : parameters that don't change its voxels, beside ``RESOURCES``
    inputs   : (path, size, class) of each input
    files    : paths of small files (or zarr folders) whose contents count; empty ones are left out
    extra    : values the function computed that its parameters and inputs don't determine
    """

    def __init__(
        self,
        uuid: str,
        function: str,
        values: Mapping[str, Any],
        *,
        ignore: Iterable[str] = (),
        inputs: Iterable[tuple[str, Sequence[int], Any]] = (),
        files: Iterable[str] = (),
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        from petakit5d import __version__
        from petakit5d.core.ids import log_uuid

        skip = RESOURCES.union(ignore)
        self.uuid = str(uuid)
        self.settings = {
            "function": function,
            "version": __version__,
            "parameters": {k: _plain(v) for k, v in values.items() if k not in skip},
            "inputs": [
                [_absolute(p), [int(n) for n in size], str(dtype), _written(p)]
                for p, size, dtype in inputs
            ],
            "files": [[_absolute(f), _contents(f)] for f in files if f],
            "computed": {k: _plain(v) for k, v in (extra or {}).items()},
        }
        text = json.dumps(self.settings, sort_keys=True)
        self.digest = hashlib.sha256(text.encode()).hexdigest()[:8]
        self.id = f"{self.uuid}_{self.digest}"
        log_uuid(self.id)

    def start(self, tmp_path: str, flag_path: str, create: Callable[[str], Any]) -> bool:
        """The temporary result ``tmp_path``, made by ``create(path)`` unless it is there; True if
        this call made it. ``flag_path``: the folder of its flags ('' if it has none)."""
        from petakit5d.jobs.publish import remove_path, rename_no_replace
        from petakit5d.jobs.writers import refresh_listing

        if flag_path:
            os.makedirs(flag_path, exist_ok=True)
            self.record(flag_path)
        tmp_path = tmp_path.rstrip("/")
        if os.path.isdir(tmp_path):
            return False
        private = f"{tmp_path}_{secrets.token_hex(4)}"
        try:
            create(private)
            # (looked at again: the change of the folder made a network file system's client list
            # it afresh)
            made = not os.path.isdir(tmp_path)
            if made:
                # the flags first: a call that ends between the two leaves no flag without its block
                if flag_path:
                    refresh_listing(flag_path)
                    _remove_flags(flag_path)
                made = rename_no_replace(private, tmp_path)
        except BaseException:
            remove_path(private)
            raise
        if not made:
            remove_path(private)
        elif flag_path:
            self._say_others(flag_path)
        return made

    def refuse_missing(self, inputs: Sequence[str], flags: Sequence[str], result: str) -> None:
        """Before the result is published: the job framework counts a task whose input is gone as
        done (MATLAB's rule), which would publish its blocks empty. An error if a flag is missing
        for that (also if the input is there again); not if another writer's result is there (it is
        kept, and its flags removed)."""
        from petakit5d.jobs.files import batch_file_exist, slash_path
        from petakit5d.jobs.framework import inputs_given_up

        gone = [
            i
            for i, p in enumerate(inputs)
            if slash_path(p) in inputs_given_up or not os.path.exists(p)
        ]
        if not gone or batch_file_exist([result])[0]:
            return
        have = batch_file_exist([flags[i] for i in gone])
        n = sum(not h for h in have)
        if n:
            raise ResumeError(
                f"The input {inputs[gone[0]]} was removed before {n} of the {len(flags)} block "
                f"tasks of {result} ran. Nothing is published.",
                "petakit5d:jobs:inputRemoved",
            )

    def record(self, flag_path: str) -> None:
        """``settings.json`` in the flag folder"""
        fn = os.path.join(flag_path, SETTINGS_NAME)
        if os.path.isfile(fn):
            return
        tmp = f"{fn}_{secrets.token_hex(4)}"
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                json.dump(self.settings, f, indent=1)
            os.replace(tmp, fn)
        except OSError:
            # (for the reader only; the id holds the digest. On Windows another process of the
            # call may have the file open)
            if os.path.exists(tmp):
                os.remove(tmp)

    def _say_others(self, flag_path: str) -> None:
        # one line if calls with this uuid and other settings, or of a version that named its work
        # after the uuid alone, left work beside this one's
        root, mine = os.path.split(flag_path.rstrip("/"))
        old = mine[: -len(self.digest) - 1]
        try:
            names = sorted(e.name for e in os.scandir(root) if e.name.startswith(old))
        except OSError:
            return
        other = [n for n in names if n != mine and (n == old or _ID.fullmatch(n[len(old) :]))]
        if other:
            print(
                f"The unfinished work of an earlier call with the uuid {self.uuid} has other "
                f"settings (or is another version's): it is not used and not removed "
                f"({root}/{other[0]}{', ...' if len(other) > 1 else ''} and its temporary "
                f"result). This result is started anew.",
                flush=True,
            )


def whole_temporary(tmp_path: str) -> str:
    """The temporary name for a zarr array that is written in one piece: ``<tmp_path>_<8 hex>``, new
    in each process and each try, so that nobody else writes into the array or removes it."""
    return f"{tmp_path}_{secrets.token_hex(4)}"


@contextlib.contextmanager
def own_write(tmp_path: str) -> Iterator[None]:
    """Around the write of ``whole_temporary``'s array: an error in it removes the array (only this
    writer has that name), which would stay for ever and take the room that the next try needs.
    '' (for a tiff, whose name the processes of a call share): nothing is removed."""
    try:
        yield
    except BaseException:
        from petakit5d.jobs.publish import remove_path

        if tmp_path:
            remove_path(tmp_path)
        raise


def same_array(data: Any, tmp_path: str) -> Callable[[str], bool]:
    """For ``publish.replace_result``: whether a result holds ``data``, which was just written to
    ``tmp_path``, with its class and chunks. Read in slabs of whole chunks, to save memory."""

    def same(path: str) -> bool:
        import numpy as np

        from petakit5d.io import get_zarr_info, read_zarr

        try:
            info = get_zarr_info(path)
            if info != get_zarr_info(tmp_path):
                return False
            if data.ndim != 3:
                return np.array_equal(read_zarr(path), data)
            (nz, ny, nx), step = data.shape, max(1, int(info.block_size[0]))
            return all(
                np.array_equal(
                    read_zarr(path, input_bbox=(z, 0, 0, min(z + step, nz), ny, nx)).reshape(-1),
                    data[z : z + step].reshape(-1),
                )
                for z in range(0, nz, step)
            )
        except Exception:  # noqa: BLE001 (not an array that can be read: replaced)
            return False

    return same


def _remove_flags(flag_path: str) -> None:
    # every flag, also in subfolders (the stitch's tasks_<i>_<j>); the folders stay, for the tasks
    # of another process of this call
    for folder, _, names in os.walk(flag_path):
        for name in names:
            if name.endswith(".mat"):
                try:
                    os.remove(os.path.join(folder, name))
                except FileNotFoundError:
                    pass


def _absolute(path: str | os.PathLike[str]) -> str:
    from petakit5d.jobs.writers import normalize_result_path

    return normalize_result_path(os.path.abspath(os.fspath(path)))


def _written(path: str | os.PathLike[str]) -> int:
    """when an input was made (ns): the time of its zarr or N5 metadata, or of the file"""
    for name in (".zarray", "zarr.json", "attributes.json", ""):
        try:
            return os.stat(os.path.join(os.fspath(path), name) if name else path).st_mtime_ns
        except OSError:
            pass
    return 0


def _contents(path: str | os.PathLike[str]) -> str:
    """a digest of a file, or of the files of a folder"""
    path = os.fspath(path)
    h = hashlib.sha256()
    if os.path.isdir(path):
        for folder, folders, names in os.walk(path):
            folders.sort()
            for name in sorted(names):
                fn = os.path.join(folder, name)
                h.update(f"{os.path.relpath(fn, path)}\n{_contents(fn)}\n".encode())
        return h.hexdigest()
    try:
        with open(path, "rb") as f:
            while part := f.read(1 << 20):
                h.update(part)
    except OSError:
        return ""  # (the function that reads it says so)
    return h.hexdigest()


def _plain(v: Any) -> Any:
    """a value for JSON, the same for equal values (2 and 2.0, a tuple and an array); what can't be
    described gets a text of its own each time, so that nothing is taken over"""
    import numpy as np

    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, os.PathLike):
        v = os.fspath(v)
    if isinstance(v, str):
        # (from Python 3.13 on, '/d' is no absolute path on Windows)
        if not (v.startswith("/") or os.path.isabs(v)):
            return v
        # (a path with '//' or '/' at its end is the same path)
        from petakit5d.jobs.writers import normalize_result_path

        return normalize_result_path(v)
    if isinstance(v, np.ndarray):
        if v.dtype == object or v.size <= 1000:
            return _plain(v.tolist())
        a = np.ascontiguousarray(v)
        return [str(a.dtype), list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]
    if isinstance(v, np.generic):
        return _plain(v.item())
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if math.isfinite(v) and v == int(v) else repr(v)
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    return f"{type(v).__name__} {secrets.token_hex(16)}"
