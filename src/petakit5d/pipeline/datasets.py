"""What the dataset functions of the tools say about a call (the port's; MATLAB's wrappers are
silent about all of it): which files they take and leave out, results that are kept from a call
with other settings, tasks that failed, a disk that is nearly full, and default geometry values.

Every message is one line, once a call, and starts with the function's name. ``identifier`` of the
warnings and errors: ``petakit5d:datasets:<name>``; of the input's format, as the pipeline's
(``filenames.input_is_zarr``): ``petakit5d:pipeline:noInputFiles`` and ``folderWithoutFiles``.

- ``input_format``: ``zarr_file=None`` takes the format that is there; an error where a call has no
  file to work on (parity row TL3);
- ``warn_kept``: the decon's warning of resumed results (DC6) for the other functions (TL2);
- ``warn_failed``: the tasks that failed in all their tries (TL1); ``failed_calls`` tells the
  command line, which then ends with exit status 1;
- ``warn_space``: the free space of the results' disk against their size;
- ``print_defaults``: pixel size, dz and angle that are the defaults.
"""

from __future__ import annotations

import os
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = [
    "DatasetWarning",
    "count_failed",
    "failed_calls",
    "input_format",
    "no_input",
    "print_defaults",
    "read_records",
    "warn_failed",
    "warn_kept",
    "warn_left_out",
    "warn_space",
]


class DatasetWarning(UserWarning):
    """A warning of this module; ``identifier`` is its id."""

    identifier = ""


def _warn(message: str, identifier: str, stacklevel: int) -> None:
    w = DatasetWarning(message)
    w.identifier = identifier
    warnings.warn(w, stacklevel=stacklevel + 1)


def _some(names: Sequence[str], n: int = 3) -> str:
    return ", ".join(names[:n]) + (", ..." if len(names) > n else "")


def _patterns_text(patterns: Sequence[str]) -> str:
    return ", ".join(str(p) for p in patterns) or "none"


def _found(paths: Sequence[str], patterns: Sequence[str], whole_path: bool) -> str:
    """what the folders hold, for the errors: the files by their endings, with an example"""
    from petakit5d.pipeline.filenames import names_matching, names_there, tif_folders_text

    parts = []
    for p in paths:
        try:
            names = sorted(n for n in os.listdir(p) if not n.startswith("."))
        except OSError:
            parts.append(f"{p}: not a folder that can be read")
            continue
        folders = names_there(p)["folders"]
        texts = [tif_folders_text(folders)] if folders else []
        names = [n for n in names if n not in set(folders)]
        kinds = Counter(os.path.splitext(n)[1] for n in names)
        for ext, n in kinds.most_common():
            if ext not in (".tif", ".tiff", ".zarr", ".TIF", ".TIFF"):
                continue
            of = [x for x in names if os.path.splitext(x)[1] == ext]
            match = sum(names_matching(p, of, patterns, whole_path))
            text = f"{n} {ext}, {match} of them with a pattern (such as {of[0]})"
            if ext not in (".tif", ".zarr"):
                text += "; only names that end with .tif are read: rename them"
            texts.append(text)
        parts.append(f"{p}: {'; '.join(texts) if texts else 'no tiff or zarr files'}")
    return " | ".join(parts)


def no_input(
    func: str,
    error: Callable[[str, str], Exception],
    paths: Sequence[str],
    patterns: Sequence[str],
    formats: str = "tiff or zarr",
    hint: str = "",
    *,
    whole_path: bool = True,
) -> Exception:
    """the error of a call that has no file to work on (``whole_path``: names_matching's)"""
    return error(
        f"{func}: nothing to do: no {formats} file has one of the channel patterns "
        f"({_patterns_text(patterns)}).{hint} In the folders: "
        f"{_found(paths, patterns, whole_path)}.",
        "petakit5d:pipeline:noInputFiles",
    )


def input_format(
    func: str,
    error: Callable[[str, str], Exception],
    paths: Sequence[str],
    zarr_file: bool | None,
    patterns: Sequence[str],
    *,
    default_patterns: Sequence[str] | None = None,
    only_zarr: bool = False,
    whole_path: bool = False,
    stacklevel: int = 3,
) -> bool:
    """Whether a call works on the zarr files of its folders: ``zarr_file`` where it is given;
    None: the format that is there, by the rule of ``filenames.input_is_zarr`` (one test holds
    both to it): zarr where only zarr files match the channel patterns, else tiff, with a line for
    zarr and for both. ``only_zarr``: the call can't take tiffs (blocks of large files), so zarr if
    both match.
    ``whole_path``: the rule of the listing that the function uses afterwards
    (``filenames.names_matching``). No file in any folder is the error; a folder without one among
    others, and files that the default patterns leave out, are warnings."""
    from petakit5d.pipeline.filenames import names_matching, names_there

    paths = [os.fspath(p) for p in paths]
    listed = [names_there(p) for p in paths]
    names = {x: [n[x] for n in listed] for x in (".tif", ".zarr")}
    hits = {
        x: [names_matching(p, n, patterns, whole_path) for p, n in zip(paths, ns, strict=True)]
        for x, ns in names.items()
    }
    there = {x: any(any(h) for h in hs) for x, hs in hits.items()}
    if not (any(there.values()) if zarr_file is None else there[".zarr" if zarr_file else ".tif"]):
        hint = ""
        if any(there.values()):
            kind = "tiff" if zarr_file else "zarr"
            hint = (
                f" zarr_file={bool(zarr_file)} was given, but the {kind} files match: leave "
                f"zarr_file out or pass {not zarr_file}."
            )
        what = "tiff or zarr" if zarr_file is None else "zarr" if zarr_file else "tiff"
        raise no_input(func, error, paths, patterns, what, hint, whole_path=whole_path)
    if zarr_file is None:
        zarr_file = there[".zarr"] and (only_zarr or not there[".tif"])
        kind, other = ("zarr", "tiff") if zarr_file else ("tiff", "zarr")
        if all(there.values()):
            print(
                f"{func}: tiff and zarr files match the channel patterns: the {kind} files are "
                f"taken (zarr_file={not zarr_file} takes the {other} files).",
                flush=True,
            )
        elif zarr_file:
            print(f"{func}: no tiff file matches, the zarr files are taken.", flush=True)
    ext = ".zarr" if zarr_file else ".tif"
    empty = [p for p, h in zip(paths, hits[ext], strict=True) if not any(h)]
    if empty:
        _warn(
            f"{func}: no {ext} file with one of the channel patterns ({_patterns_text(patterns)}) "
            f"in {_some(empty)}: nothing is done there.",
            "petakit5d:pipeline:folderWithoutFiles",
            stacklevel + 1,
        )
    left = [
        n
        for ns, h in zip(names[ext], hits[ext], strict=True)
        for n, k in zip(ns, h, strict=True)
        if not k
    ]
    total = sum(len(ns) for ns in names[ext])
    warn_left_out(func, left, total, patterns, default_patterns, stacklevel=stacklevel + 1)
    return bool(zarr_file)


def warn_left_out(
    func: str,
    left: Sequence[str],
    total: int,
    patterns: Sequence[str],
    default_patterns: Sequence[str] | None,
    *,
    stacklevel: int = 3,
) -> None:
    """a warning of the files that the default channel patterns leave out (patterns of the user's
    own are a choice)"""
    if not left or default_patterns is None:
        return
    if tuple(map(str, patterns)) != tuple(default_patterns):
        return
    _warn(
        f"{func}: {len(left)} of {total} files are left out, since their names have none of the "
        f"default channel patterns ({_patterns_text(patterns)}): {_some(left)}. Give "
        "channel_patterns to take them.",
        "petakit5d:datasets:filesLeftOut",
        stacklevel + 1,
    )


# ---------------------------------------------------------------------------------------------
# results of a call with other settings
# ---------------------------------------------------------------------------------------------

# parameters that don't change what is in a result
_NOT_SETTINGS = frozenset(
    "datapaths resultdirname resultdirstr channelpatterns zarrfile savezarr batchsize parsecluster "
    "parseparfor mastercompute joblogdir cpuspertask uuid mccmode configfile debug maxtrialnum "
    "unitwaittime".split()
)


def _record(folder: str) -> dict[str, Any] | None:
    """the parameters that the last call left in a result folder (None: none that can be read)"""
    from petakit5d.decon.dataset import _read_parameters

    if os.path.isfile(f"{folder}/parameters.json"):
        return _read_parameters(folder)
    path = f"{folder}/parameters.mat"
    if not os.path.isfile(path):
        return None
    from petakit5d.io import read_mat

    try:
        pr = read_mat(path, "pr")["pr"]
    except Exception:  # noqa: BLE001 - a file that another program is writing, or not ours
        return None
    return {k: _plain(v) for k, v in pr.items()} if isinstance(pr, Mapping) else None


def _plain(v: Any) -> Any:
    """a value of parameters.mat as JSON has it"""
    if isinstance(v, str) or v is None:
        return v
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, list | tuple):
        v = [_plain(x) for x in v]
        return v[0] if len(v) == 1 else v
    return v if isinstance(v, bool | int | float) else str(v)


def read_records(folders: Sequence[str]) -> list[dict[str, Any] | None]:
    """the last calls' parameters of the result folders (before this call writes its own)"""
    return [_record(f) for f in folders]


def warn_kept(
    func: str,
    folders: Sequence[str],
    before: Sequence[dict[str, Any] | None],
    fd_inds: Sequence[int],
    results: Sequence[str],
    *,
    ignore: Sequence[str] = (),
    stacklevel: int = 3,
) -> None:
    """One warning (``petakit5d:datasets:resumedWithOtherSettings``) where results of this call
    exist already in a folder whose last call (parameters ``before``; this call's are written) had
    other settings: they are kept. ``ignore``: parameters that don't change the results."""
    from petakit5d.decon.dataset import _one_form, _setting_text

    skip = _NOT_SETTINGS | {n.lower() for n in ignore}
    if not any(str(r).endswith(".zarr") for r in results):
        skip = skip | {"blocksize", "shardsize"}
    texts = []
    for d, (folder, old) in enumerate(zip(folders, before, strict=True)):
        new = _record(folder) if old is not None else None
        if old is None or new is None:
            continue
        other = [
            k
            for k in new
            if k.lower() not in skip and k in old and _one_form(k, old[k]) != _one_form(k, new[k])
        ]
        if not other:
            continue
        mine = [r for r, i in zip(results, fd_inds, strict=True) if int(i) == d]
        n = sum(os.path.exists(r) for r in mine)
        if n:
            values = [f"{k} {_setting_text(old[k])} (now {_setting_text(new[k])})" for k in other]
            texts.append(f"{folder} ({n} of {len(mine)} results exist): {', '.join(values)}")
    if texts:
        _warn(
            f"{func}: existing results are kept, and only the missing ones are made with this "
            "call's settings. The last call there had others, so the kept results may differ from "
            f"the new ones: {'; '.join(texts)}. To have one set of results, remove the old ones or "
            "give another result folder.",
            "petakit5d:datasets:resumedWithOtherSettings",
            stacklevel + 1,
        )


# ---------------------------------------------------------------------------------------------
# failed tasks
# ---------------------------------------------------------------------------------------------

_failed = 0


def failed_calls() -> int:
    """how many calls of this process ended without all of their results (``warn_failed``,
    ``jobs.single.warn_not_made``)"""
    return _failed


def count_failed() -> None:
    """for a function that warns of its missing results itself: they count in ``failed_calls``"""
    global _failed
    _failed += 1


def warn_failed(
    func: str,
    inputs: Sequence[Any],
    outputs: Sequence[str],
    done: Sequence[bool] | None,
    *,
    parse_cluster: bool = False,
    data_path: str = "",
    job_log_dir: str | None = None,
    config_file: str = "",
    stacklevel: int = 3,
) -> int:
    """One warning at the end of a call (``petakit5d:datasets:tasksFailed``) if tasks didn't make
    their results in all their tries: how many, which files, and where the job logs are. Returns
    their number."""
    if done is None:
        return 0
    failed = [i for i, ok in enumerate(done) if not ok and not os.path.exists(outputs[i])]
    if not failed:
        return 0
    count_failed()
    names = []
    for i in failed:
        f = inputs[i] if isinstance(inputs[i], str) else next(iter(inputs[i]), "")
        names.append(os.path.basename(os.path.normpath(os.fspath(f))))
    where = "The errors are printed above."
    if parse_cluster:
        from petakit5d.jobs.slurm import job_logs_text

        where = job_logs_text(data_path, job_log_dir, config_file, False)
    _warn(
        f"{func}: {len(failed)} of {len(outputs)} results were not made, their tasks failed in all "
        f"tries: {_some(names, 5)}. {where} The same call again makes only the missing ones.",
        "petakit5d:datasets:tasksFailed",
        stacklevel + 1,
    )
    return len(failed)


# ---------------------------------------------------------------------------------------------
# the disk, the default geometry
# ---------------------------------------------------------------------------------------------


def warn_space(
    func: str, results: Sequence[str], result_bytes: float, *, stacklevel: int = 3
) -> None:
    """One warning (``petakit5d:datasets:diskNearlyFull``) if the results that are still to be made,
    ``result_bytes`` each without compression, take more than the free space of their disk."""
    import shutil

    if not results or not result_bytes > 0:
        return
    folder = os.path.dirname(results[0]) or "."
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return
    if free >= result_bytes * len(results):
        return
    n = sum(not os.path.exists(r) for r in results)
    if free >= result_bytes * n:
        return
    _warn(
        f"{func}: the disk of {folder} has {free / 1e9:.1f} GB free, and the {n} results to make "
        f"take up to {result_bytes * n / 1e9:.1f} GB (their size without compression): they may "
        "not fit.",
        "petakit5d:datasets:diskNearlyFull",
        stacklevel + 1,
    )


def print_defaults(func: str, **values: tuple[Any, Any, str]) -> None:
    """One line with the geometry values, ``name=(value, default, unit)``, that are the defaults:
    nothing in the data confirms them"""
    same = [f"{n} {v:g}{u}" for n, (v, d, u) in values.items() if _equal(v, d)]
    if same:
        print(f"{func} works with the default {', '.join(same)}: give the data's own.", flush=True)


def _equal(a: Any, b: Any) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False
