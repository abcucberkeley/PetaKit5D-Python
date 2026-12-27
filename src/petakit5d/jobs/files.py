"""File checks of the job framework: batch_file_exist, wait_for_files, and the
times of markers and of files that another machine writes.

batch_file_exist gives the result of MATLAB's ``exist(path, 'file') > 0`` (files and folders;
trailing separators don't matter) for many paths at once. On Linux each parent folder is
opened (or, for more than 100 paths in it, listed) before its paths are checked by name: on
NFS a check by name can miss a file another node made for the attribute cache time (30 to
60 s), while a file in a folder opened just before is seen at once. Elsewhere the paths are
checked one by one, as in MATLAB.

Differences from MATLAB that come from the language: a relative path is relative to the
current folder (MATLAB also finds names on its path), and ``~`` is the home folder as for
MATLAB's exist.
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from stat import S_ISREG
from typing import Any

# more paths than this in a folder: list it instead of checking each path (MATLAB's value)
MAX_NAME_CHECK_NUM = 100

_IS_LINUX = sys.platform.startswith("linux")
_SEPS = "/\\" if os.name == "nt" else "/"


# The jobs modules take core.paths' helpers from here, imported at the call: importing
# petakit5d.core takes the process's CPU affinity (core.threads), which a pool worker sets
# after it starts, so the jobs modules don't import it when they are imported.
def join_path(*parts: str | os.PathLike) -> str:
    """``core.paths.join_path``: ``os.path.join`` with '/' (F10)"""
    from petakit5d.core.paths import join_path as join

    return join(*parts)


def slash_path(path: str | os.PathLike) -> str:
    """``core.paths.slash_path``: '/' for '\\' on Windows, the path as text elsewhere (F10)"""
    from petakit5d.core.paths import slash_path as slash

    return slash(path)


# wait_for_files' clock and pause (tests replace them)
_pause = time.sleep
_clock = time.monotonic

# seconds for which a file has to stay away, with nothing left that makes it, before those that wait
# for it are given up: shared storage can show a file some time after it was made, and fail to look
# at one for a moment (the deconvolution's masks, the stitching's information files, the pipeline's
# tiles). An input file counts as gone after the same time.
LATE_FILE_TIME = 120.0
# the most that the time between two looks counts for it: a round that makes files itself can take
# hours, and two failed looks that far apart don't say that the file was away between them
LOOK_GAP = 60.0
# a file that a streaming run holds back, since something keeps changing it, is named once after
# this many times the minutes it must stay the same, and at least this many minutes, in which it
# didn't grow
HELD_TIMES = 10
HELD_MINUTES = 10.0
# a file that still grows is being written, as a large stack is for longer than that; one that
# grows for ever (something appends to it) is named after this many times as long
GROWING_TIMES = 10


def overdue(since: dict[Any, tuple[float, float]], key: Any) -> bool:
    """whether ``key`` was looked for in vain for LATE_FILE_TIME, by the calls for it: ``since``
    keeps the time so far and that of the last call (the caller removes the key when the file is
    seen or can come again)"""
    now = _clock()
    away, last = since.get(key, (0.0, now))
    away += min(now - last, LOOK_GAP)
    since[key] = (away, now)
    return away >= LATE_FILE_TIME


def name_some(names: Sequence[str], most: int = 20) -> str:
    """the first names of a list, for a message"""
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more


def fileparts(path: str) -> tuple[str, str, str]:
    """MATLAB's fileparts: (folder, name, extension). The folder of ``'/a'`` is ``'/'``; the
    extension starts at the last dot of the name (``'.hidden'`` is all extension)."""
    i = max(path.rfind(s) for s in _SEPS)
    if i < 0:
        folder, rest = "", path
        if os.name == "nt" and len(path) >= 2 and path[1] == ":":
            folder, rest = path[:2], path[2:]
    else:
        folder, rest = path[:i], path[i + 1 :]
        if i == 0 or (os.name == "nt" and i == 2 and path[1] == ":"):
            folder = path[: i + 1]
    j = rest.rfind(".")
    if j < 0:
        return folder, rest, ""
    return folder, rest[:j], rest[j:]


def exist(path: str) -> bool:
    """``exist(path, 'file') > 0`` of MATLAB for one path: a file or a folder (symbolic links
    followed), trailing separators ignored, ``~`` expanded."""
    if not path:
        return False
    if path.startswith("~"):
        path = os.path.expanduser(path)
    stripped = path.rstrip(_SEPS)
    return os.path.exists(stripped or path[0])


# an opened file has the server's time (on Windows an open file could not be removed by the
# process that made it: there stat's time)
_OPEN_FOR_TIME = os.name != "nt"


def opened_stat(path: str | os.PathLike) -> os.stat_result:
    """``os.stat`` of a file or folder as the file server has it. On NFS ``os.stat`` can give the
    time and size before another machine's write for the attribute cache time (up to about a
    minute); opening the file asks the server. FileNotFoundError when it is gone; what can't be
    opened for another reason has stat's values."""
    if _OPEN_FOR_TIME:
        try:
            fd = os.open(path, os.O_RDONLY)
        except FileNotFoundError:
            raise
        except OSError:
            pass
        else:
            try:
                return os.fstat(fd)
            finally:
                os.close(fd)
    return os.stat(path)


def change_time_ns(path: str | os.PathLike, follow: bool = True) -> int:
    """When a file or folder was last changed (ns), by the clock of its storage: ``st_ctime``, or
    on Windows, where that is the time it was made, NTFS's change time. A copy that sets the
    modification time back changes it. ``follow`` False: of a link itself. The modification time
    on a Windows file system without change times"""
    if os.name == "nt":
        ticks = _windows_change_time(os.fspath(path), follow)
        if ticks:
            return ticks
        return os.stat(path, follow_symlinks=follow).st_mtime_ns
    return os.stat(path, follow_symlinks=follow).st_ctime_ns


def _windows_change_time(path: str, follow: bool) -> int:
    # FILE_BASIC_INFO's ChangeTime in ns since 1970; 0 if there is none or it can't be read. The
    # handle reads attributes only and shares everything: it is in no other process's way
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        wintypes.DWORD, wintypes.HANDLE,
    ]  # fmt: skip
    k.CreateFileW.restype = wintypes.HANDLE
    k.GetFileInformationByHandleEx.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
    ]  # fmt: skip
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    # (FILE_READ_ATTRIBUTES; share read, write, delete; OPEN_EXISTING; FILE_FLAG_BACKUP_SEMANTICS,
    # for folders, and FILE_FLAG_OPEN_REPARSE_POINT)
    flags = 0x02000000 | (0 if follow else 0x00200000)
    handle = k.CreateFileW(path, 0x80, 7, None, 3, flags, None)
    if handle is None or handle == wintypes.HANDLE(-1).value:
        return 0
    try:
        # (creation, last access, last write, change: 100 ns since 1601; then the attributes)
        info = (ctypes.c_int64 * 5)()
        if not k.GetFileInformationByHandleEx(handle, 0, info, ctypes.sizeof(info)):
            return 0
        return (info[3] - 116444736000000000) * 100 if info[3] > 0 else 0
    finally:
        k.CloseHandle(handle)


def marker_time(path: str | os.PathLike) -> int:
    """The modification time (ns) of a marker or lock file as the file server has it
    (``opened_stat``)"""
    return opened_stat(path).st_mtime_ns


def marker_age_minutes(path: str | os.PathLike, limit: float = -math.inf) -> float:
    """The age of a marker or lock file in minutes, to decide whether another process still
    works (``marker_time``; OSError when it is gone). The file is opened only when stat's age
    is ``limit`` or more: a time that stat still has is an earlier one, so a marker that is
    young by it is young, and a wait for another process costs no open a look."""
    now = time.time()
    age = (now - os.stat(path).st_mtime) / 60
    if age < limit:
        return age
    return (now - marker_time(path) / 1e9) / 60


class Looks:
    """What the looks of one run for files that another machine writes have found: ``taken``, the
    files taken (not opened again), ``times``, the file server's times and sizes of the files
    opened, and since when each file is as it is (``age``). ``begin`` starts each look of a run,
    and ``warn_held`` names, once, the files that something keeps changing"""

    def __init__(self) -> None:
        self.taken: set[str] = set()
        self.times: dict[str, tuple[float, float]] = {}
        self._before = self._start = -math.inf
        # by path, then time and size: since when, and the change time if that time can't be right
        self._since: dict[str, dict[tuple[float, float], tuple[float, int | None]]] = {}
        # by path, of the files not taken: the first look that saw it, its last state, how often it
        # had changed since the look before, what changed last, and the last look that saw it larger
        # than ever before (at the start the first one), with that size, and how often it had grown
        self._held: dict[str, tuple[float, tuple, int, list[str], float, float, int]] = {}
        self._held_said: set[str] = set()
        # the killed calls' temporary files named (pipeline.filenames.without_temporaries)
        self.temporaries: set[str] = set()

    def begin(self) -> None:
        self._before, self._start = self._start, time.time()

    def age(self, path: str, mtime: float, size: float, now: float) -> float:
        """The minutes since a file was changed, by its time; from the first look that saw it as it
        is where that time can't be right: one ahead of this machine's clock, or, of a file that is
        new or other than at the look before, one older than that look (the file server's clock is
        behind, or a copy gave the file its old time). Such a file is as it was only if its change
        time is, too: a write can leave its size, and the time be set back again"""
        if math.isnan(mtime):
            return math.nan
        states = self._since.setdefault(path, {})
        since, changed = states.get((mtime, size), (None, None))
        if since is None and self._before <= mtime <= now:
            since, _ = states[mtime, size] = mtime, None
        elif since is None or (changed is not None and path not in self.taken):
            try:
                new = change_time_ns(path)
            except OSError:
                return math.nan
            if since is None or new != changed:
                since, _ = states[mtime, size] = now, new
        return (now - since) / 60

    def let_go(self, path: str) -> None:
        """a file is not held back any more: ``warn_held`` counts anew if it is again"""
        self._held.pop(path, None)

    def warn_held(
        self,
        paths: Sequence[str],
        stats: Sequence[tuple[float, float]],
        minutes: float,
        now: float,
        until: str | None = None,
        growing_too: bool = False,
    ) -> None:
        """At the end of a look: a warning that names each file that has been held back for
        HELD_TIMES x ``minutes`` (at least HELD_MINUTES), as it keeps changing: once per file and
        run, those of a look together. The time counts from the last look that saw the file larger
        than ever before (``_amount``): one that still grows is being written, as a large stack is
        for longer than that, and is named after GROWING_TIMES x that time from the first look
        (``growing_too``: it counts from the first look, for files that are written at once). It
        changes nothing: the file is taken once it has stayed the same for
        ``minutes`` (or as the text ``until`` says)"""
        long: dict[tuple[str, ...], list[tuple[str, float]]] = {}  # (by what keeps changing)
        for p, (mtime, size) in zip(paths, stats, strict=True):
            if p in self._held_said:
                continue
            since, changed = self._since.get(p, {}).get((mtime, size), (math.nan, None))
            if p in self.taken or math.isnan(since):
                self._held.pop(p, None)
                continue
            state = (mtime, size, changed)
            if p in self._held:
                first, before, n, what, grew, most, grown = self._held[p]
            else:
                first, before, n, what, grew, most = now, state, 0, [], now, _amount(p, size)
                grown = 0
            if state != before:
                n += 1
                pairs = (("its size", size, before[1]), ("its time", mtime, before[0]))
                what = [name for name, a, b in pairs if a != b] or ["its change time"]
                if not growing_too and (amount := _amount(p, size)) > most:
                    n, grew, most, grown = 0, now, amount, grown + 1
            self._held[p] = first, state, n, what, grew, most, grown
            held = (now - first) / 60
            long_held = max(HELD_TIMES * minutes, HELD_MINUTES)
            # (two changes at least: one can be the end of a write between two looks far apart)
            if (n < 2 or (now - grew) / 60 < long_held) and (
                grown < 2 or held < GROWING_TIMES * long_held
            ):
                continue
            if (now - since) / 60 >= minutes:
                continue
            self._held_said.add(p)
            long.setdefault(tuple(what), []).append((p, held))
        for changing, files in long.items():
            _warn_held([p for p, _ in files], min(h for _, h in files), minutes, changing, until)


def _amount(path: str, size: float) -> float:
    """how much of a file or zarr folder is there, to see it grow: its size, or a folder's number of
    entries (``_time_and_size`` gives no size of a folder)"""
    if size > 0:
        return size
    try:
        return float(len(os.listdir(path)))
    except OSError:  # (an empty file, or gone)
        return 0.0


def _warn_held(
    paths: list[str], held: float, minutes: float, what: Sequence[str], until: str | None
) -> None:
    import warnings

    keeps = f"{what[0]} keeps" if len(what) == 1 else f"{' and '.join(what)} keep"
    has = "has" if len(paths) == 1 else f"({len(paths)} files) have"
    until = until or f"a file is taken once it has stayed the same for {minutes:g} minutes"
    w = UserWarning(
        f"{name_some(paths)} {has} been held back for {held:.0f} minutes, since {keeps} changing: "
        f"{until}, and the run does not end before. If nothing writes it any more, stop the "
        "program that changes it."
    )
    w.identifier = "petakit5d:jobs:fileHeldBack"  # type: ignore[attr-defined]
    warnings.warn(w, stacklevel=4)


def _time_and_size(st: os.stat_result) -> tuple[float, float]:
    return st.st_mtime, float(st.st_size) if S_ISREG(st.st_mode) else 0.0


def take_finished(
    paths: Sequence[str],
    stats: list[tuple[float, float]],
    choose: Callable[[], Sequence[int]],
    looks: Looks,
) -> list[int]:
    """The files to take while another machine still writes files into the folder: ``choose()``
    gives the indices of the files that are finished by ``stats``, their ``os.stat`` times (s)
    and sizes. Each one, unless it was taken at an earlier look, is opened once, its entry of
    ``stats`` replaced by the file server's values, and the choice made again with them, until
    every chosen file was opened: one that ``os.stat`` only shows as old is left for a later
    look. A file that is gone gets the time NaN."""
    opened: set[int] = set()
    while True:
        chosen = list(choose())
        ask = [i for i in chosen if i not in opened and paths[i] not in looks.taken]
        if not ask:
            looks.taken.update(paths[i] for i in chosen)
            return chosen
        opened.update(ask)
        for i in ask:
            try:
                st = opened_stat(paths[i])
            except OSError:
                stats[i] = (math.nan, 0.0)
            else:
                stats[i] = looks.times[paths[i]] = _time_and_size(st)


def finished_files(paths: Sequence[str], minutes: float, looks: Looks) -> tuple[list[str], bool]:
    """The files not changed in the last ``minutes`` minutes, by the file server's times
    (``take_finished``), and whether others are there that are only too young"""
    now = time.time()
    stats = []
    for p in paths:
        try:
            stats.append(_time_and_size(os.stat(p)))
        except OSError:
            stats.append((math.nan, 0.0))

    def old_enough() -> list[int]:
        return [i for i, p in enumerate(paths) if looks.age(p, *stats[i], now) >= minutes]

    chosen = take_finished(paths, stats, old_enough, looks)
    looks.warn_held(paths, stats, minutes, now)
    there = sum(t == t for t, _ in stats)
    return [paths[i] for i in chosen], len(chosen) < there


def batch_file_exist(
    file_fullpaths: Sequence[str] | Sequence[Sequence[str]],
    out_fullpath: str | None = None,
    use_parpool: bool = False,
    use_java: bool = True,
) -> list[bool]:
    """Whether each path exists as a file or folder (MATLAB's ``exist(..., 'file') > 0``).

    file_fullpaths : paths; for several tasks with several inputs each (lists), the first
                     path of each is checked, as in MATLAB.
    out_fullpath   : a .mat file the result is saved to (``file_exist_mat`` and
                     ``fileFullpaths``). MATLAB's known issue is kept: with more than one
                     path, the call fails if that file exists already; with one path the
                     check is made and an existing file is left as it is.
    use_parpool, use_java : accepted for MATLAB's signature; they change how MATLAB checks,
                     not the result.
    """
    del use_parpool, use_java
    paths = list(file_fullpaths)
    if not paths:
        return []
    if len(paths) == 1:
        if not isinstance(paths[0], (str, os.PathLike)):
            # MATLAB's unique() fails on a cell in a cell here
            raise TypeError("batch_file_exist: one entry must be a path, not a list of paths")
        paths = [os.fspath(paths[0])]
        flags = _folder_file_exist(paths) if _IS_LINUX else [exist(paths[0])]
        # saved for one path too (the last batch of a cluster check can have one path), but
        # never over an existing result file
        if out_fullpath and not exist(out_fullpath):
            _save_exist_mat(out_fullpath, flags, paths)
        return flags

    if out_fullpath and exist(out_fullpath):
        # KNOWN ISSUE of MATLAB (BatchFileExistTest/existingOutputFileReturnsCachedResult):
        # it returns before it assigns its output, so the call errors
        raise RuntimeError(
            f'Output argument "file_exist_mat" (and possibly others) not assigned: the '
            f"result file {out_fullpath} exists already"
        )

    if not isinstance(paths[0], (str, os.PathLike)):
        paths = [p[0] for p in paths]
    paths = [os.fspath(p) for p in paths]

    flags = _folder_file_exist(paths) if _IS_LINUX else [exist(p) for p in paths]

    if out_fullpath:
        _save_exist_mat(out_fullpath, flags, list(file_fullpaths))
    return flags


def _folder_file_exist(paths: list[str]) -> list[bool]:
    # each unique path once. Absolute paths are grouped by folder: a folder with few paths
    # is opened and the paths checked by name; a larger one is listed and the paths whose
    # names the listing has (ignoring case, for case-insensitive file systems) are checked
    # by name (a listing also shows broken symlinks), as are names a listing may spell
    # differently (non-ASCII, short names with ~). Other paths (relative, ~, '/', '.',
    # '..') are checked one by one.
    uniq = sorted(set(paths))
    found = dict.fromkeys(uniq, False)
    by_folder: dict[str, list[tuple[str, str, str]]] = {}
    for p in uniq:
        full = re.sub("/+$", "", p)
        folder, name, ext = fileparts(full)
        fn = name + ext
        if full.startswith("/") and fn not in ("", ".", ".."):
            by_folder.setdefault(folder, []).append((p, full, fn))
        else:
            found[p] = exist(p)

    for folder, items in by_folder.items():
        if not os.path.isdir(folder):
            _open_parent_folders(folder)
            if not os.path.isdir(folder):
                continue
        if len(items) <= MAX_NAME_CHECK_NUM:
            _open_folder(folder)
        else:
            listed = _list_folder(folder)
            if listed is not None:
                lower = {x.lower() for x in listed}
                items = [it for it in items if it[2].lower() in lower or _odd_name(it[2])]
        for p, full, _ in items:
            found[p] = os.path.exists(full)
    return [found[p] for p in paths]


def _odd_name(name: str) -> bool:
    return "~" in name or any(ord(c) > 127 for c in name)


def _open_folder(folder: str) -> None:
    # opening a folder revalidates its cached attributes on NFS, so a check by name right
    # after it sees the files other nodes made in it
    try:
        with os.scandir(folder):
            pass
    except OSError:
        pass


def _open_parent_folders(folder: str) -> None:
    # a folder another node made is hidden to a check by name until its parent is
    # revalidated: open the parents, from the first one that exists
    parent = fileparts(folder)[0]
    if not parent or parent == folder:
        return
    if not os.path.isdir(parent):
        _open_parent_folders(parent)
    _open_folder(parent)


def _list_folder(folder: str) -> list[str] | None:
    # names in a folder, None if it can't be listed (e.g. no read permission)
    try:
        return os.listdir(folder)
    except OSError:
        return None


def _save_exist_mat(out_fullpath: str, flags: list[bool], paths: list) -> None:
    # as MATLAB: -v7.3 to <out without its 4-character extension>_uuid_<uuid>.mat, then a
    # rename
    import uuid

    from petakit5d.io import matfile  # F07

    tmp = f"{out_fullpath[:-4]}_uuid_{uuid.uuid4()}.mat"
    matfile.write_mat(tmp, {"file_exist_mat": flags, "fileFullpaths": paths}, version="7.3")
    os.replace(tmp, out_fullpath)


def wait_for_files(file_groups: Sequence[Sequence[str]] | None, wait_time: float) -> bool:
    """Waits ``wait_time`` seconds, or until all files of one of the groups exist (then
    returns True).

    file_groups : groups, each a list of paths of files or folders; a path whose name has
                  ``*`` is a pattern (as for MATLAB's dir). Empty groups are left out;
                  without groups it is one pause of wait_time.

    It looks for the files it hasn't found yet after each second of the wait, and less often
    when a look takes longer than a tenth of a second, so that looking takes at most a tenth
    of the wait; there is no look at the end (the caller's next round looks then).
    """
    groups = [[g] if isinstance(g, str) else list(g) for g in (file_groups or [])]
    groups = [g for g in groups if g]
    if not groups:
        _pause(wait_time)
        return False

    paths = sorted({os.fspath(p) for g in groups for p in g})
    index = {p: i for i, p in enumerate(paths)}
    members = [[index[os.fspath(p)] for p in g] for g in groups]
    found = [False] * len(paths)
    parts = [fileparts(p) for p in paths]
    names = [n + e for _, n, e in parts]
    is_pattern = ["*" in n for n in names]

    interval = 1.0
    waited = 0.0
    while wait_time - waited > 1e-6:
        t = min(interval, wait_time - waited)
        _pause(t)
        waited += t
        if wait_time - waited <= 1e-6:
            break

        t0 = _clock()
        # batch_file_exist sees files another node just made; so does a listing
        inds = [i for i in range(len(paths)) if not found[i] and not is_pattern[i]]
        if inds:
            for i, ok in zip(inds, batch_file_exist([paths[i] for i in inds]), strict=True):
                found[i] = ok
        folders: dict[str, list[int]] = {}
        for i in range(len(paths)):
            if not found[i] and is_pattern[i]:
                folders.setdefault(parts[i][0], []).append(i)
        for folder, inds in folders.items():
            listed = _list_folder(folder) or []
            for i in inds:
                found[i] = any(_name_matches(x, names[i]) for x in listed) and bool(
                    _dir_matches(folder, names[i], listed)
                )
        if any(all(found[i] for i in g) for g in members):
            return True
        interval = max(1.0, 10 * (_clock() - t0))
    return False


def _name_matches(name: str, pattern: str) -> bool:
    # names that match pattern (* for any characters; with more than one *, MATLAB's
    # regexptranslate('wildcard') also takes ? for one character)
    parts = pattern.split("*")
    if len(parts) == 2:
        return (
            name.startswith(parts[0])
            and name.endswith(parts[1])
            and len(name) >= len(parts[0]) + len(parts[1])
        )
    rx = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern)
    return re.fullmatch(rx, name, re.DOTALL) is not None


def _dir_matches(folder: str, pattern: str, listed: list[str]) -> list[str]:
    # what MATLAB's dir(<folder>/<pattern>) finds: names matching the * wildcards that exist
    rx = "".join(".*" if c == "*" else re.escape(c) for c in pattern)
    return [
        x for x in listed if re.fullmatch(rx, x, re.DOTALL) and os.path.exists(join_path(folder, x))
    ]
