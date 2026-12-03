"""Channel offsets in x and z between the deskewed frames of a condition's channels (the lab's
``XR_correctXZoffsetData3D`` and ``XZoffsetEstimation3D``, ported from their code).

``xz_offset_estimation_3d(frame_1, frame_2)`` correlates two ``(z, y, x)`` volumes (NaN where
there is no data) over the shifts -7..7 in x and -5..5 in z: for each shift the Pearson
correlation (``matlabcompat.correlation.corr``) of the overlapping voxels that are not NaN in
either volume, taken in MATLAB's order. The offset is the regional maximum of that 15 x 11
matrix (8-connected, the matrix's border left out); of several, the one nearest to the
matrix's middle as MATLAB measures it (``(j - 11/2)^2 + (i - 15/2)^2`` on 1-based indices,
which leans towards negative shifts), the first in MATLAB's order on a tie; none gives
``(0, 0)`` (``pick_offset(c)``: this step on a given matrix). A NaN correlation (constant or
NaN-only overlaps) is MATLAB's ``imregionalmax`` error.

``correct_xz_offset_data(data)`` estimates the offsets of the channels against channel 1 on
three frames (the first, ``round((nF - 1)/2)`` and the last; all of them below three), takes
``fix(median)`` over them, and pads every channel's DS frames (single, written to
``<DS>_tmp_xz_correct/``, which then replaces ``<DS>``) so that the channels line up, the
padding on the side the offsets need; ``<DS>/xz_offset.mat`` (v7.3: ``xzoff_mat``, ``pad_mat``,
``channels``) records it in each channel. MATLAB's behaviour is kept in every detail, its quirks
included:

- only channel 1's ``xz_offset.mat`` decides whether a movie is done (without ``overwrite``);
- the lock ``<DS of channel 1>/xz_offset.tmp`` makes a second run skip the movie; ``*.tmp``
  files under that folder older than ``5 * nF * nCh`` minutes are removed first (MATLAB's
  ``chunk_lock_clean``; MATLAB misses them when the path holds the text ``tmp`` elsewhere).
  The port's differences (parity W21), for every run, with or without ``overwrite``, in this
  order: (0) a finished movie (every channel's flag, no marker, no ``overwrite``) is skipped
  before any lock is made; (1) a live lock (another run's, or a killed run's until it is old):
  the movie is skipped with a warning (``OffsetWarning``, each time) and nothing is changed;
  (2) else the failure marker ``<channel 1's folder>/xz_offset_failed.txt``: ``OffsetError``
  (``petakit5d:detection:xzOffsetFailed``), nothing changed, the message listing the recovery
  (deskew again with overwrite, delete the marker, delete each channel's ``xz_offset.mat``,
  run again); (3) else the flags, as MATLAB. With ``overwrite`` the movie's flags are removed
  (strictly) when the run starts, after the lock and the marker, before the estimate. When the
  padding starts the run checks that the lock is still its own (else
  ``petakit5d:detection:xzOffsetLockLost``, no frame padded), the marker is written (strictly:
  no padding without it), a run that fails removes only the flags it wrote, and the marker is
  removed only after the last flag; an error before the marker is written leaves none. The
  lock is made atomically with an id, its time is refreshed as the run goes (so its age is the
  time since the last progress), a run removes only its own, and channel 1's padding keeps
  the lock in the new folder. MATLAB leaves its lock: its reruns skip silently until the lock
  is old, then estimate again from half-padded frames. As in MATLAB, everything keys on the
  first channel of the run's sorted channels: a run over another channel set does not see the
  marker;
- channels are sorted by name for the estimate (``data`` is returned as given);
- with one chosen frame and three or more channels the median runs along the row (MATLAB's
  ``median`` of a row vector), and the padding step fails as in MATLAB;
- ``overwrite`` estimates again from the frames as they are (padded ones included) and pads again;
- a rewritten frame is named ``<name>.tif`` whatever its extension was.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from petakit5d.core.paths import join_path
from petakit5d.params import Param, register

__all__ = [
    "XZOFF_SHIFTS",
    "ZOFF_SHIFTS",
    "FAILED_MARKER",
    "OffsetError",
    "OffsetWarning",
    "correct_xz_offset_data",
    "pick_offset",
    "xz_correlations",
    "xz_offset_estimation_3d",
]

XZOFF_SHIFTS = tuple(range(-7, 8))
ZOFF_SHIFTS = tuple(range(-5, 6))


class OffsetError(RuntimeError):
    """An error MATLAB raises here; ``identifier`` is its error id (the port's own:
    ``petakit5d:detection:xzOffsetFailed``, a movie whose correction failed partway)."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


class OffsetWarning(UserWarning):
    """The port's warning here: a movie skipped for a lock (``identifier``)."""

    identifier = "petakit5d:detection:xzOffsetLocked"


FAILED_MARKER = "xz_offset_failed.txt"  # (not *.tmp: the lock cleaning removes those)


def _take_lock(lock: str) -> str | None:
    """the lock made by this call (its id written in it), or None when it exists"""
    import uuid

    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
    except FileExistsError:
        return None
    me = uuid.uuid4().hex
    with os.fdopen(fd, "w") as f:
        f.write(me)
    return me


def _owns_lock(lock: str, me: str) -> bool:
    try:
        with open(lock) as f:
            return f.read().strip() == me
    except OSError:
        return False


def _touch_lock(lock: str, me: str) -> None:
    """the lock's time set to now while it is still this run's (its age is then the time since
    the run's last progress)"""
    if _owns_lock(lock, me):
        try:
            os.utime(lock)
        except OSError:
            pass


def _release_lock(lock: str, me: str) -> None:
    """remove the lock only if it is still this call's"""
    try:
        with open(lock) as f:
            if f.read().strip() != me:
                return
        os.remove(lock)
    except OSError:
        pass


def _write_marker(marker: str, what: str, padded: Sequence[str], strict: bool = False) -> None:
    """the failure marker; best effort (an error here never replaces the run's own), but
    ``strict`` for the first write, before any frame is padded"""
    try:
        with open(marker, "w") as f:
            f.write(f"{what}; channels padded: {', '.join(padded) if padded else 'none'}")
    except OSError:
        if strict:
            raise


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _warn_every_time(w: Warning, stacklevel: int = 2) -> None:
    """``warnings.warn`` without Python's once-per-text-and-place rule (the filters apply)"""
    import sys
    import warnings

    f = sys._getframe(stacklevel)
    warnings.warn_explicit(
        w, type(w), f.f_code.co_filename, f.f_lineno, module=f.f_globals.get("__name__"),
        registry=None, module_globals=f.f_globals,
    )  # fmt: skip


def _warn_locked(source: str, lock: str, minutes: float, marker: str) -> None:
    import time

    try:
        age = (time.time() - os.path.getmtime(lock)) / 60
    except OSError:
        age = 0.0
    _warn_every_time(
        OffsetWarning(
            f"xz-offset correction of '{source}' skipped, nothing changed: the lock {lock} "
            f"exists ({age:.0f} minutes old; another run is correcting this movie, or a run was "
            f"killed; it is cleared when it is {minutes:g} minutes old). If no run is correcting "
            "this movie, delete the lock and run again; if a killed run had started padding, the "
            f"next run, once the lock is gone, stops at the marker {marker} and lists the "
            "recovery."
        ),
        stacklevel=4,  # (the caller of correct_xz_offset_data, past the registry's wrapper)
    )


def _failed_error(m: Any, marker: str, flags: Sequence[str]) -> OffsetError:
    """the error of a run that finds the failure marker (it changes nothing)"""
    try:
        with open(marker) as f:
            what = f.read().strip()
    except OSError:
        what = ""
    return OffsetError(
        f"xz-offset correction of '{m.source}' failed or was killed while padding ({what}); "
        "its DS frames may be half padded (the channels padded keep their padding), and "
        "nothing was changed now. To recover: (1) deskew the movie again with overwrite, "
        f"(2) delete {marker}, (3) delete each channel's flag file: {', '.join(flags)}, "
        "(4) run the correction again. (A marker left on a finished movie, by a kill after its "
        "last flag, is recovered the same way.)",
        "petakit5d:detection:xzOffsetFailed",
    )


def _ranges(off: int, n: int) -> tuple[slice, slice]:
    """MATLAB's index ranges of the two volumes for a shift (``xa_1``, ``xa_2``), 0-based"""
    if off <= 0:
        return slice(0, max(n + off, 0)), slice(min(-off, n), n)
    return slice(min(off, n), n), slice(0, max(n - off, 0))


def _matlab_layout(f: np.ndarray) -> np.ndarray:
    """a (z, y, x) volume as a C array (z, x, y): its C order is MATLAB's linear order"""
    return np.ascontiguousarray(np.swapaxes(f, 1, 2))


def xz_correlations(frame_1: Any, frame_2: Any) -> np.ndarray:
    """The 15 x 11 matrix ``xcorr_mat`` of ``XZoffsetEstimation3D``: row i is the x shift
    ``XZOFF_SHIFTS[i]``, column j the z shift ``ZOFF_SHIFTS[j]``."""
    from petakit5d.matlabcompat.correlation import corr

    f1 = np.asarray(frame_1, dtype=np.float64)
    f2 = np.asarray(frame_2, dtype=np.float64)
    if f1.ndim == 2:
        f1, f2 = f1[None], f2[None]
    nz, _, nx = f1.shape
    m1, m2 = _matlab_layout(f1), _matlab_layout(f2)
    exact_nan = bool(np.isinf(m1).any() or np.isinf(m2).any())
    n1, n2 = np.isnan(m1), np.isnan(m2)
    out = np.zeros((len(XZOFF_SHIFTS), len(ZOFF_SHIFTS)))
    for i, xoff in enumerate(XZOFF_SHIFTS):
        xa1, xa2 = _ranges(xoff, nx)
        for j, zoff in enumerate(ZOFF_SHIFTS):
            za1, za2 = _ranges(zoff, nz)
            a = m1[za1, xa1]
            b = m2[za2, xa2]
            if exact_nan:  # MATLAB's ~isnan(a + b) also drops Inf + -Inf
                with np.errstate(invalid="ignore"):
                    keep = ~np.isnan(a + b)
            else:
                keep = ~(n1[za1, xa1] | n2[za2, xa2])
            out[i, j] = corr(a[keep], b[keep])
    return out


def xz_offset_estimation_3d(frame_1: Any, frame_2: Any, zoff_mat: Any = None) -> tuple[int, int]:
    """``XZoffsetEstimation3D(frame_1, frame_2)``: the x and z offsets of ``frame_2`` against
    ``frame_1`` (module docstring). Volumes are ``(z, y, x)``; NaN marks voxels without data.
    MATLAB's third argument leaves its x shifts undefined: giving one raises its error."""
    if zoff_mat is not None:
        raise OffsetError(
            "Unrecognized function or variable 'xoff_mat'.", "MATLAB:UndefinedFunction"
        )
    return pick_offset(xz_correlations(frame_1, frame_2))


def pick_offset(c: Any) -> tuple[int, int]:
    """The offsets of a correlation matrix (rows the x shifts, columns the z shifts): its regional
    maxima (``imregionalmax``, 8-connected) off the border, the one nearest to the middle as
    MATLAB measures it, the first in MATLAB's order on a tie; (0, 0) without one."""
    from petakit5d.tools.puncta_removal import imregionalmax

    c = np.asarray(c, dtype=np.float64)
    try:
        bw = imregionalmax(c)
    except RuntimeError as err:  # MATLAB:imregionalmax:expectedNonNaN
        raise OffsetError(str(err), getattr(err, "identifier", "")) from err
    bw[:, [0, -1]] = False
    bw[[0, -1], :] = False
    lz, lx = np.nonzero(bw.T)  # MATLAB's find: column-major
    if lx.size == 0:
        return 0, 0
    if lx.size > 1:
        d = (lz + 1 - c.shape[1] / 2) ** 2 + (lx + 1 - c.shape[0] / 2) ** 2
        k = int(np.argmin(d))
        lx, lz = lx[k : k + 1], lz[k : k + 1]
    return XZOFF_SHIFTS[int(lx[0])], ZOFF_SHIFTS[int(lz[0])]


def _read_frame(path: str, flip: bool) -> np.ndarray:
    from petakit5d.core import dtypes
    from petakit5d.io import read_tiff

    f = np.asarray(read_tiff(path), dtype=np.float64)
    if f.ndim == 2:
        f = f[None]
    f[f == 0] = dtypes.NAN
    return f[::-1] if flip else f


def _lock_clean(path: str, minutes: float) -> None:
    """MATLAB's ``chunk_lock_clean(path, duration)``: remove the ``*.tmp`` files under
    ``path`` older than ``minutes``."""
    now = time.time()
    for root, _, files in os.walk(path):
        for f in files:
            if f.endswith(".tmp"):
                p = join_path(root, f)
                try:
                    if (now - os.path.getmtime(p)) / 60 > minutes:
                        os.remove(p)
                except OSError:
                    pass


def _median_rows(m: np.ndarray) -> np.ndarray:
    """MATLAB's ``median(A)`` of a frames x channels matrix: along the rows, but along the
    only row of a 1 x n matrix"""
    from petakit5d.matlabcompat.stats import median

    if m.shape[0] == 1:
        return np.atleast_1d(np.asarray(median(m.reshape(-1)), dtype=np.float64)).reshape(-1)
    return np.asarray(median(m, axis=0), dtype=np.float64).reshape(-1)


def _short_path(source: str, n: int = 3) -> str:
    from petakit5d.detection.condition import short_path

    return short_path(source, n)


def _sorted_channels(movie) -> Any:
    import copy

    ch = list(movie.channels)
    if ch == sorted(ch):
        return movie
    order = sorted(range(len(ch)), key=lambda i: ch[i])
    m = copy.copy(movie)
    m.channels = [ch[i] for i in order]
    m.frame_paths = [movie.frame_paths[i] for i in order]
    m.frame_paths_ds = [movie.frame_paths_ds[i] for i in order]
    m.frame_paths_dsr = [movie.frame_paths_dsr[i] for i in order]
    return m


def _pad_frames(
    paths: Sequence[str], ds_path: str, pad: np.ndarray, keep: Sequence[str] = ()
) -> None:
    """write each frame padded by ``pad`` (rows x, z; columns before, after) as single into
    ``<ds_path>_tmp_xz_correct/``, then replace ``ds_path`` by that folder; the files ``keep``
    (the lock, whoever's it is) are moved into the new folder first"""
    from petakit5d.io import read_tiff, write_tiff

    out_dir = ds_path + "_tmp_xz_correct"
    os.makedirs(out_dir, exist_ok=True)
    (xb, xt), (zb, zt) = (int(pad[0, 0]), int(pad[0, 1])), (int(pad[1, 0]), int(pad[1, 1]))
    for p in paths:
        im = np.asarray(read_tiff(p))
        if im.ndim == 2:
            raise OffsetError(
                "Arrays have incompatible sizes for this operation.",
                "MATLAB:sizeDimensionsMustMatch",
            )
        nz, ny, nx = im.shape
        im2 = np.zeros((nz + zb + zt, ny, nx + xb + xt), dtype=np.float32)
        im2[zb : zb + nz, :, xb : xb + nx] = im.astype(np.float64)
        name = os.path.splitext(os.path.basename(p))[0]
        write_tiff(im2, join_path(out_dir, name + ".tif"))
    for k in keep:
        if os.path.exists(join_path(ds_path, k)):
            shutil.copy2(join_path(ds_path, k), join_path(out_dir, k))
    shutil.rmtree(ds_path)
    os.replace(out_dir, ds_path)


def _save_flag(path: str, xzoff: np.ndarray, pad_mat: np.ndarray, channels: Sequence[str]) -> None:
    """``xz_offset.mat``, whose existence marks the channel done: written under another name
    (not ``*.tmp``, which the lock cleaning removes), then renamed into place"""
    from petakit5d.io import write_mat
    from petakit5d.jobs.publish import remove_path, temp_path

    tmp = temp_path(path)
    try:
        write_mat(
            tmp,
            {
                "xzoff_mat": xzoff,  # MATLAB's size; write_mat takes the values by index
                "pad_mat": pad_mat,
                "channels": list(channels),
            },
            version="7.3",
        )
        os.replace(tmp, path)
    finally:
        if os.path.lexists(tmp):
            remove_path(tmp)


def _movies_from_matlab(x: Any) -> Any:
    """the condition as the port's movies: MATLAB's struct or struct array, or movies"""
    from petakit5d.detection.condition import Movie

    if isinstance(x, dict):
        return [Movie.from_matlab(x)]
    return [m if isinstance(m, Movie) else Movie.from_matlab(dict(m)) for m in x]


def _movies_to_matlab(x: Any) -> Any:
    from petakit5d.detection.condition import movies_to_matlab

    return movies_to_matlab(x)


def _condition_to_matlab(data: Any) -> Any:
    """the returned condition as MATLAB's struct array (as XR_loadConditionData3D returns it)"""
    from petakit5d.detection.condition import struct_array

    return struct_array(data)


@register(
    "XR_correctXZoffsetData3D",
    Param(
        "data",
        "@isstruct",
        "The condition (load_condition_data's movies).",
        convert=(_movies_from_matlab, _movies_to_matlab),
    ),
    Param("Overwrite", "@islogical", "Estimate and pad again the movies whose offsets exist."),
    Param("DS", "@islogical", "Use the deskewed frames as the estimate's input images."),
    Param("sCMOSCameraFlip", "@islogical", "sCMOS camera flip of the frames read."),
    task="C04",
    matlab_out=_condition_to_matlab,
)
def correct_xz_offset_data(
    data: Sequence[Any],
    *,
    overwrite: bool = False,
    ds: bool = True,
    s_cmos_camera_flip: bool = False,
) -> Sequence[Any]:
    """``XR_correctXZoffsetData3D(data, 'Overwrite', overwrite, 'DS', ds, 'sCMOSCameraFlip',
    flip)``: line the channels' DS frames up in x and z (module docstring). ``data`` is the
    condition (``condition.Movie`` items); it is returned unchanged. Registered with the lab's
    interface and validators."""
    for flag, name in (
        (overwrite, "Overwrite"),
        (ds, "DS"),
        (s_cmos_camera_flip, "sCMOSCameraFlip"),
    ):
        if not isinstance(flag, bool | np.bool_):
            raise OffsetError(
                f"The value of '{name}' is invalid. It must satisfy the function: islogical.",
                "MATLAB:InputParser:ArgumentFailedValidation",
            )
    for movie in data:
        m = _sorted_channels(movie)
        n_ch = len(m.channels)
        n_f = len(m.frame_paths[0])
        print(f"Correct xz-offset for '{_short_path(m.source)}'")
        chosen = list(range(1, n_f + 1)) if n_f < 3 else [1, int(_round((n_f - 1) / 2)), n_f]
        xzoff = np.zeros((len(chosen), n_ch - 1, 2))
        ds_path = os.path.dirname(m.frame_paths_ds[0][0])
        all_flags = [join_path(os.path.dirname(c[0]), "xz_offset.mat") for c in m.frame_paths_ds]
        # (beside channel 1's DS folder, which channel 1's padding replaces)
        marker = join_path(os.path.dirname(ds_path), FAILED_MARKER)
        # 0. a finished movie (every flag, no marker, no overwrite): done, before any lock is
        # made (MATLAB's test, first; a folder that cannot be written is no obstacle then)
        if (
            not overwrite
            and all(os.path.isfile(fl) for fl in all_flags)
            and not os.path.exists(marker)
        ):
            continue
        # 1. a live lock: another run (or a killed one, until the lock is old): skip, change
        # nothing (MATLAB skips without a word)
        minutes = 5 * len(m.frame_paths_ds[0]) * n_ch
        _lock_clean(ds_path, minutes)
        tmp = join_path(ds_path, "xz_offset.tmp")
        try:
            me = _take_lock(tmp)
        except FileNotFoundError:  # (channel 1's DS folder gone: a kill in its padding)
            if os.path.exists(marker):
                raise _failed_error(m, marker, all_flags) from None
            raise
        if me is None:
            _warn_locked(m.source, tmp, minutes, marker)
            continue
        # 2. a failure marker: raise, change nothing
        if os.path.exists(marker):
            _release_lock(tmp, me)
            raise _failed_error(m, marker, all_flags)
        # 3. the flags: channel 1's marks the movie done (without overwrite)
        if os.path.isfile(all_flags[0]) and not overwrite:
            _release_lock(tmp, me)
            continue
        padded: list[str] = []
        flags: list[str] = []
        try:
            if overwrite:
                # the movie's flags go first, strictly, before the estimate: no frame has
                # changed yet, and a run that stops now leaves a movie without flags, which the
                # next run corrects from its frames, with or without overwrite
                for fl in all_flags:
                    if os.path.lexists(fl):
                        os.remove(fl)
            src = m.frame_paths_ds if ds else m.frame_paths
            for k, f in enumerate(chosen):
                prim = _read_frame(src[0][f - 1], s_cmos_camera_flip)
                for j in range(1, n_ch):
                    other = _read_frame(src[j][f - 1], s_cmos_camera_flip)
                    xzoff[k, j - 1, :] = xz_offset_estimation_3d(prim, other)
                _touch_lock(tmp, me)  # (progress: the age rule clears no live run's lock)
            xmove = np.concatenate(([0.0], np.trunc(_median_rows(xzoff[:, :, 0]))))
            zmove = np.concatenate(([0.0], np.trunc(_median_rows(xzoff[:, :, 1]))))
            # MATLAB's min and max leave NaN out (one channel of one frame: the median of 1 x 0
            # is NaN)
            xpad = np.abs(xmove[:, None] - _min_max(xmove)[None, :])
            zpad = np.abs(zmove[:, None] - _min_max(zmove)[None, :])
            pad_mat = np.stack((xpad, zpad), axis=2)  # nCh x [before after] x [x z]
            for j in range(n_ch - 1, -1, -1):
                ds_j = os.path.dirname(m.frame_paths_ds[j][0])
                flag_j = join_path(ds_j, "xz_offset.mat")
                if os.path.isfile(flag_j) and not overwrite:
                    continue
                if j >= pad_mat.shape[0]:
                    raise OffsetError(
                        "Index in position 1 exceeds array bounds.", "MATLAB:badsubscript"
                    )
                cur = pad_mat[j].T  # rows x, z; columns before, after
                if not np.all(cur == 0):
                    # 4. the marker is on disk before a frame changes and until the last flag:
                    # a run killed while padding leaves it too. Its first write is strict (no
                    # padding without it); with overwrite the movie's older flags go right
                    # after it, so a half-padded movie never looks done
                    if not padded:
                        if not _owns_lock(tmp, me):
                            raise OffsetError(
                                f"xz-offset correction of '{m.source}': the lock {tmp} was "
                                "taken over by another run (this run's had grown old), which "
                                "may have corrected the movie; no frame was padded by this "
                                "run",
                                "petakit5d:detection:xzOffsetLockLost",
                            )
                        _write_marker(marker, "padding in progress", [], strict=True)
                    padded.append(f"{m.channels[j]} (started)")
                    _write_marker(marker, "padding in progress", padded)
                    _pad_frames(m.frame_paths_ds[j][:n_f], ds_j, cur, keep=("xz_offset.tmp",))
                    padded[-1] = m.channels[j]
                    _write_marker(marker, "padding in progress", padded)
                    _touch_lock(tmp, me)
                _save_flag(flag_j, xzoff, pad_mat, m.channels)
                flags.append(flag_j)
        except BaseException as err:
            # (MATLAB leaves its lock and nothing else: its reruns skip the movie silently until
            # the lock is old, then estimate again from half-padded frames. The port: parity W21)
            for fl in flags:  # (so that a rerun after the recovery redoes every channel)
                _remove_quietly(fl)
            if padded:  # frames changed: the marker stays, with the error
                _write_marker(marker, f"{type(err).__name__}: {err}", padded)
            _release_lock(tmp, me)
            raise
        if padded:
            _remove_quietly(marker)
        _release_lock(tmp, me)
        print("Done!", end="")
    return data


def _min_max(v: np.ndarray) -> np.ndarray:
    """MATLAB's ``[min(v), max(v)]``: NaN left out (NaN only if every value is NaN)"""
    return np.array([np.fmin.reduce(v), np.fmax.reduce(v)])


def _round(x: float) -> float:
    from petakit5d.core.dtypes import mround

    return float(mround(np.float64(x)))
