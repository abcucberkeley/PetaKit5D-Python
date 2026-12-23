"""The tiles of a stitching that are read where they are, without a processed copy of each
(Python-only: MATLAB writes every tile that needs processing to ``zarr_processed/`` first).

``stitch.tiles.process_zarr_tile`` reads a tile, takes ``input_bbox``, flips it in z, takes
``tile_out_bbox``, resamples it, applies the tile function and writes a copy. Where each voxel of
the copy depends on one voxel of the tile (no resampling, and a function that
``tile_functions.BlockFunction`` can apply to a part of the tile), a ``TileSource`` gives any box
of that copy from the raw tile instead, bit for bit: the box's place in the raw tile is read, and
corrected as the whole tile would be.

- ``tile_sources(...)``: the sources of a stitching's tiles, or why they need copies
  (``CopiesNeeded``). A function is tried on a few zeros there, so that what fails in it fails
  in the tile preparation, as with copies;
- ``TileSource``: a plain record (``to_text``, ``from_text``: JSON, for the tasks of the job
  framework and the block information file). It holds the change times of the tile and of the
  function's images: ``changed`` says whether one was changed or removed since, and the stitching
  then stops instead of publishing a mixture;
- ``read_box``, ``read_whole``, ``size_of``, ``dtype_of``: a tile given by its path (a zarr used as
  it is) or by its source.

Arrays are ``(z, y, x)``, boxes ``(z0, y0, x0, z1, y1, x1)``, 0-based, end-exclusive.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

__all__ = [
    "CopiesNeeded",
    "TileSource",
    "TileSourceError",
    "changed",
    "dtype_of",
    "read_box",
    "read_whole",
    "size_of",
    "sources_from_text",
    "sources_in",
    "sources_to_text",
    "tile_sources",
]

# a voxel of these classes is the same in the tile and its copy
_CLASSES = ("uint8", "uint16", "single", "double")
_CHANGED = "petakit5d:stitch:tileChanged"
# the sources in the block information file (not MATLAB's)
VARIABLE = "tileSources"


class CopiesNeeded(Exception):
    """the tiles can't be read where they are; the text says why"""


class TileSourceError(RuntimeError):
    """a tile (or an image of its function) that was changed or removed while it was stitched"""

    identifier = _CHANGED


@dataclass(frozen=True)
class TileSource:
    """The processed copy of a zarr tile, made as it is read.

    path     : the raw tile
    size     : the copy's size
    dtype    : its class, the raw tile's
    start    : the raw tile's voxel at the copy's first one; with ``flip`` along z the raw slice
               after the copy's first one (the copy's slice k is the raw slice ``start[0] - 1 - k``)
    flip     : the copy is the tile turned around in z
    function : the tile function (MATLAB code), or ''
    stamps   : (path, change time in ns, size in bytes) of the tile's files and the function's
               images
    """

    path: str
    size: tuple[int, int, int]
    dtype: str
    start: tuple[int, int, int]
    flip: bool = False
    function: str = ""
    stamps: tuple[tuple[str, int, int], ...] = ()

    def __str__(self) -> str:
        return self.path

    def to_text(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_text(cls, text: str) -> TileSource:
        d = json.loads(text)
        for k in ("size", "start"):
            d[k] = tuple(int(v) for v in d[k])
        d["stamps"] = tuple((str(p), int(t), int(n)) for p, t, n in d["stamps"])
        return cls(**d)

    def raw_box(self, box: Sequence[int]) -> list[int]:
        """the box's place in the raw tile"""
        b = [int(v) for v in box]
        if any(b[q] < 0 or b[q + 3] <= b[q] or b[q + 3] > self.size[q] for q in range(3)):
            raise ValueError(f"box {b} is empty or outside the array of shape {list(self.size)}")
        z = (self.start[0] - b[3], self.start[0] - b[0])
        if not self.flip:
            z = (self.start[0] + b[0], self.start[0] + b[3])
        return [z[0], self.start[1] + b[1], self.start[2] + b[2],
                z[1], self.start[1] + b[4], self.start[2] + b[5]]  # fmt: skip

    def read(self, box: Sequence[int], num_threads: int | None = None) -> np.ndarray:
        """the copy's voxels in the box, a new C-contiguous ``(z, y, x)`` array"""
        from petakit5d.core.arrays import numpy_dtype
        from petakit5d.core.threads import resolve_threads
        from petakit5d.io import read_zarr
        from petakit5d.io.convert import _materialize
        from petakit5d.io.zarr import _convert

        box = [int(v) for v in box]
        self.raw_box(box)
        # (a function that rounds one number otherwise than an array gets two voxels at least)
        more = self._two_voxels(box) if self.function else box
        ext = [more[q + 3] - more[q] for q in range(3)]
        a = read_zarr(self.path, input_bbox=self.raw_box(more), num_threads=num_threads)
        a = a.reshape(ext)
        if self.flip:
            a = _materialize(a[::-1])
        if self.function:
            f = _function(self)
            # (a tile of one slice is an image for its function)
            part = a[0] if self.size[0] == 1 else a
            a = np.asarray(f(part, (more[1], more[2], more[4], more[5])))
            if a.shape != part.shape:
                raise ValueError(f"the tile function made {a.shape} of a part of {part.shape}")
            a = a.reshape(ext)
        want = numpy_dtype(self.dtype)
        if a.dtype != want:
            a = _convert(a, want, resolve_threads(num_threads))
        if more != box:
            a = a[tuple(slice(box[q] - more[q], box[q + 3] - more[q]) for q in range(3))]
        return np.ascontiguousarray(a)

    def _two_voxels(self, box: list[int]) -> list[int]:
        """the box, with a neighbor of its voxel if it has only one (and the tile more)"""
        if all(box[q + 3] - box[q] == 1 for q in range(3)):
            for q in (2, 1, 0):
                if self.size[q] > 1:
                    k = q if box[q] > 0 else q + 3
                    return [v + (0 if i != k else -1 if k < 3 else 1) for i, v in enumerate(box)]
        return box


# ---------------------------------------------------------------------------------------------
# a tile by its path or its source
# ---------------------------------------------------------------------------------------------


def read_box(
    tile: str | TileSource, box: Sequence[int], buf: Any = None, num_threads: int | None = None
) -> np.ndarray:
    """the tile's voxels in the box as ``(z, y, x)``; ``buf``: ``read_zarr``'s ``out`` for a tile
    given by its path"""
    if isinstance(tile, TileSource):
        return tile.read(box, num_threads)
    from petakit5d.io import read_zarr

    a = read_zarr(tile, input_bbox=list(box), out=buf, num_threads=num_threads)
    return a.reshape(tuple(int(box[q + 3]) - int(box[q]) for q in range(3)))


def read_whole(tile: str | TileSource, num_threads: int | None = None) -> np.ndarray:
    """the whole tile, as ``read_zarr`` gives it (one slice: ``(y, x)``)"""
    if isinstance(tile, TileSource):
        a = tile.read((0, 0, 0, *tile.size), num_threads)
        return a[0] if a.shape[0] == 1 else a
    from petakit5d.io import read_zarr

    return read_zarr(tile, num_threads=num_threads)


def size_of(tile: str | TileSource) -> tuple[int, ...]:
    """``get_image_size`` of the tile"""
    if isinstance(tile, TileSource):
        return tile.size
    from petakit5d.io import get_image_size

    return get_image_size(tile)


def dtype_of(tile: str | TileSource) -> str:
    """``get_image_dtype`` of the (zarr) tile"""
    if isinstance(tile, TileSource):
        return tile.dtype
    from petakit5d.io import get_image_dtype

    return get_image_dtype(tile, True)


# ---------------------------------------------------------------------------------------------
# the functions of this process
# ---------------------------------------------------------------------------------------------

# the functions of the tiles read last, with their images and prepared flat fields: a stitch has
# one a channel
_KEPT = 8
_functions: dict[tuple, Any] = {}


def _function(s: TileSource) -> Any:
    from petakit5d.stitch.tile_functions import BlockFunction

    key = (s.function, s.size[1:], _image_stamps(s))
    f = _functions.get(key)
    if f is None:
        f = BlockFunction(s.function, s.size[1:])
        while len(_functions) >= _KEPT:
            # (another thread may have removed it)
            _functions.pop(next(iter(_functions)), None)
        f = _functions.setdefault(key, f)
    return f


# ---------------------------------------------------------------------------------------------
# changed files
# ---------------------------------------------------------------------------------------------


def _stamp(path: str) -> tuple[str, int, int]:
    s = os.stat(path)
    return (path, s.st_mtime_ns, 0 if os.path.isdir(path) else s.st_size)


def _tile_stamps(path: str) -> tuple[tuple[str, int, int], ...]:
    """of a zarr tile's folder (a chunk beside its metadata that comes or goes changes it) and its
    metadata"""
    meta = next(m for m in (".zarray", "zarr.json") if os.path.isfile(os.path.join(path, m)))
    return (_stamp(path), _stamp(os.path.join(path, meta)))


def _image_stamps(s: TileSource) -> tuple[tuple[str, int, int], ...]:
    # (after the tile's two)
    return s.stamps[2:]


def changed(tiles: Sequence[str | TileSource]) -> str:
    """what of the tiles' files, or of the images of their functions, was changed or removed since
    the sources were made ('' for nothing); tiles given by their path are not looked at"""
    seen: dict[str, tuple[str, int, int]] = {}
    for t in tiles:
        for s in t.stamps if isinstance(t, TileSource) else ():
            seen.setdefault(s[0], s)
    for path, s in seen.items():
        try:
            if _stamp(path) != s:
                return f"{path} was changed"
        except OSError:
            return f"{path} was removed"
    return ""


# ---------------------------------------------------------------------------------------------
# the sources of a stitching's tiles
# ---------------------------------------------------------------------------------------------


def _within(box: Any, size: Sequence[int], what: str) -> list[int]:
    """a box setting (None: an open end; no box: all) as a box in an array of ``size``"""
    if box is None:
        return [0, 0, 0, *size]
    if len(box) != 6:
        raise CopiesNeeded(f"{what} has {len(box)} values")
    out = []
    for q, v in enumerate(box):
        if v is None:
            out.append(0 if q < 3 else size[q - 3])
        elif not np.isfinite(float(v)) or float(v) != int(v):
            raise CopiesNeeded(f"{what} has other values than whole numbers")
        else:
            out.append(int(v))
    if any(out[q] < 0 or out[q + 3] <= out[q] or out[q + 3] > size[q] for q in range(3)):
        raise CopiesNeeded(f"{what} is not in the tile")
    return out


def _source(
    path: str, flip: bool, input_bbox: Any, tile_out_bbox: Any, function: str, images: Any
) -> TileSource:
    from petakit5d.io import get_image_size, get_zarr_info

    try:
        info = get_zarr_info(path)
        size = tuple(int(v) for v in get_image_size(path))
        tile_stamps = _tile_stamps(path)
    except Exception as err:
        raise CopiesNeeded(f"{path} can't be read ({err})") from None
    if info.dtype not in _CLASSES or str(info.ddtype).startswith(">"):
        raise CopiesNeeded(f"tiles of the type {info.ddtype}")
    size = ((1,) * (3 - len(size)) + size)[-3:]
    in_box = _within(input_bbox, size, "input_bbox")
    out_box = _within(tile_out_bbox, [in_box[q + 3] - in_box[q] for q in range(3)], "tile_out_bbox")
    start = [in_box[q] + out_box[q] for q in range(3)]
    if flip:
        start[0] = in_box[3] - out_box[0]
    return TileSource(
        path=path,
        size=tuple(out_box[q + 3] - out_box[q] for q in range(3)),  # type: ignore[arg-type]
        dtype=info.dtype,
        start=tuple(start),  # type: ignore[arg-type]
        flip=bool(flip),
        function=function,
        stamps=(*tile_stamps, *images),
    )


def _try(s: TileSource) -> None:
    """the function on a few zeros of the tile's class and plane: what fails in it on the whole
    tile, but for the data, fails here too"""
    from petakit5d.core.arrays import numpy_dtype

    ny, nx = min(2, s.size[1]), min(2, s.size[2])
    shape = (ny, nx) if s.size[0] == 1 else (min(2, s.size[0]), ny, nx)
    try:
        r = _function(s)(np.zeros(shape, numpy_dtype(s.dtype)), (0, 0, ny, nx))
    except Exception as err:
        raise CopiesNeeded(f"the tile function fails ({err})") from None
    if r.shape != shape:
        raise CopiesNeeded("the tile function changes the tile's size")


def tile_sources(
    paths: Sequence[str],
    settings: Sequence[dict[str, Any]],
) -> list[TileSource]:
    """The sources of the tiles ``paths``; ``settings``: per tile ``process_zarr_tile``'s
    ``flip_zstack``, ``input_bbox``, ``tile_out_bbox``, ``resample`` and ``usr_fcn``
    (``stitch.tiles.tile_settings``). Raises ``CopiesNeeded`` when a tile needs a copy."""
    from petakit5d.io.convert import _resample_factors
    from petakit5d.stitch.tile_functions import BlockFunction, NotBlockLocal

    images: dict[str, tuple] = {}
    for k in settings:
        if _resample_factors(k["resample"]) is not None:
            raise CopiesNeeded("the tiles are resampled")
        fun = k["usr_fcn"] or ""
        if fun in images:
            continue
        images[fun] = ()
        if not fun:
            continue
        if not isinstance(fun, str) or not fun.strip().startswith("@"):
            raise CopiesNeeded("the tile function is a Python function")
        try:
            images[fun] = tuple(_stamp(f) for f in BlockFunction(fun, (1, 1)).files)
        except NotBlockLocal as why:
            raise CopiesNeeded(f"{why} needs whole tiles") from None
        except Exception as err:
            raise CopiesNeeded(f"the tile function fails ({err})") from None

    def make(k: int) -> TileSource:
        o = settings[k]
        fun = o["usr_fcn"] or ""
        return _source(
            paths[k], o["flip_zstack"], o["input_bbox"], o["tile_out_bbox"], fun, images[fun]
        )

    if len(paths) > 64:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(16) as ex:
            out = list(ex.map(make, range(len(paths))))
    else:
        out = [make(k) for k in range(len(paths))]
    tried = set()
    for s in out:
        key = (s.function, s.size[1:], s.dtype, s.size[0] == 1)
        if s.function and key not in tried:
            tried.add(key)
            _try(s)
    return out


def faster_with_copies(path: str) -> str:
    """what makes the stitching of tiles like this one faster with processed copies, as measured
    ('' for nothing): gzip chunks of several planes, each decoded by one thread, take 1.4 to 2.5
    times as long without them"""
    from petakit5d.io import get_zarr_info

    info = get_zarr_info(path)
    if len(info.block_size) < 3 or info.block_size[0] == 1:
        return ""
    # (blosc's own zlib is its "cname")
    if not re.search(r'"(?:id|name)": "(?:gzip|zlib)"', json.dumps(info.compressor)):
        return ""
    return "with the tiles' gzip chunks of several planes the stitching is faster with copies"


def sources_to_text(tiles: Sequence[str | TileSource]) -> str:
    """the sources of the tiles as one text ('' where none has one)"""
    if not any(isinstance(t, TileSource) for t in tiles):
        return ""
    return json.dumps([t.to_text() if isinstance(t, TileSource) else "" for t in tiles])


def sources_from_text(names: Sequence[str], text: str) -> list[Any]:
    """per tile its source from ``sources_to_text``'s text, or its path"""
    if not text:
        return list(names)
    texts = json.loads(text)
    return [TileSource.from_text(t) if t else n for n, t in zip(names, texts, strict=True)]


def sources_in(block_info_fullname: str) -> str:
    """the text of the tiles' sources in a block information file ('' without)"""
    from petakit5d.io import read_mat

    with warnings.catch_warnings():
        # (a file of tiles used by their paths, or of MATLAB, has none)
        warnings.simplefilter("ignore")
        return str(read_mat(block_info_fullname, [VARIABLE]).get(VARIABLE, ""))
