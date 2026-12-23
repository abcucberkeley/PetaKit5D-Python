"""The blending tasks of stitching (``processStitchBlock``), the merge of their batches' z MIPs
(``stitch_merge_block_mips``), the frame's memory decisions (``stitch_mip_memory``,
``stitch_in_process``) and the separate-tile output (``processStitchSeparteTiles``).

``process_stitch_block`` blends its batches of the stitched volume from the tiles' zarr files
and writes each batch into the stitched zarr (made by the frame), then its flag: with
``save_mip`` the batches' z MIPs (one per batch position in y and x, MATLAB's ``.mat`` with
``batchInds``, ``mipBboxes``, ``mips``), with ``mip_batch_size`` (Python-only) the y, x and z
MIPs of each batch for the MIP slabs of ``tools.mip.mip_zarr`` (``tools.mip.block_mips``:
``blockBboxes``, ``mipBatchSize``, ``yMIPs``, ``xMIPs``, ``zMIPs``, as ``MIP_zarr_save_block_mips``
saves them; both sets in one flag when both are asked for), else an empty file. As
processStitchBlock.m at the oracle commit:

- nothing is done if the flag's folder is missing (all batches were done and it was removed)
  or the flag exists (``overwrite`` removes it);
- a batch without tiles is zeros; a single tile that covers the batch is written as it is;
  tiles that are not of ``dtype`` are cast to it (MATLAB's ``cast``);
- 'none', 'max', 'mean' and 'median' blend with ``kernels.stitch.tile_blending_3d``, each tile
  counted as 0 in its half-overlap regions (its ``RegionBlock``s; a region outside the tile's
  part of the batch is an error);
- 'feather' blends the tiles with their distance maps (``imdist_fullpaths``, the map of each
  tile by ``imdist_file_idx``; maps of at most two batches in all are read whole once, and of
  larger ones the part the task reads more than once is kept in memory: ``_Maps.plan``): in the
  region where the tiles overlap (the box of the pairwise overlaps of their boxes, where a
  one-voxel overlap counts as none, widened to tiles that miss it), or in the whole batch when
  that region is 80% of it or more ("full"); outside it the last tile read wins. With pooled
  maps (``pool_size``, large files) the maps are resized to each tile's part
  (``kernels.stitch.feather_distance_map_resize_3d``), and with more than two tiles the
  "minor" ones (whose largest weight is below the smallest weight of a tile that covers the
  region by more than 1000^(1/10)) are left out unless the major tiles leave voxels without
  data; one major tile that covers the others is written as it is;
- the result is cut to the batch (borders, the volume's end) and written in the zarr's class;
  the MIP of a blended batch is ``cast(max(nv_block, [], 3), dtype)``.

Batches are numbered from 0 (MATLAB's order: y fastest, then x, then z); boxes are ``(z0, y0,
x0, z1, y1, x1)``, 0-based, end-exclusive; sizes, the border and the pool size are ``(z, y,
x)``. The flags keep MATLAB's values (1-based batch numbers, ``[ymin xmin ymax xmax]`` MIP
boxes). The tiles' reads and the batch's blend go into memory reused across batches (a set for
each batch in hand, taken in turn), so that a batch takes no new pages but the first ones. With
'feather' (uint16 and single, maps not pooled) a batch is blended from the reads and the maps
where they lie (``kernels.stitch.feather_blend_tiles``), without MATLAB's stacks of the tiles
and of the weights; the other methods and classes make the stacks. With more than one CPU a
batch is read and blended while the one before it is written, and without the stacks two are
while up to two before them are written, where their memory fits (``_fit``; ``_blend_ahead``,
``_BatchWriter``; MATLAB's loop does one after the other; the same files), the writes begun in the
batches' order, one at a time where batches share a chunk (``_own_chunks``), the flag after the
last.

With pooled maps the voxels the major tiles leave without data are read from the minor tiles
(their box in the batch's coordinates), as are the minor tiles' parts the major tiles don't
cover (with the major tile's weight); 'feather' is matched in any case; with a border
(``border_size`` > 0) the batch is cut to its own size.
"""

from __future__ import annotations

import math
import os
import threading
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from petakit5d.params import Param, register

__all__ = [
    "StitchBlockError",
    "in_process",
    "merge_block_mips",
    "mip_memory",
    "process_separate_tiles",
    "process_stitch_block",
    "save_block_flag",
]

Box = tuple[int, int, int, int, int, int]

# MATLAB's 1000 .^ (1/10) (the feather blending's dominance factor dmtFactor .^ (1/10); its
# bits from MATLAB R2024b, 0x3fffec982d5bb8b0)
_DMT = float.fromhex("0x1.fec982d5bb8b0p+0")
# MATLAB's whos: bytes of a cell element's header (R2024b, 64-bit)
_CELL_HEADER_BYTES = 112


class StitchBlockError(RuntimeError):
    """An error MATLAB raises; ``identifier`` is MATLAB's error id (``''`` for none)."""

    def __init__(self, message: str, identifier: str = "") -> None:
        super().__init__(message)
        self.identifier = identifier


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _ints(v: Any, what: str = "values") -> list[int]:
    a = np.asarray(v if v is not None else [], dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(a)) or np.any(a != np.floor(a)):
        raise StitchBlockError(f"{what} must be integers, got {v!r}")
    return [int(x) for x in a]


def _ndtype(dtype: str) -> np.dtype:
    from petakit5d.core.arrays import numpy_dtype

    return numpy_dtype(dtype)


def _as_class(a: np.ndarray, dtype: str, nt: int | None) -> np.ndarray:
    """MATLAB's ``if ~isa(a, dtype), a = cast(a, dtype); end`` in ``nt`` threads"""
    want = _ndtype(dtype)
    if a.dtype == want:
        return a
    from petakit5d.core.threads import resolve_threads
    from petakit5d.io.zarr import _convert

    return np.ascontiguousarray(_convert(a, want, resolve_threads(nt)))


def _vol3(a: np.ndarray, box: Sequence[int]) -> np.ndarray:
    """a read of a box as (z, y, x) (an image of one slice comes back 2D)"""
    return a.reshape(tuple(int(box[q + 3]) - int(box[q]) for q in range(3)))


def _read(path: str, box: Sequence[int], buf: Any = None, nt: int | None = None) -> np.ndarray:
    from petakit5d.io import read_zarr

    return _vol3(read_zarr(path, input_bbox=list(box), out=buf, num_threads=nt), box)


def _decoded(b: Sequence[int], chunk: Sequence[int], size: Sequence[int]) -> int:
    """the voxels of the whole chunks that a read of the box decodes"""
    return math.prod(
        min(-(-b[q + 3] // chunk[q]) * chunk[q], size[q]) - b[q] // chunk[q] * chunk[q]
        for q in range(3)
    )


def _around(boxes: Sequence[Sequence[int]]) -> list[int]:
    """the box around the boxes"""
    return [min(b[q] for b in boxes) for q in range(3)] + [
        max(b[q + 3] for b in boxes) for q in range(3)
    ]


def _chunk(path: str) -> list[int]:
    """the chunks (z, y, x) of a zarr array"""
    from petakit5d.io import get_zarr_info

    b = [int(v) for v in get_zarr_info(path).block_size]
    return ([1] * (3 - len(b)) + b)[-3:]


def _proper(box: Sequence[int], shape: Sequence[int]) -> bool:
    return all(0 <= box[q] <= box[q + 3] <= shape[q] for q in range(len(shape)))


def _m4(box: Sequence[int], j: int) -> list[float]:
    """our 3D box and a tile number as MATLAB's 4D [ymin xmin zmin t ymax xmax zmax t]"""
    return [box[1] + 1, box[2] + 1, box[0] + 1, j + 1, box[4], box[5], box[3], j + 1]


def _put(
    dst: np.ndarray,
    j: int,
    box: Sequence[int],
    src: np.ndarray,
    src_box: Sequence[int] | None = None,
    nt: int | None = None,
) -> np.ndarray:
    """``dst = indexing4d(dst, src, [box(1:3), j, box(4:6), j][, rbbox])`` (``dst`` ``(t, z,
    y, x)``, in place): the copy kernel for boxes that fit, MATLAB's indexing4d (K01) for the
    empty and reversed boxes MATLAB's arithmetic can give"""
    from petakit5d.kernels.crop import indexing4d_matlab, indexing_4d

    ext = [box[q + 3] - box[q] for q in range(3)]
    sb = [0, 0, 0, *src.shape] if src_box is None else list(src_box)
    if (
        src.dtype == dst.dtype
        and 0 <= j < dst.shape[0]
        and _proper(box, dst.shape[1:])
        and _proper(sb, src.shape)
        and ext == [sb[q + 3] - sb[q] for q in range(3)]
    ):
        rb = None if src_box is None else (0, *sb[:3], 1, *sb[3:])
        indexing_4d(dst, (j, *box[:3], j + 1, *box[3:]), src[np.newaxis], rb, num_threads=nt)
        return dst
    rbm = None if src_box is None else _m4(sb, 0)
    return indexing4d_matlab(dst, src[np.newaxis], _m4(box, j), rbm, num_threads=nt)


def _crop3(a: np.ndarray, box: Sequence[int], nt: int | None = None) -> np.ndarray:
    """``crop3d(a, box)`` (MATLAB's errors for a box beyond the array)"""
    from petakit5d.kernels.crop import crop3d_matlab, crop_3d

    if _proper(box, a.shape):
        return crop_3d(a, list(box), num_threads=nt)
    m = [box[1] + 1, box[2] + 1, box[0] + 1, box[4], box[5], box[3]]
    return _vol3(crop3d_matlab(a, m, num_threads=nt), box)


def _batch_sub(bi: int, b_sub: Sequence[int]) -> tuple[int, int, int]:
    """MATLAB's ind2sub(bSubSz, bi) of a 0-based batch number: (z, y, x), 0-based"""
    nz, ny, nx = b_sub
    return bi // (ny * nx), bi % ny, (bi // ny) % nx


def _pool_psz(pool_size: Sequence[int]) -> tuple[int, int, int] | None:
    """the pooling of the distance maps in z, y, x: MATLAB's psz = [1, 1, poolSize(3)] (3
    values) or poolSize([4, 5, 3]) (6 or 9); None for other counts (undefined in MATLAB)"""
    p = list(pool_size)
    if len(p) == 3:
        return (p[0], 1, 1)
    if len(p) in (6, 9):
        # (z, y, x) groups: MATLAB's [py1 px1 pz1 py2 px2 pz2]([4, 5, 3]) = [py2 px2 pz1]
        return (p[0], p[4], p[5])
    return None


def _mround(x: float) -> float:
    from petakit5d.core.dtypes import mround

    return float(mround(x))


def _closed(box: Sequence[int]) -> list[int]:
    """our box as a closed 1-based box in (z, y, x) (for check_cuboids_overlaps)"""
    return [box[0] + 1, box[1] + 1, box[2] + 1, box[3], box[4], box[5]]


def _overlap_region(boxes: list[Box], bsz: Sequence[int]) -> tuple[list[int], bool, list[int]]:
    """the region where the tiles of a batch overlap (MATLAB's ``bCoords_c``), whether the
    batch is full (that region is 80% of it or more, or empty) and the region's size"""
    from petakit5d.stitch.geometry import check_cuboids_overlaps

    n = len(boxes)
    if n == 2:
        c = [max(boxes[0][q], boxes[1][q]) for q in range(3)] + [
            min(boxes[0][q + 3], boxes[1][q + 3]) for q in range(3)
        ]
    else:
        # the pairs of find(triu(ones(n), 1)): column by column
        s = [a for t in range(n) for a in range(t)]
        t_ = [t for t in range(n) for _ in range(t)]
        ov: np.ndarray | None
        _, ov = check_cuboids_overlaps(
            np.asarray([_closed(boxes[a]) for a in s], dtype=np.float64),
            np.asarray([_closed(boxes[b]) for b in t_], dtype=np.float64),
            False,
        )
        rows = (
            np.asarray([_closed(b) for b in boxes], dtype=np.float64)
            if ov is None
            else ov[~np.any(ov == 0, axis=1)]
        )
        if rows.shape[0] == 0:
            rows = np.asarray([_closed(b) for b in boxes], dtype=np.float64)
        c = [int(v) - 1 for v in rows[:, :3].min(axis=0)] + [
            int(v) for v in rows[:, 3:].max(axis=0)
        ]
        # tiles that miss the region widen it (rare)
        miss = [
            k
            for k, b in enumerate(boxes)
            if any(b[q] >= c[q + 3] or b[q + 3] <= c[q] for q in range(3))
        ]
        if miss:
            c = [min([boxes[k][q] for k in miss] + [c[q]]) for q in range(3)] + [
                max([boxes[k][q + 3] for k in miss] + [c[q + 3]]) for q in range(3)
            ]
    dbsz = [c[q + 3] - c[q] for q in range(3)]
    # prod(dbsz ./ bsz) in MATLAB's order (y, x, z)
    r = [dbsz[q] / bsz[q] for q in (1, 2, 0)]
    full = (r[0] * r[1]) * r[2] >= 0.8 or any(v <= 0 for v in dbsz)
    if full:
        c = [0, 0, 0, *bsz]
        dbsz = list(bsz)
    return c, full, dbsz


def _cut(b: Sequence[int], c: Sequence[int]) -> list[int]:
    """the part of box b in box c: [max(c(1:3), b(1:3)), min(c(4:6), b(4:6))]"""
    return [max(c[q], b[q]) for q in range(3)] + [min(c[q + 3], b[q + 3]) for q in range(3)]


def _rel(b: Sequence[int], c: Sequence[int]) -> list[int]:
    """box b relative to the start of box c"""
    return [b[q] - c[q] for q in range(3)] + [b[q + 3] - c[q] for q in range(3)]


def _range_max_z(a: np.ndarray, nt: int | None) -> np.ndarray:
    """MATLAB's max(a, [], 3) of a (z, y, x) volume as a (y, x) image"""
    from petakit5d.tools.mip import axis_max

    return np.ascontiguousarray(axis_max(a, -3, num_threads=nt).reshape(a.shape[1:]))


def _slab_mips(
    nv: np.ndarray, box: Sequence[int], mbs: Sequence[int], dtype: str, nt: int | None
) -> list:
    """the ``[z, y, x]`` MIPs of a batch written to box for MIP slabs of batch size mbs
    (``tools.mip.block_mips``, on the task's nt threads as its z MIP)"""
    from petakit5d.tools.mip import block_mips

    return block_mips(nv, box, mbs, dtype, num_threads=nt)


def _tile_region(tb: Any, c: Sequence[int]) -> tuple[list[int], list[int]]:
    """the part of the region c (in the batch) that a tile fills, and the same part in the tile
    (and its distance map)"""
    b, t = tb.batch_box, tb.tile_box
    db = _cut(b, c)
    return db, [t[q] - b[q] + db[q] for q in range(3)] + [
        t[q + 3] - b[q + 3] + db[q + 3] for q in range(3)
    ]


def _map_memory(batch_size: Sequence[int], dtype: str) -> float:
    """the bytes a blending task may keep of its distance maps: as much again as the memory the
    task asks for (20 B per voxel of a batch and byte of ``dtype``), at most a quarter of what
    that leaves of this process's memory (its share of it in slot mode). The local pool's tasks
    ask for less than half of the memory together, so there is room for both. 0 where the
    memory is unknown."""
    from petakit5d.core import memory
    from petakit5d.jobs.slots import job_share

    task = math.prod(batch_size) * _ndtype(dtype).itemsize * 20
    mem = memory.get_system_memory()
    limit = memory.cgroup_memory_limit()
    if math.isfinite(limit) and not mem < limit:
        mem = limit
    if math.isnan(mem):
        return 0
    return max(0, min(task, (mem * 2**30 / job_share() - task) / 4))


def _within(box: Sequence[int], u: Sequence[int]) -> bool:
    return all(u[q] <= box[q] <= box[q + 3] <= u[q + 3] for q in range(3))


class _Maps:
    """the distance maps of a blending task: sizes, the whole maps read once (cacheDist), the
    parts of larger maps kept in memory over the task's batches (``plan``) and the buffer of the
    other regions, read per tile and batch"""

    def __init__(self, paths: Sequence[str], file_idx: Sequence[int], cache_limit: float | None):
        from petakit5d.io import ReadBuffer, get_image_size

        self.paths = [os.fspath(p) for p in paths]
        self.idx = list(file_idx)
        self.sizes = []
        for p in self.paths:
            s = [int(v) for v in get_image_size(p)]
            # (z, y, x); a 2D map is one slice
            self.sizes.append(tuple(([1] * (3 - len(s)) + s)[-3:]))
        total = sum(math.prod(s) for s in self.sizes)
        self.cache = cache_limit is not None and total <= cache_limit
        self.whole: dict[int, np.ndarray] = {}
        # the box kept of a map, and its voxels once a batch needed them
        self.kept: dict[int, list[int]] = {}
        self.kept_data: dict[int, np.ndarray] = {}
        self.buf = ReadBuffer()
        # (the task's batches are blended in more than one thread)
        self.lock = threading.Lock()

    def index(self, tile: int) -> int:
        if len(self.paths) == 1:
            return 0
        if tile >= len(self.idx):
            raise StitchBlockError(
                f"Index exceeds the number of array elements. Index must not exceed "
                f"{len(self.idx)}.",
                "MATLAB:badsubscript",
            )
        return int(self.idx[tile])

    def size(self, tile: int) -> tuple[int, int, int]:
        return self.sizes[self.index(tile)]

    def plan(
        self, regions: Sequence[tuple[int, Sequence[int]]], limit: Callable[[], float]
    ) -> None:
        """choose what to keep in memory, from the ``(tile, box)`` the task's batches will read:
        per map the box around its regions, if reading it once decodes fewer voxels (in whole
        chunks) than reading the regions, the largest savings first, within ``limit()`` bytes
        in all. A region that is not in a kept box is read from the file, as without a plan."""
        boxes: dict[int, list[list[int]]] = {}
        for tile, box in regions:
            if len(self.paths) > 1 and tile >= len(self.idx):
                # (the batch raises the error)
                continue
            d = self.index(tile)
            if _proper(box, self.sizes[d]) and all(box[q] < box[q + 3] for q in range(3)):
                boxes.setdefault(d, []).append([int(v) for v in box])
        found = []
        for d, bs in boxes.items():
            if len(bs) < 2:
                continue
            chunk, size = _chunk(self.paths[d]), self.sizes[d]
            u = _around(bs)
            saved = sum(_decoded(b, chunk, size) for b in bs) - _decoded(u, chunk, size)
            if saved > 0:
                found.append((-saved, d, u))
        left = limit() if found else 0
        for _, d, u in sorted(found):
            # (single maps)
            nbytes = 4 * math.prod(u[q + 3] - u[q] for q in range(3))
            if nbytes <= left:
                self.kept[d] = u
                left -= nbytes

    def region(
        self, tile: int, box: Sequence[int], nt: int | None, buf: Any = None
    ) -> tuple[np.ndarray, list[int] | None]:
        """the region box of the tile's map: an array, and the region's box in it (None: all of
        it; then a view of the buffer (``buf``, by default the task's), valid until the next
        read into it)"""
        d = self.index(tile)
        u = self.kept.get(d)
        if u is not None and _within(box, u):
            try:
                with self.lock:
                    a = self.kept_data.get(d)
                    if a is None:
                        a = self.kept_data[d] = _read(self.paths[d], u, None, nt)
                return a, _rel(box, u)
            except MemoryError:
                # (other processes took the memory: the regions one by one)
                self.kept.pop(d, None)
        return _read(self.paths[d], box, self.buf if buf is None else buf, nt), None

    def in_memory(self, tile: int, box: Sequence[int]) -> bool:
        """whether the region needs no buffer: its map is read whole, or the part kept has it"""
        if self.cache:
            return True
        d = 0 if len(self.paths) == 1 else self.idx[tile] if tile < len(self.idx) else -1
        u = self.kept.get(d)
        return u is not None and _within(box, u)

    def get_whole(self, tile: int, nt: int | None) -> np.ndarray:
        from petakit5d.io import read_zarr

        d = self.index(tile)
        with self.lock:
            if d not in self.whole:
                a = read_zarr(self.paths[d], num_threads=nt)
                self.whole[d] = a.reshape(self.sizes[d])
            return self.whole[d]


# the batches that are read and blended at a time, ahead of the ones being written, and the writes
# at a time
_AHEAD = 2
_WRITES = 2


def tile_regions(
    boxes: Sequence[Sequence[tuple[int, Sequence[int]]]],
    tiles: Sequence[Any],
    dtype: str,
    limit: float,
) -> tuple[dict[int, list[int]], int]:
    """The parts of the tiles a blending task keeps in memory, and the bytes they take at most at
    a time. ``boxes``: for each batch of the task the ``(tile, box)`` it reads. Per tile that is
    the box around its boxes, if reading it once decodes fewer voxels (in whole chunks) than
    reading the boxes, the largest savings first, within ``limit`` bytes. A part is in memory from
    its first batch, which can start ``_AHEAD - 1`` batches early, to its last; while it is read
    also as the tile has it."""
    from petakit5d.stitch.tile_source import TileSource, dtype_of, size_of

    of: dict[int, list[tuple[int, list[int]]]] = {}
    for i, batch in enumerate(boxes):
        for tile, box in batch:
            of.setdefault(tile, []).append((i, [int(v) for v in box]))
    found = []
    for tile, uses in of.items():
        if len(uses) < 2 or not 0 <= tile < len(tiles):
            continue
        t = tiles[tile]
        try:
            size = tuple(int(v) for v in size_of(t))
            size = ((1,) * (3 - len(size)) + size)[-3:]
            chunk, cls = _chunk(str(t)), _ndtype(dtype_of(t))
        except (OSError, ValueError, KeyError):
            # (the batch raises the error)
            continue
        bs = [b for _, b in uses]
        if not all(_proper(b, size) and all(b[q] < b[q + 3] for q in range(3)) for b in bs):
            continue
        u = _around(bs)
        raw: Callable[[Sequence[int]], Sequence[int]] = list
        if isinstance(t, TileSource):
            # (the chunks are the raw tile's)
            raw, size = t.raw_box, (1 << 62,) * 3  # type: ignore[assignment]
        saved = sum(_decoded(raw(b), chunk, size) for b in bs) - _decoded(raw(u), chunk, size)
        if saved > 0:
            twice = isinstance(t, TileSource) or cls != _ndtype(dtype)
            found.append((-saved, tile, u, uses[0][0], uses[-1][0], cls.itemsize * twice))
    kept: dict[int, list[int]] = {}
    held = np.zeros(max(1, len(boxes)), dtype=np.int64)
    for _, tile, u, first, last, more in sorted(found):
        n = math.prod(u[q + 3] - u[q] for q in range(3))
        start = max(0, first - _AHEAD + 1)
        now = held.copy()
        now[start : last + 1] += n * _ndtype(dtype).itemsize
        now[start : first + 1] += n * more
        if now.max() <= limit:
            kept[tile], held = u, now
    return kept, int(held.max())


class _Tiles:
    """the tiles of a blending task, each by its path or, where it has no processed copy, by its
    source (``tile_source``), and the parts of them that are kept in memory while the task's
    batches need them (``plan``): read, corrected and cast once"""

    def __init__(self, tiles: Sequence[Any], dtype: str):
        self.tiles = list(tiles)
        self.dtype = dtype
        self.kept: dict[int, list[int]] = {}
        self.data: dict[int, np.ndarray] = {}
        self.batches: list[list[int]] = []
        self.left: dict[int, int] = {}
        # (batches are blended in more than one thread: one reads a part, the others wait for it)
        self.lock = threading.Lock()
        self.reading: dict[int, Any] = {}

    def plan(self, boxes: Sequence[Sequence[tuple[int, Sequence[int]]]], limit: float) -> None:
        """choose what to keep (``tile_regions``) within ``limit`` bytes"""
        if limit <= 0:
            return
        self.kept, _ = tile_regions(boxes, self.tiles, self.dtype, limit)
        self.batches = [[t for t, _ in batch if t in self.kept] for batch in boxes]
        for t in self.kept:
            self.left[t] = sum(t in batch for batch in self.batches)
            self.reading[t] = threading.Lock()

    def _part(self, tile: int, box: Sequence[int], nt: int | None) -> Any:
        """the kept part that holds the box, and the box in it; None: read the box"""
        u = self.kept.get(tile)
        if u is None or not _within(box, u):
            return None
        try:
            with self.reading[tile]:
                a = self.data.get(tile)
                if a is None:
                    a = _as_class(self._read(tile, u, None, nt), self.dtype, nt)
                    self.data[tile] = a
            return a, _rel(box, u)
        except MemoryError:
            # (other processes took the memory: its boxes one by one)
            self.kept.pop(tile, None)
            return None

    def _read(self, tile: int, box: Sequence[int], buf: Any, nt: int | None) -> np.ndarray:
        from petakit5d.stitch.tile_source import read_box

        return read_box(self.tiles[tile], box, buf, nt)

    def read(self, tile: int, box: Sequence[int], buf: Any, nt: int | None) -> np.ndarray:
        """the tile's voxels in the box (``buf``: the buffer for a read; the caller's own)"""
        part = self._part(tile, box, nt)
        return self._read(tile, box, buf, nt) if part is None else _crop3(*part, nt)

    def lying(
        self, tile: int, box: Sequence[int], buf: Any, nt: int | None
    ) -> tuple[np.ndarray, list[int]]:
        """an array that has the tile's voxels in the box, and the place of the first in it"""
        part = self._part(tile, box, nt)
        if part is None:
            return self._read(tile, box, buf, nt), [0, 0, 0]
        return part[0], part[1][:3]

    def blended(self, i: int) -> None:
        """batch i of the task is blended: the parts no other batch needs are let go"""
        for t in self.batches[i] if i < len(self.batches) else ():
            with self.lock:
                self.left[t] -= 1
                if self.left[t] == 0:
                    self.data.pop(t, None)

    def dtype_of(self, tile: int) -> np.dtype:
        from petakit5d.stitch.tile_source import dtype_of

        return _ndtype(dtype_of(self.tiles[tile]))


def _tile_memory(asked: float, batch_size: Sequence[int], dtype: str) -> float:
    """the bytes a blending task may keep of its tiles: what the stitching asked for them beside
    the task's own memory, at most half of what the task and its maps leave of this process's
    memory (as ``_map_memory``; 0 where that is unknown)"""
    if not asked:
        return 0
    # (_map_memory: min(task, left / 4))
    from petakit5d.core import memory
    from petakit5d.jobs.slots import job_share

    mem = memory.get_system_memory()
    limit = memory.cgroup_memory_limit()
    if math.isfinite(limit) and not mem < limit:
        mem = limit
    if math.isnan(mem):
        return 0
    task = math.prod(batch_size) * _ndtype(dtype).itemsize * 20
    left = mem * 2**30 / job_share() - task - _map_memory(batch_size, dtype)
    return max(0, min(asked, left / 2))


def _pooled_box(
    dbb: Sequence[int],
    dbsz_j: Sequence[int],
    psz: Sequence[int],
    dsz: Sequence[int],
    one_slice: bool,
) -> list[int]:
    """the box of a pooled distance map for a tile region (MATLAB's p_bboxCoords: start
    max(1, round(start / psz)), end min(dsz, start + ceil(size / psz) - 1), one z slice if
    one_slice), as our box"""
    s = [max(1.0, _mround((dbb[q] + 1) / psz[q])) for q in range(3)]
    e = [min(float(dsz[q]), s[q] + math.ceil(dbsz_j[q] / psz[q]) - 1) for q in range(3)]
    if one_slice:
        e[0] = s[0]
    return [int(v) - 1 for v in s] + [int(v) for v in e]


def _resize(dmat: np.ndarray, size: Sequence[int], wd: Any, nt: int | None) -> np.ndarray:
    from petakit5d.kernels.stitch import feather_distance_map_resize_3d

    return feather_distance_map_resize_3d(
        np.ascontiguousarray(dmat), [0, 0, 0, *size], wd, num_threads=nt
    )


def _weight_power(d: float, wd: Any) -> float:
    """MATLAB's d ^ wd of two doubles"""
    from petakit5d.matlabcompat.elementary import power

    return float(power(np.float64(d), np.float64(float(np.asarray(wd).reshape(-1)[0]))))


# ---------------------------------------------------------------------------------------------
# one batch
# ---------------------------------------------------------------------------------------------


def _feather_weights(
    tiles: list,
    boxes: list[Box],
    c: list[int],
    dbsz: list[int],
    maps: _Maps,
    psz: tuple[int, int, int] | None,
    wd: Any,
    nt: int | None,
    buf: Any = None,
) -> tuple[np.ndarray | None, list, np.ndarray, np.ndarray, np.ndarray]:
    """the weights of the tiles in the region c (MATLAB's tim_d_block, ``(t, z, y, x)``),
    with pooled maps and more than two tiles also the maps' regions, their ranges and the minor
    tiles (MATLAB's tim_d_block_cell, d_ranges_mat, minor_inds)"""
    n = len(tiles)
    pooled_many = psz is not None and n > 2
    tim_d = None if pooled_many else np.zeros((n, *dbsz), dtype=np.float32)
    cells: list = [None] * n
    ranges = np.zeros((n, 2))
    dbsz_mat = np.zeros((n, 3), dtype=np.int64)
    for j, tb in enumerate(tiles):
        t = tb.tile_box
        db, dbb = _tile_region(tb, c)
        dbsz_j = [db[q + 3] - db[q] for q in range(3)]
        dbsz_mat[j] = dbsz_j
        rel = _rel(db, c)
        if psz is None:
            if maps.cache:
                _put(tim_d, j, rel, maps.get_whole(tb.tile, nt), dbb, nt)  # type: ignore[arg-type]
            else:
                im_d, im_box = maps.region(tb.tile, dbb, nt, buf)
                _put(tim_d, j, rel, im_d, im_box, nt)  # type: ignore[arg-type]
            continue
        # pooled maps (for now only pooled in z): the region of the map, resized to the tile's
        # (MATLAB: bboxCoords(6) == dbboxCoords(3))
        one_slice = t[3] == dbb[0] + 1
        pb = _pooled_box(dbb, dbsz_j, psz, maps.size(tb.tile), one_slice)
        from petakit5d.io import read_zarr

        im_d = _vol3(read_zarr(maps.paths[maps.index(tb.tile)], input_bbox=pb, num_threads=nt), pb)
        if n == 2:
            _put(tim_d, j, rel, _resize(im_d, dbsz_j, wd, nt), None, nt)  # type: ignore[arg-type]
        else:
            if im_d.size == 0:
                raise StitchBlockError(
                    "Unable to perform assignment because the size of the left side is 1-by-2 "
                    "and the size of the right side is 0-by-0.",
                    "MATLAB:subsassigndimmismatch",
                )
            cells[j] = im_d
            # max and min of a single map (NaN left out), as doubles
            ranges[j] = (
                float(np.fmax.reduce(im_d, axis=None)),
                float(np.fmin.reduce(im_d, axis=None)),
            )
    minor = np.zeros(n, dtype=bool)
    if pooled_many:
        tim_d = np.zeros((n, *dbsz), dtype=np.float32)
        full_rows = np.all(dbsz_mat == np.asarray(dbsz), axis=1)
        if full_rows.any():
            top = float(np.fmax.reduce(ranges[full_rows, 1]))
            minor = top > _DMT * ranges[:, 0]
        # (with one major tile, no map is needed)
        if np.sum(~minor) > 1:
            for j in range(n):
                if minor[j]:
                    continue
                db = _cut(boxes[j], c)
                _put(tim_d, j, _rel(db, c), _resize(cells[j], dbsz_mat[j], wd, nt), None, nt)
    return tim_d, cells, ranges, dbsz_mat, minor


def _minor_tiles(
    st: dict,
    tiles: list,
    boxes: list[Box],
    src: _Tiles,
    dtype: str,
    wd: Any,
    psz: tuple[int, int, int],
    nt: int | None,
) -> None:
    """MATLAB's large-file feather step for more than two tiles with minor ones (processStitch
    Block.m lines 342-444): read the minor tiles where the major tiles leave voxels empty or
    don't cover them, with weights; one major tile that covers the others becomes the batch
    (st['num_tiles'] = 1). Updates the batch state ``st`` in place."""
    from petakit5d.kernels.stitch import check_major_tile_valid
    from petakit5d.stitch.geometry import check_major_tile_cover

    minor = st["minor"]
    c, full = st["c"], st["full"]
    tim_f, tim_d, tim_block = st["tim_f"], st["tim_d"], st["tim_block"]
    cells, ranges = st["cells"], st["ranges"]
    n = len(tiles)
    valid, unvalid = check_major_tile_valid(tim_f, ~minor, num_threads=nt)
    # (in the batch's coordinates: tim_f is the overlap region)
    if not valid:
        unvalid = tuple(int(unvalid[q]) + c[q % 3] for q in range(6))  # type: ignore[index]
    cover, uncover = check_major_tile_cover(np.asarray(boxes, dtype=np.int64), ~minor)
    orig_major = ~minor
    if not valid or not bool(np.all(cover)):
        for j in range(n):
            if orig_major[j] and np.sum(orig_major) > 1 and cover[j]:
                continue
            u: list[int] | None
            if not cover[j]:
                uc = [int(v) for v in uncover[j]]
                u = (
                    uc
                    if valid
                    else [min(unvalid[q], uc[q]) for q in range(3)]  # type: ignore[index]
                    + [max(unvalid[q + 3], uc[q + 3]) for q in range(3)]  # type: ignore[index]
                )
            elif not valid:
                u = list(unvalid)  # type: ignore[arg-type]
            elif orig_major[j]:
                # (the major tile's weight, for the minor tiles it does not cover)
                u = list(boxes[j])
            else:
                u = None
            if u is None:
                continue
            b = boxes[j]
            t = tiles[j].tile_box
            if any(b[q] >= u[q + 3] or b[q + 3] <= u[q] for q in range(3)):
                continue
            u = _cut(u, b)
            ubb = [t[q] - b[q] + u[q] for q in range(3)] + [
                t[q] - b[q] + u[q + 3] for q in range(3)
            ]
            db = _cut(b, c)
            dbsz_j = [db[q + 3] - db[q] for q in range(3)]
            udb = _cut(u, c)
            udbsz = [udb[q + 3] - udb[q] for q in range(3)]
            if minor[j]:
                block_j = _as_class(src.read(tiles[j].tile, ubb, None, nt), dtype, nt)
                if not full:
                    from petakit5d.kernels.crop import indexing_3d

                    indexing_3d(tim_block, u, block_j, num_threads=nt)
                    tim_f = _put(tim_f, j, _rel(udb, c), block_j, _rel(udb, u), nt)
                else:
                    tim_f = _put(tim_f, j, u, block_j, None, nt)
                if np.sum(minor) == 1:
                    w = np.float32(_weight_power(ranges[j, 0], wd))
                    im_d = np.full([max(0, v) for v in udbsz], w, dtype=np.float32)
                    tim_d = _put(tim_d, j, _rel(udb, c), im_d, None, nt)
                    minor[j] = False
                    continue
            if orig_major[j]:
                w = np.float32(_weight_power(ranges[j, 0], wd))
                im_d = np.full([max(0, v) for v in dbsz_j], w, dtype=np.float32)
                tim_d = _put(tim_d, j, _rel(db, c), im_d, None, nt)
            else:
                im_d = cells[j]
                ps = [max(1.0, _mround((udb[q] - db[q] + 1) / psz[q])) for q in range(3)]
                pe = [
                    min(float(im_d.shape[q]), ps[q] + math.ceil(udbsz[q] / psz[q]) - 1)
                    for q in range(3)
                ]
                if udb[3] == udb[0] + 1:
                    pe[0] = ps[0]
                pbox = [int(v) - 1 for v in ps] + [int(v) for v in pe]
                im_d = _resize(_crop3(im_d, pbox, nt), udbsz, wd, nt)
                tim_d = _put(tim_d, j, _rel(udb, c), im_d, None, nt)
            minor[j] = False
    # one major tile that covers the others: the batch is that tile
    if np.sum(~minor) == 1 and bool(np.all(cover)):
        if not full:
            tim_f = tim_block[np.newaxis]
        else:
            k = int(np.nonzero(~minor)[0][0])
            tim_f = tim_f[k : k + 1]
        st["num_tiles"] = 1
    st.update(tim_f=tim_f, tim_d=tim_d, minor=minor)


def _in_place_class(ndt: np.dtype) -> bool:
    return ndt in (np.uint16, np.float32)


def _feather_in_place(
    tiles: list, boxes: list[Box], bsz: Sequence[int], dtype: str, src: _Tiles,
    maps: _Maps, bufs: Any, nt: int | None,
) -> np.ndarray | None:  # fmt: skip
    """the feather blend of a batch (not pooled) from the tiles' reads and their maps where they
    lie (``kernels.stitch.feather_blend_tiles``), into the memory kept over the batches: the
    voxels of the stacks that MATLAB's code makes of them. None where that kernel doesn't apply
    (other classes, empty or reversed boxes): the caller makes the stacks"""
    from petakit5d.kernels.stitch import feather_blend_tiles

    ndt = _ndtype(dtype)
    if not _in_place_class(ndt):
        return None
    n = len(tiles)
    c, full = [0] * 6, False
    if n > 1:
        c, full, _ = _overlap_region(boxes, bsz)
    places = []
    for tb, b in zip(tiles, boxes, strict=True):
        t = tb.tile_box
        if not (
            _proper(b, bsz)
            and all(b[q] < b[q + 3] and b[q + 3] - b[q] == t[q + 3] - t[q] for q in range(3))
        ):
            return None
        if n > 1:
            db, dbb = _tile_region(tb, c)
            if not (all(db[q] < db[q + 3] for q in range(3)) and _proper(dbb, maps.size(tb.tile))):
                return None
            places.append(dbb)
    weights: list[tuple] = []
    for j, (tb, dbb) in enumerate(zip(tiles, places, strict=False)):
        if maps.cache:
            d, start = maps.get_whole(tb.tile, nt), dbb[:3]
        else:
            d, at = maps.region(tb.tile, dbb, nt, bufs.nth(bufs.maps, j))
            start = [0, 0, 0] if at is None else at[:3]
        if d.dtype != np.float32:
            return None
        weights.append((d, start))
    parts = []
    alone = n == 1 and list(boxes[0]) == [0, 0, 0, *bsz]
    for j, tb in enumerate(tiles):
        # (a tile that is the whole batch is written from where it is read: the blend's place)
        buf = bufs.whole if alone else bufs.nth(bufs.reads, j)
        if alone:
            a, at = src.read(tb.tile, tb.tile_box, buf, nt), [0, 0, 0]
        else:
            a, at = src.lying(tb.tile, tb.tile_box, buf, nt)
        parts.append((np.ascontiguousarray(_as_class(a, dtype, nt)), at))
    if n == 1:
        if alone:
            return parts[0][0]
        weights = [(np.empty((0, 0, 0), dtype=np.float32), [0, 0, 0])]
    out = bufs.blended(bsz, ndt)
    feather_blend_tiles(parts, boxes, weights, out, c, paste=not full, num_threads=nt)
    return out


def _blend_batch(
    tiles: list,
    bsz: list[int],
    blend_method: str,
    dtype: str,
    src: _Tiles,
    maps: _Maps | None,
    psz: tuple[int, int, int] | None,
    pooled: bool,
    wd: Any,
    bufs: Any,
    nt: int | None,
) -> np.ndarray:
    """the blended batch (``(z, y, x)`` of bsz) of tiles (MATLAB's lines 152-482); ``bufs``: the
    memory reused over the task's batches for the tiles' reads, and, for 'none', 'max', 'mean'
    and 'median', the batch's tiles and the blend (``_BatchBuffers``)"""
    from petakit5d.kernels import stitch as K

    n = len(tiles)
    ndt = _ndtype(dtype)
    boxes: list[Box] = []
    for tb in tiles:
        if tb.batch_box is None or tb.tile_box is None:
            raise StitchBlockError(
                "Unable to perform assignment because the size of the left side is 1-by-6 and "
                "the size of the right side is 1-by-0.",
                "MATLAB:subsassigndimmismatch",
            )
        boxes.append(tb.batch_box)
    feather = blend_method.lower() == "feather"
    full_tile = n == 1 and [boxes[0][q + 3] - boxes[0][q] for q in range(3)] == list(bsz)
    mboxes: list[list[int]] = []
    st: dict[str, Any] = {
        "num_tiles": n,
        "full": False,
        "c": [0, 0, 0, *bsz],
        "dbsz": list(bsz),
        "tim_d": None,
        "tim_block": None,
        "minor": np.zeros(n, dtype=bool),
        "cells": [None] * n,
        "ranges": np.zeros((n, 2)),
    }
    if feather and not pooled:
        nv = _feather_in_place(tiles, boxes, bsz, dtype, src, maps, bufs, nt)  # type: ignore[arg-type]
        if nv is not None:
            return nv
    if feather:
        if n > 1:
            c, full, dbsz = _overlap_region(boxes, bsz)
            st.update(c=c, full=full, dbsz=dbsz)
            tim_d, cells, ranges, _, minor = _feather_weights(
                tiles,
                boxes,
                c,
                dbsz,
                maps,
                psz,
                wd,
                nt,  # type: ignore[arg-type]
                bufs.nth(bufs.maps, 0),
            )
            st.update(tim_d=tim_d, cells=cells, ranges=ranges, minor=minor)
        st["tim_f"] = None if full_tile else np.zeros((n, *st["dbsz"]), dtype=ndt)
        if n > 1 and not st["full"]:
            st["tim_block"] = np.zeros(bsz, dtype=ndt)
    else:
        st["tim_f"] = None if full_tile else bufs.tiles((n, *bsz), ndt, tiles, boxes)
    tile_buf = bufs.read

    c = st["c"]
    for j, tb in enumerate(tiles):
        if feather and n > 2 and pooled and st["minor"][j]:
            continue
        block_j = _as_class(src.read(tb.tile, tb.tile_box, tile_buf, nt), dtype, nt)
        b = boxes[j]
        if feather:
            if n > 1:
                db = _cut(b, c)
                if not st["full"]:
                    from petakit5d.kernels.crop import indexing_3d

                    indexing_3d(st["tim_block"], b, block_j, num_threads=nt)
                    st["tim_f"] = _put(st["tim_f"], j, _rel(db, c), block_j, _rel(db, b), nt)
                else:
                    st["tim_f"] = _put(st["tim_f"], j, b, block_j, None, nt)
                continue
        else:
            # the regions of this tile that other tiles fill, in the batch
            t = tb.tile_box
            for r in tb.regions:
                if r.tile_box is None:
                    raise StitchBlockError(
                        "Arrays have incompatible sizes for this operation.",
                        "MATLAB:sizeDimensionsMustMatch",
                    )
                m = _rel(r.tile_box, t)
                nonempty = [m[q + 3] > m[q] for q in range(3)]
                if any(nonempty[q] and (m[q] < 0 or m[q + 3] > block_j.shape[q]) for q in range(3)):
                    mm = [m[1] + 1, m[2] + 1, m[0] + 1, m[4], m[5], m[3]]
                    sz = [block_j.shape[1], block_j.shape[2], block_j.shape[0]]
                    raise StitchBlockError(
                        f"The overlap region [{' '.join(map(str, mm))}] is outside the region "
                        f"[{' '.join(map(str, sz))}] of tile {tb.tile + 1}."
                    )
                if all(nonempty):
                    mboxes.append([j] + [m[q] + b[q % 3] for q in range(6)])
        if full_tile:
            st["tim_f"] = block_j[np.newaxis]
        else:
            st["tim_f"] = _put(st["tim_f"], j, b, block_j, None, nt)

    if feather and n > 2 and pooled and st["minor"].any():
        _minor_tiles(st, tiles, boxes, src, dtype, wd, psz, nt)  # type: ignore[arg-type]

    if st["num_tiles"] == 1:
        return st["tim_f"][0]
    if blend_method.lower() == "feather":
        if st["full"]:
            nv, mex = K.feather_blending_3d(st["tim_f"], st["tim_d"], num_threads=nt)
        else:
            nv, mex = K.feather_blending_3d(
                st["tim_f"], st["tim_d"], st["tim_block"], c, num_threads=nt
            )
        if not mex and nv.dtype.kind == "f":
            nv = K.replace_nan_with_value(nv, 0, inplace=True, num_threads=nt)
        return nv
    rows = np.asarray(mboxes, dtype=np.float64).reshape(-1, 7)
    return K.tile_blending_3d(
        st["tim_f"], rows, blend_method, num_threads=nt, out=bufs.blend(st["tim_f"], blend_method)
    )


# ---------------------------------------------------------------------------------------------
# the blending task
# ---------------------------------------------------------------------------------------------


def save_block_flag(
    flag_fullname: str,
    batch_inds: Sequence[int],
    mip_boxes: Sequence[Sequence[int]],
    mips: list,
    *,
    block_boxes: Sequence[Sequence[int]] = (),
    block_mips: Sequence[Sequence[np.ndarray]] = (),
    mip_batch_size: Sequence[int] | None = None,
) -> None:
    """the flag of a blending task with the z MIPs of its batches, as processStitchBlock saves
    it: ``batchInds`` (1-based), ``mipBboxes`` (MATLAB's ``[ymin xmin ymax xmax]``, unique rows
    sorted) and ``mips`` (a column cell: per row the max of the batches' MIPs there, in batch
    order), uncompressed (MAT v6 below 2 GB, else v7.3), under a temporary name and moved into
    place. ``mip_boxes`` are our ``(y0, x0, y1, x1)``, ``mips`` ``(y, x)`` images (none: only
    the slabs' MIPs). With ``mip_batch_size`` the flag also has the batches' MIPs for the MIP
    slabs of ``mip_zarr`` as ``tools.mip.save_block_mips`` saves them (``block_boxes``: the
    batches' boxes, ``block_mips``: their ``[z, y, x]`` of ``tools.mip.block_mips``)."""
    from petakit5d.core.ids import get_uuid
    from petakit5d.io import write_mat
    from petakit5d.matlabcompat.reduce import max as mmax

    rows = np.asarray(
        [[b[0] + 1, b[1] + 1, b[2], b[3]] for b in mip_boxes], dtype=np.float64
    ).reshape(-1, 4)
    uniq, ic = np.unique(rows, axis=0, return_inverse=True)
    ic = np.asarray(ic).reshape(-1)
    merged = []
    for x in range(uniq.shape[0]):
        group = [mips[k] for k in range(len(mips)) if ic[k] == x]
        if len(group) == 1:
            merged.append(np.asarray(group[0]))
        else:
            merged.append(np.asarray(mmax(np.stack(group), axis=0)[0]))
    cell = np.empty((len(merged), 1), dtype=object)
    for k, m in enumerate(merged):
        cell[k, 0] = m
    nbytes = sum(int(m.nbytes) + _CELL_HEADER_BYTES for m in merged)
    tmp = f"{flag_fullname[:-4]}_{get_uuid()}.mat"
    # (MATLAB's save writes the variables in the order of its workspace)
    data: dict[str, Any] = {"batchInds": np.asarray(batch_inds, dtype=np.float64) + 1}
    if mips:
        data["mips"] = cell
        data["mipBboxes"] = uniq
    if mip_batch_size is not None:
        from petakit5d.tools.mip import block_mip_variables

        slab_vars, slab_bytes = block_mip_variables(block_boxes, block_mips, mip_batch_size)
        data.update(slab_vars)
        nbytes += slab_bytes
    write_mat(tmp, data, version="6" if nbytes < 2**31 else "7.3", compression=False)
    os.replace(tmp, flag_fullname)


def _tile_fns_from_info(block_info_fullname: str) -> list[str]:
    from petakit5d.core.paths import slash_path
    from petakit5d.io import read_mat

    fns = read_mat(block_info_fullname, ["tileFns"])["tileFns"]
    fns = list(fns.ravel(order="F")) if isinstance(fns, np.ndarray) else list(fns)
    # (with '/', also from a file MATLAB wrote on Windows: F10)
    return [slash_path(str(f)) for f in fns]


def _stitch_block_info_from_matlab(v: Any) -> Any:
    """MATLAB's struct (array) of the batches' tiles as {k: tiles of the task's batch k}"""
    from petakit5d.stitch.blockinfo import tile_blocks_from_matlab

    if v is None or (isinstance(v, np.ndarray) and v.size == 0):
        return None
    return dict(enumerate(tile_blocks_from_matlab(v)))


def _stitch_block_info_to_matlab(v: Any) -> Any:
    from petakit5d.stitch.blockinfo import tile_blocks_to_matlab

    if v is None:
        return None
    return tile_blocks_to_matlab([v[k] for k in sorted(v)])


@register(
    "processStitchBlock",
    Param("batchInds", "@isnumeric", "Batch numbers (0-based) of the task.", convert="index1"),
    Param("BlockInfoFullname", "@(x) ischar(x)", "The block information file (tile paths)."),
    Param("PerBlockInfoFullname", "@(x) ischar(x)", "The task's per-block information file."),
    Param("flagFullname", "@(x) ischar(x)", "Flag file written when all batches are done."),
    Param("stitchFullname", "@(x) ischar(x)", "The stitched zarr (made before), written into."),
    Param(
        "stitchBlockInfo",
        "@(x) isempty(x) || isstruct(x)",
        "The batches' block information (without a per-block file).",
        convert=(_stitch_block_info_from_matlab, _stitch_block_info_to_matlab),
    ),
    Param("tileFns", "@(x) isempty(x) || iscell(x)", "Tile zarr files (without a block file)."),
    Param("Overwrite", "@islogical", "Redo a task whose flag exists."),
    Param("imSize", "@isnumeric", "Size (z, y, x) of the stitched volume.", convert="size_yxz"),
    Param("batchSize", "@isnumeric", "Batch size (z, y, x).", convert="size_yxz"),
    Param(
        "dtype",
        "@ischar",
        "Class of the stitched volume (or its NumPy type).",
        convert="class_name",
    ),
    Param("BlendMethod", "@ischar", "'none', 'max', 'mean', 'median' or 'feather'."),
    Param("BorderSize", "@isnumeric", "Border of the batches (z, y, x).", convert="size_yxz"),
    Param("imdistFullpaths", "@iscell", "Distance maps (feather)."),
    Param("imdistFileIdx", "@isnumeric", "The distance map of each tile.", convert="index1"),
    Param("poolSize", "@isnumeric", "Pooling of the distance maps (z, y, x).", convert="size_yxz"),
    Param("weightDegree", "@isnumeric", "Power of the distance weights (pooled maps)."),
    Param("saveMIP", "@islogical", "Save the batches' z MIPs in the flag."),
    Param(
        "mipBatchSize",
        "@isnumeric",
        "Batch size (z, y, x) of the result's MIP slabs: save the batches' y, x and z MIPs for "
        "them in the flag (empty: none).",
        convert="size_yxz",
        python_only=True,
    ),
    Param(
        "numThreads",
        None,
        "Threads of the kernels, reads and writes (None: the CPUs this process may use).",
        py="num_threads",
        python_only=True,
    ),
    Param(
        "tileMemory",
        "@isscalar",
        "Bytes for the parts of the tiles that several batches of the task need (0: none kept).",
        python_only=True,
    ),
    task="S07",
)
def process_stitch_block(
    batch_inds: Sequence[int],
    block_info_fullname: str,
    per_block_info_fullname: str,
    flag_fullname: str,
    stitch_fullname: str,
    stitch_block_info: Mapping[int, Sequence[Any]] | None = None,
    tile_fns: Sequence[str] | None = None,
    *,
    overwrite: bool = False,
    im_size: Sequence[int] | None = None,
    batch_size: Sequence[int] | None = None,
    dtype: str = "uint16",
    blend_method: str = "feather",
    border_size: Sequence[int] | None = None,
    imdist_fullpaths: Sequence[str] = (),
    imdist_file_idx: Sequence[int] | None = None,
    pool_size: Sequence[int] | None = None,
    weight_degree: float = 10,
    save_mip: bool = False,
    mip_batch_size: Sequence[int] | None = None,
    num_threads: int | None = None,
    tile_memory: float = 0,
) -> list[bool] | None:
    """``processStitchBlock``: blend the batches ``batch_inds`` of the stitched volume (size
    ``im_size``, batches ``batch_size``) into ``stitch_fullname`` and write the task's flag (see
    the module). The batches' tiles come from ``per_block_info_fullname`` (JSON, or ``.mat``),
    else ``stitch_block_info`` (``{k: [TileBlock, ...]}`` for the task's k-th batch, MATLAB's
    struct); the tiles' paths from
    ``block_info_fullname``, else ``tile_fns``. ``mip_batch_size`` (Python-only): the flag also
    gets the y, x and z MIPs of the batches for ``mip_zarr``'s slabs of that batch size.
    ``tile_memory`` (Python-only): the bytes that the parts of the tiles read by several batches
    may take in memory; the result is the same. Tiles without a processed copy (the block
    information file has their sources) are read from the raw ones, and an error is raised if one
    was changed since. Returns the batches' done flags (None if nothing was done)."""
    from petakit5d.jobs.files import exist
    from petakit5d.stitch.blockinfo import read_per_block_info
    from petakit5d.stitch.tile_source import (
        TileSourceError,
        changed,
        sources_from_text,
        sources_in,
    )

    nt = num_threads
    inds = _ints(batch_inds, "batch_inds")
    flag_fullname = os.fspath(flag_fullname)
    flag_path = os.path.dirname(flag_fullname)
    if not os.path.isdir(flag_path):
        print(f"The block directory {flag_path} does not exist, skip the processing!", flush=True)
        return None
    if exist(flag_fullname):
        if overwrite:
            os.remove(flag_fullname)
        else:
            print(
                f"The block files ({inds[0] + 1} - {inds[-1] + 1}) already exist, skip them!",
                flush=True,
            )
            return None
    info: Any = None
    if stitch_block_info is not None:
        info = [list(stitch_block_info.get(k, ())) for k in range(len(inds))]
    if per_block_info_fullname:
        ext = os.path.splitext(os.fspath(per_block_info_fullname))[1]
        if ext in (".mat", ".json"):
            info = read_per_block_info(per_block_info_fullname)
    if block_info_fullname:
        tile_fns = _tile_fns_from_info(os.fspath(block_info_fullname))
    fns: list[Any] = [os.fspath(f) for f in (tile_fns or [])]
    if block_info_fullname:
        fns = sources_from_text(fns, sources_in(os.fspath(block_info_fullname)))
    border = [0, 0, 0] if border_size is None or len(border_size) == 0 else _ints(border_size)
    ims = _ints(im_size, "im_size")
    bs = _ints(batch_size, "batch_size")
    method = str(blend_method)
    feather = method.lower() == "feather"
    pooled = pool_size is not None and len(pool_size) > 0
    psz = _pool_psz(_ints(pool_size)) if pooled else None
    maps = None
    if feather:
        maps = _Maps(
            imdist_fullpaths,
            [] if imdist_file_idx is None else _ints(imdist_file_idx),
            None if pooled else 2 * math.prod(bs),
        )
    b_sub = [-(-a // b) for a, b in zip(ims, bs, strict=True)]
    ndt = _ndtype(dtype)
    mbs = None
    if mip_batch_size is not None and len(mip_batch_size) > 0:
        mbs = _ints(mip_batch_size, "mip_batch_size")
        if len(mbs) != 3 or min(mbs) <= 0:
            raise StitchBlockError(f"mip_batch_size needs 3 sizes above 0, got {mip_batch_size!r}")

    def batch_boxes(bi: int) -> tuple[tuple, list[int], list[int], list[int], list[int]]:
        """a batch's place in the grid, its box in the volume (start, end), its size there and
        its size with the border"""
        sub = _batch_sub(bi, b_sub)
        ob0 = [sub[q] * bs[q] for q in range(3)]
        ob1 = [min(ob0[q] + bs[q], ims[q]) for q in range(3)]
        nbsz = [ob1[q] - ob0[q] for q in range(3)]
        bsz = [min(bs[q], nbsz[q]) for q in range(3)]
        if any(v > 0 for v in border):
            inner = [sub[q] != 0 and sub[q] != b_sub[q] - 1 for q in range(3)]
            bsz = [bsz[q] + border[q] * (inner[q] + 1) for q in range(3)]
        return sub, ob0, ob1, nbsz, bsz

    # per batch its tiles, and the regions of their maps that it reads (as in _blend_batch)
    parts: list[tuple[list, list]] = []
    if maps is not None and not pooled and info is not None:
        for bi, tiles in zip(inds, info, strict=False):
            if any(tb.batch_box is None or tb.tile_box is None for tb in tiles):
                continue
            regions = []
            if len(tiles) > 1:
                c = _overlap_region([tb.batch_box for tb in tiles], batch_boxes(bi)[4])[0]
                regions = [(tb.tile, _tile_region(tb, c)[1]) for tb in tiles]
            parts.append((list(tiles), regions))
        if not maps.cache:
            maps.plan([r for _, rs in parts for r in rs], lambda: _map_memory(bs, dtype))

    src = _Tiles(fns, dtype)
    if (
        tile_memory
        and info is not None
        and not any(tb.batch_box is None or tb.tile_box is None for tiles in info for tb in tiles)
    ):
        reads_of = [[(tb.tile, tb.tile_box) for tb in tiles] for tiles in info[: len(inds)]]
        src.plan(reads_of, _tile_memory(tile_memory, bs, dtype))

    done = [False] * len(inds)
    mips: list[np.ndarray] = []
    mip_boxes: list[tuple[int, int, int, int]] = []
    # the batches' y, x and z MIPs for the MIP slabs (mbs) and their boxes
    slab_mips: list[list[np.ndarray]] = []
    slab_boxes: list[list[int]] = []
    # the batches blended ahead of the one being written, and a set of buffers for each batch in
    # hand, taken in turn (a batch, which may be a buffer's view, is written while the next ones
    # are made in the other sets)
    beside = _write_beside(nt)
    # (more than one of each only where a batch makes no stacks of its tiles, for the memory)
    in_place = feather and not pooled and _in_place_class(ndt)
    ahead = (_AHEAD if in_place else 1) if beside else 0
    writes = _WRITES if beside and in_place and _own_chunks(stitch_fullname, bs, ims) else 1
    most = [min(bs[q], ims[q]) + 2 * border[q] for q in range(3)]
    if in_place and beside and not _fit(parts, src, maps, bs, most, dtype):
        ahead = writes = 1
    bufs = [_BatchBuffers() for _ in range(ahead + writes)]
    # (a batch's reads and maps are done with once it is blended: a set for each blended at a time)
    reads: list[tuple[list, list]] = [([], []) for _ in range(max(ahead, 1))]
    writer = _BatchWriter(stitch_fullname, nt, beside, writes)

    def prepare(i: int) -> tuple:
        """batch i read and blended: the data to write, its box, its z MIP and the slabs' MIPs
        (None each unless asked for) and the seconds it took"""
        t0 = time.perf_counter()
        buf = bufs[i % len(bufs)]
        buf.reads, buf.maps = reads[i % len(reads)]
        sub, ob0, ob1, nbsz, bsz = batch_boxes(inds[i])
        obox = (*ob0, *ob1)
        if info is None or i >= len(info):
            raise StitchBlockError(
                f"Index exceeds the number of array elements. Index must not exceed "
                f"{0 if info is None else len(info)}.",
                "MATLAB:badsubscript",
            )
        tiles = list(info[i])
        mip = three = None
        if not tiles:
            nv = np.zeros(nbsz, dtype=ndt)
            if mbs is not None:
                three = _slab_mips(nv, obox, mbs, dtype, nt)
            if save_mip:
                mip = np.zeros(nbsz[1:], dtype=ndt)
            return nv, obox, mip, three, time.perf_counter() - t0
        # (one tile: of dtype; blended: of dtype, or single for 'mean', 'median' and
        # MATLAB's feather code)
        nv = _blend_batch(tiles, bsz, method, dtype, src, maps, psz, pooled, weight_degree, buf, nt)
        src.blended(i)
        if any(v > 0 for v in border):
            s = [(sub[q] != 0) * border[q] for q in range(3)]
            nv = _crop3(nv, [s[q] for q in range(3)] + [s[q] + nbsz[q] for q in range(3)], nt)
        if list(nv.shape) != nbsz:
            nv = _crop3(nv, [0, 0, 0, *nbsz], nt)
        if mbs is not None:
            # (the y, x and z MIPs of the batch as written, in one pass over it)
            three = _slab_mips(nv, obox, mbs, dtype, nt)
        if save_mip:
            # cast(max(nv_block, [], 3), dtype): the cast keeps the order of values. (Before
            # the write, where MATLAB takes it after: the same values.) The z MIP of the
            # slabs' is the same image where the batch is in one slab batch along z.
            if three is not None and three[0].shape[0] == 1:
                mip = np.ascontiguousarray(three[0].reshape(nbsz[1:]))
            else:
                mip = _as_class(_range_max_z(nv, nt), dtype, nt)
        # (written in the zarr's class, as MATLAB's writezarr casts)
        return np.ascontiguousarray(nv), obox, mip, three, time.perf_counter() - t0

    def take(i: int, made: tuple) -> None:
        """batch i, blended: its MIPs kept, its data written (after the write before it)"""
        data, obox, mip, three, _ = made
        if three is not None:
            slab_mips.append(three)
            slab_boxes.append(list(obox))
        if mip is not None:
            mips.append(mip)
            mip_boxes.append((obox[1], obox[2], obox[4], obox[5]))
        writer.put(i, data, obox)

    try:
        if ahead == 0:
            for i, bi in enumerate(inds):
                print(f"Process batch {bi + 1}... ", end="", flush=True)
                made = prepare(i)
                take(i, made)
                print(f"Elapsed time is {made[4]:f} seconds.", flush=True)
        else:
            _blend_ahead(len(inds), ahead, prepare, take, inds)
        writer.finish()
    finally:
        writer.close()
        for b in bufs:
            b.release()
        reads.clear()
    for i in writer.done:
        done[i] = True
    # (before the flag: the batches are of the tiles the stitching began with)
    what = changed([fns[t] for t in {tb.tile for tiles in info or () for tb in tiles}])
    if what:
        raise TileSourceError(f"{what} while the volume was stitched")

    if all(done):
        print(f"Processing of batches {inds[0] + 1} - {inds[-1] + 1} are done!", flush=True)
        if save_mip or mbs is not None:
            save_block_flag(
                flag_fullname, inds, mip_boxes, mips,
                block_boxes=slab_boxes, block_mips=slab_mips, mip_batch_size=mbs,
            )  # fmt: skip
        else:
            open(flag_fullname, "w").close()
    return done


def _zero_outside(a: np.ndarray, box: Sequence[int]) -> None:
    """a (z, y, x) array set to 0 outside the box (z0, y0, x0, z1, y1, x1) within it"""
    z0, y0, x0, z1, y1, x1 = (int(v) for v in box)
    a[:z0] = 0
    a[z1:] = 0
    a[z0:z1, :y0] = 0
    a[z0:z1, y1:] = 0
    a[z0:z1, y0:y1, :x0] = 0
    a[z0:z1, y0:y1, x1:] = 0


class _BatchBuffers:
    """The memory a blending task reuses over its batches (one set for each batch in hand: the
    one being written and the next): the tiles' reads, and for 'none', 'max', 'mean' and
    'median' the batch's tiles (MATLAB's ``zeros([bsz, numTiles])`` before the tiles go in:
    each tile's part set to 0 outside its box where the tile fills its box, else all of it) and
    the blend (which the kernel writes in full), so a batch takes no new pages but the first."""

    def __init__(self) -> None:
        from petakit5d.io import ReadBuffer
        from petakit5d.io.imagesize import ByteBuffer

        self.read = ReadBuffer()
        self._tiles = ByteBuffer()
        self._blend = ByteBuffer()
        # (feather: the reads of a batch's tiles and of their maps, all of them in hand at once;
        # shared with the batches blended before and after it)
        self.reads: list[Any] = []
        self.maps: list[Any] = []

    def nth(self, bufs: list, j: int) -> Any:
        """the j-th buffer of a list that grows as needed"""
        from petakit5d.io import ReadBuffer

        while len(bufs) <= j:
            bufs.append(ReadBuffer())
        return bufs[j]

    @property
    def whole(self) -> Any:
        """the blend's place as the buffer of a read (a tile that is the batch)"""
        return self._blend

    def blended(self, shape: Sequence[int], dtype: np.dtype) -> np.ndarray:
        """the place of a feather blend, which the kernel writes in full"""
        return self._blend.view(shape, dtype)

    def tiles(self, shape: Sequence[int], dtype: np.dtype, tiles: list, boxes: list) -> np.ndarray:
        """the batch's tiles ``(t, z, y, x)``, 0 where the tiles' reads won't go"""
        a = self._tiles.view(shape, dtype)
        bsz = list(shape[1:])
        for j, (tb, b) in enumerate(zip(tiles, boxes, strict=True)):
            t = tb.tile_box
            ext = [b[q + 3] - b[q] for q in range(3)]
            if t is not None and _proper(b, bsz) and ext == [t[q + 3] - t[q] for q in range(3)]:
                _zero_outside(a[j], b)
            else:
                a[j] = 0
        return a

    def blend(self, tim_f: np.ndarray, method: str) -> np.ndarray | None:
        """the blend's place in the kept memory (the kernel's classes; else None: a new one)"""
        if tim_f.dtype not in (np.uint8, np.uint16, np.float32) or tim_f.ndim != 4:
            return None
        cls = tim_f.dtype if method in ("none", "max") else np.dtype(np.float32)
        return self._blend.view(tim_f.shape[1:], cls)

    def release(self) -> None:
        self.reads, self.maps = [], []
        for b in (self.read, self._tiles, self._blend):
            b.release()


def _fit(
    parts: list, src: _Tiles, maps: Any, batch_size: Sequence[int], size: Sequence[int],
    dtype: str,
) -> bool:  # fmt: skip
    """whether batches blended side by side fit in memory: for each batch blended at a time its
    tiles' reads (cast: twice) and its regions of maps that are not in memory, for each batch in
    hand its blend (of at most ``size`` voxels), in half of the memory the task asks for (the rest
    is for the reads' and writes' own buffers) and what the kept maps leave of theirs
    (``_map_memory``, 0 where memory is short). A task killed for its memory costs more than the
    time that this saves. The kept parts of the tiles have memory of their own"""

    def voxels(b: Sequence[int]) -> int:
        return math.prod(max(0, b[q + 3] - b[q]) for q in range(3))

    first = next((tiles[0].tile for tiles, _ in parts if tiles), None)
    if first is None:
        return True
    ndt = _ndtype(dtype)
    try:
        cls = src.dtype_of(first)
    except (OSError, ValueError, KeyError, IndexError):
        # (the batch raises the error)
        return False
    voxel = cls.itemsize + (0 if cls == ndt else ndt.itemsize)
    reads = max(
        voxel * sum(voxels(tb.tile_box) for tb in tiles if tb.tile not in src.kept)
        + sum(4 * voxels(b) for t, b in regions if not maps.in_memory(t, b))
        for tiles, regions in parts
    )
    need = _AHEAD * reads + (_AHEAD + _WRITES) * math.prod(size) * ndt.itemsize
    half = 10 * math.prod(batch_size) * ndt.itemsize
    kept = sum(4 * voxels(u) for u in maps.kept.values())
    return need <= half or need <= half + _map_memory(batch_size, dtype) - kept


def _own_chunks(path: str, batch_size: Sequence[int], im_size: Sequence[int]) -> bool:
    """whether no two batches share a chunk (or shard) of the stitched zarr: only then may two
    be written at the same time"""
    from petakit5d.io import get_zarr_info

    try:
        zi = get_zarr_info(path)
    except (OSError, ValueError, KeyError):
        return False
    chunk = [1] * (3 - len(zi.block_size)) + [int(v) for v in zi.block_size]
    return zi.axes == "zyx" and all(
        batch_size[q] % chunk[q] == 0 or batch_size[q] >= im_size[q] for q in range(3)
    )


def _blend_ahead(
    n: int, ahead: int, prepare: Callable[[int], tuple], take: Callable[[int, tuple], None],
    inds: Sequence[int],
) -> None:  # fmt: skip
    """``take(i, prepare(i))`` for the n batches in order, up to ``ahead`` of them prepared at a
    time, each in a thread of its own (a batch has few chunks: its reads and its write alone
    leave CPUs idle). Batch i starts after ``take`` of batch ``i - ahead``. An error ends the
    loop at its batch, once the batches in hand are done."""
    from collections import deque
    from concurrent.futures import Future, ThreadPoolExecutor

    waiting: deque[tuple[int, Future]] = deque()

    def first() -> None:
        i, f = waiting.popleft()
        made = f.result()
        take(i, made)
        print(f"Process batch {inds[i] + 1}... Elapsed time is {made[4]:f} seconds.", flush=True)

    with ThreadPoolExecutor(ahead, thread_name_prefix="petakit5d-stitch") as pool:
        try:
            for i in range(n):
                if len(waiting) == ahead:
                    first()
                waiting.append((i, pool.submit(prepare, i)))
            while waiting:
                first()
        finally:
            for _, f in waiting:
                f.cancel()


def _write_beside(nt: int | None) -> bool:
    """whether the batches are written beside the next batch's blending: with more than one
    CPU (with one, the write and the blending would share it)"""
    from petakit5d.core.threads import resolve_threads

    return resolve_threads(nt) > 1


class _BatchWriter:
    """The batches' writes into the stitched zarr. ``beside``: in threads of their own while the
    next batches are blended (the reads and the blending of a batch overlap the writes of those
    before; MATLAB's loop does one after the other), up to ``at_once`` in flight, begun in the
    batches' order, an error raised at the next batch that waits for the write or at ``finish``;
    else each in this thread, in turn. ``done``: the batches written."""

    def __init__(self, path: str, nt: int | None, beside: bool = True, at_once: int = 1) -> None:
        self.path, self.nt, self.at_once = path, nt, at_once
        self.pool: Any = None
        if beside:
            from concurrent.futures import ThreadPoolExecutor

            self.pool = ThreadPoolExecutor(
                max_workers=at_once, thread_name_prefix="petakit5d-stitch"
            )
        self.pending: list[tuple[int, Any]] = []
        self.done: list[int] = []

    def put(self, i: int, data: np.ndarray, box: Sequence[int]) -> None:
        """write batch i's data into its box, once fewer than ``at_once`` writes are in flight"""
        from petakit5d.io import write_zarr

        self._wait(self.at_once - 1)
        if self.pool is None:
            write_zarr(data, self.path, bbox=box, create=False, num_threads=self.nt)
            self.done.append(i)
            return
        fut = self.pool.submit(
            write_zarr, data, self.path, bbox=box, create=False, num_threads=self.nt
        )
        self.pending.append((i, fut))

    def _wait(self, n: int) -> None:
        """wait for the oldest writes until n are in flight (an error is raised here)"""
        while len(self.pending) > n:
            i, fut = self.pending.pop(0)
            fut.result()
            self.done.append(i)

    def finish(self) -> None:
        """wait for the writes in flight (their error is raised here)"""
        self._wait(0)

    def close(self) -> None:
        """wait for the writes in flight, without raising their errors (after another one)"""
        self.pending = []
        if self.pool is not None:
            self.pool.shutdown(wait=True)


# ---------------------------------------------------------------------------------------------
# the MIPs of the blending tasks
# ---------------------------------------------------------------------------------------------


def merge_block_mips(
    flag_fullpaths: Sequence[str], im_size: Sequence[int], dtype: str
) -> np.ndarray | None:
    """``stitch_merge_block_mips``: the z MIP (``(y, x)``) of a stitched volume of ``im_size``
    (``(z, y, x)``) merged from the MIPs its blending tasks saved in their flags (``max`` with
    the image so far, which starts at NaN for single and double and at the class's smallest
    value otherwise, flag by flag and box by box); None (the caller computes the MIP from the
    volume) if a flag can't be read or has no MIPs."""
    from petakit5d.core import dtypes
    from petakit5d.core.arrays import from_matlab
    from petakit5d.io import read_mat
    from petakit5d.matlabcompat.reduce import maximum

    ims = _ints(im_size, "im_size")
    ndt = _ndtype(dtype)
    if dtype in ("single", "double"):
        mip = np.full(ims[1:3], dtypes.NAN, dtype=ndt)
    else:
        mip = np.full(ims[1:3], dtypes.intmin(dtype), dtype=ndt)
    for fn in flag_fullpaths:
        # (only the z MIPs: a flag may also hold the MIPs of the slabs; a flag without them
        # warns)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                a = read_mat(os.fspath(fn), ["mips", "mipBboxes"])
            except Exception:
                a = {}
        if "mips" not in a or "mipBboxes" not in a:
            return None
        items = a["mips"]
        items = list(items.ravel(order="F")) if isinstance(items, np.ndarray) else list(items)
        boxes = np.asarray(a["mipBboxes"], dtype=np.float64).reshape(-1, 4)
        for b in range(len(items)):
            y0, x0, y1, x1 = (int(v) for v in boxes[b])
            m = from_matlab(np.asarray(items[b]))
            region = mip[y0 - 1 : y1, x0 - 1 : x1]
            region[...] = maximum(region, m.reshape(region.shape))
    return mip


def mip_memory(cluster_mode: bool, config_file: str = "") -> float:
    """``stitch_mip_memory``: the memory (GB) the frame measures the stitched volume against for
    its MIPs: this process's, and for a stitching job of the cluster (``cluster_mode`` in a
    Slurm job) at least the largest job of the config (``maxCPUNum`` x ``memPerCPU``, else 24 x
    20.9)."""
    from petakit5d.core.memory import get_system_memory
    from petakit5d.jobs.config import cluster_config_value

    mem = get_system_memory()
    if cluster_mode and os.environ.get("SLURM_JOB_ID"):
        job = float(cluster_config_value(config_file, "maxCPUNum", 24)) * float(
            cluster_config_value(config_file, "memPerCPU", 20.9)
        )
        mem = job if math.isnan(mem) else max(mem, job)
    return mem


def in_process(
    num_batches: float,
    batch_size: Sequence[int],
    dtype: str,
    blend_method: str,
    im_sizes,
    parse_cluster: bool,
    config_file: str = "",
) -> bool:
    """``stitch_in_process``: whether the frame stitches a volume of ``num_batches`` batches in
    its own process instead of with jobs: fewer than 30 batches whose batches (20 B per voxel of
    a batch of ``dtype``) and, with feather blending, distance maps (40 B per voxel of the
    largest tile, ``im_sizes`` ``(n, 3)``) fit this process (``master_task_fits``); without the
    cluster always (below 30 batches)."""
    from petakit5d.core.arrays import data_type_to_byte_number
    from petakit5d.jobs.config import cluster_config_value
    from petakit5d.jobs.coordinator import master_task_fits

    if not num_batches < 30:
        return False
    mem = math.prod(float(v) for v in batch_size) * data_type_to_byte_number(dtype) / 2**30 * 20
    if blend_method.lower() == "feather":
        s = np.asarray(im_sizes, dtype=np.float64).reshape(-1, 3)
        mem = max(mem, float(np.max(np.prod(s, axis=1))) * 4 / 2**30 * 10)
    if not parse_cluster:
        return True
    return master_task_fits(
        mem,
        1,
        cluster_config_value(config_file, "memPerCPU", 20.9),
        cluster_config_value(config_file, "maxCPUNum", 24),
        1,
    )


# ---------------------------------------------------------------------------------------------
# separate tiles
# ---------------------------------------------------------------------------------------------


def process_separate_tiles(
    zarr_fullpaths: Sequence[str],
    stitch_path: str,
    st_indices,
    p_im_sz: Sequence[int],
    *,
    overwrite: bool = False,
    save_mip: bool = True,
    batch_size: Sequence[int] = (1024, 1024, 1024),
    block_size: Sequence[int] = (256, 256, 256),
    parse_cluster: bool = True,
    master_compute: bool = True,
    cpus_per_task: float = 1,
    uuid: str = "",
    debug: bool = False,
    mcc_mode: bool = False,
    config_file: str = "",
) -> list[bool]:
    """``processStitchSeparteTiles``: each tile on its own canvas of the stitched size
    ``p_im_sz`` (``(z, y, x)``) at its place (``st_indices``: the tiles' 0-based voxel offsets in
    x, y, z), as ``<stitch_path>/<tile name>``: a crop of the tile with the canvas' box (from
    ``-offset``, padded; MATLAB's data order [2, 1, 3] is assumed) by ``tools.crop.crop_zarr``
    tasks through the job framework, with MIPs, retried twice with twice the CPUs and memory.
    Returns the tasks' done flags."""
    from petakit5d.core.arrays import data_type_to_byte_number
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import fileparts
    from petakit5d.io import get_image_dtype
    from petakit5d.jobs import framework
    from petakit5d.jobs.tasks import Task
    from petakit5d.tools.crop import crop_zarr

    del overwrite, debug
    if not uuid:
        uuid = get_uuid()
    fns = [os.fspath(f) for f in zarr_fullpaths]
    st = np.asarray(st_indices, dtype=np.float64).reshape(-1, 3)
    psz = _ints(p_im_sz, "p_im_sz")
    outs, tasks = [], []
    for f, fn in enumerate(fns):
        _, name, ext = fileparts(fn)
        out = f"{stitch_path}/{name}{ext}"
        outs.append(out)
        # (z, y, x) start: minus the offset in z, y, x
        start = [-int(st[f, 2]), -int(st[f, 1]), -int(st[f, 0])]
        box = start + [start[q] + psz[q] for q in range(3)]
        tasks.append(
            Task.of(
                crop_zarr,
                fn,
                out,
                box,
                pad=True,
                batch_size=[int(v) for v in batch_size],
                block_size=[int(v) for v in block_size],
                save_mip=bool(save_mip),
                parse_cluster=bool(parse_cluster),
                parse_parfor=False,
                master_compute=bool(master_compute),
                cpus_per_task=cpus_per_task,
                uuid=uuid,
                mcc_mode=bool(mcc_mode),
                config_file=config_file,
            )
        )
    dtype = get_image_dtype(fns[0])
    mem = math.prod(int(v) for v in batch_size) * data_type_to_byte_number(dtype) / 1024**3 * 10
    done = [False]
    for i in range(3):
        if not all(done):
            done = framework.run_tasks(
                fns,
                outs,
                tasks,
                cpus_per_task=cpus_per_task * 2**i,
                mem_allocate=mem * 2**i,
                max_trial_num=2,
                master_compute=bool(master_compute),
                parse_cluster=bool(parse_cluster),
                mcc_mode=mcc_mode,
                config_file=config_file,
            )
    return done
