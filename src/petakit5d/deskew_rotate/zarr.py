"""Deskew and rotation of large zarr files in blocks (``XR_deskewRotateZarr``,
``XR_deskewRotateBlock``) and the boxes of MIP masks (``XR_getDeskeRotateBoxesFromMasks``).

``deskew_rotate_zarr`` splits the combined deskew/rotation of one zarr file (sample scan only)
into batches of output rows along y, each across the whole x and z, with one more input row on
each side (MATLAB's borders). ``deskew_rotate_block`` tasks run through the job framework: each
reads its batches' input rows, deskews and rotates them with ``deskew_rotate_volume`` on the
output box of the batch, writes them into the temporary result ``<DSR>/<name>.zarr_<id>``
and saves its flag ``<DSR>/zarr_flag/<name>_<id>/blocks_<i>_<j>.mat`` (``<id>``: the ``uuid`` and a
digest of the settings, ``jobs.resume``; with the MIPs of its blocks, for ``tools.mip.mip_zarr`` to
merge into the MIP slabs instead of reading the result again). Then the MIPs
``<DSR>/MIPs/<name>_MIP_{y,x,z}.tif``, and last the one rename that publishes the result: the job
framework counts a file as done once its result exists.

A call records its writer (``jobs.writers``): it waits for a live writer of another call of
the same result instead of making it a second time, keeps a result another writer published
(before or during its MIPs) and removes its own temporary result; its blocks skip their work
once its writer has ended (a cancelled job). Without all blocks done nothing is published.

With MIP masks (``mask_fullpaths``: the xy, xz and yz MIPs of a mask), the input box and the
output region come from the masks (``deskew_rotate_boxes_from_masks``): the mask's box with a
border, and the deskewed and rotated y MIP's box with a border.

Arrays are ``(z, y, x)``, boxes ``(z0, y0, x0, z1, y1, x1)``, 0-based, end-exclusive; sizes
``(z, y, x)``; ``resample_factor`` ``(z, y, x)`` (``deskew_rotate_volume``'s; one value, or
``(z, xy)``, completed to three as ``deskew_rotate_file`` completes it). The batch and block
geometry is computed in MATLAB's numbers (``[y x z]``, 1-based) as MATLAB computes it and
converted at the end, so that the batches, their borders and the tasks are MATLAB's. Each block
runs the deskew kernels on MATLAB's layout (``deskew_rotate_volume_matlab_layout``) and is
written from it: the output voxels are MATLAB's.

- With ``flip_zstack`` each batch is flipped along z after its read (a batch has the whole z
  range of the input box), and the masks' y MIP after its crop, as ``XR_deskewRotateFrame``
  flips after the crop.
- ``parse_parfor`` without a cluster runs the tasks on a local pool of 12 workers, at most the
  CPUs the process may use (``matlab_parfor_generic_computing_wrapper`` with ``nworker`` 12, as
  ``XR_crop_zarr`` and ``XR_MIP_zarr`` run theirs, which takes at most the local profile's
  workers, the cores of the machine or job).

With a resample factor along y whose batches' own grids are off the whole result's (each
batch's deskew and rotation centres its rows), the batches resample on the result's grid
(``deskew_rotate_volume``'s ``batch_rows``; the blocks get the input region's rows,
``input_rows``): each batch keeps its number of input rows (more where the interpolation needs
them), placed over the rows the result's grid needs for its output rows (a margin of 1, 2 for
cubic), within the region; the last batch gets two copies of the region's last row past it where
a result row samples that row exactly (``imwarp`` takes a sample past it by its last bit as
outside). Where the batches' grids lie on the result's (or ``ry`` is 1), nothing changes.

uint16 batches (of native files and MATLAB's; uint16 result, the deskew kernels) are computed,
projected and written in parts (``_part_boxes``): layers of whole chunks along z, each only as wide
along x as the slanted scan reaches there. The rest of the result is zero, and in a sparse result
nothing is computed or written there; the memory held is one layer's instead of the batch's. The
files are those of whole batches, which all others stay (with ``gpu_job`` too).

With ``gpu_job`` (Python only, off by default) the blocks run on a GPU (``deskew_rotate.gpu``): the
same voxels, metadata and MIPs.

MATLAB quirks kept: ``overwrite``, ``crop``, ``dsr_combined`` and ``save_zarr`` are accepted and
not used (the result is always the combined deskew and rotation in zarr, and an existing result
is never made again).
"""

from __future__ import annotations

import itertools
import math
import os
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from petakit5d.params import Param, register

__all__ = [
    "DeskewRotateZarrError",
    "deskew_rotate_block",
    "deskew_rotate_boxes_from_masks",
    "deskew_rotate_zarr",
    "large_file_geometry",
]

_INTERP = "@(x) any(strcmpi(x, {'cubic', 'linear'}))"
# a layer of a batch has at least this many chunks per writer thread
_LAYER_CHUNKS = 4
_OBJECTIVE = "Currently objective scan is not supported for large scale deskew/rotation!\\n"


class DeskewRotateZarrError(RuntimeError):
    """An error MATLAB raises here; ``identifier`` is its error id (empty for ``error(msg)``)."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


def _logical(x: Any) -> bool:
    return bool(np.asarray(x).reshape(-1)[0]) if np.size(x) else False


def _toc(t0: float) -> None:
    print(f"Elapsed time is {time.perf_counter() - t0:f} seconds.", flush=True)


def _mround(x: float) -> float:
    """MATLAB's round of a double (half away from zero)"""
    from petakit5d.deskew_rotate.geometry import _round

    return _round(float(x))


def _resample_matlab(resample_factor: Any) -> list[float] | None:
    """the MATLAB vector of a resample factor (``[x y z]``, ``[xy z]`` or one value), None for
    none"""
    if resample_factor is None or np.size(resample_factor) == 0:
        return None
    from petakit5d.params.kinds import get_kind

    v = np.asarray(resample_factor, dtype=np.float64).reshape(-1)
    if v.size == 1:
        return [float(v[0])]
    return [float(x) for x in get_kind("resample_xyz").to_matlab(tuple(v.tolist()))]


def _rs_xyz(rs: Sequence[float] | None) -> list[float]:
    """MATLAB's ``rs = [ones(1, 4 - numel(rs)) * rs(1), rs(2 : end)]`` of a resample factor
    (``[x y z]``, ``[xy z]`` or one value; ``XR_deskewRotateFrame``'s completion): ``[x y z]``,
    ``[1, 1, 1]`` if empty"""
    if rs is None or not len(rs):
        return [1.0, 1.0, 1.0]
    v = [float(x) for x in rs]
    return [v[0]] * max(0, 4 - len(v)) + v[1:]


# ---------------------------------------------------------------------------------------------
# XR_getDeskeRotateBoxesFromMasks
# ---------------------------------------------------------------------------------------------


def _read_mask(path: str) -> np.ndarray:
    from petakit5d.io import read_tiff, read_zarr
    from petakit5d.jobs.files import fileparts

    ext = fileparts(path)[2]
    if ext in (".tif", ".tiff"):
        im = read_tiff(path)
    elif ext == ".zarr":
        im = read_zarr(path)
    else:
        raise DeskewRotateZarrError(
            "Unrecognized function or variable 'im'.", "MATLAB:UndefinedFunction"
        )
    im = np.asarray(im)
    # (a MIP is an image; MATLAB's 2D indexing of a volume would take its first slice's view)
    return im if im.ndim == 2 else im.reshape(im.shape[-2:]) if im.shape[0] == 1 else im[0]


def _box2_matlab(im: np.ndarray) -> list[int]:
    """``getImageBoundingBox`` of an image in MATLAB's values ``[r0 c0 r1 c1]``"""
    from petakit5d.io import get_image_bounding_box

    b = get_image_bounding_box(im)
    if not b:
        raise DeskewRotateZarrError(
            "Unable to perform assignment because the size of the left side is 1-by-4 and the "
            "size of the right side is 0-by-0.",
            "MATLAB:subsassigndimmismatch",
        )
    return [b[0] + 1, b[1] + 1, b[2], b[3]]


def deskew_rotate_boxes_from_masks(
    mask_fullpaths: Sequence[str],
    border_size: Sequence[int],
    xy_pixel_size: float,
    dz: float,
    skew_angle: float,
    reverse: bool,
    resample: Sequence[float] | None = None,
    input_bbox: Sequence[int] | None = None,
    flip_zstack: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray]:
    """``XR_getDeskeRotateBoxesFromMasks``: the input box and the output region of a large-file
    deskew/rotation from the MIPs of a mask (``mask_fullpaths``: the z, y and x MIP files, in
    MATLAB's orientation: ``ny x nx``, ``nx x nz`` and ``ny x nz``).

    The input box is the mask's box (from the three MIPs) widened by ``border_size`` (``(z, y,
    x)``) within ``input_bbox`` (None: the whole image). The output region: the box of the y
    MIP's crop (flipped along z with ``flip_zstack``, as the data is flipped after its crop)
    deskewed and rotated as a volume of one row, resampled along x and z, widened by the
    border, and all rows of the input box resampled along y. ``resample``: MATLAB's vector as
    ``deskew_rotate_zarr`` passes it (``[x y z]``, ``[xy z]`` or one value; None: none).

    Returns the input box, the output region (Python boxes of the image and of the full
    result) and the deskewed y MIP (MATLAB's ``nx x nz`` image).
    """
    from petakit5d.core import dtypes
    from petakit5d.deskew_rotate.volume import deskew_rotate_volume

    bd = [int(v) for v in np.asarray(border_size).reshape(-1)]
    bd_yxz = [bd[1], bd[2], bd[0]]
    boxes = []
    sz = [0, 0, 0]
    im_y = None
    for i in range(3):
        im = _read_mask(os.fspath(mask_fullpaths[i]))
        boxes.append(_box2_matlab(im))
        if i == 0:
            sz[0], sz[1] = int(im.shape[0]), int(im.shape[1])
        elif i == 1:
            sz[2] = int(im.shape[1])
            im_y = im
    b1, b2, b3 = boxes
    bbox = [
        min(b1[0], b3[0]),
        min(b1[1], b2[0]),
        min(b2[1], b3[1]),
        max(b1[2], b3[2]),
        max(b1[3], b2[2]),
        max(b2[3], b3[3]),
    ]
    if input_bbox is None or np.size(input_bbox) == 0:
        in_m = [1, 1, 1, *sz]
    else:
        from petakit5d.core.bbox import box_to_matlab

        in_m = [int(v) for v in box_to_matlab(tuple(int(v) for v in input_bbox))]
    in_box = [max(in_m[k], bbox[k] - bd_yxz[k]) for k in range(3)] + [
        min(in_m[k + 3], bbox[k + 3] + bd_yxz[k]) for k in range(3)
    ]
    crop = np.asarray(im_y)[in_box[1] - 1 : in_box[4], in_box[2] - 1 : in_box[5]]
    if _logical(flip_zstack):
        # flip(im_y, 2): the image's columns are z
        crop = crop[:, ::-1]
    # permute(im_y, [3, 1, 2]): a volume of one row, x along the crop's rows, z its columns
    frame = np.ascontiguousarray(dtypes.to_class(crop, "uint16").T[:, np.newaxis, :])
    # the MIP along y has one row: resampled along x and z here, the output rows are the input
    # rows resampled along y
    rs = [1.0, 1.0, 1.0]
    rsy = 1.0
    if resample is not None and len(resample):
        rs_in = _rs_xyz(resample)
        rs[0], rs[2], rsy = rs_in[0], rs_in[2], rs_in[1]
    dsr = deskew_rotate_volume(
        frame,
        skew_angle,
        dz,
        xy_pixel_size,
        reverse=reverse,
        bbox=None,
        objective_scan=False,
        resample_factor=(rs[2], rs[1], rs[0]),
        interp_method="linear",
        x_step_thresh=2,
        save_16bit=all(r == 1 for r in rs),
    )
    # squeeze: MATLAB's nx x nz image
    dsr2 = np.ascontiguousarray(dsr[:, 0, :].T)
    ob = _box2_matlab(dsr2)
    out_m = [
        1,
        max(1, ob[0] - bd_yxz[1]),
        max(1, ob[1] - bd_yxz[2]),
        int(_mround((in_box[3] - in_box[0] + 1) / rsy)),
        min(dsr2.shape[0], ob[2] + bd_yxz[1]),
        min(dsr2.shape[1], ob[3] + bd_yxz[2]),
    ]
    from petakit5d.core.bbox import box_from_matlab

    return tuple(box_from_matlab(in_box)), tuple(box_from_matlab(out_m)), dsr2


# ---------------------------------------------------------------------------------------------
# XR_deskewRotateBlock
# ---------------------------------------------------------------------------------------------


def _flip_z_in_place(a: np.ndarray) -> None:
    """MATLAB's ``flip(a, 3)`` of a (z, y, x) array, its z planes swapped in place"""
    nz = a.shape[0]
    if nz < 2:
        return
    tmp = np.empty(a.shape[1:], dtype=a.dtype)
    for k in range(nz // 2):
        tmp[...] = a[k]
        a[k] = a[nz - 1 - k]
        a[nz - 1 - k] = tmp


def _block_mips_zxy(out_zxy: np.ndarray, box: Sequence[int], mbs: Sequence[int], dtype: str):
    """``MIP_zarr_block_mips`` of a block in MATLAB's layout (``(z, x, y)`` C): the MIPs of the
    ``(z, y, x)`` block, from the layout itself (a maximum does not depend on the order of its
    values), the MIP planes turned back"""
    from petakit5d.tools.mip import block_mips

    b = [int(v) for v in box]
    m = [int(v) for v in mbs]
    zb, xb, yb = block_mips(
        out_zxy, (b[0], b[2], b[1], b[3], b[5], b[4]), (m[0], m[2], m[1]), dtype
    )
    # (z, x, y) parts -> (z, y, x): the z MIP (p, x, y), the y MIP (z, x, p), the x MIP (z, p, y)
    return [
        np.ascontiguousarray(np.swapaxes(zb, 1, 2)),
        np.ascontiguousarray(np.swapaxes(yb, 1, 2)),
        np.ascontiguousarray(np.swapaxes(xb, 1, 2)),
    ]


def _kernel_geometry(
    shape: tuple[int, int, int],
    angle: float,
    dz: float,
    px: float,
    reverse: bool,
    resample_factor: Any,
    interp_method: Any,
) -> Any:
    """The geometry of a batch of ``shape`` ``(z, y, x)`` if the deskew kernels compute its
    result, else None"""
    from petakit5d.deskew_rotate.geometry import deskew_rotate_geometry

    if not isinstance(interp_method, str):
        return None
    try:
        g = deskew_rotate_geometry(
            shape,
            float(angle),
            float(dz),
            float(px),
            reverse=reverse,
            objective_scan=False,
            resample_factor=resample_factor,
            interp_method=interp_method,
        )
    except (ValueError, IndexError):
        return None
    # (the fused kernel takes inputs at least ceil(x step) + 2 wide; MATLAB's code the others)
    if not g.use_fast_method or (g.do_interp and shape[2] < math.ceil(g.x_step) + 2):
        return None
    return g


def _part_boxes(
    box: Sequence[int],
    dsr_box: Sequence[int],
    tmat: np.ndarray,
    nz: int,
    chunk: Sequence[int],
    num_threads: int,
    most: int | None = None,
) -> list[list[int]]:
    """The boxes a batch's region ``box`` of the result zarr is computed and written in: layers
    of whole chunks along z, each with the chunks along x its data can reach (a layer without
    data has an empty box). All outside them is zero.

    A result voxel ``(z, x)`` (in the full result: ``dsr_box`` is the region there) samples the
    grid slice ``t = tmat[2, 1] x + tmat[2, 2] z + tmat[2, 3]`` and is zero unless ``0 <= t <= nz
    - 1``; the range is taken two slices wider, so rounding doesn't matter. A layer takes enough
    chunks to keep the writer's threads busy, but no more than ``most`` voxels at the batch's full
    width (at least one chunk along z): the memory estimate counts that."""
    a, b, c = (float(tmat[2, k]) for k in (1, 2, 3))
    z0, y0, x0, z1, y1, x1 = (int(v) for v in box)
    cz, cy, cx = (int(v) for v in chunk)
    dz, dx = int(dsr_box[0]) - z0, int(dsr_box[2]) - x0

    def layers(step: int) -> list[list[int]]:
        out = []
        for lo in range(z0 // step * step, z1, step):
            zs = [max(lo, z0), min(lo + step, z1)]
            t = [b * (zs[0] + dz) + c, b * (zs[1] - 1 + dz) + c]
            lo_x, hi_x = x0, x1
            if a != 0:
                r = sorted(((-2 - max(t)) / a, (nz + 1 - min(t)) / a))
                lo_x = max(x0, math.floor(min(max(r[0] - dx, x0), x1)) // cx * cx)
                hi_x = min(x1, -(-(math.floor(min(max(r[1] - dx, x0), x1)) + 1) // cx) * cx)
            out.append([zs[0], y0, lo_x, zs[1], y1, max(lo_x, hi_x)])
        return out

    one = layers(cz)
    rows = -(-y1 // cy) - y0 // cy
    chunks = rows * sum(-(-p[5] // cx) - p[2] // cx for p in one if p[5] > p[2])
    n = math.ceil(_LAYER_CHUNKS * num_threads * len(one) / max(1, chunks))
    if most is not None:
        n = min(n, most // max(1, cz * (y1 - y0) * (x1 - x0)))
    return one if n <= 1 else layers(n * cz)


def _in_parts(zarr_fullpath: str, save_16bit: bool, use_gpu: bool, rows: Any) -> bool:
    """Whether a file's batches may be done in parts (``by_parts`` of ``deskew_rotate_block``): a
    uint16 volume (of either layout), a uint16 result, no grid of the region's (``rows``), not
    with ``use_gpu`` (the batches left to the CPU stay whole)"""
    from petakit5d.io import get_image_dtype
    from petakit5d.io.imagesize import zarr_meta

    if use_gpu or not save_16bit or rows is not None:
        return False
    meta = zarr_meta(zarr_fullpath)
    return get_image_dtype(zarr_fullpath, True) == "uint16" and len(meta["shape"]) == 3


def _holds_chunks(path: str, boxes: Sequence[Sequence[int]]) -> bool:
    """Whether the zarr ``path`` may hold chunk files in one of ``boxes`` (an earlier try's)"""
    from petakit5d.io.imagesize import zarr_meta

    meta = zarr_meta(path)
    if "chunks" not in meta or any(meta.get("subfolders") or ()):
        return True
    flat = meta.get("dimension_separator", ".") == "."
    listed: dict[str, set[str]] = {}

    def holds(folder: str, name: str) -> bool:
        if folder not in listed:
            try:
                listed[folder] = set(os.listdir(folder))
            except FileNotFoundError:
                listed[folder] = set()
        return name in listed[folder]

    for box in boxes:
        z, y, x = (
            range(int(box[k]) // int(c), -(-int(box[k + 3]) // int(c)))
            for k, c in enumerate(meta["chunks"])
        )
        for a, b, c in itertools.product(z, y, x):
            if holds(path, f"{a}.{b}.{c}") if flat else holds(f"{path}/{a}/{b}", str(c)):
                return True
    return False


class _BlockMips:
    """The MIPs ``[z, y, x]`` of a block (``tools.mip.block_mips``) from those of its parts, zero
    where there is none"""

    def __init__(self, box: Sequence[int], mbs: Sequence[int], dtype: str):
        self._box, self._mbs, self._dtype = [int(v) for v in box], [int(v) for v in mbs], dtype
        b, m = self._box, self._mbs
        size = [b[k + 3] - b[k] for k in range(3)]
        self.mips = []
        for k in range(3):
            s = list(size)
            s[k] = -(-b[k + 3] // m[k]) - b[k] // m[k]
            self.mips.append(np.zeros(s, dtype=dtype))

    def add(self, part_zxy: np.ndarray, box: Sequence[int]) -> None:
        b, m = self._box, self._mbs
        for k, p in enumerate(_block_mips_zxy(part_zxy, box, m, self._dtype)):
            at = [box[q] // m[q] - b[q] // m[q] if q == k else box[q] - b[q] for q in range(3)]
            v = self.mips[k][tuple(slice(s, s + n) for s, n in zip(at, p.shape, strict=True))]
            np.maximum(v, p, out=v)


def _kernel_out(
    kept: np.ndarray | None,
    in_zxy: np.ndarray,
    box: Sequence[int],
    angle: float,
    dz: float,
    px: float,
    *,
    reverse: bool,
    resample_factor: Any,
    save_16bit: bool,
    interp_method: Any,
    batch_rows: Any,
) -> tuple[bool, np.ndarray | None]:
    """Whether the deskew kernels compute a batch's result (else ``imwarp``, which would copy
    its result into a kept output), and the result's place in ``kept`` (the bytes of an earlier
    batch's result: MATLAB's layout ``(z, x, y)`` C, the box's size and the kernels' class), or
    None (a new output, as for the first batch). The kernels write all of a kept output, so a
    task's batches reuse the first one's memory."""
    if batch_rows is not None or in_zxy.dtype not in (np.uint16, np.float32):
        return False, None
    shape = (in_zxy.shape[0], in_zxy.shape[2], in_zxy.shape[1])
    if _kernel_geometry(shape, angle, dz, px, reverse, resample_factor, interp_method) is None:
        return False, None
    b = [int(v) for v in box]
    dtype = np.dtype(np.uint16 if in_zxy.dtype == np.uint16 and save_16bit else np.float32)
    out_shape = (b[3] - b[0], b[5] - b[2], b[4] - b[1])
    n = dtype.itemsize * math.prod(out_shape)
    if kept is None or kept.nbytes < n:
        return True, None
    return True, kept[:n].view(dtype).reshape(out_shape)


@register(
    "XR_deskewRotateBlock",
    Param("batchInds", "@isnumeric", "Batch numbers (0-based).", convert="index1"),
    Param("zarrFullpath", "@(x) ischar(x)", "Input zarr."),
    Param("dsrFullpath", "@(x) ischar(x)", "Result zarr (made before), written into."),
    Param("flagFullname", "@(x) ischar(x)", "Flag file written when all batches are done."),
    Param(
        "inBatchBBoxes",
        "@isnumeric",
        "Box of each batch in the input (with its border rows).",
        convert="bboxes",
        py="in_batch_bboxes",
    ),
    Param(
        "outBatchBBoxes",
        "@isnumeric",
        "Box of each batch in the full result (with its border rows).",
        convert="bboxes",
        py="out_batch_bboxes",
    ),
    Param(
        "outRegionBBoxes",
        "@isnumeric",
        "Box of each batch in the result zarr.",
        convert="bboxes",
        py="out_region_bboxes",
    ),
    Param(
        "outLocalBboxes",
        "@isnumeric",
        "Box of each batch's region inside the batch.",
        convert="bboxes",
    ),
    Param("xyPixelSize", "@isnumeric", "Pixel size in um."),
    Param("dz", "@isnumeric", "Scan interval in um."),
    Param("Overwrite", "@islogical", "Redo batches whose flag exists."),
    Param("SkewAngle", "@isnumeric", "Skew angle in degrees."),
    Param("Reverse", "@islogical", "Reverse scan direction."),
    Param("flipZstack", "@islogical", "Flip each batch along z after its read."),
    Param("save16bit", "@islogical", "uint16 result (else single).", convert="same"),
    Param("interpMethod", _INTERP, "Interpolation: 'linear' or 'cubic'."),
    Param(
        "resampleFactor",
        "@(x) isempty(x) || isnumeric(x)",
        "Resampling after rotation (z, y, x).",
        convert="resample_xyz",
    ),
    Param(
        "mipBatchSize",
        "@isnumeric",
        "Save the MIPs of the blocks in the flag, for MIP slabs of this batch size (z, y, x).",
        convert="size_yxz",
    ),
    Param(
        "inputRows",
        "@isnumeric",
        "Rows (start, stop) of the input region: the batches resample on its result's grid.",
        convert="range1",
    ),
    Param("uuid", "@ischar", "Id of the call."),
    Param("debug", "@islogical", "Not used."),
    Param(
        "useGPU",
        "@islogical",
        "Run the batches on a GPU where it can (else on the CPU; the same result).",
        python_only=True,
    ),
    Param(
        "saveZeroChunks",
        "@islogical",
        "Zarr results: write the all-zero chunks too (else left out; readers: parity row F11).",
        python_only=True,
    ),
    Param(
        "numThreads",
        None,
        "Threads of the reads, kernels and writes (None: the CPUs available).",
        py="num_threads",
        python_only=True,
    ),
    task="D04",
)
def deskew_rotate_block(
    batch_inds: Sequence[int],
    zarr_fullpath: str,
    dsr_fullpath: str,
    flag_fullname: str,
    in_batch_bboxes: Sequence[Sequence[int]],
    out_batch_bboxes: Sequence[Sequence[int]],
    out_region_bboxes: Sequence[Sequence[int]],
    out_local_bboxes: Sequence[Sequence[int]],
    xy_pixel_size: float,
    dz: float,
    *,
    overwrite: bool = False,
    skew_angle: float = 32.45,
    reverse: bool = True,
    flip_zstack: bool = False,
    save_16bit: bool = True,
    interp_method: str = "linear",
    resample_factor: Sequence[float] | None = None,
    mip_batch_size: Sequence[int] | None = None,
    input_rows: Sequence[int] | None = None,
    uuid: str = "",
    debug: bool = False,
    use_gpu: bool = False,
    save_zero_chunks: bool = False,
    num_threads: int | None = None,
) -> list[bool] | None:
    """``XR_deskewRotateBlock``: each batch (rows of the input zarr, ``in_batch_bboxes``;
    flipped along z with ``flip_zstack``) deskewed and rotated on the output box its region has
    in the full result (``out_local_bboxes`` moved by ``out_batch_bboxes``' x and z starts),
    written into its region (``out_region_bboxes``) of the result zarr ``dsr_fullpath``; then
    the flag: ``t``, or with the MIPs of the blocks for MIP slabs of ``mip_batch_size``. With
    ``input_rows`` (the input region's rows) each batch is resampled on the grid of the
    region's result (``deskew_rotate_volume``'s ``batch_rows``; the box's rows are the
    result's). ``use_gpu``: the batches on a GPU (``deskew_rotate.gpu``) where it has a kernel for
    them and can run it, else, with one printed line, on the CPU; the voxels and MIPs are the same.
    The chunks that are all zero are left out (and the file an earlier try left of one removed),
    unless ``save_zero_chunks``.
    Nothing is done if the flag exists (unless ``overwrite``) or if the writer of the result
    has ended (``writers.orphaned``). Returns the batches' done flags (None if nothing was
    done)."""
    from petakit5d.core.threads import resolve_threads
    from petakit5d.deskew_rotate.file import _to_class
    from petakit5d.deskew_rotate.volume import (
        _say_interpolated,
        deskew_rotate_volume_matlab_layout,
    )
    from petakit5d.io import (
        ReadBuffer,
        get_image_dtype,
        get_image_size,
        get_zarr_info,
        write_mat,
        write_zarr,
    )
    from petakit5d.io.zarr import read_zarr_matlab_layout
    from petakit5d.jobs import writers
    from petakit5d.kernels.deskew import (
        skewed_space_interp_volume_deskew_rotate_warp_matlab_layout,
        volume_deskew_rotate_warp_matlab_layout,
    )
    from petakit5d.tools.mip import save_block_mips

    t_start = time.perf_counter()
    del uuid, debug
    flip_zstack = _logical(flip_zstack)
    n = resolve_threads(num_threads)
    flag_path = os.path.dirname(flag_fullname)
    if not os.path.isdir(flag_path):
        raise DeskewRotateZarrError(
            f"The block directory {flag_path} does not exist, skip the processing!"
        )
    inds = [int(v) for v in np.asarray(batch_inds).reshape(-1)]
    if os.path.isfile(flag_fullname):
        if _logical(overwrite):
            os.remove(flag_fullname)
        else:
            print(
                f"The batch files ({inds[0] + 1} - {inds[-1] + 1}) already exist, skip them!",
                flush=True,
            )
            return None
    # a block of a task whose job ended (e.g., was cancelled): nothing would use it
    if writers.orphaned(flag_fullname):
        return None
    if not os.path.isdir(zarr_fullpath):
        raise DeskewRotateZarrError(f"The input zarr file {zarr_fullpath} doesnot exist!")
    if not os.path.isdir(dsr_fullpath):
        raise DeskewRotateZarrError(f"The output zarr file {dsr_fullpath} doesnot exist!")

    save_16bit = _logical(save_16bit)
    reverse = _logical(reverse)
    sparse = not _logical(save_zero_chunks)
    dtype = get_image_dtype(zarr_fullpath)
    mbs = None if mip_batch_size is None or np.size(mip_batch_size) == 0 else list(mip_batch_size)
    out_dtype = get_image_dtype(dsr_fullpath, True) if mbs is not None else ""
    rows = None
    if input_rows is not None and np.size(input_rows):
        rows = [int(v) for v in np.asarray(input_rows).reshape(-1)[:2]]
        ry = _rs_xyz(_resample_matlab(resample_factor))[1]
    in_boxes = np.asarray(in_batch_bboxes, dtype=np.int64).reshape(-1, 6)
    ob_boxes = np.asarray(out_batch_bboxes, dtype=np.int64).reshape(-1, 6)
    or_boxes = np.asarray(out_region_bboxes, dtype=np.int64).reshape(-1, 6)
    ol_boxes = np.asarray(out_local_bboxes, dtype=np.int64).reshape(-1, 6)
    # the box of each batch's region in the full result: the local box moved by the batch's x
    # and z starts (its y is the batch's own rows)
    dsr_boxes = ol_boxes + ob_boxes[:, [0, 1, 2, 0, 1, 2]] * np.array([1, 0, 1, 1, 0, 1])
    mips: list[Any] = [None] * len(inds)
    done = [False] * len(inds)
    # (one buffer for the batches' reads; the kernels' results in the memory of the first one,
    # kept: each batch is written before the next is read)
    buf = ReadBuffer()
    kept = None
    # (uint16 batches are done in parts, in part_buf; with use_gpu the batches left to the CPU
    # stay whole)
    in_parts = (
        _in_parts(zarr_fullpath, save_16bit, _logical(use_gpu), rows)
        and get_image_dtype(dsr_fullpath, True) == "uint16"
    )
    part_buf = ReadBuffer()

    def by_parts(i: int) -> bool:
        """a batch by the kernels, a layer of chunks after another, each only where there can be
        data (``_part_boxes``); False: not done, the kernels don't compute the batch"""
        ib = [int(v) for v in in_boxes[i]]
        ob = [int(v) for v in or_boxes[i]]
        db = [int(v) for v in dsr_boxes[i]]
        shape = (ib[3] - ib[0], ib[4] - ib[1], ib[5] - ib[2])
        g = _kernel_geometry(
            shape, skew_angle, dz, xy_pixel_size, reverse, resample_factor, interp_method
        )
        if g is None or min(shape) < 2 or any(not 0 <= db[k] < db[k + 3] for k in range(3)):
            return False
        if db[1] >= shape[1]:
            return False
        size = get_image_size(zarr_fullpath)
        if any(not 0 <= ib[k] < ib[k + 3] <= size[k] for k in range(3)):
            return False  # (the reader of whole batches says what is wrong with the box)
        if not np.all(np.isfinite(g.tmat)):
            return False
        chunk = get_zarr_info(dsr_fullpath).block_size
        parts = _part_boxes(ob, db, g.tmat, g.nz, chunk, n, math.prod(shape))
        outside = [
            [p[0], p[1], x0, p[3], p[4], x1]
            for p in parts
            for x0, x1 in ((ob[2], p[2]), (p[5], ob[5]))
            if x1 > x0
        ]
        if not sparse or _holds_chunks(dsr_fullpath, outside):
            # (every chunk is written, or an earlier try's removed)
            parts = [[*p[:2], ob[2], *p[3:5], ob[5]] for p in parts]
        if g.do_interp:
            _say_interpolated(dz, g)
        # the kernels' layout, MATLAB's ((z, x, y) C). Each result row comes from its input row
        # alone, so the batch's border rows aren't read: only their number counts, since a voxel's
        # place in its row of the batch decides the order of its sum (their values are never used)
        vol = read_zarr_matlab_layout(
            zarr_fullpath,
            input_bbox=ib,
            num_threads=n,
            out=buf,
            rows=(db[1], min(db[4], shape[1])),
        )
        if flip_zstack:
            _flip_z_in_place(vol)
        m = None if mbs is None else _BlockMips(ob, mbs, out_dtype)
        for p in parts:
            if p[5] <= p[2]:
                continue
            o = part_buf.view((p[3] - p[0], p[5] - p[2], p[4] - p[1]), np.uint16)
            b = [p[k] - ob[k % 3] + db[k % 3] for k in range(6)]
            if g.do_interp:
                skewed_space_interp_volume_deskew_rotate_warp_matlab_layout(
                    vol, g.x_step, g.int_stepsize, reverse, g.tmat, b, True, num_threads=n, out=o
                )
            else:
                volume_deskew_rotate_warp_matlab_layout(vol, g.tmat, b, True, num_threads=n, out=o)
            write_zarr(
                _zyx_view(o), dsr_fullpath, bbox=p, create=False, sparse_data=sparse, num_threads=n
            )
            if m is not None:
                m.add(o, p)
        if m is not None:
            mips[i] = m.mips
        return True

    def on_cpu(i: int) -> None:
        nonlocal kept
        ib = [int(v) for v in in_boxes[i]]
        ob = [int(v) for v in or_boxes[i]]
        # read in the kernels' layout, MATLAB's ((z, x, y) C): an input MATLAB wrote as it is
        # stored, a native one with its pages turned in place
        in_zxy = read_zarr_matlab_layout(zarr_fullpath, input_bbox=ib, num_threads=n, out=buf)
        # (a batch has the whole z range of the input box: flipped after the crop, as in
        # XR_deskewRotateFrame; in the read buffer)
        if flip_zstack:
            _flip_z_in_place(in_zxy)
        if not (save_16bit and dtype == "uint16") and in_zxy.dtype != np.float32:
            in_zxy = _to_class(in_zxy, "single", n)
        dsr_box = [int(v) for v in dsr_boxes[i]]
        batch_rows = None
        if rows is not None:
            # on the grid of the region's result: the box in its rows, the batch's rows placed
            # in the region's
            dsr_box[1] += int(ob_boxes[i][1])
            dsr_box[4] += int(ob_boxes[i][1])
            ny = rows[1] - rows[0]
            batch_rows = (ib[1] - rows[0], ny)
            # a last result row that samples the region's last row exactly: two copies of
            # that row past it (imwarp takes a sample past it by its last bit as outside; y is
            # the last axis of the kernels' layout)
            ny_out = _mround(ny / ry)
            if (
                ib[4] == rows[1]
                and ob[4] == ny_out
                and abs((ny_out - (ny_out + 1) / 2) * ry + (ny + 1) / 2 - ny) < 1e-6
            ):
                last = in_zxy[:, :, -1:]
                in_zxy = np.concatenate([in_zxy, last, last], axis=2)
        # the kernels on MATLAB's layout, the result kept in it (in the kept memory where the
        # kernels compute it)
        kernels, out = _kernel_out(
            kept,
            in_zxy,
            dsr_box,
            skew_angle,
            dz,
            xy_pixel_size,
            reverse=reverse,
            resample_factor=resample_factor,
            save_16bit=save_16bit,
            interp_method=interp_method,
            batch_rows=batch_rows,
        )
        out_zxy = deskew_rotate_volume_matlab_layout(
            in_zxy,
            skew_angle,
            dz,
            xy_pixel_size,
            reverse=reverse,
            bbox=dsr_box,
            objective_scan=False,
            resample_factor=resample_factor,
            save_16bit=save_16bit,
            interp_method=interp_method,
            num_threads=n,
            batch_rows=batch_rows,
            out=out,
        )
        if kernels and out is None:
            kept = out_zxy.reshape(-1).view(np.uint8)
        del in_zxy, out
        if save_16bit and dtype != "uint16" and out_zxy.dtype != np.uint16:
            # uint16 rounds to the nearest integer
            out_zxy = _to_class(out_zxy, "uint16", n)
        # written from MATLAB's layout through a (z, y, x) view
        write_zarr(
            _zyx_view(out_zxy),
            dsr_fullpath,
            bbox=ob,
            create=False,
            sparse_data=sparse,
            num_threads=n,
        )
        if mbs is not None:
            mips[i] = _block_mips_zxy(out_zxy, ob, mbs, out_dtype)

    gpu = None
    if _logical(use_gpu):
        from petakit5d.deskew_rotate.gpu import open_batches

        gpu, why = open_batches(
            zarr_fullpath,
            dsr_fullpath,
            in_boxes,
            dsr_boxes,
            or_boxes,
            angle=skew_angle,
            dz=dz,
            xy_pixel_size=xy_pixel_size,
            reverse=reverse,
            mip_batch_size=mbs,
            num_threads=n,
            sparse=sparse,
            dtype=dtype,
            out_dtype=get_image_dtype(dsr_fullpath, True),
            save_16bit=save_16bit,
            flip_zstack=flip_zstack,
            interp_method=interp_method,
            resample_factor=resample_factor,
            batch_rows=rows,
        )
        if gpu is None:
            print(
                f"The batches are deskewed and rotated on the CPU ({why}); the results are the "
                "same.",
                flush=True,
            )
    on_gpu = []
    try:
        for i, bi in enumerate(inds):
            print(f"Process Batch {bi + 1} ... ", end="", flush=True)
            t0 = time.perf_counter()
            if gpu is not None and gpu.batch(i):
                on_gpu.append(i)
            else:
                if not (in_parts and by_parts(i)):
                    on_cpu(i)
                done[i] = True
            _toc(t0)
        # (the GPU's batches are done once their writes are; those it could not finish run here)
        redo = gpu.finish() if gpu is not None else []
        for i in on_gpu:
            if i in redo:
                on_cpu(i)
            elif mbs is not None:
                mips[i] = gpu.mips(i)
            done[i] = True
    finally:
        if gpu is not None:
            gpu.close()
    buf.release()
    part_buf.release()
    kept = None

    if all(done):
        t = time.perf_counter() - t_start
        if mbs is None:
            from petakit5d.core.ids import get_uuid

            tmp = f"{flag_fullname[:-4]}_{get_uuid()}.mat"
            write_mat(tmp, {"t": float(t)}, version="7")
            os.replace(tmp, flag_fullname)
        else:
            save_block_mips(flag_fullname, [list(map(int, r)) for r in or_boxes], mips, mbs, t)
    return done


# ---------------------------------------------------------------------------------------------
# XR_deskewRotateZarr
# ---------------------------------------------------------------------------------------------


class LargeFileGeometry:
    """The batches of a large-file deskew/rotation in MATLAB's values (``[y x z]`` sizes,
    rows of 1-based inclusive boxes), as ``XR_deskewRotateZarr`` computes them."""

    def __init__(self, **kw: Any):
        self.__dict__.update(kw)


def large_file_geometry(
    im_size_m: Sequence[int],
    xy_pixel_size: float,
    dz: float,
    skew_angle: float,
    batch_size_m: Sequence[int],
    block_size_m: Sequence[int],
    resample_m: list[float] | None,
    input_bbox_m: Sequence[int] | None,
    output_bbox_m: Sequence[int] | None,
    interp_method: str = "linear",
) -> LargeFileGeometry:
    """``XR_deskewRotateZarr``'s geometry in MATLAB's numbers: ``im_size_m`` the input's
    ``[ny nx nz]``, sizes ``[y x z]``, boxes MATLAB's, ``resample_m`` MATLAB's vector
    (``[x y z]``, ``[xy z]`` or one value, completed to ``[x y z]``): the result's size is
    divided by ``[ry rx rz]``, a batch's input rows are its output rows times ``ry``. Where the
    batches' own grids are off the result's (a factor along y), ``result_grid``: the batches'
    input rows are placed over the rows the result's grid needs, and ``input_rows`` (MATLAB's
    ``[first last]``) are the region's."""
    from petakit5d.core.blocks import zarr_chunk_coordinates_matlab
    from petakit5d.deskew_rotate.geometry import _cos, _sin

    rx, ry, rz = _rs_xyz(resample_m)[:3]
    rs = [ry, rx, rz]  # rs([2, 1, 3]): [y x z]
    bim = [int(v) for v in im_size_m]
    if input_bbox_m is not None and len(input_bbox_m):
        ib = [int(v) for v in input_bbox_m]
        wd_start = ib[:3]
        im_size = [ib[k + 3] - ib[k] + 1 for k in range(3)]
    else:
        wd_start = [1, 1, 1]
        im_size = list(bim)
    ny, nx, nz = im_size
    theta = float(skew_angle) * math.pi / 180
    st = _sin(abs(theta))
    z_aniso = st * float(dz) / float(xy_pixel_size)
    dsr_out = [
        _mround(ny),
        _mround((nx - 1) * _cos(theta) + (nz - 1) * z_aniso / st),
        _mround((nx - 1) * st - 4),
    ]
    dsr_out = [int(_mround(dsr_out[k] / rs[k])) for k in range(3)]
    out_size = list(dsr_out)
    if output_bbox_m is None or not len(output_bbox_m):
        out_bbox = [1, 1, 1, *dsr_out]
    else:
        out_bbox = [int(v) for v in output_bbox_m]
    out_size[1] = out_bbox[4] - out_bbox[1] + 1
    out_size[2] = out_bbox[5] - out_bbox[2] + 1
    bsz = [int(v) for v in batch_size_m]
    blk = [int(v) for v in block_size_m]
    out_batch = [min(o, b) for o, b in zip(out_size, bsz, strict=True)]
    out_batch[1:] = out_size[1:]
    out_block = [min(a, b) for a, b in zip(im_size, blk, strict=True)]
    out_block = [min(a, b) for a, b in zip(out_batch, out_block, strict=True)]
    batch_b, region_b, local_b = zarr_chunk_coordinates_matlab(
        dsr_out,
        batch_size=out_batch,
        block_size=out_block,
        bbox=out_bbox,
        same_batch_size=False,
        border_size=[1, 0, 0],
    )
    in_b = batch_b.astype(np.int64).copy()
    first = np.array([_mround((v - 1) * ry) for v in batch_b[:, 0]], dtype=np.int64)
    in_b[:, 0] = first + wd_start[0]
    in_b[:, 1] = wd_start[1]
    in_b[:, 2] = wd_start[2]
    rows = np.array(
        [_mround((e - s + 1) * ry - 1) for s, e in zip(batch_b[:, 0], batch_b[:, 3], strict=True)],
        dtype=np.int64,
    )
    in_b[:, 3] = np.minimum(in_b[:, 0] + rows, bim[0])
    in_b[:, 4] = in_b[:, 1] + im_size[1] - 1
    in_b[:, 5] = in_b[:, 2] + im_size[2] - 1

    # with a factor along y each batch resamples on a grid of its own, centred on its rows: the
    # result's only where the batch's rows lie on it; else (or where a batch would read past the
    # region) the batches resample on the result's grid
    result_grid = False
    if ry != 1:
        nyb = (in_b[:, 3] - in_b[:, 0] + 1).astype(np.float64)
        off_rows = (
            ((batch_b[:, 0] - 1) * ry - (in_b[:, 0] - wd_start[0]))
            + ((ny + 1) / 2 - (dsr_out[0] + 1) / 2 * ry)
        ) - ((nyb + 1) / 2 - (np.array([_mround(v / ry) for v in nyb]) + 1) / 2 * ry)
        result_grid = bool(np.any(np.abs(off_rows) > 1e-9)) or bool(
            np.any(in_b[:, 3] > wd_start[0] + ny - 1)
        )
    if result_grid:
        # the rows the output rows sample (in the region's rows), with a margin of one, two for
        # cubic interpolation
        margin = 1 + (str(interp_method).lower() == "cubic")

        def in_row(r):
            return (r - (dsr_out[0] + 1) / 2) * ry + (ny + 1) / 2

        need1 = np.array([max(1, math.floor(in_row(v)) - margin) for v in region_b[:, 0]])
        need4 = np.array([min(ny, math.ceil(in_row(v)) + margin) for v in region_b[:, 3]])
        nyb = np.minimum(ny, np.maximum(nyb.astype(np.int64), need4 - need1 + 1))
        s0 = need1 - (nyb - (need4 - need1 + 1)) // 2
        s0 = np.maximum(1, np.minimum(s0, ny - nyb + 1))
        in_b[:, 0] = s0 + wd_start[0] - 1
        in_b[:, 3] = s0 + nyb - 1 + wd_start[0] - 1
    return LargeFileGeometry(
        result_grid=result_grid,
        input_rows=[wd_start[0], wd_start[0] + im_size[0] - 1],
        im_size=im_size,
        dsr_out_size=dsr_out,
        out_size=out_size,
        out_bbox=out_bbox,
        out_batch_size=out_batch,
        out_block_size=out_block,
        in_batch_bboxes=in_b,
        out_batch_bboxes=batch_b.astype(np.int64),
        out_region_bboxes=region_b.astype(np.int64),
        out_local_bboxes=local_b.astype(np.int64),
    )


# (MATLAB says of a tiff file that the zarr file doesn't exist)
NOT_ZARR = (
    "{} is not a zarr file: large_file takes zarr files; convert the tiff files with "
    "petakit5d.io.tiff_to_zarr_dataset."
)


def _gpu_blocks_in_jobs(settings: dict[str, Any]) -> dict[str, Any]:
    """``run_tasks``' settings for the GPU blocks of a file on a cluster: where the config file sets
    ``masterCompute`` to true but this process has no usable GPU (as the job of a file in a CPU
    partition), the file's values with ``master_compute`` False. It would compute the blocks on
    its CPUs, or fail them under ``PETAKIT5D_GPU_IO=required``."""
    from petakit5d.gpu.device import usable_gpu_count
    from petakit5d.jobs import framework

    if not settings["config_file"]:
        return settings
    defaults = {p.python: p.default for p in framework.RUN_TASKS_PARAMS}
    applied = framework.apply_config({**defaults, **settings}, settings["config_file"])
    if not applied["master_compute"] or usable_gpu_count()[0] > 0:
        return settings
    print("No usable GPU here: the GPU blocks run in jobs of their own (not masterCompute).")
    # (a blank SlurmParam: without any options run_tasks takes the environment's file)
    param = applied["slurm_param"] or " "
    return {**applied, "master_compute": False, "config_file": "", "slurm_param": param}


@register(
    "XR_deskewRotateZarr",
    Param("frameFullpath", "@(x) ischar(x) || iscell(x)", "Input zarr (or a cell of one)."),
    Param("xyPixelSize", "@isscalar", "Pixel size in um."),
    Param("dz", "@isscalar", "Scan interval in um."),
    Param("resultDirStr", "@ischar", "Result folder under the input's folder."),
    Param("objectiveScan", "@islogical", "Objective scan (not supported: MATLAB's error)."),
    Param("overwrite", "@islogical", "Accepted; not used (as in MATLAB)."),
    Param("crop", "@islogical", "Accepted; not used (as in MATLAB)."),
    Param("skewAngle", "@isscalar", "Skew angle in degrees."),
    Param("reverse", "@islogical", "Reverse scan direction."),
    Param("DSRCombined", "@(x) islogical(x)", "Accepted; not used (always combined)."),
    Param("flipZstack", "@islogical", "Flip the input along z (each batch after its read)."),
    Param("save16bit", "@islogical", "uint16 result (else single).", convert="same"),
    Param("saveMIP", "@islogical", "Save the MIPs of the result (MIPs/)."),
    Param("saveZarr", "@islogical", "Accepted; not used (the result is zarr)."),
    Param(
        "batchSize",
        "@isvector",
        "Batch size (z, y, x); a batch is all of x and z.",
        convert="size_yxz",
    ),  # fmt: skip
    Param("blockSize", "@isvector", "Chunk size (z, y, x) of the result.", convert="size_yxz"),
    Param(
        "inputBbox",
        "@(x) isempty(x) || isvector(x)",
        "Box (z0, y0, x0, z1, y1, x1) of the input to deskew and rotate.",
        convert="bbox",
    ),
    Param("taskSize", "@isnumeric", "Batches per task (empty: MATLAB's rule).", convert="same"),
    Param(
        "resampleFactor",
        "@(x) isempty(x) || isnumeric(x)",
        "Resampling after rotation (z, y, x).",
        convert="resample_xyz",
    ),
    Param("interpMethod", _INTERP, "Interpolation: 'linear' or 'cubic'."),
    Param("maskFullpaths", "@iscell", "MIP masks (xy, xz, yz) that set the boxes."),
    Param("parseCluster", "@islogical", "Run the blocks as Slurm jobs."),
    Param(
        "parseParfor", "@islogical", "Run the blocks on a local process pool (up to 12 workers)."
    ),
    Param("masterCompute", "@islogical", "This process computes blocks too."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param("cpusPerTask", "@isnumeric", "CPUs of a block's job."),
    Param("uuid", "@ischar", "Id of the call (empty: a new one)."),
    Param("debug", "@islogical", "Not used."),
    Param(
        "mccMode", "@islogical", "MATLAB's compiled mode (MATLAB-only; batch jobs: at least one)."
    ),
    Param("configFile", "@ischar", "Cluster configuration file."),
    Param(
        "GPUJob",
        "@islogical",
        "Run the blocks on a GPU where it can (else on the CPU; the same result).",
        python_only=True,
    ),
    Param(
        "GPUConfigFile",
        "@ischar",
        "Cluster configuration file of the GPU blocks.",
        python_only=True,
    ),
    Param(
        "saveZeroChunks",
        "@islogical",
        "Zarr results: write the all-zero chunks too (else left out; readers: parity row F11).",
        python_only=True,
    ),
    task="D04",
)
def deskew_rotate_zarr(
    frame_fullpath: str | Sequence[str],
    xy_pixel_size: float,
    dz: float,
    *,
    result_dir_str: str = "DSR/",
    objective_scan: bool = False,
    overwrite: bool = False,
    crop: bool = False,
    skew_angle: float = 32.45,
    reverse: bool = False,
    dsr_combined: bool = True,
    flip_zstack: bool = False,
    save_16bit: bool = True,
    save_mip: bool = True,
    save_zarr: bool = False,
    batch_size: Sequence[int] = (1024, 1024, 1024),
    block_size: Sequence[int] = (256, 256, 256),
    input_bbox: Sequence[int] | None = None,
    task_size: Any = None,
    resample_factor: Sequence[float] | None = None,
    interp_method: str = "linear",
    mask_fullpaths: Sequence[str] = (),
    parse_cluster: bool = True,
    parse_parfor: bool = False,
    master_compute: bool = True,
    job_log_dir: str = "../job_logs",
    cpus_per_task: float = 8,
    uuid: str = "",
    debug: bool = False,
    mcc_mode: bool = False,
    config_file: str = "",
    gpu_job: bool = False,
    gpu_config_file: str = "",
    save_zero_chunks: bool = False,
) -> list[bool] | None:
    """Deskew and rotate a large zarr file in blocks (``XR_deskewRotateZarr``): the batches of
    output rows (``batch_size``'s y; all of x and z), with a border row on each side, as
    ``deskew_rotate_block`` tasks through the job framework (or a local pool of up to 12 workers
    with ``parse_parfor`` and no cluster) into ``<dir>/<result_dir_str>/<name>.zarr_<id>``, then
    its MIPs (``mip_zarr``, merged from the MIPs of the blocks) and the result moved into place.
    Sample scan only. Nothing is done if the result exists; a writer of another call of the
    same result is waited for, and a result another writer published is kept.

    ``gpu_job``: the blocks run on a GPU where it has a kernel for them and can run it
    (``deskew_rotate_block``'s ``use_gpu``), as GPU jobs with ``gpu_config_file`` on a cluster (this
    process then computes none itself, unless that file sets ``masterCompute`` to true and this
    process has a usable GPU), else one after another in this process (also with
    ``parse_parfor``). The voxels, metadata and MIPs are the same; the chunks written from GPU
    memory hold the GPU compressor's bytes.

    Part of a deskewed and rotated volume lies outside the data (how much depends on the scan):
    chunks that are all zero are left out of the result, on the CPU and the GPU (``fill_value`` 0:
    the readers checked in parity row F11 give zeros), unless ``save_zero_chunks``. MATLAB writes
    them.

    Returns the tasks' done flags (None if nothing was done)."""
    given = dict(locals())
    from petakit5d.core.bbox import box_to_matlab, boxes_from_matlab
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import fileparts
    from petakit5d.deskew_rotate.memory import estimate_deskew_rotate_memory
    from petakit5d.io import create_zarr, get_image_dtype, get_image_size, get_zarr_info
    from petakit5d.jobs import framework, writers
    from petakit5d.jobs.publish import keep_other_result, publish_result
    from petakit5d.jobs.refusals import SlurmSubmitError
    from petakit5d.jobs.resume import Resumable
    from petakit5d.jobs.slurm import check_slurm_cluster, job_logs_text
    from petakit5d.jobs.tasks import Task, in_job_process
    from petakit5d.tools.mip import mip_zarr, mip_zarr_batch_size

    del overwrite, crop, dsr_combined, save_zarr
    flip_zstack = _logical(flip_zstack)
    if not uuid:
        uuid = get_uuid()
    # the block processing only supports sample scan
    if _logical(objective_scan):
        raise DeskewRotateZarrError(_OBJECTIVE)
    if not isinstance(frame_fullpath, str | os.PathLike):
        frame_fullpath = list(frame_fullpath)[0]
    frame_fullpath = os.fspath(frame_fullpath)
    if not os.path.isdir(frame_fullpath):
        if frame_fullpath.lower().endswith((".tif", ".tiff")):
            raise DeskewRotateZarrError(NOT_ZARR.format(frame_fullpath))
        raise DeskewRotateZarrError(f"The input zarr file {frame_fullpath} does not exist!")
    save_16bit = _logical(save_16bit)
    save_mip = _logical(save_mip)
    gpu_job = _logical(gpu_job)

    data_path, fsname, _ = fileparts(frame_fullpath)
    dsr_path = f"{data_path}/{result_dir_str}"
    if not os.path.isdir(dsr_path):
        os.makedirs(dsr_path, exist_ok=True)
    dsr_fullpath = f"{dsr_path}/{fsname}.zarr"
    if os.path.isdir(dsr_fullpath):
        print("The output result exists, skip it!", flush=True)
        return None
    print(f"Start Large-file Deskew and Rotate for {frame_fullpath}...", flush=True)
    # (the temporary result and the flags are of these settings only; the GPU gives the CPU's
    # voxels, and a task of another size has a flag of another name)
    info = get_zarr_info(frame_fullpath)
    call = Resumable(
        uuid, "deskew_rotate_zarr", given, ignore=("gpu_job", "task_size"),
        inputs=[(frame_fullpath, info.size, info.dtype)],
        files=[os.fspath(p) for p in (mask_fullpaths or ())],
    )  # fmt: skip
    uuid = call.id
    dsr_tmp = f"{dsr_fullpath}_{uuid}"
    dtype = "uint16" if save_16bit else "single"
    if parse_cluster:
        parse_cluster = bool(check_slurm_cluster(data_path, job_log_dir).parse_cluster)
    if parse_cluster and gpu_job:
        from petakit5d.jobs.config import gpu_config

        gpu_config_file = gpu_config(gpu_config_file, config_file)

    t_start = time.perf_counter()
    flag_path = f"{dsr_path}/zarr_flag/{fsname}_{uuid}/"
    # (the jobs of other files make zarr_flag/ at the same time: exist_ok, not mkdir_recursive)
    os.makedirs(flag_path, exist_ok=True)
    # a writer of another call that may still make the result: wait for it; the record is
    # marked ended when this call ends but by publishing (its blocks are skipped then)
    done: list[bool] | None = None
    with writers.recorded_writer(dsr_fullpath, uuid, flag_path, dsr_tmp):
        if writers.wait(dsr_fullpath, uuid):
            keep_other_result(dsr_fullpath, dsr_tmp, flag_path)
            return None

        # 1, 2 or 3 values in xyz order, completed as XR_deskewRotateFrame does (the blocks
        # pass them to the deskew and rotation)
        rs_m = _resample_matlab(resample_factor)
        rs = _rs_xyz(rs_m)
        if rs_m is not None:
            rs_m = rs
        nz_i, ny_i, nx_i = (int(v) for v in get_image_size(frame_fullpath))
        bim = [ny_i, nx_i, nz_i]

        box_m = None
        if input_bbox is not None and np.size(input_bbox):
            from petakit5d.core.bbox import refuse_nan_end

            refuse_nan_end(input_bbox, size=True)  # (MATLAB's batches of the size NaN)
            box_m = [int(v) for v in box_to_matlab(tuple(int(v) for v in input_bbox))]
        out_box_m = None
        masks = [os.fspath(p) for p in (mask_fullpaths or ())]
        if masks and masks[0]:
            print("Compute input and out bounding boxes with MIP masks...", flush=True)
            for p in masks:
                print(f"    {{'{p}'}}", flush=True)  # (disp of the cell column)
            # [y x z]: 100 voxels over rs([2, 1, 3])
            border = [max(10, int(_mround(100 / r))) for r in (rs[1], rs[0], rs[2])]
            in_py, out_py, _ = deskew_rotate_boxes_from_masks(
                masks,
                (border[2], border[0], border[1]),
                xy_pixel_size,
                dz,
                skew_angle,
                reverse,
                rs,
                None if box_m is None else input_bbox,
                flip_zstack,
            )
            box_m = [int(v) for v in box_to_matlab(in_py)]
            out_box_m = [int(v) for v in box_to_matlab(out_py)]
            print(f"Input bounding box: [{' '.join(map(str, box_m))}]", flush=True)
            print(f"Output bounding box: [{' '.join(map(str, out_box_m))}]", flush=True)

        g = large_file_geometry(
            bim,
            xy_pixel_size,
            dz,
            skew_angle,
            _yxz(batch_size),
            _yxz(block_size),
            rs_m,
            box_m,
            out_box_m,
            interp_method,
        )
        out_size = _zyx(g.out_size)
        out_block = _zyx(g.out_block_size)

        n_chunks = math.prod(math.ceil(o / b) for o, b in zip(out_size, out_block, strict=True))
        call.start(
            dsr_tmp,
            flag_path,
            lambda path: create_zarr(
                path,
                data_size=out_size,
                block_size=out_block,
                dtype=dtype,
                dim_separator="/" if n_chunks > 10000 else ".",
            ),
        )

        # the tasks save the MIPs of their blocks for the MIP slabs (mip_zarr merges them
        # instead of reading the result again); the option only then, as MATLAB passes it
        mip_kw: dict[str, Any] = {}
        if save_mip:
            zi = get_zarr_info(dsr_tmp)
            mip_kw["mip_batch_size"] = [
                int(v) for v in mip_zarr_batch_size(zi.size, zi.block_size, zi.dtype)
            ]

        in_b = boxes_from_matlab(g.in_batch_bboxes)
        ob_b = boxes_from_matlab(g.out_batch_bboxes)
        or_b = boxes_from_matlab(g.out_region_bboxes)
        ol_b = boxes_from_matlab(g.out_local_bboxes)
        num_batch = len(in_b)
        if task_size is None or np.size(task_size) == 0:
            # the number of batches a job processes
            tsz = int(max(2, min(10, _mround(num_batch / 5000))))
            if gpu_job:
                # (a task reads the next batch and writes the last one beside the GPU's work: more
                # batches, as the GPU blocks of the in-place decon)
                tsz = 20
        else:
            tsz = int(np.asarray(task_size).reshape(-1)[0])
        num_tasks = math.ceil(num_batch / tsz)
        # the completed factor (z, y, x), as the tasks and the estimate get it
        rs_task = None if rs_m is None else (rs[2], rs[1], rs[0])
        # (the input region's rows for the result's grid: passed only then, as mip_batch_size)
        rows_kw: dict[str, Any] = {}
        if g.result_grid:
            from petakit5d.core.bbox import range_from_matlab

            rows_kw["input_rows"] = list(range_from_matlab(g.input_rows))
        tasks, outputs = [], []
        for t in range(num_tasks):
            inds = list(range(t * tsz, min((t + 1) * tsz, num_batch)))
            flag = f"{flag_path}/blocks_{inds[0] + 1}_{inds[-1] + 1}.mat"
            outputs.append(flag)
            tasks.append(
                Task.of(
                    deskew_rotate_block,
                    inds,
                    frame_fullpath,
                    dsr_tmp,
                    flag,
                    [list(map(int, in_b[k])) for k in inds],
                    [list(map(int, ob_b[k])) for k in inds],
                    [list(map(int, or_b[k])) for k in inds],
                    [list(map(int, ol_b[k])) for k in inds],
                    _through(xy_pixel_size, "%0.20d"),
                    _through(dz, "%0.20d"),
                    overwrite=False,
                    skew_angle=_through(skew_angle, "%0.20d"),
                    reverse=_logical(reverse),
                    flip_zstack=flip_zstack,
                    save_16bit=save_16bit,
                    interp_method=interp_method,
                    resample_factor=None if rs_task is None else _through_mat2str(rs_task),
                    uuid=uuid,
                    debug=_logical(debug),
                    **mip_kw,
                    **rows_kw,
                    **({"use_gpu": True} if gpu_job else {}),
                    **({"save_zero_chunks": True} if _logical(save_zero_chunks) else {}),
                )
            )
        inputs = [frame_fullpath] * num_tasks

        if parse_cluster or gpu_job or not parse_parfor:
            # memory of the largest batch: its input with border rows, the deskew and its
            # output region, plus the process (a batch is flipped in place: MATLAB counts its
            # flipped copy)
            in_sizes = g.in_batch_bboxes[:, 3:] - g.in_batch_bboxes[:, :3] + 1
            out_sizes = g.out_region_bboxes[:, 3:] - g.out_region_bboxes[:, :3] + 1
            ind = int(np.argmax(np.prod(in_sizes, axis=1) + np.prod(out_sizes, axis=1)))
            in_parts = (
                _in_parts(frame_fullpath, save_16bit, gpu_job, rows_kw.get("input_rows"))
                and _kernel_geometry(
                    _zyx(in_sizes[ind]),
                    skew_angle,
                    dz,
                    xy_pixel_size,
                    _logical(reverse),
                    rs_task,
                    interp_method,
                )
                is not None
            )
            mem = estimate_deskew_rotate_memory(
                _zyx(in_sizes[ind]),
                xy_pixel_size,
                dz,
                skew_angle=skew_angle,
                save_16bit=save_16bit,
                interp_method=interp_method,
                resample_factor=rs_task,
                out_size=_zyx(out_sizes[ind]),
                large_file=True,
                block_size=out_block,
                read_block_size=get_zarr_info(frame_fullpath).block_size,
                in_parts=in_parts,
                data_type=get_image_dtype(frame_fullpath),
            )[0]
            settings = {
                "cpus_per_task": cpus_per_task,
                "max_job_num": math.inf,
                "task_batch_num": 1,
                "master_compute": False if gpu_job else master_compute,
                "parse_cluster": parse_cluster,
                "gpu_job": gpu_job,
                "mem_allocate": mem,
                "job_log_dir": job_log_dir,
                "mcc_mode": mcc_mode,
                "config_file": gpu_config_file if gpu_job else config_file,
                "final_out_fullpath": dsr_fullpath,
            }
            if in_job_process():
                # (a volume of one task: the job does it here. The marker of a job of this volume
                # that was killed or failed isn't waited for)
                settings["unit_wait_time"] = 0
            if gpu_job and parse_cluster:
                settings = _gpu_blocks_in_jobs(settings)
            done = []
            for _ in range(2):
                # (the blocks stop once the result exists: another writer made it)
                try:
                    done = framework.run_tasks(inputs, outputs, tasks, **settings)
                except SlurmSubmitError as e:
                    if not (gpu_job and gpu_config_file) or settings["config_file"]:
                        raise
                    # (_gpu_blocks_in_jobs passed the file's values, not its name)
                    raise SlurmSubmitError(f"{e} The config file: {gpu_config_file}.") from None
                if all(done):
                    break
        else:
            # (as XR_crop_zarr and XR_MIP_zarr)
            done = framework.run_tasks(
                inputs,
                outputs,
                tasks,
                cluster_type="parfor",
                task_batch_num=1,
                gpu_job=False,
                local_worker_num=12,
                uuid=uuid,
            )
        if not all(done):
            message = "Some blocks are not finished!"
            if parse_cluster:
                cfg = gpu_config_file if gpu_job else config_file
                message += " " + job_logs_text(data_path, job_log_dir, cfg, gpu_job)
            raise DeskewRotateZarrError(message)
        call.refuse_missing(inputs, outputs, dsr_fullpath)

        # another writer may have published the result: keep it and its MIPs (the same
        # result), and remove this one's temporary result, which can be incomplete
        if keep_other_result(dsr_fullpath, dsr_tmp, flag_path):
            return done

        # the MIPs before the result is moved into place (the framework counts the task as
        # done once it exists), named after the final result, merged from the MIPs of the
        # blocks in the flags
        if save_mip and os.path.isdir(dsr_tmp):
            mip_dir = f"{dsr_path}/MIPs/"
            if not os.path.isdir(mip_dir):
                os.makedirs(mip_dir, exist_ok=True)
                if os.name != "nt":
                    from petakit5d.io.tiff import group_writable

                    group_writable(mip_dir)
            mip_zarr(
                dsr_tmp,
                parse_cluster=parse_cluster,
                master_compute=master_compute,
                job_log_dir=job_log_dir,
                mcc_mode=mcc_mode,
                config_file=config_file,
                block_flag_fullpaths=outputs,
            )
        # (one may also have published it during the MIPs)
        publish_result(dsr_tmp, dsr_fullpath, flag_path)
        print(f"Elapsed time is {time.perf_counter() - t_start:f} seconds.", flush=True)
    return done


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _zyx_view(out_zxy: np.ndarray) -> np.ndarray:
    """the (z, y, x) view of a C array (z, x, y); copied where the view would read as a
    Fortran array (one slice or one row), which the zarr writer refuses"""
    v = out_zxy.transpose(0, 2, 1)
    if v.flags.f_contiguous and not v.flags.c_contiguous:
        return np.ascontiguousarray(v)
    return v


def _yxz(v: Any) -> list[int]:
    """a (z, y, x) size as MATLAB's [y x z]"""
    a = [int(x) for x in np.asarray(v).reshape(-1)]
    if len(a) == 1:
        return a * 3
    return [a[1], a[2], a[0]]


def _zyx(v: Sequence[Any]) -> tuple[int, int, int]:
    """MATLAB's [y x z] as (z, y, x)"""
    a = [int(x) for x in v]
    return (a[2], a[0], a[1])


def _through(value: float, fmt: str) -> float:
    """a number after MATLAB's task string (``sprintf(fmt)``, read back)"""
    from petakit5d.core.text import through_text

    return float(through_text(float(value), fmt))


def _through_mat2str(value: Any) -> Any:
    """a vector after ``mat2str`` in a task string, in its own form (tuple)"""
    from petakit5d.core.text import through_mat2str

    v = np.asarray(value, dtype=np.float64).reshape(-1)
    return tuple(float(x) for x in np.asarray(through_mat2str(v)).reshape(-1))
