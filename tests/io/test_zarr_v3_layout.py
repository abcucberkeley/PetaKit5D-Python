"""MATLAB-layout Zarr v3 arrays: their axes from the transpose codec.

MATLAB's writezarr and createzarr write Zarr v2 (order F), with shardSize too (a v2 .zarray with a
sharding_indexed codec; the oracle cases below record it). A Zarr v3 array in MATLAB's layout,
shape ``[ny, nx, nz]`` with a ``transpose`` codec reversing the axes (at the top of the codecs or,
in a sharded array, inside the ``sharding_indexed`` codec's inner codecs), comes from cpp-zarr in
order F with Zarr v3: its Python ``write_zarr(order='F', zarr_format=3[, shards])``, MATLAB's mex
given ``'zarr_format', 3`` (createZarrFile, parallelWriteZarr) and ``convertZarrToV3`` of MATLAB's
v2 arrays; zarr-python writes one when given a transpose codec. The port reads them as it reads
MATLAB's v2 arrays (``"order": "F"``): sizes, info, whole reads, boxes, reads into ``out`` and
MATLAB's layout, with the same bits as the v2 array and the port's own v3 array of the same data.
Any other axis order, and a transpose where cpp-zarr's reader does not take it, is refused
(``petakit5d:io:unsupportedLayout``).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "bindings"))
import iobind_cases as ic  # noqa: E402

cppzarr = pytest.importorskip("cppzarr")

from petakit5d.core.arrays import from_matlab, to_matlab  # noqa: E402
from petakit5d.core.bbox import box_from_matlab, box_slices  # noqa: E402
from petakit5d.io import (  # noqa: E402
    ReadBuffer,
    get_image_size,
    get_zarr_info,
    read_zarr,
    write_zarr,
    write_zarr_block,
)
from petakit5d.io import zarr as Z  # noqa: E402
from petakit5d.io.imagesize import (  # noqa: E402
    LAYOUT_ID,
    ZarrLayoutError,
    v3_chunk_order,
    zarr_layout,
)
from petakit5d.io.zarr import read_zarr_matlab_layout  # noqa: E402
from petakit5d.testing import oracle  # noqa: E402
from petakit5d.testing.cases import Case, In, Value, Work  # noqa: E402

M = (37, 41, 13)  # MATLAB's (y, x, z), never cubic
IM = (13, 37, 41)  # the same in (z, y, x)
BLOCK = (16, 16, 5)  # MATLAB's [y x z]: the chunks of an array that is not sharded
SHARD_BLOCK, SHARD = (32, 32, 10), (16, 16, 5)  # blockSize (the shards) and shardSize
_V2_DTYPE = {"uint8": "|u1", "uint16": "<u2", "float32": "<f4", "float64": "<f8"}
_BOXES = [
    [3, 5, 2, 30, 33, 11],
    [1, 1, 1, 37, 41, 13],
    [37, 41, 13, 37, 41, 13],
    [17, 1, 6, 17, 41, 6],
    [1, 30, 1, 37, 41, 13],
    [33, 1, 11, 37, 16, 13],
]


def _v2_matlab(fn, m, block=BLOCK, shard=None):
    """MATLAB's v2 array of m (MATLAB's (y, x, z) array) as writezarr writes it: cpp-zarr's
    order-F write (the mex's file, IO1), or with shardSize createzarr's .zarray with a
    sharding_indexed codec (as cpp-zarr 1.7.3's createZarrFile writes it) and the data as a
    region"""
    m = m if m.ndim == 3 else m[:, :, np.newaxis]
    if shard is None:
        cppzarr.write_zarr(
            str(fn),
            np.asfortranarray(m),
            order="F",
            chunks=[min(a, b) for a, b in zip(m.shape, block, strict=True)],
            dimension_separator=".",
        )
        return
    fn.mkdir()
    meta = {
        "chunks": list(block),
        "codecs": [
            {
                "configuration": {
                    "chunk_shape": list(shard),
                    "codecs": [
                        {
                            "configuration": {
                                "blocksize": 0,
                                "clevel": 1,
                                "cname": "zstd",
                                "shuffle": "shuffle",
                                "typesize": m.dtype.itemsize,
                            },
                            "name": "blosc",
                        }
                    ],
                },
                "name": "sharding_indexed",
            }
        ],
        "compressor": {"blocksize": 0, "clevel": 1, "cname": "zstd", "id": "blosc", "shuffle": 1},
        "dtype": _V2_DTYPE[m.dtype.name],
        "fill_value": 0,
        "filters": None,
        "order": "F",
        "shape": list(m.shape),
        "zarr_format": 2,
    }
    (fn / ".zarray").write_text(json.dumps(meta, indent=4, sort_keys=True) + "\n")
    cppzarr.write_zarr(str(fn), np.asfortranarray(m), [0, 0, 0], list(m.shape))


def _v3_matlab(fn, m, block=BLOCK, shard=None, how="write"):
    """MATLAB's v3 array of m: cpp-zarr's order-F v3 write ('write'; with shards, blockSize is
    the shard and shardSize the inner chunk), or MATLAB's v2 array turned into v3 in place by
    cpp-zarr's convert_to_v3, as MATLAB's convertZarrToV3 does ('convert')"""
    if how == "convert":
        _v2_matlab(fn, m, block, shard)
        cppzarr.convert_to_v3(str(fn))
        return
    kw = {"chunks": [min(a, b) for a, b in zip(m.shape, shard or block, strict=False)]}
    if shard is not None:
        kw["shards"] = [min(a, b) for a, b in zip(m.shape, block, strict=False)]
    cppzarr.write_zarr(str(fn), np.asfortranarray(m), order="F", zarr_format=3, **kw)


def _zjson(fn):
    return json.loads((Path(fn) / "zarr.json").read_text())


def _set_zjson(fn, meta):
    (Path(fn) / "zarr.json").write_text(json.dumps(meta, indent=4, sort_keys=True) + "\n")


def _where_transposed(meta):
    """(top-level transpose orders, transpose orders inside sharding_indexed)"""
    top = [c["configuration"]["order"] for c in meta["codecs"] if c["name"] == "transpose"]
    inner = [
        c["configuration"]["order"]
        for s in meta["codecs"]
        if s["name"] == "sharding_indexed"
        for c in s["configuration"]["codecs"]
        if c["name"] == "transpose"
    ]
    return top, inner


_KINDS = [(None, "write"), (SHARD, "write"), (None, "convert"), (SHARD, "convert")]
_KIND_IDS = ["v3", "v3Sharded", "v2ToV3", "v2ShardedToV3"]


def _block_of(shard):
    return BLOCK if shard is None else SHARD_BLOCK


# --- the files: where cpp-zarr puts the transpose ------------------------------------------------


@pytest.mark.parametrize(("shard", "how"), _KINDS, ids=_KIND_IDS)
def test_matlab_v3_arrays_have_the_transpose_where_cpp_zarr_puts_it(tmp_path, shard, how):
    m = ic.make_data("uint16", M, "random", 1)
    fn = tmp_path / "m.zarr"
    _v3_matlab(fn, m, _block_of(shard), shard, how)
    meta = _zjson(fn)
    assert meta["zarr_format"] == 3 and meta["shape"] == list(M)
    assert not (fn / ".zarray").exists()
    top, inner = _where_transposed(meta)
    # sharded: inside the shards only (cpp-zarr refuses a transpose outside them)
    assert (top, inner) == (([], [[2, 1, 0]]) if shard else ([[2, 1, 0]], []))
    assert v3_chunk_order(meta) == "F" and zarr_layout(meta) == "yxz"


# --- reads: the bits of MATLAB's v2 array and of the port's own v3 array ------------------------


@pytest.mark.parametrize(("shard", "how"), _KINDS, ids=_KIND_IDS)
@pytest.mark.parametrize("dtype", ic.ZARR_WRAPPER_DTYPES)
def test_matlab_v3_arrays_read_as_matlab_v2_arrays(tmp_path, dtype, shard, how):
    m = ic.make_data(dtype, M, "random", ic.seed_of(dtype))
    want = from_matlab(m)
    v3, v2 = tmp_path / "v3.zarr", tmp_path / "v2.zarr"
    own, own_v2 = tmp_path / "own.zarr", tmp_path / "own_v2.zarr"
    _v3_matlab(v3, m, _block_of(shard), shard, how)
    _v2_matlab(v2, m, _block_of(shard), shard)
    write_zarr(want, own, block_size=(10, 32, 32), shard_size=(5, 16, 16))
    write_zarr(want, own_v2, block_size=(5, 16, 16))
    for fn in (v3, v2, own, own_v2):
        out = read_zarr(fn)
        assert out.flags.c_contiguous and ic.bits_equal(out, want), fn.name
    for mb in _BOXES:
        b = box_from_matlab(mb)
        sub = want[box_slices(b)]
        sub = sub[0] if sub.shape[0] == 1 else sub
        for fn in (v3, v2, own):
            got = read_zarr(fn, input_bbox=b)
            assert got.flags.c_contiguous and ic.bits_equal(got, sub), (fn.name, mb)
    # open ends, and other thread counts
    assert ic.bits_equal(
        read_zarr(v3, input_bbox=(3, 20, 25, None, None, None)), want[3:, 20:, 25:]
    )
    for t in (1, 3):
        assert ic.bits_equal(read_zarr(v3, num_threads=t), want)


@pytest.mark.parametrize(("shard", "how"), _KINDS, ids=_KIND_IDS)
def test_matlab_v3_sizes_and_info(tmp_path, shard, how):
    m = ic.make_data("float32", M, "random", 2)
    v3, v2, own = tmp_path / "v3.zarr", tmp_path / "v2.zarr", tmp_path / "own.zarr"
    block = _block_of(shard)
    _v3_matlab(v3, m, block, shard, how)
    _v2_matlab(v2, m, block, shard)
    write_zarr(
        from_matlab(m), own, block_size=(block[2], block[0], block[1]), shard_size=(5, 16, 16)
    )
    assert get_image_size(v3) == get_image_size(v2) == get_image_size(own) == IM
    info, info2, oinfo = get_zarr_info(v3), get_zarr_info(v2), get_zarr_info(own)
    assert info.axes == info2.axes == "yxz" and oinfo.axes == "zyx"
    assert info.order == info2.order == "F" and oinfo.order == "C"
    assert info.zarr_format == 3 and info.dtype == info2.dtype == "single"
    # the chunk grid: the shards of a sharded array, the chunks otherwise, in (z, y, x)
    assert info.size == info2.size == oinfo.size == IM
    assert info.block_size == info2.block_size == oinfo.block_size == (block[2], block[0], block[1])


def test_matlab_v3_images(tmp_path):
    # MATLAB's 2D image: [ny, nx] (transpose [1, 0]) and [ny, nx, 1] as writezarr stores it
    m = ic.make_data("uint16", (21, 17), "random", 3)
    fn2, fn3 = tmp_path / "m2.zarr", tmp_path / "m3.zarr"
    cppzarr.write_zarr(str(fn2), np.asfortranarray(m), order="F", zarr_format=3, chunks=[8, 8])
    assert _where_transposed(_zjson(fn2)) == ([[1, 0]], [])
    assert get_image_size(fn2) == (21, 17) and get_zarr_info(fn2).axes == "yxz"
    assert ic.bits_equal(read_zarr(fn2), m)
    assert ic.bits_equal(read_zarr(fn2, input_bbox=(2, 3, 20, 15)), m[2:20, 3:15])
    _v3_matlab(fn3, m[:, :, np.newaxis], (8, 8, 1), (4, 8, 1))
    assert get_image_size(fn3) == (1, 21, 17)
    out = read_zarr(fn3)
    assert out.shape == (21, 17) and ic.bits_equal(out, m)
    assert ic.bits_equal(read_zarr(fn3, input_bbox=(0, 2, 3, 1, 20, 15)), m[2:20, 3:15])


@pytest.mark.parametrize("kernel", [True, False], ids=["inPlace", "noExtension"])
@pytest.mark.parametrize("shard", [None, SHARD], ids=["v3", "v3Sharded"])
def test_matlab_v3_reads_into_out(tmp_path, monkeypatch, shard, kernel):
    if not kernel:
        monkeypatch.setattr(Z, "_inplace_kernel", lambda: None)
    m = ic.make_data("uint16", M, "random", 4)
    fn = tmp_path / "m.zarr"
    _v3_matlab(fn, m, _block_of(shard), shard)
    want = from_matlab(m)
    o = np.empty(IM, np.uint16)
    assert read_zarr(fn, out=o) is o and ic.bits_equal(o, want)
    buf = ReadBuffer()
    for b in [(0, 0, 0, 13, 37, 41), (1, 2, 3, 9, 30, 40), (12, 36, 40, 13, 37, 41)]:
        sub = want[box_slices(b)]
        got = read_zarr(fn, input_bbox=b, out=buf)
        assert ic.bits_equal(got, sub[0] if sub.shape[0] == 1 else sub), b


@pytest.mark.parametrize("shard", [None, SHARD], ids=["v3", "v3Sharded"])
def test_matlab_v3_matlab_layout_reads(tmp_path, shard):
    # read_zarr_matlab_layout: MATLAB's (y, x, z) array as it is stored, the v2 array's bytes
    m = ic.make_data("uint16", M, "random", 5)
    v3, v2 = tmp_path / "v3.zarr", tmp_path / "v2.zarr"
    _v3_matlab(v3, m, _block_of(shard), shard)
    _v2_matlab(v2, m, _block_of(shard), shard)
    for b in (None, (1, 2, 3, 9, 30, 40)):
        got = read_zarr_matlab_layout(v3, input_bbox=b)
        assert ic.bits_equal(got, read_zarr_matlab_layout(v2, input_bbox=b))
        assert ic.bits_equal(np.swapaxes(got, 1, 2), read_zarr(v2, input_bbox=b))


def test_matlab_v3_read_is_one_volume(tmp_path):
    # the planes are turned around in cpp-zarr's buffer, as for MATLAB's v2 arrays
    import tracemalloc

    from petakit5d import _ext

    if not _ext.available("io"):
        pytest.skip("petakit5d._ext.io is not built")
    m = ic.make_data("uint16", (300, 200, 20), "random", 6)
    fn = tmp_path / "m.zarr"
    _v3_matlab(fn, m, (256, 128, 16), (128, 128, 8))
    tracemalloc.start()
    out = read_zarr(fn)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert ic.bits_equal(out, from_matlab(m))
    assert peak <= 1.05 * m.nbytes


def test_matlab_v3_region_writes_are_refused(tmp_path):
    m = ic.make_data("uint16", M, "random", 7)
    fn = tmp_path / "m.zarr"
    _v3_matlab(fn, m, SHARD_BLOCK, SHARD)
    with pytest.raises(ValueError, match="MATLAB's layout"):
        write_zarr(np.zeros((2, 3, 4), np.uint16), fn, bbox=(0, 0, 0, 2, 3, 4), create=False)
    assert ic.bits_equal(read_zarr(fn), from_matlab(m))


def test_matlab_layout_callers_see_matlab_v3_arrays(tmp_path):
    # the deskew's file reader takes MATLAB's layout as it is; the stitching's reuse of a
    # temporary result needs the port's own layout
    from petakit5d.deskew_rotate.file import _matlab_layout_zarr

    m = ic.make_data("uint16", M, "random", 8)
    fn, own = tmp_path / "m.zarr", tmp_path / "own.zarr"
    _v3_matlab(fn, m, SHARD_BLOCK, SHARD)
    write_zarr(from_matlab(m), own, block_size=(10, 32, 32), shard_size=(5, 16, 16))
    assert _matlab_layout_zarr(str(fn)) and not _matlab_layout_zarr(str(own))


# --- other axis orders: the rule of cpp-zarr's reader, and the port's refusal --------------------


def _native_v3(fn, shard):
    vol = np.ascontiguousarray(ic.make_data("uint16", IM, "random", 9))
    if shard:
        write_zarr(vol, fn, block_size=(10, 32, 32), shard_size=(5, 16, 16))
    else:
        cppzarr.write_zarr(str(fn), vol, order="C", zarr_format=3, chunks=[5, 16, 16])
    return vol


def _codecs(meta, shard):
    return meta["codecs"][0]["configuration"]["codecs"] if shard else meta["codecs"]


@pytest.mark.parametrize("shard", [False, True], ids=["v3", "v3Sharded"])
@pytest.mark.parametrize("order", [[0, 1, 2], "C"], ids=["identity", "C"])
def test_the_identity_transpose_is_the_ports_layout(tmp_path, shard, order):
    fn = tmp_path / "n.zarr"
    vol = _native_v3(fn, shard)
    meta = _zjson(fn)
    _codecs(meta, shard).insert(0, {"configuration": {"order": order}, "name": "transpose"})
    _set_zjson(fn, meta)
    assert get_zarr_info(fn).axes == "zyx" and get_zarr_info(fn).order == "C"
    assert get_image_size(fn) == IM and ic.bits_equal(read_zarr(fn), vol)


@pytest.mark.parametrize("shard", [None, SHARD], ids=["v3", "v3Sharded"])
def test_the_F_order_text_is_matlabs_layout(tmp_path, shard):
    # cpp-zarr takes the order "F" for the reversal
    m = ic.make_data("uint16", M, "random", 10)
    fn = tmp_path / "m.zarr"
    _v3_matlab(fn, m, _block_of(shard), shard)
    meta = _zjson(fn)
    for c in _codecs(meta, shard):
        if c["name"] == "transpose":
            c["configuration"]["order"] = "F"
    _set_zjson(fn, meta)
    assert get_zarr_info(fn).axes == "yxz" and get_image_size(fn) == IM
    assert ic.bits_equal(read_zarr(fn), from_matlab(m))


def _refused(fn, match=None):
    for call in (
        lambda: get_image_size(fn),
        lambda: get_zarr_info(fn),
        lambda: read_zarr(fn),
        lambda: read_zarr(fn, input_bbox=(0, 0, 0, 2, 3, 4)),
        lambda: read_zarr_matlab_layout(fn),
        lambda: write_zarr(
            np.zeros((2, 3, 4), np.uint16), fn, bbox=(0, 0, 0, 2, 3, 4), create=False
        ),
        lambda: write_zarr_block(fn, (0, 0, 0), np.zeros((2, 3, 4), np.uint16)),
    ):
        with pytest.raises(ZarrLayoutError, match=match) as e:
            call()
        assert e.value.identifier == LAYOUT_ID == "petakit5d:io:unsupportedLayout"
        assert isinstance(e.value, ValueError)


@pytest.mark.parametrize("shard", [False, True], ids=["v3", "v3Sharded"])
@pytest.mark.parametrize("order", [[1, 0, 2], [0, 2, 1], [2, 0, 1], [1, 2, 0]])
def test_other_axis_orders_are_refused(tmp_path, shard, order):
    # cpp-zarr reads these (the array of its shape); which axis is z, y or x is not known, so
    # the port refuses them rather than guess. axes= says which it is.
    fn = tmp_path / "n.zarr"
    _native_v3(fn, shard)
    meta = _zjson(fn)
    _codecs(meta, shard).insert(0, _tr(order))
    _set_zjson(fn, meta)
    assert np.asarray(cppzarr.read_zarr(str(fn))).shape == IM
    _refused(fn)
    assert ic.bits_equal(read_zarr(fn, axes="zyx"), cppzarr.read_zarr(str(fn)))
    assert read_zarr(fn, axes="yxz").shape == (41, 13, 37)


def _tr(order):
    return {"configuration": {"order": order}, "name": "transpose"}


# cpp-zarr's reader refuses these: so does the port, for sizes and info too, naming cpp-zarr's
# reason. (codecs: the sharded array's top-level codecs, or the array's own codecs without its
# transpose; where the transposes go in)
_PERM = "not a permutation"
_UNREADABLE = {
    "outsideShards": ("top", 0, [_tr([0, 1, 2])], "outside its shards"),
    "twoTransposes": ("chunk", 0, [_tr([2, 1, 0]), _tr([2, 1, 0])], "more than one transpose"),
    "notAPermutation": ("chunk", 0, [_tr([0, 0, 1])], _PERM),
    "tooFewAxes": ("chunk", 0, [_tr([1, 0])], _PERM),
    "notIntegers": ("chunk", 0, [_tr([2.0, 1, 0])], _PERM),
    "noOrder": ("chunk", 0, [{"name": "transpose"}], _PERM),
    "afterBytes": ("chunk", 1, [_tr([2, 1, 0])], "after its array-to-bytes codec"),
    "unknownCodecFirst": ("chunk", 0, [{"name": "foo"}, _tr([2, 1, 0])], "'foo' codec is not"),
    # shards inside shards (cpp-zarr: the inner codecs take no sharding), the transpose in the
    # middle or innermost
    "shardsInShardsMiddle": ("inner", 1, None, "shards inside shards"),
    "shardsInShardsInnermost": ("inner", 0, None, "shards inside shards"),
}


@pytest.mark.parametrize("what", list(_UNREADABLE))
def test_transposes_cpp_zarr_does_not_read_are_refused(tmp_path, what):
    where, at, put, why = _UNREADABLE[what]
    m = ic.make_data("uint16", M, "random", 11)
    fn = tmp_path / "m.zarr"
    if where == "inner":
        # the inner codecs [transpose, bytes, blosc] made [transpose, sharding_indexed{the same}]
        # (at=1) or [sharding_indexed{the same}] (at=0)
        _v3_matlab(fn, m, SHARD_BLOCK, SHARD)
        meta = _zjson(fn)
        cfg = meta["codecs"][0]["configuration"]
        inner = cfg["codecs"]
        nested = {"configuration": {**cfg, "codecs": inner[at:]}, "name": "sharding_indexed"}
        cfg["codecs"] = inner[:at] + [nested]
        _set_zjson(fn, meta)
        with pytest.raises(Exception, match="(?i)shards"):
            cppzarr.read_zarr(str(fn))
        _refused(fn, why)
        return
    if where == "top":
        _v3_matlab(fn, m, SHARD_BLOCK, SHARD)
        meta = _zjson(fn)
        codecs = meta["codecs"]
    else:
        _v3_matlab(fn, m)
        meta = _zjson(fn)
        codecs = meta["codecs"]
        codecs[:] = [c for c in codecs if c["name"] != "transpose"]
    codecs[at:at] = put
    _set_zjson(fn, meta)
    with pytest.raises(Exception, match="(?i)transpose|codec|permutation"):
        cppzarr.read_zarr(str(fn))
    _refused(fn, why)


def test_the_layout_error_is_exported():
    import petakit5d.io as io

    assert io.ZarrLayoutError is ZarrLayoutError and "ZarrLayoutError" in io.__all__


def test_arrays_of_one_axis_are_read_in_either_order(tmp_path):
    # an array of one axis is the same in both orders: cpp-zarr's v2 default (order F) is read
    # as it is, as its v3 arrays are
    a = np.arange(9, dtype=np.uint16)
    v2, v3 = tmp_path / "v2.zarr", tmp_path / "v3.zarr"
    cppzarr.write_zarr(str(v2), a, chunks=[4])
    cppzarr.write_zarr(str(v3), a, chunks=[4], zarr_format=3, order="F")
    assert json.loads((v2 / ".zarray").read_text())["order"] == "F"
    for fn in (v2, v3):
        assert get_image_size(fn) == (9,) and get_zarr_info(fn).axes == "zyx"
        assert ic.bits_equal(read_zarr(fn), a)


# --- writeZarrBlock on Zarr v3 arrays ------------------------------------------------------------


def test_write_zarr_block_on_the_ports_sharded_arrays(tmp_path):
    # the chunk index counts the shards (the chunk grid), as MATLAB's blockedImage counts the
    # blocks of its sharded .zarray; past the edge the data is cut off
    from petakit5d import matlab

    fn, fm = tmp_path / "py.zarr", tmp_path / "m.zarr"
    for f in (fn, fm):
        write_zarr(np.zeros(IM, np.uint16), f, block_size=(10, 32, 32), shard_size=(5, 16, 16))
    want = np.zeros(IM, np.uint16)
    inner = np.ascontiguousarray(ic.make_data("uint16", (10, 32, 32), "random", 14))
    edge = np.ascontiguousarray(ic.make_data("uint16", (10, 32, 32), "random", 15))
    write_zarr_block(fn, (0, 1, 0), inner)
    write_zarr_block(fn, (1, 1, 1), edge)
    want[0:10, 32:37, 0:32] = inner[:, :5, :]
    want[10:13, 32:37, 32:41] = edge[:3, :5, :9]
    assert ic.bits_equal(read_zarr(fn), want)
    # the MATLAB-name layer: 1-based [y x z] block subscripts, MATLAB's (y, x, z) block
    matlab.writeZarrBlock(str(fm), [2, 1, 1], to_matlab(inner), 1, "w")
    matlab.writeZarrBlock(str(fm), [2, 2, 2], to_matlab(edge), 1, "r")
    assert ic.bits_equal(read_zarr(fm), want)


@pytest.mark.parametrize("kind", ["v2", "v2Sharded", "v3", "v3Sharded"])
def test_write_zarr_block_refuses_matlabs_layout(tmp_path, kind):
    m = ic.make_data("uint16", M, "random", 16)
    fn = tmp_path / "m.zarr"
    shard = SHARD if kind.endswith("Sharded") else None
    (_v3_matlab if kind.startswith("v3") else _v2_matlab)(fn, m, _block_of(shard), shard)
    before = read_zarr(fn)
    # (the chunk index (0, 0, 3) is past the file's [ny, nx, nz] grid: the layout is checked first)
    for sub in ((0, 0, 0), (0, 0, 3)):
        with pytest.raises(ValueError, match="MATLAB's layout"):
            write_zarr_block(fn, sub, np.zeros((5, 16, 16), np.uint16))
    assert ic.bits_equal(read_zarr(fn), before)


# --- MATLAB oracle ------------------------------------------------------------------------------
# MATLAB writes its v2 array (writezarr, with and without shardSize), turns it into Zarr v3 with
# convertZarrToV3 and reads it back with readzarr (whole and by boxes); the port makes the same
# file with cpp-zarr (the v2 array as the mex writes it, then convert_to_v3) and reads it through
# read_zarr and the MATLAB-name layer's readzarr. MATLAB's zarr.json text is the second output:
# the transpose sits where the port's tests above put it.


def _v3case_py(m, block, shard, bbox, work):
    from petakit5d import matlab

    fn = Path(work + "m.zarr")
    _v3_matlab(fn, m, tuple(block), tuple(shard) if len(shard) else None, "convert")
    b = box_from_matlab(bbox) if len(bbox) else None
    got = to_matlab(read_zarr(fn, input_bbox=b))
    via = (
        matlab.readzarr(str(fn), "inputBbox", list(bbox)) if len(bbox) else matlab.readzarr(str(fn))
    )
    if not ic.bits_equal(got, via):
        raise AssertionError("read_zarr and the MATLAB-name layer's readzarr differ")
    return got, (fn / "zarr.json").read_text()


_V3CASES = []
for _dt in ic.ZARR_WRAPPER_DTYPES:
    for _sh, _blk in [([], list(BLOCK)), (list(SHARD), list(SHARD_BLOCK))]:
        for _k, _bb in enumerate([[], [3, 5, 2, 30, 33, 11], [33, 1, 11, 37, 16, 13]]):
            if _dt != "uint16" and _k:
                continue
            _V3CASES.append(
                Case(
                    f"zarr_v3_{_dt}_{'sharded' if _sh else 'chunks'}_box{_k}",
                    code=(
                        "fn = fullfile(work, 'm.zarr'); "
                        "if isempty(in{3}), writezarr(in{1}, fn, 'blockSize', in{2}); "
                        "else, writezarr(in{1}, fn, 'blockSize', in{2}, 'shardSize', in{3}); end; "
                        "convertZarrToV3(fn); "
                        "if isempty(in{4}), out{1} = readzarr(fn); "
                        "else, out{1} = readzarr(fn, 'inputBbox', in{4}); end; "
                        "out{2} = fileread(fullfile(fn, 'zarr.json'));"
                    ),
                    args=[In("m"), _blk, _sh, _bb],
                    nargout=2,
                    python=_v3case_py,
                    py_args=[In("m"), _blk, _sh, _bb, Work()],
                    inputs={
                        "m": Value(lambda dt=_dt: ic.make_data(dt, M, "random", ic.seed_of(dt)))
                    },
                    files=False,
                )
            )
_V3CASES.append(
    Case(
        "zarr_v3_image2d",
        code=(
            "fn = fullfile(work, 'm.zarr'); writezarr(in{1}, fn); convertZarrToV3(fn); "
            "out{1} = readzarr(fn); out{2} = fileread(fullfile(fn, 'zarr.json'));"
        ),
        args=[In("m")],
        nargout=2,
        python=lambda m, work: _v3case_py(m, (500, 500, 500), [], [], work),
        py_args=[In("m"), Work()],
        inputs={"m": Value(lambda: ic.make_data("uint16", (21, 17), "random", 38))},
        files=False,
    )
)


# Which of MATLAB's writers make v3 arrays: writezarr (createzarr) never does, with or without
# shardSize (a v2 .zarray in order F, sharded through its codecs; the same text and values as the
# file this module's tests take for MATLAB's v2 array); the mex itself does when given
# 'zarr_format', 3 (createZarrFile, then parallelWriteZarr writes into it), in order F: a v3 array
# whose transpose sits at the top, or inside the shards, the same zarr.json and values as cpp-zarr's
# write_zarr(order='F', zarr_format=3).


def _writezarr_py(m, block, shard, work):
    fn = Path(work + "m.zarr")
    _v2_matlab(fn, m, tuple(block), tuple(shard) if len(shard) else None)
    return (
        (fn / ".zarray").is_file(),
        (fn / "zarr.json").is_file(),
        (fn / ".zarray").read_text(),
        to_matlab(read_zarr(fn)),
    )


def _format3_py(m, block, shard, work):
    fn = Path(work + "m.zarr")
    kw = {"chunks": list(shard), "shards": list(block)} if len(shard) else {"chunks": list(block)}
    cppzarr.write_zarr(
        str(fn),
        np.asfortranarray(m),
        cname="zstd",
        clevel=1,
        order="F",
        dimension_separator=".",
        zarr_format=3,
        **kw,
    )
    return to_matlab(read_zarr(fn)), (fn / "zarr.json").read_text(), (fn / ".zarray").is_file()


for _sh, _blk in [([], list(BLOCK)), (list(SHARD), list(SHARD_BLOCK))]:
    _tag = "sharded" if _sh else "chunks"
    _m = Value(lambda: ic.make_data("uint16", M, "random", 12))
    _V3CASES.append(
        Case(
            f"zarr_writezarr_{_tag}_is_v2",
            code=(
                "fn = fullfile(work, 'm.zarr'); "
                "if isempty(in{3}), writezarr(in{1}, fn, 'blockSize', in{2}); "
                "else, writezarr(in{1}, fn, 'blockSize', in{2}, 'shardSize', in{3}); end; "
                "out{1} = isfile(fullfile(fn, '.zarray')); "
                "out{2} = isfile(fullfile(fn, 'zarr.json')); "
                "out{3} = fileread(fullfile(fn, '.zarray')); out{4} = readzarr(fn);"
            ),
            args=[In("m"), _blk, _sh],
            nargout=4,
            python=_writezarr_py,
            py_args=[In("m"), _blk, _sh, Work()],
            inputs={"m": _m},
            files=False,
        )
    )
    _V3CASES.append(
        Case(
            f"zarr_mex_format3_{_tag}",
            code=(
                "fn = fullfile(work, 'm.zarr'); "
                "a = {'dtype', 'u2', 'order', 'F', 'shape', size(in{1}), 'cname', 'zstd', "
                "'clevel', 1, 'dimension_separator', '.', 'zarr_format', 3}; "
                "if isempty(in{3}), createZarrFile(fn, 'chunks', in{2}, a{:}); "
                "else, createZarrFile(fn, 'chunks', in{2}, 'chunk_shape', in{3}, a{:}); end; "
                "parallelWriteZarr(fn, in{1}, 'bbox', [1, 1, 1, size(in{1})]); "
                "out{1} = readzarr(fn); out{2} = fileread(fullfile(fn, 'zarr.json')); "
                "out{3} = isfile(fullfile(fn, '.zarray'));"
            ),
            args=[In("m"), _blk, _sh],
            nargout=3,
            python=_format3_py,
            py_args=[In("m"), _blk, _sh, Work()],
            inputs={"m": _m},
            files=False,
        )
    )


@oracle.parametrize(_V3CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)
