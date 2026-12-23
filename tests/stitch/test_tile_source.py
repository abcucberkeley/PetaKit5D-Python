"""Tiles read without a processed copy (petakit5d.stitch.tile_source, tile_functions.BlockFunction;
Python-only, parity row ST9): what they give in a box is what process_zarr_tile writes there.

The reference is always process_zarr_tile's own copy of the whole tile, read back.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from petakit5d.io import read_zarr
from petakit5d.stitch import tile_functions as TF
from petakit5d.stitch import tile_source as TS
from petakit5d.stitch import tiles as T
from petakit5d.testing.synth import CounterRNG, write_tiff, write_zarr

SHAPE = (9, 22, 26)
CHUNKS = (4, 8, 8)
BOXES = 200


def _volume(kind: str, shape=SHAPE) -> np.ndarray:
    rng = CounterRNG(5, f"ff2/{kind}/{shape}")
    if kind == "uint8":
        return rng.integers(0, 256, shape).astype(np.uint8)
    # (up to the class's end: the flat field's results wrap)
    v = rng.integers(0, 65536, shape).astype(np.uint16)
    if kind == "uint16":
        return v
    v = v.astype(np.float32) / np.float32(7)
    v.reshape(-1)[::37] = np.nan
    v.reshape(-1)[5::41] = np.float32(-3.5)
    return v.astype(np.float64) if kind == "double" else v


def _images(folder, plane=SHAPE[1:]) -> dict[str, str]:
    rng = CounterRNG(6, "ff2/images")
    ny, nx = plane
    out = {}
    # (the flat field's maximum in a corner, and images larger than the plane: both show when it is
    # prepared for a box instead of the plane)
    ff = rng.integers(300, 900, (ny + 4, nx + 6)).astype(np.uint16)
    ff[2, 3] = 4000
    for name, a in (
        ("ff", ff),
        ("bg", rng.integers(90, 110, (ny + 4, nx + 6)).astype(np.uint16)),
        ("dark", rng.integers(0, 300, (ny, nx)).astype(np.uint16)),
        ("row", rng.integers(0, 300, (1, nx)).astype(np.uint16)),
    ):
        out[name] = os.path.join(folder, name + ".tif").replace("\\", "/")
        write_tiff(out[name], a)
    return out


FUNCTIONS = {
    "none": "",
    "x": "@(x)x",
    "flat": "@(x)processFFCorrectionFrame(x,'{ff}','{bg}',1,0.25,false)",
    "flat_background": "@(x)processFFCorrectionFrame(x,'{ff}','{bg}',[],0.4,true,true)",
    "flat_offset": "@(x)processFFCorrectionFrame(x+100,'{ff}','{bg}',-20.5)-3",
    "flat_single": "@(x)processFFCorrectionFrame(x,'{ff}','{bg}',1,0.4,true,false,false)",
    "erosion_0": "@(x)erodeVolumeBy2DProjection(processFFCorrectionFrame(x,'{ff}','{bg}',1),0)",
    "plus": "@(x)x+1000",
    "minus": "@(x)500-x",
    "dark": "@(x)uint16(max(single(x)-single(imread('{dark}')),0)+1)",
    "row": "@(x)single(x)-single(imread('{row}'))",
    "min": "@(x)min(x,3000)",
    "half": "@(x)uint16(single(x)+0.49999997)",
}


def _copy(tmp, raw, name, **kw) -> np.ndarray:
    out = os.path.join(tmp, f"{name}.zarr")
    T.process_zarr_tile([raw], out, block_size=(8, 8, 4), overwrite=True, **kw)
    a = read_zarr(out)
    return a[np.newaxis] if a.ndim == 2 else a


def _boxes(size, n=BOXES, seed=1):
    r = np.random.default_rng(seed)
    out = [[0, 0, 0, *size]]
    for _ in range(n):
        lo = [int(r.integers(0, s)) for s in size]
        # (one voxel now and then)
        one = r.random() < 0.15
        out.append(
            lo
            + [
                a + 1 if one else int(r.integers(a + 1, s + 1))
                for a, s in zip(lo, size, strict=True)
            ]
        )
    return out


def _settings(fun="", flip=False, input_bbox=None, tile_out_bbox=None, resample=None):
    return {"flip_zstack": flip, "input_bbox": input_bbox, "tile_out_bbox": tile_out_bbox,
            "resample": resample, "usr_fcn": fun}  # fmt: skip


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def _check(tmp_path, v, fun, n=BOXES, layout="zyx", **kw):
    raw = str(tmp_path / "raw.zarr")
    write_zarr(raw, v, CHUNKS, *([] if layout == "zyx" else [layout]))
    s = _settings(fun, **kw)
    (src,) = TS.tile_sources([raw], [s])
    src = TS.TileSource.from_text(src.to_text())
    want = _copy(tmp_path, raw, "copy", **s)
    assert src.size == want.shape and TS.dtype_of(src) == TS.dtype_of(str(tmp_path / "copy.zarr"))
    for b in _boxes(want.shape, n):
        _same(src.read(b), np.ascontiguousarray(want[b[0] : b[3], b[1] : b[4], b[2] : b[5]]))
    _same(TS.read_whole(src), read_zarr(str(tmp_path / "copy.zarr")))


@pytest.mark.parametrize("kind", ["uint8", "uint16", "single", "double"])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_a_box_is_the_copy_s(tmp_path, name, kind):
    fun = FUNCTIONS[name].format(**_images(tmp_path))
    v = _volume(kind)
    raw = str(tmp_path / "raw.zarr")
    write_zarr(raw, v, CHUNKS)
    try:
        _copy(tmp_path, raw, "try", usr_fcn=fun)
    except Exception:
        # (MATLAB's error for this class: the tile preparation is to raise it)
        with pytest.raises(TS.CopiesNeeded, match="the tile function fails"):
            TS.tile_sources([raw], [_settings(fun)])
        return
    _check(tmp_path, v, fun)


def test_uint16_results_above_the_class_s_end_wrap_as_the_copy_s(tmp_path):
    fun = FUNCTIONS["flat"].format(**_images(tmp_path))
    v = np.full(SHAPE, 50000, np.uint16)
    _check(tmp_path, v, fun, 20)
    a = _copy(tmp_path, str(tmp_path / "raw.zarr"), "copy", usr_fcn=fun)
    assert a.min() < 5000  # (they do wrap)


@pytest.mark.parametrize("layout", ["zyx", "matlab"])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("boxes", ["none", "in", "out", "both", "open"])
@pytest.mark.parametrize("name", ["none", "flat", "dark"])
def test_boxes_and_the_flip(tmp_path, name, boxes, flip, layout):
    in_box = [1, 3, 2, 8, 20, 25]
    out_box = [2, 1, 4, 5, 15, 21]
    kw = {
        "none": {},
        "in": {"input_bbox": in_box},
        "out": {"tile_out_bbox": out_box},
        "both": {"input_bbox": in_box, "tile_out_bbox": out_box},
        "open": {"input_bbox": [1, 0, 2, None, 20, None]},
    }[boxes]
    size = {"none": SHAPE, "in": (7, 17, 23), "out": (3, 14, 17), "both": (3, 14, 17),
            "open": (8, 20, 24)}[boxes]  # fmt: skip
    fun = FUNCTIONS[name].format(**_images(tmp_path, size[1:]))
    _check(tmp_path, _volume("uint16"), fun, 60, layout, flip=flip, **kw)


@pytest.mark.parametrize("name", ["none", "flat", "dark", "half"])
@pytest.mark.parametrize("stored", ["volume", "image"])
def test_a_tile_of_one_slice(tmp_path, name, stored):
    fun = FUNCTIONS[name].format(**_images(tmp_path))
    v = _volume("uint16", (1, *SHAPE[1:]))
    raw = str(tmp_path / "raw.zarr")
    write_zarr(raw, v if stored == "volume" else v[0], CHUNKS if stored == "volume" else CHUNKS[1:])
    (src,) = TS.tile_sources([raw], [_settings(fun, flip=True)])
    want = _copy(tmp_path, raw, "copy", usr_fcn=fun, flip_zstack=True)
    assert src.size == want.shape
    for b in _boxes(want.shape, 60):
        _same(src.read(b), np.ascontiguousarray(want[b[0] : b[3], b[1] : b[4], b[2] : b[5]]))


def test_a_tile_of_one_voxel(tmp_path):
    # (MATLAB's class functions round a scalar exactly: the whole tile is one here)
    v = np.zeros((1, 1, 1), np.float32)
    v[...] = np.float32(0.49999997)
    write_zarr(str(tmp_path / "raw.zarr"), v, (1, 1, 1))
    fun = "@(x)uint16(x)"
    (src,) = TS.tile_sources([str(tmp_path / "raw.zarr")], [_settings(fun)])
    _same(src.read([0, 0, 0, 1, 1, 1]), _copy(tmp_path, src.path, "copy", usr_fcn=fun))


def test_one_voxel_of_a_larger_tile_rounds_as_the_tile(tmp_path):
    v = np.full((2, 3, 4), np.float32(0.49999997), np.float32)
    _check(tmp_path, v, "@(x)uint16(x)", 40)
    (src,) = TS.tile_sources([str(tmp_path / "raw.zarr")], [_settings("@(x)uint16(x)")])
    assert [float(src.read([z, y, x, z + 1, y + 1, x + 1])[0, 0, 0])
            for z, y, x in ((0, 0, 0), (1, 2, 3))] == [1, 1]  # fmt: skip


def test_a_box_outside_the_tile_is_refused(tmp_path):
    write_zarr(str(tmp_path / "raw.zarr"), _volume("uint16"), CHUNKS)
    (src,) = TS.tile_sources(
        [str(tmp_path / "raw.zarr")], [_settings(input_bbox=[2, 2, 2, 6, 12, 12])]
    )
    for b in ([0, 0, 0, 5, 10, 10], [-1, 0, 0, 2, 2, 2], [1, 1, 1, 1, 2, 2]):
        with pytest.raises(ValueError, match="empty or outside"):
            src.read(b)


COPIES = {
    "erosion": (_settings("@(x)erodeVolumeBy2DProjection(x,2)"), "the edge erosion needs whole"),
    "erosion_inside": (
        _settings("@(x)erodeVolumeBy2DProjection(processFFCorrectionFrame(x,'{ff}','{bg}',1),1)"),
        "the edge erosion needs whole",
    ),
    "resample": (_settings(resample=[1, 2, 2]), "resampled"),
    "python": (_settings("numpy:abs"), "Python function"),
    "unknown": (_settings("@(x)imrotate(x,3)"), "the tile function fails"),
    "no_image": (_settings("@(x)x-imread('nowhere.tif')"), "the tile function fails"),
    "other_size": (_settings("@(x)x-imread('{ff}')"), "the tile function fails"),
    "small_flat": (_settings("@(x)processFFCorrectionFrame(x,'{row}','{bg}',1)"), "function fails"),
    "box_outside": (_settings(input_bbox=[0, 0, 0, 10, 22, 26]), "input_bbox is not in the tile"),
    "box_empty": (_settings(tile_out_bbox=[0, 5, 0, 9, 5, 26]), "tile_out_bbox is not in the tile"),
    "box_of_4": (_settings(input_bbox=[0, 0, 9, 9]), "input_bbox has 4 values"),
    "box_nan": (_settings(input_bbox=[0, 0, 0, float("nan"), 22, 26]), "whole numbers"),
}


@pytest.mark.parametrize("name", COPIES)
def test_what_needs_a_copy(tmp_path, name):
    raw = str(tmp_path / "raw.zarr")
    write_zarr(raw, _volume("uint16"), CHUNKS)
    s, why = COPIES[name]
    s = {**s, "usr_fcn": s["usr_fcn"].format(**_images(tmp_path))}
    with pytest.raises(TS.CopiesNeeded, match=why):
        TS.tile_sources([raw], [s])


def test_a_flat_field_is_read_and_prepared_once_for_many_boxes(tmp_path, monkeypatch):
    from petakit5d.flatfield import correction

    calls = []
    real = correction.prepare_flat_field
    monkeypatch.setattr(
        correction, "prepare_flat_field", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    monkeypatch.setattr(
        "petakit5d.flatfield.prepare_flat_field", correction.prepare_flat_field, raising=False
    )
    _check(tmp_path, _volume("uint16"), FUNCTIONS["flat"].format(**_images(tmp_path)), 30)
    # (one for the boxes, one for the copy's whole tile)
    assert len(calls) == 2


def test_changed_names_the_file(tmp_path):
    im = _images(tmp_path)
    raw = [str(tmp_path / f"raw{k}.zarr") for k in range(2)]
    for p in raw:
        write_zarr(p, _volume("uint16"), CHUNKS)
    src = TS.tile_sources(raw, [_settings(FUNCTIONS["flat"].format(**im))] * 2)
    assert TS.changed(src) == "" and TS.changed(["nowhere.zarr"]) == ""
    os.utime(im["ff"], ns=(1, 1))
    assert TS.changed(src) == f"{im['ff']} was changed"
    src = TS.tile_sources(raw, [_settings(FUNCTIONS["flat"].format(**im))] * 2)
    os.utime(os.path.join(raw[1], ".zarray"), ns=(1, 1))
    assert TS.changed(src[:1]) == ""
    assert TS.changed(src).startswith(raw[1])
    src = TS.tile_sources(raw, [_settings()] * 2)
    os.rename(raw[0], raw[0] + "_away")
    assert TS.changed(src) == f"{raw[0]} was removed"


def test_another_flat_field_under_the_same_name_is_read_again(tmp_path):
    fun = FUNCTIONS["flat"].format(**_images(tmp_path))
    v = _volume("uint16")
    _check(tmp_path, v, fun, 3)
    im = _images(tmp_path)["ff"]
    write_tiff(im, np.full((SHAPE[1], SHAPE[2]), 777, np.uint16))
    os.utime(im, ns=(10**18, 10**18))
    _check(tmp_path, v, fun, 3)


def test_the_text_of_the_sources(tmp_path):
    raw = str(tmp_path / "raw.zarr")
    write_zarr(raw, _volume("uint16"), CHUNKS)
    src = TS.tile_sources([raw], [_settings(input_bbox=[1, 0, 0, 9, 22, 26])])
    assert TS.sources_to_text(["a.zarr"]) == ""
    assert TS.sources_from_text(["a.zarr"], "") == ["a.zarr"]
    text = TS.sources_to_text([*src, "b.zarr"])
    assert TS.sources_from_text(["copy.zarr", "b.zarr"], text) == [*src, "b.zarr"]


def test_only_the_known_steps_are_voxel_by_voxel():
    # (a function added to the parser later needs the whole tile until it is named)
    x = ("var",)
    assert TF._whole_tile_step(("call", "processFFCorrectionFrame", [x])) == ""
    assert TF._whole_tile_step(("cast", "uint16", x)) == ""
    assert TF._whole_tile_step(("cast", "uint16", ("call", "medfilt3", [x]))) == "medfilt3"
    assert TF._whole_tile_step(("cast", "uint16", ("smooth", x))) == "the step smooth"


def test_block_function_lists_its_images():
    f = TF.BlockFunction(
        "@(x)processFFCorrectionFrame(x-imread('d.tif'),'f.tif','b.tif',1)", (4, 5)
    )
    assert sorted(f.files) == ["b.tif", "d.tif", "f.tif"]
