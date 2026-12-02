"""The stitching's edge erosion (petakit5d.stitch.tile_functions): erodeVolumeBy2DProjection
against MATLAB's, the two forms of MATLAB code the frame writes for it read by
``parse_tile_function`` (the flat-field forms: test_tiles.py), and the dark subtraction
``@(x) uint16(max(single(x) - single(imread('dark.tif')), 0) + 1)`` with the class functions,
max and min and the arithmetic of arrays it uses, against MATLAB's ``str2func`` of the same text
(darks of other classes, sizes and pages, NaN and infinite values, rounding and saturation, the
order of -0 and 0), and in the stitching, the conversion and the MATLAB-name layer."""

from __future__ import annotations

import os

import numpy as np
import pytest

from petakit5d.core.arrays import to_matlab
from petakit5d.core.dtypes import NAN
from petakit5d.stitch import tile_functions as TF
from petakit5d.testing import oracle
from petakit5d.testing.cases import Case, In, InPath, Tree, Value, Vol
from petakit5d.testing.synth import CounterRNG, write_tiff

SHAPE = (11, 13, 17)  # (z, y, x): not cubic


def volume(kind: str = "uint16", holes: bool = True, seed: int = 0) -> np.ndarray:
    """random positive values; with holes, columns along y of zeros near the edges (so the
    projection is not full) and a zero corner"""
    v = CounterRNG(seed, f"tf/{kind}").integers(1, 3000, SHAPE).astype(np.uint16)
    if holes:
        v[:, :, :2] = 0
        v[:3, :, 9] = 0
        v[8:, :, 12:] = 0
    if kind == "single":
        v = v.astype(np.float32)
        if holes:
            v[5, 4, 6] = NAN
            v[:, :, 15] = NAN
    return np.ascontiguousarray(v)


def _matlab(v):
    return Value(lambda: to_matlab(v))


def erode_case(cid, vol, esize):
    return Case(
        f"erode.{cid}",
        matlab="erodeVolumeBy2DProjection",
        args=[Vol(In("v")), esize],
        python=TF.erode_volume_by_2d_projection,
        out_roles=("vol",),
        inputs={"v": _matlab(vol)},
    )


def code_case(cid, code, vol):
    return Case(
        f"code.{cid}",
        code=f"f = str2func('{code}'); out = {{f(in{{1}})}};",
        args=[Vol(In("v"))],
        python=lambda v: TF.parse_tile_function(code)(v),
        out_roles=("vol",),
        inputs={"v": _matlab(vol)},
    )


CASES = [
    erode_case("holes_2", volume(), 2),
    erode_case("holes_3", volume(), 3),
    erode_case("full_2", volume(holes=False), 2),
    erode_case("zero", volume(), 0),
    erode_case("single_nan", volume("single"), 2),
    erode_case("image", np.ascontiguousarray(volume()[0]), 2),
    code_case("plain", "@(x)erodeVolumeBy2DProjection(x,2)", volume()),
    code_case("offset", "@(x)erodeVolumeBy2DProjection(x+1,2)", volume()),
    code_case("offset_single", "@(x)erodeVolumeBy2DProjection(x+1,3)", volume("single")),
]


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)


def test_other_matlab_code_is_refused():
    with pytest.raises(NotImplementedError) as err:
        TF.parse_tile_function("@(x) imgaussfilt(x, 2)")
    assert err.value.identifier == TF.UNSUPPORTED_ID


def test_the_offset_saturates_uint16():
    v = np.full(SHAPE, 65535, np.uint16)
    out = TF.parse_tile_function("@(x)erodeVolumeBy2DProjection(x+1,1)")(v)
    assert out.dtype == np.uint16 and out[5, 6, 7] == 65535 and out[0, 6, 7] == 0


@pytest.mark.parametrize("kind", ["uint16", "single"])
def test_threads_do_not_change_the_result(kind):
    v = np.ascontiguousarray(np.tile(volume(kind), (40, 20, 4)))  # big enough to be split
    one = TF.erode_volume_by_2d_projection(v, 2, num_threads=1)
    many = TF.erode_volume_by_2d_projection(v, 2, num_threads=7)
    assert one.tobytes() == many.tobytes()


def test_a_full_projection_erodes_its_border_and_the_y_rows():
    v = np.ones(SHAPE, np.uint16)
    out = TF.erode_volume_by_2d_projection(v, 2)
    want = np.zeros(SHAPE, np.uint16)
    want[2:-2, 2:-2, 2:-2] = 1
    np.testing.assert_array_equal(out, want)


def test_an_image_keeps_its_values():
    """(MATLAB's vol .* (vol ~= 0)) negative values stay"""
    im = np.array([[-1.5, 0, 2], [3, -0.0, -4]], np.float32)
    out = TF.erode_volume_by_2d_projection(im, 2)
    assert out.tobytes() == im.tobytes()


# ---------------------------------------------------------------------------------------------
# dark.*, ext.*, arr.*: the dark subtraction and its parts, by MATLAB's str2func
# ---------------------------------------------------------------------------------------------

PLANE = SHAPE[1:]  # MATLAB's 13 x 17 image
NAN32_B = np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]
LAB = "@(x) uint16(max(single(x) - single(imread('d/dark.tif')), 0) + 1)"


def dark() -> np.ndarray:
    """a camera's mean dark (single, multiples of 1/8 near 100) with saturating, half-way,
    NaN, infinite and -0 values in its first rows"""
    d = CounterRNG(5, "tf/dark").integers(700, 900, PLANE).astype(np.float32) / np.float32(8)
    d[0, :6] = [-3.25, 0.5, -0.5, 119.5, 0.0, 0.25]
    d[1, :5] = [NAN, NAN32_B, np.inf, -np.inf, -0.0]
    d[2, 0] = 0.0
    return np.ascontiguousarray(d)


def dark_volume(kind: str = "uint16") -> np.ndarray:
    """values around the dark's (most below it), saturation in the first rows; single: also
    negative values, NaN of two payloads, 0 and -0"""
    v = CounterRNG(6, f"tf/dv/{kind}").integers(0, 400, SHAPE).astype(np.uint16)
    v[:, 0, :6] = [65535, 65534, 65533, 120, 0, 65535]
    if kind == "single":
        v = v.astype(np.float32) - np.float32(150.25)
        v[:, 0, :6] = [65535, 65534.5, -0.0, 0.0, -0.0, 70000]
        v[2, 3, 4] = NAN
        v[:, 4, 9] = NAN32_B
        v[:, 2, 0] = -0.0
        v[:, 2, 1] = 0.0
    if kind == "single_inf":
        # (infinite values where the dark has them, for Inf - Inf and Inf + -Inf)
        v = dark_volume("single")
        v[:, 1, 2] = np.inf
        v[:, 1, 3] = np.inf
        v[:, 1, 4] = -np.inf
        return v
    if kind == "int8":
        v = ((v % 250).astype(np.int16) - 125).astype(np.int8)
    return np.ascontiguousarray(v)


def _darks(folder) -> None:
    d = dark()
    write_tiff(os.path.join(folder, "dark.tif"), d)
    u = CounterRNG(7, "tf/dark16").integers(90, 110, PLANE).astype(np.uint16)
    u[0, :3] = [0, 65535, 1]
    write_tiff(os.path.join(folder, "dark_u16.tif"), u)
    # (doubles that single rounds: thirds, and values between two singles)
    f = d.astype(np.float64) / 3.0
    f[3, :3] = [100 + 2.0**-20, 100 + 3 * 2.0**-18, 0.1]
    write_tiff(os.path.join(folder, "dark_f64.tif"), np.where(np.isfinite(f), f, 7.0))
    write_tiff(os.path.join(folder, "dark_small.tif"), np.ascontiguousarray(d[:, :16]))
    write_tiff(os.path.join(folder, "dark_row.tif"), np.ascontiguousarray(d[5:6]))
    pages = np.stack([np.where(np.isfinite(d), d, 1), d * 2, d + 7]).astype(np.float32)
    write_tiff(os.path.join(folder, "dark_pages.tif"), np.ascontiguousarray(pages))


def _py_text(v, text, _d):
    return TF.parse_tile_function(text)(v)


def _not_a_tiff(folder) -> None:
    with open(os.path.join(folder, "bad.tif"), "wb") as f:  # the same bytes on Windows
        f.write(b"not a tiff\n")


def text_case(cid, text, vol, error=False, tree=_darks):
    return Case(
        cid,
        code="f = str2func(in{2}); out = {f(in{1})};",
        args=[Vol(In("v")), text, InPath("d")],
        python=_py_text,
        out_roles=("vol",),
        inputs={"v": _matlab(vol), "d": Tree(tree, "d")},
        expect_error=error,
        py_error=(TF.TileFunctionError,),
    )


def _lab(name: str) -> str:
    return LAB.replace("dark.tif", name)


def _at(text: str, folder) -> str:
    """the text with the folder d/ at another place"""
    return text.replace("'d/", "'" + str(folder).replace("'", "''") + "/")


DARK_CASES = [
    text_case("dark.lab", LAB, dark_volume()),
    text_case(
        "dark.lab_spaces_name",
        "@( vol )uint16( max( single( vol )-single( imread( 'd/dark.tif' ) ) , 0 )+1 )",
        dark_volume(),
    ),
    text_case("dark.lab_double_quotes", LAB.replace("'", '"'), dark_volume()),
    text_case("dark.lab_single_volume", LAB, dark_volume("single")),
    text_case("dark.lab_image", LAB, np.ascontiguousarray(dark_volume()[4])),
    text_case("dark.uint16_dark", _lab("dark_u16.tif"), dark_volume()),
    text_case("dark.double_dark", _lab("dark_f64.tif"), dark_volume()),
    text_case("dark.first_page", _lab("dark_pages.tif"), dark_volume()),
    text_case("dark.row_expands", _lab("dark_row.tif"), dark_volume()),
    text_case(
        "dark.other_size", _lab("dark_small.tif"), dark_volume(), "MATLAB:sizeDimensionsMustMatch"
    ),
    text_case("dark.missing", _lab("none.tif"), dark_volume(), True),
    text_case(
        "dark.no_clamp", "@(x) uint16(single(x) - single(imread('d/dark.tif')))", dark_volume()
    ),
    text_case(
        "dark.dark_plus_half",
        "@(x) uint16(max(single(x) - (single(imread('d/dark.tif')) + 0.5), 0))",
        dark_volume(),
    ),
    text_case(
        "dark.double_uint8_min",
        "@(x) uint8(min(double(x) - double(imread('d/dark.tif')), 200) + 0.5)",
        dark_volume(),
    ),
    text_case(
        "dark.then_erode",
        f"@(x) erodeVolumeBy2DProjection({LAB[5:]}, 2)",
        dark_volume(),
    ),
    text_case(
        "dark.erode_first",
        "@(x) uint16(max(single(erodeVolumeBy2DProjection(x, 2)) - single(imread('d/dark.tif')),"
        " 0) + 1)",
        dark_volume(),
    ),
    text_case("dark.uint16_minus_uint16_dark", "@(x) x - imread('d/dark_u16.tif')", dark_volume()),
    text_case(
        "dark.uint16_minus_single_dark", "@(x) x - imread('d/dark.tif')", dark_volume(), True
    ),
    text_case("ext.max_0_single", "@(x) max(x, 0)", dark_volume("single")),
    text_case("ext.max_neg0_single", "@(x) max(x, -0)", dark_volume("single")),
    text_case("ext.min_0_single", "@(x) min(x, 0)", dark_volume("single")),
    text_case("ext.min_neg0_single", "@(x) min(x, -0)", dark_volume("single")),
    text_case("ext.max_half_uint16", "@(x) max(x, 2.5) - 2", dark_volume()),
    text_case("ext.min_above_range_uint16", "@(x) min(x, 70000)", dark_volume()),
    text_case("ext.max_int8", "@(x) max(x, -0.5)", dark_volume("int8")),
    text_case("arr.x_plus_x", "@(x) x + x", dark_volume()),
    text_case(
        "arr.single_minus_single_dark",
        "@(x) single(x) - single(imread('d/dark.tif'))",
        dark_volume("single_inf"),
    ),
    text_case(
        "arr.single_dark_plus_single",
        "@(x) single(imread('d/dark.tif')) + x",
        dark_volume("single_inf"),
    ),
    text_case(
        "arr.double_dark_minus_double",
        "@(x) double(imread('d/dark.tif')) - double(x)",
        dark_volume("single_inf"),
    ),
    text_case("ext.max_nan_single", "@(x) max(x, 1e999 - 1e999)", dark_volume("single")),
    text_case("ext.min_nan_uint16", "@(x) min(x, 1e999 - 1e999)", dark_volume()),
    text_case("ext.max_tiny_single", "@(x) max(x, 1e-50)", dark_volume("single")),
    text_case("ext.min_neg_tiny_single", "@(x) min(x, -1e-50)", dark_volume("single")),
    text_case("ext.max_neg_tiny_single", "@(x) max(x, -1e-50)", dark_volume("single")),
    text_case("ext.min_tiny_single", "@(x) min(x, 1e-50)", dark_volume("single")),
    text_case("arr.uint16_plus_inf", "@(x) x + 1e999", dark_volume()),
    text_case("arr.uint16_minus_nan", "@(x) x - (1e999 - 1e999)", dark_volume()),
    text_case("arr.image_minus_inf", "@(x) x - 1e999", np.ascontiguousarray(dark_volume()[4])),
    text_case(
        "dark.not_a_tiff",
        "@(x) single(x) - single(imread('d/bad.tif'))",
        dark_volume(),
        "MATLAB:imagesci:imread:fileFormat",
        tree=_not_a_tiff,
    ),
    text_case("arr.single_minus_double_x", "@(x) single(x) - (double(x) + 0.1)", dark_volume()),
    text_case("arr.uint8_of_single", "@(x) uint8(x)", dark_volume("single")),
    text_case("arr.double_of_int8", "@(x) double(x) - 0.25", dark_volume("int8")),
]


@oracle.parametrize(DARK_CASES)
def test_dark_matlab(case, tmp_path):
    oracle.check(case, tmp_path)


def _lab_reference(v: np.ndarray, d: np.ndarray) -> np.ndarray:
    """the dark subtraction written out: single difference, NaN and values below 0 to 0, + 1,
    uint16's rounding of a single array and saturation"""
    from petakit5d.core.dtypes import to_class

    r = v.astype(np.float32) - d.astype(np.float32)
    r = np.where(r > 0, r, np.float32(0)) + np.float32(1)
    return to_class(r, "uint16")


@pytest.mark.parametrize(
    "text",
    [
        "@(x) max(x)",
        "@(x) max(x, [], 3)",
        "@(x) max(x, x)",
        "@(x) max(0, x)",
        "@(x) min(x, 'a')",
        "@(x) uint16(x, 2)",
        "@(x) int16(x)",
        "@(x) uint16(3) + x",
        "@(x) imread('d.png') - x",
        "@(x) imread('d.tif', 2) - x",
        "@(x) imread(x)",
        "@(x) single(imread('d.tif'))",
        "@(x) -x",
        "@(x) x - -imread('d.tif')",
        "@(x) single(x) .* single(imread('d.tif'))",
        "@(x) processFFCorrectionFrame(x, imread('f.tif'), 'b.tif', 1)",
        "@(x) erodeVolumeBy2DProjection(imread('f.tif'), 1)",
        "@(x) erodeVolumeBy2DProjection(imread('f.tif'), 1) + x",
        "@(x) x + \u0663",
        "@(x)\u00a0x + 1",
    ],
)
def test_other_forms_are_refused(text):
    with pytest.raises(NotImplementedError) as err:
        TF.parse_tile_function(text)
    assert err.value.identifier == TF.UNSUPPORTED_ID


def test_deep_nesting_is_refused():
    with pytest.raises(NotImplementedError) as err:
        TF.parse_tile_function("@(x) " + "(" * 3000 + "x" + ")" * 3000)
    assert err.value.identifier == TF.UNSUPPORTED_ID


def test_the_dark_is_read_once(tmp_path, monkeypatch):
    _darks(str(tmp_path))
    reads = []
    real = TF._imread
    monkeypatch.setattr(TF, "_imread", lambda p: reads.append(p) or real(p))
    f = TF.parse_tile_function(_at(LAB, tmp_path))
    v = dark_volume()
    first = f(v)
    for _ in range(3):
        assert f(v).tobytes() == first.tobytes()
    assert len(reads) == 1
    assert first.tobytes() == _lab_reference(v, dark()).tobytes()


@pytest.mark.parametrize("block", [1, 2 * 13 * 17, 1 << 22])
def test_z_ranges_do_not_change_the_result(tmp_path, monkeypatch, block):
    _darks(str(tmp_path))
    monkeypatch.setattr(TF, "_BLOCK", block)
    v = np.ascontiguousarray(np.tile(dark_volume(), (5, 1, 1)))
    f = TF.parse_tile_function(_at(LAB, tmp_path))
    assert f(v).tobytes() == _lab_reference(v, dark()).tobytes()


def test_one_voxel_ranges_round_as_the_whole_array(monkeypatch):
    """uint16 of a single array of 2 or more elements rounds floor(|x| + 0.5) in single, also
    when each z range holds one voxel"""
    monkeypatch.setattr(TF, "_BLOCK", 1)
    v = np.full((3, 1, 1), np.nextafter(np.float32(0.5), np.float32(0)), np.float32)
    assert TF.parse_tile_function("@(x) uint16(x)")(v).ravel().tolist() == [1, 1, 1]


def test_a_volume_used_twice_is_not_overwritten():
    v = dark_volume()
    f = TF.parse_tile_function("@(x) erodeVolumeBy2DProjection(x, 1) + x")
    want = f(v)
    w = v.copy()
    assert f(w, owned=True).tobytes() == want.tobytes()
    assert w.tobytes() == v.tobytes()


def test_nan_results_are_matlabs_on_every_platform():
    a = np.array([NAN32_B, 1, np.inf, np.nan], np.float32)
    b = np.array([NAN, NAN32_B, np.inf, 1], np.float32)
    r = TF._binary("-", a, b).view(np.uint32).tolist()
    assert r[0] == 0x7FC00001 and r[1] == 0x7FC00001 and r[2] == 0xFFC00000
    assert r[3] == np.float32(np.nan).view(np.uint32)


def test_errors_are_matlabs(tmp_path):
    _darks(str(tmp_path))
    v = dark_volume()
    with pytest.raises(TF.TileFunctionError) as err:
        TF.parse_tile_function(_at(_lab("dark_small.tif"), tmp_path))(v)
    assert err.value.identifier == "MATLAB:sizeDimensionsMustMatch"
    with pytest.raises(TF.TileFunctionError) as err:
        TF.parse_tile_function(f"@(x) x - imread('{tmp_path}/dark.tif')")(v)
    assert err.value.identifier == "MATLAB:mixedClasses"
    with pytest.raises(TF.TileFunctionError) as err:
        TF.parse_tile_function(f"@(x) x - imread('{tmp_path}/none.tif')")(v)
    assert err.value.identifier == "MATLAB:imagesci:imread:fileDoesNotExist"


# ---------------------------------------------------------------------------------------------
# the dark subtraction where tile functions are taken
# ---------------------------------------------------------------------------------------------


def _lab_at(folder) -> tuple[str, np.ndarray]:
    _darks(str(folder))
    return _at(LAB, folder), dark()


def test_dark_in_the_conversion_from_a_mat_function_file(tmp_path):
    from petakit5d.io import convert, read_zarr, write_mat

    text, d = _lab_at(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    v = dark_volume()
    write_tiff(data / "t_CamA.tif", v)
    write_mat(tmp_path / "fun.mat", {"usrFun": text})
    convert.tiff_to_zarr_dataset(
        str(data) + "/", channel_patterns=("CamA",), parse_cluster=False,
        process_fun_path=str(tmp_path / "fun.mat"),
    )  # fmt: skip
    got = read_zarr(str(data / "zarr" / "t_CamA.zarr"))
    assert got.tobytes() == _lab_reference(v, d).tobytes()


def test_dark_in_the_stitchings_tiles_from_a_mat_function_file(tmp_path):
    from petakit5d.io import read_zarr, write_mat
    from petakit5d.stitch import tiles
    from petakit5d.testing.synth import write_zarr

    text, d = _lab_at(tmp_path)
    v = dark_volume()
    write_zarr(str(tmp_path / "t0_CamA.zarr"), v, (4, 8, 8), "matlab")
    write_mat(tmp_path / "fun.mat", {"usrFun": text})
    tiles.process_tiles(
        [str(tmp_path / "t0_CamA.zarr")], zarr_file=True, result_dir_name="p",
        process_fun_path=[[str(tmp_path / "fun.mat")]], parse_cluster=False,
    )  # fmt: skip
    got = read_zarr(str(tmp_path / "p" / "t0_CamA.zarr"))
    assert got.tobytes() == _lab_reference(v, d).tobytes()


def test_dark_in_the_stitchings_tile_conversion(tmp_path):
    from petakit5d.io import read_zarr
    from petakit5d.stitch import tiles
    from petakit5d.testing.synth import write_zarr

    text, d = _lab_at(tmp_path)
    v = dark_volume()
    write_zarr(str(tmp_path / "t.zarr"), v, (4, 8, 8), "matlab")
    tiles.process_zarr_tile(str(tmp_path / "t.zarr"), str(tmp_path / "o.zarr"), usr_fcn=text)
    assert read_zarr(str(tmp_path / "o.zarr")).tobytes() == _lab_reference(v, d).tobytes()


def test_dark_in_the_matlab_name_layer(tmp_path):
    from petakit5d import matlab
    from petakit5d.io import read_zarr

    text, d = _lab_at(tmp_path)
    v = dark_volume()
    matlab.tiffToZarr("", str(tmp_path / "a.zarr"), to_matlab(v), "usrFcn", text)
    assert read_zarr(str(tmp_path / "a.zarr")).tobytes() == _lab_reference(v, d).tobytes()
