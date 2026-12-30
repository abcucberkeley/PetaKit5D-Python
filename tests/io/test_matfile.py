"""MAT-file reading and writing (petakit5d.io.matfile).

Every case is a MATLAB expression, the value read_mat returns for it, and the other Python values
write_mat maps to the same MATLAB value. Against MATLAB (the oracle; the golden store on the
cluster, else the committed copy of its result in matfile_references/): MATLAB saves each
expression with -v7.3, -v7 and -v6 and read_mat must return the value; write_mat writes the value
in each version and MATLAB's load must give the expression's value with the same class, size,
complexity, sparsity and bits. MATLAB's side is one oracle case (``REFERENCES``), made with
``orun.sh tests/io/test_matfile.py`` and copied into the repository with
``python tests/io/test_matfile.py --refresh``. Without MATLAB the cases also run Python round
trips and check the HDF5 layout MATLAB uses.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import os
import re
import warnings
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from petakit5d.testing import oracle
from petakit5d.testing.cases import Case, InPath, Tree

VERSIONS = ("7.3", "7", "6")
# MATLAB's NaN on x86-64 has the sign bit set (0xFFF8...), unlike Python's float("nan")
NAN = np.array([0xFFF8000000000000], dtype=np.uint64).view(np.float64)[0]


@dataclasses.dataclass(frozen=True)
class MatCase:
    """name: variable name in the file; matlab: expression of the value; python: what read_mat
    returns; inputs: more values write_mat must store as the same MATLAB value; write: False for
    values only MATLAB can write (objects, strings, function handles); versions: the versions
    write_mat writes it in; ml: the versions MATLAB saves it in without loss"""

    name: str
    matlab: str
    python: Callable[[], Any]
    inputs: tuple[Callable[[], Any], ...] = ()
    write: bool = True
    versions: tuple[str, ...] = VERSIONS
    ml: tuple[str, ...] = VERSIONS


# MATLAB's -v6 writes char through the session's default encoding: in a C locale every
# character outside ASCII becomes 26 (SUB), and a surrogate pair is an error
_NO_V6 = ("7.3", "7")


def _f(a, dtype=np.float64, shape=None):
    """an F-ordered array, filled column-major like MATLAB's reshape"""
    a = np.asarray(a, dtype=dtype)
    return np.asfortranarray(a.reshape(shape, order="F") if shape is not None else a)


def _row(*v, dtype=np.float64):
    return _f(v, dtype, (1, len(v)))


def _col(*v, dtype=np.float64):
    return _f(v, dtype, (len(v), 1))


def _empty(*shape, dtype=np.float64):
    return np.zeros(shape, dtype=dtype, order="F")


def _chars(s, shape):
    """a char array that read_mat returns as a numpy array (not a row): column-major fill"""
    return _f(list(s) if s else [], "<U1", shape)


def _cell(items, shape):
    a = np.empty(shape, dtype=object, order="F")
    flat = a.reshape(-1, order="F")
    for i, v in enumerate(items):
        flat[i] = v
    return a


def _structs(shape, fields, rows):
    from petakit5d.io.matfile import StructArray

    return StructArray.from_list(rows, shape=shape, fields=fields)


def _ramp(n, dtype, shape):
    """values 0..n-1 times a prime, modulo the class range: covers every byte"""
    v = (np.arange(n, dtype=np.uint64) * np.uint64(40503)) % np.uint64(65521)
    return _f(v.astype(dtype), dtype, shape)


_INT_LIMITS = [
    (t, np.iinfo(t))
    for t in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64)
]


def _int_cases():
    out = []
    for t, info in _INT_LIMITS:
        c = np.dtype(t).name
        out.append(
            MatCase(
                f"{c}_limits",
                f"[intmin('{c}') 0 intmax('{c}')]",
                lambda t=t, info=info: _f([info.min, 0, info.max], t, (1, 3)),
            )
        )
        out.append(MatCase(f"{c}_scalar", f"{c}(7)", lambda t=t: t(7)))
        out.append(MatCase(f"{c}_empty", f"zeros(0, 0, '{c}')", lambda t=t: _empty(0, 0, dtype=t)))
    return out


CASES: list[MatCase] = [
    # double
    MatCase("d_scalar", "1.5", lambda: np.float64(1.5), (lambda: 1.5, lambda: np.array(1.5))),
    MatCase("d_int", "3", lambda: np.float64(3), (lambda: 3,)),
    MatCase("d_zero", "0", lambda: np.float64(0), (lambda: 0,)),
    MatCase("d_negzero", "-0", lambda: np.float64(-0.0), (lambda: -0.0,)),
    MatCase("d_row", "[1 2 3]", lambda: _row(1, 2, 3), (lambda: np.array([1.0, 2, 3]),)),
    MatCase("d_col", "[1; 2; 3]", lambda: _col(1, 2, 3)),
    MatCase(
        "d_mat",
        "reshape(1 : 6, 2, 3)",
        lambda: _f(range(1, 7), shape=(2, 3)),
        (lambda: np.ascontiguousarray(_f(range(1, 7), shape=(2, 3))),),
    ),
    MatCase("d_3d", "reshape(1 : 24, 2, 3, 4)", lambda: _f(range(1, 25), shape=(2, 3, 4))),
    MatCase("d_4d", "reshape(1 : 48, 2, 3, 2, 4)", lambda: _f(range(1, 49), shape=(2, 3, 2, 4))),
    MatCase(
        "d_trailing_one", "zeros(2, 3, 1, 1)", lambda: _empty(2, 3), (lambda: _empty(2, 3, 1, 1),)
    ),
    MatCase("d_middle_one", "zeros(2, 1, 3)", lambda: _empty(2, 1, 3)),
    MatCase(
        "d_special",
        "[NaN Inf -Inf -0 realmin realmax eps pi 2^-1074]",
        lambda: _row(
            NAN,
            math.inf,
            -math.inf,
            -0.0,
            2.2250738585072014e-308,
            1.7976931348623157e308,
            2.220446049250313e-16,
            math.pi,
            5e-324,
        ),
    ),
    MatCase(
        "d_nan_payload",
        "typecast(uint8([1 0 0 0 0 0 248 127]), 'double')",
        lambda: np.array([1, 0, 0, 0, 0, 0, 248, 127], dtype=np.uint8).view(np.float64)[0],
    ),
    MatCase("d_empty", "[]", lambda: _empty(0, 0), (lambda: None, lambda: np.zeros((0, 0)))),
    MatCase("d_empty_0x3", "zeros(0, 3)", lambda: _empty(0, 3)),
    MatCase("d_empty_3x0", "zeros(3, 0)", lambda: _empty(3, 0)),
    MatCase("d_empty_1x0", "zeros(1, 0)", lambda: _empty(1, 0), (lambda: np.zeros(0),)),
    MatCase("d_empty_2x0x3", "zeros(2, 0, 3)", lambda: _empty(2, 0, 3)),
    MatCase(
        "d_large",
        "reshape(mod((0 : 299999) * 40503, 65521), 300, 1000)",
        lambda: _ramp(300000, np.float64, (300, 1000)),
    ),
    # single
    MatCase("s_scalar", "single(1.25)", lambda: np.float32(1.25)),
    MatCase(
        "s_mat",
        "single(reshape([1 2.5 -3 NaN Inf 1e-40], 2, 3))",
        lambda: _f([1, 2.5, -3, NAN, math.inf, 1e-40], np.float32, (2, 3)),
    ),
    MatCase("s_empty", "single([])", lambda: _empty(0, 0, dtype=np.float32)),
    MatCase(
        "s_3d", "single(reshape(1 : 60, 3, 4, 5))", lambda: _f(range(1, 61), np.float32, (3, 4, 5))
    ),
    # integers
    *_int_cases(),
    MatCase(
        "uint16_volume",
        "reshape(uint16(mod((0 : 59999) * 40503, 65521)), 30, 40, 50)",
        lambda: _ramp(60000, np.uint16, (30, 40, 50)),
    ),
    # complex
    MatCase("z_scalar", "complex(1, 2)", lambda: np.complex128(1 + 2j), (lambda: 1 + 2j,)),
    MatCase(
        "z_zero_imag", "complex(1, 0)", lambda: np.complex128(1 + 0j), (lambda: complex(1, 0),)
    ),
    MatCase(
        "z_row", "[1+2i, 3-4i, -0.5i]", lambda: _f([1 + 2j, 3 - 4j, -0.5j], np.complex128, (1, 3))
    ),
    MatCase("z_single", "single([1+2i; 3])", lambda: _f([1 + 2j, 3], np.complex64, (2, 1))),
    # logical
    MatCase("l_true", "true", lambda: np.bool_(True), (lambda: True,)),
    MatCase("l_false", "false", lambda: np.bool_(False), (lambda: False,)),
    MatCase(
        "l_row",
        "[true false true]",
        lambda: _row(1, 0, 1, dtype=np.bool_),
        (lambda: np.array([True, False, True]),),
    ),
    MatCase("l_eye", "logical(eye(3))", lambda: _f(np.eye(3), np.bool_)),
    MatCase("l_empty", "logical([])", lambda: _empty(0, 0, dtype=np.bool_)),
    MatCase("l_empty_0x3", "false(0, 3)", lambda: _empty(0, 3, dtype=np.bool_)),
    # char
    MatCase("c_row", "'abc'", lambda: "abc", (lambda: np.str_("abc"),)),
    MatCase("c_one", "'x'", lambda: "x"),
    MatCase("c_empty", "''", lambda: ""),
    MatCase("c_empty_1x0", "char(zeros(1, 0))", lambda: _chars("", (1, 0))),
    MatCase("c_col", "['a'; 'b']", lambda: _chars("ab", (2, 1))),
    MatCase(
        "c_matrix",
        "['abc'; 'def']",
        lambda: _chars("adbecf", (2, 3)),
        (lambda: np.array([list("abc"), list("def")]),),
    ),
    MatCase("c_unicode", "char([233 8364 937 32 955])", lambda: "é€Ω λ", ml=_NO_V6),
    MatCase("c_surrogates", "char([55357 56832 97])", lambda: "\U0001f600a", ml=_NO_V6),
    MatCase("c_lone_surrogate", "char([97 55357])", lambda: "a\ud83d", ml=_NO_V6),
    MatCase("c_null", "char([97 0 98])", lambda: "a\x00b"),
    MatCase(
        "c_path",
        "'/mnt/projects/embryo_2024/Scan_Iter_0000_CamA_ch0_000x_000y_000z_0000t.tif'",
        lambda: "/mnt/projects/embryo_2024/Scan_Iter_0000_CamA_ch0_000x_000y_000z_0000t.tif",
    ),
    # cell
    MatCase("cell_empty", "{}", list, (lambda: (),)),
    MatCase(
        "cell_row",
        "{1, 'a', [1 2]}",
        lambda: [np.float64(1), "a", _row(1, 2)],
        (lambda: (1, "a", np.array([1.0, 2])),),
    ),
    MatCase("cell_col", "{1; 'b'}", lambda: _cell([np.float64(1), "b"], (2, 1))),
    MatCase("cell_cellstr", "{'CamA', 'CamB'}", lambda: ["CamA", "CamB"]),
    MatCase("cell_empties", "cell(2, 3)", lambda: _cell([_empty(0, 0)] * 6, (2, 3))),
    MatCase("cell_1x0", "cell(1, 0)", lambda: _cell([], (1, 0))),
    MatCase("cell_0x3", "cell(0, 3)", lambda: _cell([], (0, 3))),
    MatCase("cell_nested", "{{}, {1, {'x'}}, {''}}", lambda: [[], [np.float64(1), ["x"]], [""]]),
    MatCase(
        "cell_3d",
        "reshape(num2cell(1 : 8), 2, 2, 2)",
        lambda: _cell([np.float64(i) for i in range(1, 9)], (2, 2, 2)),
    ),
    MatCase(
        "cell_mixed",
        "{uint8(5), single([1 2]), true, struct('a', 1), {}}",
        lambda: [
            np.uint8(5),
            _row(1, 2, dtype=np.float32),
            np.bool_(True),
            {"a": np.float64(1)},
            [],
        ],
    ),
    MatCase(
        "cell_mips",
        "{reshape(uint16(1 : 12), 3, 4); reshape(uint16(13 : 18), 2, 3)}",
        lambda: _cell(
            [_f(range(1, 13), np.uint16, (3, 4)), _f(range(13, 19), np.uint16, (2, 3))], (2, 1)
        ),
    ),
    # struct
    MatCase(
        "st_scalar",
        "struct('a', 1, 'b', 'x')",
        lambda: {"a": np.float64(1), "b": "x"},
        (lambda: {"a": 1, "b": "x"},),
    ),
    MatCase(
        "st_order",
        "struct('zeta', 1, 'alpha', 2, 'Mid', 3)",
        lambda: {"zeta": np.float64(1), "alpha": np.float64(2), "Mid": np.float64(3)},
    ),
    MatCase("st_nofields", "struct()", dict),
    MatCase(
        "st_nested",
        "struct('p', struct('q', struct('r', [1 2])), 's', {{}})",
        lambda: {"p": {"q": {"r": _row(1, 2)}}, "s": []},
    ),
    MatCase(
        "st_cell_field",
        "struct('c', {{'CamA', 'CamB'}}, 'e', {{}})",
        lambda: {"c": ["CamA", "CamB"], "e": []},
    ),
    MatCase(
        "st_empty_fields",
        "struct('a', [], 'b', '', 'c', zeros(0, 3), 'd', {{}}, 'e', false(0, 0))",
        lambda: {
            "a": _empty(0, 0),
            "b": "",
            "c": _empty(0, 3),
            "d": [],
            "e": _empty(0, 0, dtype=np.bool_),
        },
        (
            lambda: {
                "a": None,
                "b": "",
                "c": np.zeros((0, 3)),
                "d": [],
                "e": np.zeros((0, 0), bool),
            },
        ),
    ),
    MatCase(
        "st_array_row",
        "struct('a', {1, 'two', [3 3]}, 'b', {[], true, {}})",
        lambda: _structs(
            (1, 3),
            ("a", "b"),
            [
                {"a": np.float64(1), "b": _empty(0, 0)},
                {"a": "two", "b": np.bool_(True)},
                {"a": _row(3, 3), "b": []},
            ],
        ),
    ),
    MatCase(
        "st_array_col",
        "struct('a', {1; 2})",
        lambda: _structs((2, 1), ("a",), [{"a": np.float64(1)}, {"a": np.float64(2)}]),
    ),
    MatCase(
        "st_array_2x2",
        "reshape(struct('v', {1, 2, 3, 4}), 2, 2)",
        lambda: _structs((2, 2), ("v",), [{"v": np.float64(i)} for i in range(1, 5)]),
    ),
    MatCase(
        "st_empty_with_fields", "struct('a', {}, 'b', {})", lambda: _structs((0, 0), ("a", "b"), [])
    ),
    MatCase("st_empty_1x0", "repmat(struct('a', 1), 1, 0)", lambda: _structs((1, 0), ("a",), [])),
    MatCase("st_empty_nofields", "struct([])", lambda: _structs((0, 0), (), [])),
    MatCase("st_array_nofields", "repmat(struct(), 1, 3)", lambda: _structs((1, 3), (), [{}] * 3)),
    MatCase(
        "st_long_field",
        "struct('a23456789012345678901234567890123456789012345678901234567890123', 5)",
        lambda: {"a23456789012345678901234567890123456789012345678901234567890123": np.float64(5)},
    ),
    MatCase(
        "st_in_cell",
        "{struct('a', {1, 2})}",
        lambda: [_structs((1, 2), ("a",), [{"a": np.float64(1)}, {"a": np.float64(2)}])],
    ),
    # sparse
    MatCase(
        "sp_double", "sparse([1 0 0; 0 0 2.5])", lambda: _sparse([[1, 0, 0], [0, 0, 2.5]], float)
    ),
    MatCase("sp_logical", "sparse(logical([0 1; 1 0]))", lambda: _sparse([[0, 1], [1, 0]], bool)),
    MatCase("sp_empty", "sparse(3, 4)", lambda: _sparse(np.zeros((3, 4)), float)),
    MatCase("sp_complex", "sparse([1i 0; 0 2])", lambda: _sparse([[1j, 0], [0, 2]], complex)),
    # shaped like PetaKit5D's files: a parameters.mat 'pr' struct, the MIPs of a MIP flag file
    MatCase(
        "prod_parameters",
        "struct('dataPaths', {{'/mnt/projects/embryo_2024/'}}, 'outDirStr', '', "
        "'channelPatterns', {{'CamA', 'CamB'}}, 'dz', 0.5, 'skewAngle', 32.45, "
        "'flipZstack', false, 'inputBbox', [], 'blockSize', [256 256 256], "
        "'FFImagePaths', {{''}}, 'parseCluster', true, 'cpusPerTask', 1, 'uuid', 'a1b2', "
        "'resampleFactor', [], 'maskFullpaths', {{}})",
        lambda: {
            "dataPaths": ["/mnt/projects/embryo_2024/"],
            "outDirStr": "",
            "channelPatterns": ["CamA", "CamB"],
            "dz": np.float64(0.5),
            "skewAngle": np.float64(32.45),
            "flipZstack": np.bool_(False),
            "inputBbox": _empty(0, 0),
            "blockSize": _row(256, 256, 256),
            "FFImagePaths": [""],
            "parseCluster": np.bool_(True),
            "cpusPerTask": np.float64(1),
            "uuid": "a1b2",
            "resampleFactor": _empty(0, 0),
            "maskFullpaths": [],
        },
        (
            lambda: {
                "dataPaths": ["/mnt/projects/embryo_2024/"],
                "outDirStr": "",
                "channelPatterns": ("CamA", "CamB"),
                "dz": 0.5,
                "skewAngle": 32.45,
                "flipZstack": False,
                "inputBbox": None,
                "blockSize": np.array([256.0, 256, 256]),
                "FFImagePaths": [""],
                "parseCluster": True,
                "cpusPerTask": 1,
                "uuid": "a1b2",
                "resampleFactor": None,
                "maskFullpaths": [],
            },
        ),
    ),
    MatCase(
        "prod_mip_flag",
        "{reshape(uint16(1 : 2048), 1, 64, 32); reshape(uint16(1 : 1024), 1, 32, 32)}",
        lambda: _cell(
            [
                _f(range(1, 2049), np.uint16, (1, 64, 32)),
                _f(range(1, 1025), np.uint16, (1, 32, 32)),
            ],
            (2, 1),
        ),
    ),
    # MATLAB-only values: read, never written
    MatCase("obj_string", '"abc"', lambda: "abc", write=False),
    MatCase(
        "obj_string_row",
        '["CamA", "", "Camé", string(missing)]',
        lambda: _f(["CamA", "", "Camé", None], object, (1, 4)),
        write=False,
    ),
    MatCase("obj_string_col", '["a"; "bc"]', lambda: _f(["a", "bc"], object, (2, 1)), write=False),
    MatCase(
        "obj_string_in_struct",
        "struct('f', \"x\", 'g', {{\"y\", 1}})",
        lambda: {"f": "x", "g": ["y", np.float64(1)]},
        write=False,
    ),
    MatCase("obj_inputparser", "inputParser", lambda: _object("inputParser"), write=False),
    MatCase("obj_function_handle", "@(x) x + 1", lambda: _object("function_handle"), write=False),
]


def _sparse(a, dtype):
    import scipy.sparse

    return scipy.sparse.csc_array(np.asarray(a, dtype=dtype))


def _object(cls):
    from petakit5d.io.matfile import MatlabObject

    return MatlabObject(cls)


# ------------------------------------------------------------------------------------------------
# comparison of Python values: types, classes, shapes and bits
# ------------------------------------------------------------------------------------------------


def assert_same(got: Any, want: Any, where: str = "") -> None:
    """exact equality: same Python type, dtype, shape, memory order irrelevant, values bit for bit
    (NaN payloads, -0), dict key order"""
    import scipy.sparse

    from petakit5d.io.matfile import MatlabObject, StructArray

    w = where or "value"
    assert type(got) is type(want), f"{w}: type {type(got).__name__} != {type(want).__name__}"
    if isinstance(want, dict):
        assert list(got) == list(want), f"{w}: fields {list(got)} != {list(want)}"
        for k in want:
            assert_same(got[k], want[k], f"{w}.{k}")
    elif isinstance(want, list):
        assert len(got) == len(want), f"{w}: length {len(got)} != {len(want)}"
        for i, (g, v) in enumerate(zip(got, want, strict=True)):
            assert_same(g, v, f"{w}[{i}]")
    elif isinstance(want, StructArray):
        assert got.shape == want.shape, f"{w}: shape {got.shape} != {want.shape}"
        assert got.fields == want.fields, f"{w}: fields {got.fields} != {want.fields}"
        for i, (g, v) in enumerate(zip(got.ravel(), want.ravel(), strict=True)):
            assert_same(g, v, f"{w}({i + 1})")
    elif isinstance(want, MatlabObject):
        assert got.class_name == want.class_name, (
            f"{w}: class {got.class_name} != {want.class_name}"
        )
    elif scipy.sparse.issparse(want):
        assert got.format == "csc" and got.dtype == want.dtype and got.shape == want.shape, (
            f"{w}: {got.format} {got.dtype} {got.shape} != csc {want.dtype} {want.shape}"
        )
        assert (got != want).nnz == 0, f"{w}: sparse values differ"
    elif isinstance(want, np.ndarray):
        assert got.dtype == want.dtype, f"{w}: dtype {got.dtype} != {want.dtype}"
        assert got.shape == want.shape, f"{w}: shape {got.shape} != {want.shape}"
        if want.dtype == object:
            for i, (g, v) in enumerate(
                zip(got.ravel(order="F"), want.ravel(order="F"), strict=True)
            ):
                assert_same(g, v, f"{w}{{{i + 1}}}")
        elif want.dtype.kind in "fc":
            gb = np.ascontiguousarray(got).view(np.uint8)
            wb = np.ascontiguousarray(want).view(np.uint8)
            assert np.array_equal(gb, wb), f"{w}: values differ: {got!r} != {want!r}"
        else:
            assert np.array_equal(got, want), f"{w}: values differ: {got!r} != {want!r}"
    elif isinstance(want, np.generic):
        assert got.dtype == want.dtype, f"{w}: dtype {got.dtype} != {want.dtype}"
        assert np.asarray(got).tobytes() == np.asarray(want).tobytes(), f"{w}: {got!r} != {want!r}"
    else:
        assert got == want, f"{w}: {got!r} != {want!r}"


# ------------------------------------------------------------------------------------------------
# Python round trips (every system, no MATLAB)
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", [c for c in CASES if c.write], ids=lambda c: c.name)
def test_round_trip(case: MatCase, version: str, tmp_path: Path) -> None:
    from petakit5d.io.matfile import read_mat, write_mat

    want = case.python()
    for i, make in enumerate((case.python, *case.inputs)):
        fn = tmp_path / f"{case.name}_{i}.mat"
        write_mat(fn, {case.name: make()}, version=version)
        got = read_mat(fn)
        assert list(got) == [case.name]
        assert_same(got[case.name], want, f"{case.name} (input {i}, -v{version})")


def test_many_variables_and_selection(tmp_path: Path) -> None:
    from petakit5d.io.matfile import read_mat, write_mat

    values = {c.name: c.python() for c in CASES if c.write}
    for version in VERSIONS:
        fn = tmp_path / f"all_{version}.mat"
        write_mat(fn, values, version=version)
        got = read_mat(fn)
        assert sorted(got) == sorted(values)
        for k, v in values.items():
            assert_same(got[k], v, f"{k} (-v{version})")
        part = read_mat(fn, ["st_scalar", "d_row"])
        assert list(part) == ["st_scalar", "d_row"]
        with pytest.warns(UserWarning, match="not found"):
            assert read_mat(fn, ["no_such_variable"]) == {}


@pytest.mark.parametrize("version", VERSIONS)
def test_version_detection(version: str, tmp_path: Path) -> None:
    from petakit5d.io.matfile import mat_version, write_mat

    fn = tmp_path / "v.mat"
    write_mat(fn, {"a": 1}, version=version)
    assert mat_version(fn) == ("7.3" if version == "7.3" else "5")
    head = fn.read_bytes()[:128]
    if version == "7.3":
        assert head.startswith(b"MATLAB 7.3 MAT-file, Platform: ")
        assert b"HDF5 schema 1.00 ." in head[:116]
        assert head[124:128] == b"\x00\x02IM"
    else:
        assert head.startswith(b"MATLAB 5.0 MAT-file")
        assert head[126:128] == b"IM"


def test_v73_layout_as_matlab_writes_it(tmp_path: Path) -> None:
    """the attributes, types and shapes MATLAB R2024b writes (seen in its files)"""
    import h5py

    from petakit5d.io.matfile import write_mat

    fn = tmp_path / "layout.mat"
    write_mat(
        fn,
        {
            "d": np.arange(6.0).reshape(2, 3),
            "c": "ab",
            "e": "",
            "l": True,
            "z": None,
            "cl": [1, "x"],
            "s": {"b": 1, "a": 2},
            "sa": _structs((1, 2), ("f",), [{"f": 1.0}, {"f": 2.0}]),
            "u": np.uint16(3),
        },
    )
    with h5py.File(fn, "r") as f:
        assert f.userblock_size == 512

        def cls(o):
            a = h5py.h5a.open(o.id, b"MATLAB_class")
            t = a.get_type()
            assert t.get_strpad() == h5py.h5t.STR_NULLTERM and t.get_cset() == h5py.h5t.CSET_ASCII
            assert a.get_space().get_simple_extent_type() == h5py.h5s.SCALAR
            return o.attrs["MATLAB_class"].decode()

        assert cls(f["d"]) == "double" and f["d"].shape == (3, 2)
        assert np.array_equal(f["d"][()], np.arange(6.0).reshape(2, 3).T)
        assert cls(f["c"]) == "char" and f["c"].dtype == np.uint16 and f["c"].shape == (2, 1)
        assert (
            f["c"].attrs["MATLAB_int_decode"] == 2
            and f["c"].attrs["MATLAB_int_decode"].dtype == np.int32
        )
        for k, c in (("e", "char"), ("z", "double")):
            assert cls(f[k]) == c and f[k].dtype == np.uint64
            assert list(f[k][()]) == [0, 0] and f[k].attrs["MATLAB_empty"] == 1
            assert f[k].attrs["MATLAB_empty"].dtype == np.uint8
        assert cls(f["l"]) == "logical" and f["l"].dtype == np.uint8
        assert f["l"].attrs["MATLAB_int_decode"] == 1
        assert (
            cls(f["cl"]) == "cell" and f["cl"].dtype == h5py.ref_dtype and f["cl"].shape == (2, 1)
        )
        assert f[f["cl"][0, 0]].name.startswith("/#refs#/")
        assert cls(f["#refs#/a"]) == "canonical empty"
        assert isinstance(f["s"], h5py.Group) and cls(f["s"]) == "struct"
        assert [x.tobytes().decode() for x in f["s"].attrs["MATLAB_fields"]] == ["b", "a"]
        assert cls(f["sa"]) == "struct" and f["sa/f"].dtype == h5py.ref_dtype
        assert f["sa/f"].shape == (2, 1)
        assert cls(f["u"]) == "uint16" and f["u"].shape == (1, 1)


def _v5_elements(buf: bytes, pos: int = 0, end: int | None = None) -> list[tuple[int, bytes, bool]]:
    """(type, data, small format) of the data elements in buf (MAT 5, little-endian)"""
    import struct
    import zlib

    out = []
    end = len(buf) if end is None else end
    while pos < end:
        t, n = struct.unpack_from("<II", buf, pos)
        if t >> 16:
            out.append((t & 0xFFFF, buf[pos + 4 : pos + 4 + (t >> 16)], True))
            pos += 8
        elif t == 15:
            out.extend(_v5_elements(zlib.decompress(buf[pos + 8 : pos + 8 + n])))
            pos += 8 + n
        else:
            out.append((t, buf[pos + 8 : pos + 8 + n], False))
            pos += 8 + n + (-n % 8)
    return out


@pytest.mark.parametrize("version", ("7", "6"))
def test_v5_layout_as_matlab_writes_it(version: str, tmp_path: Path) -> None:
    """the element types and flags MATLAB R2024b writes (seen in its -v6 and -v7 files)"""
    import struct

    from petakit5d.io.matfile import write_mat

    def matrix(value, name="abcd"):
        fn = tmp_path / "x.mat"
        write_mat(fn, {name: value}, version=version)
        buf = fn.read_bytes()
        assert buf[116:128] == bytes(8) + b"\x00\x01IM"
        top = _v5_elements(buf, 128)
        assert top[0][0] == 14
        return _v5_elements(top[0][1])

    def flags(els):
        w0, nzmax = struct.unpack("<II", els[0][1])
        return w0 & 0xFF, (w0 >> 8) & 0xFF, nzmax

    els = matrix(3.0)
    assert flags(els) == (6, 0, 0)
    assert els[2] == (1, b"abcd", True)  # names of up to 4 bytes in the small format
    assert flags(matrix(True)) == (9, 0x02, 0)
    assert flags(matrix(np.float32(1) + 1j))[:2] == (7, 0x08)
    import scipy.sparse

    assert flags(matrix(scipy.sparse.csc_array((3, 4)))) == (5, 0x10, 1)
    assert flags(matrix(scipy.sparse.csc_array(np.eye(2, dtype=bool)))) == (5, 0x12, 2)
    # char: UTF-8 for ASCII in v7, uint16 in v6, UTF-16 for anything else
    assert matrix("abcdef")[3][0] == (16 if version == "7" else 4)
    assert matrix("abé")[3][0] == 17
    assert matrix("a\ud83d")[3][0] == 17
    # struct field names: one length for all, the longest name plus its terminating zero
    els = matrix({"ab": 1, "c": 2})
    assert els[3] == (5, struct.pack("<i", 3), True)
    assert els[4][1] == b"ab\x00c\x00\x00"
    assert matrix({})[3][1] == struct.pack("<i", 1)


@pytest.mark.parametrize("version", VERSIONS)
def test_write_errors(version: str, tmp_path: Path) -> None:
    from petakit5d.io.matfile import MatlabObject, write_mat

    fn = tmp_path / "e.mat"
    bad = [
        ({"1abc": 1}, ValueError),
        ({"a b": 1}, ValueError),
        ({"a" * 64: 1}, ValueError),
        ({"s": {"bad key": 1}}, ValueError),
        ({"s": {"_x": 1}}, ValueError),
        ({"x": 2**53 + 1}, ValueError),
        ({"x": {1, 2}}, TypeError),
        ({"x": object()}, TypeError),
        ({"x": np.array(["ab", "c"])}, ValueError),
        ({"x": MatlabObject("inputParser")}, TypeError),
        ({"x": np.datetime64("2026-01-01")}, TypeError),
    ]
    for variables, err in bad:
        with pytest.raises(err):
            write_mat(fn, variables, version=version)
    with pytest.raises(ValueError):
        write_mat(fn, {"a": 1}, version="5")


def test_large_ints_and_bytes(tmp_path: Path) -> None:
    from petakit5d.io.matfile import read_mat, write_mat

    for version in VERSIONS:
        fn = tmp_path / f"i{version}.mat"
        write_mat(fn, {"a": 2**53, "b": -(2**53), "c": b"\x00\xff"}, version=version)
        got = read_mat(fn)
        assert_same(got["a"], np.float64(2**53))
        assert_same(got["b"], np.float64(-(2**53)))
        assert_same(got["c"], _row(0, 255, dtype=np.uint8))


def test_compression_options(tmp_path: Path) -> None:
    import h5py

    from petakit5d.io.matfile import read_mat, write_mat

    big = _ramp(300000, np.float64, (300, 1000))
    write_mat(tmp_path / "c.mat", {"x": big, "s": np.arange(1000.0)})
    write_mat(tmp_path / "n.mat", {"x": big}, compression=False)
    with h5py.File(tmp_path / "c.mat", "r") as f:
        assert f["x"].compression == "gzip" and f["x"].compression_opts == 3
        assert f["x"].chunks == (27, 300)
        assert f["s"].id.get_create_plist().get_layout() == h5py.h5d.COMPACT
    with h5py.File(tmp_path / "n.mat", "r") as f:  # -nocompression: chunked, deflate level 0
        assert f["x"].compression == "gzip" and f["x"].compression_opts == 0
    for n in ("c", "n"):
        assert_same(read_mat(tmp_path / f"{n}.mat")["x"], big)
    write_mat(tmp_path / "v6.mat", {"x": big}, version="6")
    write_mat(tmp_path / "v7.mat", {"x": big}, version="7")
    assert (tmp_path / "v7.mat").stat().st_size < (tmp_path / "v6.mat").stat().st_size


# chunk shapes MATLAB R2024b chose (HDF5 order: MATLAB's size reversed), from its own files
MATLAB_CHUNKS = [
    ((9000, 1), 8, (4500, 1)),
    ((100000, 1), 8, (7692, 1)),
    ((1, 100000), 8, (1, 7692)),
    ((10000, 10), 8, (769, 10)),
    ((70000, 3), 8, (2692, 3)),
    ((3, 70000), 1, (3, 17500)),
    ((3, 300, 300), 8, (3, 300, 9)),
    ((3, 300, 300), 4, (3, 300, 17)),
    ((3, 300, 300), 1, (3, 300, 60)),
    ((50, 40, 30, 20), 8, (1, 13, 30, 20)),
    ((50, 40, 30, 20), 4, (1, 20, 30, 20)),
    ((50, 40, 30, 20), 1, (2, 40, 30, 20)),
    ((1000, 300), 8, (27, 300)),
    ((50, 40, 30), 2, (25, 40, 30)),
    ((100, 100), 16, (100, 33)),
    ((300, 300), 1, (300, 150)),
    ((8192, 1), 8, (8192, 1)),
    ((5000, 1), 8, (5000, 1)),
    ((40000, 1), 2, (20000, 1)),
    ((100000, 1), 4, (14285, 1)),
]


@pytest.mark.parametrize(("shape", "itemsize", "chunks"), MATLAB_CHUNKS)
def test_chunks_as_matlab(shape, itemsize, chunks) -> None:
    from petakit5d.io.matfile import _chunks

    assert _chunks(shape, itemsize) == chunks


def test_overwrite_is_whole_file(tmp_path: Path) -> None:
    from petakit5d.io.matfile import read_mat, write_mat

    fn = tmp_path / "o.mat"
    for version in VERSIONS:
        write_mat(fn, {"a": 1, "b": 2}, version=version)
        write_mat(fn, {"c": 3}, version="7.3" if version != "7.3" else "6")
        assert list(read_mat(fn)) == ["c"]


def test_structarray_api() -> None:
    from petakit5d.io.matfile import StructArray

    s = StructArray.from_list([{"a": 1, "b": 2}, {"a": 3, "b": 4}], shape=(1, 2))
    assert s.shape == (1, 2) and s.fields == ("a", "b") and len(s) == 2 and s.size == 2
    assert [e["a"] for e in s] == [1, 3]
    assert s[1]["b"] == 4 and s[0, 1]["b"] == 4
    assert s.field("a") == [1, 3]
    with pytest.raises(ValueError):
        StructArray.from_list([{"a": 1}, {"b": 2}])
    e = StructArray.empty(("x", "y"))
    assert e.shape == (0, 0) and e.fields == ("x", "y") and len(e) == 0
    assert repr(s).startswith("StructArray(1x2")


@pytest.mark.parametrize("version", ("7", "6"))
def test_named_reads_give_the_values_of_the_whole_read(version: str, tmp_path: Path) -> None:
    """read_mat of named variables of a MAT 5 file (the others skipped) gives the values the
    whole read gives, in the order asked, a repeated name once"""
    from petakit5d.io.matfile import read_mat, write_mat

    values = {c.name: c.python() for c in CASES if c.write}
    fn = tmp_path / f"all_{version}.mat"
    write_mat(fn, values, version=version)
    whole = read_mat(fn)
    names = list(values)
    for k in names:
        got = read_mat(fn, [k])
        assert list(got) == [k]
        assert_same(got[k], whole[k], f"{k} (-v{version})")
    got = read_mat(fn, names[::-1])
    assert list(got) == names[::-1]
    for k in names:
        assert_same(got[k], whole[k], f"{k} (-v{version}, all)")
    got = read_mat(fn, [names[3], names[3], names[0]])
    assert list(got) == [names[3], names[0]]


@pytest.mark.parametrize("version", ("7", "6"))
def test_named_reads_skip_the_data_of_the_others(version: str, tmp_path: Path, monkeypatch) -> None:
    """a named read takes the tags and names of the other variables, not their data (MATLAB's
    load of named variables; the MIP merge's flags)"""
    from petakit5d.io import matfile

    big = np.arange(2_000_000, dtype=np.float64)  # 16 MB
    fn = tmp_path / "f.mat"
    matfile.write_mat(fn, {"a": 1.5, "big": big, "c": "text", "big2": big + 1}, version=version)
    reads = []
    real = matfile._read_at

    def spy(fh, pos, n):
        reads.append(n)
        return real(fh, pos, n)

    monkeypatch.setattr(matfile, "_read_at", spy)
    got = matfile.read_mat(fn, ["c", "a"])
    assert list(got) == ["c", "a"] and got["c"] == "text"
    assert_same(got["a"], np.float64(1.5))
    assert reads and max(reads) <= matfile._NAME_BYTES, reads
    assert_same(matfile.read_mat(fn, ["big2"])["big2"], np.asfortranarray((big + 1)[None]))


@pytest.mark.parametrize("probe", (8, 24, 40, 64))
@pytest.mark.parametrize("version", ("7", "6"))
def test_named_reads_of_names_past_the_first_bytes(
    version: str, probe: int, tmp_path: Path, monkeypatch
) -> None:
    """a name past the bytes first read for it (many dimensions, a long name) is read from all
    of the variable (a compressed one inflated whole)"""
    from petakit5d.io import matfile

    a = np.arange(24.0).reshape((1, 2, 1, 3, 1, 4), order="F")
    long = "v" * 63
    fn = tmp_path / "long.mat"
    matfile.write_mat(fn, {"x": 1.0, "many_dims": a, long: "s", "y": 2.0}, version=version)
    whole = matfile.read_mat(fn)
    monkeypatch.setattr(matfile, "_NAME_BYTES", probe)
    for k in ("many_dims", long, "y", "x"):
        got = matfile.read_mat(fn, [k])
        assert list(got) == [k]
        assert_same(got[k], whole[k], k)


def test_read_not_a_mat_file(tmp_path: Path) -> None:
    from petakit5d.io.matfile import read_mat

    fn = tmp_path / "x.mat"
    fn.write_bytes(b"hello")
    with pytest.raises(ValueError, match="not a MAT-file"):
        read_mat(fn)
    with pytest.raises(FileNotFoundError):
        read_mat(tmp_path / "missing.mat")


# ------------------------------------------------------------------------------------------------
# save -ascii
# ------------------------------------------------------------------------------------------------

ASCII_CASES = [
    # (name, MATLAB expression, Python value, options); MATLAB: save(fn, 'x', '-ascii', opts{:})
    ("a_int", "12", 12, ()),
    ("a_frac", "0.105", 0.105, ()),
    ("a_neg_small", "-3.25e-10", -3.25e-10, ()),
    ("a_big", "1e100", 1e100, ()),
    ("a_zero", "0", 0, ()),
    ("a_negzero", "-0", -0.0, ()),
    ("a_special", "[NaN Inf -Inf]", np.array([math.nan, math.inf, -math.inf]), ()),
    ("a_matrix", "[1 2; 3 4.5]", np.array([[1, 2], [3, 4.5]]), ()),
    ("a_col", "[1; -2]", np.array([[1.0], [-2.0]]), ()),
    ("a_round", "[0.123456789 9.99999999]", np.array([0.123456789, 9.99999999]), ()),
    ("a_pi_double", "pi", math.pi, ("-double",)),
    ("a_tabs", "[1 2 3]", np.array([1.0, 2, 3]), ("-tabs",)),
    ("a_double_tabs", "[pi; -1e-300]", np.array([[math.pi], [-1e-300]]), ("-double", "-tabs")),
    ("a_single", "single(pi)", np.float32(math.pi), ()),
    ("a_uint16", "uint16([5 65535])", np.array([5, 65535], dtype=np.uint16), ()),
    ("a_logical", "true", True, ()),
    ("a_char", "'ab'", "ab", ()),
    ("a_empty", "[]", np.zeros((0, 0)), ()),
    ("a_3d", "reshape(1 : 8, 2, 2, 2)", _f(range(1, 9), shape=(2, 2, 2)), ()),
    ("a_complex", "[1+2i 3]", np.array([1 + 2j, 3]), ()),
    ("a_double_special", "[NaN -Inf 0.1]", np.array([math.nan, -math.inf, 0.1]), ("-double",)),
    ("a_1x0", "zeros(1, 0)", np.zeros((1, 0)), ()),
]


@pytest.mark.parametrize(
    ("name", "expr", "value", "opts"), ASCII_CASES, ids=[a[0] for a in ASCII_CASES]
)
def test_save_ascii_format(name, expr, value, opts, tmp_path: Path) -> None:
    """format rules of MATLAB's save -ascii (checked against MATLAB by the oracle cases)"""
    from petakit5d.io.matfile import save_ascii

    fn = tmp_path / f"{name}.txt"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        save_ascii(fn, value, double="-double" in opts, tabs="-tabs" in opts)
    assert bool(w) == (name in _ASCII_UNSUPPORTED)
    text = fn.read_bytes().decode("ascii")
    want = _ASCII_EXPECTED.get(name)
    if want is not None:
        assert text == want


# MATLAB warns for these: it writes nothing for the first four and the real part of a complex
_ASCII_UNSUPPORTED = {"a_single", "a_uint16", "a_logical", "a_3d", "a_complex"}

_ASCII_EXPECTED = {
    "a_int": "   1.2000000e+01\n",
    "a_matrix": "   1.0000000e+00   2.0000000e+00\n   3.0000000e+00   4.5000000e+00\n",
    "a_empty": "",
    "a_1x0": "\n",
    "a_complex": "   1.0000000e+00   3.0000000e+00\n",
    "a_tabs": "   1.0000000e+00\t   2.0000000e+00\t   3.0000000e+00\t\n",
    "a_special": "             NaN             Inf            -Inf\n",
}


def test_save_ascii_several_variables(tmp_path: Path) -> None:
    from petakit5d.io.matfile import save_ascii

    fn = tmp_path / "two.txt"
    save_ascii(fn, 12, np.array([1.0, 2.0]))
    assert fn.read_text() == "   1.2000000e+01\n   1.0000000e+00   2.0000000e+00\n"
    for bad in ({"a": 1}, [1, 2], [1, "a"], (1,)):
        with pytest.raises(TypeError):
            save_ascii(fn, bad)


# ------------------------------------------------------------------------------------------------
# against MATLAB (the oracle; references made on the cluster)
# ------------------------------------------------------------------------------------------------


def oracle_spec() -> dict:
    """the cases as data for the MATLAB side: expressions, versions, ASCII cases"""
    return {
        "cases": [
            {
                "name": c.name,
                "matlab": c.matlab,
                "write": c.write,
                "versions": list(c.versions) if c.write else list(VERSIONS),
            }
            for c in CASES
        ],
        "ascii": [{"name": n, "matlab": e, "opts": list(o)} for n, e, _, o in ASCII_CASES],
    }


def write_python_files(out: Path) -> None:
    """the files write_mat and save_ascii make for MATLAB to load: <out>/py<version>/<case>_<i>.mat
    (i: 0 for the value read_mat returns, then each other input) and <out>/ascii/<case>.txt"""
    from petakit5d.io.matfile import save_ascii, write_mat

    for v in VERSIONS:
        (out / f"py{v}").mkdir(parents=True, exist_ok=True)
    for c in CASES:
        if not c.write:
            continue
        for v in c.versions:
            for i, make in enumerate((c.python, *c.inputs)):
                write_mat(out / f"py{v}" / f"{c.name}_{i}.mat", {c.name: make()}, version=v)
    (out / "ascii").mkdir(parents=True, exist_ok=True)
    for name, _, value, opts in ASCII_CASES:
        save_ascii(
            out / "ascii" / f"{name}.txt", value, double="-double" in opts, tabs="-tabs" in opts
        )


def _make_python_files(folder: str) -> None:
    """write_python_files with the header's time and platform fixed (the input's bytes are its
    key: a file written on Windows or macOS would otherwise differ in its header alone)"""
    from unittest import mock

    from petakit5d.io import matfile

    with (
        mock.patch.object(matfile, "_ctime", lambda: "Thu Jan  1 00:00:00 2026"),
        mock.patch.object(matfile, "_platform", lambda: "GLNXA64"),
        warnings.catch_warnings(),
    ):
        # save_ascii's warnings on the cases MATLAB warns on (test_save_ascii_format checks them)
        warnings.filterwarnings("ignore", r"Attempt to write an unsupported data type", UserWarning)
        warnings.filterwarnings("ignore", r"Imaginary part of complex value", UserWarning)
        write_python_files(Path(folder))


# MATLAB's side, one oracle case: MATLAB saves every case's value in each version and every ASCII
# case (outputs 1 and 2: the files' paths and bytes), and loads every file write_mat makes
# (output 4: a verdict per file); output 3 lists the saves that failed or warned. Its key holds
# the cases and the bytes write_mat writes, so a changed case or writer needs a new reference
# (orun.sh tests/io/test_matfile.py). The tests below read it from the golden store, or without
# the store (CI) from its committed copy (COMMITTED), checked against the case's key and the
# manifest's hashes.
REFERENCES = Case(
    "matfile.references",
    code="[o1, o2, o3, o4] = pkpy_matfile_ref(in{1}, in{2}); out = {o1, o2, o3, o4};",
    args=[json.dumps(oracle_spec(), sort_keys=True), InPath("py")],
    nargout=4,
    inputs={"py": Tree(_make_python_files, "py")},
    files=False,
    helpers=["tests/io/matlab_matfile"],
)
REFERENCE_CASES = (REFERENCES,)  # (for tests/platform/key_probe.py, which finds *CASES)

# The committed copy of REFERENCES' outputs: the folder matlab_ref builds from the store, less the
# files that hold an absolute path (MATLAB saves a function handle with the file that defined it
# and its own install folder: those files are withheld, never committed), and references.json:
# the case's key, the oracle commit, MATLAB's release, each file's SHA-256 (the withheld ones'
# too, with the hash of their element of output 2), and the input files write_mat wrote for the
# key (their SHA-256s) with the versions of the libraries that wrote them.
COMMITTED = Path(__file__).parent / "matfile_references"
COMMITTED_INDEX = "references.json"
_LOGS = ("save_log.txt", "load_results.txt")
# files a desktop puts in folders, not part of the copy
_DESKTOP_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}
# set (to 1) on the CI job installed from the hash-locked requirements (the reference platform's
# environment): there a key that differs by write_mat's bytes alone fails as any other
LOCKED_ENV = "PETAKIT5D_LOCKED_ENV"
REFRESH = (
    "with the golden store, after orun.sh -M tests/io/test_matfile.py: "
    "python tests/io/test_matfile.py --refresh"
)
# Absolute paths in a MATLAB-saved file: a file that has one is never committed. The cases'
# placeholder folder is the only one allowed. Two scans:
# - its bytes: runs of text (ASCII and Latin letters), decoded as UTF-8 and UTF-16, in the file
#   and every zlib stream in it, inflated (MAT -v7 variables, HDF5 chunks), for paths two
#   folders deep, UNC and drive paths (one folder deep is too common there: an HDF5 file names
#   its objects /name);
# - its char values as read_mat reads them, by rows and by columns (MATLAB stores a char matrix
#   column by column, so its rows are not contiguous bytes), for any absolute path.
_ALLOWED_PATH = "/mnt/projects/embryo_2024/"
_NAME = r"[^\s/\\\"'<>|*?\x00-\x1f\x7f�]"  # a folder name: anything but a separator
_DRIVE_UNC = rf"|\\\\{_NAME}+\\|(?<![A-Za-z0-9]){'[A-Za-z]'}:\\{_NAME}"
_BYTE_PATH = re.compile(rf"(?<![A-Za-z0-9_.~#-])/{_NAME}+/{_NAME}+(?:/{_NAME}*)*" + _DRIVE_UNC)
_VALUE_PATH = re.compile(rf"(?<![\w.~#-])/{_NAME}+(?:/{_NAME}*)*" + _DRIVE_UNC)
# runs of text (ASCII and Latin letters) in a buffer decoded whole as UTF-8 and as UTF-16 in
# both byte orders and both alignments
_TEXT_RUN = re.compile(r"[\x20-\x7e\t\u00a0-\u024f]{4,}")
_DECODINGS = (("utf-8", 0), ("utf-16-le", 0), ("utf-16-le", 1), ("utf-16-be", 0), ("utf-16-be", 1))
_ZLIB_HEADER = re.compile(rb"\x78[\x01\x5e\x9c\xda]")


def _paths_in(text: str, rx: re.Pattern, forbid: re.Pattern | None) -> list[str]:
    found = [
        p
        for p in (m.group() for m in rx.finditer(text))
        if not (p.startswith(_ALLOWED_PATH) and "/.." not in p) and not p.startswith("/#refs#/")
    ]
    if forbid is not None:
        found += [m.group() for m in forbid.finditer(text)]
    return found


def _char_texts(v: Any) -> Iterator[str]:
    """every char value in a value read_mat returns: a matrix by rows and by columns"""
    from petakit5d.io.matfile import StructArray

    if isinstance(v, str):
        yield v
    elif isinstance(v, np.ndarray) and v.dtype.kind == "U":
        a = v.reshape(v.shape[0] if v.ndim else 1, -1, order="F")
        yield "\n".join("".join(r) for r in a)
        yield "\n".join("".join(c) for c in a.T)
    elif isinstance(v, np.ndarray) and v.dtype == object:
        for x in v.flat:
            yield from _char_texts(x)
    elif isinstance(v, dict):
        for k, x in v.items():
            yield str(k)
            yield from _char_texts(x)
    elif isinstance(v, (list, tuple, StructArray)):
        for x in v:
            yield from _char_texts(x)


def path_texts(data: bytes, forbid: re.Pattern | None = None, mat: bool = False) -> list[str]:
    """the absolute paths (and matches of ``forbid``) in a file: in its bytes' text, inflated
    zlib streams included, and (``mat``: a MAT-file) in its char values"""
    blobs = [data]
    for m in _ZLIB_HEADER.finditer(data):
        try:
            out = zlib.decompressobj().decompress(data[m.start() :], 1 << 28)
        except zlib.error:
            continue
        if out:
            blobs.append(out)
    found = []
    for b in blobs:
        for enc, off in _DECODINGS:
            n = len(b) - off if enc == "utf-8" else (len(b) - off) // 2 * 2
            for m in _TEXT_RUN.finditer(b[off : off + n].decode(enc, "replace")):
                found += _paths_in(m.group(), _BYTE_PATH, forbid)
    if mat:
        import tempfile

        from petakit5d.io.matfile import read_mat

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.mat"
            f.write_bytes(data)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                values = read_mat(f)
        for t in _char_texts(values):
            found += _paths_in(t, _VALUE_PATH, forbid)
    return sorted(set(found))


def _scan(name: str, data: bytes, forbid: re.Pattern | None = None) -> list[str]:
    return path_texts(data, forbid, mat=name.endswith(".mat"))


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_reference_folder(
    outputs: list, out: Path, skip: Callable[[str], bool] | None = None
) -> list:
    """MATLAB's outputs of REFERENCES as a folder: ml<version>/<case>.mat, ascii/<case>.txt,
    save_log.txt and load_results.txt, without the files ``skip(name)`` withholds; returns
    (name, bytes) of output 1's files in its order"""
    names, data, save_log, load_log = outputs
    files = []
    for n, b in zip(names.items, data.items, strict=True):
        name, raw = n.text(), b.data.tobytes(order="F")
        files.append((name, raw))
        if skip is None or not skip(name):
            f = out / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(raw)
    for fn, log in zip(_LOGS, (save_log, load_log), strict=True):
        (out / fn).write_bytes("".join(f"{x.text()}\n" for x in log.items).encode("utf-8"))
    return files


def _column(b: bytes):
    """a file's bytes as MATLAB's output 2 holds them: a uint8 column, 0x0 when empty"""
    from petakit5d.testing.compare import MArray

    a = np.frombuffer(b, dtype=np.uint8)
    return MArray("uint8", a.reshape(-1, 1) if a.size else a.reshape(0, 0))


def _folder_outputs(folder: Path, files: list[str], withheld: dict[str, dict]) -> list:
    """REFERENCES' four outputs made again from a reference folder (for their hashes): the
    files' paths (char rows), their bytes (a withheld file by its element's recorded hash), the
    two logs' lines"""
    from petakit5d.testing.compare import MArray, MCell, to_mvalue

    def chars(lines: list[str]) -> MCell:
        return MCell((len(lines), 1), [to_mvalue(s) for s in lines])

    def element(f: str):
        if f in withheld:
            return MArray("uint8", None, size=(withheld[f]["bytes"], 1), hash=withheld[f]["vhash"])
        return _column((folder / f).read_bytes())

    data = MCell((len(files), 1), [element(f) for f in files])
    logs = [(folder / fn).read_bytes().decode("utf-8").split("\n")[:-1] for fn in _LOGS]
    return [chars(files), data, chars(logs[0]), chars(logs[1])]


@functools.cache
def committed_index() -> dict:
    p = COMMITTED / COMMITTED_INDEX
    if not p.is_file():
        pytest.fail(
            f"tests/io/{COMMITTED.name}/{COMMITTED_INDEX} is missing: make it ({REFRESH})",
            pytrace=False,
        )
    return json.loads(p.read_text(encoding="utf-8"))


def _tree_files(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): _sha256(p.read_bytes())
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _libraries() -> dict[str, str]:
    """the versions of what writes write_mat's bytes (zlib for -v7, h5py and HDF5 for -v7.3)"""
    import h5py

    return {
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "h5py": h5py.version.version,
        "hdf5": h5py.version.hdf5_version,
    }


@functools.cache
def key_state() -> tuple[str, str]:
    """('same', ''), ('bytes', why): the case's key differs from the copy's by the bytes of
    write_mat's -v7 and -v7.3 files alone, the ones zlib and HDF5 write (the cases, the helpers,
    the set of files and every other file are the copy's), or ('changed', why)"""
    idx = committed_index()
    key = REFERENCES.key()
    if key == idx["key"]:
        return "same", ""
    tree = Tree(_make_python_files, "py")
    tree.hash = lambda scheme="content": idx["inputs"]["tree"]  # the copy's input files
    if dataclasses.replace(REFERENCES, inputs={"py": tree}).key() != idx["key"]:
        return "changed", (
            f"tests/io/{COMMITTED.name} holds MATLAB's result of key {idx['key'][:12]}, the "
            f"case's key is {key[:12]} (a changed case or helper): refresh it ({REFRESH})"
        )
    here = _tree_files(REFERENCES.inputs["py"].local())
    want = idx["inputs"]["files"]
    diff = sorted(f for f in set(here) | set(want) if here.get(f) != want.get(f))
    if set(here) != set(want):
        added, gone = sorted(set(here) - set(want)), sorted(set(want) - set(here))
        return "changed", (
            f"the case's input files are not the copy's (new {added[:3]}, gone {gone[:3]}): a "
            f"changed case's inputs or versions, MATLAB's verdicts are unknown: refresh "
            f"{COMMITTED.name} ({REFRESH})"
        )
    other = [f for f in diff if not f.startswith(("py7/", "py7.3/"))]
    if other:
        return "changed", (
            f"write_mat or save_ascii writes other bytes in {len(other)} files that no library "
            f"writes ({', '.join(other[:3])}{', ...' if len(other) > 3 else ''}): a changed "
            f"writer or case input: refresh {COMMITTED.name} ({REFRESH})"
        )
    libs = ", ".join(f"{k} {v}" for k, v in _libraries().items())
    ref_libs = ", ".join(f"{k} {v}" for k, v in idx["inputs"]["libraries"].items())
    return "bytes", (
        f"write_mat's bytes differ here from the reference platform's in {len(diff)} of "
        f"{len(want)} files ({', '.join(diff[:3])}{', ...' if len(diff) > 3 else ''}; here "
        f"{libs}; reference {ref_libs}), so MATLAB's load verdicts are not for these files"
    )


def _locked() -> bool:
    return os.environ.get(LOCKED_ENV) == "1"


def check_committed() -> Path:
    """the committed copy, checked: made for the case's key (or, outside the locked environment,
    for the key the case has with the reference platform's write_mat bytes), every listed file
    there with its SHA-256 and no other, no absolute path in any, and the four outputs it gives
    again (withheld files by their recorded hashes) with the hashes of MATLAB's result (the
    store's, else the manifest's); fails the test otherwise"""
    from petakit5d.testing.compare import vhash

    where = f"tests/io/{COMMITTED.name}"
    idx = committed_index()
    state, why = key_state()
    if state == "changed":
        pytest.fail(why, pytrace=False)
    if state == "bytes":
        if _locked() or oracle.Store.from_env() is not None:
            pytest.fail(
                f"{why}; in the locked environment that is a changed write_mat: refresh it "
                f"({REFRESH})",
                pytrace=False,
            )
        entry = oracle.load_manifest(oracle.manifest_path(REFERENCES)).get(REFERENCES.id) or {}
        if entry.get("key") != idx["key"]:
            pytest.fail(
                f"{where} and test_matfile.oracle.json are of other keys: refresh it ({REFRESH})",
                pytrace=False,
            )
        if not oracle.same_commit(entry.get("oracle", ""), oracle.expected_commit()):
            pytest.fail(f"{where}: the manifest is of another oracle commit", pytrace=False)
        ref = oracle.Reference.from_manifest(entry)
    else:
        ref = oracle.reference(REFERENCES)  # fails on a stale manifest or another oracle commit
    if ref.status != "ok" or ref.outputs is None:
        pytest.fail(f"MATLAB's result of {REFERENCES.id} is an error", pytrace=False)
    if idx.get("oracle") != ref.commit:
        pytest.fail(
            f"{where} was made with oracle {str(idx.get('oracle'))[:7]}, the reference is of "
            f"{ref.commit[:7]}: refresh it ({REFRESH})",
            pytrace=False,
        )
    withheld = idx["withheld"]
    listed = {f: h for f, h in idx["files"] if f not in withheld} | idx["logs"]
    present = {
        p.relative_to(COMMITTED).as_posix()
        for p in COMMITTED.rglob("*")
        if p.is_file() and p.name not in _DESKTOP_FILES
    } - {COMMITTED_INDEX}
    bad = [f"missing {f}" for f in sorted(set(listed) - present)]
    bad += [f"not listed {f}" for f in sorted(present - set(listed))]
    bad += [
        f"changed {f}"
        for f in sorted(set(listed) & present)
        if _sha256((COMMITTED / f).read_bytes()) != listed[f]
    ]
    if bad:
        more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
        pytest.fail(f"{where}: {'; '.join(bad[:5])}{more}: refresh it ({REFRESH})", pytrace=False)
    got = [vhash(v) for v in _folder_outputs(COMMITTED, [f for f, _ in idx["files"]], withheld)]
    want = [vhash(v) for v in ref.outputs]
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if g != w:
            pytest.fail(
                f"{where} and its index do not give output {i + 1} of MATLAB's result "
                f"(hash {g[:12]}, MATLAB's {w[:12]}): refresh it ({REFRESH})",
                pytrace=False,
            )
    return COMMITTED


def refresh_committed(forbid: re.Pattern | None = None) -> None:
    """write the committed copy from the golden store's result of REFERENCES' current key: only
    for the repository's oracle commit and the manifest's key; files with an absolute path (or a
    match of ``forbid``) withheld; replaced in one rename"""
    import shutil

    store = oracle.Store.from_env()
    if store is None:
        raise SystemExit(f"no golden store ({oracle.ENV_GOLDEN} is not a folder)")
    if not oracle.same_commit(store.commit, oracle.expected_commit()):
        raise SystemExit(
            f"the store is of oracle {store.commit[:7]}, the repository's is "
            f"{oracle.expected_commit()[:7]} (tests/oracle_matlab/ORACLE_COMMIT)"
        )
    key = REFERENCES.key()
    if not store.has(key):
        raise SystemExit(
            f"the store has no result of {REFERENCES.id} for key {key[:12]}: run orun.sh "
            "tests/io/test_matfile.py first"
        )
    entry = oracle.load_manifest(oracle.manifest_path(REFERENCES)).get(REFERENCES.id) or {}
    if entry.get("key") != key:
        raise SystemExit("test_matfile.oracle.json is not of this key: run orun.sh -M first")
    ref = store.load(key)
    if ref.status != "ok":
        raise SystemExit(f"MATLAB's result of {REFERENCES.id} is an error: {ref.error}")
    from petakit5d.testing.compare import vhash

    withheld = {}

    def skip(name: str) -> bool:
        return name in withheld

    names, data = ref.outputs[0].items, ref.outputs[1].items
    for n, b in zip(names, data, strict=True):
        raw = b.data.tobytes(order="F")
        hits = _scan(n.text(), raw, forbid)
        if hits:
            withheld[n.text()] = {"vhash": vhash(_column(raw)), "bytes": len(raw), "hits": hits}
    new = COMMITTED.with_name(f".{COMMITTED.name}.new")
    old = COMMITTED.with_name(f".{COMMITTED.name}.old")
    for d in (new, old):
        shutil.rmtree(d, ignore_errors=True)
    new.mkdir()
    try:
        files = write_reference_folder(ref.outputs, new, skip)
        for p in new.rglob("*"):  # the same scan on what was written: nothing may slip through
            if p.is_file() and _scan(p.name, p.read_bytes(), forbid):
                raise SystemExit(f"refusing to write {p.relative_to(new)}: it holds a path")
        idx = {
            "case": REFERENCES.id,
            "key": key,
            "oracle": ref.commit,
            "matlab": ref.meta.get("matlab_version", ""),
            "files": [[f, _sha256(b)] for f, b in files],
            "withheld": {f: {k: w[k] for k in ("vhash", "bytes")} for f, w in withheld.items()},
            "logs": {fn: _sha256((new / fn).read_bytes()) for fn in _LOGS},
            "inputs": {
                "tree": REFERENCES.inputs["py"].hash(),
                "libraries": _libraries(),
                "files": _tree_files(REFERENCES.inputs["py"].local()),
            },
        }
        text = json.dumps(idx, indent=1, sort_keys=False)
        (new / COMMITTED_INDEX).write_bytes((text + "\n").encode("utf-8"))
        if COMMITTED.exists():
            COMMITTED.rename(old)
        new.rename(COMMITTED)
    finally:
        shutil.rmtree(new, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)
    for f, w in withheld.items():
        print(f"withheld {f}: {len(w['hits'])} path(s)")
    print(f"wrote {len(files) - len(withheld) + len(_LOGS)} files of key {key[:12]} to {COMMITTED}")


def _skip_withheld(rel: str, folder: Path) -> None:
    """skip a test that needs a file of MATLAB's withheld from the copy (without the store)"""
    if folder == COMMITTED and rel in committed_index()["withheld"]:
        pytest.skip(
            f"MATLAB's {rel} holds absolute paths (a function handle's file and MATLAB's folder): "
            "not committed, read only with the golden store"
        )


@oracle.parametrize([REFERENCES])
def test_matlab_references(case, tmp_path) -> None:
    """MATLAB's side ran without an error (the reference exists for these cases and files; in
    CI the manifest's key is the case's)"""
    if oracle.Store.from_env() is None and not _locked():
        state, why = key_state()
        if state == "bytes":
            pytest.skip(why)
    oracle.check(case, tmp_path)


@pytest.mark.oracle
def test_committed_references(tmp_path: Path) -> None:
    """the committed copy of REFERENCES' outputs is MATLAB's current result: its key, its files
    and their hashes (check_committed); with the store, byte for byte the store's (the withheld
    files by their SHA-256)"""
    folder = check_committed()
    if oracle.Store.from_env() is None:
        return
    ref = oracle.reference(REFERENCES)
    want = tmp_path / "store"
    want.mkdir()
    files = dict(write_reference_folder(ref.outputs, want))
    idx = committed_index()
    for f, w in idx["withheld"].items():
        assert _sha256(files[f]) == dict(idx["files"])[f], f"withheld {f} differs from the store's"
        assert _scan(f, files[f]), f"withheld {f} holds no path: it should be committed"
        assert w["bytes"] == len(files[f])
        (want / f).unlink()

    def tree(d: Path) -> dict[str, bytes]:
        return {
            p.relative_to(d).as_posix(): p.read_bytes()
            for p in d.rglob("*")
            if p.is_file() and p.name != COMMITTED_INDEX and p.name not in _DESKTOP_FILES
        }

    got, exp = tree(folder), tree(want)
    assert sorted(got) == sorted(exp), "the committed copy has other files than the store's"
    diff = [f for f in sorted(exp) if got[f] != exp[f]]
    assert not diff, f"files that differ from the store's: {diff[:5]}: refresh ({REFRESH})"


@pytest.mark.oracle
def test_committed_references_hold_no_paths() -> None:
    """no committed file holds an absolute path, in ASCII, UTF-16 or compressed text (MATLAB's
    function handles do: those files are withheld)"""
    hits = {}
    for p in sorted(COMMITTED.rglob("*")):
        if p.is_file():
            found = _scan(p.name, p.read_bytes())
            if found:
                hits[p.relative_to(COMMITTED).as_posix()] = found[:2]
    assert not hits, f"files with absolute paths, never to be committed: {hits}"


@pytest.mark.parametrize(
    "text",
    [
        "/opt/site/matlab/r2024b",
        "/data/émile/x.m",
        "/data/josé/x.m",
        "\\\\lab-nfs\\projects\\embryo",
        "C:\\x.m",
        "D:\\data",
        "C:\\Program Files\\MATLAB",
        "/mnt/projects/real_lab_share/sample7",
        "/mnt/projects/embryo_2024/../../srv/someone/x",
    ],
)
def test_path_texts_finds_paths_in_bytes(text: str) -> None:
    """the byte scan sees a path in UTF-8, UTF-16 (either byte alignment) and zlib streams"""
    for raw in (
        text.encode(),
        text.encode("utf-16-le"),
        b"\x07" + text.encode("utf-16-le"),
        text.encode("utf-16-be"),
        b"\x00\x01" + zlib.compress(b"xx" + text.encode("utf-16-le")) + b"\x00",
        b"\x00\x01" + zlib.compress(text.encode()) + b"\x00",
    ):
        assert path_texts(raw), raw


def test_path_texts_allows_the_placeholder_and_hdf5_names() -> None:
    for raw in (b"/mnt/projects/embryo_2024/x.tif", b"/#refs#/b", b"/st_nested", b"a/b/c"):
        assert not path_texts(raw), raw


@pytest.mark.parametrize("version", VERSIONS)
def test_path_texts_reads_char_values(version: str, tmp_path: Path) -> None:
    """the char value scan of a MAT-file: a char matrix's rows (stored column by column, so no
    byte scan sees them) and a path one folder deep (too common in bytes to look for there)"""
    from petakit5d.io.matfile import write_mat

    rows = ["/opt/site/x.m", "/opt/site/y.m"]
    matrix = np.array([list(r) for r in rows], dtype="<U1")
    for value in (matrix, "/sitefs", {"f": np.array(["\\\\nfs\\x"], dtype=object)}):
        f = tmp_path / "v.mat"
        write_mat(f, {"v": value}, version=version)
        raw = f.read_bytes()
        if value is matrix:
            assert not path_texts(raw), "the byte scan should not see a column-major matrix"
        assert path_texts(raw, mat=True), value
    write_mat(f, {"v": "/mnt/projects/embryo_2024/x.tif", "w": "a/b"}, version=version)
    assert not path_texts(f.read_bytes(), mat=True)


@pytest.fixture(scope="module")
def matlab_ref(tmp_path_factory) -> Path:
    """MATLAB's results of REFERENCES as a folder: ml<version>/<case>.mat, ascii/<case>.txt,
    save_log.txt and load_results.txt; from the golden store, else (CI) the committed copy"""
    if oracle.Store.from_env() is None:
        return check_committed()
    ref = oracle.reference(REFERENCES)
    if ref.source != "store" or ref.status != "ok":
        pytest.fail(f"no MATLAB result of {REFERENCES.id} in the golden store", pytrace=False)
    out = tmp_path_factory.mktemp("matfile_ref")
    write_reference_folder(ref.outputs, out)
    return out


@pytest.mark.oracle
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_matlab_reads(case: MatCase, version: str, matlab_ref: Path) -> None:
    """read_mat reads what MATLAB R2024b saves"""
    from petakit5d.io.matfile import read_mat

    ref = matlab_ref
    if version not in case.ml:
        pytest.skip(f"MATLAB's -v{version} does not keep this value")
    rel = f"ml{version}/{case.name}.mat"
    _skip_withheld(rel, ref)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = read_mat(ref / rel)
    assert list(got) == [case.name]
    assert_same(got[case.name], case.python(), f"{case.name} (MATLAB -v{version})")


@pytest.mark.oracle
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_matlab_reads_by_name(case: MatCase, version: str, matlab_ref: Path) -> None:
    """read_mat of the variable by name (MAT 5: the named reader, objects' store read as needed)
    reads what MATLAB saves"""
    from petakit5d.io.matfile import read_mat

    ref = matlab_ref
    if version not in case.ml:
        pytest.skip(f"MATLAB's -v{version} does not keep this value")
    rel = f"ml{version}/{case.name}.mat"
    _skip_withheld(rel, ref)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = read_mat(ref / rel, [case.name])
    assert list(got) == [case.name]
    assert_same(got[case.name], case.python(), f"{case.name} (MATLAB -v{version}, by name)")


@pytest.mark.oracle
@pytest.mark.parametrize("case", [c for c in CASES if c.write], ids=lambda c: c.name)
def test_matlab_loads(case: MatCase, matlab_ref: Path) -> None:
    """MATLAB loads what write_mat writes: the MATLAB side's verdicts (load_results.txt); outside
    the locked environment skipped where write_mat's bytes differ from those MATLAB loaded"""
    ref = matlab_ref
    if ref == COMMITTED and not _locked():
        state, why = key_state()
        if state == "bytes":
            pytest.skip(why)
    verdicts = {}
    for line in (ref / "load_results.txt").read_text().splitlines():
        key, _, verdict = line.partition(" ")
        verdicts[key] = verdict
    n = 1 + len(case.inputs)
    for v in case.versions:
        for i in range(n):
            key = f"py{v}/{case.name}_{i}"
            assert verdicts.get(key) == "ok", f"{key}: {verdicts.get(key, 'not loaded')}"


@pytest.mark.oracle
@pytest.mark.parametrize(
    ("name", "expr", "value", "opts"), ASCII_CASES, ids=[a[0] for a in ASCII_CASES]
)
def test_matlab_ascii(name, expr, value, opts, tmp_path: Path, matlab_ref: Path) -> None:
    """save_ascii writes the bytes MATLAB's save -ascii writes"""
    from petakit5d.io.matfile import save_ascii

    ref = matlab_ref
    fn = tmp_path / f"{name}.txt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        save_ascii(fn, value, double="-double" in opts, tabs="-tabs" in opts)
    assert fn.read_bytes() == (ref / "ascii" / f"{name}.txt").read_bytes()


if __name__ == "__main__":
    import argparse

    # as tests/conftest.py: the harness next to the tests (also with petakit5d installed)
    os.environ.setdefault(
        "PETAKIT5D_ORACLE_HARNESS", str(Path(__file__).resolve().parent.parent / "oracle_matlab")
    )
    ap = argparse.ArgumentParser(description=f"write {COMMITTED.name}/ from the golden store")
    ap.add_argument("--refresh", action="store_true", required=True)
    ap.add_argument(
        "--forbid-file",
        help="a file of regular expressions (one per line): files whose text "
        "matches one are withheld too (a site's names, kept out of the repository)",
    )
    ns = ap.parse_args()
    pats = []
    if ns.forbid_file:
        pats = [x for x in Path(ns.forbid_file).read_text().splitlines() if x.strip()]
    refresh_committed(re.compile("|".join(pats), re.I) if pats else None)


SPARSE = np.array([[1.0, 0, 0], [0, 0, 3], [2, 0, 0], [0, 0, 0]])  # ir 0, 2, 1; jc 0, 2, 2, 3
SPARSE_DAMAGE = {
    "a row past the end": ("ir", [0, 4, 1]),
    "a row of 2**32": ("ir", [0, 2**32, 1]),
    "a row of 2**63": ("ir", [0, 2**63, 1]),
    "a row of -1": ("ir", [0, 2**64 - 1, 1]),
    "a column start of 2**32": ("jc", [0, 2**32, 2, 3]),
    "a column start of 2**63": ("jc", [0, 2**63, 2, 3]),
    # (their int64 differences overflow and are positive; as int32 they would be 0, 1, 2, 3)
    "column starts that overflow": ("jc", [0, 2**63 - 2**32 + 1, 2**64 - 2**33 + 2, 3]),
    "columns that go back": ("jc", [0, 2, 1, 3]),
    "a last column that goes back": ("jc", [0, 2, 3, 2]),
    "columns that go back to none": ("jc", [0, 2, 3, 0]),
    "more entries than there are": ("jc", [0, 2, 2, 2**32 + 3]),
    "a first column that starts late": ("jc", [1, 2, 2, 3]),
}


@pytest.mark.parametrize("damage", SPARSE_DAMAGE)
def test_a_damaged_sparse_variable_is_an_error(tmp_path, damage):
    """not another matrix, and none that crashes SciPy"""
    import h5py
    import scipy.sparse as sp

    from petakit5d.io import read_mat, write_mat

    path = tmp_path / "a.mat"
    write_mat(path, {"x": sp.csc_array(SPARSE)}, version="7.3")
    assert np.array_equal(read_mat(path)["x"].toarray(), SPARSE)
    key, values = SPARSE_DAMAGE[damage]
    with h5py.File(path, "r+") as f:
        assert f["x"][key].shape == (len(values),) and f["x"][key].dtype == np.uint64
        f["x"][key][:] = np.array(values, np.uint64)
    with pytest.raises(ValueError, match="damaged"):
        read_mat(path)


def _good_sparse():
    """the parts of ``SPARSE`` as a v7.3 file has them, with an imaginary one"""
    ir, jc = np.array([0, 2, 1], np.uint64), np.array([0, 2, 2, 3], np.uint64)
    return {"ir": ir, "jc": jc, "re": np.array([1.0, 2, 3]), "im": np.zeros(3), "shape": (4, 3)}


@pytest.mark.parametrize(
    "damage",
    [
        *({k: np.array(v)[()]} for k in ("ir", "jc", "re", "im") for v in (np.uint64(3),)),
        *({k: np.zeros((4, 1), np.uint64)} for k in ("ir", "jc", "re", "im")),
        *({k: np.zeros(0, np.uint64)} for k in ("ir", "jc", "re", "im")),
        *({k: np.zeros(1)} for k in ("re", "im")),
        {"ir": np.array([0, 2, 1], np.int32).view(np.float32)},
        {"ir": np.array([0, np.nan, 1])},
        {"jc": np.array([0.0, 2, 2, 3])},
        {"re": np.array([b"1", b"2", b"3"])},
        {"im": np.array(["1", "2", "3"], object)},
        {"shape": (4, 2)},
        {"shape": (4, 3, 1)},
        {"shape": (-1, 3)},
        {"shape": (2**63, 3)},
        {"shape": (2**63, 0), "jc": np.zeros(1, np.uint64)},
        {"shape": (2**64 - 1, 0), "jc": np.zeros(1, np.uint64)},
        {"shape": (4, -1), "jc": np.zeros(0, np.uint64)},
    ],
    ids=lambda d: "-".join(f"{k}{getattr(v, 'shape', v)}" for k, v in d.items()),
)
def test_the_parts_of_a_sparse_variable_must_fit_together(damage):
    """whatever the file has for one of them: other sizes, dimensions or types"""
    from petakit5d.io.matfile import _csc

    def csc(p):
        parts = {k: v if k == "shape" else np.asarray(v) for k, v in p.items()}
        return _csc(parts["ir"], parts["jc"], [parts["re"], parts["im"]], parts["shape"], False)

    assert np.array_equal(csc(_good_sparse()).toarray(), SPARSE)
    with pytest.raises(ValueError, match="damaged"):
        csc(_good_sparse() | damage)


@pytest.mark.parametrize("rows", [2**63, 2**64 - 1])
def test_a_damaged_number_of_rows_is_an_error(tmp_path, rows):
    """also without columns, where SciPy takes it"""
    import h5py
    import scipy.sparse as sp

    from petakit5d.io import read_mat, write_mat

    path = tmp_path / "a.mat"
    write_mat(path, {"x": sp.csc_array((4, 0))}, version="7.3")
    assert read_mat(path)["x"].shape == (4, 0)
    with h5py.File(path, "r+") as f:
        f["x"].attrs["MATLAB_sparse"] = np.uint64(rows)
    with pytest.raises(ValueError, match="damaged"):
        read_mat(path)


def test_the_type_of_sparse_indices_goes_by_the_size(tmp_path):
    import scipy.sparse as sp

    from petakit5d.io import read_mat, write_mat

    path = tmp_path / "a.mat"
    for rows, dtype in ((2**31 - 1, np.int32), (2**31, np.int64)):
        x = sp.csc_array(([5.0], ([rows - 1], [0])), shape=(rows, 1))
        write_mat(path, {"x": x}, version="7.3")
        y = read_mat(path)["x"]
        assert y.shape == (rows, 1) and y.indices.tolist() == [rows - 1] and y.data == [5]
        assert y.indices.dtype == y.indptr.dtype == dtype


@pytest.mark.parametrize("version", ["6", "7", "7.3"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_values_keep_infinite_parts_and_the_sign_of_zero(tmp_path, version, dtype):
    """1j * Inf has a real part of NaN"""
    import scipy.sparse as sp

    from petakit5d.io import read_mat, write_mat

    inf, nan = np.inf, np.nan
    re, im = [1, inf, -inf, nan, 0, -0.0, 3], [inf, 2, nan, -inf, -0.0, inf, -0.0]
    x = np.empty((1, 7), dtype, order="F")
    x.real, x.imag = re, im
    path = tmp_path / "a.mat"
    write_mat(path, {"x": x, "s": sp.csc_array(x.astype(np.complex128))}, version=version)
    y = read_mat(path)
    assert y["x"].dtype == dtype and y["s"].shape == (1, 7)
    full = y["s"].toarray()[0]
    for part, want in (("real", re), ("imag", im)):
        got = getattr(y["x"], part)[0]
        assert np.array_equal(got, want, equal_nan=True)
        assert np.array_equal(np.signbit(got[4:]), np.signbit(want[4:]))
        assert np.array_equal(getattr(full, part), want, equal_nan=True)


@pytest.mark.parametrize("shape", [None, (0,), (), (4, 1), (2, 2)])
def test_a_sparse_variable_whose_column_starts_are_no_list_is_an_error(tmp_path, shape):
    """(None: there are none)"""
    import h5py
    import scipy.sparse as sp

    from petakit5d.io import read_mat, write_mat

    path = tmp_path / "a.mat"
    write_mat(path, {"x": sp.csc_array(SPARSE)}, version="7.3")
    with h5py.File(path, "r+") as f:
        del f["x"]["jc"]
        jc = np.array([0, 2, 2, 3], np.uint64)
        if shape is not None:
            f["x"].create_dataset("jc", data=jc[: math.prod(shape)].reshape(shape))
    with pytest.raises(ValueError, match="damaged"):
        read_mat(path)


@pytest.mark.parametrize(
    ("good", "bad"),
    [([0, 2, 1], [0, -1, 1]), ([0, 2, 1], [0, 4, 1]), ([0, 2, 2, 3], [0, -5, 2, 3]),
     ([0, 2, 2, 3], [0, 2, 2, -1])],
)  # fmt: skip
def test_a_damaged_sparse_variable_of_v6_is_an_error(tmp_path, good, bad):
    import scipy.sparse as sp

    from petakit5d.io import read_mat, write_mat

    path = tmp_path / "a.mat"
    write_mat(path, {"x": sp.csc_array(SPARSE)}, version="6")
    assert np.array_equal(read_mat(path)["x"].toarray(), SPARSE)
    raw, was = path.read_bytes(), np.array(good, np.int32).tobytes()
    assert raw.count(was) == 1
    path.write_bytes(raw.replace(was, np.array(bad, np.int32).tobytes()))
    with pytest.raises(ValueError, match="damaged"):
        read_mat(path)
    # (one flipped bit in the type of the indices: miINT32 to miSINGLE, all of which are near 0)
    at = raw.index(was) - 8
    assert raw[at : at + 4] == np.int32(5).tobytes()
    path.write_bytes(raw[:at] + np.int32(7).tobytes() + raw[at + 4 :])
    with pytest.raises(ValueError, match="damaged"):
        read_mat(path)


@pytest.mark.parametrize("fmt", ["bsr", "coo", "csc", "csr", "dia", "dok", "lil"])
@pytest.mark.parametrize("shape", [(3, 4), (0, 4)])
def test_every_sparse_format_is_written_as_the_same_sparse_variable(tmp_path, fmt, shape):
    """a DOK array is a dict too, which would make it a struct"""
    import scipy.sparse as sp

    from petakit5d.io.matfile import read_mat, write_mat

    a = np.zeros(shape)
    if a.size:
        a[0, 1], a[2, 3] = 2.5, -1
    write_mat(tmp_path / "a.mat", {"x": sp.csc_array(a).asformat(fmt)})
    write_mat(tmp_path / "b.mat", {"x": sp.csc_array(a)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # (SciPy 2.0 deprecates its matrices)
        write_mat(tmp_path / "c.mat", {"x": sp.csc_matrix(a).asformat(fmt)})
    x, y, z = (read_mat(tmp_path / f)["x"] for f in ("a.mat", "b.mat", "c.mat"))
    assert type(x) is type(y) is type(z) is sp.csc_array and x.shape == z.shape == shape
    np.testing.assert_array_equal(x.toarray(), a)
    np.testing.assert_array_equal(z.toarray(), a)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("n", [0, 3])
def test_a_sparse_variable_is_a_csc_array_that_scipy_solves(tmp_path, version, n):
    """read without SciPy's warning about its matrix classes, and with the int32 indices those
    have, which some of SciPy's solvers ask for (an array class keeps int64 ones)"""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla

    from petakit5d.io.matfile import read_mat, write_mat

    a = np.array([[4.0, 0, 1], [0, 2, 0], [1, 0, 3]])[:n, :n]
    write_mat(tmp_path / "a.mat", {"x": sp.csc_array(a)}, version=version)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = read_mat(tmp_path / "a.mat")["x"]
    assert type(x) is sp.csc_array and x.shape == (n, n) and x.dtype == np.float64
    assert x.indices.dtype == x.indptr.dtype == np.int32
    if n:
        b = np.array([1.0, 2, 3])
        np.testing.assert_allclose(a @ sla.splu(x).solve(b), b, rtol=1e-14)
        np.testing.assert_array_equal(x @ b, a @ b)
