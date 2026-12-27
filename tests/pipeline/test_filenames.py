"""File names of datasets: MATLAB's regular expressions, channel patterns, the tile name
grammar, parseImageFilenames, groupImageFilenamesByChannels and XR_parseImageFilenames.

Every name here is made up. The oracle cases compare with MATLAB; the unit tests pin the
translation rules and the streaming rule (file times can't go into references).
"""

from __future__ import annotations

import os
import re
import struct
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from petakit5d.jobs.files import Looks
from petakit5d.pipeline import filenames as fnm
from petakit5d.pipeline.filenames import (
    MatlabError,
    group_image_filenames_by_channels,
    matches_channel_pattern,
    matlab_regex,
    parse_dataset_filenames,
    parse_filename_fields,
    parse_image_filenames,
)
from petakit5d.testing import oracle
from petakit5d.testing.cases import Case, InPath, Tree, mcell

# ---------------------------------------------------------------------------------------------
# a corpus of made-up names
# ---------------------------------------------------------------------------------------------


def tile(
    cam: str | None = "A",
    ch: int = 0,
    x: int = 0,
    y: int = 0,
    z: int = 0,
    t: int = 0,
    it: str = "0000",
    sub: str = "_0000",
    laser: int = 488,
    prefix: str = "",
    msec: int = 0,
    abs_: int = 1234567,
    stack: int = 0,
    suffix: str = "",
) -> str:
    """an LLSM style tile name (without extension), as the scope software writes them"""
    cam_s = f"_Cam{cam}" if cam else ""
    return (
        f"{prefix}Scan_Iter_{it}{sub}{cam_s}_ch{ch}_CAM1_stack{stack:04d}_{laser}nm_"
        f"{msec:07d}msec_{abs_:010d}msecAbs_{x:03d}x_{y:03d}y_{z:03d}z_{t:04d}t{suffix}"
    )


NAMES = [
    tile(),
    tile("B", 1, laser=560),
    tile("A", 0, x=-1, y=2, z=-3),
    tile("A", 2, it="0003", sub="_0001_0002", laser=642, t=17),
    tile("B", 0, prefix="sample01_", msec=1500, abs_=987654321),
    tile(None, 0),
    tile(None, 1, x=1, prefix="emb_"),
    tile("A", 0, sub=""),
    tile("A", 0, suffix="_part0001"),
    tile("AB", 0),
    "RAW_exp01_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000558259msecAbs_000x_000y_000z_0000t",
    "ff_CamB_ch0_CAM1_stack0000_488nm_0000000msec_0096911533msecAbs_000x_000y_000z_0017t",
    "cell1_488_ch0_stack0000",
    "Tile_Z001_Y002_X003_ch0",
    "scan_iter_0000_0000_cama_ch0_cam1_stack0000_488nm_0000000msec_0000000001msecabs_"
    "000x_000y_000z_0000t",
    "",
    "plain",
    "SCAN_ITER_0000_0000_CamA_ch0_cam1_STACK0000_488NM_0000000MSEC_0000000001MSECABS_"
    "001X_002Y_003Z_0004T",
    tile("A", 0, prefix="a") + "-" + tile("B", 1, x=5, it="0002", prefix="b"),
]

# MATLAB regular expressions with texts: each one pins a translation rule (module docstring)
REGEXP_CORPUS = [
    (r"a\bb", "a\bb"),
    (r"a\bb", "a b"),
    (r"\<b", "a b"),
    (r"\<b", "ab"),
    (r"b\>", "ab c"),
    (r"b\>", "abc"),
    (r"ab$", "ab\n"),
    (r"ab$", "ab"),
    (r"^ab", "\nab"),
    (r"a.b", "a\nb"),
    (r"a\wb", "aéb"),
    (r"a\db", "a٣b"),
    (r"a\sb", "a\x1cb"),
    (r"a\sb", "a\vb"),
    (r"a\Sb", "a\x1cb"),
    (r"a[\s]b", "a\tb"),
    (r"a\qb", "aqb"),
    (r"a\_b", "a_b"),
    (r"a\x5fb", "a_b"),
    (r"a\x5fb", "a׻"),
    (r"a\x{5f}b", "a_b"),
    (r"a\o137b", "a_b"),
    (r"a\o{137}b", "a_b"),
    (r"(?<n>a)\k<n>", "aa"),
    (r"(a)\1", "aa"),
    (r"(?i)a_b", "A_B"),
    (r"a(?i)_B", "a_b"),
    (r"a(?i)b|C", "xc"),
    (r"(a(?i)b)|C", "xc"),
    (r"(a(?i)b|C)", "xc"),
    (r"a)", "a)"),
    (r"*a", "*a"),
    (r"a**", "aa*"),
    (r"a*+b", "aab"),
    (r"a*?b", "aab"),
    (r"a+?", "aa"),
    (r"a??b", "ab"),
    (r"a{2}", "aaa"),
    (r"a{2,}", "aaaa"),
    (r"a{1,2}", "aaa"),
    (r"a{,1}b", "a{,1}b"),
    (r"a{,1}b", "ab"),
    (r"a{x}", "a{x}"),
    (r"{2}a", "{2}a"),
    (r"(?>a+)b", "aab"),
    (r"(?#note)ab", "ab"),
    (r"(?:ab)+", "abab"),
    (r"x(?=y)", "xy"),
    (r"x(?!y)", "xyxz"),
    (r"(?<=a_)b", "a_b"),
    (r"(?<!a)b", "abcb"),
    (r"[\w.]+", "a.b c"),
    (r"[^\w]", "ab-c"),
    (r"[]a]", "]"),
    (r"[^]a]", "a]b"),
    (r"[a-c]+", "abcd"),
    (r"[a&&b]", "&"),
    (r"[a|b]", "|"),
    (r"[a~b]", "~"),
    (r"[[a]", "["),
    (r"[[a]", "[a"),
    (r"[[a]]", "a"),
    (r"[x[a]]", "a"),
    (r"[x[a]]", "["),
    (r"[x[a]]", "]"),
    (r"[x[a]]", "x]"),
    (r"[[:alpha:]]", "b"),
    (r"[[:alpha:]]", ":"),
    (r"[[:digit:]]", "5"),
    (r"a[[b]c", "a[c"),
    (r"[x[a-c]y]", "b"),
    (r"[]", "a"),
    (r"[^]", "x"),
    (r"[^]a]", "xa]"),
    (r"[]a]", "a]"),
    (r"[]a]", "]a]"),
    (r"a[b]c[", "abc["),
    (r"a(b", "xab"),
    (r"(a|b", "(b"),
    (r"(?<n>a", "(?<n>a"),
    (r"a(?i)b(c)D", "aBcd"),
    (r"a|", "b"),
    (r"|a", "b"),
    (r"()", "b"),
    (r"a#b", "a#b"),
    (r"a b", "a b"),
    (r"a\.tif", "a.tif"),
    (r"a.tif", "aXtif"),
    (r"\\", "a\\b"),
    (r"a\\", "a\\"),
    (r"\t\d", "\t5"),
    ("a\\", "a\\"),
    ("a\\", "a"),
    (r"a(", "a("),
    (r"a[b", "a[b"),
    (r"a{2", "a{2"),
    (r"a{2,3", "a{2,3"),
    (r"((a)", "a"),
    (r"(?<na-me>a)", "a"),
    (r"_part\d+\.tif$", "x_part0012.tif"),
    (r"^(?!.*_part[0-9]*.tif).*$", "x_part0012.tif"),
    (r"^(?!.*_part[0-9]*.tif).*$", "x.tif"),
    (r"^(?!.*_part[0-9]*.tif).*$", ""),
    (r"Cam[AB]_ch[01]", "Scan_CamB_ch1_x"),
    (r"ch0_.*Iter_000[0-4]", "ch0_x_Iter_0003"),
]
# the forms MATLAB has and the translation refuses (variable-length lookbehind, dynamic
# expressions): the port fails with 'petakit5d:pipeline:unsupportedRegexp' instead of guessing
UNSUPPORTED = [r"(?<=a.?)b", r"(??a)", r"a(?@disp(1))"]

# channel patterns: as the tests, demos and wrappers use them, and patterns that are invalid
# expressions (MATLAB fails even where the text contains them)
CHANNEL_PATTERNS = [
    "CamA_ch0",
    "CamA",
    "CamB_ch0",
    "cama_ch0",
    "ch0",
    "Iter",
    "Tile",
    "Scan",
    "488",
    "000x_003y_000z",
    "0000t",
    "Scan_Iter_0000_0000_CamB_ch0",
    ".zarr",
    "Cam[AB]_ch[01]",
    "ch0_.*Iter_000[0-4]",
    "_ch[0-9]_",
    "",
    "Cam(A",
    "Cam)A",
    "Cam[A",
    "a{2",
    "*Cam",
]


def regexp_once(pats, texts, ignore_case=False):
    out = []
    for p, s in zip(pats, texts, strict=True):
        try:
            m = matlab_regex(p, ignore_case).search(s)
            out.append(m.group() if m else "")
        except MatlabError as err:
            out.append("ERR:" + err.identifier)
    return out


MATLAB_REGEXP_ONCE = (
    "p = in{1}; s = in{2}; r = cell(size(p)); "
    "for k = 1:numel(p); try; r{k} = %s(s{k}, p{k}, 'match', 'once'); "
    "catch ME; r{k} = ['ERR:' ME.identifier]; end; end; out = {r};"
)


def contains_matrix(names, patterns, ignore_case):
    out = []
    for p in patterns:
        try:
            out.append(np.array(matches_channel_pattern(names, p, ignore_case), bool))
        except MatlabError as err:
            out.append("ERR:" + err.identifier)
    return out


MATLAB_CONTAINS = (
    "n = in{1}; p = in{2}; ic = in{3}; r = cell(size(p)); "
    "for k = 1:numel(p); try; "
    "r{k} = contains(n, p{k}, 'IgnoreCase', ic) | contains(n, channel_regexp_pattern(p{k}), "
    "'IgnoreCase', ic); "
    "catch ME; r{k} = ['ERR:' ME.identifier]; end; end; out = {r};"
)

# the tile name grammar, as XR_parseSettingFiles_wrapper's lines
MATLAB_GRAMMAR = (
    "fsnames = in{1}; "
    "camExpression = '(?<prefix>\\w*)Scan_Iter_(?<Iter>(\\d+_)*\\d+?)_Cam(?<Cam>\\w+)_ch(?<ch>\\d+)"
    "_CAM1_stack(?<stack>\\d+)_(?<laser>\\d+)nm_(?<abstime>\\d+)msec_(?<fpgatime>\\d+)msecAbs_"
    "(?<x>-?\\d+)x_(?<y>-?\\d+)y_(?<z>-?\\d+)z_(?<t>\\d+)t'; "
    "expression = '(?<prefix>\\w*)Scan_Iter_(?<Iter>(\\d+_)*\\d+?)_ch(?<ch>\\d+)_CAM1_stack"
    "(?<stack>\\d+)_(?<laser>\\d+)nm_(?<abstime>\\d+)msec_(?<fpgatime>\\d+)msecAbs_(?<x>-?\\d+)x_"
    "(?<y>-?\\d+)y_(?<z>-?\\d+)z_(?<t>\\d+)t'; "
    "hasCam = ~cellfun(@isempty, regexp(fsnames, '_Cam\\w_ch', 'match')); "
    "tmp = cell(numel(fsnames), 1); "
    "tmp(hasCam) = regexpi(fsnames(hasCam), camExpression, 'names', 'once'); "
    "tmp(~hasCam) = regexpi(fsnames(~hasCam), expression, 'names', 'once'); out = {tmp};"
)


def grammar(fsnames):
    return parse_filename_fields(fsnames)


# ---------------------------------------------------------------------------------------------
# dataset folders
# ---------------------------------------------------------------------------------------------


def _touch(folder: Path, names) -> None:
    for n in names:
        (folder / n).write_bytes(b"")


def make_listing(root: Path) -> None:
    # parseImageFilenames lists names only: empty files are enough
    a = root / "d1"
    a.mkdir()
    _touch(a, [tile("A", 0, y=i) + ".tif" for i in range(3)])
    _touch(a, [tile("B", 0, y=i) + ".tif" for i in range(2)])
    _touch(a, [tile("A", 1) + ".tif", tile("A", 0, suffix="_part0001") + ".tif"])
    _touch(a, ["notes.txt", "Upper_CAMA_CH0.tif", "x_CamA_ch0.tiff", ".hidden_CamA_ch0.tif"])
    _touch(a, ["img_CamA_ch0.nd2", "img_CamB_ch0.CZI", "img_CamA_ch0.czi.bak"])
    (a / (tile("A", 0, t=1) + ".zarr")).mkdir()
    (a / (tile("B", 0, t=1) + ".zarr")).mkdir()
    b = root / "d2"
    b.mkdir()
    _touch(b, [tile(None, 0, x=i) + ".tif" for i in range(2)])
    (root / "empty").mkdir()


def listing_out(r: fnm.ImageFilenames):
    return [r.fnames, r.fsns, r.fd_inds + 1.0, r.filepaths, r.ch_inds + 1.0]


def py_listing(d, sub, zarr, pats, fmts=None):
    paths = [d + s for s in sub] if isinstance(sub, list) else d + sub
    if fmts is None:
        return parse_image_filenames(paths, zarr, pats)
    return parse_image_filenames(paths, zarr, pats, data_formats=fmts)


ML_LISTING = (
    "d = in{1}; sub = in{2}; if iscell(sub); p = cellfun(@(x) [d x], sub, 'unif', 0); "
    "else; p = [d sub]; end; "
    "if numel(in) > 4; [a, b, c, e, f] = parseImageFilenames(p, in{3}, in{4}, "
    "'dataFormats', in{5}); "
    "else; [a, b, c, e, f] = parseImageFilenames(p, in{3}, in{4}); end; out = {a, b, c, e, f};"
)

LISTING_OUTPUTS = ["fnames", "fsns", "fd_inds", "filepaths", "ch_inds"]


def _listing_case(cid, sub, zarr, pats, fmts=None, error=False):
    args = [InPath("root"), sub, zarr, pats] + ([fmts] if fmts is not None else [])
    return Case(
        cid,
        code=ML_LISTING,
        args=args,
        nargout=5,
        outputs=LISTING_OUTPUTS,
        python=py_listing,
        py_out=listing_out,
        inputs={"root": Tree(make_listing, "root")},
        warnings="ids",
        expect_error=error,
        py_error=MatlabError,
    )


EMPTY = mcell()


def make_groups_corpus():
    a = [tile("A", 0, y=i) for i in range(3)]
    b = [tile("B", 0, y=i) for i in range(3)]
    return a, b


def group_out(g):
    return [np.asarray(g, np.float64) + 1.0]


def py_group(names, pats, ch=None):
    if ch is None:
        return group_image_filenames_by_channels(names, pats)
    return group_image_filenames_by_channels(names, pats, [c - 1 for c in ch])


def _group_case(cid, names, pats, ch=None, error=False):
    args = [names, pats] + ([ch] if ch is not None else [])
    py_args = [[] if n is EMPTY else n for n in args]
    return Case(
        cid,
        matlab="groupImageFilenamesByChannels",
        args=args,
        py_args=py_args,
        python=py_group,
        py_out=group_out,
        expect_error=error,
        py_error=MatlabError,
    )


# XR_parseImageFilenames on small tiff and zarr datasets


def raw_tiff(path: Path, vol_yxz: np.ndarray) -> None:
    """write MATLAB's (y, x, z) array (or (y, x) image) as an uncompressed little-endian TIFF,
    each page's IFD followed by its one strip, byte for byte without a tiff library: the
    dataSizes of XR_parseImageFilenames hold files' bytes (groupPartialVolumeFiles reads the
    image size of the first and last file only and gives the files in between their bytes),
    which cpp-tiff versions change by a few bytes for the same data"""
    vol = np.asarray(vol_yxz)
    vol = vol.reshape(vol.shape[0], vol.shape[1], -1)
    h, w, n = vol.shape
    nbytes = h * w * vol.itemsize
    fmt = {"u": 1, "i": 2, "f": 3}[vol.dtype.kind]
    out = bytearray(b"II*\0" + struct.pack("<I", 8))
    for k in range(n):
        strip = len(out) + 2 + 11 * 12 + 4
        nxt = strip + nbytes + nbytes % 2 if k + 1 < n else 0
        tags = [
            (256, 4, w),
            (257, 4, h),
            (258, 3, 8 * vol.itemsize),
            (259, 3, 1),
            (262, 3, 1),
            (273, 4, strip),
            (277, 3, 1),
            (278, 4, h),
            (279, 4, nbytes),
            (284, 3, 1),
            (339, 3, fmt),
        ]
        out += struct.pack("<H", len(tags))
        for tag, typ, v in tags:
            out += struct.pack("<HHI", tag, typ, 1) + struct.pack("<H2x" if typ == 3 else "<I", v)
        out += struct.pack("<I", nxt)
        out += vol[:, :, k].astype(vol.dtype.newbyteorder("<")).tobytes()
        out += b"\0" * (nbytes % 2)
    Path(path).write_bytes(bytes(out))


def _tiffs(folder: Path, names, shape=(4, 6, 3), dtype=np.uint16) -> None:
    for i, n in enumerate(names):
        z = shape[2] + (i % 2)
        raw_tiff(folder / n, np.zeros((shape[0], shape[1], z), dtype))


def make_dataset(root: Path) -> None:
    a = root / "ds1"
    a.mkdir()
    _tiffs(a, [tile("A", 0, y=i) + ".tif" for i in range(3)])
    _tiffs(a, [tile("B", 0, y=i) + ".tif" for i in range(3)], dtype=np.uint8)
    _tiffs(a, [tile("A", 1, y=0) + ".tif"])
    b = root / "ds2"
    b.mkdir()
    _tiffs(b, [tile("A", 0, x=i, t=2) + ".tif" for i in range(2)], dtype=np.float32)
    (root / "ds3").mkdir()
    p = root / "part"
    p.mkdir()
    base = tile("A", 0)
    _tiffs(p, [base + ".tif", base + "_part0002.tif", base + "_part0001.tif"])
    _tiffs(p, [tile("A", 0, t=1) + ".tif", tile("B", 0, t=1) + "_part0001.tif"])
    zr = root / "zarr"
    zr.mkdir()
    from petakit5d.testing import synth

    for i in range(2):
        synth.write_zarr_matlab(
            zr / (tile("A", 0, y=i) + ".zarr"), np.zeros((5, 4, 3 + i), np.uint16)
        )
    # setting files next to the images (the stage line only: see test_settings.py)
    s = root / "set"
    s.mkdir()
    stage = "X Stage Offset, Interval (um), # of Pixels for Excitation (0) :\t0\t{}\t101"
    for i, interval in enumerate(["0.5", "-0.5", "-1"]):
        n = tile("A", 0, y=i)
        _tiffs(s, [n + ".tif"])
        text = "Settings\n" + stage.format(interval) + "\nEnd\n\n"
        (s / (n + "_Settings.txt")).write_bytes(text.encode())
    _tiffs(s, [tile("A", 0, y=1) + "_part0001.tif"])


def dataset_out(r: fnm.DatasetFilenames):
    return [
        r.fnames,
        r.fd_inds + 1.0,
        r.gfnames,
        r.partialvols,
        r.data_sizes,
        r.flip_zstack,
        r.latest_modify_times,
        r.ftp_inds + 1.0,
        r.mask_fullpaths,
    ]


DATASET_OUTPUTS = [
    "fnames",
    "fdinds",
    "gfnames",
    "partialvols",
    "dataSizes",
    "flipZstack_mat",
    "latest_modify_times",
    "FTP_inds",
    "maskFullpaths",
]

ML_DATASET = (
    "d = in{1}; p = cellfun(@(x) [d x '/'], in{2}, 'unif', 0); "
    "dp = cellfun(@(x) [d x], in{6}, 'unif', 0); "
    "[o1, o2, o3, o4, o5, o6, o7, o8, o9] = XR_parseImageFilenames(p, in{3}, in{4}, in{5}, "
    "in{7}, dp, false, 1, in{8}); out = {o1, o2, o3, o4, o5, o6, o7, o8, o9};"
)


def py_dataset(d, sub, pats, parse, flip, decon_sub, decon, zarr):
    return parse_dataset_filenames(
        [d + s + "/" for s in sub],
        pats,
        parse,
        flip,
        decon,
        [d + s for s in decon_sub],
        False,
        1,
        zarr,
    )


def _dataset_case(
    cid,
    sub,
    pats,
    flip=False,
    decon_sub=None,
    decon=False,
    zarr=False,
    parse=False,
    error=False,
    make=None,
    marks=(),
):
    decon_sub = decon_sub if decon_sub is not None else [s + "_decon" for s in sub]
    return Case(
        cid,
        code=ML_DATASET,
        args=[InPath("root"), sub, pats, parse, flip, decon_sub, decon, zarr],
        expect_error=error,
        py_error=MatlabError,
        nargout=9,
        outputs=DATASET_OUTPUTS,
        python=py_dataset,
        py_out=dataset_out,
        inputs={"root": Tree(make or make_dataset, "root")},
        warnings="ids",
        marks=marks,
    )


def make_special(root: Path) -> None:
    # main names are expressions in groupPartialVolumeFiles ([name, '_part\d+$']): a name
    # with '+' or '(1)' doesn't match its own part files, which are then left out
    d = root / "sp"
    d.mkdir()
    for base in ("x+y_CamA_ch0", "z(1)_CamA_ch0", "w.v_CamA_ch0", "W_V_CAMA_ch0"):
        _tiffs(d, [base + ".tif", base + "_part0001.tif"])
    _tiffs(d, ["wXv_CamA_ch0_part0001.tif", "W_V_CAMA_ch0_PART0002.tif"])


# SettingFilesTest's images and setting files (the setting file is named by the grammar's
# fields, without the camera and channel)
SETTINGS_IMAGE = (
    "Scan_Iter_{:04d}_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_000x_000y_000z_"
    "0000t.tif"
)
SETTINGS_FILE = "Scan_Iter_{:04d}_000x_000y_000z_0000t_Settings.txt"


def write_stage_settings(fn: Path, interval: str) -> None:
    """SettingFilesTest.writeStageSettings: the header, the stage line and an empty line"""
    lines = [
        "***** ***** *****   General   ***** ***** *****",
        "Date :  1/1/2024 10:00:00 AM",
        "",
        f"X Stage Offset, Interval (um), # of Pixels for Excitation (0) :\t0\t{interval}\t101",
        "",
    ]
    fn.write_bytes(("\n".join(lines) + "\n").encode())


def make_flip_settings(root: Path) -> None:
    # two images; 'mix': a setting file for the first only, 'neg' and 'pos': for both
    for sub, intervals in (("mix", ["0.5"]), ("neg", ["0.5", "-0.5"]), ("pos", ["0.5", "0.25"])):
        d = root / sub
        d.mkdir()
        _tiffs(d, [SETTINGS_IMAGE.format(t) for t in range(2)], shape=(8, 6, 3))
        for t, interval in enumerate(intervals):
            write_stage_settings(d / SETTINGS_FILE.format(t), interval)


a3, b3 = make_groups_corpus()

CASES = [
    Case(
        "regexp_once_translation",
        code=MATLAB_REGEXP_ONCE % "regexp",
        args=[[p for p, _ in REGEXP_CORPUS], [s for _, s in REGEXP_CORPUS]],
        python=regexp_once,
    ),
    Case(
        "regexpi_once_translation",
        code=MATLAB_REGEXP_ONCE % "regexpi",
        args=[[p for p, _ in REGEXP_CORPUS], [s.upper() for _, s in REGEXP_CORPUS]],
        python=lambda p, s: regexp_once(p, s, True),
    ),
    Case(
        "channel_patterns_case_sensitive",
        code=MATLAB_CONTAINS,
        args=[NAMES, CHANNEL_PATTERNS, False],
        python=contains_matrix,
    ),
    Case(
        "channel_patterns_ignore_case",
        code=MATLAB_CONTAINS,
        args=[NAMES, CHANNEL_PATTERNS, True],
        python=contains_matrix,
    ),
    Case("grammar_cam", code=MATLAB_GRAMMAR, args=[NAMES[:5] + NAMES[17:19]], python=grammar),
    Case(
        "grammar_cam_odd_names",
        code=MATLAB_GRAMMAR,
        args=[[NAMES[i] for i in (7, 8, 9, 10, 11, 14, 17, 18)]],
        python=grammar,
    ),
    Case("grammar_no_cam", code=MATLAB_GRAMMAR, args=[[NAMES[5], NAMES[6]]], python=grammar),
    Case(
        "grammar_mixed", code=MATLAB_GRAMMAR, args=[[NAMES[0], NAMES[5], "plain"]], python=grammar
    ),
    Case("grammar_empty_list", code=MATLAB_GRAMMAR, args=[mcell()], py_args=[[]], python=grammar),
    # parseImageFilenames
    _listing_case("listing_tif_two_patterns", "d1", False, ["CamA_ch0", "CamB_ch0"]),
    _listing_case("listing_tif_first_pattern_wins", "d1", False, ["CamA", "ch0", "CamB"]),
    _listing_case("listing_tif_regexp_pattern", "d1", False, ["Cam[AB]_ch0", "ch1"]),
    _listing_case("listing_two_folders", ["d1", "d2", "empty"], False, ["ch0"]),
    _listing_case("listing_zarr", "d1", True, ["CamA", "CamB"]),
    _listing_case("listing_data_formats", "d1", False, ["CamA", "CamB"], [".nd2", ".czi"]),
    _listing_case("listing_empty_folder", "empty", False, ["CamA"]),
    _listing_case("listing_no_match", ["d1", "d2"], False, ["CamC"]),
    _listing_case("listing_invalid_pattern", "d1", False, ["Cam(A"]),
    # groupImageFilenamesByChannels
    _group_case("group_two_channels", a3 + b3, ["CamA", "CamB"]),
    _group_case("group_shuffled", [b3[2], a3[0], b3[0], a3[2], a3[1], b3[1]], ["CamA", "CamB"]),
    _group_case(
        "group_three_channels",
        [tile("A", c, y=i) for i in range(2) for c in (2, 0, 1)],
        ["ch0", "ch1", "ch2"],
    ),
    _group_case("group_given_channels", a3 + b3, ["x", "y"], [1, 1, 1, 2, 2, 2]),
    _group_case("group_given_channels_column", a3 + b3, ["x", "y"], [2, 2, 2, 1, 1, 1]),
    _group_case("group_tie_takes_first", ["a1_c0", "b1_c0", "x_c1", "y_c1"], ["c0", "c1"]),
    _group_case("group_ignore_case", ["s_CAMA_1", "s_camb_1"], ["CamA", "CamB"]),
    _group_case("group_unequal_counts", [a3[0], b3[0], a3[1]], ["CamA", "CamB"]),
    _group_case("group_unequal_counts_2", [b3[0], a3[0], b3[1]], ["CamA", "CamB"]),
    _group_case("group_unmatched_file", [a3[0], "other"], ["CamA", "CamB"], error=True),
    _group_case("group_channel_count", a3, ["CamA", "CamB"], error=True),
    _group_case("group_empty", EMPTY, EMPTY),
    # XR_parseImageFilenames
    _dataset_case("dataset_two_channels", ["ds1"], ["CamA_ch0", "CamB_ch0"]),
    _dataset_case("dataset_pattern_order", ["ds1"], ["CamB_ch0", "CamA_ch0"], flip=True),
    _dataset_case("dataset_setting_files", ["set"], ["CamA_ch0"], parse=True, flip=True),
    _dataset_case("dataset_setting_files_missing", ["ds1"], ["CamA_ch0"], parse=True),
    # images without a setting file keep flipZstack (1249929)
    _dataset_case(
        "dataset_setting_files_missing_flip", ["ds1"], ["CamA_ch0"], parse=True, flip=True
    ),
    _dataset_case("dataset_setting_files_no_file", ["ds1"], ["CamC_ch0"], parse=True),
    # SettingFilesTest/imageWithoutASettingFileKeepsFlipZstack: an image without a setting file
    # keeps flipZstack, the others are as their setting files say
    *(
        _dataset_case(
            f"dataset_setting_files_{sub}_flip",
            [sub],
            ["CamA"],
            parse=True,
            flip=True,
            make=make_flip_settings,
        )
        for sub in ("mix", "neg", "pos")
    ),
    _dataset_case("dataset_three_folders_decon", ["ds1", "ds2", "ds3"], ["CamA_ch0"], decon=True),
    _dataset_case("dataset_partial_volumes", ["part"], ["CamA_ch0", "CamB_ch0"], decon=True),
    _dataset_case("dataset_zarr", ["zarr"], ["CamA_ch0"], zarr=True, decon=True),
    _dataset_case("dataset_none_found", ["ds3"], ["CamA_ch0"]),
    _dataset_case("dataset_no_pattern_match", ["ds1", "ds2"], ["CamC_ch0"]),
    _dataset_case("dataset_names_as_expressions", ["sp"], ["CamA_ch0"], make=make_special),
    _dataset_case("dataset_names_as_expressions_ic", ["sp"], ["_ch0"], make=make_special),
    _dataset_case("dataset_regexp_pattern", ["ds1", "ds2"], ["Cam[AB]_ch0_.*003x"]),
    _dataset_case("dataset_folder_in_pattern", ["ds1", "ds2"], ["ds2/+Scan.*001x", "ds1/Scan"]),
]


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    # (groupPartialVolumeFiles matches the patterns against [dataPath, filesep, name]; MATLAB's
    # filesep on Windows, '\', makes the '/' of 'ds2/+Scan' miss there; the port's is '/' on
    # every system, F10, so it keeps what MATLAB keeps on Linux)
    oracle.check(case, tmp_path)


# ---------------------------------------------------------------------------------------------
# unit tests
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "text", "match"),
    [
        (r"a\bb", "a\bb", "a\bb"),
        (r"\<b", "a b", "b"),
        (r"ab$", "ab\n", None),
        (r"a.b", "a\nb", "a\nb"),
        (r"a\sb", "a\x1cb", None),
        (r"a\qb", "aqb", "aqb"),
        (r"a\x5fb", "a׻", "a׻"),
        (r"a(?i)_B", "a_b", "a_b"),
        (r"a)", "a)", "a)"),
        (r"*a", "*a", "*a"),
        (r"a**", "aa*", "aa*"),
        (r"a{,1}b", "a{,1}b", "a{,1}b"),
        (r"(?<n>a)\k<n>", "aa", "aa"),
        (r"[a&&b]", "&", "&"),
        (r"[]a]", "a]", None),
        (r"[^]", "x", "x"),
        (r"[x[a]]", "[", "["),
        (r"(?<n>a", "(?<n>a", "<n>a"),
        (r"a(?i)b|C", "xc", None),
    ],
)
def test_matlab_regex_rules(pattern, text, match):
    m = matlab_regex(pattern).search(text)
    assert (m.group() if m else None) == match


@pytest.mark.parametrize(
    ("pattern", "identifier"),
    [
        ("a(", "MATLAB:REGEXP:ErrorUnmatchedParen"),
        ("a[b", "MATLAB:REGEXP:ErrorUnmatchedBracket"),
        ("a{2", "MATLAB:REGEXP:ErrorUnmatchedCurly"),
    ]
    + [(p, "petakit5d:pipeline:unsupportedRegexp") for p in UNSUPPORTED],
)
def test_matlab_regex_errors(pattern, identifier):
    with pytest.raises(MatlabError) as e:
        matlab_regex(pattern, strict=True)
    assert e.value.identifier == identifier


@pytest.mark.parametrize(
    ("pattern", "text", "match"),
    [("a(", "a(", "a("), ("a[b", "a[b", "a[b"), ("a{2", "a{2", "a{2"), ("((a)", "(a", "(a")],
)
def test_regexp_reads_unmatched_brackets_as_text(pattern, text, match):
    assert matlab_regex(pattern).search(text).group() == match


def test_named_tokens_are_python_groups():
    rx = matlab_regex(fnm.FILENAME_EXPRESSION_CAM, True)
    m = rx.search(tile("B", 1, x=-2, it="0007", sub="_0001", laser=560, t=12, prefix="p_"))
    assert m.group("prefix") == "p_"
    assert m.group("Iter") == "0007_0001"
    assert (m.group("Cam"), m.group("ch"), m.group("laser")) == ("B", "1", "560")
    assert (m.group("x"), m.group("y"), m.group("t")) == ("-02", "000", "0012")


def test_channel_pattern_literal_or_regexp():
    names = ["a.zarr_x", "aXzarr", "a(b"]
    assert matches_channel_pattern(names, ".zarr") == [True, True, False]
    assert matches_channel_pattern(["CAMA"], "cama", True) == [True]
    assert matches_channel_pattern(["CAMA"], "cama") == [False]
    # not a valid expression: matched as text (channel_regexp_pattern)
    assert matches_channel_pattern(names, "a(b") == [False, False, True]


def test_parse_image_filenames_lists_in_dir_order(tmp_path):
    make_listing(tmp_path)
    r = parse_image_filenames(str(tmp_path / "d1"), False, ["CamB_ch0", "CamA"])
    assert r.fnames == sorted(r.fnames, key=fnm.matlab_sort_key)
    assert ".hidden_CamA_ch0.tif" in r.fnames
    assert "x_CamA_ch0.tiff" not in r.fnames
    assert r.ch_inds[r.fnames.index(tile("B", 0) + ".tif")] == 0
    assert r.ch_inds[r.fnames.index(tile("A", 1) + ".tif")] == 1
    assert all(f.startswith(str(tmp_path / "d1") + "/") for f in r.filepaths)
    fn, fs, fd, fp, ch = r
    assert fn is r.fnames and fd is r.fd_inds


def test_parse_image_filenames_warns_when_empty(tmp_path):
    with pytest.warns(UserWarning) as rec:
        r = parse_image_filenames([str(tmp_path)], True, ["CamA"])
    assert r.fnames == [] and r.fd_inds.size == 0
    assert len(rec) == 2 and "Zarr" in str(rec[0].message)


def test_group_rows_follow_names():
    a, b = make_groups_corpus()
    g = group_image_filenames_by_channels([b[1], a[0], b[0], a[1]], ["CamA", "CamB"])
    assert g.tolist() == [[3, 0], [1, 2]]
    g = group_image_filenames_by_channels(a + b[:1], ["CamA", "CamB"])
    assert g.tolist() == [[0, 3], [1, -1], [2, -1]]  # -1: no file of the channel left


def test_grammar_selects_expression():
    f = parse_filename_fields([NAMES[0], NAMES[5], "plain_CamA_ch0_x", NAMES[18]])
    assert "Cam" in f[0] and "Cam" not in f[1]
    assert f[2] is None
    assert f[3]["prefix"] == "a"  # the first match only


def _age(paths, minutes):
    t = time.time() - minutes * 60
    for p in paths:
        os.utime(p, (t, t))


def test_dataset_streaming_leaves_recent_files(tmp_path):
    # (MATLAB: AutomaticProcessingTest/streamingLeavesOutRecentFilesWithTheirSizes)
    names = [tile("A", 0, y=i) + ".tif" for i in range(3)]
    _tiffs(tmp_path, names[:1], shape=(16, 16, 16))
    _tiffs(tmp_path, names[1:2], shape=(16, 16, 20))
    _tiffs(tmp_path, names[2:], shape=(16, 16, 24))
    args = ([str(tmp_path) + "/"], ["CamA_ch0"], False, False, False, [])
    full = parse_dataset_filenames(*args, False, 1, False)
    assert full.latest_modify_times.tolist() == [0.0]

    r = parse_dataset_filenames(*args, True, 1, False)
    assert r.fnames == [] and r.gfnames == [] and r.data_sizes.size == 0
    assert r.partialvols.size == 0

    _age([tmp_path / names[2]], 5)
    r = parse_dataset_filenames(*args, True, 1, False)
    assert r.fnames == [names[2]] and r.gfnames == [[names[2]]]
    assert r.data_sizes.tolist() == [full.data_sizes[2]]
    assert r.latest_modify_times[0] < 0.5  # the newest file's age

    # all old: nothing is left out
    _age([tmp_path / n for n in names], 10)
    r = parse_dataset_filenames(*args, True, 1, False)
    assert r.fnames == names


def _streaming(path, *, patterns=("CamA",), zarr=False, minutes=1, **kw):
    args = ([str(path) + "/"], list(patterns), False, False, False, [], True, minutes, zarr)
    return parse_dataset_filenames(*args, **kw)


def test_a_file_still_written_waits_though_stat_shows_it_old(tmp_path, stat_shows):
    """(parity row PL2) another machine writes a file, and this one's stat still gives its
    earlier time and size: the file is left for a later look, and then has its real size"""
    names = [tile("A", 0, y=i) + ".tif" for i in range(3)]
    _tiffs(tmp_path, names, shape=(4, 6, 3))
    _age([tmp_path / n for n in names], 10)
    small = os.path.getsize(tmp_path / names[1])
    with open(tmp_path / names[1], "ab") as f:
        f.write(bytes(5000))
    stat_shows(tmp_path / names[1], time.time() - 600, small)
    r = _streaming(tmp_path)
    assert r.fnames == [names[0], names[2]]
    assert r.left_out.tolist() == [True] and r.latest_modify_times[0] < 0.5
    # finished (stat still gives the earlier size)
    _age([tmp_path / names[1]], 2)
    r = _streaming(tmp_path)
    assert r.fnames == names and r.left_out.tolist() == [False]
    assert r.data_sizes.tolist() == [float(small + 5000)] * 3


def test_a_part_still_written_leaves_its_volume_though_stat_shows_it_old(tmp_path, stat_shows):
    base = [tile("A", 0, y=i) for i in range(2)]
    names = [b + p + ".tif" for b in base for p in ("", "_part0001")]
    _tiffs(tmp_path, names)
    _age([tmp_path / n for n in names[:3]], 10)
    stat_shows(tmp_path / names[3], time.time() - 600)
    r = _streaming(tmp_path)
    assert r.gfnames == [names[:2]] and r.left_out.tolist() == [True]


def test_a_zarr_folder_just_changed_waits_though_stat_shows_it_old(tmp_path, stat_shows):
    """a zarr folder's time is that of the last change of its own entries"""
    from petakit5d.testing import synth

    names = [tile("A", 0, y=i) + ".zarr" for i in range(2)]
    for n in names:
        synth.write_zarr(tmp_path / n, np.zeros((4, 6, 3), np.uint16), (4, 6, 3))
    _age([tmp_path / names[0]], 10)
    stat_shows(tmp_path / names[1], time.time() - 600)
    r = _streaming(tmp_path, zarr=True)
    assert r.fnames == names[:1] and r.left_out.tolist() == [True]
    _age([tmp_path / names[1]], 2)
    r = _streaming(tmp_path, zarr=True)
    assert r.fnames == names and r.data_sizes.tolist() == [4 * 6 * 3 * 2.0] * 2


def test_files_that_become_the_choice_are_opened_too(tmp_path, stat_shows, opened):
    """volumes in 3 parts (limit 3 minutes): the real age of one changes the choice to MATLAB's
    with that age, which takes another volume; each file taken is opened, once"""
    base = [tile("A", 0, y=i) for i in range(3)]
    names = [[b + p + ".tif" for p in ("", "_part0001", "_part0002")] for b in base]
    for g, age in zip(names, (0, 2.5, 2.8), strict=True):
        _tiffs(tmp_path, g)
        _age([tmp_path / n for n in g], age)
    for n in names[0]:
        stat_shows(tmp_path / n, time.time() - 600)
    r = _streaming(tmp_path)
    assert r.gfnames == [names[1], names[2]]
    assert sorted(opened) == sorted(x for g in names for x in g)


def _ages_taken(path, ages, **kw):
    """the ages (min) of the files a look takes, of files of these ages, and its left_out"""
    names = {tile("A", 0, y=i) + ".tif": a for i, a in enumerate(ages)}
    for n, a in names.items():
        _tiffs(path, [n])
        _age([path / n], a)
    r = _streaming(path, **kw)
    return [names[n] for n in r.fnames], r.left_out.tolist()


THREE = ("CamA_ch0", "CamA_ch1", "CamB_ch0")


@pytest.mark.parametrize(
    ("ages", "patterns", "minutes", "taken"),
    [
        # one channel, a file every 40 s: the third newest is older than the limit, and MATLAB,
        # and the port before, took all five
        ([0, 0.67, 1.33, 2, 2.67], THREE, 1, [1.33, 2, 2.67]),
        ([0, 0.67, 1.33, 2, 2.67], THREE[:1], 1, [1.33, 2, 2.67]),
        ([0.3, 30, 30], THREE, 1, [30, 30]),
        ([0.3], THREE, 1, []),
        ([1.2], THREE, 1, [1.2]),
        # no limit: every file, as before
        ([0, 0.67, 1.33], THREE, 0, [0, 0.67, 1.33]),
        ([0], THREE[:1], 0, [0]),
    ],
)
def test_no_file_younger_than_the_limit_is_taken(tmp_path, ages, patterns, minutes, taken):
    """(parity row PL2)"""
    got = _ages_taken(tmp_path, ages, patterns=patterns, minutes=minutes)
    assert got == (taken, [taken != ages])


def test_a_file_dated_ahead_of_the_clock_is_not_waited_for_until_then(tmp_path, monkeypatch):
    """(parity row PL2) it counts from the first look that saw its time; a write starts anew"""
    name = tile("A", 0) + ".tif"
    _tiffs(tmp_path, [name])
    _age([tmp_path / name], -600)
    now, looks = [time.time()], Looks()
    monkeypatch.setattr(time, "time", lambda: now[0])

    def look(after):
        now[0] += after
        return _streaming(tmp_path, looks=looks).fnames

    assert [look(0), look(30)] == [[], []]
    os.utime(tmp_path / name, (now[0] + 9000,) * 2)
    assert [look(31), look(50), look(11), look(40000)] == [[], [], [name], [name]]


class _Held:
    """looks at a folder each 30 s on a clock of their own; the warnings by the minute they came"""

    def __init__(self, folder, monkeypatch, **kw):
        self.folder, self.kw = folder, kw
        self.now, self.looks, self.said = [time.time()], Looks(), []
        self.start = self.now[0]
        monkeypatch.setattr(time, "time", lambda: self.now[0])

    def until(self, minutes, before=None, step=0.5):
        got = []
        while (self.now[0] - self.start) / 60 < minutes:
            if before is not None:
                before()
            self.looks.begin()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                got.append(_streaming(self.folder, looks=self.looks, **self.kw).fnames)
            when = round((self.now[0] - self.start) / 60, 3)
            self.said += [(when, str(x.message)) for x in w if "held back" in str(x.message)]
            self.now[0] += 60 * step
        return got


@pytest.mark.parametrize(
    ("minutes", "after"), [(0.5, 10), (1, 10), (3, 30)], ids=["half", "one", "three"]
)
@pytest.mark.parametrize("what", ["size", "time", "change time"])
def test_a_file_held_back_for_long_is_named_once(tmp_path, monkeypatch, what, minutes, after):
    """(parity row PL2) something changes a file more often than every min_modify_time minutes:
    it is not taken, and the run waited for it without a word"""
    from petakit5d.jobs import files as jfiles

    names = [tile("A", 0, y=i) + ".tif" for i in range(2)]
    _tiffs(tmp_path, names)
    _age([tmp_path / names[0]], 60)
    fn, ctime = tmp_path / names[1], [0]
    held = _Held(tmp_path, monkeypatch, minutes=minutes)
    if what != "time":
        monkeypatch.setattr(jfiles, "change_time_ns", lambda p, follow=True: ctime[0])

    def change():
        ctime[0] += 1
        if what == "size":
            # (larger and smaller: one that only grows is being written, see below)
            fn.write_bytes(b"x" * (100 + ctime[0] % 2))
        # (a time that stays is one of before the run: its copy sets it back)
        when = held.now[0] if what == "time" else held.start - 86400
        os.utime(fn, (when, when))

    held.until(0.2)  # (the first look: a file that comes later)
    got = held.until(4 * after, change)
    assert all(x == names[:1] for x in got), "no file is taken earlier"
    assert len(held.said) == 1, held.said
    when, text = held.said[0]
    assert after <= when <= after + 1 and names[1] in text and names[0] not in text
    parts = {"size": "its size", "time": "its time", "change time": "its change time"}
    assert [p for p in parts.values() if p in text] == [parts[what]], text
    # left alone, it is taken as before
    got = held.until(4 * after + minutes + 1)
    assert got[-1] == names and len(held.said) == 1


@pytest.mark.parametrize("zarr", [False, True], ids=["tiff", "zarr"])
def test_a_file_that_still_grows_is_not_named(tmp_path, monkeypatch, zarr):
    """(parity row PL2) a large stack that is written for 40 minutes was named after 10 as if
    something were wrong; once it doesn't grow and something still changes it, it is"""
    name = tile("A", 0) + (".zarr" if zarr else ".tif")
    fn, n = tmp_path / name, [0]
    fn.mkdir() if zarr else None
    held = _Held(tmp_path, monkeypatch, zarr=zarr)

    def grow():
        n[0] += 1
        if zarr:
            (fn / f"{n[0]}.0.0").write_bytes(b"x")
        else:
            with open(fn, "ab") as f:
                f.write(b"x")
        os.utime(fn, (held.now[0],) * 2)

    held.until(40, grow)
    assert held.said == []
    got = held.until(80, lambda: os.utime(fn, (held.now[0],) * 2))
    assert len(held.said) == 1 and name in held.said[0][1] and not any(got)
    assert 49.5 <= held.said[0][0] <= 51


@pytest.mark.parametrize(("minutes", "after"), [(1, 100), (3, 300)])
@pytest.mark.parametrize("zarr", [False, True], ids=["tiff", "zarr"])
def test_a_file_that_grows_for_ever_is_named_once(tmp_path, monkeypatch, zarr, minutes, after):
    """(parity row PL2) something appends to it: the run waited for it without a word"""
    name = tile("A", 0) + (".zarr" if zarr else ".tif")
    fn, n = tmp_path / name, [0]
    fn.mkdir() if zarr else None
    held = _Held(tmp_path, monkeypatch, zarr=zarr, minutes=minutes)

    def grow():
        n[0] += 1
        if zarr:
            (fn / f"{n[0]}.0.0").write_bytes(b"x")
        else:
            with open(fn, "ab") as f:
                f.write(b"x")
        os.utime(fn, (held.now[0],) * 2)

    held.until(after - 1, grow)
    assert held.said == []
    got = held.until(2 * after, grow)
    assert len(held.said) == 1 and name in held.said[0][1] and not any(got)
    assert after <= held.said[0][0] <= after + 1


def test_a_large_stack_seen_at_two_far_looks_is_not_named(tmp_path, monkeypatch):
    """it grew once between two looks two hours apart: its write may have just ended"""
    name = tile("A", 0) + ".tif"
    held = _Held(tmp_path, monkeypatch)
    for size in (10, 20):
        (tmp_path / name).write_bytes(b"x" * size)
        os.utime(tmp_path / name, (held.now[0],) * 2)
        held.until((held.now[0] - held.start) / 60 + 0.1)
        held.now[0] += 7200
    assert held.said == []


UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"


def _left_out(folder, call):
    """the names a listing gives, and the texts of the warnings of files left out"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        names = call(folder)
    ident = "petakit5d:pipeline:temporaryFilesLeftOut"
    return names, [str(x.message) for x in w if getattr(x.message, "identifier", "") == ident]


LISTINGS = {
    "pipeline": lambda f: (
        parse_dataset_filenames([str(f) + "/"], ["CamA"], False, False, False, [], False, 1).fnames
    ),
    "tools": lambda f: parse_image_filenames([str(f)], False, ["CamA"]).fnames,
    "formats": lambda f: parse_image_filenames([str(f)], False, ["CamA"], [".tif", ".nd2"]).fnames,
}


@pytest.mark.parametrize("listing", sorted(LISTINGS))
def test_a_killed_calls_temporary_tiff_is_left_out(tmp_path, listing):
    """(parity row PL11) it was one more file for the next step on the folder"""
    name = tile("A", 0)
    _tiffs(tmp_path, [f"{name}_{UUID}.tif", name + ".tif", tile("A", 1) + ".tif"])
    _age([tmp_path / f"{name}_{UUID}.tif"], 5)
    names, said = _left_out(tmp_path, LISTINGS[listing])
    assert names == [name + ".tif", tile("A", 1) + ".tif"]
    assert len(said) == 1 and f"{name}_{UUID}.tif" in said[0]
    assert (tmp_path / f"{name}_{UUID}.tif").exists()


@pytest.mark.parametrize("listing", sorted(LISTINGS))
@pytest.mark.parametrize(
    "case",
    ["no result", "newer", "upper case", "version 1", "variant", "no dash", "no underscore",
     "short", "more after it", "only a uuid", "another name", "a folder", "result is a zarr"],
)  # fmt: skip
def test_no_other_file_is_left_out(tmp_path, case, listing):
    """only the exact temporary name, beside a result that was not written before it"""
    name, uuid = tile("A", 0), UUID
    uuid = {
        "upper case": UUID.upper(), "version 1": UUID.replace("-469f", "-169f"),
        "variant": UUID.replace("-a165", "-c165"), "no dash": UUID.replace("-", ""),
        "short": UUID[:4], "more after it": UUID + "_2",
    }.get(case, uuid)  # fmt: skip
    odd = f"{name}{'' if case == 'no underscore' else '_'}{uuid}.tif"
    if case == "only a uuid":
        odd, name = f"CamA_{uuid}.tif", "CamA_"
    result = {"another name": name + "x.tif", "result is a zarr": name + ".zarr"}.get(
        case, name + ".tif"
    )
    if case == "a folder":
        if listing == "pipeline":
            pytest.skip("the size of a folder named .tif can't be read")
        (tmp_path / odd).mkdir()
        _tiffs(tmp_path, [result])
    elif case == "result is a zarr":
        (tmp_path / result).mkdir()
        _tiffs(tmp_path, [odd])
    else:
        _tiffs(tmp_path, [odd] if case == "no result" else [odd, result])
    _age([tmp_path / odd], 0 if case == "newer" else 5)
    if case == "newer":
        _age([tmp_path / result], 5)
    names, said = _left_out(tmp_path, LISTINGS[listing])
    assert odd in names and not said


def test_a_streaming_run_names_a_temporary_tiff_once(tmp_path):
    name = tile("A", 0)
    _tiffs(tmp_path, [f"{name}_{UUID}.tif", name + ".tif"])
    _age([tmp_path / f"{name}_{UUID}.tif"], 9)
    _age([tmp_path / (name + ".tif")], 5)
    looks, said = Looks(), []
    for _ in range(3):
        names, s = _left_out(tmp_path, lambda f: _streaming(f, looks=looks).fnames)
        assert names == [name + ".tif"]
        said += s
    assert len(said) == 1


def test_files_that_are_written_or_only_young_are_not_named(tmp_path, monkeypatch):
    """a file written for 8 minutes, files that come one after the other, one that changed twice in
    a run whose looks are far apart, and one dated ahead"""
    held = _Held(tmp_path, monkeypatch)
    n, big = [0], tmp_path / (tile("A", 0, x=9) + ".tif")

    def work():
        t = (held.now[0] - held.start) / 60
        _tiffs(tmp_path, [tile("A", 0, y=n[0]) + ".tif"])
        os.utime(tmp_path / (tile("A", 0, y=n[0]) + ".tif"), (held.now[0],) * 2)
        n[0] += 1
        if t <= 8:
            _tiffs(tmp_path, [big.name])
            os.utime(big, (held.now[0],) * 2)

    held.until(30, work)
    assert held.said == []
    os.utime(big, (held.now[0] + 9000,) * 2)
    held.looks = Looks()
    held.until(60)
    os.utime(big, (held.now[0],) * 2)
    held.looks = Looks()
    held.until(60.1)
    held.now[0] += 3600
    os.utime(big, (held.now[0],) * 2)
    held.until(180)
    assert held.said == []


def test_the_part_that_holds_a_volume_back_is_named(tmp_path, monkeypatch):
    names = [tile("A", 0) + p + ".tif" for p in ("", "_part0001", "_part0002")]
    _tiffs(tmp_path, names)
    held = _Held(tmp_path, monkeypatch)
    held.until(45, lambda: os.utime(tmp_path / names[1], (held.now[0],) * 2))
    assert len(held.said) == 1
    assert names[1] in held.said[0][1] and names[0] not in held.said[0][1]


def test_files_held_back_together_are_named_in_one_warning(tmp_path, monkeypatch):
    """a tool that keeps touching a whole folder: one warning, not one a file"""
    names = [tile("A", 0, y=i) + ".tif" for i in range(40)]
    _tiffs(tmp_path, names)
    held = _Held(tmp_path, monkeypatch)
    held.until(45, lambda: [os.utime(tmp_path / n, (held.now[0],) * 2) for n in names])
    assert len(held.said) == 1, held.said
    text = held.said[0][1]
    assert "(40 files) have been held back" in text and "and 20 more" in text


@pytest.mark.parametrize("content", [b"", b"II*\0\0\0\0\0"], ids=["empty", "no_directory"])
def test_a_file_just_begun_does_not_end_a_streaming_run(tmp_path, content):
    """the last file in name order, whose size is read for the memory requests, has no readable
    header yet: it is left for later (without streaming an error, as MATLAB's)"""
    names = [tile("A", 0, y=i) + ".tif" for i in range(3)]
    _tiffs(tmp_path, names[:2])
    _age([tmp_path / n for n in names[:2]], 10)
    (tmp_path / names[2]).write_bytes(content)
    r = _streaming(tmp_path)
    assert r.fnames == names[:2] and r.left_out.tolist() == [True]
    # the first one in name order: the others' bytes a voxel are the last one's
    (tmp_path / "first").mkdir()
    _tiffs(tmp_path / "first", names[1:2], shape=(4, 6, 3))
    _age([tmp_path / "first" / names[1]], 10)
    (tmp_path / "first" / names[0]).write_bytes(content)
    r = _streaming(tmp_path / "first")
    assert r.fnames == names[1:2] and r.data_sizes.tolist() == [4 * 6 * 3 * 2.0]
    (tmp_path / "one").mkdir()
    (tmp_path / "one" / names[0]).write_bytes(content)
    assert _streaming(tmp_path / "one").left_out.tolist() == [True]
    with pytest.raises((ValueError, RuntimeError)):
        parse_dataset_filenames([str(tmp_path) + "/"], ["CamA"], False, False, False, [], False, 1)


def test_old_files_are_opened_once_in_a_run(tmp_path, opened):
    names = [tile("A", 0, y=i) + ".tif" for i in range(20)]
    _tiffs(tmp_path, names)
    _age([tmp_path / n for n in names], 10)
    looks = Looks()
    for _ in range(3):
        assert _streaming(tmp_path, looks=looks).fnames == names
    assert sorted(opened) == sorted(names)
    # a new file: only it, and not before its time by stat
    new = tile("A", 0, y=20) + ".tif"
    _tiffs(tmp_path, [new])
    assert _streaming(tmp_path, looks=looks).fnames == names and len(opened) == 20
    _age([tmp_path / new], 2)
    for _ in range(2):
        assert _streaming(tmp_path, looks=looks).fnames == [*names, new]
    assert opened[20:] == [new]


def test_files_are_not_opened_without_streaming(tmp_path, opened):
    _tiffs(tmp_path, [tile("A", 0) + ".tif"])
    parse_dataset_filenames([str(tmp_path) + "/"], ["CamA"], False, False, False, [], False, 1)
    assert opened == []


def test_dataset_sizes_use_largest_of_first_and_last(tmp_path):
    names = [tile("A", 0, y=i) + ".tif" for i in range(3)]
    _tiffs(tmp_path, names, shape=(4, 6, 3))  # depths 3, 4, 3
    r = parse_dataset_filenames([str(tmp_path) + "/"], ["CamA"], False, False, False, [], False, 1)
    # MATLAB reads the image size of the first and the last file only, and gives every file
    # the largest of those and of the other files' sizes on disk
    expect = max(4 * 6 * 3 * 2.0, float(os.path.getsize(tmp_path / names[1])))
    assert r.data_sizes.tolist() == [expect] * 3
    assert r.ftp_inds.tolist() == [0] and r.mask_fullpaths == [None]


def test_dataset_partial_volume_groups(tmp_path):
    base = tile("A", 0)
    _tiffs(tmp_path, [base + ".tif", base + "_part0002.tif", base + "_part0001.tif"])
    r = parse_dataset_filenames(
        [str(tmp_path) + "/"], ["CamA"], False, True, True, [str(tmp_path)], False, 1
    )
    assert r.gfnames == [[base + ".tif", base + "_part0001.tif", base + "_part0002.tif"]]
    assert r.partialvols.tolist() == [True]
    assert r.flip_zstack.tolist() == [True]
    assert r.mask_fullpaths == [f"{tmp_path}/Masks/{base}_eroded.zarr"]


def test_image_without_a_setting_file_keeps_flip_zstack(tmp_path):
    """SettingFilesTest/imageWithoutASettingFileKeepsFlipZstack: each image starts at
    flip_zstack and its setting file decides; an image without one keeps flip_zstack (it became
    not flipped: NaN < 0), with a warning that names it"""
    make_flip_settings(tmp_path)  # (two time points)

    def flips(sub):
        r = parse_dataset_filenames(
            [str(tmp_path / sub) + "/"], ["CamA"], True, True, False, [], False, 1
        )
        assert r.fnames == [SETTINGS_IMAGE.format(t) for t in range(2)]
        return r.flip_zstack.tolist()

    with pytest.warns(
        UserWarning, match=re.escape(SETTINGS_IMAGE.format(1) + ": flipped, as flip_zstack says.")
    ):
        assert flips("mix") == [False, True]
    # with all setting files: as they say
    assert flips("neg") == [False, True]
    assert flips("pos") == [False, False]


GROUP_IMAGE = (
    "Scan_Iter_{:04d}_Cam{}_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_000x_{:03d}y_"
    "000z_0000t"
)


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize(
    ("steps", "want", "by"),
    [
        # (stage intervals; None: no setting file. want: None: flip_zstack)
        (["-0.3", None, "-0.3"], [True, True, True], "others"),
        (["0.3", None, "0.3"], [False, False, False], "others"),
        ([None, "-0.3", None], [True, True, True], "others"),
        (["-0.3", None, "0.3"], [True, None, False], "flip_zstack"),
        ([None, None, None], [None, None, None], "flip_zstack"),
    ],
    ids=["flipped", "not", "one_of_three", "they_differ", "none_there"],
)
def test_a_tile_without_a_setting_file_goes_as_the_others_of_its_volume(
    tmp_path, steps, want, by, flip
):
    """(parity row PL8) the tiles of another time point, of another channel and of another folder
    don't count; one warning names the files"""
    want = [flip if x is None else x for x in want]
    folders = [tmp_path / x for x in ("a", "b")]
    files = {}
    for d in folders:
        d.mkdir()
        for it, cam in ((0, "A"), (0, "B"), (1, "A")):
            here = d is folders[0] and (it, cam) == (0, "A")
            for y, step in enumerate(steps):
                name = GROUP_IMAGE.format(it, cam, y)
                _tiffs(d, [name + ".tif"], shape=(8, 6, 3))
                # (the others all have files, of the other direction; a channel that is all flipped
                # counts where a time point has none)
                away = "0.3" if want[1] or steps == [None] * 3 else "-0.3"
                step = step if here else away
                if step is not None:
                    write_stage_settings(d / (name + "_Settings.txt"), step)
                files[d.name, name + ".tif"] = want[y] if here else step.startswith("-")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        paths = [str(d) + "/" for d in folders]
        r = parse_dataset_filenames(paths, ["Cam"], True, flip, False, [], False, 1)
    got = {
        (folders[d].name, f): bool(x)
        for d, f, x in zip(r.fd_inds, r.fnames, r.flip_zstack, strict=True)
    }
    assert got == files
    said = [str(x.message) for x in w]
    missing = [GROUP_IMAGE.format(0, "A", y) + ".tif" for y, s in enumerate(steps) if s is None]
    assert len(said) == 1, said
    assert f"{folders[0]}/" in said[0] and f"{folders[1]}/" not in said[0]
    assert all(f in said[0] for f in missing) and said[0].count(".tif") == len(missing)
    assert ("the other tiles" in said[0], "flip_zstack" in said[0]) == (
        by == "others", by == "flip_zstack")  # fmt: skip


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize(
    ("steps", "want"),
    [
        # (one tile a time point; None: no setting file. want: without and with flip_zstack)
        (["-0.3", None, "-0.3", None], [(1, 1, 1, 1), (1, 1, 1, 1)]),
        (["0.3", None, "0.3", None], [(0, 0, 0, 0), (0, 1, 0, 1)]),
        (["-0.3", None, "0.3", None], [(1, 0, 0, 0), (1, 1, 0, 1)]),
    ],
    ids=["back", "forward", "both"],
)
def test_a_time_point_without_setting_files_goes_as_a_series_scanned_backwards(
    tmp_path, steps, want, flip
):
    """(parity row PL8) MATLAB's streaming rule (new files go as the last one) gave this series its
    direction; the other channel, scanned forward, doesn't count"""
    for cam in "AB":
        for it, step in enumerate(steps):
            name = GROUP_IMAGE.format(it, cam, 0)
            _tiffs(tmp_path, [name + ".tif"], shape=(8, 6, 3))
            step = step if cam == "A" else "0.3"
            if step is not None:
                write_stage_settings(tmp_path / (name + "_Settings.txt"), step)
    with pytest.warns(UserWarning, match="No setting file found") as w:
        r = parse_dataset_filenames(
            [str(tmp_path) + "/"], ["CamA"], True, flip, False, [], False, 1
        )
    assert r.flip_zstack.tolist() == [bool(x) for x in want[flip]]
    by_series = steps[0] == steps[2] == "-0.3" and not flip
    assert len(w) == 1 and ("the other files of the channel" in str(w[0].message)) == by_series


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_a_link_to_itself_does_not_hide_the_other_names(tmp_path):
    """is_dir() raises for it; the listing ended there"""
    from petakit5d.pipeline.filenames import names_there

    def loop(name):
        (tmp_path / name).symlink_to(tmp_path / name)

    loop("loop0.tif")
    names = [f"a{i}.tif" for i in range(4)] + [f"z{i}.zarr" for i in range(4)]
    for n in names:
        (tmp_path / n).touch()
    (tmp_path / "old.tif").mkdir()
    loop("loop1.tif")  # (one at each end of the listing, in the order of making or against it)
    there = names_there(str(tmp_path))
    assert there[".zarr"] == names[4:] and there["folders"] == ["old.tif"]
    assert there[".tif"] == [*names[:4], "loop0.tif", "loop1.tif"]


HALF_SETTINGS = "x\nX Stage Offset, Interval (um), # of Pixels for Excitation (0) :\t0\t-0."


@pytest.mark.parametrize("text", ["", HALF_SETTINGS], ids=["empty", "half"])
def test_an_image_waits_while_its_setting_file_is_written(tmp_path, text, recwarn):
    """(streaming, parity row PL8) one that can't be parsed and was just changed: its image is left
    for later, as one that is still being written, with no guess (the other image has the opposite
    direction) and no warning; an older one, and any without streaming, is MATLAB's error"""
    names = [GROUP_IMAGE.format(0, "A", y) + ".tif" for y in range(2)]
    _tiffs(tmp_path, names)
    _age([tmp_path / n for n in names], 10)
    sets = [tmp_path / n.replace(".tif", "_Settings.txt") for n in names]
    write_stage_settings(sets[1], "-0.3")
    sets[0].write_text(text)

    def look(streaming=True, **kw):
        paths = [str(tmp_path) + "/"]
        return parse_dataset_filenames(paths, ["CamA"], True, False, False, [], streaming, 1, **kw)

    r = look()
    assert r.fnames == names[1:] and r.flip_zstack.tolist() == [True] and r.left_out.tolist() == [1]
    assert r.ftp_inds.tolist() == [0] and r.gfnames == [names[1:]]
    assert len(r.fd_inds) == len(r.partialvols) == len(r.data_sizes) == 1
    # (its direction is known from an earlier look: it doesn't wait)
    r = look(known={f"{tmp_path}/{names[0]}": 0.3})  # (by the name that the look gives it)
    assert r.fnames == names and r.flip_zstack.tolist() == [False, True]
    assert not r.left_out.any()
    # both images: none is there yet
    write_stage_settings(sets[1], "")
    r = look()
    assert r.fnames == [] and r.flip_zstack.size == 0 and r.left_out.tolist() == [1]
    assert r.ftp_inds.tolist() == [-1]
    write_stage_settings(sets[1], "-0.3")
    with pytest.raises(MatlabError, match="Index exceeds") as e:
        look(streaming=False)
    assert e.value.identifier == "MATLAB:badsubscript"
    _age([sets[0]], 3)
    with pytest.raises(MatlabError, match="Index exceeds"):
        look()
    write_stage_settings(sets[0], "0.3")
    r = look()
    assert r.fnames == names and r.flip_zstack.tolist() == [False, True]
    assert not r.left_out.any() and [str(w.message) for w in recwarn.list] == []


@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "complete"])
@pytest.mark.parametrize("why", ["broken", "gone", "gone as it is read"])
def test_a_known_stage_interval_holds_when_its_setting_file_cant_be_read(
    tmp_path, monkeypatch, recwarn, streaming, why
):
    """(parity row PL8) however old the file is, without a wait or a word, also where the file goes
    between the listing and the reading; one that can be read and says something else counts"""
    from petakit5d.pipeline import settings

    names = [GROUP_IMAGE.format(0, "A", y) + ".tif" for y in range(2)]
    _tiffs(tmp_path, names)
    _age([tmp_path / n for n in names], 10)
    sets = [tmp_path / n.replace(".tif", "_Settings.txt") for n in names]
    write_stage_settings(sets[0], "0.3")
    sets[1].write_text(HALF_SETTINGS)
    _age(sets, 10)

    def look(**kw):
        paths = [str(tmp_path) + "/"]
        return parse_dataset_filenames(paths, ["CamA"], True, False, False, [], streaming, 1, **kw)

    with pytest.raises(MatlabError, match="Index exceeds"):
        look(known={})
    if why != "broken":
        # (after the look that found it, or after the next one, right before it is opened)
        name = "_parse_setting_files" if why == "gone" else "_parse_single_setting_file"
        parse = getattr(settings, name)

        def gone(*a):
            sets[1].unlink(missing_ok=True)
            return parse(*a)

        monkeypatch.setattr(settings, name, gone)
    known = {f"{tmp_path}/{n}": -0.3 for n in names}
    r = look(known=known)
    assert r.fnames == names and r.flip_zstack.tolist() == [False, True]
    assert not r.left_out.any() and [str(w.message) for w in recwarn.list] == []
    assert list(known.values()) == [0.3, -0.3]


def test_a_shared_setting_file_that_breaks_holds_back_the_unknown_images_only(tmp_path):
    """(streaming, parity row PL8) one file for the images of an iteration: the one read before
    keeps its interval, the others wait, and are the error once the file is older"""
    names = [GROUP_IMAGE.format(0, "A", y) + ".tif" for y in range(3)]
    _tiffs(tmp_path, names)
    _age([tmp_path / n for n in names], 10)
    prefix = names[0].split("Scan_Iter_")[0]
    it = re.search(r"Scan_Iter_(\d+)", names[0]).group(1)
    shared = tmp_path / f"{prefix}Scan_Iter_{it}_Settings.txt"
    write_stage_settings(shared, "-0.3")

    def look(**kw):
        paths = [str(tmp_path) + "/"]
        return parse_dataset_filenames(paths, ["CamA"], True, False, False, [], True, 1, **kw)

    assert look().flip_zstack.all()  # (the images find the file)
    shared.write_text(HALF_SETTINGS)
    known = {f"{tmp_path}/{names[0]}": -0.3}
    r = look(known=known)
    assert r.fnames == names[:1] and r.flip_zstack.tolist() == [True]
    assert r.left_out.tolist() == [1]
    _age([shared], 3)
    with pytest.raises(MatlabError, match=f"Index exceeds.*{shared.name}"):
        look(known=known)


def test_an_image_without_a_setting_file_waits_for_its_time_points_only(tmp_path, recwarn):
    """(streaming, parity row PL8) the first time point's other setting file is still being written;
    the second one has none, and is taken at once"""
    names = [GROUP_IMAGE.format(it, "A", y) + ".tif" for it in range(2) for y in range(2)]
    _tiffs(tmp_path, names)
    _age([tmp_path / n for n in names], 10)
    half = tmp_path / names[1].replace(".tif", "_Settings.txt")
    half.write_text(HALF_SETTINGS)

    def look():
        paths = [str(tmp_path) + "/"]
        return parse_dataset_filenames(paths, ["CamA"], True, False, False, [], True, 1)

    r = look()
    assert r.fnames == names[2:] and r.left_out.tolist() == [1]
    (w,) = recwarn.list
    assert all(n in str(w.message) for n in names[2:])
    assert not any(n in str(w.message) for n in names[:2])
    write_stage_settings(half, "-0.3")
    r = look()
    assert sorted(r.fnames) == sorted(names) and not r.left_out.any() and r.flip_zstack.all()
    _age([half], 3)
    half.write_text(HALF_SETTINGS)
    _age([half], 3)
    with pytest.raises(MatlabError, match=f"Index exceeds.*{half.name}"):
        look()


def test_dataset_tiffs_are_written_without_the_tiff_library(tmp_path, monkeypatch):
    # dataSizes holds the bytes of the files groupPartialVolumeFiles only lists: a tiff
    # library's layout must not decide them
    import cpptiff

    from petakit5d.io.imagesize import get_image_dtype, get_image_size
    from petakit5d.io.tiff import read_tiff

    def refused(*args, **kwargs):
        raise AssertionError("written with the tiff library")

    monkeypatch.setattr(cpptiff, "write_tiff", refused)
    for make in (make_dataset, make_special):
        (tmp_path / make.__name__).mkdir()
        make(tmp_path / make.__name__)
    tiffs = sorted(tmp_path.rglob("*.tif"))
    assert len(tiffs) == 28
    itemsize = {"uint8": 1, "uint16": 2, "single": 4}
    for f in tiffs:
        nz, ny, nx = get_image_size(f)
        vol = read_tiff(f)
        assert vol.shape == (nz, ny, nx) and not vol.any()
        # the header, then per page its IFD of 11 entries and its strip
        page = ny * nx * itemsize[get_image_dtype(f)]
        assert f.stat().st_size == 8 + nz * (138 + page + page % 2)


def test_regex_cache_is_per_flag():
    assert matlab_regex("a") is matlab_regex("a")
    assert matlab_regex("a", True).flags & re.IGNORECASE
    assert not matlab_regex("a").flags & re.IGNORECASE


# ---------------------------------------------------------------------------------------------
# two channels' files paired by their order
# ---------------------------------------------------------------------------------------------


def _channel(cam: str, times, form: str) -> list[str]:
    """a channel's files at ``times`` (0-based), in name order; msec differ between channels"""
    late = 7 if cam == "B" else 0
    return sorted(form.format(cam=cam, t=t, ms=2000 * t + late) for t in times)


TIME_POINT_FORMS = [
    "/d/stack0009/Scan_Iter_{t:04d}_0000_Cam{cam}_ch0_CAM1_stack0000_488nm_{ms:07d}msec_"
    "{ms:010d}msecAbs_000x_000y_000z_0000t.tif",
    "/d/Scan_Iter_0000_0000_Cam{cam}_ch0_CAM1_stack{t:04d}_488nm_{ms:07d}msec_"
    "{ms:010d}msecAbs_-01x_000y_000z_0000t.tif",
    "C:\\d\\Scan_Iter_0000_Cam{cam}_ch0_CAM1_stack0000_488nm_{ms:07d}msec_"
    "{ms:010d}msecAbs_000x_000y_000z_{t:04d}t.zarr",
    "Ex1_Cam{cam}_ch0_stack{t:04d}_560nm_{ms:07d}msec_{ms:010d}msecAbs.tif",
]


@pytest.mark.parametrize("form", TIME_POINT_FORMS)
def test_unlike_time_point_of_every_pair_of_missing_files(form):
    n = 6
    whole = range(n)
    for i in whole:
        a = _channel("A", [t for t in whole if t != i], form)
        for j in whole:
            b = _channel("B", [t for t in whole if t != j], form)
            assert fnm.unlike_time_point(a, b) == (None if i == j else min(i, j)), (i, j)
        # (the other channel is whole: only its last file is over where the first one's last lacks)
        b = _channel("B", whole, form)
        assert fnm.unlike_time_point(a, b) == (None if i == n - 1 else i), i
    assert fnm.unlike_time_point(_channel("A", whole, form), _channel("B", whole, form)) is None


def test_unlike_time_point_is_silent_where_names_do_not_tell():
    form = TIME_POINT_FORMS[1]
    even, odd = _channel("A", [0, 2, 4], form), _channel("B", [1, 3, 5], form)
    assert fnm.unlike_time_point(even, odd) is None  # (one count through both channels)
    assert fnm.unlike_time_point(["a_1.tif", "a_2.tif"], ["b_2.tif", "b_3.tif"]) is None
    assert fnm.unlike_time_point(even, ["b_1.tif", "b_2.tif", "b_3.tif"]) is None
    # two files with the same numbers (two folders of a dataset): which is which is not known
    twice = ["/a" + even[0], "/b" + even[0], even[1]]
    assert fnm.unlike_time_point(twice, _channel("B", [0, 2, 4], form)) is None
    assert fnm.unlike_time_point(_channel("B", [0, 2, 4], form), twice) is None
    assert fnm.unlike_time_point([], []) is None


def test_unlike_time_point_of_tiles():
    form = (
        "Scan_Iter_0000_Cam{}_ch0_CAM1_stack0000_488nm_0msec_0msecAbs_{:03d}x_000y_-01z_0000t.tif"
    )
    a = [form.format("A", x) for x in (0, 1, 3)]
    assert fnm.unlike_time_point(a, [form.format("B", x) for x in (0, 1, 3)]) is None
    assert fnm.unlike_time_point(a, [form.format("B", x) for x in (0, 2, 3)]) == 1


# ---------------------------------------------------------------------------------------------
# the channels' files grouped by their time points (parity row UM2)
# ---------------------------------------------------------------------------------------------


def _both_groups(*channels):
    """the new rule's rows, whether they are MATLAB's, and the pairs of unlike numbers"""
    names = [f for files in channels for f in files]
    chs = [c for c, files in enumerate(channels) for _ in files]
    order = sorted(range(len(names)), key=names.__getitem__)
    names, chs = [names[i] for i in order], [chs[i] for i in order]
    pats = ["CamA", "CamB", "CamC"][: len(channels)]
    new, unlike = fnm.group_channels_by_time_point(names, pats, chs)
    old = group_image_filenames_by_channels(names, pats, chs)
    rows = [[names[i] if i >= 0 else None for i in r] for r in new]
    return rows, new.tolist() == old.tolist(), [[names[i] for i in p] for p in unlike]


@pytest.mark.parametrize("form", TIME_POINT_FORMS)
def test_groups_by_time_point(form):
    a, b = _channel("A", range(12), form), _channel("B", range(12), form)
    assert _both_groups(a, b)[::2] == ([list(r) for r in zip(a, b, strict=True)], [])
    rows, _, unlike = _both_groups([a[0], a[2], a[3]], b[:3])
    assert [r for r in rows if None not in r] == [[a[0], b[0]], [a[2], b[2]]]
    assert sorted(r[0] or r[1] for r in rows if None in r) == sorted([a[3], b[1]])
    assert unlike == []
    # MATLAB's pairs are right: the same rows in the same order
    same = [f.replace("CamA", "CamB") for f in a]
    assert _both_groups(a, same) == ([list(r) for r in zip(a, same, strict=True)], True, [])


def test_groups_are_matlabs_where_names_do_not_tell():
    form = TIME_POINT_FORMS[1]
    a, b = _channel("A", range(4), form), _channel("B", range(4), form)
    c = [f.replace("CamA", "CamC") for f in a]
    prefixed = [[f"/d/{p}_{f[3:]}" for p in ("x", "y") for f in ch[:2]] for ch in (a, b)]
    for channels, warned in (
        ((["CamA_1.tif", "CamA_3.tif"], ["CamB_1.tif", "CamB_2.tif"]), False),  # no such numbers
        (([*a, "/d/CamA_mean.tif"], b), True),  # a file without them
        (prefixed, False),  # the same numbers twice in a channel: these pairs are right
        ((a[:2], b[2:]), False),  # none in common
        ((a[:2], b[2:], c), False),  # two channels without one in common
        ((a[:2], b[1:3], [c[0], c[2]]), True),  # every two share one, but not all three
    ):
        rows, matlabs, unlike = _both_groups(*channels)
        assert matlabs, channels
        assert bool(unlike) == warned, channels
        assert all(any(set(p) <= set(r) for r in rows) for p in unlike)
    # one msecAbs in all names tells nothing
    flat = form.replace("{ms:010d}", "0000000000")
    a, b = _channel("A", [0, 2, 3], flat), _channel("B", range(4), flat)
    assert [a[1], b[2]] in _both_groups(a, b)[0]


@pytest.mark.parametrize("late", [0, 1, 7, 150])
def test_channels_that_count_apart_are_known_by_the_nearest_msecabs(late):
    """files taken together with other numbers: MATLAB's rows, and no warning (they are expected
    to differ)"""
    form = (
        "Scan_Iter_0000_Cam{}_ch0_CAM1_stack{:04d}_488nm_0000000msec_{:010d}msecAbs_"
        "000x_000y_000z_0000t.tif"
    )
    a = [form.format("A", 2 * t, 2000 * t) for t in range(9)]
    for number in (lambda t: t, lambda t: 2 * t + 2):
        b = [form.format("B", number(t), 2000 * t + late) for t in range(9)]
        assert _both_groups(a, b)[1:] == (True, []), late
    # in step, with a file missing in each: by the numbers
    b = [form.format("B", 2 * t, 2000 * t + late) for t in range(9) if t != 5]
    rows, _, _ = _both_groups([f for t, f in enumerate(a) if t != 2], b)
    assert [r for r in rows if None not in r] == [
        [a[t], form.format("B", 2 * t, 2000 * t + late)] for t in range(9) if t not in (2, 5)
    ]


def test_the_time_point_of_stitched_z_layers():
    layer = "Scan_Iter_0000_Cam{}_ch0_CAM1_stack{:04d}_488nm_0msec_{:010d}msecAbs_{:03d}z.zarr"
    a, b = (
        [layer.format(c, t, 2003 * t + ms, z) for t in range(3) for z in range(3)]
        for c, ms in (("A", 0), ("B", 7))
    )
    assert _both_groups(a, b)[0] == [list(r) for r in zip(a, b, strict=True)]
    assert fnm.unlike_time_point(a, [b[0], *b[2:]]) == 1
    tile = "CamA_-01x_002y_{}z_0000t.tif"
    assert fnm.unlike_time_point([tile.format(1)], [tile.format(1)]) is None
    assert fnm._time_point(tile.format("-03")) != fnm._time_point(tile.format("003"))
    # no z layer: a spacing, a step, a word
    for name in ("Ex1_z0p5_CamA", "Ex1_0p5z_CamA", "Ex1_dz_CamA", "Ex1_5dz_CamA", "Ex1_3zoom_a"):
        assert fnm._time_point(name + ".tif") is None, name


def test_grouping_by_time_point_keeps_matlabs_error():
    a = _channel("A", range(2), TIME_POINT_FORMS[0])
    with pytest.raises(MatlabError, match="does not match the number of channel patterns"):
        fnm.group_channels_by_time_point(a, ["CamA", "CamB"], [0, 0])
