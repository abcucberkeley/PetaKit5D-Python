"""petakit5d.io tiff reading and writing (tasks IO2, IO3).

Ports the intent of tests/io/TiffIOTest.m (test names kept) on the port's (z, y, x) arrays,
plus the file identity with MATLAB's files, the input checks cpp-tiff 1.7.3 lacks (T3-T9, IO1
report) and the MATLAB oracle cases.
"""

import math
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "bindings"))
import iobind_cases as ic  # noqa: E402

cpptiff = pytest.importorskip("cpptiff")

from petakit5d.core.arrays import from_matlab, to_matlab  # noqa: E402
from petakit5d.core.bbox import range_from_matlab  # noqa: E402
from petakit5d.io import get_image_dtype, get_image_size, read_tiff, write_tiff  # noqa: E402
from petakit5d.io import tiff as T  # noqa: E402
from petakit5d.io.imagesize import _tiff_header  # noqa: E402
from petakit5d.testing import oracle  # noqa: E402
from petakit5d.testing.cases import Case, In, Value, Work  # noqa: E402

DTYPES = ic.TIFF_DTYPES
# (z, y, x) shapes, never cubic
SHAPES = {"image2d": (37, 53), "stack": (11, 37, 53), "singleRow": (5, 1, 64)}


def _rand(dtype, shape, seed=1, pattern="random"):
    """a C-ordered array of the shape (values over the type's range, specials for floats)"""
    return np.ascontiguousarray(ic.make_data(dtype, shape, pattern, seed))


def _compression_tag(fn):
    return _tiff_header(str(fn)).compression


def _write_imagej_stack(vol, fn, single_ifd):
    """uint16 (z, y, x) stack as ImageJ writes it (port of TiffIOTest.writeImageJStack):
    big-endian, 'ImageJ=...\\nimages=N' in the first IFD, slices contiguous, one IFD per slice
    after the data (or only the first IFD, as ImageJ does for stacks over 4 GB)."""
    nz, ny, nx = vol.shape
    n_ifd = 1 if single_ifd else nz
    desc = f"ImageJ=1.54f\nimages={nz}\nslices={nz}\nloop=false\n".encode() + b"\0"
    ifd_bytes = [2 + n * 12 + 4 for n in [11] + [10] * (n_ifd - 1)]
    desc_off = 8 + ifd_bytes[0]
    data_off = desc_off + len(desc)
    slice_bytes = ny * nx * 2
    ifd_offs = [8] + [
        data_off + nz * slice_bytes + int(s)
        for s in np.concatenate([[0], np.cumsum(ifd_bytes[1:-1])])
    ]
    pixels = vol.astype(">u2").tobytes()
    with open(fn, "wb") as f:
        f.write(b"MM" + struct.pack(">HI", 42, 8))
        for z in range(n_ifd):
            if z == 1:
                f.write(desc + pixels)
            entries = [
                (254, 4, 1, 0),
                (256, 4, 1, nx),
                (257, 4, 1, ny),
                (258, 3, 1, 16),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (270, 2, len(desc), desc_off),
                (273, 4, 1, data_off + z * slice_bytes),
                (277, 3, 1, 1),
                (278, 4, 1, ny),
                (279, 4, 1, slice_bytes),
            ]
            if z > 0:
                del entries[6]
            f.write(struct.pack(">H", len(entries)))
            for tag, typ, cnt, val in entries:
                f.write(struct.pack(">HHI", tag, typ, cnt))
                f.write(struct.pack(">HH", val, 0) if typ == 3 else struct.pack(">I", val))
            f.write(struct.pack(">I", ifd_offs[z + 1] if z < n_ifd - 1 else 0))
        if n_ifd == 1:
            f.write(desc + pixels)


# --- a TIFF writer and reader of this module's own (no tiff library, no codec package) -----------

_COMPRESSION = {"none": 1, "lzw": 5, "deflate": 8, "packbits": 32773}
_SAMPLE_FORMAT = {"u": 1, "i": 2, "f": 3}


def _tifffile_reads(compression) -> bool:
    """whether tifffile is installed with the codec of the compression (an optional extra)"""
    try:
        import tifffile  # noqa: F401
    except ImportError:
        return False
    if compression in ("none", None):
        return True
    try:
        import imagecodecs  # noqa: F401
    except ImportError:
        return False
    return True


def _lzw_encode(data: bytes) -> bytes:
    """TIFF's LZW (as libtiff writes it): codes MSB first from 9 bits, a clear code first and
    when the table is full, a wider code from the entry that needs it on (early change)"""
    out = bytearray()
    acc = nacc = 0

    def put(code, width):
        nonlocal acc, nacc
        acc = (acc << width) | code
        nacc += width
        while nacc >= 8:
            nacc -= 8
            out.append((acc >> nacc) & 0xFF)
        acc &= (1 << nacc) - 1

    def reset():
        return {bytes([i]): i for i in range(256)}, 258, 9

    table, nxt, width = reset()
    put(256, width)
    w = b""
    for b in data:
        wc = w + bytes([b])
        if wc in table:
            w = wc
            continue
        put(table[w], width)
        table[wc] = nxt
        nxt += 1
        if nxt == 4094:
            put(256, width)
            table, nxt, width = reset()
        elif nxt > (1 << width) - 1:
            width += 1
        w = bytes([b])
    if w:
        put(table[w], width)
        nxt += 1
        if nxt == 4094:
            put(256, width)
            width = 9
        elif nxt > (1 << width) - 1:
            width += 1
    put(257, width)
    if nacc:
        out.append((acc << (8 - nacc)) & 0xFF)
    return bytes(out)


def _lzw_decode(data: bytes) -> bytes:
    out = bytearray()
    pos, width = 0, 9
    table: list[bytes] = []
    prev = None

    def get(width):
        nonlocal pos
        if pos + width > 8 * len(data):
            return 257
        v = 0
        for _ in range(width):
            v = (v << 1) | ((data[pos >> 3] >> (7 - (pos & 7))) & 1)
            pos += 1
        return v

    while True:
        code = get(width)
        if code == 257:
            break
        if code == 256:
            table = [bytes([i]) for i in range(256)] + [b"", b""]
            width, prev = 9, None
            continue
        if prev is None:
            entry = table[code]
        else:
            entry = table[code] if code < len(table) else prev + prev[:1]
            table.append(prev + entry[:1])
            if len(table) >= (1 << width) - 1 and width < 12:
                width += 1
        out += entry
        prev = entry
    return bytes(out)


def _packbits_encode(data: bytes) -> bytes:
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        j = i
        while j + 1 < n and data[j + 1] == data[i] and j - i < 127:
            j += 1
        if j > i:
            out += bytes([257 - (j - i + 1), data[i]])
            i = j + 1
            continue
        j = i
        while j < n and j - i < 128 and not (j + 1 < n and data[j + 1] == data[j]):
            j += 1
        j = max(j, i + 1)
        out += bytes([j - i - 1]) + data[i:j]
        i = j
    return bytes(out)


def _packbits_decode(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(data):
        h = data[i]
        if h < 128:
            out += data[i + 1 : i + 2 + h]
            i += 2 + h
        elif h > 128:
            out += data[i + 1 : i + 2] * (257 - h)
            i += 2
        else:
            i += 1
    return bytes(out)


def _write_pages(fn, vol, compression="none", rows_per_strip=8):
    """a classic little-endian TIFF of the (z, y, x) volume: one IFD per page, after its strips,
    as libtiff writes (PackBits per row, as TIFF defines it)"""
    nz, ny, nx = vol.shape
    a = np.ascontiguousarray(vol, dtype=vol.dtype.newbyteorder("<"))
    row = nx * a.dtype.itemsize
    blob = bytearray(b"II" + struct.pack("<HI", 42, 0))
    first = 4
    for z in range(nz):
        offsets, counts = [], []
        for r0 in range(0, ny, rows_per_strip):
            raw = a[z, r0 : r0 + rows_per_strip].tobytes()
            if compression == "lzw":
                enc = _lzw_encode(raw)
            elif compression == "deflate":
                enc = zlib.compress(raw)
            elif compression == "packbits":
                enc = b"".join(_packbits_encode(raw[k : k + row]) for k in range(0, len(raw), row))
            else:
                enc = raw
            offsets.append(len(blob))
            counts.append(len(enc))
            blob += enc
            if len(blob) % 2:
                blob += b"\0"
        n = len(offsets)
        entries = [
            (256, 4, 1, nx),
            (257, 4, 1, ny),
            (258, 3, 1, 8 * a.dtype.itemsize),
            (259, 3, 1, _COMPRESSION[compression]),
            (262, 3, 1, 1),
            (273, 4, n, offsets),
            (277, 3, 1, 1),
            (278, 4, 1, rows_per_strip),
            (279, 4, n, counts),
            (339, 3, 1, _SAMPLE_FORMAT[a.dtype.kind]),
        ]
        ifd = len(blob)
        arrays = ifd + 2 + 12 * len(entries) + 4
        body, extra = bytearray(struct.pack("<H", len(entries))), bytearray()
        for tag, typ, cnt, val in entries:
            if cnt > 1:
                body += struct.pack("<HHII", tag, typ, cnt, arrays + len(extra))
                extra += struct.pack(f"<{cnt}I", *val)
            elif typ == 3:
                body += struct.pack("<HHIHH", tag, typ, cnt, val, 0)
            else:
                body += struct.pack("<HHII", tag, typ, cnt, val)
        body += struct.pack("<I", 0)
        blob[first : first + 4] = struct.pack("<I", ifd)
        first = ifd + 2 + 12 * len(entries)
        blob += body + extra
    with open(fn, "wb") as f:
        f.write(blob)


_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 6: 1, 7: 1, 8: 2, 9: 4, 11: 4, 12: 8, 16: 8, 17: 8}
_TYPE_CODE = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 16: "Q", 17: "q"}


def _read_pages(fn) -> np.ndarray:
    """the (z, y, x) volume of a TIFF or BigTIFF of one-sample strips (no tiles, no predictor
    other than horizontal differencing), decoded with this module's codecs"""
    data = Path(fn).read_bytes()
    e = "<" if data[:2] == b"II" else ">"
    big = struct.unpack(e + "H", data[2:4])[0] == 43
    if big:
        off = struct.unpack(e + "Q", data[8:16])[0]
    else:
        off = struct.unpack(e + "I", data[4:8])[0]
    pages = []
    while off:
        if big:
            n = struct.unpack(e + "Q", data[off : off + 8])[0]
            p, esz = off + 8, 20
        else:
            n = struct.unpack(e + "H", data[off : off + 2])[0]
            p, esz = off + 2, 12
        tags = {}
        for k in range(n):
            q = p + k * esz
            tag, typ = struct.unpack(e + "HH", data[q : q + 4])
            cnt = struct.unpack(e + ("Q" if big else "I"), data[q + 4 : q + (12 if big else 8)])[0]
            vpos = q + (12 if big else 8)
            size = _TYPE_SIZE.get(typ, 1) * cnt
            if size > (8 if big else 4):
                vpos = struct.unpack(
                    e + ("Q" if big else "I"), data[vpos : vpos + (8 if big else 4)]
                )[0]
            if typ in _TYPE_CODE:
                tags[tag] = struct.unpack(e + _TYPE_CODE[typ] * cnt, data[vpos : vpos + size])
        q = p + n * esz
        off = struct.unpack(e + ("Q" if big else "I"), data[q : q + (8 if big else 4)])[0]
        if 322 in tags or tags.get(277, (1,))[0] != 1:
            raise NotImplementedError("tiles or several samples")
        nx, ny, bits = tags[256][0], tags[257][0], tags[258][0]
        kind = {1: "u", 2: "i", 3: "f"}[tags.get(339, (1,))[0]]
        dt = np.dtype(f"{e}{kind}{bits // 8}")
        comp, pred = tags.get(259, (1,))[0], tags.get(317, (1,))[0]
        raw = bytearray()
        for so, sc in zip(tags[273], tags[279], strict=True):
            s = data[so : so + sc]
            if comp == 5:
                s = _lzw_decode(s)
            elif comp in (8, 32946):
                s = zlib.decompress(s)
            elif comp == 32773:
                s = _packbits_decode(s)
            elif comp != 1:
                raise NotImplementedError(f"compression {comp}")
            raw += s
        page = np.frombuffer(bytes(raw[: nx * ny * dt.itemsize]), dt).reshape(ny, nx)
        if pred == 2:
            u = page.view(np.dtype(f"{e}u{bits // 8}"))
            page = np.cumsum(u, axis=1, dtype=u.dtype).view(dt)
        elif pred != 1:
            raise NotImplementedError(f"predictor {pred}")
        pages.append(page.astype(dt.newbyteorder("=")))
    return np.stack(pages)


def _mex_bytes(tmp_path, m, compression="lzw"):
    """the file the mex writes for MATLAB's array m ((y, x, z) Fortran): IO1 found cpp-tiff's
    transpose=True entry, given m's memory, byte-identical to parallelWriteTiff"""
    from cpptiff.cpptiff import pybind11_write_tiff

    m = np.asfortranarray(m)
    fn = tmp_path / "mex.tif"
    pybind11_write_tiff(
        str(fn), m.transpose(1, 0, 2) if m.ndim == 3 else m.T, True, compression, 0, 1
    )
    return fn.read_bytes()


# --- TiffIOTest ------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_roundTripPreservesTypeAndValues(tmp_path, dtype):
    vol = _rand(dtype, (11, 37, 53))
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn)
    out = read_tiff(fn)
    assert out.flags.c_contiguous
    assert ic.bits_equal(out, vol)
    assert get_image_dtype(fn) == ic.MATLAB_CLASS[dtype]


@pytest.mark.parametrize("name", SHAPES)
def test_roundTripPreservesShape(tmp_path, name):
    vol = _rand("uint16", SHAPES[name])
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn)
    out = read_tiff(fn)
    assert out.shape == vol.shape and out.flags.c_contiguous
    assert ic.bits_equal(out, vol)
    assert get_image_size(fn) == ((1,) + SHAPES[name])[-3:]


@pytest.mark.parametrize(
    "mode",
    [
        {"compression": "lzw", "mode": "parallel"},
        {"compression": "none", "mode": "parallel"},
        {"mode": "libtiff"},
    ],
    ids=["parallelLzw", "parallelNone", "libtiff"],
)
def test_writeModesAreReadableByAllReaders(tmp_path, mode):
    # the other readers: this module's own reader (_read_pages: the file's IFDs and strips,
    # decoded here), and tifffile where it and its codecs are installed
    vol = _rand("uint16", (11, 37, 53))
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn, **mode)
    assert ic.bits_equal(read_tiff(fn), vol)
    assert ic.bits_equal(_read_pages(fn), vol)
    if _tifffile_reads(mode.get("compression", "lzw")):
        import tifffile

        assert np.array_equal(tifffile.imread(str(fn)), vol)


@pytest.mark.parametrize("compression", ["none", "lzw", "packbits", "deflate"])
def test_readsTiffWrittenByMatlab(tmp_path, compression):
    # classic multi-page TIFF of another writer, as imwrite (libtiff) writes them: this module's
    # own writer (_write_pages), one IFD per page, strips of 8 rows, the codecs written here
    vol = _rand("uint16", (11, 37, 53))
    fn = tmp_path / f"{compression}.tif"
    _write_pages(fn, vol, compression)
    assert _compression_tag(fn) == _COMPRESSION[compression]
    assert ic.bits_equal(_read_pages(fn), vol)
    assert ic.bits_equal(read_tiff(fn), vol)
    assert ic.bits_equal(read_tiff(fn, range=(3, 9)), vol[3:9])


@pytest.mark.parametrize("codec", ["lzw", "packbits"])
def test_the_modules_codecs_decode_what_they_encode(codec):
    # (the codecs of _write_pages and _read_pages; libtiff decodes the files they write above)
    enc, dec = {
        "lzw": (_lzw_encode, _lzw_decode),
        "packbits": (_packbits_encode, _packbits_decode),
    }[codec]
    rng = np.random.default_rng(5)
    for data in [
        b"",
        b"a",
        bytes(1000),
        rng.integers(0, 256, 70000, dtype=np.uint8).tobytes(),
        rng.integers(0, 3, 70000, dtype=np.uint8).tobytes(),
    ]:
        assert dec(enc(data)) == data


def test_rangeReadsInclusiveSlices(tmp_path):
    # ranges are (start, stop), 0-based, end-exclusive: MATLAB's [3, 7] is (2, 7)
    vol = _rand("uint16", (11, 37, 53))
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn)
    assert ic.bits_equal(read_tiff(fn, range=range_from_matlab([3, 7])), vol[2:7])
    one = read_tiff(fn, range=(4, 5))
    assert one.shape == (37, 53) and ic.bits_equal(one, vol[4])
    assert ic.bits_equal(read_tiff(fn, range=(0, 11)), vol)
    assert ic.bits_equal(read_tiff(fn, range=(6, None)), vol[6:])
    assert ic.bits_equal(read_tiff(fn, range=np.array([2.0, 7.0])), vol[2:7])
    # readtiff_parallel takes a list of slices (0-based)
    assert ic.bits_equal(T.read_tiff_parallel(fn, [2, 3, 4, 8, 1]), vol[[2, 3, 4, 8, 1]])
    assert ic.bits_equal(T.read_tiff_parallel(fn, [5]), vol[5])


@pytest.mark.parametrize("rng", [(-1, 3), (2, 12), (11, 12), (5, 5), (5, 4), (2,), (1.5, 3)])
def test_rangeOutOfBoundsErrors(tmp_path, rng):
    # the mex's "Range is out of bounds" (cpp-tiff 1.7.3 reports a damaged file, T7)
    fn = tmp_path / "im.tif"
    write_tiff(_rand("uint16", (11, 5, 6)), fn)
    with pytest.raises(ValueError):
        read_tiff(fn, range=rng)


@pytest.mark.parametrize("rng", [(0, math.nan), (math.nan, 5), (0, math.inf), (-math.inf, 5)])
def test_rangeWithANonFiniteValueIsRefused(tmp_path, rng):
    # TiffIOTest/rangeWithANaNEndIsRefused and rangeWithAnInfEndIsRefused: refused before the
    # read with MATLAB's error (since 2338aa4; the mex ended MATLAB for an Inf end and read one
    # slice for a NaN end); None is the open end
    from petakit5d.core.bbox import NOT_FINITE_ID

    fn = tmp_path / "im.tif"
    write_tiff(_rand("uint16", (11, 5, 6)), fn)
    with pytest.raises(ValueError) as e:
        read_tiff(fn, range=rng)
    assert e.value.identifier == NOT_FINITE_ID
    assert read_tiff(fn, range=(2, None)).shape == (9, 5, 6)


@pytest.mark.slow
def test_moreThan65535Pages(tmp_path):
    vol = _rand("uint8", (70000, 4, 5))
    fn = tmp_path / "pages.tif"
    write_tiff(vol, fn)
    assert get_image_size(fn) == (70000, 4, 5)
    assert ic.bits_equal(read_tiff(fn), vol)
    assert ic.bits_equal(read_tiff(fn, range=(69989, 70000)), vol[69989:])


def test_overwritesExistingFile(tmp_path):
    fn = tmp_path / "im.tif"
    write_tiff(_rand("uint16", (6, 20, 30)), fn)
    vol = _rand("float32", (3, 10, 12), 2)
    write_tiff(vol, fn)
    assert ic.bits_equal(read_tiff(fn), vol)


def test_createsMissingOutputFolders(tmp_path):
    fn = tmp_path / "a" / "b" / "c" / "im.tif"
    vol = _rand("uint16", (6, 20, 30))
    write_tiff(vol, fn)
    assert ic.bits_equal(read_tiff(fn), vol)


@pytest.mark.parametrize(
    "single_ifd", [False, True], ids=["readsImageJStack", "readsSingleIfdImageJStack"]
)
def test_readsImageJStack(tmp_path, single_ifd):
    vol = _rand("uint16", (9, 20, 30))
    fn = tmp_path / "imagej.tif"
    _write_imagej_stack(vol, fn, single_ifd)
    assert ic.bits_equal(read_tiff(fn), vol)
    # getImageSizeMex counts the slices of a single-IFD stack (cpp-tiff's shape: 1, T8)
    assert get_image_size(fn) == (9, 20, 30)
    # rangeReadOfImageJStack: the slices of the range
    assert ic.bits_equal(read_tiff(fn, range=(2, 6)), vol[2:6])
    with pytest.raises(ValueError):
        read_tiff(fn, range=(2, 10))


@pytest.mark.parametrize(
    "bad", ["4-D", "empty", "zeroY", "zeroZ", "bool", "float16", "complex", "1-D", "fortran"]
)
def test_unsupportedInputIsNotSilentlyDropped(tmp_path, bad):
    # cpp-tiff writes some of these without an error (T3, T4: a read past the buffer); a
    # Fortran-ordered volume is likely MATLAB's layout, not (z, y, x)
    arr = {
        "4-D": np.zeros((2, 2, 4, 4), np.uint16),
        "empty": np.zeros((0, 0), np.uint16),
        "zeroY": np.zeros((3, 0, 4), np.uint16),
        "zeroZ": np.zeros((0, 4, 4), np.uint16),
        "bool": np.zeros((4, 4), bool),
        "float16": np.zeros((4, 4), np.float16),
        "complex": np.zeros((4, 4), np.complex64),
        "1-D": np.zeros(5, np.uint16),
        "fortran": np.zeros((3, 4, 5), np.uint16, order="F"),
    }[bad]
    fn = tmp_path / "x.tif"
    with pytest.raises((ValueError, TypeError)):
        write_tiff(arr, fn)
    assert not fn.exists()


@pytest.mark.parametrize("dtype", DTYPES)
def test_zstdRoundTrip(tmp_path, dtype):
    vol = _rand(dtype, (11, 37, 53))
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn, compression="zstd")
    assert _compression_tag(fn) == 50000
    assert ic.bits_equal(read_tiff(fn), vol)
    assert ic.bits_equal(read_tiff(fn, range=(2, 7)), vol[2:7])


def test_zstdIsReadByProcessingReaders(tmp_path):
    # (MPageTiffAdapter regions: not ported, blockedImage is replaced by region reads)
    vol = _rand("uint16", (11, 37, 53))
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn, compression="zstd")
    assert get_image_size(fn) == (11, 37, 53)
    assert get_image_dtype(fn) == "uint16"
    # a region as processing reads it (MATLAB's getIORegion([3 4 2], [30 40 9])): the range, then
    # the crop
    assert ic.bits_equal(read_tiff(fn, range=(1, 9))[:, 2:30, 3:40], vol[1:9, 2:30, 3:40])
    if _tifffile_reads("zstd"):
        import tifffile

        assert np.array_equal(tifffile.imread(str(fn)), vol)


def test_compressionOfWriteModes(tmp_path):
    vol = _rand("uint16", (4, 37, 53))
    write_tiff(vol, tmp_path / "default.tif")
    write_tiff(vol, tmp_path / "libtiff.tif", compression="zstd", mode="libtiff")
    write_tiff(vol, tmp_path / "none.tif", compression="none")
    assert _compression_tag(tmp_path / "default.tif") == 5
    assert _compression_tag(tmp_path / "libtiff.tif") == 5
    assert _compression_tag(tmp_path / "none.tif") == 1
    assert ic.bits_equal(read_tiff(tmp_path / "libtiff.tif"), vol)


# --- the file is MATLAB's ----------------------------------------------------------------------


@pytest.mark.parametrize("compression", ["lzw", "zstd", "none"])
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64", "int64"])
def test_fileIsTheMexsFile(tmp_path, dtype, compression):
    # write_tiff(from_matlab(m)) writes the bytes the mex writes for MATLAB's array m; for C
    # input and strided views alike
    m = ic.make_data(dtype, (1031, 37, 3), "random", 3)  # MATLAB's (y, x, z)
    ref = _mex_bytes(tmp_path, m, compression)
    vol = from_matlab(m)
    layouts = {"C": vol, "strided": np.repeat(vol, 2, axis=2)[:, :, ::2]}
    for name, a in layouts.items():
        fn = tmp_path / f"{name}.tif"
        write_tiff(a, fn, compression=compression)
        assert fn.read_bytes() == ref, name
        assert ic.bits_equal(to_matlab(read_tiff(fn)), m)


def test_imageFileIsTheMexsFile(tmp_path):
    m = ic.make_data("uint16", (37, 53), "random", 4)
    write_tiff(from_matlab(m), tmp_path / "py.tif")
    assert (tmp_path / "py.tif").read_bytes() == _mex_bytes(tmp_path, m)


def test_bigEndianAndPathLikeInput(tmp_path):
    # cpp-tiff writes big-endian data unswapped (T6) and takes str names only (T9)
    vol = _rand("uint16", (3, 9, 7), 6)
    write_tiff(vol.astype(">u2"), tmp_path / "be.tif")
    assert ic.bits_equal(read_tiff(tmp_path / "be.tif"), vol)
    write_tiff(vol, str(tmp_path / "s.tif"))
    assert ic.bits_equal(read_tiff(str(tmp_path / "s.tif")), vol)


def test_large_big_endian_data_are_swapped_in_the_calls_threads(tmp_path, monkeypatch):
    from petakit5d.core import arrays as A

    seen, copy = [], A._copy_threaded
    monkeypatch.setattr(A, "_copy_threaded", lambda d, s, n: seen.append(n) or copy(d, s, n))
    monkeypatch.setattr(A, "_THREADED_BYTES", 1000)
    vol = _rand("float32", (7, 19, 23), 6)
    vol.view(np.uint32)[2, 3, :4] = [0x7FC12345, 0xFFC00001, 0x7F800001, 0x80000000]
    be = vol.view(np.uint32).astype(">u4").view(">f4")
    for v, want in ((be, vol), (be[:, ::-2, 1:], vol[:, ::-2, 1:]), (be[4], vol[4])):
        write_tiff(v, tmp_path / "be.tif", num_threads=3)
        assert read_tiff(tmp_path / "be.tif").tobytes() == want.tobytes()
    assert seen == [3, 3, 3]


@pytest.mark.parametrize("cls", ["uint8", "uint16", "float32", "float64"])
def test_listed_slices_are_the_slices_stacked(tmp_path, cls):
    vol = _rand(cls, (11, 37, 53))
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn)
    for pages in ([2, 3, 4, 8, 1], [10, 0], [5, 5, 6, 6], [9, 10, 0, 1, 2, 3], [0]):
        got = T.read_tiff_parallel(fn, pages, num_threads=2)
        want = vol[pages[0]] if len(pages) == 1 else vol[pages]
        assert got.dtype == want.dtype and got.shape == want.shape
        assert got.flags.c_contiguous and got.tobytes() == want.tobytes()
    for bad in ([0, 11], [3, -1]):
        with pytest.raises(ValueError, match="Range is out of bounds"):
            T.read_tiff_parallel(fn, bad)
    with pytest.raises(FileNotFoundError, match="cannot be opened"):
        T.read_tiff_parallel(tmp_path / "none.tif", [3, 1])


def test_listed_slices_of_a_half_precision_file(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    v = (_rand("uint16", (4, 9, 7)) / np.float32(7)).astype(np.float16)
    tifffile.imwrite(tmp_path / "h.tif", v, photometric="minisblack")
    for pages in ([2, 3, 0], [3, 1]):
        got = T.read_tiff_parallel(tmp_path / "h.tif", pages)
        assert got.dtype == np.float16 and got.tobytes() == v[pages].tobytes()


def test_listed_slices_of_a_color_file(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    v = np.arange(4 * 9 * 7 * 3, dtype=np.uint8).reshape(4, 9, 7, 3)
    tifffile.imwrite(tmp_path / "c.tif", v, photometric="rgb")
    # (runs of one slice, of several, of both, and one run)
    for pages in ([0, 2], [2, 3, 0, 1], [3, 0, 1], [1, 1], [1, 2]):
        assert ic.bits_equal(T.read_tiff_parallel(tmp_path / "c.tif", pages), v[pages])
    assert ic.bits_equal(T.read_tiff_parallel(tmp_path / "c.tif", [2]), v[2])


@pytest.mark.parametrize("compression", ["LZW", "NONE", "Zstd", "jpeg"])
def test_onlyMatlabsCompressionNames(tmp_path, compression):
    # mustBeMember is case-sensitive; cpp-tiff writes LZW for any other name (T5)
    with pytest.raises(ValueError):
        write_tiff(_rand("uint16", (4, 4)), tmp_path / "x.tif", compression=compression)


def test_missingFileErrors(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_tiff(tmp_path / "missing.tif")


def test_groupWrite(tmp_path):
    if os.name == "nt":
        pytest.skip("no group permissions on Windows")
    fn = tmp_path / "im.tif"
    old = os.umask(0o022)
    try:
        write_tiff(_rand("uint16", (4, 4)), fn, group_write=False)
        assert not os.stat(fn).st_mode & 0o020
        write_tiff(_rand("uint16", (4, 4)), fn)
        assert os.stat(fn).st_mode & 0o020
    finally:
        os.umask(old)


def test_readAndWriteMakeNoCopy(tmp_path):
    # read_tiff returns cpp-tiff's array, write_tiff passes the C-ordered memory: at most one
    # volume in memory either way. The volume is large next to the fixed costs of a call
    # (reading the cgroup's CPU limit allocates open()'s buffer: 8 KiB up to Python 3.13,
    # 128 KiB from 3.14), and one slice is still 5 % of it
    import tracemalloc

    vol = _rand("uint16", (20, 1200, 1000), 7)
    fn = tmp_path / "im.tif"
    tracemalloc.start()
    write_tiff(vol, fn, compression="none")
    peak_w = tracemalloc.get_traced_memory()[1]
    tracemalloc.reset_peak()
    out = read_tiff(fn)
    peak_r = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert out.flags.c_contiguous and ic.bits_equal(out, vol)
    assert peak_w <= 0.05 * vol.nbytes
    assert peak_r <= 1.05 * vol.nbytes


@pytest.mark.parametrize("alloc_empty", [False, True], ids=["ownOutput", "npEmptyOutput"])
def test_readIntoOut(tmp_path, monkeypatch, alloc_empty):
    from petakit5d.io import ReadBuffer

    monkeypatch.setattr(T, "_ALLOC_EMPTY", alloc_empty)
    vol = _rand("uint16", (11, 37, 53), 40)
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn)
    assert ic.bits_equal(read_tiff(fn), vol) and read_tiff(fn).flags.c_contiguous
    assert read_tiff(fn, range=(4, 5)).shape == (37, 53)
    o = np.empty((11, 37, 53), np.uint16)
    assert read_tiff(fn, out=o) is o and ic.bits_equal(o, vol)
    o = np.empty((5, 37, 53), np.uint16)
    assert read_tiff(fn, range=(2, 7), out=o) is o and ic.bits_equal(o, vol[2:7])
    for shape in [(37, 53), (1, 37, 53)]:
        o = np.empty(shape, np.uint16)
        assert read_tiff(fn, range=(4, 5), out=o) is o and ic.bits_equal(o.reshape(37, 53), vol[4])
    # a buffer reused over z blocks (the last one smaller), as a fresh read
    buf = ReadBuffer()
    for z0 in range(0, 11, 4):
        got = read_tiff(fn, range=(z0, min(z0 + 4, 11)), out=buf)
        want = vol[z0 : z0 + 4]
        assert ic.bits_equal(got, want[0] if want.shape[0] == 1 else want), z0


def test_readIntoOutChecksIt(tmp_path):
    fn = tmp_path / "im.tif"
    write_tiff(_rand("uint16", (4, 6, 7), 41), fn)
    for o in [
        np.empty((4, 6, 7), np.uint8),
        np.empty((4, 6, 8), np.uint16),
        np.empty((4, 7, 6), np.uint16),
        np.empty((4, 6, 7), np.uint16, order="F"),
        np.empty((3, 6, 7), np.uint16),
    ]:
        with pytest.raises((TypeError, ValueError)):
            read_tiff(fn, out=o)
    tifffile = pytest.importorskip("tifffile")
    rgb = tmp_path / "rgb.tif"
    tifffile.imwrite(str(rgb), np.zeros((2, 6, 7, 3), np.uint8), photometric="rgb")
    from petakit5d.io import ReadBuffer

    for o in (np.empty((2, 6, 7, 3), np.uint8), ReadBuffer()):
        with pytest.raises(ValueError, match="color"):
            read_tiff(rgb, out=o)


def test_readThreadsGiveTheSameResult(tmp_path):
    vol = _rand("uint16", (9, 300, 257), 8)
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn)
    for t in (1, 2, 5):
        assert ic.bits_equal(read_tiff(fn, num_threads=t), vol)


def test_registered_readtiff_and_writetiff(tmp_path):
    # the registry's MATLAB-name layer takes MATLAB's arrays, names (any case, prefixes) and
    # 1-based ranges, and gives MATLAB's arrays; the snake_case API takes path objects and the
    # range by name only (MATLAB's name-value 'range')
    from petakit5d import matlab
    from petakit5d.params import MatlabArgumentError

    vol = _rand("uint16", (7, 12, 9), 42)
    fn = tmp_path / "im.tif"
    matlab.writetiff(to_matlab(vol), str(fn), "compression", "zstd", "group", False)
    assert _compression_tag(fn) == 50000
    assert ic.bits_equal(matlab.readtiff(str(fn)), to_matlab(vol))
    assert ic.bits_equal(matlab.readtiff(str(fn), "range", [3, 5]), to_matlab(vol[2:5]))
    assert ic.bits_equal(read_tiff(fn, range=(2, 5)), vol[2:5])
    with pytest.raises(TypeError, match="positional"):
        read_tiff(fn, (2, 5))
    with pytest.raises(MatlabArgumentError) as e:
        matlab.writetiff(to_matlab(vol), str(fn), "Compression", 7)
    # (MATLAB's arguments block makes a number a character; the port refuses it)
    assert e.value.identifier == "petakit5d:params:conversionRefused"
    with pytest.raises(MatlabArgumentError) as e:
        matlab.writetiff(to_matlab(vol), str(fn), "Compression", "LZW")
    assert e.value.identifier == "MATLAB:validators:mustBeMember"
    with pytest.raises(MatlabArgumentError) as e:
        matlab.readtiff(str(fn), "rang", [1, 2], "level", 1)
    assert e.value.identifier == "MATLAB:InputParser:UnmatchedParameter"


def test_registered_readtiff_parallel(tmp_path):
    # readtiff_parallel through the MATLAB-name layer: MATLAB's 1-based slice numbers in any
    # order (repeats too), its optional info struct (accepted, not used), ShowWaitbar false and
    # unknown names (KeepUnmatched), and MATLAB's (y, x, z) array out; the snake_case API's
    # slices are 0-based, ShowWaitbar by name; ShowWaitbar true is MATLAB's error (known issue:
    # its waitbar loop reads through a Tiff object it never makes)
    from petakit5d import matlab
    from petakit5d.params import MatlabArgumentError

    vol = _rand("uint16", (11, 37, 53), 44)
    fn = tmp_path / "im.tif"
    write_tiff(vol, fn)
    pages = [3, 4, 5, 9, 2, 2]
    want = vol[[p - 1 for p in pages]]
    assert ic.bits_equal(matlab.readtiff_parallel(str(fn), pages), to_matlab(want))
    assert ic.bits_equal(T.read_tiff_parallel(fn, [p - 1 for p in pages]), want)
    assert ic.bits_equal(matlab.readtiff_parallel(str(fn)), to_matlab(vol))
    got = matlab.readtiff_parallel(str(fn), [], {}, "showwait", False, "unknown", 1)
    assert ic.bits_equal(got, to_matlab(vol))
    # one slice: an image
    assert ic.bits_equal(matlab.readtiff_parallel(str(fn), 6), vol[5])
    assert ic.bits_equal(T.read_tiff_parallel(fn, np.int64(5), show_waitbar=False), vol[5])
    with pytest.raises(T.TiffError) as e:
        T.read_tiff_parallel(fn, [1], show_waitbar=True)
    assert e.value.identifier == "MATLAB:undefinedVarOrClass"
    with pytest.raises(FileNotFoundError):
        T.read_tiff_parallel(tmp_path / "none.tif", show_waitbar=True)
    with pytest.raises(MatlabArgumentError) as e:
        matlab.readtiff_parallel(str(fn), [1, 2], 5)
    assert e.value.identifier == "MATLAB:InputParser:ArgumentFailedValidation"
    with pytest.raises(TypeError, match="positional"):
        T.read_tiff_parallel(fn, None, None, True)
    for bad in ([1.5], [math.nan], [11], [-1]):
        with pytest.raises(ValueError):
            T.read_tiff_parallel(fn, bad)


# --- MATLAB oracle: files MATLAB writes are read as from_matlab of its arrays -----------------


def _roundtrip(m, comp, rng, work):
    # Python's side of a case: MATLAB's call through the MATLAB-name layer (writetiff and
    # readtiff take MATLAB's array and range and return MATLAB's array); the snake_case API
    # gives the same
    from petakit5d import matlab

    fn = work + "a.tif"
    matlab.writetiff(m, fn, "Compression", comp)
    got = matlab.readtiff(fn) if rng is None else matlab.readtiff(fn, "range", rng)
    r = None if rng is None else range_from_matlab(rng)
    if not ic.bits_equal(from_matlab(got), read_tiff(fn, range=r)):
        raise AssertionError("readtiff and read_tiff differ")
    return got


_TIFF_CASES = []
for _dt in DTYPES:
    for _sname, _shape in {"s3d": (37, 53, 11), "s2d": (37, 53), "row": (1, 64, 5)}.items():
        for _comp in ("lzw", "zstd"):
            _rng = [2, _shape[2] - 1] if len(_shape) == 3 else None
            _TIFF_CASES.append(
                Case(
                    f"tiff_{_dt}_{_sname}_{_comp}",
                    code=(
                        "fn = fullfile(work, 'a.tif'); writetiff(in{1}, fn, 'Compression', in{2}); "
                        "if isempty(in{3}), out{1} = readtiff(fn); "
                        "else, out{1} = readtiff(fn, 'range', in{3}); end"
                    ),
                    args=[In("m"), _comp, [] if _rng is None else _rng, Work()],
                    python=_roundtrip,
                    py_args=[In("m"), _comp, _rng, Work()],
                    inputs={
                        "m": Value(
                            lambda dt=_dt, sh=_shape: ic.make_data(dt, sh, "random", ic.seed_of(dt))
                        )
                    },
                    files=True,
                )
            )


def _parallel(m, pages, work):
    # Python's side of a readtiff_parallel case: MATLAB's call through the MATLAB-name layer
    # (writetiff, then readtiff_parallel with MATLAB's 1-based slice numbers); the snake_case
    # API with the 0-based ones gives the same
    from petakit5d import matlab

    fn = work + "a.tif"
    matlab.writetiff(m, fn)
    got = matlab.readtiff_parallel(fn, pages)
    zero = [p - 1 for p in pages] if pages else None
    if not ic.bits_equal(from_matlab(got), T.read_tiff_parallel(fn, zero)):
        raise AssertionError("readtiff_parallel and read_tiff_parallel differ")
    return got


# readtiff_parallel (registered 2026-11-18): slices in any order, repeated, one (an
# image), all
for _name, _dt, _pages in [
    ("order", "uint16", [3, 4, 5, 9, 2]),
    ("repeat", "uint16", [2, 2, 7, 6]),
    ("one", "single", [6]),
    ("all", "uint8", []),
]:
    _TIFF_CASES.append(
        Case(
            f"tiffpar_{_dt}_{_name}",
            code=(
                "fn = fullfile(work, 'a.tif'); writetiff(in{1}, fn); "
                "out{1} = readtiff_parallel(fn, in{2});"
            ),
            args=[In("m"), _pages, Work()],
            python=_parallel,
            py_args=[In("m"), _pages, Work()],
            inputs={
                "m": Value(lambda dt=_dt: ic.make_data(dt, (37, 53, 11), "random", ic.seed_of(dt)))
            },
            files=True,
        )
    )


def _parallel_waitbar(m, pages, work):
    from petakit5d import matlab

    fn = work + "a.tif"
    matlab.writetiff(m, fn)
    return matlab.readtiff_parallel(fn, pages, "ShowWaitbar", True)


# ShowWaitbar: MATLAB's loop with the waitbar reads through a Tiff object it never makes (`t`):
# its error, kept (known issue)
_TIFF_CASES.append(
    Case(
        "tiffpar_uint16_waitbar",
        code=(
            "fn = fullfile(work, 'a.tif'); writetiff(in{1}, fn); "
            "out{1} = readtiff_parallel(fn, in{2}, 'ShowWaitbar', true);"
        ),
        args=[In("m"), [2, 3], Work()],
        python=_parallel_waitbar,
        py_args=[In("m"), [2, 3], Work()],
        inputs={
            "m": Value(lambda: ic.make_data("uint16", (37, 53, 11), "random", ic.seed_of("uint16")))
        },
        files=True,
        expect_error="MATLAB:undefinedVarOrClass",
        py_error=(T.TiffError,),
        error_message=True,
    )
)


@oracle.parametrize(_TIFF_CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)
