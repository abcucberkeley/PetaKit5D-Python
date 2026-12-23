"""Tile functions of the stitching and the tiff/zarr conversion: the edge erosion
(``erodeVolumeBy2DProjection``) and the reader of tile functions written as MATLAB code.

MATLAB keeps a tile's processing function as MATLAB code in a function file (``usrFun`` of a
``.mat`` file, or the first line of a ``.txt`` file): the stitching's frame writes
``@(x)erodeVolumeBy2DProjection(x,<n>)`` (skewed space with a tile offset:
``@(x)erodeVolumeBy2DProjection(x+<offset>,<n>)``) for its edge erosion, and users write the
flat-field correction and its composition with the erosion, as the demos do, or subtract a
camera's dark image::

    @(x)erodeVolumeBy2DProjection(processFFCorrectionFrame(x,'ff.tif','bg.tif',1,0.4,false),1)
    @(x)uint16(max(single(x)-single(imread('dark.tif')),0)+1)

MATLAB runs such code with ``str2func``. The port never evaluates code: ``parse_tile_function``
reads these standard forms with a small parser and builds the function from the port's own
functions. The forms read (whitespace anywhere, any variable name)::

    @(x) EXPR
    EXPR  := x
           | erodeVolumeBy2DProjection(EXPR, esize)
           | processFFCorrectionFrame(EXPR, LSImage, BackgroundImage, constOffset
                                      [, LowerLimit [, removeFFImBackground [, LSRescale
                                      [, castDataType]]]])
           | uint8(EXPR) | uint16(EXPR) | single(EXPR) | double(EXPR)
           | max(EXPR, n) | min(EXPR, n)
           | imread(file)
           | EXPR + n | EXPR - n | n + EXPR | n - EXPR | EXPR + EXPR | EXPR - EXPR | (EXPR)

with constants ``n`` and arguments of MATLAB's literal forms: numbers (``1``, ``-2.5``,
``.4``, ``4.000000e-01``, ``0000000001``, sums and differences of them), texts in ``'...'``
or ``"..."`` (doubled quotes inside), ``true``, ``false`` and ``[]``.
``erodeVolumeBy2DProjection`` and ``processFFCorrectionFrame`` take the volume (or something
made of it) first and constants after it; the class functions take any array (the volume, an
image or what is made of them); ``max`` and ``min`` take an array and then a number;
``imread`` takes a file name; ``+`` and ``-`` take any two operands; the whole function must
use the volume. Everything follows MATLAB's classes and rules:

- ``+`` and ``-``: an integer result rounds (half away from zero) and saturates, single with
  double is single, integers of two classes or an integer with a single or a double array
  raise ``MATLAB:mixedClasses``; two arrays expand as MATLAB's implicit expansion does (a
  (y, x) image along z: the port's arrays are (z, y, x)), other sizes raise
  ``MATLAB:sizeDimensionsMustMatch``; NaN results are MATLAB's (x86's) on every platform;
- the class functions: MATLAB's rounding (``uint16`` of a single array: ``floor(|x| + 0.5)``
  in single) and saturation, NaN to 0;
- ``max`` and ``min`` with a number: the array's class, NaN left out (``max(NaN, 0)`` is 0, a
  NaN number gives the array), compared with the number in double (a tie of 0 and -0 keeps
  the array's value);
- ``imread`` of a tiff (``.tif``, ``.tiff``): its first page, in the file's class (MATLAB's
  errors ``MATLAB:imagesci:imread:fileDoesNotExist`` for a missing file and
  ``MATLAB:imagesci:imread:fileFormat`` for a file that is not a tiff). A relative name is
  relative to the current folder (MATLAB also searches its path). The image is read at the
  function's first call and kept for its later calls; the stitching and the conversion parse
  the function for each tile, so they read it for each tile, as MATLAB does.

Any other code raises ``NotImplementedError`` (identifier
``petakit5d:convert:matlabCodeFunction``); a function of the user's own is given as a Python
function instead (``io.convert.user_function``: ``'package.module:function'`` or a record of
its arguments, also in the function files).

``erode_volume_by_2d_projection`` is erodeVolumeBy2DProjection.m: the edges are eroded by the
erosion of the volume's max projection along y (the xz plane) instead of the whole volume, and
the first and last ``esize`` rows along y are set to 0.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from petakit5d.params import Param, register

__all__ = [
    "BlockFunction",
    "NotBlockLocal",
    "TileFunctionError",
    "erode_volume_by_2d_projection",
    "parse_tile_function",
]

UNSUPPORTED_ID = "petakit5d:convert:matlabCodeFunction"


class TileFunctionError(ValueError):
    """An error MATLAB raises when it runs the function; ``identifier`` is its error id."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


def _to_matlab_result(result: Any) -> Any:
    from petakit5d.core.arrays import to_matlab

    return to_matlab(result)


# ---------------------------------------------------------------------------------------------
# erodeVolumeBy2DProjection
# ---------------------------------------------------------------------------------------------


@register(
    "erodeVolumeBy2DProjection",
    Param("vol", "@isnumeric", "Volume (z, y, x), or an image (y, x).", convert="volume"),
    Param("esize", "@isnumeric", "Erosion size (voxels).", convert="same"),
    Param("out", None, "Array to write the result into (may be vol itself).", python_only=True),
    Param(
        "numThreads",
        None,
        "Threads (None: the CPUs available); never changes the result.",
        py="num_threads",
        python_only=True,
    ),
    task="S02",
    matlab_out=_to_matlab_result,
)
def erode_volume_by_2d_projection(
    vol: np.ndarray,
    esize: Any,
    *,
    out: np.ndarray | None = None,
    num_threads: int | None = None,
) -> np.ndarray:
    """Erode the edges of a volume (z, y, x) by ``esize`` voxels through its max projection
    along y (erodeVolumeBy2DProjection): the voxels whose (z, x) column is eroded in that
    projection (a square of ``2 esize + 1``, outside the projection as empty) and the first and
    last ``esize`` rows along y become 0. An image (y, x) keeps its values (MATLAB's
    ``vol .* (vol ~= 0)``). An ``esize`` of 0 returns ``vol`` itself. ``out``: a C-contiguous
    array of the input's shape and class to write into, ``vol`` itself included (the
    projection is taken first)."""
    from petakit5d.matlabcompat.morphology import imerode, strel

    vol = np.asarray(vol)
    e_val = float(np.asarray(esize, dtype=np.float64).reshape(-1)[0])
    if e_val == 0:
        if out is None or out is vol:
            return vol
        out[...] = vol
        return out
    if e_val != int(e_val) or e_val < 0:
        # (MATLAB indexes with it)
        raise TileFunctionError(
            "Array indices must be positive integers or logical values.", "MATLAB:badsubscript"
        )
    e = int(e_val)
    if out is None:
        out = np.empty_like(vol)
    elif out.shape != vol.shape or out.dtype != vol.dtype or not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous, of the volume's shape and class")
    if vol.ndim == 2:
        return np.multiply(vol, (vol != 0).astype(vol.dtype), out=out)
    nz, ny, nx = vol.shape
    if ny == 0 or nz == 0:
        out[...] = vol
        return out
    chunks = _chunks(nz, vol.nbytes, num_threads)
    # MATLAB's squeeze(max(vol, [], 1) > 0): the projection along y, here (z, x) (MATLAB's max
    # leaves NaN out, as fmax does)
    mip = np.empty((nz, nx), bool)
    _each(chunks, lambda a, b: np.greater(np.fmax.reduce(vol[a:b], axis=1), 0, out=mip[a:b]))
    if mip.all():
        erode = np.zeros_like(mip)
        erode[e : nz - e, e : nx - e] = mip[e : nz - e, e : nx - e]
    else:
        pad = np.zeros((nz + 2, nx + 2), bool)
        pad[1:-1, 1:-1] = mip
        pad = imerode(pad, strel("square", e * 2 + 1))
        erode = pad[1:-1, 1:-1]
    mask = erode.astype(vol.dtype)[:, np.newaxis, :]
    lo, hi = min(e, ny), max(ny - e, 0)

    def part(a: int, b: int) -> None:
        # vol .* mask, then the first and last esize rows along y set to 0
        np.multiply(vol[a:b], mask[a:b], out=out[a:b])
        out[a:b, :lo, :] = 0
        out[a:b, hi:, :] = 0

    _each(chunks, part)
    return out


def _chunks(nz: int, nbytes: int, num_threads: int | None) -> list[tuple[int, int]]:
    """z ranges for the threads (one range for small volumes)"""
    from petakit5d.core.threads import available_cpus

    n = available_cpus() if num_threads is None else max(1, int(num_threads))
    n = max(1, min(n, nz, nbytes // (1 << 22)))
    edges = np.linspace(0, nz, n + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def _each(chunks: list[tuple[int, int]], fn) -> None:
    """fn(z0, z1) for each range, in threads (NumPy releases the GIL in its loops)"""
    if len(chunks) == 1:
        fn(*chunks[0])
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(len(chunks)) as ex:
        for f in [ex.submit(fn, a, b) for a, b in chunks]:
            f.result()


# ---------------------------------------------------------------------------------------------
# element-wise steps: + and - (with a constant or an array), class functions, max and min
# ---------------------------------------------------------------------------------------------

_CASTS = ("uint8", "uint16", "single", "double")
_EXTREMA = ("max", "min")
_SIZES = "Arrays have incompatible sizes for this operation."
_MIXED = "Integers can only be combined with integers of the same class, or scalar doubles."
_QUIET = {4: np.uint32(0x00400000), 8: np.uint64(0x0008000000000000)}
_UINT = {4: np.uint32, 8: np.uint64}


def _arith(vol: np.ndarray, op: str, d: float, num_first: bool) -> np.ndarray:
    """MATLAB's ``vol + d``, ``vol - d``, ``d + vol`` or ``d - vol`` for a double scalar ``d``
    (``core.dtypes``' rules), as a new array"""
    from petakit5d.core import dtypes

    if vol.dtype == np.float32 and float(np.float32(d)) == d:
        # single with a double that single holds: rounding the double sum to single is the
        # single sum (both operands single; double has more than 2 * 24 + 1 bits)
        ufunc = np.add if op == "+" else np.subtract
        s = np.float32(d)
        return ufunc(s, vol) if num_first else ufunc(vol, s)
    whole = math.isfinite(d) and d == int(d) and abs(d) < 2**40
    if vol.dtype.kind in "iu" and vol.dtype.itemsize < 8 and whole:
        # integers up to 32 bits and a whole d: the exact sum in int64, saturated
        info = np.iinfo(vol.dtype)
        k = int(d)
        w = vol.astype(np.int64)
        if op == "+":
            w += k
        elif num_first:
            np.subtract(k, w, out=w)
        else:
            w -= k
        np.clip(w, info.min, info.max, out=w)
        return w.astype(vol.dtype)
    f = dtypes.plus if op == "+" else dtypes.minus
    return np.asarray(f(d, vol) if num_first else f(vol, d))


def _binary(op: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """MATLAB's ``a + b`` or ``a - b`` of two arrays, with MATLAB's implicit expansion (NumPy's
    broadcasting in the (z, y, x) layout: a (y, x) image along z) and classes"""
    from petakit5d.core import dtypes

    try:
        np.broadcast_shapes(a.shape, b.shape)
    except ValueError:
        raise TileFunctionError(_SIZES, "MATLAB:sizeDimensionsMustMatch") from None
    try:
        dtypes.result_class(a, b)
    except TypeError:
        raise TileFunctionError(_MIXED, "MATLAB:mixedClasses") from None
    ufunc = np.add if op == "+" else np.subtract
    if a.dtype != b.dtype or a.dtype not in (np.float32, np.float64):
        return np.asarray((dtypes.plus if op == "+" else dtypes.minus)(a, b))
    with np.errstate(invalid="ignore"):
        r = ufunc(a, b)
    nr = np.isnan(r)
    if nr.any():
        # x86's NaN, as MATLAB has it on every platform: the first NaN operand, quieted; the
        # default NaN (sign bit set) for Inf - Inf
        n = a.dtype.itemsize
        ua, ub = (np.broadcast_to(o, r.shape).view(_UINT[n]) for o in (a, b))
        na = np.isnan(np.broadcast_to(a, r.shape))
        nb = np.isnan(np.broadcast_to(b, r.shape)) & ~na
        u = r.view(_UINT[n])
        u[nr] = np.asarray(dtypes.NAN, a.dtype).view(_UINT[n])
        u[na] = ua[na] | _QUIET[n]
        u[nb] = ub[nb] | _QUIET[n]
    return r


def _extremum(v: np.ndarray, name: str, n: float) -> np.ndarray:
    """MATLAB's ``max(v, n)`` or ``min(v, n)`` for a double scalar ``n``: the class of ``v``,
    NaN left out (the result is ``n`` there); on a tie (0 and -0) ``v``'s value, as MATLAB"""
    from petakit5d.core import dtypes

    if v.dtype.kind == "b":
        v = v.astype(np.float64)
    if math.isnan(n):
        # (MATLAB leaves the NaN operand out)
        return np.array(v, copy=True)
    if v.dtype.kind in "iu":
        # (comparing in double and converting equals converting n first: the rounding is
        # monotonic and keeps the integers)
        c = np.asarray(dtypes.cast(n, dtypes.matlab_class(v))).astype(v.dtype)
        return (np.maximum if name == "max" else np.minimum)(v, c)
    c = v.dtype.type(n)
    # (MATLAB compares with n in double: a tie, 0 and -0, keeps v; NaN compares false; where n
    # is not c, v equal to c is on n's side of it, so v keeps only on the other side)
    if float(c) == n or (n < float(c)) == (name == "max"):
        keep = np.greater_equal(v, c) if name == "max" else np.less_equal(v, c)
    else:
        keep = np.greater(v, c) if name == "max" else np.less(v, c)
    return np.where(keep, v, c)


def _imread(path: str) -> np.ndarray:
    """MATLAB's ``imread`` of a tiff: its first page, in the file's class"""
    import os

    from petakit5d.io import read_tiff

    if not os.path.isfile(path):
        raise TileFunctionError(
            f'Unable to find file "{path}".', "MATLAB:imagesci:imread:fileDoesNotExist"
        )
    try:
        im = np.asarray(read_tiff(path, range=(0, 1)))
    except (ValueError, RuntimeError):
        raise TileFunctionError(
            "Unable to determine the file format.", "MATLAB:imagesci:imread:fileFormat"
        ) from None
    if im.ndim != 2:
        err = NotImplementedError(
            f"imread('{path}'): the port reads tiffs of one channel in tile functions"
        )
        err.identifier = UNSUPPORTED_ID  # type: ignore[attr-defined]
        raise err
    return im


# ---------------------------------------------------------------------------------------------
# the parser
# ---------------------------------------------------------------------------------------------

_TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z]\w*)"
    r"|(?P<char>'(?:[^']|'')*')"
    r"|(?P<str>\"(?:[^\"]|\"\")*\")"
    r"|(?P<op>[@(),+\-\[\]])"
    r")",
    re.ASCII,
)

# the functions read, with the number of their arguments (first: the volume)
_FUNCTIONS = {
    "erodeVolumeBy2DProjection": (2, 2),
    "processFFCorrectionFrame": (4, 8),
}


class _Unsupported(Exception):
    pass


def _tokens(text: str) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    pos, n = 0, len(text)
    while pos < n:
        if text[pos:].strip() == "":
            break
        m = _TOKEN.match(text, pos)
        if m is None or m.end() == pos:
            raise _Unsupported(f"unexpected {text[pos:].strip()[:20]!r}")
        kind = m.lastgroup
        val = m.group(kind)
        if kind in ("char", "str") and out and out[-1][0] in ("num", "name", ")", "]"):
            # (a quote after a value is MATLAB's transpose)
            raise _Unsupported("transpose")
        if kind == "num":
            out.append(("num", float(val)))
        elif kind == "name":
            out.append(("name", val))
        elif kind == "char":
            out.append(("text", val[1:-1].replace("''", "'")))
        elif kind == "str":
            out.append(("text", val[1:-1].replace('""', '"')))
        else:
            out.append((val, val))
        pos = m.end()
    return out


def _children(node: tuple) -> list[tuple]:
    kind = node[0]
    if kind == "call":
        return [node[2][0]]
    if kind in ("arith", "cast", "ext"):
        return [node[2]]
    if kind == "bin":
        return [node[2], node[3]]
    return []


def _has_var(node: tuple) -> bool:
    return node[0] == "var" or any(_has_var(c) for c in _children(node))


def _count_var(node: tuple) -> int:
    return int(node[0] == "var") + sum(_count_var(c) for c in _children(node))


class _Parser:
    """recursive descent over the tokens; nodes are tuples: ('var',), ('const', value),
    ('call', name, [nodes]), ('arith', op, node, d, num_first), ('bin', op, node, node),
    ('cast', class, node), ('ext', 'max' or 'min', node, n), ('image', path)"""

    def __init__(self, tokens: list[tuple[str, Any]]):
        self.t = tokens
        self.i = 0
        self.var = ""

    def peek(self) -> str | None:
        return self.t[self.i][0] if self.i < len(self.t) else None

    def take(self, kind: str) -> Any:
        if self.peek() != kind:
            got = self.t[self.i][1] if self.i < len(self.t) else "the end"
            raise _Unsupported(f"expected {kind!r}, got {got!r}")
        v = self.t[self.i][1]
        self.i += 1
        return v

    def function(self) -> tuple[str, Any]:
        self.take("@")
        self.take("(")
        self.var = self.take("name")
        self.take(")")
        node = self.expr()
        if self.peek() is not None:
            raise _Unsupported(f"unexpected {self.t[self.i][1]!r}")
        if not _has_var(node):
            raise _Unsupported("a function of no volume")
        return self.var, node

    def expr(self) -> tuple:
        node = self.unary()
        while self.peek() in ("+", "-"):
            op = self.take(self.peek())
            node = self.combine(op, node, self.unary())
        return node

    def combine(self, op: str, a: tuple, b: tuple) -> tuple:
        if a[0] == "const" and b[0] == "const":
            x, y = self.number(a), self.number(b)
            return ("const", x + y if op == "+" else x - y)
        if a[0] != "const" and b[0] == "const":
            return ("arith", op, a, self.number(b), False)
        if a[0] == "const" and b[0] != "const":
            return ("arith", op, b, self.number(a), True)
        return ("bin", op, a, b)

    @staticmethod
    def number(node: tuple) -> float:
        v = node[1]
        if isinstance(v, bool) or not isinstance(v, float):
            raise _Unsupported("arithmetic with a value that is not a number")
        return v

    def unary(self) -> tuple:
        if self.peek() in ("+", "-"):
            op = self.take(self.peek())
            node = self.unary()
            if node[0] != "const":
                raise _Unsupported("a sign on a volume")
            v = self.number(node)
            return ("const", -v if op == "-" else v)
        return self.primary()

    def arguments(self) -> list[tuple]:
        self.take("(")
        args = [self.expr()]
        while self.peek() == ",":
            self.take(",")
            args.append(self.expr())
        self.take(")")
        return args

    def builtin(self, name: str, args: list[tuple]) -> tuple:
        """imread('<tiff>'), a class function of an array, max or min of an array and a number
        (other forms of these functions: unsupported)"""
        if name == "imread":
            if len(args) != 1 or args[0][0] != "const" or not isinstance(args[0][1], str):
                raise _Unsupported("imread of other than a file name")
            if not args[0][1].lower().endswith((".tif", ".tiff")):
                raise _Unsupported("imread of other than a tiff")
            return ("image", args[0][1])
        if len(args) != (1 if name in _CASTS else 2) or args[0][0] == "const":
            raise _Unsupported(
                f"{name} of other than "
                + ("an array" if name in _CASTS else "an array and a number")
            )
        if name in _CASTS:
            return ("cast", name, args[0])
        if args[1][0] != "const":
            raise _Unsupported(f"{name} of two arrays")
        return ("ext", name, args[0], self.number(args[1]))

    def primary(self) -> tuple:
        kind = self.peek()
        if kind == "num":
            return ("const", self.take("num"))
        if kind == "text":
            return ("const", self.take("text"))
        if kind == "(":
            self.take("(")
            node = self.expr()
            self.take(")")
            return node
        if kind == "[":
            self.take("[")
            self.take("]")
            return ("const", None)
        if kind == "name":
            name = self.take("name")
            if name == self.var:
                if self.peek() == "(":
                    raise _Unsupported("indexing the volume")
                return ("var",)
            if name in ("true", "false") and self.peek() != "(":
                return ("const", name == "true")
            if name in _CASTS or name in _EXTREMA or name == "imread":
                return self.builtin(name, self.arguments())
            if name not in _FUNCTIONS:
                raise _Unsupported(f"the function {name}")
            args = self.arguments()
            if not _has_var(args[0]) or any(a[0] != "const" for a in args[1:]):
                raise _Unsupported(f"{name} of other than a volume and constants")
            return ("call", name, args)
        raise _Unsupported(f"unexpected {self.t[self.i][1]!r}" if kind else "an empty body")


# ---------------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------------

_ELEMENTWISE = ("arith", "bin", "cast", "ext")
_BLOCK = 1 << 20  # elements of a z range of the element-wise steps


class _Fixed:
    """the values of the parts without the volume (the images read and what is made of them),
    computed at the function's first call and kept for its later calls"""

    def __init__(self) -> None:
        import threading

        self.values: dict[int, np.ndarray] = {}
        self.lock = threading.RLock()

    def __call__(self, node: tuple) -> np.ndarray:
        with self.lock:
            v = self.values.get(id(node))
            if v is None:
                if node[0] == "image":
                    v = _imread(node[1])
                else:
                    leaves: list[tuple] = []
                    _leaves(node, leaves)
                    v = np.asarray(_block(node, {id(n): self(n) for n in leaves}, np.size))
                v.flags.writeable = False
                self.values[id(node)] = v
            return v

    def correct(self, v: np.ndarray, consts: Sequence[Any]) -> np.ndarray:
        """processFFCorrectionFrame of the volume ``v`` and its constants"""
        from petakit5d.flatfield import flatfield_correct_file

        return np.asarray(flatfield_correct_file(v, *consts))


def _leaves(node: tuple, out: list[tuple]) -> None:
    """the operands of an element-wise node computed whole: the volume, the calls, the parts
    without the volume"""
    for c in _children(node):
        if c[0] in _ELEMENTWISE and (_has_var(c) or not _has_var(node)):
            _leaves(c, out)
        elif c[0] != "const":
            out.append(c)


def _block(node: tuple, vals: dict[int, np.ndarray], full: Callable[[np.ndarray], int]) -> Any:
    """an element-wise node on (blocks of) its operands; full(a): the number of elements of
    the whole array a block stands for (MATLAB's class functions round scalars otherwise)"""
    v = vals.get(id(node))
    if v is not None:
        return v
    kind = node[0]
    if kind == "arith":
        return _arith(_block(node[2], vals, full), node[1], node[3], node[4])
    if kind == "bin":
        return _binary(node[1], _block(node[2], vals, full), _block(node[3], vals, full))
    if kind == "ext":
        return _extremum(_block(node[2], vals, full), node[1], node[3])
    from petakit5d.core import dtypes

    a = _block(node[2], vals, full)
    return np.asarray(dtypes.to_class(a, node[1], scalar_fast=full(a) >= 2))


def _elementwise(node: tuple, x: np.ndarray, owned: bool, fixed: _Fixed) -> np.ndarray:
    """an element-wise node of the volume, by z ranges in threads (the operands without the
    volume are images (y, x), expanded along z)"""
    leaves: list[tuple] = []
    _leaves(node, leaves)
    vals = {id(n): _evaluate(n, x, owned, fixed)[0] for n in leaves}
    vols = [id(n) for n in leaves if _has_var(n)]
    nz = vals[vols[0]].shape[0] if vals[vols[0]].ndim == 3 else 0
    if (
        nz == 0
        or any(vals[k].ndim != 3 or vals[k].shape[0] != nz for k in vols)
        or any(v.ndim > 2 for k, v in vals.items() if k not in vols)
    ):
        return np.asarray(_block(node, vals, np.size))
    plane = max(int(np.prod(v.shape[-2:])) for v in vals.values())
    # (z ranges of at most about 8 MB of doubles, the widest temporary)
    step = max(1, _BLOCK // max(1, plane))
    ranges = [(a, min(a + step, nz)) for a in range(0, nz, step)]

    def full(a: np.ndarray) -> int:
        return a.size // a.shape[0] * nz if a.ndim == 3 and a.shape[0] else a.size

    def run(a: int, b: int) -> np.ndarray:
        sub = {k: (v[a:b] if k in vols else v) for k, v in vals.items()}
        return np.asarray(_block(node, sub, full))

    first = run(*ranges[0])
    out = np.empty((nz, *first.shape[1:]), first.dtype)
    out[ranges[0][0] : ranges[0][1]] = first
    if len(ranges) > 1:
        from petakit5d.core.threads import available_cpus

        def part(a: int, b: int) -> None:
            out[a:b] = run(a, b)

        rest = ranges[1:]
        if available_cpus() == 1:
            for a, b in rest:
                part(a, b)
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(min(available_cpus(), len(rest))) as ex:
                for f in [ex.submit(part, a, b) for a, b in rest]:
                    f.result()
    return out


def _evaluate(node: tuple, x: np.ndarray, owned: bool, fixed: _Fixed) -> tuple[np.ndarray, bool]:
    """the node's array, and whether it is a new array (which later steps may overwrite)"""
    kind = node[0]
    if kind == "var":
        return x, owned
    if not _has_var(node):
        return fixed(node), False
    if kind in _ELEMENTWISE:
        return _elementwise(node, x, owned, fixed), True
    _, name, args = node
    v, own = _evaluate(args[0], x, owned, fixed)
    consts = [a[1] for a in args[1:]]
    if name == "erodeVolumeBy2DProjection":
        esize = consts[0]
        if isinstance(esize, (bool, str)) or esize is None:
            raise TileFunctionError(
                "The value of 'esize' is invalid. It must satisfy the function: isnumeric.",
                "MATLAB:InputParser:ArgumentFailedValidation",
            )
        reuse = own and v.flags.c_contiguous and v.flags.writeable
        r = erode_volume_by_2d_projection(v, esize, out=v if reuse else None)
        return r, own or r is not v
    return fixed.correct(v, consts), True


def _unsupported(text: str, why: str) -> NotImplementedError:
    err = NotImplementedError(
        f"MATLAB code as a tile function ({text!r}) is not one of the forms the port reads "
        f"({why}): @(x) with x, erodeVolumeBy2DProjection(...), processFFCorrectionFrame(...), "
        "uint8, uint16, single and double of an array, max and min of an array and a number, "
        "imread of a tiff, + and - of constants and arrays; give a Python function "
        "('package.module:function') instead"
    )
    err.identifier = UNSUPPORTED_ID  # type: ignore[attr-defined]
    return err


def parse_tile_function(text: str) -> Callable[[np.ndarray], np.ndarray]:
    """The function of a tile function written as MATLAB code (the forms in the module's
    docstring), on (z, y, x) volumes or (y, x) images. Raises ``NotImplementedError`` (with
    ``identifier``) for other code; errors MATLAB raises only when it runs the function are
    raised when it runs here too. The images it reads (``imread``) are read at its first call
    and kept for the later ones.

    The function takes ``owned=True`` from a caller that gives the volume up: the edge erosion
    of the volume itself then writes into it (if it is C-contiguous and writeable) instead of
    a new array, with the same result (its attribute ``in_place`` says it takes ``owned``)."""
    src = str(text)
    try:
        _, node = _Parser(_tokens(src.strip())).function()
    except _Unsupported as why:
        raise _unsupported(src, str(why)) from None
    except RecursionError:
        raise _unsupported(src, "nested too deeply") from None
    for name, args in _calls(node):
        lo, hi = _FUNCTIONS[name]
        if not lo <= len(args) <= hi:
            raise TileFunctionError(
                f"{'Too many' if len(args) > hi else 'Not enough'} input arguments.",
                "MATLAB:TooManyInputs" if len(args) > hi else "MATLAB:minrhs",
            )
    fixed = _Fixed()
    # (a volume used twice is never overwritten)
    single_use = _count_var(node) == 1

    def tile_function(vol: np.ndarray, *, owned: bool = False) -> np.ndarray:
        return _evaluate(node, np.asarray(vol), owned and single_use, fixed)[0]

    tile_function.matlab_code = src  # type: ignore[attr-defined]
    tile_function.in_place = True  # type: ignore[attr-defined]
    tile_function.node = node  # type: ignore[attr-defined]
    return tile_function


def _calls(node: tuple) -> Sequence[tuple[str, list]]:
    own = [(node[1], node[2])] if node[0] == "call" else []
    return [*own, *(c for ch in _children(node) for c in _calls(ch))]


# ---------------------------------------------------------------------------------------------
# a tile function on a part of the tile
# ---------------------------------------------------------------------------------------------


class NotBlockLocal(Exception):
    """the function's result in a box needs voxels outside the box; the text says what does"""


def _whole_tile_step(node: tuple) -> str:
    """what of the function needs the whole tile ('' for nothing): the edge erosion, whose
    projection goes through the tile, and every step that is not known to work voxel by voxel (one
    added to the parser is that only once it is named here)"""
    if node[0] == "call" and node[1] == "erodeVolumeBy2DProjection":
        esize = node[2][1][1]
        if isinstance(esize, bool) or not isinstance(esize, float) or esize != 0:
            return "the edge erosion"
    elif node[0] == "call" and node[1] != "processFFCorrectionFrame":
        return node[1]
    elif node[0] not in ("var", "const", "image", "call", *_ELEMENTWISE):
        return f"the step {node[0]}"
    return next((w for w in map(_whole_tile_step, _children(node)) if w), "")


def _files(node: tuple) -> list[str]:
    """the image files the function reads"""
    own: list[Any] = []
    if node[0] == "image":
        own = [node[1]]
    elif node[0] == "call" and node[1] == "processFFCorrectionFrame":
        own = [a[1] for a in node[2][1:3]]
    return [str(f) for f in own] + [f for c in _children(node) for f in _files(c)]


class _FixedPart:
    """``_Fixed`` for a box ``(y0, x0, y1, x1)`` of tiles of ``plane`` ``(ny, nx)``: the parts
    without the volume computed whole, then cut to the box (an axis of one element expands)"""

    def __init__(self, whole: BlockFunction, box: Sequence[int]):
        self.whole = whole
        self.box = box

    def _cut(self, a: np.ndarray) -> np.ndarray:
        cut = []
        for n, size, lo, hi in zip(
            a.shape, self.whole.plane, self.box[:2], self.box[2:], strict=True
        ):
            if n != size and n != 1:
                raise TileFunctionError(_SIZES, "MATLAB:sizeDimensionsMustMatch")
            cut.append(slice(lo, hi) if n == size else slice(None))
        return a[tuple(cut)]

    def __call__(self, node: tuple) -> np.ndarray:
        return self._cut(self.whole.fixed(node))

    def correct(self, v: np.ndarray, consts: Sequence[Any]) -> np.ndarray:
        from petakit5d.flatfield.correction import _correct

        flat, bg = self.whole.flat_field(consts)
        cast = consts[6] if len(consts) > 6 else True
        return _correct(v, self._cut(flat), self._cut(bg), consts[2], cast, None, None)


class BlockFunction:
    """A tile function written as MATLAB code (``parse_tile_function``'s forms) for parts of the
    tiles: ``f(part, box)`` of the tile's part in ``box`` ``(y0, x0, y1, x1)`` is what the
    function gives there on the whole tile, whose planes are ``plane`` ``(ny, nx)``, for parts of
    two voxels or more (MATLAB's class functions round one number otherwise than an array). The
    images it reads are read once, and flat fields are prepared once, for the whole plane: their
    maximum and their crop to its center are the plane's. ``files``: the image files.

    Raises ``NotBlockLocal`` for a function that needs the whole tile, and
    ``parse_tile_function``'s errors."""

    def __init__(self, text: str, plane: Sequence[int]):
        import threading

        f = parse_tile_function(text)
        self.node = f.node  # type: ignore[attr-defined]
        why = _whole_tile_step(self.node)
        if why:
            raise NotBlockLocal(why)
        self.plane = (int(plane[0]), int(plane[1]))
        self.files = list(dict.fromkeys(_files(self.node)))
        self.fixed = _Fixed()
        self._flat: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._lock = threading.Lock()

    def flat_field(self, consts: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """the flat field and background of processFFCorrectionFrame's constants, prepared for
        the whole plane"""
        from petakit5d.flatfield import prepare_flat_field
        from petakit5d.io import read_tiff

        key = tuple(consts)
        with self._lock:
            if key not in self._flat:
                more = dict(
                    zip(("lower_limit", "remove_ff_im_background", "ls_rescale"), consts[3:6],
                        strict=False)
                )  # fmt: skip
                self._flat[key] = prepare_flat_field(
                    read_tiff(consts[0]), read_tiff(consts[1]), self.plane, **more
                )
            return self._flat[key]

    def __call__(self, part: np.ndarray, box: Sequence[int]) -> np.ndarray:
        return _evaluate(self.node, part, False, _FixedPart(self, box))[0]  # type: ignore[arg-type]
