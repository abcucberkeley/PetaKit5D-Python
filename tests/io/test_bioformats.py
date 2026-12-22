"""ND2 and CZI conversion without Bio-Formats (petakit5d.io.bioformats, task B09).

MATLAB has no tests of XR_bioformats_to_tiff_or_zarr_wrapper. The oracle cases run MATLAB's
wrapper (bfopen, as a black box) and the port's on public sample files (Bio-Formats' sample
images, CC BY 4.0; formats_samples.py lists them with their SHA-256): ``positions/`` (an ND2 of
5 positions and 2 channels), ``timeseries/`` (an ND2 of 50 time points and 2 channels),
``scenes/`` (a CZI of 3 channels and 21 z slices) and ``single/`` (an ND2, BF007.nd2,
where the readers differ: bfopen gives 3 planes, nd2 one plane of other values; not a case, see
test_sample_file_nd2). ``PETAKIT5D_FORMATS_SAMPLES`` names their folder; files missing there are
fetched into it (the tests skip, naming the reason, when that fails offline). Without the
variable, and without the formats extra (nd2; czifile and imagecodecs, which it has on Python 3.12
and newer), those tests skip, each for the reader it needs; the references are in the manifest, so
they need no golden store. Then the plane order, the channel dealing, the
names, tiff and zarr results, existing results, and the errors, on stand-in readers.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from petakit5d.io import bioformats as bf
from petakit5d.io import read_tiff, read_zarr
from petakit5d.testing import oracle
from petakit5d.testing.cases import Case, Data, InPath

sys.path.insert(0, str(Path(__file__).parent))
import formats_samples as fs  # noqa: E402

SAMPLES = fs.ENV


def needs(*readers):
    """skip without one of the formats extra's packages; once nd2 and the samples are there, only on
    Python 3.11, where the extra has nd2 alone: elsewhere the extra lost one, which fails"""
    missing = [r for r in readers if importlib.util.find_spec(r) is None]
    if missing and "nd2" not in readers and sys.version_info >= (3, 12):
        pytest.fail(f"{', '.join(missing)} missing: the formats extra has it on this Python")
    if missing:
        pytest.skip(f"{', '.join(missing)} (the formats extra) missing")


def py_wrapper(*args):
    from petakit5d import matlab

    matlab.XR_bioformats_to_tiff_or_zarr_wrapper(*args)
    return []


def bf_case(cid, sub, *nv, error=False):
    return Case(
        cid,
        code="XR_bioformats_to_tiff_or_zarr_wrapper(in{:}); out = {};",
        nargout=0,
        args=[InPath("d"), *nv],
        python=py_wrapper,
        inputs={"d": Data(f"${SAMPLES}/{sub}", "d")},
        expect_error=error,
        py_error=(bf.BioformatsError,),
    )


CASES = [
    bf_case("bf_nd2_positions_tiff", "positions", "nChannels", 2),
    bf_case(
        "bf_nd2_timeseries_zarr",
        "timeseries",
        "nChannels",
        2,
        "saveZarr",
        True,
        "blockSize",
        [256, 256, 16],
    ),
    bf_case("bf_czi_scene_tiff", "scenes", "nChannels", 3),
    bf_case(
        "bf_nd2_three_channels_error",
        "positions",
        "nChannels",
        3,
        error="MATLAB:getReshapeDims:notDivisible",
    ),
]


@pytest.fixture(scope="module")
def samples() -> Path:
    """the sample files' folder (PETAKIT5D_FORMATS_SAMPLES), filled and checked"""
    needs("nd2")
    root = os.environ.get(SAMPLES)
    if not root:
        pytest.skip(f"{SAMPLES} (the sample files' folder; formats_samples.py) is not set")
    try:
        fs.ensure(root)
    except fs.SampleError as e:
        pytest.fail(str(e), pytrace=False)
    except OSError as e:
        pytest.skip(f"the sample files could not be fetched into {SAMPLES}: {e}")
    return Path(root)


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path, samples):
    # (nd2 decodes the JPEG 2000 frames of the two ND2 files with imagecodecs)
    needs("czifile" if case.id.startswith("bf_czi") else "imagecodecs")
    oracle.check(case, tmp_path)


# ---------------------------------------------------------------------------------------------
# the plane order and the channels
# ---------------------------------------------------------------------------------------------


def test_planes_are_in_xyczt_order():
    t, z, c, y, x = 2, 3, 4, 2, 5
    a = np.arange(t * z * c * y * x).reshape(t, z, c, y, x)
    p = bf._planes(a, "TZCYX", "f")
    assert p.shape == (t * z * c, y, x)
    np.testing.assert_array_equal(p[1], a[0, 0, 1])
    np.testing.assert_array_equal(p[c], a[0, 1, 0])
    np.testing.assert_array_equal(p[z * c], a[1, 0, 0])
    # another axis order and singleton axes of other kinds
    b = np.ascontiguousarray(a.transpose(2, 0, 1, 3, 4))[np.newaxis, ..., np.newaxis]
    np.testing.assert_array_equal(bf._planes(b, "BCTZYXS", "f"), p)
    # missing axes count as one
    np.testing.assert_array_equal(bf._planes(a[0, 0], "CYX", "f"), a[0, 0])


def test_other_axes_raise():
    with pytest.raises(bf.BioformatsError, match="axes S") as e:
        bf._planes(np.zeros((2, 4, 5, 3)), "CYXS", "f")
    assert e.value.identifier == "petakit5d:bioformats:unsupportedAxes"
    with pytest.raises(bf.BioformatsError, match="unexpected axes"):
        bf._planes(np.zeros((2, 4, 5)), "CZY", "f")


def test_planes_are_dealt_to_channels_as_matlabs_reshape():
    p = np.arange(6 * 2 * 3).reshape(6, 2, 3)
    a, b = bf._channels(p, 2)
    np.testing.assert_array_equal(a, p[0::2])
    np.testing.assert_array_equal(b, p[1::2])
    (one,) = bf._channels(p[:1], 1)
    assert one.shape == (2, 3)  # squeeze: one plane is an image
    with pytest.raises(bf.BioformatsError) as e:
        bf._channels(p[:5], 2)
    assert e.value.identifier == "MATLAB:getReshapeDims:notDivisible"


def test_unsupported_formats_name_the_supported_ones(tmp_path):
    with pytest.raises(bf.BioformatsError, match=r"only \.nd2, \.czi files") as e:
        bf.bioformats_to_tiff_or_zarr_dataset(str(tmp_path), data_formats=(".nd2", ".lif"))
    assert "Bio-Formats is not part of the port" in str(e.value)
    with pytest.raises(bf.BioformatsError, match=r"only \.nd2, \.czi"):
        bf.read_series(str(tmp_path / "a.oib"))


# ---------------------------------------------------------------------------------------------
# the wrapper, on stand-in readers
# ---------------------------------------------------------------------------------------------


def _vol(shape, k):
    return (np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape) * (k + 1)) % 60000


@pytest.fixture
def fake_reader(monkeypatch):
    series = {"one": [_vol((8, 6, 7), 0)], "two": [_vol((4, 6, 7), 1), _vol((4, 6, 7), 2)]}

    def read(path):
        name = os.path.basename(path).split(".")[0]
        return iter(series[name])

    monkeypatch.setattr(bf, "read_series", read)
    return series


def test_wrapper_names_and_tiffs(tmp_path, fake_reader):
    d = tmp_path / "data"
    d.mkdir()
    for n in ("one.nd2", "two.czi", "other.tif"):
        (d / n).write_bytes(b"")
    bf.bioformats_to_tiff_or_zarr_dataset(str(d))
    out = d / "tiffs"
    names = sorted(n for n in os.listdir(out))
    assert names == [
        "one_ch0.tif",
        "one_ch1.tif",
        "two_fov0001_ch0.tif",
        "two_fov0001_ch1.tif",
        "two_fov0002_ch0.tif",
        "two_fov0002_ch1.tif",
    ]
    np.testing.assert_array_equal(read_tiff(str(out / "one_ch1.tif")), fake_reader["one"][0][1::2])
    np.testing.assert_array_equal(
        read_tiff(str(out / "two_fov0002_ch0.tif")), fake_reader["two"][1][0::2]
    )


def test_wrapper_zarr_existing_results_and_overwrite(tmp_path, fake_reader):
    d = tmp_path / "data"
    d.mkdir()
    (d / "one.nd2").write_bytes(b"")
    (d / "z").mkdir()
    bf.bioformats_to_tiff_or_zarr_dataset(
        str(d), result_dir_name="z", save_zarr=True, block_size=(2, 4, 4)
    )
    from petakit5d.io import get_zarr_info

    fn = str(d / "z" / "one_ch0.zarr")
    assert get_zarr_info(fn).block_size == (2, 4, 4)
    np.testing.assert_array_equal(read_zarr(fn), fake_reader["one"][0][0::2])
    # an existing result is kept, overWrite replaces it
    fake_reader["one"][0] = fake_reader["one"][0] + 1
    bf.bioformats_to_tiff_or_zarr_dataset(str(d), result_dir_name="z", save_zarr=True)
    np.testing.assert_array_equal(read_zarr(fn), (fake_reader["one"][0] - 1)[0::2])
    bf.bioformats_to_tiff_or_zarr_dataset(
        str(d), result_dir_name="z", save_zarr=True, over_write=True
    )
    np.testing.assert_array_equal(read_zarr(fn), fake_reader["one"][0][0::2])
    assert sorted(os.listdir(d / "z")) == ["one_ch0.zarr", "one_ch1.zarr"]


def test_matlab_name_converts_the_block_size(tmp_path, fake_reader):
    from petakit5d import matlab
    from petakit5d.io import get_zarr_info

    d = tmp_path / "data"
    d.mkdir()
    (d / "one.nd2").write_bytes(b"")
    matlab.XR_bioformats_to_tiff_or_zarr_wrapper(
        str(d), "saveZarr", True, "blockSize", [4, 5, 2], "resultDirName", "r"
    )
    assert get_zarr_info(str(d / "r" / "one_ch0.zarr")).block_size == (2, 4, 5)


def test_sample_file_legacy_nd2(samples):
    needs("imagecodecs")  # JPEG 2000 frames
    series = list(bf.read_series(str(fs.path("positions"))))
    assert [s.shape for s in series] == [(2, 1040, 1392)] * 5


def test_sample_file_czi(samples):
    needs("czifile")
    (scene,) = bf.read_series(str(fs.path("scenes")))
    assert scene.shape == (63, 512, 672)


def test_sample_file_nd2(samples):
    # an ND2 where nd2 and Bio-Formats differ: nd2 reads one plane (bfopen three)
    (single,) = bf.read_series(str(fs.path("single")))
    assert single.shape == (1, 156, 164)


def test_czi_on_python_3_11_names_the_python_it_needs(monkeypatch):
    # (not the formats extra, which has no CZI reader there)
    with monkeypatch.context() as m:
        m.setattr(sys, "version_info", (3, 11, 9, "final", 0))
        with pytest.raises(ImportError) as e:
            list(bf.read_series("a.czi"))
    assert "CZI files need Python 3.12 or newer" in str(e.value)
    assert "is Python 3.11)" in str(e.value) and "pip install" not in str(e.value)


# ---------------------------------------------------------------------------------------------
# fetching the sample files (formats_samples), against a local server
# ---------------------------------------------------------------------------------------------

GOOD = bytes(range(256)) * 40


@pytest.fixture
def server(monkeypatch):
    """a local HTTP server; ``routes[path] = (body, Content-Length or None, status)``"""
    import hashlib
    import http.server
    import threading

    routes: dict[str, tuple[bytes, int | None, int]] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body, length, status = routes.get(self.path, (b"", None, 404))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body) if length is None else length))
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(fs, "BASE", f"http://127.0.0.1:{httpd.server_port}/")
    sha = hashlib.sha256(GOOD).hexdigest()
    monkeypatch.setattr(fs, "FILES", {"single": ("x/a.nd2", len(GOOD), sha)})
    monkeypatch.setattr(fs, "NOTICES", {"COPYING": "x/COPYING"})
    routes["/x/a.nd2"] = (GOOD, None, 200)
    routes["/x/COPYING"] = (b"license", None, 200)
    yield routes
    httpd.shutdown()
    httpd.server_close()


def _partial_left(folder):
    p = folder / fs.PARTIAL
    return sorted(os.listdir(p)) if p.is_dir() else []


def test_fetch_places_checked_files_only(tmp_path, server):
    assert fs.ensure(tmp_path, timeout=10) == ["single/a.nd2", "COPYING"]
    assert (tmp_path / "single" / "a.nd2").read_bytes() == GOOD
    assert (tmp_path / "COPYING").read_bytes() == b"license"
    assert _partial_left(tmp_path) == []
    assert fs.ensure(tmp_path, timeout=10) == []  # a cache: nothing fetched again


def test_fetch_cut_short_leaves_no_file(tmp_path, server):
    server["/x/a.nd2"] = (GOOD[:1000], len(GOOD), 200)  # the body ends early
    with pytest.raises(OSError, match="1000 of|IncompleteRead"):  # a skip in the tests
        fs.ensure(tmp_path, timeout=10)
    assert not (tmp_path / "single" / "a.nd2").exists()
    assert _partial_left(tmp_path) == []
    server["/x/a.nd2"] = (GOOD, None, 200)  # the next run fetches it
    assert fs.ensure(tmp_path, timeout=10)[0] == "single/a.nd2"


def test_fetch_of_other_bytes_fails_and_leaves_no_file(tmp_path, server):
    server["/x/a.nd2"] = (bytes(len(GOOD)), None, 200)  # an error page of the same length
    with pytest.raises(fs.SampleError, match="other bytes"):
        fs.ensure(tmp_path, timeout=10)
    assert not (tmp_path / "single" / "a.nd2").exists()
    server["/x/a.nd2"] = (GOOD + b"x", None, 200)  # longer than listed
    with pytest.raises(fs.SampleError, match="other bytes"):
        fs.ensure(tmp_path, timeout=10)
    assert not (tmp_path / "single" / "a.nd2").exists()
    assert _partial_left(tmp_path) == []
    server["/x/a.nd2"] = (b"gone", None, 404)
    with pytest.raises(fs.SampleError, match="HTTP 404"):
        fs.ensure(tmp_path, timeout=10)


def test_fetch_ignores_leftovers_and_fills_at_once(tmp_path, server):
    from concurrent.futures import ThreadPoolExecutor

    (tmp_path / fs.PARTIAL).mkdir()
    (tmp_path / fs.PARTIAL / "a.nd2_killedrun").write_bytes(GOOD[:10])  # a killed fill's
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda _: fs.ensure(tmp_path, timeout=10), range(4)))
    assert os.listdir(tmp_path / "single") == ["a.nd2"]
    assert (tmp_path / "single" / "a.nd2").read_bytes() == GOOD


def test_a_placed_file_of_other_bytes_fails(tmp_path, server):
    (tmp_path / "single").mkdir()
    (tmp_path / "single" / "a.nd2").write_bytes(bytes(len(GOOD)))
    with pytest.raises(fs.SampleError, match="delete it"):
        fs.ensure(tmp_path, timeout=10)
    (tmp_path / "single" / "a.nd2").write_bytes(GOOD)
    (tmp_path / "single" / "b.txt").write_bytes(b"")
    with pytest.raises(fs.SampleError, match="other files too"):
        fs.ensure(tmp_path, timeout=10)


def test_missing_notices_only_warn(tmp_path, server):
    server["/x/COPYING"] = (b"", None, 404)
    with pytest.warns(UserWarning, match="COPYING could not be fetched"):
        assert fs.ensure(tmp_path, timeout=10) == ["single/a.nd2"]
