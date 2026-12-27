"""Specs: one declaration, three ways in (snake_case, MATLAB names, command-line strings)."""

from __future__ import annotations

import pytest

from petakit5d.core.paths import slash_path
from petakit5d.params import (
    Cell,
    MArray,
    MatlabArgumentError,
    MString,
    Param,
    Registry,
    RegistryError,
    snake_name,
)
from petakit5d.params.spec import validator_alternatives
from petakit5d.params.values import describe

ROOT = "/mnt/projects/embryo_2024"


@pytest.mark.parametrize(
    ("matlab", "py"),
    [
        ("xyPixelSize", "xy_pixel_size"),
        ("DSRDirName", "dsr_dir_name"),
        ("save16bit", "save_16bit"),
        ("save3DStack", "save_3d_stack"),
        ("parseCluster", "parse_cluster"),
        ("FFCorrection", "ff_correction"),
        ("FFImagePaths", "ff_image_paths"),
        ("GPUJob", "gpu_job"),
        ("useGPU", "use_gpu"),
        ("OTFCumThresh", "otf_cum_thresh"),
        ("dz", "dz"),
        ("dzPSF", "dz_psf"),
        ("RLMethod", "rl_method"),
        ("Overwrite", "overwrite"),
        ("zarrSubSize", "zarr_sub_size"),
        ("BKRemoval", "bk_removal"),
        ("IOScan", "io_scan"),
        ("stitchMIP", "stitch_mip"),
        ("tileOutBbox", "tile_out_bbox"),
        ("xcorrDownsample", "xcorr_downsample"),
        ("Decon", "decon"),
        ("XR_crop_dataset", "xr_crop_dataset"),
    ],
)
def test_snake_name(matlab, py):
    assert snake_name(matlab) == py


# -- the worked example: XR_crop_dataset three ways ------------------------------------------


def test_three_ways_give_the_same_call(sample_crop):
    spec = sample_crop.REG.find("XR_crop_dataset")
    # MATLAB's box [ymin xmin zmin ymax xmax zmax] and batch [y x z]; Python's (z, y, x) forms
    mbox = [2, 3, 4, 100, 200, 50]
    a = sample_crop.crop_dataset(
        ROOT,
        (3, 1, 2, 50, 100, 200),
        batch_size=[64, 512, 256],
        pad=True,
        channel_patterns=["CamA_ch0"],
    )
    b = spec.call_matlab(
        ROOT, mbox, "BatchSize", [512, 256, 64], "pad", True, ChannelPatterns=["CamA_ch0"]
    )
    c = spec.call_strings(
        [ROOT, "[2,3,4,100,200,50]", "batchsize", "[512,256,64]", "Pad", "true",
         "channelPatterns", "{'CamA_ch0'}"]
    )  # fmt: skip
    import petakit5d.matlab as pm

    assert a == b == c
    assert a["batch_size"] == (64, 512, 256) and a["input_bbox"] == (3, 1, 2, 50, 100, 200)
    assert a["channel_patterns"] == ("CamA_ch0",)
    assert a["result_dir_name"] == "Cropped"
    # values the function gets are canonical: tuples, ints, str
    assert type(c["cpus_per_task"]) is int and type(c["data_paths"]) is str
    with pytest.raises(AttributeError):
        pm.XR_crop_dataset_not_there  # noqa: B018


def test_unknown_and_misspelled_names_are_errors_with_a_suggestion(sample_crop):
    spec = sample_crop.REG.find("XR_crop_dataset")
    with pytest.raises(TypeError, match=r"batch_sise.*Did you mean 'batch_size'\?"):
        sample_crop.crop_dataset(ROOT, [1] * 6, batch_sise=1)
    with pytest.raises(TypeError, match=r"Did you mean 'result_dir_name'\?"):
        sample_crop.crop_dataset(ROOT, [1] * 6, resultDirName="x")
    with pytest.raises(MatlabArgumentError, match=r"'bachSize' is not a recognized.*'batchSize'"):
        spec.call_matlab(ROOT, [1] * 6, "bachSize", [1, 1, 1])
    with pytest.raises(MatlabArgumentError, match="Did you mean 'parseCluster'") as e:
        spec.call_strings([ROOT, "[1]", "parseClustr", "true"])
    assert e.value.identifier == "MATLAB:InputParser:UnmatchedParameter"
    with pytest.raises(MatlabArgumentError) as e:
        spec.call_matlab(ROOT, [1] * 6, "save", True)
    assert e.value.identifier == "MATLAB:InputParser:AmbiguousParameter"
    assert "'save16bit', 'saveZarr'" in str(e.value)


def _loose(**kw):
    """a function whose MATLAB parser keeps unknown names (KeepUnmatched)"""
    from petakit5d.params import Param, Registry

    reg = Registry()

    @reg.register(
        "XR_loose_fake",
        Param("x", "@isnumeric"),
        Param("PixelSize", "@isnumeric"),
        Param("dz", "@isnumeric"),
        keep_unmatched=True,
    )
    def loose(x, *, pixel_size=0.108, dz=0.5):
        return pixel_size, dz

    return reg.find("XR_loose_fake")


@pytest.mark.parametrize("form", ["pairs", "struct", "keywords", "strings"])
def test_unknown_names_are_warned_of_where_matlab_ignores_them(form):
    """(parity row PM1) once a call, with the nearest names; still no error"""
    spec = _loose()
    call = {
        "pairs": lambda: spec.call_matlab(1, "PixleSize", 0.2, "dz", 0.3, "Foo", 1, "Foo", 2),
        "struct": lambda: spec.call_matlab(1, {"PixleSize": 0.2, "dz": 0.3, "Foo": 1}),
        "keywords": lambda: spec.call_matlab(1, PixleSize=0.2, dz=0.3, Foo=1),
        "strings": lambda: spec.call_strings(["1", "PixleSize", "0.2", "dz", "0.3", "Foo", "1"]),
    }[form]
    with pytest.warns(UserWarning) as got:
        assert call() == (0.108, 0.3)
    (w,) = got
    assert w.message.identifier == "petakit5d:params:unknownOption"
    text = "XR_loose_fake has no option 'PixleSize' (nearest: PixelSize), 'Foo': ignored"
    assert text in str(w.message)
    if form != "strings":
        assert w.filename == __file__


def test_known_names_and_their_prefixes_are_not_warned_of(recwarn):
    assert _loose().call_matlab(1, "PixelSiz", 0.2, "DZ", 0.3) == (0.2, 0.3)
    assert [str(w.message) for w in recwarn.list] == []


def test_the_decon_wrapper_warns_of_an_unknown_name():
    from petakit5d.params import REGISTRY

    spec = REGISTRY.find("XR_decon_data_wrapper")
    with pytest.warns(UserWarning, match=r"no option 'deconItr' \(nearest: deconIter\)"):
        spec.bind_matlab(["/data/", "deconItr", 5])


def _unchecked_flags():
    from petakit5d.params import REGISTRY

    # (skewed of the OMW back projector is a required argument: true, false or [])
    every = [(s, p) for s in REGISTRY.specs() for p in s.params
             if isinstance(p.default, bool) or p.py == "skewed"]  # fmt: skip
    return [
        (s, p)
        for s, p in every
        if not (p.validator or p.accepts or p.declaration or p.py == "task_psf")
    ]


def test_text_for_a_flag_without_a_check_is_no_true():
    """(parity row PM2) 'false' counted as true in every registered flag that has no check: the
    command line reads the word, the calls refuse text"""
    from petakit5d.params import ConversionRefusedError
    from petakit5d.params.spec import convert_string, normalize
    from petakit5d.params.values import MArray, MString, to_python

    flags = _unchecked_flags()
    names = {f"{s.matlab_name}.{p.matlab}" for s, p in flags}
    assert {"XR_unmix_channels_zarr.FFCorrection", "XR_runDetection3D.Overwrite",
            "XR_bioformats_to_tiff_or_zarr_wrapper.masterCompute",
            "omw_backprojector_generation.skewed"} <= names  # fmt: skip
    for s, p in flags:
        for text, want in (("false", False), ("true", True), ("0", 0), ("1", 1)):
            assert to_python(normalize(p.take(convert_string(p, text), s.matlab_name))) == want
        # (no value of MATLAB's: not false, as [] would be)
        for text in ("False", "TRUE", "no"):
            with pytest.raises(ConversionRefusedError, match=f"'{p.matlab}' must be true or false"):
                p.take(convert_string(p, text), s.matlab_name)
        with pytest.raises(ConversionRefusedError) as e:
            p.take("false", s.matlab_name)
        assert e.value.identifier == "petakit5d:params:conversionRefused"
        for value in (True, False, 0.0, 1.0, ""):
            assert p.take(value, s.matlab_name) == value
        # (MATLAB's own forms of empty text, '' and "", and of text)
        for value in (MArray.char(""), MArray("char", (1, 0), []), MString("")):
            assert to_python(p.take(value, s.matlab_name)) == ""
        with pytest.raises(ConversionRefusedError, match="not the text 'false'"):
            p.take(MArray.char("false"), s.matlab_name)


def test_the_three_ways_in_treat_the_text_alike(monkeypatch):
    """(parity row PM2) the MATLAB-name layer, pk5d-master, and Python with pk5d"""
    from petakit5d.cli.main import EXIT_USAGE, main
    from petakit5d.params import REGISTRY, ConversionRefusedError
    from petakit5d.tools.unmix import unmix_channels_zarr

    spec = REGISTRY.find("XR_unmix_channels_zarr")
    files, factors = "{'/a.zarr','/b.zarr'}", "[1,0.5]"
    got = spec.bind_strings([files, factors, "FFCorrection", "false"])
    assert got["ff_correction"] is False
    for text in ("false", "true"):
        with pytest.raises(ConversionRefusedError):
            spec.bind_matlab([["/a.zarr", "/b.zarr"], [1, 0.5], "FFCorrection", text])
        with pytest.raises(ConversionRefusedError):
            unmix_channels_zarr(["/a.zarr", "/b.zarr"], [1, 0.5], ff_correction=text)
    # (blanks were None for pk5d-master, and so the default)
    for text in ("   ", "\t"):
        with pytest.raises(ConversionRefusedError):
            spec.bind_strings([files, factors, "FFCorrection", text])
        with pytest.raises(ConversionRefusedError):
            unmix_channels_zarr(["/a.zarr", "/b.zarr"], [1, 0.5], ff_correction=text)
    # (JSON's word is lower case: this is the text "False")
    argv = ["unmix_channels_zarr", '["/a.zarr", "/b.zarr"]', "[1, 0.5]", "--ff-correction"]
    assert main([*argv, "False"]) == EXIT_USAGE


def test_a_flag_that_takes_text_too_says_so():
    from petakit5d.params import REGISTRY

    p = REGISTRY.find("RLdecon").param("task_psf")
    assert not p.bare_flag and p.mcc == "none"
    assert [p.take(v, "RLdecon") for v in (True, "omw")] == [True, "omw"]


def test_a_default_that_decides_itself_can_be_given(sample_crop):
    """None and [] are the port's default where MATLAB has a value: its check doesn't see them"""
    import numpy as np

    from petakit5d.params import Param, Registry

    reg = Registry()

    @reg.register(
        "XR_auto_fake",
        Param("border", "@isvector", convert="size_yxz", matlab_default="[0,0,0]", differs="x"),
        Param("flag", "@islogical", matlab_default="true", differs="x"),
        Param("info", "@isstruct"),
    )
    def auto(*, border=None, flag=None, info=None):
        return border, flag

    spec = reg.find("XR_auto_fake")
    assert spec.call_python(border=None, flag=None) == (None, None)
    for empty in ([], np.zeros((0, 0))):
        assert spec.call_matlab("border", empty, "flag", empty) == (None, None)
    assert spec.call_strings(["border", "[]", "flag", "[]"]) == (None, None)
    assert spec.call_matlab("border", [1, 2, 3])[0] == (3, 1, 2)
    for bad in (("flag", 1), ("flag", ""), ("info", [])):
        with pytest.raises(MatlabArgumentError):
            spec.call_matlab(*bad)


def test_values_are_checked_as_matlab_checks_them(sample_crop):
    spec = sample_crop.REG.find("XR_crop_dataset")
    for bad in (
        lambda: sample_crop.crop_dataset(ROOT, [1] * 6, pad=1),
        lambda: spec.call_matlab(ROOT, [1] * 6, "pad", 1),
        lambda: spec.call_strings([ROOT, "[1]", "pad", "yes"]),
        lambda: spec.call_strings([ROOT, "[1]", "pad", "1"]),
        lambda: spec.call_matlab(ROOT, [1] * 6, "channelPatterns", "CamA_ch0"),
        lambda: spec.call_strings([ROOT, "[1]", "channelPatterns", "CamA_ch0"]),
        lambda: spec.call_matlab(ROOT, "x"),
        lambda: spec.call_matlab(ROOT, [1] * 6, "cpusPerTask", True),
    ):
        with pytest.raises(MatlabArgumentError) as e:
            bad()
        assert e.value.identifier == "MATLAB:InputParser:ArgumentFailedValidation"
    with pytest.raises(MatlabArgumentError, match="must satisfy the function: islogical"):
        spec.call_matlab(ROOT, [1] * 6, "pad", "true")


def test_snake_case_values_are_checked_in_matlabs_form(sample_crop, monkeypatch):
    """The validator sees the value as MATLAB has it: an open end (None) of a box or a range is
    MATLAB's Inf, so @isnumeric passes; the function gets the value as given."""
    from petakit5d.core import arrays

    transposed = []
    monkeypatch.setattr(arrays, "to_matlab", lambda v, **kw: transposed.append(v) or v)
    got = sample_crop.crop_dataset(ROOT, (0, 1, 2, None, 10, None))
    assert got["input_bbox"] == (0, 1, 2, None, 10, None)
    reg = Registry()
    seen = []

    def vol_in(v):
        return v

    def vol_out(v):
        seen.append(v)
        return v

    @reg.register(
        "f_open_ends",
        Param("zRange", "@isnumeric", convert="range1"),
        Param("boxes", "@isnumeric", convert="bboxes"),
        Param("vol", "@isnumeric", convert="volume"),
        Param("other", "@isnumeric", convert=(vol_in, vol_out)),
        Param("pad", "@islogical"),
    )
    def f(z_range=None, *, boxes=None, vol=None, other=None, pad=False):
        return dict(locals())

    got = f((4, None), boxes=((0, 0, 0, 5, None, 7), (1, 2, 3, 4, 5, 6)))
    assert got["z_range"] == (4, None) and got["boxes"][0] == (0, 0, 0, 5, None, 7)
    # image arrays and a function's own conversions are checked as given (not converted)
    import numpy as np

    v = np.zeros((2, 3, 4), np.uint16)
    assert f(vol=v, other=v)["vol"] is v and seen == [] and transposed == []
    # values the kind can't convert are checked as given; failing values still fail
    assert f((1, 2, 3))["z_range"] == (1, 2, 3)
    for bad in (lambda: f(("a", None)), lambda: f(pad=None), lambda: f(boxes=[[None, "x"]])):
        with pytest.raises(MatlabArgumentError) as e:
            bad()
        assert e.value.identifier == "MATLAB:InputParser:ArgumentFailedValidation"


def test_path_objects_are_text(sample_crop, tmp_path):
    """A file name may be a path object (os.PathLike): validators see its text (MATLAB's char)
    and the function gets the text, in lists too; the saved parameters hold the text."""
    from pathlib import PurePosixPath

    spec = sample_crop.REG.find("XR_crop_dataset")
    p = PurePosixPath(ROOT)
    got = sample_crop.crop_dataset(p, [1] * 6)
    assert got["data_paths"] == ROOT and type(got["data_paths"]) is str
    got = sample_crop.crop_dataset([p, tmp_path], [1] * 6)
    # (a path parameter: with '/' on Windows, F10)
    assert got["data_paths"] == (ROOT, slash_path(tmp_path))
    assert spec.call_matlab(p, [1] * 6, "uuid", PurePosixPath("w"))["uuid"] == "w"
    saved = [
        describe(spec.matlab_results({"data_paths": d, "input_bbox": (0,) * 6})["dataPaths"])
        for d in (p, ROOT)
    ]
    assert saved[0] == saved[1]
    # a path is not a number
    with pytest.raises(MatlabArgumentError) as e:
        sample_crop.crop_dataset(ROOT, [1] * 6, cpus_per_task=p)
    assert e.value.identifier == "MATLAB:InputParser:ArgumentFailedValidation"


def test_string_conversions_follow_the_mcc_parser(sample_crop):
    spec = sample_crop.REG.find("XR_crop_dataset")
    got = spec.bind_strings(
        [ROOT, "1 2 3 10 20 30", "lastStartCoords", "[]", "uuid", "abc", "cropType", "{x}"]
    )
    assert got["input_bbox"] == (2, 0, 1, 30, 10, 20)
    assert got["last_start_coords"] is None
    assert got["uuid"] == "abc" and got["crop_type"] == "{x}"  # char: never converted
    got = spec.bind_strings([ROOT, "[1 1 1 10 20 Inf]", "lastStartCoords", "[5 6 7]"])
    assert got["input_bbox"] == (0, 0, 0, None, 10, 20)
    assert got["last_start_coords"] == (6, 4, 5)
    got = spec.bind_strings(["{'/a','/b'}", "[1,2,3,4,5,6]"])
    assert got["data_paths"] == ("/a", "/b")
    got = spec.bind_strings(["[/a]", "[1,2,3,4,5,6]"])
    assert got["data_paths"] == "[/a]"  # ischar || iscell: only a leading { is evaluated
    with pytest.raises(MatlabArgumentError) as e:
        spec.bind_strings([ROOT])
    assert e.value.identifier == "MATLAB:badsubscript"
    with pytest.raises(MatlabArgumentError) as e:
        spec.bind_strings([ROOT, "[1]", "pad"])
    assert e.value.identifier == "MATLAB:InputParser:ParamMissingValue"


def test_integer_classes_keep_their_class_through_the_binding(sample_crop):
    """MATLAB passes an integer class on (str2num('[512, uint16(256)]') is uint16): the function
    gets a NumPy value of that class, and the saved parameters have it too."""
    import numpy as np

    spec = sample_crop.REG.find("XR_crop_dataset")
    box = "[1,1,1,10,20,30]"
    got = spec.bind_strings(
        [ROOT, box, "batchSize", "[512, uint16(256), 64]", "cpusPerTask", "uint8(4)"]
    )
    bs, cpus = got["batch_size"], got["cpus_per_task"]
    assert bs.dtype == np.uint16 and bs.tolist() == [64, 512, 256]  # (z, y, x)
    assert type(cpus) is np.uint8 and cpus == 4
    res = spec.matlab_results(got)
    assert describe(res["batchSize"]) == describe(MArray("uint16", (1, 3), [512, 256, 64]))
    assert describe(res["cpusPerTask"]) == describe(MArray("uint8", (1, 1), [4]))
    got = spec.bind_matlab([ROOT, [1] * 6, "blockSize", MArray("int16", (3, 1), [5, 6, 7])])
    assert got["block_size"].dtype == np.int16 and got["block_size"].tolist() == [7, 5, 6]
    m = spec.bind_matlab([ROOT, [1] * 6, "cpusPerTask", MArray("uint32", (2, 2), [1, 2, 3, 4])])
    assert m["cpus_per_task"].dtype == np.uint32 and m["cpus_per_task"].tolist() == [[1, 3], [2, 4]]
    v = spec.bind_matlab([ROOT, [1] * 6, "cpusPerTask", MArray("int8", (1, 2), [4, -5])])
    assert v["cpus_per_task"].shape == (2,)  # vectors are 1-D, as the tuples of doubles
    # doubles (and empty integer arrays) stay Python values
    got = spec.bind_strings([ROOT, box, "batchSize", "[512, 256, 64]", "blockSize", "uint8([])"])
    assert got["batch_size"] == (64, 512, 256) and got["block_size"] is None


def test_matlab_layer_takes_structs_and_keywords(sample_crop):
    spec = sample_crop.REG.find("XR_crop_dataset")
    got = spec.bind_matlab([ROOT, [1] * 6, {"PAD": True, "uuid": "u"}, "uuid", "v"])
    assert got["pad"] is True and got["uuid"] == "v"
    got = spec.bind_matlab([ROOT, [1] * 6], {"cropTYPE": "center"})
    assert got["crop_type"] == "center"
    got = spec.bind_matlab([ROOT, [1] * 6, MString("uuid"), "w"])
    assert got["uuid"] == "w"
    with pytest.raises(MatlabArgumentError):  # a string scalar is not char (ischar fails)
        spec.bind_matlab([ROOT, [1] * 6, "uuid", MString("w")])


def test_matlab_results_is_ip_results(sample_crop):
    spec = sample_crop.REG.find("XR_crop_dataset")
    out = sample_crop.crop_dataset(
        ROOT, (2, 0, 1, 30, 10, 20), channel_patterns=["CamB_ch0"], batch_size=(8, 16, 32)
    )
    res = spec.matlab_results(out)
    names = list(res)
    assert names == sorted(names, key=str.lower)
    assert names[0] == "batchSize" and "dataPaths" in names
    # MATLAB's values: [y x z] sizes, [ymin xmin zmin ymax xmax zmax] boxes
    assert describe(res["batchSize"]) == describe(MArray("double", (1, 3), [16.0, 32.0, 8.0]))
    assert describe(res["inputBbox"]) == describe(
        MArray("double", (1, 6), [1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    )
    assert isinstance(res["channelPatterns"], Cell) and res["channelPatterns"].shape == (1, 1)
    assert res["lastStartCoords"].shape == (0, 0)
    assert res["uuid"].mclass == "char" and res["uuid"].shape == (0, 0)
    assert res["pad"].mclass == "logical"
    from petakit5d.params import matlab_results

    with pytest.raises(LookupError):
        matlab_results("XR_not_a_function_anywhere", {})


def test_matlab_name_function_object(sample_crop):
    from petakit5d.matlab import MatlabFunction

    spec = sample_crop.REG.find("XR_crop_dataset")
    f = MatlabFunction(spec)
    assert f.__name__ == "XR_crop_dataset"
    assert "batchSize (default: [1024,1024,1024])" in f.__doc__
    assert f(ROOT, [1] * 6, "uuid", "x")["uuid"] == "x"


# -- declarations that do not fit their function ---------------------------------------------


def test_spec_errors():
    reg = Registry()

    @reg.register("f_wrong_name", Param("fooBar", "@isnumeric"))
    def f1(foo=1):
        return foo

    with pytest.raises(RegistryError, match="foo_bar"):
        _ = reg.find("f_wrong_name").params

    @reg.register("f_count", Param("a", "@isnumeric"))
    def f2(a, b):
        return a

    with pytest.raises(RegistryError, match="2 parameters"):
        _ = reg.find("f_count").params

    @reg.register("f_override", Param("lambda", "@isnumeric", py="lambda_"))
    def f3(*, lambda_=1):
        return lambda_

    assert reg.find("f_override").params[0].py == "lambda_"
    with pytest.raises(RegistryError, match="registered twice"):

        @reg.register("f_override", Param("lambda", "@isnumeric", py="lambda_"))
        def f4(*, lambda_=1):
            return lambda_

    with pytest.raises(RegistryError):
        reg.register("bad name")
    with pytest.raises(RegistryError):
        reg.register("f5", "notAParam")  # type: ignore[arg-type]


def test_optional_arguments_take_matlabs_rule():
    reg = Registry()

    @reg.register(
        "f_opt",
        Param("frame", "@(x) ischar(x) || iscell(x)"),
        Param("deconPath", "@(x) ischar(x) || isempty(x)"),
        Param("Overwrite", "@islogical"),
    )
    def f(frame, decon_path="", *, overwrite=False):
        return locals()

    spec = reg.find("f_opt")
    assert spec.call_matlab("a.tif", "out")["decon_path"] == "out"
    # a char optional takes a parameter name too (inputParser does the same)
    with pytest.raises(MatlabArgumentError):
        spec.call_matlab("a.tif", "Overwrite", True)
    assert spec.call_matlab("a.tif", "", "Overwrite", True)["overwrite"] is True
    assert spec.call_strings(["a.tif", "out", "overwrite", "true"])["overwrite"] is True


def test_optional_without_validator_takes_no_text():
    """inputParser reads text in an optional's place as a parameter name when the optional
    has no validator (XR_estimateComputingMemory's steps), and fails for any other text."""
    reg = Registry()

    @reg.register(
        "f_steps",
        Param("filePath", None),
        Param("steps", None),
        Param("imSize", "@isnumeric", convert="size_yxz"),
    )
    def f(file_path, steps=("deskew", "rotate"), *, im_size=None):
        return locals()

    spec = reg.find("f_steps")
    got = spec.call_matlab("", "imSize", [100, 200, 600])
    assert got["steps"] == ("deskew", "rotate") and got["im_size"] == (600, 100, 200)
    assert spec.call_matlab("", "steps", ["deskew"])["steps"] == ("deskew",)
    assert spec.call_matlab("", ["rotate"])["steps"] == ("rotate",)
    with pytest.raises(MatlabArgumentError) as e:
        spec.call_matlab("", "deskew")
    assert e.value.identifier == "MATLAB:InputParser:ArgumentFailedDefaultValidation"
    assert str(e.value) == (
        "The argument 'deskew' is a string scalar or character vector and does not match any "
        "parameter names. It failed validation for the argument 'steps'."
    )


@pytest.mark.parametrize(
    ("validator", "alts"),
    [
        ("@ischar", [{"ischar"}]),
        ("@(x) ischar(x) || iscell(x)", [{"ischar"}, {"iscell"}]),
        ("@(x) isnumeric(x) && numel(x) == 3", [{"isnumeric"}]),
        ("@(x) isempty(x) || isa(x, 'function_handle')", [{"isempty"}, {"function_handle"}]),
        ("@(x) any(strcmpi(x, {'a', 'b'}))", None),
        ("@myCheck", None),
        ("(1, :) {mustBeNumeric}", [{"isnumeric"}]),
        ("(1, 1) logical", [{"islogical"}, {"isnumeric"}]),
        ("char", [{"ischar"}, {"isstring"}]),
        (None, None),
    ],
)
def test_validator_alternatives(validator, alts):
    got = validator_alternatives(validator)
    assert (None if got is None else [set(a) for a in got]) == alts


def test_python_values_against_matlab_predicates():
    import numpy as np

    from petakit5d.params.spec import _pred

    assert _pred("isnumeric", 1) and not _pred("isnumeric", True)
    assert _pred("isnumeric", None) and _pred("isempty", None)
    assert _pred("isnumeric", (1, 2.5)) and not _pred("isnumeric", ("a",))
    assert _pred("islogical", (True, False)) and not _pred("islogical", (1, 0))
    assert _pred("iscell", ("a", 1)) and _pred("iscell", [])
    assert _pred("ischar", "") and not _pred("ischar", MString("a"))
    assert _pred("isnumeric", np.zeros((2, 2, 2), dtype=np.uint16))
    assert _pred("islogical", np.array([True]))
    assert _pred("isscalar", 5) and not _pred("isscalar", (1, 2))
    assert _pred("isvector", (1, 2)) and not _pred("isvector", ((1, 2), (3, 4)))
    assert _pred("isstruct", {"a": 1}) and _pred("function_handle", len)
    assert _pred("isnumeric", MArray("uint8", (1, 1), [1]))


def test_an_int_beyond_the_doubles_is_inf_for_every_registered_check():
    """MATLAB reads such a literal as Inf: every registered parameter's check and take give the
    registry's own error where MATLAB's check fails on Inf, or take it as Inf (never Python's
    OverflowError, never the int itself)"""
    import math

    from petakit5d.params import REGISTRY
    from petakit5d.params import values as V

    assert V.double(10**400) == math.inf and V.double(-(10**400)) == -math.inf
    assert V.from_python([1, 10**400]).data == [1.0, math.inf]
    assert V.huge_as_inf([1, (10**400, -(10**400))]) == [1, (math.inf, -math.inf)]
    REGISTRY.load_all()
    n = taken = 0
    odd = []
    for fs in REGISTRY.specs():
        for p in fs.params:
            for v in (10**400, -(10**400), [1, 10**400], [[10**400, 2], [3, 4]]):
                for how in ("check", "take"):
                    n += 1
                    try:
                        if how == "check":
                            p.check(v, fs.matlab_name)
                        else:
                            got = p.take(v, fs.matlab_name, 1)
                            # taken: the function gets MATLAB's Inf, not the int no check saw
                            if V._huge(got):
                                odd.append((fs.matlab_name, p.matlab, repr(v)[:20], "passed on"))
                            else:
                                taken += 1
                    except MatlabArgumentError:
                        pass
                    except Exception as e:  # noqa: BLE001
                        odd.append((fs.matlab_name, p.matlab, repr(v)[:20], how, repr(e)[:60]))
    assert n > 10000 and taken > 100
    assert not odd, odd[:10]


def test_the_binders_give_a_huge_int_as_inf():
    """the snake_case wrappers' binder and MATLAB-style optional positionals: an int beyond the
    doubles reaches the function as MATLAB's Inf, or the registry's error is raised (every
    name-value parameter of the functions without required arguments; the first optional
    positional of those with at most one)"""
    from petakit5d.params import REGISTRY
    from petakit5d.params import values as V

    REGISTRY.load_all()
    odd, bound, opt = [], 0, 0
    for fs in REGISTRY.specs():
        nreq = sum(p.kind == "required" for p in fs.params)
        first = next((p for p in fs.params if p.kind == "optional"), None)
        if nreq <= 1 and first is not None and first.declaration is None:
            try:
                got = fs.bind_matlab([1.0] * nreq + [10**400])
            except (MatlabArgumentError, TypeError, ValueError):
                got = None
            if got is not None:
                opt += 1
                if V._huge(got.get(first.py)):
                    odd.append((fs.matlab_name, first.py, "bind_matlab optional gives the int"))
        if nreq:
            continue
        for p in fs.params:
            if p.kind != "parameter" or p.python_only:
                continue
            for v in (10**400, [1, -(10**400)]):
                try:
                    got = fs.bind_python((), {p.py: v})
                except MatlabArgumentError:
                    continue
                except Exception as e:  # noqa: BLE001
                    odd.append((fs.matlab_name, p.py, "bind_python", repr(e)[:60]))
                    continue
                bound += 1
                if V._huge(got.get(p.py)):
                    odd.append((fs.matlab_name, p.py, "bind_python gives the int"))
    assert bound >= 30 and opt >= 3, (bound, opt)
    assert not odd, odd[:10]
