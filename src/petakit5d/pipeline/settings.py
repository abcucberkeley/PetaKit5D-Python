"""Setting files of a microscope acquisition (``<name>_Settings.txt``).

=================================  ==============================
``parse_setting_files``            XR_parseSettingFiles
``parse_image_setting_files``      XR_parseSettingFiles_wrapper
=================================  ==============================

A setting file gives the X stage (``X Stage Offset, ...``, stage scans) or XZ stage
(``XZ Stage Offset, ...``, sample scans with the objective) offset, interval in um and the
number of excitation pixels on one tab-separated line; the sign of the interval decides
whether the z stack is flipped. Results are dicts with MATLAB's field names (``stageOff``,
``StageInterval``, ``numExiciation``), values as ``str2double`` reads them.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from petakit5d.core.dtypes import NAN
from petakit5d.core.paths import fileparts, matlab_sort_key
from petakit5d.core.text import sprintf, str2double
from petakit5d.pipeline.filenames import (
    MatlabError,
    _warn,
    matlab_regex,
    parse_filename_fields,
    regexp_names,
)

if TYPE_CHECKING:
    from petakit5d.jobs.files import Looks

__all__ = ["parse_image_setting_files", "parse_setting_files"]

FIELDS = ("stageOff", "StageInterval", "numExiciation")

# XR_parseSettingFiles's expressions, as MATLAB writes them (regexpi; translated by
# matlab_regex: '.' also matches a newline or a tab)
STAGE_LINE = (
    r"\n(XZ? +Stage Offset, Interval \(um\), # of Pixels for Excitation \(0\) :"
    r"\t\d\t-?\d*?.?\d+\t\d+)\n"
)
STAGE_FIELDS = r"(?<stageOff>\d+)\t(?<interval>-?\d*?.?\d+)\t(?<numExiciation>\d+)"
MAX_LINES = 100
_EOL = re.compile(r"\r\n|\r|\n")  # fgetl's line ends


def _fgetl_lines(fn: str) -> list[str]:
    """The lines parseSingleSettingFile keeps: ``fgetl`` until the end of the file (-1) or the
    100th line; fgetl ends a line at ``\\n``, ``\\r\\n`` or ``\\r`` and returns it without its end.
    """
    try:
        if os.path.isdir(fn):
            raise OSError(fn)
        with open(fn, "rb") as fh:
            data = fh.read()
    except OSError:
        raise MatlabError(
            "Invalid file identifier. Use fopen to generate a valid file identifier.",
            "MATLAB:FileIO:InvalidFid",
        ) from None
    text = data.decode("utf-8", errors="replace")
    lines: list[str] = []
    pos, n = 0, len(text)
    while len(lines) < MAX_LINES and pos < n:
        m = _EOL.search(text, pos)
        if m is None:
            lines.append(text[pos:])
            break
        lines.append(text[pos : m.start()])
        pos = m.end()
    return lines


def _parse_single_setting_file(fn: str) -> dict:
    # each line ends with a newline (the stage line can also be the last one)
    allline = "\n".join(_fgetl_lines(fn)) + "\n"
    m = matlab_regex(STAGE_LINE, True).search(allline)
    if m is None:
        # str{1}{1} of no match
        raise MatlabError(
            "Index exceeds the number of array elements. Index must not exceed 0.",
            "MATLAB:badsubscript",
        )
    tmp = regexp_names(m.group(1), matlab_regex(STAGE_FIELDS, True))
    if not tmp:
        raise MatlabError("Not enough input arguments.", "MATLAB:minrhs")
    if len(tmp) > 1:
        # str2double of a comma-separated list of several matches
        raise MatlabError("Too many input arguments.", "MATLAB:TooManyInputs")
    t = tmp[0]
    return {
        "stageOff": str2double(t["stageOff"]),
        "StageInterval": str2double(t["interval"]),
        "numExiciation": str2double(t["numExiciation"]),
    }


def parse_setting_files(setting_filenames: Sequence[str]) -> list[dict]:
    """The stage offset, interval and excitation pixels of each setting file.

    One dict per file. As in MATLAB: a missing file is skipped with a warning that names
    it; its entry gets None values when a later file is read (and no entry when none is).
    A file without the stage line fails.
    """
    return _parse_setting_files(setting_filenames)


def _being_written(fn: str, looks: Looks, states: dict[str, tuple[float, float]]) -> bool:
    """whether a file was changed less than files.LATE_FILE_TIME ago (``looks``: of the run);
    ``states`` gets its time and size (NaN: gone)"""
    from petakit5d.jobs import files

    try:
        st = files.opened_stat(fn)
    except OSError:  # (gone since it was read: the next look finds what is there)
        states[fn] = math.nan, math.nan
        return True
    states[fn] = st.st_mtime, float(st.st_size)
    age = looks.age(fn, *states[fn], time.time())
    return not age * 60 >= files.LATE_FILE_TIME  # (NaN: gone, too)


def _parse_setting_files(
    setting_filenames: Sequence[str],
    looks: Looks | None = None,
    unfinished: dict[str, tuple[float, float]] | None = None,
    read_before: Collection[str] = (),
) -> list[dict]:
    """``parse_setting_files``. ``looks`` (a streaming run's): a file that can't be parsed and may
    still be written (``_being_written``) gets NaN values, and ``unfinished`` its time and size.
    ``read_before``: files whose values the caller has already: NaN where they can't be read"""
    from petakit5d.jobs.files import batch_file_exist

    setting_filenames = list(setting_filenames)
    exists = batch_file_exist(setting_filenames)
    info: list[dict] = []
    unfinished = {} if unfinished is None else unfinished
    for i, fn in enumerate(setting_filenames):
        if not exists[i] and fn not in read_before:
            _warn(f"Setting file {fn} does not exist, skip it.")
            continue
        try:
            s = _parse_single_setting_file(fn)
        except MatlabError as err:
            if fn not in read_before:
                if looks is None:
                    raise
                if not _being_written(fn, looks, unfinished):
                    raise MatlabError(f"{err} (The setting file {fn}.)", err.identifier) from err
            s = dict(NAN_INFO)
        else:
            if looks is not None:
                looks.let_go(fn)
        while len(info) <= i:
            info.append(dict.fromkeys(FIELDS))
        info[i].update(s)
    return info


def _warn_changing(states: dict[str, tuple[float, float]], looks: Looks) -> None:
    """names, once, the setting files that keep changing while images wait for them (``states``:
    their times and sizes)"""
    from petakit5d.jobs.files import LATE_FILE_TIME

    minutes = LATE_FILE_TIME / 60
    until = (
        "an image waits until its setting file can be read (one that can't be read and has "
        f"stayed the same for {minutes:g} minutes is an error)"
    )
    # (a setting file is written at once: one that grows for minutes is named too)
    looks.warn_held(
        list(states), list(states.values()), minutes, time.time(), until, growing_too=True
    )


STEP_TOLERANCE = 0.01  # the stage steps this near (relative) are the same


def _setting_file_of(image: str) -> str | None:
    """the setting file of one image file by parse_image_setting_files's rule, looked for once"""
    folder, stem, _ = fileparts(image)
    names = [stem]
    t = parse_filename_fields([stem])[0]
    if t is not None:
        base = f"{t['prefix']}Scan_Iter_{t['Iter']}"
        names += [f"{base}_{t['x']}x_{t['y']}y_{t['z']}z_{t['t']}t", base]
    paths = (f"{folder}/{x}_Settings.txt" for x in names)
    return next((p for p in paths if os.path.isfile(p)), None)


def warn_of_stage_step(
    image: str, dz: Any, flip_zstack: Any = None, parse_setting_file: Any = False
) -> None:
    """Warn when the setting file of ``image`` (a dataset's first, of a stage scan) contradicts
    the call: a stage interval that is not ``dz``, or, unless the setting files decide the flip
    (parse_setting_file) or it doesn't matter (``flip_zstack`` None), a direction that is not
    ``flip_zstack``'s. Not MATLAB's (parity row PL6): only a warning, and none without a setting
    file, or with one that can't be read. Reads at most that one file."""
    try:
        fn = _setting_file_of(image)
        if fn is None:
            return
        step = float(_parse_single_setting_file(fn)["StageInterval"])
        want = float(np.asarray(dz, dtype=np.float64).ravel()[0])
    except Exception:
        return
    if not (np.isfinite(step) and np.isfinite(want)) or step == 0:
        return
    said = []
    if abs(abs(step) - abs(want)) > STEP_TOLERANCE * abs(step):
        said.append(f"its stage interval is {abs(step):g} um, and dz is {want:g} (dz sets it)")
    if flip_zstack is not None and not bool(np.any(parse_setting_file)):
        flip = bool(np.any(flip_zstack))
        if flip != (step < 0):
            way = "negative" if step < 0 else "positive"
            said.append(
                f"its stage interval is {way}, and flip_zstack is {flip} (flip_zstack sets it, "
                "parse_setting_file=True takes it from the setting files)"
            )
    if said:
        _warn(
            f"The setting file of {image} contradicts the call: {'; '.join(said)}. The call's "
            "values are used.",
            "petakit5d:pipeline:settingFileDiffers",
        )


NAN_INFO = {"stageOff": NAN, "StageInterval": NAN, "numExiciation": NAN}


def parse_image_setting_files(image_filenames: Sequence[str]) -> list[dict]:
    """The setting file values of each image file (XR_parseSettingFiles_wrapper).

    Partial volume files (``_part<digits>.tif``) are left out first. An image's setting file
    is ``<name>_Settings.txt``, else ``<prefix>Scan_Iter_<iter>_<x>x_<y>y_<z>z_<t>t_Settings.txt``,
    else ``<prefix>Scan_Iter_<iter>_Settings.txt``, from the fields of its tile name (no such
    files for a name that matches no grammar). Each setting file is read once. Images
    without a setting file get NaN values, with one warning that names them.
    """
    image_filenames, out, found = _image_settings(image_filenames)
    missing = [f for f, ok in zip(image_filenames, found, strict=True) if not ok]
    if missing:
        _warn(f"No setting file found for {', '.join(missing)}, its setting values are NaN.")
    return out


def _scan_groups(image: str) -> tuple[tuple, tuple] | None:
    """what the tiles of one time point and channel share, and all files of the channel: their
    folder and fields of their names (None for a name that matches no grammar)"""
    folder, stem, _ = fileparts(image)
    t = parse_filename_fields([stem])[0]
    if t is None:
        return None
    channel = (folder, *(t.get(k) for k in ("prefix", "Cam", "ch")))
    return (*channel, t["Iter"], t["stack"]), channel


def scan_directions(
    images: Sequence[str],
    flips: Sequence[bool | None] | None = None,
    looks: Looks | None = None,
    known: dict[str, float] | None = None,
) -> dict:
    """The scan directions (flipped or not) that the setting files of images give, by time point
    and channel and by channel (``_scan_groups``). ``flips``: each image's where they were read
    already (None: it has no setting file). ``looks`` and ``known``: as for ``scan_flips``, whose
    images that wait say nothing here"""
    if flips is None:
        images, info, _ = _image_settings(images, looks, known=known)
        flips = [_flip_of(x) for x in _steps_of(images, info, known)]
    found: dict[tuple, set[bool]] = {}
    for f, flip in zip(images, flips, strict=True):
        for g in () if flip is None else _scan_groups(f) or ():
            found.setdefault(g, set()).add(flip)
    return found


def _steps_of(
    images: Sequence[str], info: Sequence[dict], known: dict[str, float] | None
) -> list[float | None]:
    """the images' stage intervals: of their setting files, else ``known``, which gets the former"""
    steps = [s["StageInterval"] for s in info]
    if known is None:
        return steps
    known.update((f, x) for f, x in zip(images, steps, strict=True) if _flip_of(x) is not None)
    return [known.get(f) for f in images]


def _flip_of(step: float | None) -> bool | None:
    # (None: a setting file that went before it was read)
    return None if step is None or np.isnan(step) else bool(step < 0)


SCAN_SOURCES = (
    "as the other tiles of the time point and channel",
    "as the other files of the channel",
    "as flip_zstack says",
)


def scan_flips(
    image_filenames: Sequence[str],
    flip_zstack: bool,
    said: set[str] | None = None,
    *,
    known: dict[str, float] | None = None,
    dataset: Callable[[], dict] | None = None,
    looks: Looks | None = None,
    waiting: list[str] | None = None,
) -> np.ndarray:
    """Whether each image's z stack is flipped, by its setting file: a negative stage interval. An
    image without a setting file goes as the others of its time point and channel where all that
    have one agree, else as ``flip_zstack``; if that is off and none of its time point has one, it
    is flipped, too, where all other files of its channel in the folder are. One warning names it
    (not again for those in ``said``, which gets them). MATLAB's pipeline and stitching take it as
    not flipped (parity row PL8). Partial volume files are left out, as in
    ``parse_image_setting_files``.

    known: the stage intervals read at earlier looks, by image: one holds when its setting file is
    gone, can't be seen or can't be read later (without a wait or an error, however old the file).
    dataset: gives the ``scan_directions`` of the whole dataset (default: those of the images)
    looks: those of a streaming run, where a setting file can be seen while it is written: with one
    that can't be parsed and was changed less than files.LATE_FILE_TIME ago an image has no
    direction yet, nor has one without a setting file of the same time point and channel, which
    goes as that one. No guess or warning is made for them: ``waiting`` gets their names, for the
    caller to leave them for a later look, and the result is without them (without ``looks``, and
    once the file is older, its error is raised, as MATLAB's)"""
    held: dict[str, tuple[str, tuple[float, float]]] = {}
    images, info, _ = _image_settings(image_filenames, looks, held, known)
    own = [_flip_of(x) for x in _steps_of(images, info, known)]
    if looks is not None and held:
        unknown = [f for f, v in zip(images, own, strict=True) if v is None]
        wait = set(unknown).intersection(held)
        _warn_changing(dict(held[f] for f in unknown if f in held), looks)
        points = {g[0] for g in map(_scan_groups, wait) if g}
        wait |= {f for f in unknown if (g := _scan_groups(f)) and g[0] in points}
        if waiting is not None:
            waiting += [f for f in images if f in wait]
        own = [v for f, v in zip(images, own, strict=True) if f not in wait]
        images = [f for f in images if f not in wait]
    flips = np.array([bool(v) for v in own], dtype=bool)
    none = [i for i, v in enumerate(own) if v is None]
    if not none:
        return flips
    here = scan_directions(images, own)
    # (by the source and the direction: the files to name)
    named: dict[tuple[int, bool], list[str]] = {}
    said = set() if said is None else said
    for i in none:
        point, channel = _scan_groups(images[i]) or ((), ())
        source, others = 0, here.get(point, set())
        if len(others) != 1:
            source, flip = 2, bool(flip_zstack)
            if not flip and point and not others:
                all_files = here if dataset is None else dataset()
                if all_files.get(channel) == {True}:
                    source, flip = 1, True
            others = {flip}
        flips[i] = next(iter(others))
        if images[i] not in said:
            said.add(images[i])
            named.setdefault((source, bool(flips[i])), []).append(images[i])
    if named:
        from petakit5d.jobs.files import name_some

        parts = [
            f"{name_some(fs)}: {'flipped' if flip else 'not flipped'}, {SCAN_SOURCES[source]}"
            for (source, flip), fs in named.items()
        ]
        # (where MATLAB warns, too, without an identifier)
        _warn(f"No setting file found for {'; '.join(parts)}.")
    return flips


def _image_settings(
    image_filenames: Sequence[str],
    looks: Looks | None = None,
    held: dict[str, tuple[str, tuple[float, float]]] | None = None,
    known: dict[str, float] | None = None,
) -> tuple[list[str], list[dict], list[bool]]:
    """``parse_image_setting_files`` without its warning: the images less the partial volume files,
    their values, and whether each has a setting file. ``held`` gets the images whose setting file
    is still being written (``looks``), with that file, its time and size. ``known``: a file that
    can't be read gives NaN values where the intervals of all its images are in it"""
    from petakit5d.jobs.files import batch_file_exist, exist

    rx = matlab_regex(r"^(?!.*_part[0-9]*.tif).*$")
    image_filenames = [f for f in image_filenames if rx.search(f)]
    parts = [fileparts(f) for f in image_filenames]
    pathstrs = [p[0] for p in parts]
    fsnames = [p[1] for p in parts]
    sfns = [f"{p}/{s}_Settings.txt" for p, s in zip(pathstrs, fsnames, strict=True)]
    sfns_exist = batch_file_exist(sfns)

    tmp: list[dict[str, str] | None] = []
    sfns_1: list[str] = []
    sfns_1_exist: list[bool] = []
    if not all(sfns_exist):
        tmp = parse_filename_fields(fsnames)
        sfns_1 = [
            ""
            if t is None
            else sprintf(
                "%s/%sScan_Iter_%s_%sx_%sy_%sz_%st_Settings.txt",
                pathstrs[x],
                *(t[k] for k in ("prefix", "Iter", "x", "y", "z", "t")),
            )
            for x, t in enumerate(tmp)
        ]
        matched = [x for x, t in enumerate(tmp) if t is not None]
        sfns_1_exist = [False] * len(fsnames)
        for x, e in zip(matched, batch_file_exist([sfns_1[x] for x in matched]), strict=True):
            sfns_1_exist[x] = e

    sfn_cell: list[str | None] = [None] * len(image_filenames)
    for i in range(len(image_filenames)):
        if sfns_exist[i]:
            sfn_cell[i] = sfns[i]
            continue
        if sfns_1_exist[i]:
            sfn_cell[i] = sfns_1[i]
            continue
        t = tmp[i]
        if t is None:
            continue
        sfn_2 = sprintf("%s/%sScan_Iter_%s_Settings.txt", pathstrs[i], t["prefix"], t["Iter"])
        if exist(sfn_2):
            sfn_cell[i] = sfn_2

    uniq = sorted({s for s in sfn_cell if s is not None}, key=matlab_sort_key)
    index = {s: k for k, s in enumerate(uniq)}
    if looks is None and not known:
        uniq_info = parse_setting_files(uniq)
    else:
        unfinished: dict[str, tuple[float, float]] = {}
        known = known or {}
        needed = {s for f, s in zip(image_filenames, sfn_cell, strict=True) if f not in known}
        uniq_info = _parse_setting_files(uniq, looks, unfinished, set(uniq) - needed)
        if held is not None:
            for f, s in zip(image_filenames, sfn_cell, strict=True):
                if s in unfinished:
                    held[f] = s, unfinished[s]
    out = []
    for s in sfn_cell:
        if s is None:
            out.append(dict(NAN_INFO))
            continue
        k = index[s]
        if k >= len(uniq_info):
            raise MatlabError(
                "Index exceeds the number of array elements. Index must not exceed "
                f"{len(uniq_info)}.",
                "MATLAB:badsubscript",
            )
        out.append(dict(uniq_info[k]))
    return image_filenames, out, [s is not None for s in sfn_cell]
