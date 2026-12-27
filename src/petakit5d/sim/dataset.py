"""Dataset wrappers of ``third_parties/sim3D``: SIM reconstruction (``simRecon_data_wrapper``),
deskewing of phases (``deskewPhases_data_wrapper``) and rotation (``Rotate3D_data_wrapper``) of
every tiff file of the datasets that matches a channel pattern, one task per file through the
job framework (``petakit5d.jobs.run_tasks``), retried once when not every task finished.

The tasks get their values as MATLAB's function strings give them (``%.10f`` text, booleans as
``true``/``false``) and only the parameters the strings name: ``simRecon_data_wrapper`` passes
``lattice_period``, ``phase_step``, ``norders``, ``nphases``, ``overlap``, ``chunk_size``,
``edge_taper``, ``edge_taper_val``, ``perdecomp``, ``use_gpu``, ``ds`` and ``background`` (the
other values of the wrapper are not used: MATLAB's quirk). Results go to ``<path>/sim_recon/``,
``<path>/DS/`` (``DSR`` with ``rotate``) and ``<path>/Rotated/``.

The wrappers are kept as MATLAB wrote them and not extended: a parameter a wrapper does not pass
on and that changes the files it makes (the optics, the voxel sizes, ``overwrite``,
``save_16bit`` and the others its table marks "refused off its default") is refused when it is
given a value other than its default (``SimError``, ``petakit5d:sim:parameterNotPassed``, naming
them), where MATLAB's wrapper would run every file with the default and say nothing
(``docs/parity/sim.md``, R7). The job settings it does not pass on (``uuid``, ``maxTrialNum``,
...) are accepted; ``cpus_per_task``, which the wrappers set themselves, is warned about off its
default (``petakit5d:sim:parameterNotUsed``), as is ``job_log_dir``, which they make but do not
pass to the job framework. Results whose chunks failed (left 0, as MATLAB publishes them) are
named in one warning after each pattern (``petakit5d:sim:chunksFailed``), from the
``<name>_recon_failed_chunks.txt`` files ``sim_recon_file`` writes beside them.

MATLAB's three wrappers fail in today's MATLAB tree, because they still pass ``cpuOnlyNodes``,
which the job framework no longer takes (``MATLAB:InputParser:UnmatchedParameter``); the port
runs them as they were written, GPU tasks as GPU jobs. What a job asks Slurm for (MATLAB's
site-specific ``SlurmParam``) comes from the cluster configuration files, which are the port's
parameters here: ``config_file``, and for the GPU jobs ``gpu_config_file`` (``_job_config``; parity
row R9). The files of a call share the OTF of the last PSF (``sim._call``).
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from petakit5d.params import Param, register

__all__ = ["deskew_phases_dataset", "rotate_3d_dataset", "sim_recon_dataset"]


def _paths(data_paths) -> list[str]:
    if isinstance(data_paths, (str, os.PathLike)):
        return [os.fspath(data_paths)]
    return [os.fspath(p) for p in data_paths]


def _patterns(p) -> list[str]:
    return [p] if isinstance(p, str) else list(p)


def _files(folder: str, pattern: str) -> list[str]:
    """``dir([folder filesep '*' pattern '*.tif'])``: names in MATLAB's order"""
    from petakit5d.core.paths import matlab_dir

    return [e.name for e in matlab_dir(f"{folder}/*{pattern}*.tif")]


def _job_log_dir(job_log_dir: str, data_path: str, *, group: bool) -> str:
    """the job log folder, or ``<data path>/job_logs`` (with MATLAB's warning) without one"""
    if os.path.isdir(job_log_dir):
        return job_log_dir
    from petakit5d.core.text import sprintf
    from petakit5d.sim.recon import SimWarning

    warnings.warn(
        SimWarning(
            sprintf(
                "The job log directory does not exist, use %s/job_logs as job log directory.",
                data_path,
            )
        ),
        stacklevel=3,
    )
    d = f"{data_path}/job_logs"
    if not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
        if group:
            from petakit5d.io.tiff import group_writable

            group_writable(d)
    return d


def _same(value: Any, default: Any) -> bool:
    """whether a parameter's value is its default (None: [] or empty too; text by text; numbers
    and logical values by value, element by element)"""
    if default is None:
        return value is None or (not isinstance(value, str) and np.size(value) == 0)
    if isinstance(default, str):
        return isinstance(value, str) and value == default
    if value is None or isinstance(value, str):
        return False
    try:
        a = np.asarray(value, dtype=np.float64).ravel()
        b = np.asarray(default, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return False
    return a.shape == b.shape and bool(np.array_equal(a, b))


def refuse_not_passed(
    fn: Any,
    given: dict[str, Any],
    names: Sequence[str],
    used_by: tuple[str, frozenset] = ("", frozenset()),
) -> None:
    """``SimError`` (``petakit5d:sim:parameterNotPassed``) naming the parameters of ``names``
    (those that change the files a call makes) that ``given`` (the call's values) sets to other
    values than ``fn``'s defaults: the wrapper cannot pass them on to its tasks, and MATLAB's
    would use the defaults silently. ``used_by``: a function that takes some of them, named in
    the message for those"""
    import inspect

    from petakit5d.sim.recon import SimError

    sig = inspect.signature(fn).parameters
    off = [n for n in names if not _same(given[n], sig[n].default)]
    if off:
        other, takes = used_by
        hint = [n for n in off if n in takes]
        raise SimError(
            f"{fn.__name__}: {', '.join(off)} {'is' if len(off) == 1 else 'are'} not passed on "
            "to its tasks (MATLAB's wrapper would use the default); leave "
            f"{'it' if len(off) == 1 else 'them'} at the default"
            + (f" (the file function {other} takes {', '.join(hint)})" if hint else ""),
            "petakit5d:sim:parameterNotPassed",
        )


def warn_not_used(fn: Any, given: dict[str, Any], names: Sequence[str]) -> None:
    """``SimWarning`` (``petakit5d:sim:parameterNotUsed``) for the job settings of ``names``
    that ``given`` sets off ``fn``'s defaults and that the wrapper does not apply as given"""
    import inspect

    from petakit5d.sim.recon import SimWarning

    sig = inspect.signature(fn).parameters
    off = [n for n in names if not _same(given[n], sig[n].default)]
    if off:
        warnings.warn(
            SimWarning(
                f"{fn.__name__}: {', '.join(off)} {'is' if len(off) == 1 else 'are'} not passed "
                "to the job framework (the wrapper sets its tasks' jobs itself, as MATLAB's does)",
                "petakit5d:sim:parameterNotUsed",
            ),
            stacklevel=3,
        )


def _f10(v: float) -> float:
    """a value through ``%.10f`` text"""
    from petakit5d.core.text import through_text

    return float(through_text(float(v), "%.10f"))


def _job_config(use_gpu: Any, parse_cluster: Any, config_file: Any, gpu_config_file: Any) -> str:
    """The config file of the reconstructions' jobs. GPU jobs: ``decon_dataset``'s choice
    (``jobs.config.gpu_config``: gpu_config_file, the environment's GPU file, config_file if it asks
    for a GPU); where that is none, the CPU jobs' file all the same: its partition and memory are
    right for jobs that then run on the CPU, and a site can add a GPU by itself. The framework warns
    of GPU jobs that ask for no GPU (``petakit5d:jobs:noGPURequest``)."""
    config_file = os.fspath(config_file) if config_file else ""
    if not (use_gpu and parse_cluster):
        return config_file
    from petakit5d.jobs.config import default_config_file, gpu_config

    return gpu_config(gpu_config_file, config_file) or config_file or default_config_file()


def _run(
    inputs,
    outputs,
    tasks,
    *,
    use_gpu: bool,
    cpus_per_task: float,
    task_batch_num: float,
    master_compute: bool,
    parse_cluster: bool,
    job_log_dir: str | None = None,
    config_file: str = "",
    said: list[bool] | None = None,
) -> list[bool]:
    """the tasks of one pattern, tried again once; ``said``: ``sim._call.one_call``'s"""
    from petakit5d.jobs import framework
    from petakit5d.sim._call import one_call

    kw: dict[str, Any] = {
        "cpus_per_task": cpus_per_task,
        "max_job_num": math.inf,
        "task_batch_num": task_batch_num,
        "master_compute": master_compute,
        "parse_cluster": parse_cluster,
        "gpu_job": bool(use_gpu),
        "gpu_num": 1 if use_gpu else 0,
        "config_file": os.fspath(config_file) if config_file else "",
    }
    if job_log_dir is not None:
        kw["job_log_dir"] = job_log_dir
    if not inputs:
        return []
    with one_call(said):
        done = framework.run_tasks(inputs, outputs, tasks, **kw)
        if not all(done):
            done = framework.run_tasks(inputs, outputs, tasks, **kw)
    return list(done)


def _warn_failed(func: str, ran: Sequence[tuple], parse_cluster: Any, config_file: str) -> None:
    """The tasks of a call that made no result: the tools' warning (``datasets.warn_failed``, parity
    row TL1), with which ``pk5d`` ends with exit status 1. ``ran``: the inputs, outputs and done
    flags of each pattern's tasks"""
    from petakit5d.jobs.slurm import Slurm
    from petakit5d.pipeline import datasets

    inputs, outputs, done = ([x for r in ran for x in r[k]] for k in range(3))
    if all(done):
        return
    datasets.warn_failed(
        func, inputs, outputs, done,
        parse_cluster=bool(parse_cluster) and Slurm().available() is not False,
        data_path=os.path.dirname(inputs[done.index(False)]), config_file=config_file,
        stacklevel=4,
    )  # fmt: skip


# the parameters each wrapper does not pass on to its tasks and that change the files it
# makes (refused off their defaults); the job settings it does not pass on are accepted, those
# that decide how its jobs run warned about (_WARNED)
_NOT_PASSED_RECON = (
    "islattice", "na_det", "na_ext", "nimm", "wvl_em", "wvl_ext", "w", "apodize",
    "norientations", "lattice_angle", "pxl_dim_data", "pxl_dim_psf", "normalize_orientations",
    "overwrite", "save_16bit", "flip_zstack", "edge_soften", "z_edge_soften", "crop", "z_flip",
    "gen_max_zproj", "resize_images", "edge_erosion", "erode_maskfile", "save_maskfile",
    "max_sub_volume",
)  # fmt: skip
_RECON_FILE_TAKES = frozenset(
    _NOT_PASSED_RECON[:16] + ("edge_erosion", "erode_maskfile", "save_maskfile", "max_sub_volume")
)
_NOT_PASSED_DESKEW = (
    "overwrite", "save_16bit", "flip_zstack", "edge_soften", "z_edge_soften", "crop", "z_flip",
    "gen_max_zproj", "resize_images", "edge_erosion", "erode_maskfile", "save_maskfile",
)  # fmt: skip
_NOT_PASSED_ROTATE = (
    "s_cmos_camera_flip", "overwrite", "flip_zstack", "crop", "edge_soften", "z_edge_soften",
)  # fmt: skip
_WARNED = ("cpus_per_task", "job_log_dir")


@register(
    "simRecon_data_wrapper",
    Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folders."),
    Param("PSFs", None, "One PSF tiff file per channel pattern.", py="psfs"),
    Param("ChannelPatterns", "@iscell", "Channel identifiers of the files."),
    Param(
        "islattice", "@islogical", "Not passed to the tasks (MATLAB's): refused off its default."
    ),
    Param("NA_det", "@isnumeric", "Not passed to the tasks: refused off its default."),
    Param("NA_ext", "@isnumeric", "Not passed to the tasks: refused off its default."),
    Param("nimm", "@isnumeric", "Not passed to the tasks: refused off its default."),
    Param("wvl_em", "@isnumeric", "Not passed to the tasks: refused off its default."),
    Param("wvl_ext", "@isnumeric", "Not passed to the tasks: refused off its default."),
    Param("w", "@isnumeric", "Not passed to the tasks: refused off its default."),
    Param("apodize", "@islogical", "Not passed to the tasks: refused off its default."),
    Param("DS", "@islogical", "The data are deskewed."),
    Param("nphases", "@isnumeric", "Phases."),
    Param("norders", "@isnumeric", "Information orders."),
    Param("norientations", "@isnumeric", "Not passed to the tasks: refused off its default."),
    Param("lattice_period", "@isnumeric", "Lattice period in um."),
    Param("lattice_angle", "@isnumeric", "Not passed to the tasks: refused off its default."),
    Param("phase_step", "@isnumeric", "Phase step in um."),
    Param(
        "pxl_dim_data",
        "@isnumeric",
        "Not passed to the tasks (z, y, x): refused off its default.",
        convert="size_yxz",
    ),
    Param(
        "pxl_dim_PSF",
        "@isnumeric",
        "Not passed to the tasks (z, y, x): refused off its default.",
        convert="size_yxz",
    ),
    Param("Background", "@isnumeric", "Background.", convert="same"),
    Param(
        "normalize_orientations", "@islogical", "Not passed to the tasks: refused off its default."
    ),
    Param("perdecomp", "@islogical", "Periodic-plus-smooth decomposition."),
    Param("edgeTaper", "@islogical", "Tukey edge taper."),
    Param("edgeTaperVal", "@isnumeric", "Roll-off of the taper."),
    Param("useGPU", "@islogical", "Run the tasks on GPUs."),
    Param("Overwrite", "@islogical", "Not used: refused off its default."),
    Param("Save16bit", "@islogical", "Not used: refused off its default."),
    Param("flipZstack", "@islogical", "Not used: refused off its default."),
    Param("EdgeSoften", "@isnumeric", "Not used: refused off its default."),
    Param("zEdgeSoften", "@isnumeric", "Not used: refused off its default."),
    Param("Crop", "@isnumeric", "Not used: refused off its default."),
    Param("zFlip", "@islogical", "Not used: refused off its default."),
    Param("GenMaxZproj", "@isnumeric", "Not used: refused off its default.", convert="flags_yxz"),
    Param("ResizeImages", "@isnumeric", "Not used: refused off its default."),
    Param("EdgeErosion", "@isnumeric", "Not used: refused off its default."),
    Param("ErodeMaskfile", "@ischar", "Not used: refused off its default."),
    Param("SaveMaskfile", "@islogical", "Not used: refused off its default."),
    Param("ChunkSize", "@isvector", "Chunk size (z, y, x) of the tasks.", convert="size_yxz"),
    Param("Overlap", "@isnumeric", "Chunk overlap.", convert="same"),
    Param("maxSubVolume", "@isnumeric", "Not used: refused off its default."),
    Param("CPUMaxMem", "@isnumeric", "Not used (a job setting)."),
    Param("splitJobsByChannelPattern", "@islogical", "Not used (a job setting)."),
    Param("largeFile", "@islogical", "Not used (a job setting)."),
    Param("parseCluster", "@islogical", "Run the tasks as Slurm jobs."),
    Param("masterCompute", "@islogical", "This process computes tasks too."),
    Param("masterCPU", "@islogical", "Not used (a job setting)."),
    Param(
        "jobLogDir",
        "@ischar",
        "Made if missing (<path>/job_logs), not passed to the framework; warned off its default.",
    ),
    Param(
        "cpusPerTask",
        "@isnumeric",
        "Not used (5 for GPU tasks, 24 otherwise: MATLAB's); warned off its default.",
    ),
    Param("uuid", "@ischar", "Not used (a job setting)."),
    Param("maxTrialNum", "@isnumeric", "Not used (a job setting)."),
    Param("unitWaitTime", "@isnumeric", "Not used (a job setting)."),
    Param("configFile", "@ischar", "Cluster configuration file of the jobs.", python_only=True),
    Param(
        "GPUConfigFile",
        "@ischar",
        "Cluster configuration file of the GPU jobs (empty: config_file).",
        python_only=True,
    ),
    task="C06",
)
def sim_recon_dataset(
    data_paths,
    psfs,
    *,
    channel_patterns: Sequence[str] = ("CamA", "CamB"),
    islattice: bool = True,
    na_det: float = 1.0,
    na_ext: float = 0.55,
    nimm: float = 1.33,
    wvl_em: float = 0.605,
    wvl_ext: float = 0.56,
    w: float = 0.005,
    apodize: bool = True,
    ds: bool = False,
    nphases: float = 5,
    norders: float = 5,
    norientations: float = 1,
    lattice_period: float = 1.2021,
    lattice_angle: Any = 1.5707963267948966,
    phase_step: float = 0.232,
    pxl_dim_data: Sequence[float] = (0.16074803849369898, 0.11, 0.11),
    pxl_dim_psf: Sequence[float] = (0.10716535899579933, 0.11, 0.11),
    background: float = 105,
    normalize_orientations: bool = False,
    perdecomp: bool = False,
    edge_taper: bool = False,
    edge_taper_val: float = 0.1,
    use_gpu: bool = True,
    overwrite: bool = False,
    save_16bit: bool = False,
    flip_zstack: bool = False,
    edge_soften: float = 5,
    z_edge_soften: float = 2,
    crop: Any = None,
    z_flip: bool = False,
    gen_max_zproj: Sequence[float] = (1, 0, 0),
    resize_images: Any = None,
    edge_erosion: float = 0,
    erode_maskfile: str = "",
    save_maskfile: bool = False,
    chunk_size: Sequence[float] = (250, 250, 250),
    overlap: float = 10,
    max_sub_volume: float = 300000000,
    cpu_max_mem: float = 500,
    split_jobs_by_channel_pattern: bool = False,
    large_file: bool = False,
    parse_cluster: bool = True,
    master_compute: bool = False,
    master_cpu: bool = False,
    job_log_dir: str = "../job_logs",
    cpus_per_task: float = 5,
    uuid: str = "",
    max_trial_num: float = 3,
    unit_wait_time: float = 2,
    config_file: str = "",
    gpu_config_file: str = "",
) -> list[bool]:
    """SIM reconstructions (``sim_recon_file``) of every ``*<pattern>*.tif`` of the datasets
    with the pattern's PSF, into ``<path>/sim_recon/`` (``simRecon_data_wrapper``); returns the
    done flags of the last pattern's tasks. The parameters it does not pass on are refused off
    their defaults (module docstring)."""
    from petakit5d.core.paths import fileparts
    from petakit5d.jobs.tasks import Task
    from petakit5d.sim.file import sim_recon_file

    refuse_not_passed(
        sim_recon_dataset, locals(), _NOT_PASSED_RECON, ("sim_recon_file", _RECON_FILE_TAKES)
    )
    warn_not_used(sim_recon_dataset, locals(), _WARNED)
    config = _job_config(use_gpu, parse_cluster, config_file, gpu_config_file)
    said = [False]
    psf_list = _paths(psfs)
    done: list[bool] = []
    ran = []
    cs = [_f10(v) for v in chunk_size]
    kw = {
        "lattice_period": _f10(lattice_period),
        "phase_step": _f10(phase_step),
        "norders": _f10(norders),
        "nphases": _f10(nphases),
        "overlap": _f10(overlap),
        "chunk_size": tuple(cs),
        "edge_taper": bool(edge_taper),
        "edge_taper_val": _f10(edge_taper_val),
        "perdecomp": bool(perdecomp),
        "use_gpu": bool(use_gpu),
        "ds": bool(ds),
        "background": _f10(background),
    }
    for d in _paths(data_paths):
        for c, patt in enumerate(_patterns(channel_patterns)):
            names = _files(d, patt)
            log_dir = _job_log_dir(job_log_dir, d, group=False) if parse_cluster else None
            if log_dir is not None:
                job_log_dir = log_dir
            inputs, outputs, tasks = [], [], []
            for name in names:
                _, fsname, ext = fileparts(name)
                full = f"{d}/{name}"
                inputs.append(full)
                outputs.append(f"{d}/sim_recon/{fsname}_recon{ext}")
                tasks.append(Task.of(sim_recon_file, full, psf_list[c], **kw))
            done = _run(
                inputs, outputs, tasks, use_gpu=use_gpu, cpus_per_task=5 if use_gpu else 24,
                task_batch_num=5 if use_gpu else 1, master_compute=master_compute,
                parse_cluster=parse_cluster, config_file=config, said=said,
            )  # fmt: skip
            _warn_failed_chunks(d, patt, outputs)
            ran.append((inputs, outputs, done))
    _warn_failed("sim_recon_dataset", ran, parse_cluster, config)
    return done


def _warn_failed_chunks(folder: str, pattern: str, outputs: Sequence[str]) -> None:
    """the results whose chunks failed and were left 0 (their failed chunks files, written in
    the tasks' processes, also on a cluster): one warning (MATLAB says nothing), with which
    ``pk5d`` ends with exit status 1 (parity row TL1)"""
    from petakit5d.pipeline import datasets
    from petakit5d.sim.file import chunk_failures
    from petakit5d.sim.recon import SimWarning, warn_every_time

    zeros = chunk_failures(outputs)
    if zeros:
        datasets.count_failed()
        warn_every_time(
            SimWarning(
                f"pattern '{pattern}' in '{folder}': chunks failed and were left 0 in "
                f"{len(zeros)} of {len(outputs)} results "
                f"({', '.join(os.path.basename(z) for z in zeros)}; see their "
                "_failed_chunks.txt files)",
                "petakit5d:sim:chunksFailed",
            ),
            stacklevel=3,
        )


@register(
    "deskewPhases_data_wrapper",
    Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folders."),
    Param("xyPixelSize", None, "Pixel size in um."),
    Param("dz", None, "Scan step in um."),
    Param("SkewAngle", "@isscalar", "Skew angle in degrees."),
    Param("Reverse", "@islogical", "Reverse scan direction."),
    Param("nphases", "@isnumeric", "Phases."),
    Param("ChannelPatterns", "@iscell", "Channel identifiers of the files."),
    Param("Rotate", "@islogical", "Rotate after the deskew (DSR)."),
    Param("Overwrite", "@islogical", "Not used: refused off its default."),
    Param(
        "Save16bit", "@islogical", "Not passed to the tasks (MATLAB's): refused off its default."
    ),
    Param("flipZstack", "@islogical", "Not used: refused off its default."),
    Param("EdgeSoften", "@isnumeric", "Not used: refused off its default."),
    Param("zEdgeSoften", "@isnumeric", "Not used: refused off its default."),
    Param("Crop", "@isnumeric", "Not used: refused off its default."),
    Param("zFlip", "@islogical", "Not used: refused off its default."),
    Param("GenMaxZproj", "@isnumeric", "Not used: refused off its default.", convert="flags_yxz"),
    Param("ResizeImages", "@isnumeric", "Not used: refused off its default."),
    Param("EdgeErosion", "@isnumeric", "Not used: refused off its default."),
    Param("ErodeMaskfile", "@ischar", "Not used: refused off its default."),
    Param("SaveMaskfile", "@islogical", "Not used: refused off its default."),
    Param("ChunkSize", "@isvector", "Not used (changes nothing).", convert="size_yxz"),
    Param("Overlap", "@isnumeric", "Not used (changes nothing).", convert="same"),
    Param("maxSubVolume", "@isnumeric", "Not used (changes nothing)."),
    Param("CPUMaxMem", "@isnumeric", "Not used (a job setting)."),
    Param("largeFile", "@islogical", "Not used (a job setting)."),
    Param("parseCluster", "@islogical", "Run the tasks as Slurm jobs."),
    Param("masterCompute", "@islogical", "This process computes tasks too."),
    Param("masterCPU", "@islogical", "Not used (a job setting)."),
    Param(
        "jobLogDir",
        "@ischar",
        "Made if missing (<path>/job_logs), not passed to the framework; warned off its default.",
    ),
    Param("cpusPerTask", "@isnumeric", "Not used (24: MATLAB's); warned off its default."),
    Param("uuid", "@ischar", "Not used (a job setting)."),
    Param("maxTrialNum", "@isnumeric", "Not used (a job setting)."),
    Param("unitWaitTime", "@isnumeric", "Not used (a job setting)."),
    Param("configFile", "@ischar", "Cluster configuration file of the jobs.", python_only=True),
    task="C06",
)
def deskew_phases_dataset(
    data_paths,
    xy_pixel_size,
    dz,
    skew_angle: float = 32.45,
    reverse: bool = True,
    *,
    nphases: float = 5,
    channel_patterns: Sequence[str] = ("CamA", "CamB"),
    rotate: bool = False,
    overwrite: bool = False,
    save_16bit: bool = False,
    flip_zstack: bool = False,
    edge_soften: float = 5,
    z_edge_soften: float = 2,
    crop: Any = None,
    z_flip: bool = False,
    gen_max_zproj: Sequence[float] = (1, 0, 0),
    resize_images: Any = None,
    edge_erosion: float = 0,
    erode_maskfile: str = "",
    save_maskfile: bool = False,
    chunk_size: Sequence[float] = (250, 250, 250),
    overlap: float = 10,
    max_sub_volume: float = 300000000,
    cpu_max_mem: float = 500,
    large_file: bool = False,
    parse_cluster: bool = True,
    master_compute: bool = False,
    master_cpu: bool = False,
    job_log_dir: str = "../job_logs",
    cpus_per_task: float = 5,
    uuid: str = "",
    max_trial_num: float = 3,
    unit_wait_time: float = 2,
    config_file: str = "",
) -> list[bool]:
    """Deskew every ``*<pattern>*.tif`` of the datasets phase by phase (``deskew_phases_file``)
    into ``<path>/DS/`` (``DSR`` with ``rotate``; ``deskewPhases_data_wrapper``); returns the
    done flags of the last pattern's tasks. The parameters it does not pass on are refused off
    their defaults (module docstring)."""
    from petakit5d.core.paths import fileparts
    from petakit5d.jobs.tasks import Task
    from petakit5d.sim.file import deskew_phases_file

    refuse_not_passed(
        deskew_phases_dataset, locals(), _NOT_PASSED_DESKEW,
        ("deskew_phases_file", frozenset({"save_16bit"})),
    )  # fmt: skip
    warn_not_used(deskew_phases_dataset, locals(), _WARNED)
    fol = "DSR" if rotate else "DS"
    done: list[bool] = []
    ran = []
    kw = {
        "skew_angle": _f10(skew_angle),
        "reverse": bool(reverse),
        "nphases": _f10(nphases),
        "rotate": bool(rotate),
    }
    for d in _paths(data_paths):
        for patt in _patterns(channel_patterns):
            names = _files(d, patt)
            if parse_cluster:
                job_log_dir = _job_log_dir(job_log_dir, d, group=True)
            inputs, outputs, tasks = [], [], []
            for name in names:
                _, fsname, ext = fileparts(name)
                full = f"{d}/{name}"
                inputs.append(full)
                outputs.append(f"{d}/{fol}/{fsname}{ext}")
                tasks.append(Task.of(deskew_phases_file, full, _f10(xy_pixel_size), _f10(dz), **kw))
            done = _run(
                inputs, outputs, tasks, use_gpu=False, cpus_per_task=24, task_batch_num=1,
                master_compute=master_compute, parse_cluster=parse_cluster, config_file=config_file,
            )  # fmt: skip
            ran.append((inputs, outputs, done))
    _warn_failed("deskew_phases_dataset", ran, parse_cluster, config_file)
    return done


@register(
    "Rotate3D_data_wrapper",
    Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folders."),
    Param("xyPixelSize", None, "Pixel size in um."),
    Param("dz", None, "Scan step in um."),
    Param("SkewAngle", "@isscalar", "Skew angle in degrees."),
    Param("Reverse", "@islogical", "Reverse scan direction."),
    Param("ChannelPatterns", "@iscell", "Channel identifiers of the files."),
    Param("ObjectiveScan", "@islogical", "Objective scan."),
    Param("sCMOSCameraFlip", "@islogical", "Not used: refused off its default."),
    Param("Save16bit", "@islogical", "Save as uint16."),
    Param("Overwrite", "@islogical", "Not used: refused off its default."),
    Param("flipZstack", "@islogical", "Not used: refused off its default."),
    Param("EdgeSoften", "@isnumeric", "Not used: refused off its default."),
    Param("zEdgeSoften", "@isnumeric", "Not used: refused off its default."),
    Param("Crop", "@isnumeric", "Not used: refused off its default."),
    Param("maxSubVolume", "@isnumeric", "Not used (changes nothing)."),
    Param("CPUMaxMem", "@isnumeric", "Not used (a job setting)."),
    Param("largeFile", "@islogical", "Not used (a job setting)."),
    Param("parseCluster", "@islogical", "Run the tasks as Slurm jobs."),
    Param("masterCompute", "@islogical", "This process computes tasks too."),
    Param("masterCPU", "@islogical", "Not used (a job setting)."),
    Param(
        "jobLogDir",
        "@ischar",
        "Made if missing (<path>/job_logs), not passed to the framework; warned off its default.",
    ),
    Param("cpusPerTask", "@isnumeric", "Not used (24: MATLAB's); warned off its default."),
    Param("uuid", "@ischar", "Not used (a job setting)."),
    Param("maxTrialNum", "@isnumeric", "Not used (a job setting)."),
    Param("unitWaitTime", "@isnumeric", "Not used (a job setting)."),
    Param("configFile", "@ischar", "Cluster configuration file of the jobs.", python_only=True),
    task="C06",
)
def rotate_3d_dataset(
    data_paths,
    xy_pixel_size,
    dz,
    skew_angle: float = 32.45,
    reverse: bool = True,
    *,
    channel_patterns: Sequence[str] = ("CamA", "CamB"),
    objective_scan: bool = False,
    s_cmos_camera_flip: bool = False,
    save_16bit: bool = False,
    overwrite: bool = False,
    flip_zstack: bool = False,
    edge_soften: float = 5,
    z_edge_soften: float = 2,
    crop: Any = None,
    max_sub_volume: float = 300000000,
    cpu_max_mem: float = 500,
    large_file: bool = False,
    parse_cluster: bool = True,
    master_compute: bool = False,
    master_cpu: bool = False,
    job_log_dir: str = "../job_logs",
    cpus_per_task: float = 5,
    uuid: str = "",
    max_trial_num: float = 3,
    unit_wait_time: float = 2,
    config_file: str = "",
) -> list[bool]:
    """Rotate every ``*<pattern>*.tif`` of the datasets (``rotate_file``, MATLAB's
    ``XR_RotateFrame3D``) into ``<path>/Rotated/`` (``Rotate3D_data_wrapper``); returns the
    done flags of the last pattern's tasks. The parameters it does not pass on are refused off
    their defaults (module docstring)."""
    from petakit5d.core.paths import fileparts
    from petakit5d.deskew_rotate.file import rotate_file
    from petakit5d.jobs.tasks import Task

    refuse_not_passed(
        rotate_3d_dataset, locals(), _NOT_PASSED_ROTATE,
        ("rotate_file", frozenset({"overwrite"})),
    )  # fmt: skip
    warn_not_used(rotate_3d_dataset, locals(), _WARNED)
    done: list[bool] = []
    ran = []
    kw = {
        "skew_angle": _f10(skew_angle),
        "reverse": bool(reverse),
        "objective_scan": bool(objective_scan),
        "save_16bit": bool(save_16bit),
    }
    for d in _paths(data_paths):
        for patt in _patterns(channel_patterns):
            names = _files(d, patt)
            if parse_cluster:
                job_log_dir = _job_log_dir(job_log_dir, d, group=False)
            inputs, outputs, tasks = [], [], []
            for name in names:
                _, fsname, ext = fileparts(name)
                full = f"{d}/{name}"
                inputs.append(full)
                outputs.append(f"{d}/Rotated/{fsname}{ext}")
                tasks.append(Task.of(rotate_file, full, _f10(xy_pixel_size), _f10(dz), **kw))
            done = _run(
                inputs, outputs, tasks, use_gpu=False, cpus_per_task=24, task_batch_num=1,
                master_compute=master_compute, parse_cluster=parse_cluster, config_file=config_file,
            )  # fmt: skip
            ran.append((inputs, outputs, done))
    _warn_failed("rotate_3d_dataset", ran, parse_cluster, config_file)
    return done
