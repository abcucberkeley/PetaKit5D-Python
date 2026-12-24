"""Cluster configuration files (JSON or .mat), read and merged as MATLAB's job framework does.

A config file's keys override the caller's parameters of the same name, matched without regard
to case (``MemPerCPU`` sets ``memPerCPU``); a key that names no parameter is kept but has no
effect. Keys MATLAB uses only for its own jobs (``MATLAB_ONLY_KEYS``) are accepted and ignored.
``PythonLaunchStr`` replaces ``MatlabLaunchStr``: what a job runs before Python (module loads,
environment activation, exports) followed by the interpreter; by default the interpreter that
submits.

JSON is decoded as MATLAB's ``jsondecode`` names the fields: keys that are not MATLAB names are
made valid (``matlab.lang.makeValidName``) and repeated keys made unique (``a``, ``a_1``), so the
first of two equal keys is the one that matches. Values are Python's (``null`` is ``None``,
arrays are lists); ``is_empty`` is MATLAB's ``isempty`` for them.

Not in MATLAB: a cluster call that names no config file uses the one that ``PETAKIT5D_CONFIG_FILE``
names, and for its GPU jobs ``PETAKIT5D_GPU_CONFIG_FILE``'s (``default_config_file``,
``gpu_config``); a file given in the call wins. A call without the cluster never reads them.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import sys
import threading
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CONFIG_FILE_VARIABLE",
    "GPU_CONFIG_FILE_VARIABLE",
    "MATLAB_ONLY_KEYS",
    "PYTHON_LAUNCH_KEY",
    "ClusterConfig",
    "ClusterConfigWarning",
    "ConfigCache",
    "asks_for_gpu",
    "cluster_config_value",
    "clear_cache",
    "decode_json",
    "default_config_file",
    "default_python_launch_str",
    "gpu_config",
    "is_empty",
    "job_limit",
    "load_config",
    "matlab_valid_name",
]

# keys of MATLAB's compiled and MATLAB-job modes: accepted in a config file and ignored
MATLAB_ONLY_KEYS = ("MatlabLaunchStr", "MCRParam", "MCCMasterStr", "MCRCacheRoot", "mccMode")
PYTHON_LAUNCH_KEY = "PythonLaunchStr"
# the config files of cluster calls that name none
CONFIG_FILE_VARIABLE = "PETAKIT5D_CONFIG_FILE"
GPU_CONFIG_FILE_VARIABLE = "PETAKIT5D_GPU_CONFIG_FILE"
# sbatch options that ask for a GPU, and sbatch's own variables for them and for the memory
_GPU_OPTION = re.compile(
    r"(?:^|\s)(?:-G|--gpus(?:-per-(?:node|task|socket))?(?=[=\s])"
    r"|--(?:gres|tres-per-(?:job|node|socket|task))[=\s]\s*\S*(?:gpu|shard|mps))",
)
_GPU_VARIABLES = (
    "SBATCH_GRES",
    "SBATCH_GPUS",
    "SBATCH_GPUS_PER_NODE",
    "SBATCH_GPUS_PER_TASK",
    "SBATCH_TRES_PER_TASK",
)
_MEMORY_VARIABLES = ("SBATCH_MEM_PER_CPU", "SBATCH_MEM_PER_NODE", "SBATCH_MEM_PER_GPU")

# MATLAB's namelengthmax
_NAME_LENGTH_MAX = 63


def is_empty(value: Any) -> bool:
    """MATLAB's isempty for decoded config values: None, '', [] and {} are empty"""
    if value is None:
        return True
    if isinstance(value, (str, bytes, list, tuple, dict)):
        return len(value) == 0
    size = getattr(value, "size", None)
    return isinstance(size, int) and size == 0


def matlab_valid_name(key: str) -> str:
    """the field name jsondecode gives an object key (MATLAB R2024b, checked by the oracle)

    Whitespace is removed, and a lowercase letter after whitespace inside the key becomes
    uppercase ('mem per cpu' -> 'memPerCpu'); other characters than ASCII letters, digits and
    '_' become '_'; a name that doesn't start with a letter gets an 'x' ('1abc' -> 'x1abc',
    '' -> 'x'); at most 63 characters. Keywords stay ('end').
    """
    out: list[str] = []
    upper_next = False
    for ch in key:
        if ch.isspace():
            upper_next = bool(out)
            continue
        if upper_next and "a" <= ch <= "z":
            ch = ch.upper()
        upper_next = False
        out.append(ch)
    name = "".join(c if (c.isascii() and (c.isalnum() or c == "_")) else "_" for c in out)
    if not name or not ("a" <= name[0].lower() <= "z"):
        name = "x" + name
    return name[:_NAME_LENGTH_MAX]


def _unique_names(names: list[str]) -> list[str]:
    """matlab.lang.makeUniqueStrings: later repeats get _1, _2, ... (avoiding taken names)"""
    taken = set(names)
    seen: set[str] = set()
    out = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
            continue
        k = 1
        while f"{name}_{k}"[:_NAME_LENGTH_MAX] in taken:
            k += 1
        new = f"{name}_{k}"[:_NAME_LENGTH_MAX]
        taken.add(new)
        seen.add(new)
        out.append(new)
    return out


def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    names = _unique_names([matlab_valid_name(k) for k, _ in pairs])
    return dict(zip(names, (v for _, v in pairs), strict=True))


def decode_json(text: str) -> dict[str, Any]:
    """the top-level object of a config file, with MATLAB's field names (nested objects too)"""
    data = json.loads(text, object_pairs_hook=_pairs_hook)
    if not isinstance(data, dict):
        raise ValueError("a cluster configuration file must hold one JSON object")
    return data


def default_python_launch_str() -> str:
    """the default PythonLaunchStr: the interpreter of this process"""
    return shlex.quote(sys.executable)


@dataclass(frozen=True)
class ClusterConfig:
    """the keys and values of one cluster configuration file, in file order

    ``get``/``in`` match names without regard to case; with several keys of one name (in any
    case) the last one counts, as in MATLAB.
    """

    path: str | None = None
    entries: tuple[tuple[str, Any], ...] = ()
    _index: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for i, (key, _) in enumerate(self.entries):
            self._index[key.lower()] = i

    # construction

    @classmethod
    def empty(cls) -> ClusterConfig:
        return cls()

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], path: str | None = None) -> ClusterConfig:
        return cls(path, tuple(values.items()))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ClusterConfig:
        """read a config file (.json, or .mat through petakit5d.io.matfile); no cache"""
        path = os.fspath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"The cluster configuration file {path} does not exist, please check and "
                "provide the right one!"
            )
        ext = os.path.splitext(path)[1]
        if ext == ".json":
            # (MATLAB reads the bytes as characters; files are ASCII in practice)
            with open(path, encoding="utf-8") as f:
                values = decode_json(f.read())
        elif ext == ".mat":
            values = _read_mat_config(path)
        else:
            raise ValueError(f"The cluster configuration file {path} is not a .json or .mat file")
        return cls.from_mapping(values, path)

    # lookups

    def __bool__(self) -> bool:
        return bool(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.lower() in self._index

    def keys(self) -> list[str]:
        return [k for k, _ in self.entries]

    def get(self, name: str, default: Any = None) -> Any:
        """the value of key name (any case; the last such key), else default"""
        i = self._index.get(name.lower())
        return default if i is None else self.entries[i][1]

    def ignored_keys(self) -> list[str]:
        """the MATLAB-only keys of the file (accepted, without effect)"""
        ignored = {k.lower() for k in MATLAB_ONLY_KEYS}
        return [k for k, _ in self.entries if k.lower() in ignored]

    def overrides(self, names: Iterable[str]) -> dict[str, Any]:
        """{name: value} for each of names (MATLAB parameter names) that a key sets

        Keys are applied in file order, so of two keys for one name the later wins. MATLAB-only
        keys are left out, also when names has them.
        """
        by_lower: dict[str, str] = {}
        for n in names:
            by_lower.setdefault(n.lower(), n)
        ignored = {k.lower() for k in MATLAB_ONLY_KEYS}
        out: dict[str, Any] = {}
        for key, value in self.entries:
            low = key.lower()
            if low in ignored:
                continue
            name = by_lower.get(low)
            if name is not None:
                out[name] = value
        return out

    def unknown_keys(self, names: Iterable[str]) -> list[str]:
        """keys that name none of names and are not MATLAB-only (they have no effect)"""
        known = {n.lower() for n in names} | {k.lower() for k in MATLAB_ONLY_KEYS}
        return [k for k, _ in self.entries if k.lower() not in known]

    def merge(
        self, params: Mapping[str, Any], names: Mapping[str, str] | None = None
    ) -> dict[str, Any]:
        """params with the config's values in place of the caller's

        names maps MATLAB parameter names to the keys of params (e.g. ``{'memPerCPU':
        'mem_per_cpu'}``); without it the keys of params are the MATLAB names. Keys of the file
        that name no parameter are not added (see unknown_keys).
        """
        if names is None:
            names = {k: k for k in params}
        merged = dict(params)
        for name, value in self.overrides(names).items():
            merged[names[name]] = value
        return merged

    @property
    def python_launch_str(self) -> str:
        """PythonLaunchStr of the file, else the interpreter of this process"""
        value = self.get(PYTHON_LAUNCH_KEY)
        return default_python_launch_str() if is_empty(value) else str(value)


def _read_mat_config(path: str) -> dict[str, Any]:
    try:
        from petakit5d.io.matfile import read_mat
    except ImportError as err:  # (F07's module; until it exists only JSON configs are read)
        raise ImportError(f"reading {path} needs petakit5d.io.matfile ({err})") from err
    values = read_mat(path)
    return dict(values)


class ConfigCache:
    """config files read once, again only when a file changes (MATLAB's persistent cache)"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: dict[str, tuple[tuple[int, int], ClusterConfig]] = {}

    def load(self, path: str | os.PathLike[str]) -> tuple[ClusterConfig, bool]:
        """the config of a file, and whether it was read now (a new or changed file)"""
        path = os.fspath(path)
        try:
            st = os.stat(path)
        except OSError:
            st = None
        stamp = (st.st_mtime_ns, st.st_size) if st is not None else (-1, -1)
        key = os.path.abspath(path)
        with self._lock:
            hit = self._files.get(key)
            if hit is not None and st is not None and hit[0] == stamp:
                return hit[1], False
        config = ClusterConfig.load(path)
        with self._lock:
            self._files[key] = (stamp, config)
        return config, True

    def clear(self) -> None:
        with self._lock:
            self._files.clear()


_CACHE = ConfigCache()


def load_config(
    path: str | os.PathLike[str] | None, cache: ConfigCache | None = _CACHE
) -> ClusterConfig:
    """the config of path ('' or None: an empty config), cached unless cache is None

    A path that is given but missing raises FileNotFoundError, as in MATLAB's framework.
    """
    if path is None or os.fspath(path) == "":
        return ClusterConfig.empty()
    if cache is None:
        return ClusterConfig.load(path)
    return cache.load(path)[0]


def clear_cache() -> None:
    """forget the cached config files (MATLAB: clear generic_computing_frameworks_wrapper)"""
    _CACHE.clear()
    forget_said()


class ClusterConfigWarning(UserWarning):
    """jobs that go out without options they need; ``identifier`` names the warning"""

    def __init__(self, message: str, identifier: str) -> None:
        super().__init__(message)
        self.identifier = identifier


_NO_CONFIG_SAID = [False]
_NO_GPU_SAID: set[str] = set()  # (warn_no_gpu's texts)


def forget_said() -> None:
    """the next jobs without a config file, or GPU jobs without a request, are warned of again"""
    _NO_CONFIG_SAID[0] = False
    _NO_GPU_SAID.clear()


def default_config_file(*, gpu: bool = False) -> str:
    """the config file that PETAKIT5D_CONFIG_FILE names (``gpu``: PETAKIT5D_GPU_CONFIG_FILE), ''
    if it isn't set; a file that is not there raises FileNotFoundError"""
    name = GPU_CONFIG_FILE_VARIABLE if gpu else CONFIG_FILE_VARIABLE
    path = os.environ.get(name, "").strip()
    if path and not os.path.isfile(path):
        raise FileNotFoundError(f"The config file {path}, which {name} names, does not exist!")
    return path


def job_limit(config_file: str | os.PathLike[str] | None) -> float:
    """``maxJobNum`` of a config file: the most jobs that a call which submits a job per file or
    volume has in the queue at once with this file's options; at least 1, infinity without it. The
    jobs that these jobs submit are not among them (they have the limit of their own call), so
    that a job never waits for a job that the limit holds back."""
    value = cluster_config_value(config_file, "maxJobNum", None) if config_file else None
    return math.inf if is_empty(value) else max(1.0, float(value))


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def asks_for_gpu(config: str | os.PathLike[str] | Mapping[str, Any] | None) -> bool:
    """whether jobs with this config (a file, or the values SlurmParam, SlurmConstraint and
    SlurmAlternatives) ask Slurm for a GPU, at one of their places at least"""
    if config is None or isinstance(config, (str, os.PathLike)):
        if not config or not os.path.isfile(config):
            return False
        cfg = load_config(config)
        config = {k: cfg.get(k) for k in ("SlurmParam", "SlurmConstraint", "SlurmAlternatives")}
    others = config.get("SlurmAlternatives")
    for place in [config, *(others if isinstance(others, (list, tuple)) else [others])]:
        if isinstance(place, Mapping):
            low = {str(k).lower(): v for k, v in place.items()}
            text = f"{_text(low.get('slurmparam'))} {_text(low.get('slurmconstraint'))}"
            if _GPU_OPTION.search(text):
                return True
    return False


def gpu_config(
    gpu_config_file: str | os.PathLike[str] | None, config_file: str | os.PathLike[str] | None
) -> str:
    """the config file of a cluster call's GPU jobs: ``gpu_config_file``, else
    PETAKIT5D_GPU_CONFIG_FILE's, else ``config_file`` (or PETAKIT5D_CONFIG_FILE's) if that asks for
    a GPU, else '' (the jobs ask for none: ``warn_no_gpu``)"""
    given = os.fspath(gpu_config_file) if gpu_config_file else default_config_file(gpu=True)
    if given:
        return given
    other = os.fspath(config_file) if config_file else default_config_file()
    return other if asks_for_gpu(other) else ""


def warn_no_gpu(
    gpu_config_file: str | os.PathLike[str] | None,
    options: Mapping[str, Any] | None = None,
    *,
    repeat: bool = True,
) -> None:
    """before the first GPU job of a call: a warning if its config file (``gpu_config``'s) or, where
    they are known, the ``options`` its jobs get (``asks_for_gpu``; the file's values are in them,
    but for those that the call's own replace) ask Slurm for no GPU. Only a warning: a site can
    add one by itself. ``repeat`` False (the framework, which a call may run once per folder and
    pattern): not if this process has said the same."""
    if any(os.environ.get(v) for v in _GPU_VARIABLES):
        return
    in_file = asks_for_gpu(gpu_config_file)
    if in_file if options is None else asks_for_gpu(options):
        return
    if in_file:
        text = (
            "The GPU jobs don't ask Slurm for a GPU: the call's own slurm_constraint or "
            f"slurm_alternatives go before the values of {gpu_config_file} that ask for one; add "
            "--gres=gpu:1 to its SlurmParam."
        )
    elif gpu_config_file:
        text = (
            f"The GPU jobs don't ask Slurm for a GPU: {gpu_config_file} has no such option; add "
            "--gres=gpu:1 to its SlurmParam."
        )
    else:
        # (it says what the warning of jobs without a config file would)
        _NO_CONFIG_SAID[0] = True
        text = (
            "GPU jobs need a gpu_config_file on a cluster: without one they ask Slurm for no "
            "GPU, partition, account or memory; give gpu_config_file (or set "
            f"{GPU_CONFIG_FILE_VARIABLE}), or a config_file whose SlurmParam asks for a GPU."
        )
    if not repeat and text in _NO_GPU_SAID:
        return
    _NO_GPU_SAID.add(text)
    warnings.warn(ClusterConfigWarning(text, "petakit5d:jobs:noGPURequest"), stacklevel=3)


def warn_no_config(settings: Mapping[str, Any]) -> None:
    """before a job goes out with neither a config file nor Slurm options: a warning, once per
    process (``settings``: the framework's, by their Python names)"""
    if _NO_CONFIG_SAID[0] or any(
        settings.get(k) for k in ("config_file", "slurm_param", "slurm_alternatives")
    ):
        return
    if any(os.environ.get(v) for v in _MEMORY_VARIABLES):
        return
    _NO_CONFIG_SAID[0] = True
    warnings.warn(
        ClusterConfigWarning(
            "There is no config_file: the jobs go to Slurm's default partition without a memory "
            f"request, and their CPUs are counted for {settings['mem_per_cpu']:g} GB a CPU; give "
            f"config_file (or set {CONFIG_FILE_VARIABLE}).",
            "petakit5d:jobs:noConfigFile",
        ),
        stacklevel=3,
    )


def cluster_config_value(
    config_file: str | os.PathLike[str] | None, name: str, value: Any = None
) -> Any:
    """cluster_config_value.m: the value of name in the file, else value

    No file, a missing file, another extension than .json/.mat or no such key give value (no
    file: PETAKIT5D_CONFIG_FILE's, if it is set).
    """
    config_file = config_file or os.environ.get(CONFIG_FILE_VARIABLE, "").strip()
    if not config_file or not os.path.exists(config_file):
        return value
    if os.path.splitext(os.fspath(config_file))[1] not in (".json", ".mat"):
        return value
    return ClusterConfig.load(config_file).get(name, value)
