"""The cgroup's memory limit (``core.memory.cgroup_memory_limit``: the smallest limit on this
process's cgroup path, the mount's root included, where a container sees its own limit; v2
``memory.max``, v1 ``memory.limit_in_bytes``) caps the job framework's local pool when it is
lower than getSystemMemory, which outside Slurm is ``MemTotal``, a container's host memory.
Every other caller keeps MATLAB's getSystemMemory (the stitch frame's MIP files depend on it)."""

from __future__ import annotations

import math

from petakit5d.core import memory
from petakit5d.jobs import local

GB = 2**30
MEMINFO = "MemTotal:       263840768 kB\nMemFree: 1 kB\n"  # 251.6 GB


def fake_fs(files: dict):
    def read(path):
        if path not in files:
            raise OSError(path)
        return files[path]

    return read


def no_run(cmd):
    raise AssertionError(f"unexpected command {cmd}")


def test_v2_the_smallest_limit_on_the_path():
    fs = {
        "/proc/self/cgroup": "0::/user.slice/user-1.slice/session-3.scope\n",
        "/sys/fs/cgroup/user.slice/memory.max": "max\n",
        "/sys/fs/cgroup/user.slice/user-1.slice/memory.max": f"{24 * GB}\n",
        "/sys/fs/cgroup/user.slice/user-1.slice/session-3.scope/memory.max": f"{32 * GB}\n",
    }
    assert memory.cgroup_memory_limit(fake_fs(fs)) == 24


def test_v2_a_container_sees_its_limit_at_the_root():
    fs = {"/proc/self/cgroup": "0::/\n", "/sys/fs/cgroup/memory.max": f"{16 * GB}\n"}
    assert memory.cgroup_memory_limit(fake_fs(fs)) == 16


def test_v1_limit_and_its_huge_number_for_none():
    fs = {
        "/proc/self/cgroup": "11:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes": f"{12 * GB}\n",
    }
    assert memory.cgroup_memory_limit(fake_fs(fs)) == 12
    fs["/sys/fs/cgroup/memory/memory.limit_in_bytes"] = "9223372036854771712\n"
    assert math.isnan(memory.cgroup_memory_limit(fake_fs(fs)))


def test_no_limit_or_no_cgroup_is_nan():
    assert math.isnan(memory.cgroup_memory_limit(fake_fs({})))
    fs = {"/proc/self/cgroup": "0::/\n", "/sys/fs/cgroup/memory.max": "max\n"}
    assert math.isnan(memory.cgroup_memory_limit(fake_fs(fs)))


def test_getsystemmemory_stays_memtotal_under_a_lower_limit():
    # (MATLAB's rule: the cgroup's limit is the pool's alone)
    total = 263840768 / 1024**2
    fs = {"/proc/meminfo": MEMINFO, "/proc/self/cgroup": "0::/a/b\n",
          "/sys/fs/cgroup/a/memory.max": f"{8 * GB}\n"}  # fmt: skip
    assert memory.linux_memory({}, fake_fs(fs), no_run) == total
    assert memory.cgroup_memory_limit(fake_fs(fs)) == 8


def test_the_pool_takes_the_lower_limit(monkeypatch):
    monkeypatch.setattr(memory, "get_system_memory", lambda: 251.6)
    monkeypatch.setattr(memory, "cgroup_memory_limit", lambda: 16.0)
    assert local._system_memory() == 16.0
    # half of 16 GB at 2 + 2 GB per worker
    assert local.pool_worker_num(8, 2.0) == 2
    monkeypatch.setattr(memory, "cgroup_memory_limit", lambda: math.nan)
    assert local._system_memory() == 251.6
    monkeypatch.setattr(memory, "cgroup_memory_limit", lambda: 512.0)
    assert local._system_memory() == 251.6
    monkeypatch.setattr(memory, "get_system_memory", lambda: math.nan)
    assert local._system_memory() == 512.0


def test_the_stitch_mips_keep_getsystemmemory(monkeypatch):
    # (the frame's choice of MIP files: MATLAB's getSystemMemory, not the cgroup's limit)
    from petakit5d.stitch import block

    monkeypatch.setattr(memory, "get_system_memory", lambda: 251.6)
    monkeypatch.setattr(memory, "cgroup_memory_limit", lambda: 16.0)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert block.mip_memory(False) == 251.6
    assert block.mip_memory(True) == 251.6
