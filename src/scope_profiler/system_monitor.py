"""Live CPU, memory and GPU load of the machine, for a dashboard or a log.

`SystemMonitor.sample` reads the load once: psutil for the CPU and the memory (the
``system-monitor`` extra), NVML for an NVIDIA GPU (the ``nvml`` extra), MLX's allocator on
Apple silicon when MLX is loaded. A GUI polls it once a second (picnic's pages do, over a
socket), off the simulation's thread, so a slow step does not stall it.

Each reading is optional: without psutil the sample says so (``"error"``), without a GPU (or
without ``nvidia-ml-py``) it has no ``"gpus"``.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

try:
    import psutil
except ImportError:  # the system-monitor extra brings it
    psutil = None

#: a sample younger than this [s] is reused: several readers share one reading, and
#: ``psutil.cpu_percent`` measures since the call before, so two readers would cut each other's window
MIN_AGE = 0.5


def _process_memory(nvml: Any, handle: Any, pid: int) -> int | None:
    """The GPU memory [bytes] held by process ``pid``, None if it holds none."""
    for process in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
        if process.pid == pid:
            return process.usedGpuMemory
    return None


def _try(read: Any) -> Any:
    """``read()``, or None where the device does not answer (not every GPU reports everything)."""
    try:
        return read()
    except Exception:
        return None


class SystemMonitor:
    """Reads the machine's load; one instance can serve several readers (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last: tuple[float, dict[str, Any]] | None = None
        self._process = psutil.Process() if psutil is not None else None
        self._nvml: Any = None
        self._nvml_tried = False
        if self._process is not None:
            # the first reading of a percentage is always 0: start the windows now
            psutil.cpu_percent(percpu=True)
            self._process.cpu_percent()

    def _nvidia(self) -> list[dict[str, Any]]:
        if not self._nvml_tried:
            self._nvml_tried = True
            try:
                import pynvml

                pynvml.nvmlInit()
                self._nvml = pynvml
            except Exception:  # no package, no driver or no device
                self._nvml = None
        nvml = self._nvml
        if nvml is None:
            return []
        gpus = []
        pid = os.getpid()
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            name = nvml.nvmlDeviceGetName(handle)
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            gpu = {
                "name": name.decode() if isinstance(name, bytes) else name,
                "util": _try(
                    lambda handle=handle: nvml.nvmlDeviceGetUtilizationRates(handle).gpu
                ),
                "mem_used": memory.used,
                "mem_total": memory.total,
                "process_mem": _try(
                    lambda handle=handle: _process_memory(nvml, handle, pid)
                ),
                "temperature": _try(
                    lambda handle=handle: nvml.nvmlDeviceGetTemperature(
                        handle, nvml.NVML_TEMPERATURE_GPU
                    )
                ),
                "power": _try(
                    lambda handle=handle: nvml.nvmlDeviceGetPowerUsage(handle) / 1000
                ),
            }
            gpus.append(gpu)
        return gpus

    def _metal(self) -> list[dict[str, Any]]:
        # Apple's GPU shares the memory: only what this process's MLX arrays hold is known, and
        # only once something else has imported mlx (this does not load it)
        mlx = sys.modules.get("mlx.core")
        if mlx is None:
            return []
        active = _try(lambda: mlx.get_active_memory())
        if active is None:
            return []
        return [
            {
                "name": "Apple GPU (MLX)",
                "util": None,
                "mem_used": None,
                "mem_total": None,
                "process_mem": active,
                "temperature": None,
                "power": None,
            }
        ]

    def _gpus(self) -> list[dict[str, Any]]:
        return self._nvidia() + self._metal()

    def _read(self) -> dict[str, Any]:
        sample: dict[str, Any] = {"t": time.time()}
        if psutil is None:
            sample["error"] = "psutil is missing: uv pip install psutil"
        else:
            cores = psutil.cpu_percent(percpu=True)
            sample["cpu"] = {
                "total": sum(cores) / max(len(cores), 1),
                "cores": cores,
            }
            with self._process.oneshot():
                sample["process"] = {
                    "cpu": self._process.cpu_percent(),
                    "rss": self._process.memory_info().rss,
                    "threads": self._process.num_threads(),
                }
            memory = psutil.virtual_memory()
            sample["memory"] = {
                "used": memory.total - memory.available,
                "total": memory.total,
            }
        gpus = self._gpus()
        if gpus:
            sample["gpus"] = gpus
        return sample

    def sample(self) -> dict[str, Any]:
        """The load now: CPU, process, memory and GPUs (see the keys below).

        ``t`` the Unix time [s]; ``cpu`` ``{"total", "cores"}`` the percent busy of the machine and
        of each logical core; ``process`` ``{"cpu", "rss", "threads"}`` this server's CPU time as a
        percent of one core (200: two cores busy) and its resident memory [bytes]; ``memory``
        ``{"used", "total"}`` [bytes] of the machine; ``gpus`` a list of ``{"name", "util", "mem_used",
        "mem_total", "process_mem", "temperature", "power"}`` (None where unknown; percent, bytes,
        °C, W). A sample younger than `MIN_AGE` is returned again.
        """
        with self._lock:
            now = time.monotonic()
            if self._last is not None and now - self._last[0] < MIN_AGE:
                return self._last[1]
            sample = self._read()
            self._last = (now, sample)
            return sample
