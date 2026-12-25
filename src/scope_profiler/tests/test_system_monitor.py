"""The system monitor: the machine's CPU, memory and GPU load."""

import sys
import types

import pytest

from scope_profiler import system_monitor as resources

psutil = pytest.importorskip("psutil")


def test_a_sample_has_cpu_process_and_memory():
    sample = resources.SystemMonitor().sample()
    cores = sample["cpu"]["cores"]
    assert len(cores) == psutil.cpu_count()
    assert 0 <= sample["cpu"]["total"] <= 100
    assert sample["process"]["rss"] > 0 and sample["process"]["threads"] >= 1
    assert 0 < sample["memory"]["used"] <= sample["memory"]["total"]


def test_a_young_sample_is_reused_and_an_old_one_read_again(monkeypatch):
    sampler = resources.SystemMonitor()
    first = sampler.sample()
    assert sampler.sample() is first
    monkeypatch.setattr(resources, "MIN_AGE", 0.0)
    assert sampler.sample() is not first


def test_without_psutil_the_sample_says_so(monkeypatch):
    monkeypatch.setattr(resources, "psutil", None)
    sample = resources.SystemMonitor().sample()
    assert "psutil" in sample["error"] and "cpu" not in sample


def test_an_nvidia_gpu_is_read_through_nvml(monkeypatch):
    class Process:
        pid = __import__("os").getpid()
        usedGpuMemory = 2**30

    nvml = types.SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetName=lambda h: b"Test GPU",
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(
            used=2**31, total=2**33
        ),
        nvmlDeviceGetUtilizationRates=lambda h: types.SimpleNamespace(gpu=42),
        nvmlDeviceGetTemperature=lambda h, kind: 61,
        nvmlDeviceGetPowerUsage=lambda h: 123000,
        nvmlDeviceGetComputeRunningProcesses=lambda h: [Process()],
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    (gpu,) = resources.SystemMonitor().sample()["gpus"]
    assert gpu == {
        "name": "Test GPU",
        "util": 42,
        "mem_used": 2**31,
        "mem_total": 2**33,
        "process_mem": 2**30,
        "temperature": 61,
        "power": 123.0,
    }


def test_a_gpu_that_does_not_report_a_reading_gives_none(monkeypatch):
    nvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetName=lambda h: "Old GPU",
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=1, total=2),
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    (gpu,) = resources.SystemMonitor().sample()["gpus"]
    assert (
        gpu["util"] is None
        and gpu["temperature"] is None
        and gpu["process_mem"] is None
    )


def test_without_a_gpu_the_sample_has_no_gpus(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)  # the import fails
    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    assert "gpus" not in resources.SystemMonitor().sample()


def test_mlx_memory_is_reported_where_mlx_is_loaded(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setitem(
        sys.modules, "mlx.core", types.SimpleNamespace(get_active_memory=lambda: 1234)
    )
    (gpu,) = resources.SystemMonitor().sample()["gpus"]
    assert gpu["process_mem"] == 1234 and gpu["util"] is None
