"""Tests for the Chrome Trace / Perfetto exporter."""

import asyncio
import json
import threading

import numpy as np
import pytest

from scope_profiler import ProfileManager, read_h5
from scope_profiler.chrome_trace_export import (
    build_chrome_trace_document,
    export_chrome_trace,
)
from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.perf_events import PerfEventTotals
from scope_profiler.post_processing import export_main
from scope_profiler.profile_manager import RankPayload
from scope_profiler.tests.test_post_processing import _write_sample_h5


def _profile(tmp_path):
    path = tmp_path / "run.h5"
    _write_sample_h5(
        path,
        {
            0: {
                "main": ([0], [100 * 1_000_000]),
                "solve": ([20 * 1_000_000], [80 * 1_000_000]),
            },
        },
    )
    return read_h5(path)


def test_build_document_emits_process_thread_and_duration_events(tmp_path):
    document = build_chrome_trace_document(_profile(tmp_path), label="demo")

    assert document["metadata"]["name"] == "demo"
    events = document["traceEvents"]
    assert [event["ph"] for event in events[:2]] == ["M", "M"]
    durations = [event for event in events if event["ph"] == "X"]
    assert [(event["name"], event["ts"], event["dur"]) for event in durations] == [
        ("main", 0.0, 100_000.0),
        ("solve", 20_000.0, 60_000.0),
    ]
    assert {event["pid"] for event in events} == {0}
    assert {event["tid"] for event in durations} == {0}


def test_export_chrome_trace_writes_json(tmp_path):
    output = tmp_path / "out" / "profile.trace.json"
    written = export_chrome_trace(_profile(tmp_path), output, verbose=False)

    assert written == [output]
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["traceEvents"]
    assert document["traceEvents"][-1]["name"] == "solve"


def test_cli_export_chrome_trace(tmp_path, capsys):
    profile = tmp_path / "run.h5"
    _write_sample_h5(profile, {0: {"work": ([0], [1_000_000])}})

    export_main(["chrome-trace", str(profile), "-o", str(tmp_path / "out")])

    output = tmp_path / "out" / "profile.trace.json"
    assert output.exists()
    assert "ui.perfetto.dev" in capsys.readouterr().out


def _lanes(document):
    return [
        event["args"]
        for event in document["traceEvents"]
        if event["name"] == "thread_name"
    ]


def test_threads_and_tasks_get_a_lane_each(tmp_path):
    def work(manager):
        with manager.profile_region("work"):
            pass

    threads = ProfileManager()
    with threads.session(
        track_threads=True,
        verbose=False,
        return_results=True,
        file_path=str(tmp_path / "threads.h5"),
    ) as run:
        work(threads)
        worker = threading.Thread(target=work, args=(threads,), name="worker")
        worker.start()
        worker.join()
    document = build_chrome_trace_document(run.results)
    lanes = _lanes(document)
    assert [lane["lane"] for lane in lanes] == ["thread", "thread"]
    assert "worker" in lanes[1]["name"]
    assert lanes[1]["ident"] == run.results.threads[0][1].ident
    calls = [event for event in document["traceEvents"] if event["name"] == "work"]
    assert sorted(event["tid"] for event in calls) == [0, 1]

    tasks = ProfileManager()

    async def job():
        with tasks.profile_region("work"):
            await asyncio.sleep(0)

    async def main():
        await asyncio.gather(job(), job())

    with tasks.session(
        track_async=True,
        verbose=False,
        return_results=True,
        file_path=str(tmp_path / "tasks.h5"),
    ) as run:
        asyncio.run(main())
    lanes = _lanes(build_chrome_trace_document(run.results))
    lanes = [lane for lane in lanes if lane["lane"] == "async task"]
    assert len(lanes) == 2
    assert lanes[0]["task_index"] != lanes[1]["task_index"]


def test_counters_and_source_are_exported(tmp_path):
    path = tmp_path / "counters.h5"
    payload = RankPayload(
        regions={"work": (np.asarray([0]), np.asarray([2_000_000]))},
        likwid={},
        likwid_environment={},
        sources={"work": ("app.py", 7, "with region:")},
        perf_events={"work": PerfEventTotals(calls=1, values={"cycles": 12})},
    )
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload)

    events = build_chrome_trace_document(read_h5(path))["traceEvents"]
    (call,) = [event for event in events if event["ph"] == "X"]
    assert (call["args"]["source_file"], call["args"]["source_line"]) == ("app.py", 7)
    (counter,) = [event for event in events if event["ph"] == "C"]
    assert counter["name"] == "perf events: work"
    assert counter["ts"] == 2000.0
    assert counter["args"] == {"cycles": 12, "calls": 1}


def test_several_runs_get_a_file_each(tmp_path, capsys):
    run = _profile(tmp_path)
    written = export_chrome_trace([run, run], tmp_path / "all.trace.json")

    assert len(set(written)) == 2
    assert all(path.name.startswith("all_") for path in written)
    assert capsys.readouterr().out.count("Wrote ") == 2
    with pytest.raises(ValueError, match="Invalid rank requested: 5"):
        build_chrome_trace_document(run, ranks=5)
