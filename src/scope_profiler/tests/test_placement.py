"""Tests for recording and reporting where the ranks ran."""

import os
import socket

import pytest

from scope_profiler import ProfileManager, read_h5
from scope_profiler.inspection import inspect_file
from scope_profiler.placement import (
    collect_placement,
    decode_placement,
    host_label,
    number_ranges,
    placement_report,
    prepare_placement,
)


def test_collect_placement_reports_this_process():
    entry = collect_placement()

    assert entry["hostname"] == socket.gethostname()
    assert entry["cpus"] is None or entry["cpus"] == sorted(entry["cpus"])
    assert isinstance(entry["numa_nodes"], list)
    assert entry["host_numa_nodes"] is None or entry["host_numa_nodes"] >= 0


def test_prepare_placement_replaces_host_names_with_indices():
    entries = [
        {
            "hostname": "n1",
            "cpus": [0, 1],
            "numa_nodes": [0],
            "host_numa_nodes": 2,
        },
        {
            "hostname": "n2",
            "cpus": [8, 9],
            "numa_nodes": [1],
            "host_numa_nodes": 2,
        },
        {
            "hostname": "n1",
            "cpus": [2, 3],
            "numa_nodes": [0],
            "host_numa_nodes": 2,
        },
    ]

    minimal = prepare_placement(entries)
    assert [entry["host"] for entry in minimal] == [0, 1, 0]
    assert all("hostname" not in entry for entry in minimal)

    full = prepare_placement(entries, detail="full")
    assert [entry["hostname"] for entry in full] == ["n1", "n2", "n1"]
    assert full[2]["cpus"] == [2, 3]


def test_affinity_falls_back_to_none_when_the_os_cannot_report_it(monkeypatch):
    import scope_profiler.placement as placement

    monkeypatch.delattr(placement.os, "sched_getaffinity", raising=False)
    assert placement._affinity_cpus() is None

    def failing(_pid):
        raise OSError("no such process")

    monkeypatch.setattr(placement.os, "sched_getaffinity", failing, raising=False)
    assert placement._affinity_cpus() is None


def test_sysfs_failures_leave_the_nodes_unknown(monkeypatch):
    import scope_profiler.placement as placement

    assert placement._numa_nodes(None) == []

    def failing(_path):
        raise OSError("no sysfs")

    monkeypatch.setattr(placement.os, "listdir", failing)
    assert placement._numa_nodes([0, 1]) == []
    assert placement._host_numa_nodes() is None


def test_decode_placement_accepts_dicts_json_and_missing_values():
    entry = {"host": 0, "cpus": [0], "numa_nodes": [0], "host_numa_nodes": 1}

    assert decode_placement(entry) == [entry]
    assert decode_placement([entry]) == [entry]
    assert decode_placement(['{"host": 0, "cpus": [0]}']) == [
        {"host": 0, "cpus": [0]},
    ]
    assert decode_placement([b'{"host": 0, "cpus": [0]}']) == [
        {"host": 0, "cpus": [0]},
    ]
    # A truncated or hand-edited record is skipped, not fatal.
    assert decode_placement(['{"host": ']) == []
    assert decode_placement(None) == []


def test_placement_report_groups_ranks_per_node_and_flags_packing():
    entries = [
        # Four ranks packed on node 0 of a four-node host.
        {"host": 0, "cpus": [0], "numa_nodes": [0], "host_numa_nodes": 4},
        {"host": 0, "cpus": [1], "numa_nodes": [0], "host_numa_nodes": 4},
        {"host": 0, "cpus": [1, 2], "numa_nodes": [0], "host_numa_nodes": 4},
        # Another host spreads its two ranks over its two nodes.
        {"host": 1, "cpus": [0], "numa_nodes": [0], "host_numa_nodes": 2},
        {"host": 1, "cpus": [4], "numa_nodes": [1], "host_numa_nodes": 2},
    ]

    report = placement_report(entries)

    assert [host["host"] for host in report["hosts"]] == [0, 1]
    assert report["hosts"][0]["ranks"] == [0, 1, 2]
    assert report["hosts"][0]["numa"] == {0: [0, 1, 2]}
    assert report["hosts"][1]["numa"] == {0: [3], 1: [4]}
    warnings = "\n".join(report["warnings"])
    assert "host 0: its 3 rank(s) sit on 1 of its 4 NUMA nodes" in warnings
    assert "node(s) 1-3 are idle" in warnings
    assert "host 0: 1 CPU(s) are shared" in warnings
    assert "CPU 1 by ranks 1-2" in warnings
    assert "host 1" not in warnings


def test_placement_report_stays_quiet_without_affinity():
    """An OS that cannot report affinity must not look like a packed run."""
    report = placement_report(
        [
            {
                "host": 0,
                "cpus": None,
                "numa_nodes": [],
                "host_numa_nodes": 4,
            },
        ],
    )

    assert report["warnings"] == []


def test_host_label_uses_the_name_only_when_recorded():
    assert host_label({"host": 2, "hostname": "node17"}) == "node17"
    assert host_label({"host": 2}) == "host 2"


def test_number_ranges():
    assert number_ranges([0, 1, 2, 5, 7, 8]) == "0-2, 5, 7-8"
    assert number_ranges([]) == "-"


def test_inspect_prints_the_placement_and_warns(tmp_path, capsys, monkeypatch):
    placement = {
        "hostname": "node0",
        "cpus": [0],
        "numa_nodes": [0],
        "host_numa_nodes": 2,
    }
    # A serial run has one rank; stand in for a packed MPI run instead.
    monkeypatch.setattr(
        "scope_profiler.placement.collect_placement",
        lambda: dict(placement),
    )
    path = tmp_path / "placement.h5"
    ProfileManager.setup(
        file_path=str(path),
        label="packed",
        metadata_detail="minimal",
    )
    with ProfileManager.profile_region("solve"):
        pass
    ProfileManager.finalize(verbose=False)

    inspect_file(path)
    out = capsys.readouterr().out

    assert "Placement (1 rank(s) on 1 host(s))" in out
    assert "host 0: 1 rank(s) (ranks 0), 1 NUMA node(s)" in out
    assert "node 0: 1 rank(s) (ranks 0)" in out
    assert "sit on 1 of its 2 NUMA nodes" in out
    # The raw per-rank records are not dumped under "Other".
    assert "host_numa_nodes" not in out


def test_placement_round_trips_for_a_serial_run(tmp_path):
    path = tmp_path / "serial.h5"
    ProfileManager.setup(file_path=str(path), metadata_detail="full")
    with ProfileManager.profile_region("solve"):
        pass
    results = ProfileManager.finalize(verbose=False, return_results=True)

    assert len(results.rank_placement) == 1
    entry = results.rank_placement[0]
    assert entry["hostname"] == socket.gethostname()
    assert entry["host"] == 0
    assert read_h5(path).rank_placement == results.rank_placement


def test_placement_is_recorded_inside_results_but_not_in_minimal_files(tmp_path):
    path = tmp_path / "minimal.h5"
    ProfileManager.setup(file_path=str(path), metadata_detail="minimal")
    with ProfileManager.profile_region("solve"):
        pass
    results = ProfileManager.finalize(verbose=False, return_results=True)

    assert results.rank_placement
    assert "hostname" not in results.rank_placement[0]
    assert "hostname" not in read_h5(path).rank_placement[0]
    assert socket.gethostname().encode() not in path.read_bytes()


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity"),
    reason="CPU affinity is a Linux feature",
)
def test_cpu_affinity_is_this_process_cpuset():
    entry = collect_placement()

    assert entry["cpus"] == sorted(os.sched_getaffinity(0))
