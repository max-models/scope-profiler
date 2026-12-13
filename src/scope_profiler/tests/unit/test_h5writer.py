"""The write side of the HDF5 layout, and its contract with the reader."""

import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from scope_profiler import EventDataUnavailableError, read_h5, read_h5_summary
from scope_profiler.h5reader import SummaryDataUnavailable
from scope_profiler.h5schema import (
    CURRENT_SCHEMA_VERSION,
    SCHEMA_ATTRIBUTE,
    HDF5SchemaError,
)
from scope_profiler.h5writer import ProfilingWriter, write_metadata, write_rank_payload
from scope_profiler.profile_manager import RankPayload
from scope_profiler.summary import region_rows

NS = 1_000_000_000


def payload(
    regions=None,
    likwid=None,
    environment=None,
    line_profile=None,
    exclusive_totals=None,
) -> RankPayload:
    """A RankPayload with plain int64 timestamp arrays."""
    return RankPayload(
        regions={
            name: tuple(np.asarray(values, dtype=np.int64) for values in arrays)
            for name, arrays in (regions or {}).items()
        },
        likwid=likwid or {},
        likwid_environment=environment or {},
        line_profile=line_profile,
        exclusive_totals=exclusive_totals,
    )


def test_rank_group_holds_the_recorded_timestamps(tmp_path):
    path = tmp_path / "one_rank.h5"
    with ProfilingWriter(path, {"hostname": "node0"}) as writer:
        assert writer.write_rank(0, payload({"solve": ([0, 3 * NS], [2 * NS, 5 * NS])}))

    with h5py.File(path, "r") as handle:
        assert handle.attrs[SCHEMA_ATTRIBUTE] == CURRENT_SCHEMA_VERSION
        # Schema 3: the first value of a run is its absolute start and the
        # rest are gaps, and the second column is durations, not end stamps.
        assert handle["events/start_deltas"][()].tolist() == [0, 3 * NS]
        assert handle["events/durations"][()].tolist() == [2 * NS, 2 * NS]
        # The reader recovers metadata from the top level, never from a rank.
        assert handle.attrs["storage_layout"] == "columnar"
        assert handle["metadata"].attrs["hostname"] == "node0"


def test_summary_reader_matches_eager_scalar_statistics_without_reading_events(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "summary.h5"
    with ProfilingWriter(path, {"mpi_size": 2}) as writer:
        writer.write_rank(
            0,
            payload(
                {
                    "solve": (
                        [0, 10 * NS, 20 * NS],
                        [2 * NS, 14 * NS, 26 * NS],
                        [7, 11, 13],
                    ),
                },
                exclusive_totals={"solve": 9 * NS},
            ),
        )
        writer.write_rank(
            1,
            payload(
                {"solve": ([3 * NS, 30 * NS], [8 * NS, 38 * NS])},
                exclusive_totals={"solve": 13 * NS},
            ),
        )

    eager_row = region_rows(read_h5(path), sort="total")[0]
    original_getitem = h5py.Dataset.__getitem__

    def reject_event_reads(dataset, key):
        if dataset.name.startswith("/events/"):
            raise AssertionError(f"summary reader touched {dataset.name}")
        return original_getitem(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", reject_event_reads)
    summary_results = read_h5_summary(path, fallback=False)
    summary_row = region_rows(summary_results, sort="total")[0]

    for key in (
        "calls",
        "total",
        "avg",
        "min",
        "max",
        "first",
        "last",
        "std",
        "imbalance",
        "start",
    ):
        assert summary_row[key] == pytest.approx(eager_row[key])
    assert summary_row["p95"] is None
    summary_region = summary_results["solve"]
    assert summary_region.average_duration == pytest.approx(eager_row["avg"])
    assert summary_region.min_duration == pytest.approx(eager_row["min"])
    assert summary_region.max_duration == pytest.approx(eager_row["max"])
    assert summary_region.std_duration == pytest.approx(eager_row["std"])
    assert summary_region.p95_duration is None
    assert summary_region.exclusive_duration == pytest.approx(22.0)
    assert summary_region.gpu_total_duration == pytest.approx(31e-9)
    assert summary_region.gpu_average_duration == pytest.approx(31 / 3 * 1e-9)
    assert summary_results.has_event_data is False
    assert summary_region.has_event_data is False
    with pytest.raises(EventDataUnavailableError, match="read_h5"):
        summary_results.events()
    with pytest.raises(EventDataUnavailableError, match="read_h5"):
        summary_results.call_stack()
    with pytest.raises(EventDataUnavailableError, match="read_h5"):
        summary_region[0].events()


def test_summary_reader_filters_regions_and_ranks(tmp_path):
    path = tmp_path / "filtered.h5"
    with ProfilingWriter(path, {"mpi_size": 2}) as writer:
        writer.write_rank(0, payload({"solve": ([0], [NS]), "other": ([0], [2 * NS])}))
        writer.write_rank(
            1,
            payload({"solve": ([0], [2 * NS]), "other": ([0], [3 * NS])}),
        )

    loaded = read_h5_summary(
        path,
        fallback=False,
        regions="solve",
        ranks=1,
        include_likwid=False,
        include_line_profile=False,
    )
    assert loaded.region_names == ["solve"]
    assert loaded["solve"].ranks == [1]
    assert loaded["solve"].total_duration == pytest.approx(2.0)
    assert loaded.num_ranks == 2


def test_summary_reader_validates_fixed_index_structure(tmp_path):
    path = tmp_path / "invalid_summary.h5"
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload({"solve": ([0], [NS])}))
    with h5py.File(path, "r+") as handle:
        summary = handle["rank_region_index/summary_statistics"]
        data = summary[()]
        del handle["rank_region_index/summary_statistics"]
        handle["rank_region_index"].create_dataset(
            "summary_statistics",
            data=np.zeros(len(data), dtype=[("total", "i8")]),
        )
    with pytest.raises(HDF5SchemaError, match="missing field"):
        read_h5_summary(path, fallback=False)


def test_summary_reader_can_skip_auxiliary_data(tmp_path, monkeypatch):
    path = tmp_path / "auxiliary.h5"
    record = {
        "region": "solve",
        "filename": "app.py",
        "function": "solve",
        "first_lineno": 10,
        "line_numbers": np.asarray([11]),
        "hits": np.asarray([1]),
        "times": np.asarray([10.0]),
        "unit": 1e-9,
    }
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload({"solve": ([0], [NS])}, line_profile=[record]))
    loaded = read_h5_summary(path, fallback=False, include_line_profile=False)
    assert loaded.line_profile == {}


@pytest.mark.skipif(
    not Path("/proc/self/statm").exists(),
    reason="Linux RSS unavailable",
)
def test_summary_reader_rss_does_not_scale_with_event_count(tmp_path):
    path = tmp_path / "rss.h5"
    count = 250_000
    starts = np.arange(count, dtype=np.int64)
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload({"solve": (starts, starts + 1)}))

    script = """
import resource, sys
from scope_profiler import read_h5_summary
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
result = read_h5_summary(sys.argv[1], fallback=False, include_likwid=False, include_line_profile=False)
assert result['solve'].num_calls == 250000
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(after - before)
"""
    env = os.environ.copy()
    source_root = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = source_root + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    # Linux reports KiB; the summary path should stay comfortably below the
    # event payload size rather than materializing hundreds of thousands of rows.
    assert int(completed.stdout.strip()) < 16 * 1024


def test_summary_reader_falls_back_for_older_schema_two_files(tmp_path):
    path = tmp_path / "old_schema_two.h5"
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload({"solve": ([0], [NS])}))
    with h5py.File(path, "r+") as handle:
        del handle["rank_region_index/summary_statistics"]

    assert read_h5_summary(path)["solve"].total_duration == pytest.approx(1.0)
    with pytest.raises(SummaryDataUnavailable, match="summary statistics"):
        read_h5_summary(path, fallback=False)


def test_legacy_file_without_schema_version_still_reads(tmp_path):
    """Files produced before schema versioning remain compatible."""
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as handle:
        handle.create_group("metadata")
        regions = handle.create_group("rank0/regions/solve")
        regions.create_dataset("start_times", data=np.asarray([0], dtype=np.int64))
        regions.create_dataset("end_times", data=np.asarray([NS], dtype=np.int64))

    assert read_h5(path)["solve"].num_calls == 1


@pytest.mark.parametrize("version", [0, 4, "one"])
def test_reader_rejects_invalid_or_unsupported_schema_version(tmp_path, version):
    path = tmp_path / "unsupported.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs[SCHEMA_ATTRIBUTE] = version

    with pytest.raises(HDF5SchemaError, match="schema version"):
        read_h5(path)


def test_gpu_durations_round_trip_when_present(tmp_path):
    path = tmp_path / "gpu_timing.h5"
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload({"solve": ([0, NS], [NS, 3 * NS], [7, 11])}))

    with h5py.File(path, "r") as handle:
        gpu = handle["events/gpu_durations"]
        assert gpu[()].tolist() == [7, 11]

    region = read_h5(path)["solve"]
    assert region.has_gpu_timing is True
    assert region.gpu_durations.tolist() == pytest.approx([7e-9, 11e-9])
    assert region[0].gpu_durations_ns.tolist() == [7, 11]


def test_line_profile_round_trips(tmp_path):
    path = tmp_path / "line_profile.h5"
    record = {
        "region": "solve",
        "filename": "app.py",
        "function": "solve",
        "first_lineno": 10,
        "line_numbers": np.asarray([11, 12], dtype=np.int64),
        "hits": np.asarray([1, 5], dtype=np.int64),
        "times": np.asarray([10.0, 25.0]),
        "unit": 1e-9,
    }
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload({"solve": ([0], [NS])}, line_profile=[record]))

    with h5py.File(path, "r") as handle:
        group = handle["rank0/line_profile/0"]
        assert group.attrs["function"] == "solve"
        assert group["line_numbers"][()].tolist() == [11, 12]

    loaded = read_h5(path).line_profile[0][0]
    assert loaded["filename"] == "app.py"
    assert loaded["hits"].tolist() == [1, 5]
    assert loaded["unit"] == pytest.approx(1e-9)


def test_columnar_event_datasets_are_shared_and_resizable(tmp_path):
    path = tmp_path / "sparse.h5"
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload({"sparse": (range(5), range(1, 6))}))

    with h5py.File(path, "r") as handle:
        dataset = handle["events/start_deltas"]
        assert dataset.shape == (5,)
        # Still growable: this writer did not ask to be repacked, because a
        # file another rank may still append to must stay resizable.
        assert dataset.chunks is not None
        assert dataset.maxshape == (None,)


def test_publishing_stores_a_small_profile_contiguously(tmp_path):
    """``repack=True`` trades growability for the chunk overhead it costs."""
    path = tmp_path / "published.h5"
    with ProfilingWriter(path, repack=True) as writer:
        writer.write_rank(0, payload({"sparse": (range(5), range(1, 6))}))

    with h5py.File(path, "r") as handle:
        dataset = handle["events/start_deltas"]
        assert dataset.shape == (5,)
        assert dataset.chunks is None
    assert read_h5(path)["sparse"][0].num_calls == 5


@pytest.mark.parametrize("compression", ["gzip", "lzf"])
def test_timestamp_compression_and_chunk_size_round_trip(tmp_path, compression):
    path = tmp_path / f"{compression}.h5"
    starts = np.arange(25, dtype=np.int64)
    ends = starts + 7
    with ProfilingWriter(
        path,
        compression=compression,
        compression_level=4 if compression == "gzip" else None,
        chunk_size=8,
    ) as writer:
        writer.write_rank(0, payload({"solve": (starts, ends)}))

    with h5py.File(path, "r") as handle:
        dataset = handle["events/start_deltas"]
        assert dataset.compression == compression
        assert dataset.chunks == (8,)
        assert dataset.shuffle is True
        if compression == "gzip":
            assert dataset.compression_opts == 4
    assert read_h5(path)["solve"][0].start_times_ns.tolist() == starts.tolist()


def test_chunking_can_be_enabled_without_compression(tmp_path):
    path = tmp_path / "chunked.h5"
    with ProfilingWriter(path, chunk_size=4) as writer:
        writer.write_rank(0, payload({"solve": (range(10), range(1, 11))}))

    with h5py.File(path, "r") as handle:
        dataset = handle["events/start_deltas"]
        assert dataset.compression is None
        assert dataset.chunks == (4,)


def test_a_rank_with_nothing_recorded_gets_no_group(tmp_path):
    """Rank groups are exactly the ranks that have something to report."""
    path = tmp_path / "one_silent.h5"
    with ProfilingWriter(path) as writer:
        assert writer.write_rank(0, payload({"solve": ([0], [NS])})) is True
        assert writer.write_rank(1, payload()) is False

    with h5py.File(path, "r") as handle:
        assert sorted(handle) == [
            "events",
            "metadata",
            "rank_region_index",
            "region_table",
        ]


def test_successful_writer_atomically_replaces_previous_file(tmp_path):
    path = tmp_path / "atomic.h5"
    with ProfilingWriter(path, {"generation": "old"}):
        pass

    with ProfilingWriter(path, {"generation": "new"}) as writer:
        # The old file remains readable until the context commits.
        with h5py.File(path, "r") as handle:
            assert handle["metadata"].attrs["generation"] == "old"
        writer.write_rank(0, payload({"solve": ([0], [NS])}))

    with h5py.File(path, "r") as handle:
        assert handle["metadata"].attrs["generation"] == "new"
        assert handle["region_table/names"][()].tolist() == [b"solve"]
    assert list(tmp_path.glob(".atomic.h5.*.tmp")) == []


def test_failed_writer_preserves_previous_file_and_discards_temporary(tmp_path):
    path = tmp_path / "atomic_failure.h5"
    with ProfilingWriter(path, {"generation": "old"}):
        pass

    with pytest.raises(RuntimeError, match="interrupted"):
        with ProfilingWriter(path, {"generation": "incomplete"}) as writer:
            writer.write_rank(0, payload({"solve": ([0], [NS])}))
            raise RuntimeError("interrupted")

    with h5py.File(path, "r") as handle:
        assert handle["metadata"].attrs["generation"] == "old"
        assert "rank0" not in handle
    assert list(tmp_path.glob(".atomic_failure.h5.*.tmp")) == []


def test_metadata_round_trips_through_the_reader(tmp_path):
    """The writer/reader contract, including list-valued attributes."""
    path = tmp_path / "meta.h5"
    metadata = {
        "hostname": "node0",
        "mpi_size": 2,
        "modules": ["gcc/12.3.0", "likwid/5.3"],
        "empty": [],
    }
    with ProfilingWriter(path, metadata) as writer:
        writer.write_rank(0, payload({"solve": ([0], [2 * NS])}))
        writer.write_rank(1, payload({"solve": ([0], [4 * NS])}))

    results = read_h5(path)
    assert results.metadata["hostname"] == "node0"
    assert results.metadata["mpi_size"] == 2
    assert results.metadata["modules"] == ["gcc/12.3.0", "likwid/5.3"]
    assert results.metadata["empty"] == []
    assert results.num_ranks == 2
    assert results["solve"].num_calls == 2
    assert results["solve"][1].total_duration == pytest.approx(4.0)


def test_write_metadata_creates_attrs_only(tmp_path):
    path = tmp_path / "bare.h5"
    with h5py.File(path, "w") as handle:
        write_metadata(handle, {"label": "run a"})
        assert list(handle["metadata"].keys()) == []
        assert handle["metadata"].attrs["label"] == "run a"


def test_write_metadata_stores_rank_placement_as_a_dataset(tmp_path):
    """Placement is per rank and can outgrow HDF5's attribute limit."""
    path = tmp_path / "placement.h5"
    placement = [
        {"host": 0, "cpus": [0, 1], "numa_nodes": [0], "host_numa_nodes": 2},
        {"host": 0, "cpus": [2, 3], "numa_nodes": [1], "host_numa_nodes": 2},
    ]
    with ProfilingWriter(path, {"rank_placement": placement}) as writer:
        writer.write_rank(0, payload({"solve": ([0], [2 * NS])}))

    assert read_h5(path).metadata["rank_placement"] == placement
    assert read_h5(path).rank_placement == placement
    with h5py.File(path, "r") as handle:
        assert "rank_placement" not in handle["metadata"].attrs
        assert handle["metadata/rank_placement"].shape == (2,)


def test_ranks_are_read_back_in_rank_order(tmp_path):
    """Pooled statistics sum per-rank arrays in order, so it must be stable.

    HDF5 iterates group names alphabetically, which puts "rank10" before
    "rank2"; the reader has to sort numerically or an 11+ rank file pools its
    durations in a different order than the run computed them in memory.
    """
    path = tmp_path / "many_ranks.h5"
    with ProfilingWriter(path) as writer:
        for rank in range(12):
            writer.write_rank(rank, payload({"solve": ([0], [(rank + 1) * NS])}))

    region = read_h5(path)["solve"]
    assert list(region.regions) == list(range(12))
    assert [r.total_duration for r in region.regions.values()] == [
        float(rank + 1) for rank in range(12)
    ]


def test_write_rank_payload_refuses_a_duplicate_rank(tmp_path):
    """Writing a rank twice is a bug in the receive loop, not something to merge."""
    path = tmp_path / "dup.h5"
    with h5py.File(path, "w") as handle:
        write_rank_payload(handle, 0, payload({"solve": ([0], [NS])}))
        with pytest.raises(ValueError):
            write_rank_payload(handle, 0, payload({"solve": ([0], [NS])}))


def test_regions_not_duplicated_across_ranks(tmp_path):
    """When multiple ranks have the same regions, they should not be duplicated.

    This is a regression test for an issue where region_names was built by
    appending every region from every rank, creating duplicates that could
    affect the final regions dict.
    """
    path = tmp_path / "multi_rank.h5"
    with ProfilingWriter(path) as writer:
        # Write 3 ranks with the same regions
        for rank in range(3):
            writer.write_rank(
                rank,
                payload(
                    {
                        "main": ([0], [10 * NS]),
                        "setup": ([0], [2 * NS]),
                        "solve": ([2 * NS], [9 * NS]),
                    },
                ),
            )

    results = read_h5(path)
    # Should have exactly 3 regions, not 9 (3 ranks * 3 regions)
    assert len(results.region_names) == 3
    assert set(results.region_names) == {"main", "setup", "solve"}

    # Each region should have data from all 3 ranks
    for region_name in ["main", "setup", "solve"]:
        region = results[region_name]
        assert len(region.regions) == 3
        assert set(region.regions.keys()) == {0, 1, 2}


def test_prof_export_no_split_timeline(tmp_path):
    """Verify prof export doesn't create split timelines or duplicate calls.

    This is a regression test for issue #167 where prof exports could show
    "two timelines" due to duplicate region entries or incorrect call stack
    reconstruction.
    """
    from scope_profiler.call_stack import build_call_arrays
    from scope_profiler.prof_export import build_pstats_dict

    path = tmp_path / "multi_rank.h5"
    with ProfilingWriter(path) as writer:
        # Write multiple ranks with multiple nested regions
        for rank in range(2):
            writer.write_rank(
                rank,
                payload(
                    {
                        "main": ([0], [100 * NS]),
                        "setup": ([0], [20 * NS]),
                        "solve": ([20 * NS], [90 * NS]),
                        "assemble": ([30 * NS], [60 * NS]),
                    },
                ),
            )

    results = read_h5(path)
    regions = results.get_regions()

    # Build call stack for rank 0
    calls = build_call_arrays(regions, rank=0)

    # Verify no duplicate calls - each region should appear only once per call
    region_names_in_calls = [calls.names[row] for row in calls.region_index.tolist()]
    call_counts = {}
    for name in region_names_in_calls:
        call_counts[name] = call_counts.get(name, 0) + 1

    # Each region should have exactly 1 call (no duplicates)
    for region_name, count in call_counts.items():
        assert count == 1, f"Region {region_name} appears {count} times in call stack"

    # Build pstats dict and verify structure
    stats = build_pstats_dict(calls)

    # Verify no duplicate entries in pstats
    stat_keys = list(stats.keys())
    assert len(stat_keys) == len(
        {key[2] for key in stat_keys},
    ), "Duplicate regions in pstats"

    # Verify each region appears exactly once
    region_entries = [key[2] for key in stat_keys if key[2] != "main"]
    assert region_entries.count("setup") <= 1
    assert region_entries.count("solve") <= 1
    assert region_entries.count("assemble") <= 1


def test_writer_carries_the_index_across_ranks_without_rereading_the_file(tmp_path):
    """The per-rank append must not scan columns that grow with every rank.

    Reading the region names and written ranks back out of the file on every
    write_rank() call makes writing a job quadratic in its rank count, so the
    writer keeps that state itself. Deleting the columns it would have read
    proves it is not reading them.
    """
    path = tmp_path / "carried.h5"
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload({"solve": ([0], [NS])}))
        del writer._file["region_table/names"]
        del writer._file["rank_region_index/ranks"]
        writer._file["region_table"].create_dataset(
            "names",
            shape=(1,),
            maxshape=(None,),
            dtype=h5py.string_dtype("utf-8"),
        )
        writer._file["region_table/names"][0] = "solve"
        writer._file["rank_region_index"].create_dataset(
            "ranks",
            shape=(1,),
            maxshape=(None,),
            dtype=np.uint32,
            data=[0],
        )

        writer.write_rank(1, payload({"assemble": ([0], [2 * NS])}))
        assert writer.index_state.names == ["solve", "assemble"]
        assert writer.index_state.ranks == {0, 1}

    results = read_h5(path)
    assert results["solve"].ranks == [0]
    assert results["assemble"].ranks == [1]


def test_index_state_can_be_handed_to_the_next_writer(tmp_path):
    """What the MPI relay does: reopen a file with the previous rank's index."""
    from scope_profiler.h5writer import ColumnarIndex

    path = tmp_path / "relayed.h5"
    with ProfilingWriter(path, atomic=False) as writer:
        writer.write_rank(0, payload({"solve": ([0], [NS])}))
        state = writer.index_state.state()

    assert state == {"names": ["solve"], "ranks": [0]}
    with ProfilingWriter.open_existing(
        path,
        index_state=ColumnarIndex(**state),
    ) as more:
        more.write_rank(1, payload({"solve": ([0], [3 * NS]), "io": ([0], [NS])}))
        with pytest.raises(ValueError):
            more.write_rank(0, payload({"solve": ([0], [NS])}))

    region = read_h5(path)["solve"]
    assert [data.total_duration for data in region.regions.values()] == [1.0, 3.0]
    assert read_h5(path)["io"].ranks == [1]


NESTED = {"outer": ([0, 200], [100, 300]), "inner": ([10, 250], [30, 280])}


def test_stored_exclusive_totals_match_reconstruction_exactly(tmp_path):
    """The run's own totals must equal what a reader derives from the events.

    They are two paths to the same number - the writer's, from the region
    set it holds in memory, and the reader's, from the call stack it rebuilds
    - so any difference would make a summary depend on which one ran.
    """
    from scope_profiler.call_stack import exclusive_totals_ns

    path = tmp_path / "totals.h5"
    regions = {
        name: tuple(np.asarray(v) for v in arrays) for name, arrays in NESTED.items()
    }
    totals = exclusive_totals_ns(regions)
    # outer spans 100+100ns with 20+30ns of inner inside it.
    assert totals == {"outer": 150, "inner": 50}

    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload(NESTED, exclusive_totals=totals))

    with h5py.File(path, "r") as handle:
        assert handle["rank_region_index/exclusive_totals"][()].tolist() == [150, 50]

    results = read_h5(path)
    served_from_file = results["outer"].exclusive_duration
    # Asking for the per-call values rebuilds the nesting; the total must not move.
    assert results["outer"][0].exclusive_durations_ns.tolist() == [80, 70]
    assert results["outer"].exclusive_duration == served_from_file == 150e-9


def test_a_file_without_stored_totals_still_reports_exclusive_time(tmp_path):
    """Files from before the column existed, and native-trace imports.

    A row with no stored total falls back to reconstructing the nesting, and
    appending to such a file backfills the column rather than failing.
    """
    path = tmp_path / "no_totals.h5"
    with ProfilingWriter(path, atomic=False) as writer:
        writer.write_rank(0, payload(NESTED))
    with h5py.File(path, "r+") as handle:
        # A file written before the column existed at all.
        del handle["rank_region_index/exclusive_totals"]

    assert read_h5(path)["outer"].exclusive_duration == 150e-9

    with ProfilingWriter.open_existing(path) as writer:
        writer.write_rank(
            1,
            payload(NESTED, exclusive_totals={"outer": 150, "inner": 50}),
        )

    with h5py.File(path, "r") as handle:
        # Rank 0's rows are backfilled as "not computed", rank 1's are stored.
        assert handle["rank_region_index/exclusive_totals"][()].tolist() == [
            -1,
            -1,
            150,
            50,
        ]
    assert read_h5(path)["outer"].exclusive_duration == 300e-9
