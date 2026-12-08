"""Read immutable examples of every supported storage format.

Round-trip tests prove that today's writer and reader agree. These fixtures
pin the stronger compatibility promise: today's reader still understands
bytes that were committed independently of the current writer.
"""

import base64
import gzip
from pathlib import Path

import h5py
import pytest

from scope_profiler import read_h5, read_json
from scope_profiler.native_trace import read_trace, read_trace_with_metadata

FIXTURES = Path(__file__).with_name("fixtures") / "compatibility"
STARTS = [10, 20, 40]
ENDS = [15, 33, 55]


def _decode_fixture(name: str, destination: Path, *, compressed: bool = False) -> Path:
    payload = base64.b64decode((FIXTURES / name).read_text(encoding="ascii"))
    destination.write_bytes(gzip.decompress(payload) if compressed else payload)
    return destination


@pytest.mark.parametrize("schema", [1, 2, 3])
def test_supported_hdf5_schemas_remain_readable(schema, tmp_path):
    path = _decode_fixture(
        f"hdf5-schema-{schema}.h5.gz.b64",
        tmp_path / f"schema-{schema}.h5",
        compressed=True,
    )

    with h5py.File(path, "r") as handle:
        # Schema 1 predates the attribute; absence is itself part of the
        # historical compatibility contract.
        assert int(handle.attrs.get("scope_profiler_schema", 1)) == schema
        assert ("scope_profiler_schema" in handle.attrs) == (schema >= 2)

    results = read_h5(path)
    region = results["solve"][0]
    assert results.num_ranks == 1
    assert region.start_times_ns.tolist() == STARTS
    assert region.end_times_ns.tolist() == ENDS
    assert region.source_lineno == 7
    assert region.tags == ("golden",)


def test_supported_json_profile_remains_readable():
    results = read_json(FIXTURES / "json-v1.json")
    region = results["solve"][0]

    assert results.num_ranks == 1
    assert region.start_times_ns.tolist() == STARTS
    assert region.end_times_ns.tolist() == ENDS
    assert region.source_file == "solver.py"
    assert region.source_lineno == 7
    assert region.tags == ("golden",)


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_supported_native_traces_remain_readable(version, tmp_path):
    path = _decode_fixture(
        f"native-v{version}.spt.b64",
        tmp_path / f"native-v{version}.spt",
    )

    rank, regions = read_trace(path)
    region = regions["solve"]
    assert rank == 0
    assert region.start_times.tolist() == STARTS
    assert region.end_times.tolist() == ENDS
    if version >= 2:
        assert region.source_file == "solver.c"
        assert region.source_lineno == 7
    else:
        assert region.source_file is None
        assert region.source_lineno is None


def test_native_v3_trace_carries_the_work_of_each_call(tmp_path):
    path = _decode_fixture("native-v3.spt.b64", tmp_path / "native-v3.spt")

    _, regions = read_trace(path)
    assert regions["solve"].event_metadata == [{"work": 2.0}, {}, {"work": 4.0}]


def test_native_v4_trace_carries_tag_statistics_and_overhead(tmp_path):
    """Version 4: five calls, of which sampling kept three as events."""
    path = _decode_fixture("native-v4.spt.b64", tmp_path / "native-v4.spt")

    _, regions, metadata = read_trace_with_metadata(path)
    region = regions["solve"]
    assert metadata == {"profiler_overhead_ns": 25.5}
    assert region.tag == "golden"
    assert region.stats["count"] == 5
    assert region.stats["total"] == 50
    assert region.sampled
    loaded = region.to_region()
    assert loaded.num_calls == 5
    assert loaded.total_duration == pytest.approx(50e-9)
    assert loaded.tags == ("golden",)


def test_native_v5_trace_carries_the_thread_table_and_thread_ids(tmp_path):
    """Version 5: two threads, the second ran the middle call."""
    path = _decode_fixture("native-v5.spt.b64", tmp_path / "native-v5.spt")

    _, regions, metadata = read_trace_with_metadata(path)
    region = regions["solve"]
    threads = metadata["threads"]
    assert threads["name"] == ["main", "worker"]
    assert threads["ident"].tolist() == [1, 2]
    assert threads["native_id"].tolist() == [100, 101]
    assert threads["start_ns"].tolist() == [5, 8]
    assert threads["end_ns"].tolist() == [-1, 60]
    assert threads["cpu_ns"].tolist() == [-1, 30]
    assert region.thread_ids.tolist() == [0, 1, 0]
    assert not region.sampled
    assert region.to_region().thread_ids.tolist() == [0, 1, 0]
