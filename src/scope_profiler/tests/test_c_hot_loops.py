"""Turning native regions off in hot loops, and what that leaves in the output.

The C/C++ API can switch regions off at compile time (detail levels), by tag,
one region at a time, or for the dynamic extent of a pause; keep only some of
a region's calls as events while counting every one; time regions with the
CPU's cycle counter; and record its own cost per call. These tests build real
programs against the shipped sources, as test_c_api.py does, and check the
traces, the HDF5 files and the reports they lead to.
"""

import io
import os
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

from scope_profiler import read_h5
from scope_profiler.h5reader import read_h5_summary
from scope_profiler.inspection import inspect_file, overhead_report
from scope_profiler.mpi_region import MPIRegion
from scope_profiler.native_trace import (
    load_traces,
    read_trace_with_metadata,
    write_results,
)
from scope_profiler.profile_manager import RankPayload
from scope_profiler.region import Region
from scope_profiler.results import ProfilingResults
from scope_profiler.tests.test_c_api import (
    COMPILER,
    CXX_COMPILER,
    SOURCE,
    build,
    build_cxx,
)
from scope_profiler.tests.test_c_hdf5_output import HDF5_FLAGS

needs_c = pytest.mark.skipif(COMPILER is None, reason="no C compiler on PATH")
needs_cxx = pytest.mark.skipif(CXX_COMPILER is None, reason="no C++ compiler on PATH")


def run_with(executable: Path, tmp_path: Path, env=None, *args):
    """Run a built program in ``tmp_path`` with extra environment variables."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"SCOPE_PROFILER_ENABLE_TAGS", "SCOPE_PROFILER_NATIVE_CLOCK"}
    }
    environment.update(env or {})
    result = subprocess.run(
        [str(executable), *args],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"run failed:\n{result.stdout}\n{result.stderr}"
    return result


PAIRING_PROGRAM = """
#include "scope_profiler.h"
#include <stdio.h>

int main(void)
{
    sp_region_stats stats;
    sp_scope token;
    int a, b, c;

    sp_init("pairing", 0);
    a = sp_region("a");
    b = sp_region("b");
    c = sp_region("c");

    /* Disabled between an outer begin and an inner one: the inner end must
     * close the skipped inner call, the outer end the timed outer one. */
    sp_begin(a);
    sp_set_region_enabled(a, 0);
    sp_begin(a);
    sp_end(a);
    sp_set_region_enabled(a, -1);
    sp_end(a);

    /* Paused around the outer begin only. */
    sp_pause();
    sp_begin(b);
    sp_resume();
    sp_begin(b);
    sp_end(b);
    sp_end(b);

    /* end_last pops a skipped entry like a timed one. */
    sp_set_region_enabled(c, 0);
    sp_begin(c);
    if (sp_profiler_end_last(sp_default_profiler()) != SP_OK) return 10;
    sp_set_region_enabled(c, 1);

    /* A disabled token is inert. */
    sp_set_region_enabled(c, 0);
    token = sp_profiler_scope_begin(sp_default_profiler(), c);
    if (token.slot != -1) return 11;
    if (sp_scope_end(&token) != SP_ERR_UNMATCHED_END) return 12;
    sp_set_region_enabled(c, 1);

    /* Nested pauses. */
    sp_pause();
    sp_pause();
    sp_resume();
    if (!sp_profiler_is_paused(sp_default_profiler())) return 13;
    sp_begin(c);
    sp_end(c);
    sp_resume();
    if (sp_profiler_is_paused(sp_default_profiler())) return 14;

    sp_profiler_get_region_stats(sp_default_profiler(), a, &stats);
    printf("a %lld\\n", (long long)stats.calls);
    sp_profiler_get_region_stats(sp_default_profiler(), b, &stats);
    printf("b %lld\\n", (long long)stats.calls);
    sp_profiler_get_region_stats(sp_default_profiler(), c, &stats);
    printf("c %lld\\n", (long long)stats.calls);
    return sp_finalize();
}
"""


@needs_c
def test_skipped_calls_keep_begin_and_end_paired(tmp_path):
    """Switching a region off mid-call never closes the wrong call."""
    result = run_with(build(tmp_path, PAIRING_PROGRAM), tmp_path)

    assert result.stdout.split("\n")[:3] == ["a 1", "b 1", "c 0"]
    assert "without a matching" not in result.stderr
    assert "still open" not in result.stderr
    loaded = {region.name: region for region in load_traces(tmp_path).get_regions()}
    assert loaded["a"].regions[0].num_calls == 1
    assert loaded["b"].regions[0].num_calls == 1
    assert "c" not in loaded


TAG_PROGRAM = """
#include "scope_profiler.h"
#include <stdio.h>

int main(void)
{
    int tagged, plain, late, i;

    sp_init("tags", 0);
    tagged = SP_REGION_TAGGED("deposit", "pic");
    plain = sp_region("step");
    late = sp_region("push");
    for (i = 0; i < 3; ++i) {
        sp_begin(plain);
        sp_begin(tagged);
        sp_end(tagged);
        sp_end(plain);
    }
    /* A tag picked up by a name first registered without one. */
    if (sp_region_tagged("push", "pic", NULL, -1) != late) return 2;
    printf("%d %d\\n", sp_profiler_region_enabled(sp_default_profiler(), tagged),
           sp_profiler_region_enabled(sp_default_profiler(), late));
    sp_begin(late);
    sp_end(late);

    sp_enable_tag("pic");
    sp_begin(tagged);
    sp_end(tagged);
    sp_disable_tag("pic");
    sp_begin(tagged);
    sp_end(tagged);
    return sp_finalize();
}
"""


@needs_c
@pytest.mark.parametrize(
    ("environment", "expected_calls"),
    [
        ({}, 1),
        ({"SCOPE_PROFILER_ENABLE_TAGS": "other, pic"}, 4),
        ({"SCOPE_PROFILER_ENABLE_TAGS": "*"}, 4),
    ],
)
def test_tagged_regions_are_opt_in(tmp_path, environment, expected_calls):
    """Off by default, on by sp_enable_tag() or SCOPE_PROFILER_ENABLE_TAGS."""
    result = run_with(build(tmp_path, TAG_PROGRAM), tmp_path, environment)

    enabled = environment != {}
    assert result.stdout.split() == [str(int(enabled))] * 2
    _, regions, _ = read_trace_with_metadata(tmp_path / "tags_rank00000.spt")
    assert regions["step"].tag is None
    assert regions["deposit"].tag == "pic"
    assert regions["deposit"].stats["count"] == expected_calls
    assert ("push" in regions) == enabled
    results = load_traces(tmp_path)
    assert results.get_region("deposit").regions[0].tags == ("pic",)


SAMPLING_PROGRAM = """
#include "scope_profiler.h"

int main(void)
{
    int sampled, stats_only, outer, i;

    sp_init("sampling", 0);
    outer = sp_region("outer");
    sampled = sp_region("sampled");
    stats_only = sp_region("stats_only");
    sp_set_region_sampling(sampled, 10);
    sp_set_region_sampling(stats_only, 0);
    if (sp_set_region_sampling(sampled, -1) != SP_ERR_INACTIVE) return 3;
    sp_begin(outer);
    for (i = 0; i < 95; ++i) {
        sp_begin(sampled);
        sp_end(sampled);
        sp_begin(stats_only);
        sp_end(stats_only);
    }
    sp_end(outer);
    return sp_finalize();
}
"""


def _check_sampled(results):
    sampled = results.get_region("sampled").regions[0]
    stats_only = results.get_region("stats_only").regions[0]
    assert sampled.num_calls == 95
    assert len(sampled.start_times_ns) == 10
    assert stats_only.num_calls == 95
    assert len(stats_only.start_times_ns) == 0
    # The exact total covers every call, not only the kept events.
    assert sampled.total_duration * 1e9 >= np.sum(sampled.durations_ns)
    assert sampled.min_duration <= sampled.max_duration
    assert sampled.p50_duration is None


@needs_c
def test_sampling_keeps_exact_statistics_through_import(tmp_path):
    """Thinned-out events, exact counts: in the trace, the import, the summary."""
    run_with(build(tmp_path, SAMPLING_PROGRAM), tmp_path)

    _, regions, metadata = read_trace_with_metadata(tmp_path / "sampling_rank00000.spt")
    assert metadata["profiler_overhead_ns"] > 0
    assert regions["sampled"].sampled
    assert regions["stats_only"].sampled
    assert not regions["outer"].sampled
    starts = regions["sampled"].start_times
    assert len(starts) == 10
    assert np.all(np.diff(starts) > 0)

    results = load_traces(tmp_path)
    _check_sampled(results)
    # The outer region still has exclusive time; its children's events only
    # cover the kept calls.
    assert results.get_region("outer").regions[0].exclusive_duration > 0

    imported = write_results(results, tmp_path / "imported.h5")
    _check_sampled(read_h5(imported))
    summary = read_h5_summary(imported)
    assert summary.get_region("sampled").regions[0].num_calls == 95
    assert summary.get_region("outer").regions[0].num_calls == 1
    with h5py.File(imported) as handle:
        assert list(handle["rank_region_index/call_counts"][()]) == [1, 95, 95]


@needs_c
@pytest.mark.skipif(HDF5_FLAGS is None, reason="no usable libhdf5 for the C compiler")
def test_hdf5_output_carries_tags_sampling_and_overhead(tmp_path):
    """The directly-written HDF5 file needs no import for any of it."""
    program = SAMPLING_PROGRAM.replace(
        'sampled = sp_region("sampled");',
        'sampled = SP_REGION_TAGGED("sampled", "pic");\n    sp_enable_tag("pic");',
    )
    run_with(build(tmp_path, program, extra=["-DSP_USE_HDF5", *HDF5_FLAGS]), tmp_path)

    path = tmp_path / "sampling_rank00000.h5"
    results = read_h5(path)
    _check_sampled(results)
    assert results.get_region("sampled").regions[0].tags == ("pic",)
    assert results.metadata["profiler_overhead_ns"] > 0
    assert results.metadata["native_clock"] in {"cycle_counter", "os"}
    assert read_h5_summary(path).get_region("stats_only").regions[0].num_calls == 95


CLOCK_PROGRAM = """
#define _POSIX_C_SOURCE 200809L
#include "scope_profiler.h"
#include <stdio.h>
#include <time.h>

int main(void)
{
    struct timespec pause = {0, 20000000};
    sp_region_stats stats;
    int sleep_region;

    sp_init("clock", 0);
    printf("%d\\n", sp_uses_cycle_counter());
    sleep_region = sp_region("sleep");
    sp_begin(sleep_region);
    nanosleep(&pause, NULL);
    sp_end(sleep_region);
    sp_profiler_get_region_stats(sp_default_profiler(), sleep_region, &stats);
    printf("%lld\\n", (long long)stats.total_ns);
    return sp_finalize();
}
"""


@needs_c
@pytest.mark.parametrize("clock", ["default", "os"])
def test_both_clocks_land_on_pythons_timeline(tmp_path, clock):
    """Cycle-counter ticks are converted to perf_counter_ns() nanoseconds."""
    environment = {} if clock == "default" else {"SCOPE_PROFILER_NATIVE_CLOCK": "os"}
    executable = build(tmp_path, CLOCK_PROGRAM)

    before = time.perf_counter_ns()
    result = run_with(executable, tmp_path, environment)
    after = time.perf_counter_ns()

    uses_counter, stats_total = (int(value) for value in result.stdout.split())
    if clock == "os":
        assert uses_counter == 0
    region = load_traces(tmp_path).get_region("sleep").regions[0]
    start = int(region.start_times_ns[0])
    duration = int(region.durations_ns[0])
    assert before <= start <= start + duration <= after
    # Loaded CI runners (macOS) oversleep by tens of ms; a wrong tick scale is off by far more.
    assert 20_000_000 <= duration < 200_000_000
    assert abs(stats_total - duration) <= 1_000


LEVELS_PROGRAM = """
#include "scope_profiler.hpp"

const char *undefined_name(); // deliberately has no definition

int main()
{
    sp_init("levels", 0);
    {
        SP_PROFILE_SCOPE("level-one");
        SP_PROFILE_SCOPE_L(2, "level-two-must-not-survive");
        SP_PROFILE_SCOPE_L(3, undefined_name());
        SP_PROFILE_SCOPE_TAG_L(3, "pic", undefined_name());
        SP_PROFILE_FUNCTION_L(2);
    }
    return sp_finalize();
}
"""


@needs_cxx
def test_scopes_above_the_level_are_compiled_out(tmp_path):
    """The default level keeps fine and hot-loop scopes out of the binary."""
    executable = build_cxx(tmp_path, LEVELS_PROGRAM, name="levels")
    run_with(executable, tmp_path)

    assert b"level-two-must-not-survive" not in executable.read_bytes()
    regions = {region.name for region in load_traces(tmp_path).get_regions()}
    assert regions == {"level-one"}


@needs_cxx
def test_raising_the_level_compiles_them_in(tmp_path):
    program = "#define SP_PROFILE_LEVEL 3\n" + LEVELS_PROGRAM.replace(
        "const char *undefined_name(); // deliberately has no definition",
        'static const char *undefined_name() { return "computed"; }',
    )
    run_with(build_cxx(tmp_path, program, name="levels"), tmp_path)

    regions = {region.name for region in load_traces(tmp_path).get_regions()}
    assert {"level-one", "level-two-must-not-survive", "computed"} <= regions
    assert any("main" in name for name in regions)


SITES_PROGRAM = """
#include "scope_profiler.hpp"
#include <string>

static void step()
{
    SP_PROFILE_SCOPE("step");
    SP_PROFILE_SCOPE_TAG("pic", "deposit");
}

int main()
{
    sp_init("first", 0);
    step();
    step();
    sp_finalize();

    /* A new default context, where "step" gets another handle: the cached
     * site must notice and resolve it again. */
    sp_init("second", 0);
    sp_region("registered-first");
    sp_enable_tag("pic");
    step();
    for (int i = 0; i < 3; ++i) {
        std::string name = "dynamic-" + std::to_string(i);
        SP_PROFILE_SCOPE_DYNAMIC(name.c_str());
    }
    {
        sp::Pause quiet;
        step();
        {
            SP_PROFILE_PAUSE();
            step();
        }
        step();
    }
    step();
    return sp_finalize();
}
"""


@needs_cxx
def test_cached_sites_follow_a_new_profiler_and_pauses(tmp_path):
    run_with(build_cxx(tmp_path, SITES_PROGRAM, name="sites"), tmp_path)

    _, first, _ = read_trace_with_metadata(tmp_path / "first_rank00000.spt")
    _, second, _ = read_trace_with_metadata(tmp_path / "second_rank00000.spt")
    assert first["step"].stats["count"] == 2
    assert "deposit" not in first
    assert second["step"].stats["count"] == 2
    assert second["deposit"].stats["count"] == 2
    assert second["deposit"].tag == "pic"
    assert {f"dynamic-{i}" for i in range(3)} <= set(second)


def _results(regions: dict, metadata: dict, num_ranks: int = 1):
    return ProfilingResults(
        {
            name: MPIRegion(name=name, regions={0: region})
            for name, region in regions.items()
        },
        metadata=metadata,
        num_ranks=num_ranks,
        file_path="synthetic",
    )


def test_overhead_report_flags_short_and_frequent_regions():
    starts = np.arange(0, 1_000_000, 100, dtype=np.int64)
    results = _results(
        {
            "run": Region(np.array([0]), np.array([1_000_000])),
            "tiny": Region(starts, starts + 40),
            "slow": Region(np.array([10]), np.array([900_000])),
        },
        {"profiler_overhead_ns": 30.0},
    )

    report = overhead_report(results)

    assert report["overhead_ns"] == 30.0
    assert report["calls"] == 10_002
    flagged = {item["name"]: item["reasons"] for item in report["flagged"]}
    assert flagged == {"tiny": ["short", "many"]}
    assert overhead_report(_results({}, {})) is None
    assert overhead_report(_results({}, {"profiler_overhead_ns": "junk"})) is None


def test_inspect_prints_the_overhead_section(tmp_path):
    starts = np.arange(0, 1_000_000, 100, dtype=np.int64)
    results = _results(
        {
            "run": Region(np.array([0]), np.array([1_000_000])),
            "tiny": Region(starts, starts + 40),
        },
        {"profiler_overhead_ns": 30.0},
    )
    path = write_results(results, tmp_path / "overhead.h5")
    stream = io.StringIO()

    inspect_file(path, stream=stream)

    text = stream.getvalue()
    assert "Profiler overhead: 30.0 ns per begin/end pair" in text
    assert "! tiny:" in text


def test_call_counts_backfill_rows_written_before_a_sampled_rank(tmp_path):
    """A merged file mixes ranks with and without sampled regions."""
    from scope_profiler.h5writer import ProfilingWriter

    starts = np.array([0, 100, 200], dtype=np.int64)
    plain = RankPayload(
        regions={"r": (starts, starts + 10)},
        likwid={},
        likwid_environment={},
    )
    sampled = RankPayload(
        regions={"r": (starts[:1], starts[:1] + 10)},
        likwid={},
        likwid_environment={},
        call_stats={
            "r": {
                "count": 7,
                "total": 70,
                "minimum": 10,
                "maximum": 10,
                "first": 10,
                "last": 10,
                "start_minimum": 0,
                "end_maximum": 610,
                "mean": 10.0,
                "m2": 0.0,
            },
        },
    )
    path = tmp_path / "merged.h5"
    with ProfilingWriter(path, {}, repack=True) as writer:
        writer.write_rank(0, plain)
        writer.write_rank(1, sampled)

    with h5py.File(path) as handle:
        assert list(handle["rank_region_index/call_counts"][()]) == [3, 7]
    region = read_h5(path).get_region("r")
    assert region.regions[0].num_calls == 3
    assert region.regions[0].stored_summary is None
    assert region.regions[1].num_calls == 7
    assert region.regions[1].total_duration == pytest.approx(70e-9)
    assert read_h5_summary(path).get_region("r").regions[1].num_calls == 7


def test_source_is_shipped():
    assert SOURCE.exists()
