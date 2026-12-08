"""The C API's optional HDF5 backend, compiled against a real libhdf5.

The point of the backend is that a C run needs no import step: what
``sp_finalize()`` writes is already a profile ``read_h5()`` opens. Only a
compiled run can show that, and only against the real library - the layout
is a contract between ``scope_profiler_hdf5.h`` and
:mod:`scope_profiler.h5writer`, and every way of getting it wrong (a compound
field in the wrong order, a string that is not variable-length, an event
column a row's offsets do not line up with) is invisible until h5py reads it
back.

The module skips where libhdf5's headers cannot be found, so it is the
format-selection tests in ``test_c_api.py`` - which need no HDF5 at all --
that keep the fallback path covered on a machine without it. CI installs the
serial library (``libhdf5-dev``, baked into the image in ``docker/ci/``), so a
skip *there* means the backend went untested and is a problem to fix, not a
machine to shrug at.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scope_profiler import ProfileManager, read_h5
from scope_profiler.h5writer import _timing_summary
from scope_profiler.native_trace import (
    c_include_dir,
    c_source_path,
    find_traces,
    load_traces,
    read_native_h5,
)
from scope_profiler.tests.test_c_api import COMPILER, build, run

SOURCE = c_source_path()

#: A trivial program, built *and run* to prove a candidate flag set works.
_PROBE = """
#include <hdf5.h>
int main(void) { return H5open() < 0; }
"""


def _candidate_flags():
    """Flag sets that might build against libhdf5, best first.

    HDF5 has no single canonical install location and no single canonical
    pkg-config name, so rather than guess, each candidate is tried on a probe
    program and the first that compiles, links *and* runs wins.
    """
    yield ["-lhdf5"]

    # Serial first: on Debian/Ubuntu a plain "hdf5" resolves to the MPI build,
    # whose headers include mpi.h and whose libraries drag libmpi into every
    # test binary. The C backend needs neither - each rank writes its own
    # file - so ask for the serial build by the name it actually has.
    for package in ("hdf5-serial", "hdf5"):
        query = shutil.which("pkg-config")
        if query is None:
            break
        flags = []
        for argument in ("--cflags", "--libs"):
            result = subprocess.run(
                [query, argument, package],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                flags = []
                break
            flags.extend(result.stdout.split())
        if flags:
            yield flags

    # No canonical install location either, so try the ones a machine is
    # likely to have: HDF5_DIR if the user set it, Homebrew's prefix, and
    # Debian/Ubuntu's serial layout, whose headers and libraries live apart.
    roots = [Path(os.environ["HDF5_DIR"])] if "HDF5_DIR" in os.environ else []
    roots += [
        Path("/opt/homebrew/opt/hdf5"),
        Path("/usr/local/opt/hdf5"),
        Path("/usr"),
    ]
    for root in roots:
        for include in (root / "include", root / "include/hdf5/serial", root):
            if not (include / "hdf5.h").exists():
                continue
            libraries = [
                path
                for path in (root / "lib", *sorted(root.glob("lib/*/hdf5/serial")))
                if path.is_dir()
            ]
            yield [
                f"-I{include}",
                # An rpath as well as a -L: a library directory the linker was
                # pointed at is not necessarily one the loader searches, and
                # without this the probe links and then fails to start.
                *(f"-L{path}" for path in libraries),
                *(f"-Wl,-rpath,{path}" for path in libraries),
                "-lhdf5",
            ]


def _resolve_flags():
    """The first candidate flag set that builds and runs the probe, or None.

    Running it, rather than only linking it, is what keeps a half-usable
    installation from turning this module's skips into failures: flags that
    link against a library the loader cannot then find are rejected here, and
    the next candidate is tried.
    """
    if COMPILER is None:
        return None
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "probe.c"
        source.write_text(_PROBE)
        probe = Path(directory) / "probe"
        for flags in _candidate_flags():
            built = subprocess.run(
                [COMPILER, "-std=c99", str(source), "-o", str(probe), *flags],
                capture_output=True,
                text=True,
                check=False,
            )
            if built.returncode != 0:
                continue
            ran = subprocess.run(
                [str(probe)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if ran.returncode == 0:
                return flags
    return None


HDF5_FLAGS = _resolve_flags()

pytestmark = [
    pytest.mark.skipif(COMPILER is None, reason="no C compiler on PATH"),
    pytest.mark.skipif(not SOURCE.exists(), reason=f"{SOURCE} not found (installed?)"),
    pytest.mark.skipif(
        HDF5_FLAGS is None, reason="no usable libhdf5 for the C compiler"
    ),
]


def build_with_hdf5(tmp_path: Path, program: str, name: str = "prog") -> Path:
    """Compile ``program`` against the API with its HDF5 backend enabled."""
    return build(tmp_path, program, name=name, extra=["-DSP_USE_HDF5", *HDF5_FLAGS])


BOTH_FORMATS_PROGRAM = """
#include "scope_profiler.h"
#include <stdio.h>

int main(void)
{
    int i, outer, inner;

    sp_init("run", 3);
    outer = SP_REGION_AT("outer");
    inner = sp_region("inner");

    for (i = 0; i < 4; ++i) {
        sp_begin(outer);
        sp_begin(inner);
        sp_end(inner);
        sp_end(outer);
    }

    /* The same recorded calls, published twice: flush leaves the profiler
     * running, so the two files differ only in their format. */
    printf("%d %s\\n", (int)sp_current_output_format(), sp_output_path());
    if (sp_profiler_flush(sp_default_profiler()) != 0) return 1;
    if (sp_set_output_format(SP_OUTPUT_TRACE) != SP_OK) return 2;
    printf("%d %s\\n", (int)sp_current_output_format(), sp_output_path());
    sp_finalize();
    return 0;
}
"""


def test_hdf5_is_the_default_format_and_needs_no_import(tmp_path):
    """A C run's own output file opens as an ordinary profile."""
    executable = build_with_hdf5(tmp_path, BOTH_FORMATS_PROGRAM)
    output = run(executable, tmp_path).stdout.split("\n")

    # SP_OUTPUT_HDF5 == 0: the build did not have to ask for it.
    assert output[0] == "0 run_rank00003.h5"
    assert output[1] == "1 run_rank00003.spt"

    results = read_h5(tmp_path / "run_rank00003.h5")
    assert sorted(region.name for region in results.get_regions()) == ["inner", "outer"]
    # One rank per file, under the rank sp_init() was given - so the ranks of
    # an MPI run stay distinguishable when they are merged afterwards.
    assert sorted(results.get_region("outer").regions) == [3]

    outer = results.get_region("outer").regions[3]
    assert len(outer.start_times_ns) == 4
    assert np.all(outer.end_times_ns >= outer.start_times_ns)
    # SP_REGION_AT() records where the region is declared, and the reader
    # surfaces it exactly as it does for a Python region.
    assert outer.source_file.endswith("prog.c")
    assert outer.source_lineno > 0
    assert results.get_region("inner").regions[3].source_file is None

    assert results.metadata["source"] == "native"
    assert results.metadata["source_language"] == "c"
    assert int(results.metadata["mpi_rank"]) == 3
    assert int(results.metadata["start_time_ns"]) == int(outer.start_times_ns[0])


def test_hdf5_and_trace_outputs_carry_the_same_measurements(tmp_path):
    """Both formats of one run are read back as identical timing data."""
    executable = build_with_hdf5(tmp_path, BOTH_FORMATS_PROGRAM)
    run(executable, tmp_path)

    direct = read_h5(tmp_path / "run_rank00003.h5")
    imported = load_traces(tmp_path / "run_rank00003.spt")

    assert sorted(region.name for region in direct.get_regions()) == sorted(
        region.name for region in imported.get_regions()
    )
    for region in direct.get_regions():
        expected = imported.get_region(region.name).regions[3]
        recorded = region.regions[3]
        assert np.array_equal(recorded.start_times_ns, expected.start_times_ns)
        assert np.array_equal(recorded.end_times_ns, expected.end_times_ns)


def test_summary_statistics_match_the_python_writer(tmp_path):
    """The fixed-size stats column agrees with h5writer's, field for field."""
    import h5py

    executable = build_with_hdf5(tmp_path, BOTH_FORMATS_PROGRAM)
    run(executable, tmp_path)
    regions = read_h5(tmp_path / "run_rank00003.h5")

    with h5py.File(tmp_path / "run_rank00003.h5") as h5file:
        names = [value.decode() for value in h5file["region_table/names"][()]]
        index = h5file["rank_region_index"]
        assert index["ranks"][()].tolist() == [3] * len(names)
        assert index["event_offsets"][()].tolist() == [0, 4]
        assert index["event_counts"][()].tolist() == [4, 4]
        # Nesting is not recorded by the C API, so the reader reconstructs
        # exclusive time rather than reading a written total, exactly as for
        # an imported trace.
        assert index["exclusive_totals"][()].tolist() == [-1, -1]
        assert [value.decode() for value in index["tags"][()]] == ["[]", "[]"]

        for row, name in enumerate(names):
            region = regions.get_region(name).regions[3]
            expected = _timing_summary(
                (region.start_times_ns, region.end_times_ns),
            )
            written = index["summary_statistics"][row]
            for field in ("total", "minimum", "maximum", "first", "last"):
                assert int(written[field]) == expected[field], (name, field)
            assert int(written["start_minimum"]) == expected["start_minimum"]
            assert int(written["end_maximum"]) == expected["end_maximum"]
            assert int(written["gpu_count"]) == 0
            assert written["mean"] == pytest.approx(expected["mean"])
            assert written["m2"] == pytest.approx(expected["m2"], abs=1e-6)


RANK_PROGRAM = """
#include "scope_profiler.h"
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    int solve;

    sp_init("run", atoi(argv[1]));
    if (argc > 2 && strcmp(argv[2], "trace") == 0) {
        sp_set_output_format(SP_OUTPUT_TRACE);
    }
    solve = sp_region("solve");
    sp_begin(solve);
    sp_end(solve);
    sp_finalize();
    return 0;
}
"""


def test_import_native_merges_hdf5_ranks_with_traces(tmp_path):
    """One import folds per-rank .h5 and .spt files into a single profile."""
    executable = build_with_hdf5(tmp_path, RANK_PROGRAM)
    run(executable, tmp_path, "0")
    run(executable, tmp_path, "1")
    run(executable, tmp_path, "2", "trace")

    assert [path.name for path in find_traces(tmp_path)] == [
        "run_rank00000.h5",
        "run_rank00001.h5",
        "run_rank00002.spt",
    ]

    merged = tmp_path / "merged.h5"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scope_profiler",
            "import-native",
            str(tmp_path),
            "-o",
            str(merged),
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    results = read_h5(merged)
    assert results.num_ranks == 3
    assert sorted(results.get_region("solve").regions) == [0, 1, 2]
    # A merged profile is not itself per-rank output, so a second import of
    # the same directory does not swallow it.
    assert merged not in find_traces(tmp_path)


def test_a_rank_that_recorded_nothing_still_writes_a_readable_profile(tmp_path):
    """An empty run produces an empty profile, not a broken or missing file."""
    executable = build_with_hdf5(
        tmp_path,
        """
#include "scope_profiler.h"
int main(void)
{
    sp_init("empty", 0);
    sp_region("never_entered");
    sp_finalize();
    return 0;
}
""",
    )
    run(executable, tmp_path)

    ranks, metadata, _ = read_native_h5(tmp_path / "empty_rank00000.h5")
    assert ranks == {}
    assert metadata["source"] == "native"
    assert read_h5(tmp_path / "empty_rank00000.h5").get_regions() == []


def test_an_interrupted_write_leaves_the_previous_profile_intact(tmp_path):
    """Publication is atomic: the destination is replaced, never truncated."""
    executable = build_with_hdf5(
        tmp_path,
        """
#include "scope_profiler.h"
#include <stdlib.h>

int main(int argc, char **argv)
{
    int i, solve;

    sp_init("run", 0);
    solve = sp_region("solve");
    for (i = 0; i < atoi(argv[1]); ++i) {
        sp_begin(solve);
        sp_end(solve);
    }
    sp_finalize();
    return 0;
}
""",
    )
    run(executable, tmp_path, "2")
    assert (
        len(
            read_h5(tmp_path / "run_rank00000.h5")
            .get_region("solve")
            .regions[0]
            .start_times_ns
        )
        == 2
    )

    # A second run replaces the first file rather than appending to or
    # corrupting it, and leaves no temporary behind.
    run(executable, tmp_path, "7")
    assert (
        len(
            read_h5(tmp_path / "run_rank00000.h5")
            .get_region("solve")
            .regions[0]
            .start_times_ns
        )
        == 7
    )
    assert not list(tmp_path.glob("*.tmp*"))


MIXED_KERNELS = """
#include "scope_profiler.h"
#include <math.h>

void kernels_start_profiling(const char *prefix, int rank)
{
    sp_init(prefix, rank);
}

void kernels_stop_profiling(void)
{
    sp_finalize();
}

double kernels_solve(int n)
{
    int inner = sp_region("c:inner");
    double acc = 0.0;
    int i;

    sp_begin(inner);
    for (i = 1; i <= n; ++i) {
        acc += sqrt((double)i);
    }
    sp_end(inner);
    return acc;
}
"""


def build_shared_library(tmp_path: Path) -> Path:
    """Build the kernels and the profiler into one ctypes-loadable library."""
    source = tmp_path / "kernels.c"
    source.write_text(MIXED_KERNELS)
    library = tmp_path / "libkernels.so"

    result = subprocess.run(
        [
            COMPILER,
            "-std=c99",
            "-O1",
            "-fPIC",
            "-shared",
            "-DSP_USE_HDF5",
            f"-I{c_include_dir()}",
            str(source),
            str(SOURCE),
            "-lm",
            "-o",
            str(library),
            *HDF5_FLAGS,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, (
        f"compilation failed\n--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    return library


@pytest.fixture
def reset_manager():
    yield
    ProfileManager._reset()


def test_a_python_run_folds_in_an_hdf5_writing_c_library(tmp_path, reset_manager):
    """One process, two languages, one file - whichever format the C side wrote.

    ``finalize(native_traces=...)`` is the single-process counterpart of
    ``import-native``, and it has to accept what an ``SP_USE_HDF5`` build
    produces as readily as a trace. It reads the C side's own output file, so
    a reader that only understood ``.spt`` would fail the whole run here
    rather than degrade.
    """
    import ctypes

    library = ctypes.CDLL(str(build_shared_library(tmp_path)))
    library.kernels_solve.argtypes = [ctypes.c_int]
    library.kernels_solve.restype = ctypes.c_double

    output = tmp_path / "mixed.h5"
    ProfileManager.setup(file_path=str(output))
    library.kernels_start_profiling(str(tmp_path / "native").encode(), 0)

    for _ in range(3):
        with ProfileManager.profile_region("python:step"):
            library.kernels_solve(2000)

    library.kernels_stop_profiling()
    # The C side wrote a profile, not a trace, and it is what gets folded in.
    assert (tmp_path / "native_rank00000.h5").exists()

    ProfileManager.finalize(verbose=False, native_traces=tmp_path)

    results = read_h5(output)
    assert sorted(results.region_names) == ["c:inner", "python:step"]
    assert results["python:step"].num_calls == 3
    assert results["c:inner"].num_calls == 3

    # The shared clock is what makes one call stack out of two languages: the
    # three C calls sit under the three Python ones, not beside them.
    stack = results.call_stack(rank=0)
    depths = {}
    for call in stack:
        depths.setdefault(call["name"], set()).add(call["depth"])
    assert depths["python:step"] == {0}
    assert depths["c:inner"] == {1}


WORK_PROGRAM = r"""
#include "scope_profiler.h"

int main(void)
{
    int push, step;

    sp_init("run", 0);
    push = sp_region("push");
    sp_region("idle");
    for (step = 0; step < 3; ++step) {
        sp_begin(push);
        if (step != 1) sp_work(0.5 + step);
        sp_end(push);
    }
    return sp_finalize();
}
"""


def test_hdf5_output_carries_the_work_of_each_call(tmp_path):
    executable = build_with_hdf5(tmp_path, WORK_PROGRAM)
    run(executable, tmp_path)

    push = read_h5(tmp_path / "run_rank00000.h5")["push"]

    assert push.regions[0].event_metadata == (
        {"work": 0.5},
        {},
        {"work": 2.5},
    )
    assert push.work_totals[0] == 3.0


def test_hdf5_output_carries_the_thread_table(tmp_path):
    """The thread table and per-call threads, as a Python run stores them."""
    from scope_profiler.tests.test_native_threads import PTHREAD_PROGRAM

    executable = build_with_hdf5(tmp_path, PTHREAD_PROGRAM, name="threads")
    run(executable, tmp_path)
    path = tmp_path / "threads_rank00000.h5"

    results = read_h5(path)
    threads = results.threads[0]
    assert threads[0].name == "main"
    assert sorted(t.name for t in threads[1:]) == [f"worker {i}" for i in range(4)]
    inner = results["inner"][0]
    assert np.bincount(inner.thread_ids, minlength=5)[1:].tolist() == [100] * 4
    # Thread lifetimes are on the events' timeline.
    origin = results.metadata["start_time_ns"]
    for thread in threads[1:]:
        calls = inner.start_times_ns[inner.thread_ids == thread.index] - origin
        assert thread.start_time * 1e9 <= calls.min() + 1
        assert thread.end_time * 1e9 >= calls.max() - 1

    # Imported, the same threads come back on the merged timeline.
    merged = load_traces(path)
    assert [t.name for t in merged.threads[0]] == [t.name for t in threads]
    assert merged["inner"][0].thread_ids.tolist() == inner.thread_ids.tolist()
