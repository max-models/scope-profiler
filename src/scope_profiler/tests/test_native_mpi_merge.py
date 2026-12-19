"""One HDF5 file for every rank of a native run, without `import-native`.

``sp_profiler_finalize_to_buffer()`` packs a rank's profile and
``sp_write_merged_profile()`` writes the packs of all ranks as one multi-rank
profile; ``sp::mpi::finalize()`` in ``scope_profiler_mpi.hpp`` does the gather.
The merged file must read exactly like ``import-native`` of the per-rank files.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scope_profiler import read_h5
from scope_profiler.native_handoff import PID_ENV, PREFIX_ENV, RANK_ENV
from scope_profiler.native_trace import c_include_dir, load_traces
from scope_profiler.tests.test_c_api import run
from scope_profiler.tests.test_c_hdf5_output import HDF5_FLAGS, build_with_hdf5

pytestmark = pytest.mark.skipif(
    HDF5_FLAGS is None, reason="no usable libhdf5 for the C compiler"
)

TWO_RANKS = r"""
#include "scope_profiler.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

static sp_profiler *ranks[2];

static void *worker(void *unused)
{
    int threaded = sp_profiler_region(ranks[1], "threaded");
    int i;

    (void)unused;
    for (i = 0; i < 4; ++i) {
        sp_profiler_begin(ranks[1], threaded);
        sp_profiler_end(ranks[1], threaded);
    }
    return NULL;
}

static void calls(sp_profiler *p, int region, int n)
{
    int i;

    for (i = 0; i < n; ++i) {
        sp_profiler_begin(p, region);
        if (i % 2 == 0) sp_profiler_work(p, 1.5 + i);
        sp_profiler_end(p, region);
    }
}

int main(void)
{
    void *buffers[2];
    size_t sizes[2];
    pthread_t thread;
    int r, sampled, status;
    void *bad;
    const void *bad_view;
    size_t bad_size = 64;

    for (r = 0; r < 2; ++r) {
        ranks[r] = sp_create("run", r);
    }
    /* "solve" on both ranks, a region of each rank's own, and a sampled one
     * that keeps every second call. */
    calls(ranks[0], sp_profiler_region_at(ranks[0], "solve", "solver.c", 12), 3);
    calls(ranks[0], sp_profiler_region_tagged(ranks[0], "only0", "io", NULL, -1), 1);
    calls(ranks[1], sp_profiler_region(ranks[1], "only1"), 2);
    calls(ranks[1], sp_profiler_region_at(ranks[1], "solve", "solver.c", 12), 5);
    sampled = sp_profiler_region(ranks[1], "sampled");
    sp_profiler_set_region_sampling(ranks[1], sampled, 2);
    calls(ranks[1], sampled, 6);
    pthread_create(&thread, NULL, worker, NULL);
    pthread_join(thread, NULL);

    for (r = 0; r < 2; ++r) {
        if (sp_profiler_flush(ranks[r]) != 0) return 1;  /* run_rank0000r.h5 */
        if (sp_profiler_finalize_to_buffer(ranks[r], &buffers[r], &sizes[r]) != SP_OK) {
            return 2;
        }
    }
    /* A finalized profiler packs nothing more. */
    if (sp_profiler_finalize_to_buffer(ranks[0], &bad, &bad_size) != SP_ERR_INACTIVE) return 3;

    status = sp_write_merged_profile(
        "run.h5", "run", (const void *const *)buffers, sizes, 2);
    if (status != SP_OK) return 4;

    bad = calloc(1, 64);
    bad_view = bad;
    bad_size = 64;
    if (sp_write_merged_profile("bad.h5", NULL, &bad_view, &bad_size, 1) != SP_ERR_IO) {
        return 5;
    }
    free(bad);
    for (r = 0; r < 2; ++r) {
        free(buffers[r]);
        sp_destroy(ranks[r]);
    }
    return 0;
}
"""


def assert_same_profile(merged, per_rank) -> None:
    assert merged.num_ranks == per_rank.num_ranks
    assert sorted(merged.region_names) == sorted(per_rank.region_names)
    for name in per_rank.region_names:
        expected = per_rank.get_region(name)
        actual = merged.get_region(name)
        assert sorted(actual.regions) == sorted(expected.regions), name
        for rank, region in expected.regions.items():
            other = actual.regions[rank]
            assert other.num_calls == region.num_calls, (name, rank)
            assert np.array_equal(other.start_times_ns, region.start_times_ns)
            assert np.array_equal(other.end_times_ns, region.end_times_ns)
            assert np.array_equal(other.thread_ids, region.thread_ids)
            assert other.event_metadata == region.event_metadata
    for rank, threads in per_rank.threads.items():
        assert [t.name for t in merged.threads[rank]] == [t.name for t in threads]


def test_merged_profile_reads_like_the_imported_ranks(tmp_path):
    executable = build_with_hdf5(tmp_path, TWO_RANKS, name="two_ranks")
    run(executable, tmp_path)

    merged = read_h5(tmp_path / "run.h5")
    per_rank = load_traces(
        [tmp_path / "run_rank00000.h5", tmp_path / "run_rank00001.h5"]
    )
    assert_same_profile(merged, per_rank)

    assert merged.num_ranks == 2
    assert sorted(merged.get_region("solve").regions) == [0, 1]
    assert sorted(merged.get_region("only1").regions) == [1]
    # The sampled region keeps 3 of its 6 calls but reports all 6.
    assert merged.get_region("sampled").regions[1].num_calls == 6
    assert len(merged.threads[1]) == 2
    assert len(merged.threads[0]) == 1
    # A malformed pack writes nothing, not even a temporary file.
    assert not list(tmp_path.glob("bad.h5*"))


MPI_PROGRAM = r"""
#include "scope_profiler_mpi.hpp"

int main(int argc, char **argv)
{
    int rank, status;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    for (int i = 0; i < 3 + rank; ++i) {
        SP_PROFILE_SCOPE("step");
    }
    if (rank == 1) {
        SP_PROFILE_SCOPE("only1");
    }
    status = sp::mpi::finalize();
    MPI_Finalize();
    return status;
}
"""

MPICXX = shutil.which("mpicxx")
MPIEXEC = shutil.which("mpiexec")


def run_mpi_program(tmp_path: Path, extra: list[str]) -> subprocess.CompletedProcess:
    source = tmp_path / "mpi_merge.cpp"
    source.write_text(MPI_PROGRAM)
    executable = tmp_path / "mpi_merge"
    build = subprocess.run(
        [
            MPICXX,
            "-std=c++17",
            "-O1",
            "-DSP_HEADER_ONLY",
            f"-I{c_include_dir()}",
            str(source),
            "-pthread",
            "-o",
            str(executable),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert build.returncode == 0, build.stderr
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in (PREFIX_ENV, RANK_ENV, PID_ENV)
    }
    env.update(
        {
            PREFIX_ENV: "mpirun",
            "OMPI_ALLOW_RUN_AS_ROOT": "1",
            "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
            "OMPI_MCA_rmaps_base_oversubscribe": "1",
        }
    )
    return subprocess.run(
        [MPIEXEC, "-n", "2", str(executable)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


needs_mpi = pytest.mark.skipif(
    MPICXX is None or MPIEXEC is None, reason="no mpicxx/mpiexec on PATH"
)


@needs_mpi
def test_an_mpi_run_writes_one_file_without_sp_init(tmp_path):
    result = run_mpi_program(tmp_path, ["-DSP_USE_HDF5", *HDF5_FLAGS])
    assert result.returncode == 0, result.stdout + result.stderr

    assert sorted(p.name for p in tmp_path.glob("mpirun*")) == ["mpirun.h5"]
    results = read_h5(tmp_path / "mpirun.h5")
    assert results.num_ranks == 2
    step = results.get_region("step")
    assert step.regions[0].num_calls == 3
    assert step.regions[1].num_calls == 4
    assert sorted(results.get_region("only1").regions) == [1]


@needs_mpi
def test_without_hdf5_every_rank_writes_its_own_trace(tmp_path):
    result = run_mpi_program(tmp_path, [])
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(p.name for p in tmp_path.glob("mpirun*")) == [
        "mpirun_rank00000.spt",
        "mpirun_rank00001.spt",
    ]
