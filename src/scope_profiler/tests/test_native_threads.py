"""Regions recorded from several threads by the C, C++ and Fortran APIs.

Every thread records into its own lane, without a lock; the output (trace
version 5, or the HDF5 a ``SP_USE_HDF5`` build writes) carries the thread
table and the thread of each call, which land in
:attr:`~scope_profiler.results.ProfilingResults.threads` and the regions'
``thread_ids``.
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from scope_profiler import read_h5
from scope_profiler.concurrency import UNKNOWN, ThreadInfo
from scope_profiler.native_trace import (
    c_include_dir,
    c_source_path,
    fortran_source_path,
    load_traces,
    read_trace_with_metadata,
    write_results,
)
from scope_profiler.tests.test_c_api import COMPILER, CXX_COMPILER, build, run
from scope_profiler.tests.test_fortran_api import COMPILER as FORTRAN_COMPILER

SOURCE = c_source_path()

_OPENMP_FLAGS = ("-fopenmp", "-qopenmp")


def _openmp_flag(compiler: str | None, suffix: str, program: str, tmp_path: Path):
    """The flag that builds and runs an OpenMP ``program``, or None."""
    if compiler is None:
        return None
    source = tmp_path / f"probe{suffix}"
    source.write_text(program)
    for flag in _OPENMP_FLAGS:
        executable = tmp_path / "probe"
        built = subprocess.run(
            [compiler, flag, str(source), "-o", str(executable)],
            capture_output=True,
            check=False,
        )
        if (
            built.returncode == 0
            and subprocess.run(
                [str(executable)], capture_output=True, check=False
            ).returncode
            == 0
        ):
            return flag
    return None


@pytest.fixture(scope="module")
def c_openmp(tmp_path_factory):
    """The C compiler's OpenMP flag; skips the test when it has none."""
    flag = _openmp_flag(
        COMPILER,
        ".c",
        "#include <omp.h>\nint main(void) { return omp_get_max_threads() < 1; }\n",
        tmp_path_factory.mktemp("c_openmp"),
    )
    if flag is None:
        pytest.skip("the C compiler cannot build OpenMP programs")
    return flag


@pytest.fixture(scope="module")
def fortran_openmp(tmp_path_factory):
    """The Fortran compiler's OpenMP flag; skips the test when it has none."""
    flag = _openmp_flag(
        FORTRAN_COMPILER,
        ".f90",
        "program p\n use omp_lib\n if (omp_get_max_threads() < 1) stop 1\nend program p\n",
        tmp_path_factory.mktemp("fortran_openmp"),
    )
    if flag is None:
        pytest.skip("the Fortran compiler cannot build OpenMP programs")
    return flag


def build_fortran(tmp_path: Path, program: str, *flags: str) -> Path:
    """Compile ``program`` against the Fortran module."""
    source = tmp_path / "prog.f90"
    source.write_text(program)
    executable = tmp_path / "prog"
    result = subprocess.run(
        [
            FORTRAN_COMPILER,
            "-O1",
            *flags,
            "-o",
            str(executable),
            str(fortran_source_path()),
            str(source),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return executable


PTHREAD_PROGRAM = r"""
#include "scope_profiler.h"
#include <pthread.h>
#include <stdio.h>

#define WORKERS 4
#define CALLS 100

static int outer, inner, paused;
static int indices[WORKERS];

static void *work(void *arg)
{
    long id = (long)arg;
    char name[32];
    int late, i;

    snprintf(name, sizeof name, "worker %ld", id);
    if (sp_set_thread_name(name) != SP_OK) return (void *)1;
    indices[id] = sp_thread_index();
    late = sp_region("late"); /* registered from a thread */
    for (i = 0; i < CALLS; ++i) {
        sp_begin(outer);
        sp_begin(inner);
        sp_work(i + 1);
        sp_end(inner);
        if (i % 10 == 0) {
            sp_begin(late);
            sp_end(late);
        }
        if (id == 0) {
            /* A pause is the calling thread's own. */
            sp_pause();
            sp_begin(paused);
            sp_end(paused);
            sp_resume();
        }
        sp_end(outer);
    }
    return NULL;
}

int main(void)
{
    pthread_t threads[WORKERS];
    sp_region_stats stats;
    long i;

    sp_init("threads", 0);
    outer = sp_region("outer");
    inner = sp_region("inner");
    paused = sp_region("paused");
    sp_begin(outer);
    for (i = 0; i < WORKERS; ++i) pthread_create(&threads[i], NULL, work, (void *)i);
    for (i = 0; i < WORKERS; ++i) pthread_join(threads[i], NULL);
    sp_begin(paused);
    sp_end(paused);
    sp_end(outer);
    sp_profiler_get_region_stats(sp_default_profiler(), inner, &stats);
    printf("%d %d %lld %lld\n", sp_thread_index(),
           sp_profiler_num_threads(sp_default_profiler()), (long long)stats.calls,
           (long long)sp_num_calls(paused));
    for (i = 0; i < WORKERS; ++i) printf("%d\n", indices[i]);
    return sp_finalize();
}
"""


@pytest.mark.skipif(COMPILER is None, reason="no C compiler on PATH")
def test_c_threads_record_into_their_own_lanes(tmp_path):
    executable = build(tmp_path, PTHREAD_PROGRAM, name="threads")
    lines = run(executable, tmp_path).stdout.split()
    main_index, num_threads, inner_calls, paused_calls = map(int, lines[:4])
    assert (main_index, num_threads, inner_calls, paused_calls) == (0, 5, 400, 1)
    assert sorted(map(int, lines[4:])) == [1, 2, 3, 4]

    results = load_traces(tmp_path)
    threads = results.threads[0]
    names = [thread.name for thread in threads]
    assert names[0] == "main"
    assert sorted(names[1:]) == [f"worker {i}" for i in range(4)]
    assert threads[0].alive
    for thread in threads[1:]:
        assert not thread.alive
        assert thread.wall_time > 0
        assert thread.start_time >= 0
    by_name = {thread.name: thread.index for thread in threads}

    inner = results["inner"][0]
    assert inner.num_calls == 400
    assert np.all(np.diff(inner.start_times_ns) >= 0)
    counts = np.bincount(inner.thread_ids, minlength=5)
    assert counts[0] == 0 and counts[1:].tolist() == [100] * 4
    late = results["late"][0]
    assert np.bincount(late.thread_ids, minlength=5)[1:].tolist() == [10] * 4
    outer = results["outer"][0]
    assert outer.num_calls == 401
    # Worker 0 paused its own calls only: the main thread's call survives.
    assert results["paused"][0].thread_ids.tolist() == [by_name["main"]]

    # The thread's calls nest under its own outer call, not another thread's.
    _, regions, metadata = read_trace_with_metadata(tmp_path / "threads_rank00000.spt")
    assert metadata["threads"]["name"][0] == "main"
    assert regions["inner"].stats["count"] == 400


@pytest.mark.skipif(COMPILER is None, reason="no C compiler on PATH")
def test_a_scope_token_cannot_be_ended_by_another_thread(tmp_path):
    program = r"""
#include "scope_profiler.h"
#include <pthread.h>
#include <stdio.h>

static sp_scope token;
static int code;

static void *finish(void *arg)
{
    (void)arg;
    code = sp_scope_end(&token);
    return NULL;
}

int main(void)
{
    pthread_t thread;
    sp_init("token", 0);
    token = sp_profiler_scope_begin(sp_default_profiler(), sp_region("scoped"));
    pthread_create(&thread, NULL, finish, NULL);
    pthread_join(thread, NULL);
    printf("%d %d\n", code == SP_ERR_UNMATCHED_END, sp_scope_end(&token) == SP_OK);
    return sp_finalize();
}
"""
    executable = build(tmp_path, program, name="token")
    assert run(executable, tmp_path).stdout.split() == ["1", "1"]


@pytest.mark.skipif(COMPILER is None, reason="no C compiler on PATH")
def test_c_openmp_loop(tmp_path, c_openmp):
    program = r"""
#include "scope_profiler.h"
#include <omp.h>
#include <stdio.h>

int main(void)
{
    int solve, step, i;
    sp_init("omp", 0);
    solve = sp_region("solve");
    step = sp_region("step");
    sp_begin(step);
#pragma omp parallel for num_threads(4) schedule(static)
    for (i = 0; i < 400; ++i) {
        sp_begin(solve);
        sp_work(1.0);
        sp_end(solve);
    }
    sp_end(step);
    printf("%d\n", sp_profiler_num_threads(sp_default_profiler()));
    return sp_finalize();
}
"""
    executable = build(tmp_path, program, name="omp", extra=[c_openmp])
    num_threads = int(run(executable, tmp_path).stdout)
    results = load_traces(tmp_path)
    assert len(results.threads[0]) == num_threads
    solve = results["solve"][0]
    assert solve.num_calls == 400
    assert set(solve.thread_ids.tolist()) == set(range(num_threads))


@pytest.mark.skipif(CXX_COMPILER is None, reason="no C++ compiler on PATH")
def test_cxx_scopes_on_std_threads(tmp_path):
    (tmp_path / "main.cpp").write_text(
        r"""
#define SP_HEADER_ONLY
#include "scope_profiler.hpp"
#include <thread>
#include <vector>

static void kernel()
{
    SP_PROFILE_SCOPE("kernel");
}

int main()
{
    sp_init("cxx_threads", 0);
    std::vector<std::thread> threads;
    for (int t = 0; t < 3; ++t) {
        threads.emplace_back([] {
            for (int i = 0; i < 50; ++i) kernel();
        });
    }
    for (auto &thread : threads) thread.join();
    return sp_finalize();
}
"""
    )
    executable = tmp_path / "cxx_threads"
    result = subprocess.run(
        [
            CXX_COMPILER,
            "-std=c++17",
            "-O1",
            "-pthread",
            f"-I{c_include_dir()}",
            str(tmp_path / "main.cpp"),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    run(executable, tmp_path)
    results = load_traces(tmp_path)
    kernel = results["kernel"][0]
    assert kernel.num_calls == 150
    # Only threads that recorded join the table: the main thread did not.
    assert len(results.threads[0]) == 3
    assert np.bincount(kernel.thread_ids).tolist() == [50, 50, 50]


@pytest.mark.skipif(COMPILER is None, reason="no C compiler on PATH")
def test_imported_threads_survive_a_round_trip_through_hdf5(tmp_path):
    executable = build(tmp_path, PTHREAD_PROGRAM, name="threads")
    run(executable, tmp_path)
    results = load_traces(tmp_path)
    path = write_results(results, tmp_path / "merged.h5")

    again = read_h5(path)
    assert [t.name for t in again.threads[0]] == [t.name for t in results.threads[0]]
    for before, after in zip(results.threads[0], again.threads[0], strict=True):
        assert after.start_time == pytest.approx(before.start_time, abs=1e-9)
        assert after.alive == before.alive
    assert again["inner"][0].thread_ids.tolist() == (
        results["inner"][0].thread_ids.tolist()
    )


def test_thread_info_with_unknown_cpu_time():
    thread = ThreadInfo(0, 0, "main", 1, 2, False, 0, UNKNOWN, UNKNOWN)
    assert thread.cpu_time is None
    assert thread.alive
    assert "cpu_time=unknown" in repr(thread)


FORTRAN_OPENMP_PROGRAM = """
program threads
   use scope_profiler
   use omp_lib
   use, intrinsic :: iso_fortran_env, only: real64
   implicit none
   integer :: outer, inner, late, i, code
   type(sp_region_stats) :: stats

   call sp_init("fomp")
   if (sp_thread_index() /= 0) stop 1
   outer = sp_region("outer")
   inner = sp_region("inner")
   call sp_begin(outer)
   !$omp parallel private(i, late) num_threads(4)
   if (omp_get_thread_num() == 2) call sp_set_thread_name("solver")
   late = sp_region("late")
   !$omp do schedule(static)
   do i = 1, 400
      call sp_begin(inner)
      call sp_work(inner, real(i, real64))
      if (mod(i, 10) == 0) then
         call sp_begin(late)
         call sp_end(late)
      end if
      call sp_end(inner)
   end do
   !$omp end do
   !$omp end parallel
   call sp_end(outer)
   call sp_get_region_stats(inner, stats)
   if (stats%calls /= 400 .or. sp_num_calls(inner) /= 400) stop 2
   print '(i0)', sp_num_threads()
   call sp_finalize(stat=code)
   if (code /= SP_OK) stop 3
end program threads
"""


@pytest.mark.skipif(FORTRAN_COMPILER is None, reason="no Fortran compiler on PATH")
def test_fortran_openmp_loop(tmp_path, fortran_openmp):
    executable = build_fortran(tmp_path, FORTRAN_OPENMP_PROGRAM, fortran_openmp)
    num_threads = int(run(executable, tmp_path).stdout)
    results = load_traces(tmp_path)
    threads = results.threads[0]
    assert len(threads) == num_threads
    names = [thread.name for thread in threads]
    assert names[0] == "main"
    if num_threads > 2:
        assert "solver" in names
    inner = results["inner"][0]
    assert inner.num_calls == 400
    assert np.all(np.diff(inner.start_times_ns) >= 0)
    assert set(inner.thread_ids.tolist()) == set(range(num_threads))
    assert [event.get("work") for event in inner.event_metadata][:1] != [None]
    assert results["late"][0].num_calls == 40
    _, regions, _ = read_trace_with_metadata(tmp_path / "fomp_rank00000.spt")
    assert regions["inner"].stats["count"] == 400
    assert regions["inner"].stats["total"] == int(
        (regions["inner"].end_times - regions["inner"].start_times).sum()
    )


@pytest.mark.skipif(FORTRAN_COMPILER is None, reason="no Fortran compiler on PATH")
def test_fortran_without_openmp_records_one_thread(tmp_path):
    program = """
program serial
   use scope_profiler
   implicit none
   integer :: solve, i
   call sp_init("serial")
   call sp_set_thread_name("solver")
   solve = sp_region("solve")
   do i = 1, 3
      call sp_begin(solve)
      call sp_end(solve)
   end do
   if (sp_num_threads() /= 1 .or. sp_thread_index() /= 0) stop 1
   call sp_finalize()
   if (sp_thread_index() /= -1) stop 2
end program serial
"""
    executable = build_fortran(tmp_path, program)
    run(executable, tmp_path)
    results = load_traces(tmp_path)
    (thread,) = results.threads[0]
    assert thread.name == "solver"
    assert thread.alive
    assert thread.cpu_time is None
    assert results["solve"][0].thread_ids.tolist() == [0, 0, 0]
