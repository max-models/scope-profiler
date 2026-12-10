"""The ways scope-profiler's main user drives it, and some it does not yet.

``fixtures/downstream_app/app.py`` is instrumented the way GVEC is (decorated
stages, an opt-in fine-grained tag, a ``main(args)`` whose ``--timings`` flag
profiles the run in a session). These tests run it as GVEC's command line,
notebooks, driver scripts and test suite do, and in the harder settings it is
heading for: repeated runs in one process, failing runs, many runs under one
outer profile, ``scope-profiler run``, threads and a Fortran kernel in the same
process. The MPI case is ``check_downstream_mpi.py``, run under ``mpirun`` in CI.
"""

import importlib.util
import itertools
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from scope_profiler import ProfileManager, read_h5
from scope_profiler.region_profiler import DisabledProfileRegion

APP_PATH = Path(__file__).parent / "fixtures" / "downstream_app" / "app.py"
SESSION_ROOT = "scope_profiler.session"
_module_ids = itertools.count()


def load_app():
    """Import the app as a new module, so its decorators register again."""
    name = f"downstream_app_{next(_module_ids)}"
    spec = importlib.util.spec_from_file_location(name, APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The app, loaded after the reset, running in a scratch directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCOPE_PROFILER_ENABLE_TAGS", raising=False)
    return load_app()


def calls(path):
    """Map each region of the profile at ``path`` to its number of calls."""
    results = read_h5(str(path))
    return {name: results.get_region(name).num_calls for name in results.region_names}


def assert_inactive(app):
    """Profiling is off, and the instrumented code records nothing."""
    assert not ProfileManager.is_active()
    assert ProfileManager._region_cls is DisabledProfileRegion
    app.run(stages=1, points=1)
    assert all(
        isinstance(region, DisabledProfileRegion)
        for region in ProfileManager.get_all_regions().values()
    )


# --- The command line: pygvec run [-t | -tt] -----------------------------------


def test_timings_records_the_main_regions(app):
    app.main(["--timings", "--out", "run.h5", "--stages", "2", "--points", "3"])

    assert calls("run.h5") == {
        SESSION_ROOT: 1,
        "run_stage": 2,
        "diag_stage_eval": 2,
        "solve": 2,
    }
    assert_inactive(app)


def test_double_timings_also_records_the_fine_grained_regions(app):
    app.main(["-tt", "--out", "run.h5", "--stages", "2", "--points", "3"])

    recorded = calls("run.h5")
    assert set(recorded) == {SESSION_ROOT} | app.MAIN_REGIONS | app.FINE_GRAIN_REGIONS
    assert recorded["bind"] == recorded["eval_aux"] == 2 * 3
    assert_inactive(app)


def test_the_environment_turns_the_fine_grained_regions_on(app, monkeypatch):
    monkeypatch.setenv("SCOPE_PROFILER_ENABLE_TAGS", app.FINE_GRAIN_TAG)
    app.main(["-t", "--out", "run.h5", "--stages", "1", "--points", "4"])

    assert calls("run.h5")["bind"] == 4


def test_a_run_without_timings_records_nothing(app, tmp_path):
    assert app.main(["--stages", "2", "--points", "3"]) == 2 * (0 + 1 + 2)

    assert list(tmp_path.iterdir()) == []
    assert_inactive(app)


def test_a_failing_run_writes_its_timings_and_ends_inactive(app):
    with pytest.raises(RuntimeError, match="stage 1 failed"):
        app.main(["-t", "--out", "run.h5", "--stages", "3", "--fail-at", "1"])

    # Stage 0 ran, stage 1 raised inside its diagnostics, stage 2 never began.
    recorded = calls("run.h5")
    assert recorded["run_stage"] == recorded["diag_stage_eval"] == 2
    assert recorded["solve"] == 1
    assert_inactive(app)

    app.main(["-t", "--out", "again.h5", "--stages", "1"])
    assert calls("again.h5")["run_stage"] == 1


# --- Many runs in one process: notebooks and test suites -----------------------


def test_repeated_runs_each_record_only_their_own_calls(app):
    app.main(["-t", "--out", "first.h5", "--stages", "1"])
    app.main(["--stages", "5"])
    app.main(["-tt", "--out", "second.h5", "--stages", "3", "--points", "2"])
    app.main(["-t", "--out", "third.h5", "--stages", "2"])

    assert calls("first.h5")["run_stage"] == 1
    assert calls("second.h5")["run_stage"] == 3
    assert calls("second.h5")["bind"] == 3 * 2
    # The tag the -tt run enabled ends with it.
    assert calls("third.h5") == {
        SESSION_ROOT: 1,
        "run_stage": 2,
        "diag_stage_eval": 2,
        "solve": 2,
    }
    assert_inactive(app)


def test_a_test_suite_using_the_fresh_profiler_fixture(app, fresh_profiler):
    app.main(["--timings", "--out", "run.h5", "--stages", "1"])

    assert calls("run.h5")["run_stage"] == 1
    assert not ProfileManager.is_active()


def test_two_copies_of_the_app_share_one_session(app):
    """Decorators registered by a module imported twice both record."""
    other = load_app()
    with ProfileManager.session(file_path="run.h5", verbose=False):
        app.run(stages=1, points=1)
        other.run(stages=2, points=1)

    assert calls("run.h5")["run_stage"] == 3


# --- An outer profile: driver scripts and scope-profiler run -------------------


def test_a_driver_profiles_many_runs_in_one_outer_session(app, tmp_path):
    with ProfileManager.session(file_path="outer.h5", verbose=False):
        for index in range(3):
            app.main(["-t", "--join", "--out", f"inner{index}.h5", "--stages", "2"])
        assert ProfileManager.is_active()

    assert calls("outer.h5") == {
        SESSION_ROOT: 1,
        "run_stage": 6,
        "diag_stage_eval": 6,
        "solve": 6,
    }
    assert sorted(path.name for path in tmp_path.iterdir()) == ["outer.h5"]
    assert_inactive(app)


def test_without_join_a_run_inside_an_outer_session_raises(app):
    with ProfileManager.session(file_path="outer.h5", verbose=False):
        app.run(stages=1, points=1)
        with pytest.raises(RuntimeError, match="already configured"):
            app.main(["-t", "--out", "inner.h5"])
        # The refused session set nothing up, so the outer run goes on.
        assert ProfileManager.is_active()
        app.run(stages=1, points=1)

    assert calls("outer.h5")["run_stage"] == 2
    assert not Path("inner.h5").exists()


def test_a_joined_run_records_with_the_outer_runs_tags(app):
    with ProfileManager.session(file_path="plain.h5", verbose=False):
        app.main(["-tt", "--join", "--stages", "1"])
    assert app.FINE_GRAIN_REGIONS.isdisjoint(calls("plain.h5"))

    with ProfileManager.session(file_path="all.h5", enable_tags=["*"], verbose=False):
        app.main(["-t", "--join", "--stages", "1", "--points", "2"])
    assert calls("all.h5")["bind"] == 2


def test_a_join_inside_a_failing_outer_run(app):
    with (
        pytest.raises(RuntimeError, match="stage 0 failed"),
        ProfileManager.session(file_path="outer.h5", verbose=False),
    ):
        app.main(["-t", "--join", "--stages", "1"])
        app.main(["-t", "--join", "--stages", "1", "--fail-at", "0"])

    assert calls("outer.h5")["run_stage"] == 2
    assert_inactive(app)


DRIVER = """\
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("app", {app!r})
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
app.main(sys.argv[1:])
app.main(sys.argv[1:])
"""


def _scope_profiler_run(tmp_path, *app_args):
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(app=str(APP_PATH)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("SCOPE_PROFILER")}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "scope_profiler",
            "run",
            "-o",
            "outer.h5",
            str(driver),
            *app_args,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.slow
def test_runs_joining_scope_profiler_run(tmp_path):
    result = _scope_profiler_run(tmp_path, "-t", "--join", "--out", "inner.h5")

    assert result.returncode == 0, result.stderr
    assert calls(tmp_path / "outer.h5")["run_stage"] == 2 * 2
    assert not (tmp_path / "inner.h5").exists()


@pytest.mark.slow
def test_a_run_not_joining_scope_profiler_run_fails(tmp_path):
    result = _scope_profiler_run(tmp_path, "-t", "--out", "inner.h5")

    assert result.returncode != 0
    assert "already configured" in result.stderr
    assert not (tmp_path / "inner.h5").exists()


# --- Threads -------------------------------------------------------------------


def test_stages_on_a_thread_pool(app):
    app.main(["-t", "--out", "run.h5", "--stages", "4", "--threads", "3"])

    recorded = calls("run.h5")
    assert recorded["run_stage"] == recorded["solve"] == 4
    assert_inactive(app)

    # A thread started after the session records nothing either.
    worker = threading.Thread(target=app.run, kwargs={"stages": 2})
    worker.start()
    worker.join()
    assert_inactive(app)


def test_threads_joining_an_outer_run(app):
    with ProfileManager.session(
        file_path="outer.h5", track_threads=True, verbose=False
    ):
        app.main(["-t", "--join", "--stages", "3", "--threads", "2"])
        app.main(["-t", "--join", "--stages", "2"])

    assert calls("outer.h5")["run_stage"] == 5


# --- A Fortran kernel in the same process --------------------------------------

FORTRAN_KERNEL = """\
module downstream_kernel
   use iso_c_binding, only: c_int
   use scope_profiler, only: sp_init, sp_region, sp_begin, sp_end, sp_finalize
   implicit none
contains
   subroutine kernel_init() bind(c, name="kernel_init")
      call sp_init("kernel", 0)
   end subroutine kernel_init

   subroutine kernel_evaluate(n) bind(c, name="kernel_evaluate")
      integer(c_int), value :: n
      integer :: id, i
      id = sp_region("fortran:evaluate")
      do i = 1, n
         call sp_begin(id)
         call sp_end(id)
      end do
   end subroutine kernel_evaluate

   subroutine kernel_finalize() bind(c, name="kernel_finalize")
      call sp_finalize()
   end subroutine kernel_finalize
end module downstream_kernel
"""


def _fortran_compiler():
    for name in ("gfortran", "ifx", "ifort", "flang", "nvfortran"):
        if shutil.which(name):
            return shutil.which(name)
    return None


@pytest.fixture
def kernel(tmp_path):
    """The Fortran kernel as a shared library, loaded with ctypes."""
    import ctypes

    from scope_profiler.native_trace import fortran_source_path

    compiler = _fortran_compiler()
    module = fortran_source_path()
    if compiler is None or not module.exists():
        pytest.skip("no Fortran compiler or scope_profiler.f90")
    build = tmp_path / "build"
    build.mkdir()
    source = build / "kernel.f90"
    source.write_text(FORTRAN_KERNEL)
    library = build / "libkernel.so"
    subprocess.run(
        [
            compiler,
            "-O1",
            "-fPIC",
            "-shared",
            "-o",
            str(library),
            str(module),
            str(source),
        ],
        cwd=build,
        check=True,
        capture_output=True,
    )
    return ctypes.CDLL(str(library))


@pytest.mark.slow
def test_a_fortran_kernel_profiled_in_two_sessions(app, kernel, tmp_path):
    """Python and Fortran regions in one file, run after run (GVEC's binding)."""
    for path, evaluations, stages in (("first.h5", 3, 1), ("second.h5", 5, 2)):
        traces = tmp_path / path.replace(".h5", "_traces")
        traces.mkdir()
        os.chdir(traces)
        with ProfileManager.session(
            file_path=str(tmp_path / path), native_traces=str(traces), verbose=False
        ):
            kernel.kernel_init()
            app.run(stages=stages, points=1)
            kernel.kernel_evaluate(evaluations)
            kernel.kernel_finalize()
        os.chdir(tmp_path)

        recorded = calls(tmp_path / path)
        assert recorded["fortran:evaluate"] == evaluations
        assert recorded["run_stage"] == stages
    assert_inactive(app)
