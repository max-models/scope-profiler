"""Native regions collected automatically: no sp_init, no native_traces=, no import.

The C/C++ default context starts by itself when ``SCOPE_PROFILER_NATIVE_PREFIX``
is set, and a Python run sets it at ``setup()`` and hands every loaded library
off at ``finalize()`` (``scope_profiler.native_handoff``).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scope_profiler import ProfileManager, read_h5
from scope_profiler.native_handoff import PID_ENV, PREFIX_ENV, RANK_ENV
from scope_profiler.native_trace import c_include_dir
from scope_profiler.tests.test_c_api import (
    COMPILER,
    CXX_COMPILER,
    SOURCE,
    build,
)
from scope_profiler.tests.test_c_hdf5_output import HDF5_FLAGS

pytestmark = [
    pytest.mark.skipif(COMPILER is None, reason="no C compiler on PATH"),
    pytest.mark.skipif(
        not sys.platform.startswith(("linux", "darwin")),
        reason="library discovery needs Linux or macOS",
    ),
]

KERNELS = """
#include "scope_profiler.h"
#include <math.h>

double NAME_solve(int n)
{
    int inner = sp_region("c:NAME");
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


def build_library(tmp_path: Path, name: str = "kernels", extra=()) -> ctypes.CDLL:
    """A ctypes-loaded C library with its own copy of the profiler."""
    source = tmp_path / f"{name}.c"
    source.write_text(KERNELS.replace("NAME", name))
    library = tmp_path / f"lib{name}.so"
    result = subprocess.run(
        [
            COMPILER,
            "-std=c99",
            "-O1",
            "-fPIC",
            "-shared",
            f"-I{c_include_dir()}",
            str(source),
            str(SOURCE),
            "-lm",
            "-pthread",
            "-o",
            str(library),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = ctypes.CDLL(str(library))
    solve = getattr(loaded, f"{name}_solve")
    solve.argtypes = [ctypes.c_int]
    solve.restype = ctypes.c_double
    return loaded


@pytest.fixture
def clean_manager():
    saved = {name: os.environ.get(name) for name in (PREFIX_ENV, RANK_ENV, PID_ENV)}
    yield
    ProfileManager._reset()
    for name, value in saved.items():
        assert os.environ.get(name) == value, f"{name} was not restored"


def run_python_side(tmp_path: Path, solve, **settings) -> Path:
    output = tmp_path / "mixed.h5"
    ProfileManager.setup(file_path=str(output), **settings)
    for _ in range(3):
        with ProfileManager.region("python:step"):
            solve(2000)
    ProfileManager.finalize(verbose=False)
    return output


def assert_nested(results, native_name: str) -> None:
    assert results["python:step"].num_calls == 3
    assert results[native_name].num_calls == 3
    depths = {}
    for call in results.call_stack(rank=0):
        depths.setdefault(call["name"], set()).add(call["depth"])
    assert depths["python:step"] == {0}
    assert depths[native_name] == {1}


def test_a_c_library_lands_in_the_python_run_by_itself(tmp_path, clean_manager):
    library = build_library(tmp_path)
    output = run_python_side(tmp_path, library.kernels_solve)

    results = read_h5(output)
    assert sorted(results.region_names) == ["c:kernels", "python:step"]
    assert_nested(results, "c:kernels")
    # Nothing left behind: not beside the output, not in the private folder.
    assert sorted(
        p.name for p in tmp_path.iterdir() if p.suffix in {".h5", ".spt"}
    ) == ["mixed.h5"]
    collector = ProfileManager.get_config()._native_collector
    ProfileManager._reset()
    assert not collector.directory.exists()


@pytest.mark.skipif(HDF5_FLAGS is None, reason="no usable libhdf5 for the C compiler")
def test_an_hdf5_writing_library_is_collected_the_same_way(tmp_path, clean_manager):
    library = build_library(tmp_path, "h5kernels", ["-DSP_USE_HDF5", *HDF5_FLAGS])
    results = read_h5(run_python_side(tmp_path, library.h5kernels_solve))
    assert_nested(results, "c:h5kernels")


@pytest.mark.skipif(CXX_COMPILER is None, reason="no C++ compiler on PATH")
def test_a_hidden_visibility_header_only_cxx_module_is_found(tmp_path, clean_manager):
    """The build a pybind11 extension gets: header-only, -fvisibility=hidden."""
    source = tmp_path / "cxxkernels.cpp"
    source.write_text(
        """
#define SP_HEADER_ONLY
#include "scope_profiler.hpp"
#include <cmath>

extern "C" __attribute__((visibility("default"))) double cxx_solve(int n)
{
    SP_PROFILE_SCOPE("cxx:solve");
    double acc = 0.0;
    for (int i = 1; i <= n; ++i) acc += std::sqrt((double)i);
    return acc;
}
"""
    )
    library_path = tmp_path / "libcxxkernels.so"
    result = subprocess.run(
        [
            CXX_COMPILER,
            "-std=c++17",
            "-O1",
            "-fPIC",
            "-shared",
            "-fvisibility=hidden",
            f"-I{c_include_dir()}",
            str(source),
            "-pthread",
            "-o",
            str(library_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    library = ctypes.CDLL(str(library_path))
    library.cxx_solve.argtypes = [ctypes.c_int]
    library.cxx_solve.restype = ctypes.c_double

    results = read_h5(run_python_side(tmp_path, library.cxx_solve))
    assert_nested(results, "cxx:solve")


def test_two_libraries_with_their_own_profiler_are_both_collected(
    tmp_path, clean_manager
):
    first = build_library(tmp_path, "first")
    second = build_library(tmp_path, "second")

    def both(n):
        first.first_solve(n)
        second.second_solve(n)

    results = read_h5(run_python_side(tmp_path, both))
    assert_nested(results, "c:first")
    assert_nested(results, "c:second")


def test_a_second_finalize_collects_what_was_recorded_since(tmp_path, clean_manager):
    library = build_library(tmp_path, "again")
    output = run_python_side(tmp_path, library.again_solve)
    assert read_h5(output)["c:again"].num_calls == 3

    with ProfileManager.region("python:step"):
        library.again_solve(10)
    ProfileManager.finalize(verbose=False)
    assert read_h5(output)["c:again"].num_calls == 1


def test_native_regions_false_sets_nothing_and_collects_nothing(
    tmp_path, clean_manager
):
    library = build_library(tmp_path, "off")
    output = tmp_path / "off.h5"
    before = os.environ.get(PREFIX_ENV)
    ProfileManager.setup(file_path=str(output), native_regions=False)
    assert os.environ.get(PREFIX_ENV) == before
    assert ProfileManager.get_config()._native_collector is None
    with ProfileManager.region("python:step"):
        library.off_solve(10)
    ProfileManager.finalize(verbose=False)
    assert read_h5(output).region_names == ["python:step"]


def test_deactivated_profiling_sets_nothing(clean_manager):
    before = os.environ.get(PREFIX_ENV)
    ProfileManager.setup(deactivate_profiling=True, deactivate_file_output=True)
    assert os.environ.get(PREFIX_ENV) == before
    assert ProfileManager.get_config()._native_collector is None


def test_an_explicit_sp_init_is_left_to_its_owner(tmp_path, clean_manager):
    """The manual flow keeps working: sp_handoff() never touches sp_init()."""
    source = tmp_path / "manual.c"
    source.write_text(
        KERNELS.replace("NAME", "manual")
        + """
void manual_start(const char *prefix) { sp_init(prefix, 0); }
int manual_stop(void) { return sp_finalize(); }
"""
    )
    library_path = tmp_path / "libmanual.so"
    subprocess.run(
        [COMPILER, "-std=c99", "-fPIC", "-shared", f"-I{c_include_dir()}",
         str(source), str(SOURCE), "-lm", "-pthread", "-o", str(library_path)],
        check=True,
        timeout=300,
    )  # fmt: skip
    library = ctypes.CDLL(str(library_path))
    library.manual_solve.argtypes = [ctypes.c_int]
    library.manual_solve.restype = ctypes.c_double

    output = tmp_path / "manual.h5"
    ProfileManager.setup(file_path=str(output))
    library.manual_start(str(tmp_path / "trace").encode())
    with ProfileManager.region("python:step"):
        library.manual_solve(10)
    library.manual_stop()
    ProfileManager.finalize(verbose=False, native_traces=tmp_path)
    assert sorted(read_h5(output).region_names) == ["c:manual", "python:step"]


def test_scope_profiler_run_collects_native_regions(tmp_path):
    build_library(tmp_path, "cli")
    script = tmp_path / "app.py"
    script.write_text(
        f"""
import ctypes
import scope_profiler as sp

lib = ctypes.CDLL({str(tmp_path / "libcli.so")!r})
lib.cli_solve.argtypes = [ctypes.c_int]
lib.cli_solve.restype = ctypes.c_double


@sp.profile("python:main")
def main():
    lib.cli_solve(100)


main()
"""
    )
    env = {k: v for k, v in os.environ.items() if k != PREFIX_ENV}
    result = subprocess.run(
        [sys.executable, "-m", "scope_profiler", "run", "-o", "out.h5", str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "were not collected" not in result.stderr
    results = read_h5(tmp_path / "out.h5")
    assert results["c:cli"].num_calls == 1
    assert results["python:main"].num_calls == 1


STANDALONE = r"""
#define _POSIX_C_SOURCE 200809L /* unsetenv() under -std=c99 */
#include "scope_profiler.h"
#include <stdlib.h>

int main(int argc, char **argv)
{
    int step = sp_region("step");
    int i;

    for (i = 0; i < 4; ++i) {
        sp_begin(step);
        sp_end(step);
    }
    if (argc > 1) {
        unsetenv("SCOPE_PROFILER_NATIVE_PREFIX");
    }
    return sp_is_active() ? 0 : 3;
}
"""


def run_standalone(tmp_path: Path, env_extra: dict, *args):
    executable = build(tmp_path, STANDALONE, name="standalone")
    env = {
        k: v for k, v in os.environ.items() if k not in (PREFIX_ENV, RANK_ENV, PID_ENV)
    }
    env.update(env_extra)
    return subprocess.run(
        [str(executable), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_a_c_program_profiles_from_the_environment_alone(tmp_path):
    result = run_standalone(tmp_path, {PREFIX_ENV: "out", RANK_ENV: "3"})
    assert result.returncode == 0, result.stderr
    (written,) = tmp_path.glob("out_rank00003.*")
    from scope_profiler.native_trace import load_traces

    assert load_traces([written]).get_region("step").num_calls == 4


def test_the_launcher_rank_is_used_without_the_rank_variable(tmp_path):
    result = run_standalone(tmp_path, {PREFIX_ENV: "out", "PMI_RANK": "2"})
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.glob("out_rank00002.*"))


def test_without_the_variable_nothing_starts(tmp_path):
    result = run_standalone(tmp_path, {})
    assert result.returncode == 3
    assert not list(tmp_path.glob("*_rank*"))


def test_a_child_process_with_another_pid_does_not_start(tmp_path):
    result = run_standalone(tmp_path, {PREFIX_ENV: "out", PID_ENV: "1"})
    assert result.returncode == 3
    assert not list(tmp_path.glob("out_rank*"))


def test_a_missed_hand_off_is_reported_not_written(tmp_path):
    result = run_standalone(tmp_path, {PREFIX_ENV: "out"}, "unset")
    assert result.returncode == 0
    assert "were not collected" in result.stderr
    assert not list(tmp_path.glob("out_rank*"))
