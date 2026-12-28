"""End-to-end tests for the opt-in pytest plugin."""

# pytester forgets the modules a test imported, and h5py cannot be imported twice.
import h5py  # noqa: F401

from scope_profiler import read_h5

# pytester is bundled with pytest but must be explicitly enabled for its
# temporary-project fixture.
pytest_plugins = ("pytester",)


def test_plugin_profiles_each_selected_test_call(pytester, tmp_path):
    pytester.makepyfile(
        test_sample="""
        def test_fast():
            assert 1 + 1 == 2

        def test_slow():
            sum(range(100))
        """,
    )
    output = tmp_path / "pytest-profile.h5"

    result = pytester.runpytest_subprocess(
        "--scope-profile",
        "--scope-profile-out",
        str(output),
    )

    result.assert_outcomes(passed=2)
    assert output.exists()
    assert read_h5(output).region_names == [
        "pytest::test_sample.py::test_fast::call",
        "pytest::test_sample.py::test_slow::call",
    ]


def test_plugin_can_include_setup_and_teardown(pytester, tmp_path):
    pytester.makepyfile(
        test_sample="""
        import pytest

        @pytest.fixture
        def value():
            yield 3

        def test_value(value):
            assert value == 3
        """,
    )
    output = tmp_path / "phases.h5"

    result = pytester.runpytest_subprocess(
        "--scope-profile",
        "--scope-profile-phases=all",
        "--scope-profile-out",
        str(output),
    )

    result.assert_outcomes(passed=1)
    assert read_h5(output).region_names == [
        "pytest::test_sample.py::test_value::setup",
        "pytest::test_sample.py::test_value::call",
        "pytest::test_sample.py::test_value::teardown",
    ]


def test_plugin_runs_inside_this_process(pytester, tmp_path):
    """The run owns its manager: this test's own profiler stays as it was."""
    pytester.makepyfile(
        test_sample="""
        def test_pass():
            pass

        def test_fail():
            assert False
        """,
    )
    calls = tmp_path / "calls.h5"
    phases = tmp_path / "phases.h5"

    result = pytester.runpytest_inprocess(
        "--scope-profile", "--scope-profile-out", calls
    )
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines([f"*scope-profiler: wrote {calls}"])
    assert len(read_h5(calls).region_names) == 2

    pytester.runpytest_inprocess(
        "--scope-profile", "--scope-profile-phases=all", "--scope-profile-out", phases
    )
    assert len(read_h5(phases).region_names) == 6

    unprofiled = pytester.runpytest_inprocess()
    unprofiled.stdout.no_fnmatch_line("*scope-profiler: wrote*")


def test_parallel_test_runs_are_refused(pytester, tmp_path):
    pytester.makeconftest(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--numprocesses', dest='numprocesses', type=int)\n",
    )
    # without the real plugin, whose option of the same name would clash
    result = pytester.runpytest_inprocess(
        "-p", "no:xdist", "--scope-profile", "--numprocesses=2"
    )
    result.stderr.fnmatch_lines(["*does not support pytest-xdist yet*"])
