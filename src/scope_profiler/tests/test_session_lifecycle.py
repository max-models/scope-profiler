"""A session is the profiling window: nothing records once its block has exited."""

import pytest

from scope_profiler import ProfileManager, read_h5
from scope_profiler.region_profiler import DisabledProfileRegion


@pytest.fixture
def work():
    """A decorated function, declared after the conftest reset forgets decorators."""

    @ProfileManager.profile("work")
    def work():
        return 1

    return work


def _assert_inactive(work):
    assert not ProfileManager.is_active()
    assert not ProfileManager.is_configured()
    assert ProfileManager._region_cls is DisabledProfileRegion
    work()
    assert ProfileManager.get_all_regions() == {}


def test_a_session_ends_inactive(tmp_path, work):
    out = tmp_path / "run.h5"
    with ProfileManager.session(file_path=str(out), verbose=False):
        assert ProfileManager.is_active()
        work()

    _assert_inactive(work)
    assert read_h5(str(out)).get_region("work").num_calls == 1


def test_a_session_keeps_its_results(tmp_path, work):
    with ProfileManager.session(output=None, return_results=True, verbose=False) as run:
        work()
        work()

    _assert_inactive(work)
    assert run.results.get_region("work").num_calls == 2
    assert ProfileManager.last_results() is run.results


def test_a_session_whose_block_raises_ends_inactive(tmp_path, work):
    out = tmp_path / "run.h5"
    with (
        pytest.raises(ValueError, match="boom"),
        ProfileManager.session(file_path=str(out), verbose=False),
    ):
        work()
        raise ValueError("boom")

    _assert_inactive(work)
    assert read_h5(str(out)).get_region("work").num_calls == 1


def test_a_session_used_as_a_decorator_ends_inactive(tmp_path, work):
    out = tmp_path / "run.h5"

    @ProfileManager.session(file_path=str(out), verbose=False)
    def profiled():
        work()

    profiled()
    _assert_inactive(work)
    profiled()
    _assert_inactive(work)
    assert read_h5(str(out)).get_region("work").num_calls == 1


def test_the_next_session_records_only_its_own_calls(tmp_path, work):
    first, second = tmp_path / "first.h5", tmp_path / "second.h5"
    with ProfileManager.session(file_path=str(first), verbose=False):
        work()
    work()
    with ProfileManager.session(file_path=str(second), verbose=False):
        work()
        work()

    assert read_h5(str(first)).get_region("work").num_calls == 1
    assert read_h5(str(second)).get_region("work").num_calls == 2


def test_setup_and_finalize_keep_recording_after_a_checkpoint(tmp_path, work):
    out = tmp_path / "run.h5"
    ProfileManager.setup(file_path=str(out))
    work()
    ProfileManager.finalize(verbose=False)

    assert ProfileManager.is_active()
    work()
    ProfileManager.finalize(verbose=False)
    assert read_h5(str(out)).get_region("work").num_calls == 1


def test_reuse_active_joins_a_live_run(tmp_path, work):
    outer = tmp_path / "outer.h5"
    inner = tmp_path / "inner.h5"
    ProfileManager.setup(file_path=str(outer))

    with pytest.raises(RuntimeError, match="already configured"):
        with ProfileManager.session(file_path=str(inner), verbose=False):
            pass

    with ProfileManager.session(
        file_path=str(inner), reuse_active=True, return_results=True, verbose=False
    ) as run:
        work()

    assert run.results is None
    assert not inner.exists()
    assert ProfileManager.is_active()
    work()
    ProfileManager.finalize(verbose=False)

    results = read_h5(str(outer))
    assert results.get_region("work").num_calls == 2
    assert "scope_profiler.session" not in results.region_names


def test_reuse_active_without_a_live_run_is_an_ordinary_session(tmp_path, work):
    out = tmp_path / "run.h5"
    with ProfileManager.session(file_path=str(out), reuse_active=True, verbose=False):
        work()

    _assert_inactive(work)
    assert read_h5(str(out)).get_region("work").num_calls == 1


def test_reuse_active_as_a_decorator_joins_each_time(tmp_path, work):
    outer = tmp_path / "outer.h5"

    @ProfileManager.session(reuse_active=True, verbose=False)
    def profiled():
        work()

    ProfileManager.setup(file_path=str(outer))
    profiled()
    profiled()
    ProfileManager.finalize(verbose=False)
    assert read_h5(str(outer)).get_region("work").num_calls == 2


def test_replace_and_reuse_active_exclude_each_other():
    with pytest.raises(TypeError, match="cannot be combined"):
        ProfileManager.session(replace=True, reuse_active=True)
