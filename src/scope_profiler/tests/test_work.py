import io
import time

import numpy as np
import pytest

import scope_profiler as sp
from scope_profiler import ProfileManager, read_h5
from scope_profiler.diff import diff_rows
from scope_profiler.mpi_region import MPIRegion
from scope_profiler.region import Region, combine_work_totals
from scope_profiler.summary import region_row


def _run(path, amounts, unit="particle-steps", extra_call=True):
    ProfileManager.setup(file_path=str(path))
    push = ProfileManager.profile_region("push")
    other = ProfileManager.profile_region("other")
    for amount in amounts:
        with sp.work(amount, unit), push:
            time.sleep(amount * 1e-7)
    if extra_call:
        # A call without work counts neither towards the work nor its time.
        with push:
            time.sleep(0.002)
    with other:
        pass
    ProfileManager.finalize(verbose=False)
    return read_h5(path)


def test_work_totals_and_time_per_work(tmp_path):
    results = _run(tmp_path / "run.h5", [10_000, 20_000])

    push = results["push"]
    work, seconds, unit = push.work_totals
    assert work == 30_000
    assert unit == "particle-steps"
    durations = push.regions[0].durations
    assert seconds == pytest.approx(durations[0] + durations[1])
    assert push.time_per_work == pytest.approx(seconds / 30_000)
    assert results["other"].work_totals is None
    assert results["other"].time_per_work is None

    row = region_row(push)
    assert row["work"] == 30_000
    assert row["per_work"] == pytest.approx(seconds / 30_000)
    assert row["work_unit"] == "particle-steps"
    assert region_row(results["other"])["work"] is None


def test_summary_table_shows_work_columns_only_when_reported(tmp_path):
    results = _run(tmp_path / "run.h5", [1000])
    stream = io.StringIO()
    results.print_summary(stream=stream, suppress_notes=True)
    table = stream.getvalue()
    assert "time/work [s]" in table
    assert "1000 particle-steps" in table

    plain = tmp_path / "plain.h5"
    ProfileManager.setup(file_path=str(plain))
    with ProfileManager.profile_region("other"):
        pass
    ProfileManager.finalize(verbose=False)
    stream = io.StringIO()
    read_h5(plain).print_summary(stream=stream, suppress_notes=True)
    assert "time/work" not in stream.getvalue()


def test_diff_compares_time_per_work_across_run_sizes(tmp_path):
    small = _run(tmp_path / "small.h5", [10_000], extra_call=False)
    large = _run(tmp_path / "large.h5", [40_000], extra_call=False)

    rows = {row["name"]: row for row in diff_rows(small, large, metric="per_work")}

    assert rows["push"]["a"] == pytest.approx(small["push"].time_per_work)
    assert rows["push"]["b"] == pytest.approx(large["push"].time_per_work)
    # Without work there is nothing to compare.
    assert "other" not in rows


def test_work_rejects_non_numbers_and_ignores_bad_metadata():
    with pytest.raises(TypeError, match="must be a number"):
        sp.work("many")
    with pytest.raises(TypeError, match="must be a number"):
        sp.work(True)

    region = Region(
        np.array([0, 10, 20]),
        np.array([5, 15, 30]),
        event_metadata=[{"work": "x"}, {"work": 4}, {}],
    )
    assert region.work_totals == (4.0, 5e-9, None)
    assert combine_work_totals([None, None]) is None
    assert MPIRegion("r", {0: Region(np.array([0]), np.array([1]))}).work_totals is None


@pytest.fixture
def _own_opt_in_tags(monkeypatch):
    """A registry of opt-in tags of this test's own; the real one outlives resets."""
    from scope_profiler import profile_manager

    monkeypatch.setattr(profile_manager, "_OPT_IN_TAGS", set())
    monkeypatch.setattr(profile_manager, "_OPT_IN_TAG_MODULES", {})
    monkeypatch.delenv("SCOPE_PROFILER_ENABLE_TAGS", raising=False)
    ProfileManager.reset()
    yield
    ProfileManager.reset()


def _library_step(calls):
    prof = sp.library("worklib")

    @prof.profile("step", work=lambda x, scale=1: calls.append(x) or len(x) * scale)
    def step(x, scale=1):
        return sum(x)

    def assemble(n):
        with prof.region("assemble", work=n, work_unit="cells"):
            pass

    return step, assemble


@pytest.mark.usefixtures("_own_opt_in_tags")
def test_decorator_work_is_not_evaluated_while_the_tag_is_off(tmp_path):
    calls = []
    step, assemble = _library_step(calls)
    ProfileManager.setup(file_path=str(tmp_path / "off.h5"))
    assert step([1, 2, 3]) == 6
    assemble(5)
    results = ProfileManager.finalize(verbose=False, return_results=True)
    assert calls == []
    assert "worklib.step" not in results.region_names
    assert "worklib.assemble" not in results.region_names


@pytest.mark.usefixtures("_own_opt_in_tags")
def test_decorator_and_region_record_work_per_call(tmp_path):
    calls = []
    step, assemble = _library_step(calls)
    path = tmp_path / "on.h5"
    ProfileManager.setup(file_path=str(path), enable_tags=["worklib"])
    step([1, 2, 3])
    step([1, 2], scale=10)
    assemble(7)
    assemble(9)
    ProfileManager.finalize(verbose=False)
    results = read_h5(path)
    assert len(calls) == 2
    work, _, unit = results["worklib.step"].work_totals
    assert work == 3 + 20
    assert unit is None
    work, _, unit = results["worklib.assemble"].work_totals
    assert work == 16
    assert unit == "cells"


def test_decorator_work_takes_a_number_and_checks_it(tmp_path):
    ProfileManager.reset()

    @ProfileManager.profile("fixed", work=4, work_unit="markers")
    def fixed():
        pass

    @ProfileManager.profile("wrong", work=lambda: "many")
    def wrong():
        pass

    path = tmp_path / "fixed.h5"
    ProfileManager.setup(file_path=str(path))
    fixed()
    fixed()
    with pytest.raises(TypeError, match="work must be a number"):
        wrong()
    with pytest.raises(TypeError, match="work must be a number"):
        ProfileManager.region("bad", work=True)
    with ProfileManager.region("numpy", work=np.int64(3)):
        pass
    ProfileManager.finalize(verbose=False)
    results = read_h5(path)
    assert results["fixed"].work_totals[0] == 8
    assert results["fixed"].work_totals[2] == "markers"
    assert results["numpy"].work_totals[0] == 3
    ProfileManager.reset()


def test_work_is_skipped_in_aggregation_mode(tmp_path):
    ProfileManager.reset()
    calls = []

    @ProfileManager.profile("step", work=lambda: calls.append(1) or 5)
    def step():
        pass

    ProfileManager.setup(file_path=str(tmp_path / "agg.h5"), aggregation_mode=True)
    step()
    region = ProfileManager.region("block", work=3)
    assert region is ProfileManager.get_region("block")
    with region:
        pass
    results = ProfileManager.finalize(verbose=False, return_results=True)
    assert calls == []
    assert results["step"].num_calls == 1
    assert results["step"].work_totals is None
    ProfileManager.reset()


def test_region_without_a_profiler_ignores_work():
    ProfileManager.reset()
    region = ProfileManager.region("idle", work=3)
    assert region is ProfileManager.get_region("idle")
    with region:
        pass
    ProfileManager.reset()


def test_work_scope_closes_when_the_block_raises(tmp_path):
    ProfileManager.reset()
    path = tmp_path / "raise.h5"
    ProfileManager.setup(file_path=str(path))
    with pytest.raises(ValueError):
        with ProfileManager.region("fails", work=2, work_unit="cells"):
            raise ValueError("boom")
    with ProfileManager.region("after"):
        pass
    ProfileManager.finalize(verbose=False)
    results = read_h5(path)
    assert results["fails"].work_totals[0] == 2
    assert results["after"].work_totals is None
    ProfileManager.reset()


def test_work_is_the_region_s_own_not_that_of_regions_inside_it(tmp_path):
    ProfileManager.reset()

    @ProfileManager.profile("outer", work=lambda n: n, work_unit="cells")
    def outer(n):
        with ProfileManager.region("inner"):
            pass
        with ProfileManager.region("block", work=5, work_unit="markers"):
            with ProfileManager.region("deepest"):
                pass
        with sp.metadata(tag="x"), ProfileManager.region("tagged"):
            pass

    path = tmp_path / "nested.h5"
    ProfileManager.setup(file_path=str(path))
    outer(33792)
    outer(8)
    ProfileManager.finalize(verbose=False)
    results = read_h5(path)
    assert results["outer"].work_totals[0] == 33792 + 8
    assert results["outer"].work_totals[2] == "cells"
    assert results["block"].work_totals[0] == 10
    assert results["block"].work_totals[2] == "markers"
    for name in ("inner", "deepest", "tagged"):
        assert results[name].work_totals is None, name
