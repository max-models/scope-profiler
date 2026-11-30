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
