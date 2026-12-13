"""Tests for splitting the wait before a collective from the collective."""

import time

import pytest

import scope_profiler as sp
from scope_profiler import CollectiveRegion, ProfileManager


class FakeComm:
    """A communicator whose barrier takes a known time."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls = 0

    def Barrier(self) -> None:
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Set up an in-memory run, finalize it, and return the results."""

    def start(**kwargs):
        ProfileManager.setup(deactivate_file_output=True, **kwargs)

    yield start
    ProfileManager.reset()


def test_wait_and_body_are_separate_regions(run):
    comm = FakeComm(delay=0.02)
    run()

    with ProfileManager.region("exchange", collective=comm):
        time.sleep(0.001)

    results = ProfileManager.finalize(return_results=True)

    assert comm.calls == 1
    assert "exchange.wait" in results
    assert "exchange" in results
    # The wait is the barrier itself, the body is what came after it.
    assert results["exchange.wait"].total_duration >= 0.02
    assert results["exchange"].total_duration < results["exchange.wait"].total_duration


def test_region_name_is_available_on_the_wrapper():
    region = ProfileManager.region("exchange", collective=FakeComm())

    assert isinstance(region, CollectiveRegion)
    assert region.region_name == "exchange"
    assert region.wait_region_name == "exchange.wait"
    assert region.tags == ()


def test_lowercase_barrier_is_accepted():
    class LowercaseComm:
        calls = 0

        def barrier(self):
            self.calls += 1

    comm = LowercaseComm()
    with ProfileManager.region("exchange", collective=comm):
        pass

    assert comm.calls == 1


def test_profiled_comm_wrapper_is_unwrapped():
    """The wait region times the barrier; the wrapper must not time it again."""
    comm = FakeComm()
    wrapper = type("Wrapper", (), {"communicator": comm})()

    with ProfileManager.region("exchange", collective=wrapper):
        pass

    assert comm.calls == 1


def test_a_missing_barrier_is_reported():
    class NotACommunicator:
        pass

    with pytest.raises(TypeError, match="Barrier"):
        with ProfileManager.region("exchange", collective=NotACommunicator()):
            pass


def test_the_barrier_still_runs_when_profiling_is_off():
    comm = FakeComm()

    # No setup(): the region is disabled, but the synchronisation the caller
    # asked for must not silently disappear.
    with sp.region("exchange", collective=comm):
        pass

    assert comm.calls == 1


def test_aggregation_mode_times_both_regions(tmp_path):
    comm = FakeComm(delay=0.01)
    path = tmp_path / "aggregate.h5"
    ProfileManager.setup(file_path=str(path), aggregation_mode=True)

    with ProfileManager.region("exchange", collective=comm):
        pass

    results = ProfileManager.finalize(return_results=True)
    assert comm.calls == 1
    assert results["exchange.wait"].total_duration >= 0.01
    assert results["exchange"].num_calls == 1


def test_work_applies_to_the_body_not_the_wait(run):
    comm = FakeComm()
    run()

    with ProfileManager.region("exchange", collective=comm, work=3, work_unit="x"):
        pass

    results = ProfileManager.finalize(return_results=True)
    assert results["exchange"].work_totals == (
        3.0,
        results["exchange"].total_duration,
        "x",
    )
    assert results["exchange.wait"].work_totals is None
