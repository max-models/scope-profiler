import io
import json
import math

import numpy as np
import pytest

from scope_profiler import read_h5
from scope_profiler.__main__ import main
from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.mpi_wrappers import format_mpi_region
from scope_profiler.profile_manager import RankPayload
from scope_profiler.what_if import print_what_if, what_if

MS = 1_000_000
ALLREDUCE = format_mpi_region("allreduce", bytes=8, communicator=0)


def _write(path, ranks, metadata=None):
    """``ranks``: rank -> region name -> list of (start_ms, end_ms)."""
    with ProfilingWriter(path, metadata or {"num_nodes": 1}) as writer:
        for rank, regions in ranks.items():
            writer.write_rank(
                rank,
                RankPayload(
                    regions={
                        name: (
                            np.array([int(start * MS) for start, _ in calls]),
                            np.array([int(end * MS) for _, end in calls]),
                        )
                        for name, calls in regions.items()
                    },
                    likwid={},
                    likwid_environment={},
                ),
            )
    return read_h5(path)


def _steps(path):
    """Three steps of 31 ms: rank 3 runs `slow` 30 ms, the others `fast` 10 ms,
    then all allreduce, which ends 1 ms after rank 3 arrives."""
    ranks = {}
    for rank in range(4):
        name = "slow" if rank == 3 else "fast"
        work, allreduce = [], []
        for step in range(3):
            start = 31 * step
            duration = 30 if rank == 3 else 10
            work.append((start, start + duration))
            allreduce.append((start + duration, start + 31))
        ranks[rank] = {name: work, ALLREDUCE: allreduce}
    return _write(path, ranks)


def test_only_the_region_the_others_wait_for_pays_off(tmp_path):
    result = what_if(_steps(tmp_path / "run.h5"))

    assert result["baseline"] == pytest.approx(0.093)
    rows = {row["region"]: row for row in result["regions"]}
    # slow 2x faster: 15 ms less per step on the rank everyone waits for.
    assert rows["slow"]["saved"] == pytest.approx(0.045)
    # fast 2x faster: the fast ranks only wait longer; the run saves nothing,
    # although its naive estimate says 15 ms.
    assert rows["fast"]["saved"] == pytest.approx(0.0)
    assert rows["fast"]["naive"] == pytest.approx(0.015)
    # A network twice as fast halves the 1 ms transfer of each step.
    assert rows["(MPI transfer)"]["saved"] == pytest.approx(0.0015)
    assert result["regions"][0]["region"] == "slow"

    stream = io.StringIO()
    print_what_if(result, stream)
    assert "What if a region were 2x faster" in stream.getvalue()


def test_removing_a_region_and_partial_overlap(tmp_path):
    run = _steps(tmp_path / "run.h5")

    result = what_if(run, regions=["slow"], factor=math.inf)

    # Without `slow`, rank 3 arrives at 0 ms; the others still need 10 ms.
    assert result["regions"][0]["saved"] == pytest.approx(0.06)
    assert result["regions"][0]["naive"] == pytest.approx(0.09)
    stream = io.StringIO()
    print_what_if(result, stream)
    assert "were removed" in stream.getvalue()


def test_single_rank_saves_the_region_time(tmp_path):
    run = _write(
        tmp_path / "serial.h5",
        {0: {"scope_profiler.session": [(0, 100)], "solve": [(10, 50)]}},
    )

    result = what_if(run, factor=4, include_mpi_transfer=True)

    assert [row["region"] for row in result["regions"]] == ["solve"]
    assert result["regions"][0]["saved"] == pytest.approx(0.03)


def test_rooted_collectives_and_late_sender(tmp_path):
    bcast = format_mpi_region("bcast", root=0, communicator=0)
    reduce = format_mpi_region("reduce", root=0, communicator=0)
    send = format_mpi_region("send", peer=1, tag=1, communicator=0)
    recv = format_mpi_region("recv", peer=0, tag=1, communicator=0)
    run = _write(
        tmp_path / "rooted.h5",
        {
            0: {
                "prepare": [(0, 20)],
                bcast: [(20, 21)],
                send: [(21, 22)],
                reduce: [(30, 41)],
            },
            1: {
                bcast: [(0, 21)],
                recv: [(21, 22)],
                "compute": [(22, 40)],
                reduce: [(40, 41)],
            },
        },
    )

    rows = {row["region"]: row for row in what_if(run, factor=2)["regions"]}

    # Both ranks wait for rank 0's 20 ms prepare, then rank 0 waits for
    # rank 1's 18 ms compute: each saving is half of its region.
    assert rows["prepare"]["saved"] == pytest.approx(0.010)
    assert rows["compute"]["saved"] == pytest.approx(0.009)


def test_bad_options(tmp_path):
    run = _steps(tmp_path / "run.h5")
    with pytest.raises(ValueError, match="factor"):
        what_if(run, factor=1)
    empty = _write(tmp_path / "empty.h5", {})
    with pytest.raises(ValueError, match="no region"):
        what_if(empty)


def test_cli_what_if(tmp_path, capsys):
    _steps(tmp_path / "run.h5")

    assert main(["what-if", str(tmp_path / "run.h5"), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["regions"][0]["region"] == "slow"

    assert main(["what-if", str(tmp_path / "run.h5"), "--factor", "inf"]) == 0
    assert "removed" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        main(["what-if", str(tmp_path / "run.h5"), "--regions", "nope"])
