import io
import json

import numpy as np
import pytest

from scope_profiler import read_h5
from scope_profiler.__main__ import main
from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.mpi_waits import OUTSIDE, analyse_mpi_waits, print_mpi_waits
from scope_profiler.mpi_wrappers import format_mpi_region
from scope_profiler.profile_manager import RankPayload

MS = 1_000_000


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


ALLREDUCE = format_mpi_region("allreduce", bytes=8, communicator=0)


def _late_rank_run(path, offsets=None, metadata=None):
    """Four ranks, three steps; rank 3 pushes 30 ms, the others 10 ms."""
    offsets = offsets or {}
    ranks = {}
    for rank in range(4):
        shift = offsets.get(rank, 0)
        push, allreduce = [], []
        for step in range(3):
            start = step * 31
            duration = 30 if rank == 3 else 10
            push.append((start + shift, start + duration + shift))
            allreduce.append((start + duration + shift, start + 31 + shift))
        ranks[rank] = {"push": push, ALLREDUCE: allreduce}
    return _write(path, ranks, metadata)


def test_collective_waits_are_blamed_on_the_late_rank_and_region(tmp_path):
    analysis = analyse_mpi_waits(_late_rank_run(tmp_path / "run.h5"))

    allreduce = analysis["operations"]["allreduce"]
    assert allreduce["calls"] == 12
    assert allreduce["wait"] == pytest.approx(0.18)
    assert allreduce["transfer"] == pytest.approx(0.012)
    assert analysis["blame"] == [
        {"late_rank": 3, "region": "push", "wait": pytest.approx(0.18), "instances": 9},
    ]
    assert analysis["ranks"][3] == {"waited": 0.0, "caused": pytest.approx(0.18)}
    assert analysis["ranks"][0]["waited"] == pytest.approx(0.06)
    assert analysis["aligned"] is False

    stream = io.StringIO()
    print_mpi_waits(analysis, stream)
    printed = stream.getvalue()
    assert "Who the others waited for" in printed
    assert "93.8% of the MPI time" in printed


def test_clock_offsets_of_other_nodes_are_aligned_on_collective_exits(tmp_path):
    # Rank 2's clock runs 500 ms ahead: on raw clocks it would look late.
    run = _late_rank_run(
        tmp_path / "run.h5",
        offsets={2: 500},
        metadata={"num_nodes": 2},
    )

    analysis = analyse_mpi_waits(run)

    assert analysis["aligned"] is True
    assert analysis["offsets"][2] == pytest.approx(0.5)
    assert [entry["late_rank"] for entry in analysis["blame"]] == [3]
    assert analysis["operations"]["allreduce"]["wait"] == pytest.approx(0.18)

    raw = analyse_mpi_waits(run, align="none")
    assert raw["blame"][0]["late_rank"] == 2


def test_late_sender_and_rooted_collectives(tmp_path):
    send = format_mpi_region("send", bytes=8, peer=1, tag=7, communicator=0)
    recv = format_mpi_region("recv", bytes=8, peer=0, tag=7, communicator=0)
    any_source = format_mpi_region("recv", bytes=8, peer=-1, tag=7, communicator=0)
    bcast_root = format_mpi_region("bcast", bytes=100, root=0, communicator=0)
    bcast_leaf = format_mpi_region("bcast", bytes=0, root=0, communicator=0)
    reduce = format_mpi_region("reduce", bytes=8, root=1, communicator=0)
    run = _write(
        tmp_path / "run.h5",
        {
            0: {
                "assemble": [(0, 20)],
                send: [(20, 21)],
                bcast_root: [(30, 31)],
                reduce: [(40, 41)],
            },
            1: {
                recv: [(5, 21)],
                any_source: [(22, 23)],
                bcast_leaf: [(25, 31)],
                "solve": [(31, 50)],
                reduce: [(35, 52)],
            },
        },
    )

    analysis = analyse_mpi_waits(run)

    operations = analysis["operations"]
    # The receiver waited from 5 ms until the sender entered at 20 ms.
    assert operations["recv"]["wait"] == pytest.approx(0.015)
    # bcast: rank 1 waited for the root from 25 to 30 ms.
    assert operations["bcast"]["wait"] == pytest.approx(0.005)
    # reduce: the root (rank 1) waited from 35 ms until rank 0 arrived at 40.
    assert operations["reduce"]["wait"] == pytest.approx(0.005)
    blame = {
        (entry["late_rank"], entry["region"]): entry for entry in analysis["blame"]
    }
    assert blame[(0, "assemble")]["wait"] == pytest.approx(0.015)
    # Between the send and the bcast rank 0 was in no region.
    assert blame[(0, OUTSIDE)]["wait"] == pytest.approx(0.01)
    assert analysis["unmatched_receives"] == 1
    assert any("any source" in note for note in analysis["notes"])


def test_irecv_wait_is_matched_with_its_send(tmp_path):
    isend = format_mpi_region("isend", bytes=8, peer=1, tag=3, communicator=0)
    wait = format_mpi_region(
        "wait",
        bytes=8,
        peer=0,
        tag=3,
        communicator=0,
        request="irecv",
    )
    run = _write(
        tmp_path / "run.h5",
        {0: {"work": [(0, 10)], isend: [(10, 11)]}, 1: {wait: [(2, 12)]}},
    )

    analysis = analyse_mpi_waits(run)

    assert analysis["operations"]["wait(irecv)"]["wait"] == pytest.approx(0.008)
    assert analysis["blame"][0]["region"] == "work"


def test_no_mpi_and_bad_options(tmp_path):
    run = _write(tmp_path / "plain.h5", {0: {"work": [(0, 1)]}})
    analysis = analyse_mpi_waits(run)
    assert analysis["total"]["mpi"] == 0
    stream = io.StringIO()
    print_mpi_waits(analysis, stream)
    assert "No MPI regions" in stream.getvalue()
    with pytest.raises(ValueError, match="align"):
        analyse_mpi_waits(run, align="ntp")

    no_aligning = _write(
        tmp_path / "bcast.h5",
        {
            0: {format_mpi_region("bcast", root=0, communicator=0): [(0, 1)]},
            1: {format_mpi_region("bcast", root=0, communicator=0): [(0, 1)]},
        },
        metadata={"num_nodes": 2},
    )
    analysis = analyse_mpi_waits(no_aligning)
    assert analysis["aligned"] is False
    assert any("align the clocks" in note for note in analysis["notes"])


def test_cli_waits(tmp_path, capsys):
    _late_rank_run(tmp_path / "run.h5")

    assert main(["waits", str(tmp_path / "run.h5"), "--json"]) == 0
    analysis = json.loads(capsys.readouterr().out)
    assert analysis["blame"][0]["region"] == "push"

    assert main(["waits", str(tmp_path / "run.h5"), "--top", "1"]) == 0
    assert "made others wait" in capsys.readouterr().out
