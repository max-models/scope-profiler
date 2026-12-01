"""The MCP wrappers of what-if, MPI waits and scaling models."""

import json

import numpy as np
import pytest

from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.mcp_server.tools import (
    ToolError,
    mpi_waits,
    scaling_model,
    what_if,
)
from scope_profiler.mpi_wrappers import format_mpi_region
from scope_profiler.profile_manager import RankPayload

MS = 1_000_000
ALLREDUCE = format_mpi_region("allreduce", bytes=8, communicator=0)


def _write(path, ranks, metadata=None):
    with ProfilingWriter(path, metadata or {"num_nodes": 1}) as writer:
        for rank, regions in ranks.items():
            writer.write_rank(
                rank,
                RankPayload(
                    regions={
                        name: (
                            np.array([int(a * MS) for a, _ in calls]),
                            np.array([int(b * MS) for _, b in calls]),
                        )
                        for name, calls in regions.items()
                    },
                    likwid={},
                    likwid_environment={},
                ),
            )
    return str(path)


@pytest.fixture
def mpi_file(tmp_path):
    ranks = {}
    for rank in range(3):
        name, duration = ("slow", 30) if rank == 2 else ("fast", 10)
        ranks[rank] = {
            name: [(31 * step, 31 * step + duration) for step in range(2)],
            ALLREDUCE: [(31 * step + duration, 31 * step + 31) for step in range(2)],
        }
    return _write(tmp_path / "mpi.h5", ranks)


def test_what_if_tool(mpi_file):
    result = what_if(mpi_file)
    assert result["regions"][0]["region"] == "slow"
    assert result["regions"][0]["saved"] == pytest.approx(0.03)

    removed = what_if(mpi_file, regions=["slow"], factor=0)
    assert removed["factor"] == 0
    json.dumps(removed, allow_nan=False)

    with pytest.raises(ToolError):
        what_if(mpi_file, regions=["missing"])
    with pytest.raises(ToolError):
        what_if(mpi_file + ".nope")


def test_mpi_waits_tool(mpi_file):
    analysis = mpi_waits(mpi_file, top_n=1)
    assert len(analysis["blame"]) == 1
    assert analysis["blame"][0]["late_rank"] == 2
    assert set(analysis["ranks"]) == {"0", "1", "2"}
    json.dumps(analysis, allow_nan=False)


def test_scaling_model_tool(tmp_path):
    paths = [
        _write(
            tmp_path / f"np{p}.h5",
            {rank: {"push": [(0, 8000 / p)]} for rank in range(p)},
        )
        for p in (1, 2, 4, 8)
    ]
    result = scaling_model(paths)
    assert result["regions"][0]["formula"] == "8 * p^(-1)"
    assert [item["size"] for item in result["regions"][0]["predictions"]] == [
        16,
        32,
        128,
    ]
    with pytest.raises(ToolError, match="three or more"):
        scaling_model(paths[:2])
