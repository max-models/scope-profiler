"""The downstream app (``fixtures/downstream_app/app.py``) on every rank of an MPI job.

Run from CI under a launcher, in a scratch directory::

    mpirun -n 2 python3 check_downstream_mpi.py

Every rank runs the app the way ``test_downstream_app.py`` does in one
process: repeated ``--timings`` runs, a ``-tt`` run, runs joining an outer
session, and a run whose stage fails on one rank only. The session's
finalize is collective, so the failing rank must still meet the others there
and the file must hold every rank. Lives outside pytest, which mpirun never
starts.
"""

import importlib.util
import sys
from pathlib import Path

from scope_profiler import ProfileManager, read_h5

APP_PATH = Path(__file__).parent / "fixtures" / "downstream_app" / "app.py"


def load_app():
    """Import the app as a module of its own."""
    spec = importlib.util.spec_from_file_location("downstream_app", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calls_per_rank(path, region, size):
    """The number of calls of ``region`` on each rank, read back on rank 0."""
    results = read_h5(path)
    assert results.num_ranks == size, (path, results.num_ranks, size)
    return [results[region][rank].num_calls for rank in range(size)]


def main() -> None:
    """Run every case and check the files on rank 0."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size > 1, "run this under mpirun with at least two ranks"
    app = load_app()

    app.main(["-t", "--out", "first.h5", "--stages", "1"])
    app.main(["--stages", "4"])
    app.main(["-tt", "--out", "second.h5", "--stages", "2", "--points", "3"])
    assert not ProfileManager.is_active()

    with ProfileManager.session(file_path="outer.h5", verbose=False):
        for _ in range(3):
            app.main(["-t", "--join", "--out", "inner.h5", "--stages", "1"])

    # Stage 1 fails on the last rank only; the others run all three stages.
    fail_at = ["--fail-at", "1"] if rank == size - 1 else []
    try:
        app.main(["-t", "--out", "failing.h5", "--stages", "3", *fail_at])
    except RuntimeError as error:
        assert rank == size - 1 and "stage 1 failed" in str(error)
    else:
        assert rank != size - 1
    assert not ProfileManager.is_active()

    comm.Barrier()
    if rank == 0:
        assert calls_per_rank("first.h5", "run_stage", size) == [1] * size
        assert calls_per_rank("second.h5", "bind", size) == [2 * 3] * size
        assert calls_per_rank("outer.h5", "run_stage", size) == [3] * size
        assert not Path("inner.h5").exists()
        assert calls_per_rank("failing.h5", "run_stage", size) == [3] * (size - 1) + [2]
        print(f"downstream app checked on {size} ranks")


if __name__ == "__main__":
    sys.exit(main())
