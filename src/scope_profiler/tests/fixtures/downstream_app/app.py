"""A small application instrumented the way scope-profiler's main user is.

It follows GVEC's layout: decorated stages and regions at import time, the
fine-grained ones behind an opt-in tag, and a ``main(args)`` entry point whose
``--timings`` flag profiles the run in a session (``-t`` for the main regions,
``-tt`` for the fine-grained ones too). The same entry point is called from a
command line, a driver script, a notebook and a test suite, so it runs many
times in one process, under an outer profiling run, from threads and under MPI.

The tests load it as a fresh module each time (``load_app``), because their
reset between tests forgets every decorator registered so far.
"""

import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor

from scope_profiler import ProfileManager

FINE_GRAIN_TAG = "downstream_fine_grain"
ProfileManager.register_opt_in_tag(FINE_GRAIN_TAG)

MAIN_REGIONS = {"run_stage", "diag_stage_eval", "solve"}
FINE_GRAIN_REGIONS = {"bind", "eval_aux"}


@ProfileManager.profile("bind", tags=[FINE_GRAIN_TAG])
def bind(value):
    """Fine-grained: one call per point, off unless the tag is enabled."""
    return value


@ProfileManager.profile("solve")
def solve(points):
    """One solve per stage, with a fine-grained region per point."""
    total = 0
    for point in range(points):
        with ProfileManager.region("eval_aux", tags=[FINE_GRAIN_TAG]):
            total += bind(point)
    return total


@ProfileManager.profile("run_stage")
def run_stage(stage, points, fail_at=None):
    """One stage of the run; ``fail_at`` makes that stage raise."""
    with ProfileManager.region("diag_stage_eval"):
        if stage == fail_at:
            raise RuntimeError(f"stage {stage} failed")
    return solve(points)


def run(stages=2, points=3, fail_at=None, threads=0):
    """Run every stage, one after the other or on a pool of ``threads``."""
    if threads:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = [
                pool.submit(run_stage, stage, points, fail_at)
                for stage in range(stages)
            ]
            return sum(future.result() for future in futures)
    return sum(run_stage(stage, points, fail_at) for stage in range(stages))


parser = argparse.ArgumentParser(prog="downstream-app")
parser.add_argument("-t", "--timings", action="count", default=0)
parser.add_argument("--out", default="downstream_timings.h5")
parser.add_argument("--stages", type=int, default=2)
parser.add_argument("--points", type=int, default=3)
parser.add_argument("--fail-at", type=int, default=None)
parser.add_argument("--threads", type=int, default=0)
parser.add_argument("--join", action="store_true", help="session(reuse_active=True)")


def main(args=None):
    """Parse ``args`` and run, profiled in a session when ``--timings`` is given."""
    args = parser.parse_args(args)
    if args.timings:
        profiling = ProfileManager.session(
            file_path=args.out,
            enable_tags=[FINE_GRAIN_TAG] if args.timings >= 2 else None,
            track_threads=args.threads > 0,
            reuse_active=args.join,
            verbose=False,
            suppress_notes=True,
        )
    else:
        profiling = contextlib.nullcontext()
    with profiling:
        return run(args.stages, args.points, args.fail_at, args.threads)


if __name__ == "__main__":
    main()
