"""What if a region were faster? Replay the recorded run with that region sped up.

The largest region is not always the best one to optimise: when the other
ranks wait for one slow rank, speeding up a region that only the fast ranks
spend time in saves nothing, and speeding up the slow rank's part can save more
than its share of the total suggests. This module answers the question from
one recorded run, without running it again (the idea of causal profiling, as
in Coz, done offline on the recorded timeline).

Every rank's timeline is cut at its MPI calls into compute segments and MPI
calls (matched across ranks as in :mod:`scope_profiler.mpi_waits`). The replay
makes the chosen region ``factor`` times faster - each compute segment shrinks
by the time it spent in that region times ``1 - 1/factor`` - and then plays the
ranks forward:

- a compute segment takes its new length,
- an MPI call keeps its measured transfer time (its time minus its waiting),
  but starts only once the rank is ready and ends only once its partners allow
  it: an allreduce or barrier when the last rank has arrived, a bcast when the
  root has, a reduce's root when every contribution has, a receive when the
  sender has entered its send,
- an MPI call that could not be matched keeps its measured length.

The run's predicted time is that of its slowest rank. The replay at factor 1
reproduces the recorded run up to the matching, and every prediction is
compared with it, so what is reported is the saving the speed-up would bring.
Next to it: the naive estimate, the region's time on its busiest rank times
``1 - 1/factor``, which is what "optimise the biggest region" assumes.

Assumptions: the region's work scales with the factor and nothing else
changes (no new contention, the same messages); point-to-point dependencies
other than the matched receives are ignored; with a single rank the answer is
simply the region's saved time.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from scope_profiler.mpi_waits import match_mpi_calls

#: Region excluded from the candidates: speeding up the whole run says nothing.
SESSION_REGION = "scope_profiler.session"


def _union(intervals: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Merge intervals; returns their starts and ends as arrays."""
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    if not merged:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    array = np.asarray(merged, dtype=np.int64)
    return array[:, 0], array[:, 1]


def _overlap(starts: np.ndarray, ends: np.ndarray, left: int, right: int) -> int:
    """Nanoseconds of ``[left, right)`` covered by disjoint sorted intervals."""
    if right <= left or not len(starts):
        return 0
    first = int(np.searchsorted(ends, left, side="right"))
    last = int(np.searchsorted(starts, right, side="left"))
    if last <= first:
        return 0
    covered = np.minimum(ends[first:last], right) - np.maximum(starts[first:last], left)
    return int(np.clip(covered, 0, None).sum())


class _Timeline:
    """The recorded run cut into compute segments and matched MPI calls."""

    def __init__(self, results, align: str):
        matched = match_mpi_calls(results, align)
        self.matched = matched
        self.calls = matched.calls
        offsets = matched.offsets
        self.bounds: dict[int, list[int]] = {}
        for region in results.get_regions():
            for rank, data in region.regions.items():
                if not len(data.start_times_ns):
                    continue
                offset = offsets.get(rank, 0)
                low = int(np.min(data.start_times_ns)) - offset
                high = int(np.max(data.end_times_ns)) - offset
                bounds = self.bounds.setdefault(rank, [low, high])
                bounds[0] = min(bounds[0], low)
                bounds[1] = max(bounds[1], high)
        self.ranks = sorted(self.bounds)
        self.calls = {rank: self.calls.get(rank, []) for rank in self.ranks}
        # Compute segments: before each MPI call, and the tail after the last.
        self.segments: dict[int, list[tuple[int, int]]] = {}
        for rank in self.ranks:
            previous = self.bounds[rank][0]
            segments = []
            for call in self.calls[rank]:
                segments.append((previous, max(previous, call.start)))
                previous = max(previous, call.end)
            segments.append((previous, max(previous, self.bounds[rank][1])))
            self.segments[rank] = segments
        self.instance_of = {}
        for instance in matched.instances:
            for call in instance.calls:
                self.instance_of[id(call)] = instance
        self.results = results

    def region_time(self, name: str) -> dict[int, list[int]]:
        """Per rank, the nanoseconds of each compute segment spent in ``name``."""
        region = self.results.get_region(name)
        offsets = self.matched.offsets
        shares = {}
        for rank in self.ranks:
            data = region.regions.get(rank)
            if data is None or not len(data.start_times_ns):
                shares[rank] = [0] * len(self.segments[rank])
                continue
            offset = offsets.get(rank, 0)
            starts, ends = _union(
                [
                    (int(start) - offset, int(end) - offset)
                    for start, end in zip(data.start_times_ns, data.end_times_ns)
                ],
            )
            shares[rank] = [
                _overlap(starts, ends, left, right)
                for left, right in self.segments[rank]
            ]
        return shares

    def replay(self, saved: dict[int, list[float]] | None = None) -> float:
        """Play the run forward with ``saved`` ns cut from each segment; seconds."""
        saved = saved or {}
        clock = {rank: float(self.bounds[rank][0]) for rank in self.ranks}
        position = dict.fromkeys(self.ranks, 0)
        arrival: dict[int, dict[int, float]] = defaultdict(dict)
        finished: dict[int, float] = {}

        def segment_length(rank, index):
            left, right = self.segments[rank][index]
            cut = saved.get(rank, ())
            return max(0.0, (right - left) - (cut[index] if index < len(cut) else 0.0))

        def ready(rank):
            """The time ``rank`` reaches its next MPI call."""
            return clock[rank] + segment_length(rank, position[rank])

        def try_call(rank) -> bool:
            call = self.calls[rank][position[rank]]
            start = ready(rank)
            transfer = (call.end - call.start) - call.wait
            instance = self.instance_of.get(id(call))
            if instance is None:
                end = start + (call.end - call.start)
            else:
                arrived = arrival[id(instance)]
                arrived[rank] = start
                kind = instance.kind
                if kind == "all":
                    needed = [other.rank for other in instance.calls]
                elif kind == "root-to-all":
                    needed = [] if rank == instance.root else [instance.root]
                elif kind == "all-to-root":
                    needed = (
                        [other.rank for other in instance.calls]
                        if rank == instance.root
                        else []
                    )
                else:  # p2p: the receive waits for its sender
                    needed = (
                        [] if call is instance.calls[1] else [instance.calls[1].rank]
                    )
                if any(other not in arrived for other in needed):
                    return False
                end = max([start, *(arrived[other] for other in needed)]) + transfer
            clock[rank] = end
            position[rank] += 1
            return True

        pending = set(self.ranks)
        while pending:
            progress = False
            for rank in sorted(pending):
                while position[rank] < len(self.calls[rank]):
                    if not try_call(rank):
                        break
                    progress = True
                if position[rank] == len(self.calls[rank]):
                    finished[rank] = clock[rank] + segment_length(rank, position[rank])
                    pending.discard(rank)
                    progress = True
            if not progress:
                # A dependency the recorded order cannot satisfy (unequal call
                # counts): let the first blocked call go with its measured wait.
                rank = min(pending)
                call = self.calls[rank][position[rank]]
                clock[rank] = ready(rank) + (call.end - call.start)
                position[rank] += 1
        start = min(self.bounds[rank][0] for rank in self.ranks)
        return (max(finished.values()) - start) / 1e9


def what_if(
    results,
    regions=None,
    factor: float = 2.0,
    top: int | None = 10,
    align: str = "auto",
    include_mpi_transfer: bool = True,
) -> dict:
    """Predict how much faster the run gets when one region is made faster.

    Parameters
    ----------
    results : ProfilingResults
        A run loaded with its per-call data (:func:`~scope_profiler.read_h5`).
    regions : list of str, optional
        The regions to try (default: the ``top`` regions by time on their
        busiest rank, MPI regions and the session root excluded).
    factor : float, optional
        How many times faster each region is made (default 2); ``math.inf``
        removes it altogether.
    top : int or None, optional
        How many regions to try when ``regions`` is not given (default 10).
    align : str, optional
        Clock alignment across nodes, as for
        :func:`~scope_profiler.mpi_waits.analyse_mpi_waits`.
    include_mpi_transfer : bool, optional
        Also try making every MPI transfer ``factor`` times faster (a faster
        network), as the row ``(MPI transfer)``. Default True when the run has
        MPI calls.

    Returns
    -------
    dict
        ``baseline`` (the replayed run time in seconds), ``factor``, and
        ``regions``: per region, ``saved`` (predicted seconds saved),
        ``saved_pct`` (of the baseline), ``naive`` (the region's time on its
        busiest rank times ``1 - 1/factor``) and ``busiest_rank_time``, best
        saving first.
    """
    if not factor > 1:
        raise ValueError(f"factor must be above 1, got {factor}")
    timeline = _Timeline(results, align)
    if not timeline.ranks:
        raise ValueError("the run recorded no region")
    keep = 0.0 if math.isinf(factor) else 1.0 / factor
    if regions is None:
        candidates = [
            region
            for region in results.get_regions()
            if not region.name.startswith("mpi:") and region.name != SESSION_REGION
        ]
        candidates.sort(
            key=lambda region: -max(region.total_durations().values(), default=0.0),
        )
        regions = [region.name for region in candidates[: top or None]]

    baseline = timeline.replay()
    rows = []
    for name in regions:
        shares = timeline.region_time(name)
        saved = {
            rank: [value * (1 - keep) for value in values]
            for rank, values in shares.items()
        }
        predicted = timeline.replay(saved)
        busiest = max(sum(values) for values in shares.values()) / 1e9
        rows.append(
            {
                "region": name,
                "saved": baseline - predicted,
                "saved_pct": 100 * (baseline - predicted) / baseline if baseline else 0,
                "naive": busiest * (1 - keep),
                "busiest_rank_time": busiest,
            },
        )
    has_mpi = any(timeline.calls[rank] for rank in timeline.ranks)
    if include_mpi_transfer and has_mpi:
        original = {}
        for rank in timeline.ranks:
            for call in timeline.calls[rank]:
                original[id(call)] = (call.end, call.wait)
                transfer = (call.end - call.start) - call.wait
                call.end = call.start + call.wait + transfer * keep
        predicted = timeline.replay()
        for rank in timeline.ranks:
            for call in timeline.calls[rank]:
                call.end, call.wait = original[id(call)]
        transfer_total = max(
            sum((call.end - call.start) - call.wait for call in timeline.calls[rank])
            for rank in timeline.ranks
        )
        rows.append(
            {
                "region": "(MPI transfer)",
                "saved": baseline - predicted,
                "saved_pct": 100 * (baseline - predicted) / baseline if baseline else 0,
                "naive": transfer_total / 1e9 * (1 - keep),
                "busiest_rank_time": transfer_total / 1e9,
            },
        )
    rows.sort(key=lambda row: -row["saved"])
    return {
        "baseline": baseline,
        "factor": factor,
        "aligned": timeline.matched.aligned,
        "regions": rows,
        "notes": timeline.matched.notes,
    }


def print_what_if(result: dict, stream=None) -> None:
    """Print the predictions as a table, best saving first."""
    import sys

    from scope_profiler.summary import _print_table

    stream = sys.stdout if stream is None else stream
    factor = result["factor"]
    label = "removed" if math.isinf(factor) else f"{factor:g}x faster"
    _print_table(
        [
            [
                row["region"],
                f"{row['saved']:.6g}",
                f"{row['saved_pct']:.1f}%",
                f"{row['naive']:.6g}",
            ]
            for row in result["regions"]
        ],
        ["region", "run saves [s]", "of the run", "naive estimate [s]"],
        stream,
        title=f"What if a region were {label} (replayed run: {result['baseline']:.6g} s)",
    )
    print(
        "\n  run saves: the replayed run with the region sped up, against the "
        "replay as recorded; naive estimate: the region's time on its busiest "
        "rank times the saved share. Saving less than the naive estimate means "
        "other ranks set the pace; more, that the region delays a rank the "
        "others wait for.",
        file=stream,
    )
    for note in result["notes"]:
        print(f"  Note: {note}.", file=stream)


def build_parser():
    """The ``scope-profiler what-if`` argument parser."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="scope-profiler what-if",
        description=(
            "Predict how much faster the run gets when a region is made faster, "
            "by replaying the recorded ranks and their MPI dependencies with that "
            "region sped up."
        ),
    )
    parser.add_argument("file", help="A profile with per-call data")
    parser.add_argument(
        "--regions",
        nargs="+",
        default=None,
        metavar="NAME",
        help="regions to try (default: the --top regions by time on their "
        "busiest rank)",
    )
    parser.add_argument(
        "--factor",
        type=float,
        default=2.0,
        help="how many times faster (default 2; inf removes the region)",
    )
    parser.add_argument("--top", type=int, default=10, metavar="N")
    parser.add_argument(
        "--align",
        choices=("auto", "none", "collectives"),
        default="auto",
        help="clock alignment across nodes, as for `scope-profiler waits`",
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    return parser


def main(argv=None) -> int:
    """Run ``scope-profiler what-if``."""
    import json

    from scope_profiler.profile_io import read_profile

    parser = build_parser()
    args = parser.parse_args(argv)
    results = read_profile(args.file)
    try:
        result = what_if(
            results,
            regions=args.regions,
            factor=args.factor,
            top=args.top,
            align=args.align,
        )
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print_what_if(result)
    return 0
