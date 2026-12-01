"""Who made whom wait: split MPI time into waiting and transfer, and blame the late rank.

The imbalance charts show that ranks wait in MPI; this module says why. It
reads the MPI regions the mpi4py wrappers (``profile_mpi_comm``) and the C++
wrappers record, matches each operation across the ranks taking part, and
splits every rank's time in it into

- **waiting**: the part spent before the last partner arrived, which no
  faster network would have saved, and
- **transfer**: the rest.

The waiting is then charged to the rank that arrived last, and to the region
that rank was in (the innermost one) while the others waited. That turns
"ranks spend 30 % of the run in allreduce" into "rank 3 arrives late from
``push`` and costs the others 2.1 s".

Matching:

- **Collectives**: the k-th call of an operation on a communicator (and root)
  on one rank is matched with the k-th on every other rank that calls it.
  Barrier, allreduce, allgather and alltoall wait for the last rank to arrive;
  in bcast and scatter the others wait for the root; in reduce and gather the
  root waits for the last rank.
- **Point to point**: a blocking ``recv``, or the ``wait`` of an ``irecv``, from
  a known source with a known tag, is matched with the send of that source to
  this rank with that tag, in order (MPI's non-overtaking rule). The receiver
  waits until the sender enters its send ("late sender"). Receives from any
  source or with any tag are left unmatched.

Clocks: on one node every rank reads the same monotonic clock, and the
timestamps are used as they are. Across nodes the clocks differ by an unknown
offset, which is estimated per rank from the exits of barriers and allreduces
(which all ranks leave together, up to the latency of the last message): the
median difference to the lowest rank's exits. Without such collectives a
multi-node run is analysed on raw clocks, and the result says so.
"""

from __future__ import annotations

import bisect
import itertools
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from scope_profiler.mpi_wrappers import parse_mpi_region

#: Collectives every rank leaves only once the last one has arrived.
ALL_TO_ALL = frozenset(
    {
        "barrier",
        "allreduce",
        "allgather",
        "allgatherv",
        "alltoall",
        "alltoallv",
        "reduce_scatter",
    },
)
#: Collectives in which the others wait for the root's data.
ROOT_TO_ALL = frozenset({"bcast", "scatter", "scatterv"})
#: Collectives in which the root waits for the last contribution.
ALL_TO_ROOT = frozenset({"reduce", "gather", "gatherv"})
#: Collectives whose exits are used to align the clocks of different nodes.
ALIGNING = frozenset({"barrier", "allreduce"})
_SENDS = frozenset({"send", "isend", "ssend", "issend"})
_RECEIVES = frozenset({"recv", "irecv"})
#: Label of the time a late rank spent outside every non-MPI region.
OUTSIDE = "(outside regions)"


@dataclass
class Call:
    """One MPI call on one rank, in nanoseconds on the rank's corrected clock."""

    rank: int
    operation: str
    start: int
    end: int
    peer: int = -1
    root: int = -1
    tag: int = -1
    communicator: int = -1
    request: str | None = None
    wait: int = 0
    late_rank: int | None = None
    blame: dict = field(default_factory=dict)


@dataclass
class Instance:
    """The calls of all ranks that make up one execution of an operation."""

    operation: str
    communicator: int
    calls: list
    kind: str  # "all", "root-to-all", "all-to-root" or "p2p"
    root: int = -1


def _mpi_calls(results) -> dict[int, list[Call]]:
    """Every MPI call of every rank, by rank, in start order (raw clocks)."""
    calls: dict[int, list[Call]] = defaultdict(list)
    for region in results.get_regions():
        meta = parse_mpi_region(region.name)
        if meta is None:
            continue
        operation = meta.operation.lower()
        for rank, data in region.regions.items():
            for start, end in zip(data.start_times_ns, data.end_times_ns):
                calls[rank].append(
                    Call(
                        rank=rank,
                        operation=operation,
                        start=int(start),
                        end=int(end),
                        peer=meta.peer,
                        root=meta.root,
                        tag=meta.tag,
                        communicator=meta.communicator,
                        request=None if meta.request is None else meta.request.lower(),
                    ),
                )
    for rank_calls in calls.values():
        rank_calls.sort(key=lambda call: call.start)
    return dict(calls)


def _collective_instances(calls: dict[int, list[Call]]) -> list[Instance]:
    """Match the k-th call of each collective across the ranks that make it."""
    streams: dict[tuple, dict[int, list[Call]]] = defaultdict(dict)
    for rank, rank_calls in calls.items():
        for call in rank_calls:
            if call.operation in ALL_TO_ALL:
                key = (call.operation, call.communicator, -1)
            elif call.operation in ROOT_TO_ALL | ALL_TO_ROOT:
                key = (call.operation, call.communicator, call.root)
            else:
                continue
            streams[key].setdefault(rank, []).append(call)
    instances = []
    for (operation, communicator, root), by_rank in streams.items():
        count = min(len(rank_calls) for rank_calls in by_rank.values())
        if operation in ALL_TO_ALL:
            kind = "all"
        elif operation in ROOT_TO_ALL:
            kind = "root-to-all"
        else:
            kind = "all-to-root"
        for index in range(count):
            instances.append(
                Instance(
                    operation=operation,
                    communicator=communicator,
                    calls=[by_rank[rank][index] for rank in sorted(by_rank)],
                    kind=kind,
                    root=root,
                ),
            )
    return instances


def _p2p_instances(calls: dict[int, list[Call]]) -> tuple[list[Instance], int]:
    """Match blocking receives (and waits of irecvs) with their sends.

    Returns the matched ``(receive, send)`` pairs and the number of receives
    that could not be matched (any source, any tag, or no matching send).
    """
    sends: dict[tuple, list[Call]] = defaultdict(list)
    receives: dict[tuple, list[Call]] = defaultdict(list)
    for rank, rank_calls in calls.items():
        for call in rank_calls:
            if call.operation in _SENDS:
                sends[(rank, call.peer, call.tag, call.communicator)].append(call)
            elif call.operation == "recv" or (
                call.operation == "wait" and call.request == "irecv"
            ):
                receives[(call.peer, rank, call.tag, call.communicator)].append(call)
    instances = []
    unmatched = 0
    for key, receive_calls in receives.items():
        source, _, tag, _ = key
        if source < 0 or tag < 0:
            unmatched += len(receive_calls)
            continue
        send_calls = sends.get(key, [])
        for receive, send in zip(receive_calls, send_calls):
            instances.append(
                Instance(
                    operation=receive.operation,
                    communicator=receive.communicator,
                    calls=[receive, send],
                    kind="p2p",
                ),
            )
        unmatched += max(0, len(receive_calls) - len(send_calls))
    return instances, unmatched


def _clock_offsets(instances: list[Instance], ranks) -> dict[int, int]:
    """Per-rank offsets (ns) that line up the exits of barriers and allreduces."""
    reference = min(ranks)
    differences: dict[int, list[int]] = defaultdict(list)
    for instance in instances:
        if instance.operation not in ALIGNING:
            continue
        ends = {call.rank: call.end for call in instance.calls}
        if reference not in ends:
            continue
        for rank, end in ends.items():
            differences[rank].append(end - ends[reference])
    return {
        rank: int(np.median(differences[rank])) if differences.get(rank) else 0
        for rank in ranks
    }


def _innermost_timeline(results, rank: int, offset: int):
    """Disjoint ``(starts, ends, names)`` of the innermost non-MPI region of a rank."""
    events = []
    for region in results.get_regions():
        if region.name.startswith("mpi:") or rank not in region.regions:
            continue
        data = region.regions[rank]
        for start, end in zip(data.start_times_ns, data.end_times_ns):
            events.append((int(start) - offset, int(end) - offset, region.name))
    # Sweep: at each boundary the region entered last (the innermost of the
    # nested calls still open) owns the time until the next boundary.
    boundaries = sorted({value for start, end, _ in events for value in (start, end)})
    if not boundaries:
        return [], [], []
    opening = defaultdict(list)
    closing = defaultdict(list)
    for index, (start, end, _) in enumerate(events):
        opening[start].append(index)
        closing[end].append(index)
    open_calls: list[int] = []
    starts, ends, names = [], [], []
    for left, right in itertools.pairwise(boundaries):
        for index in closing.get(left, ()):
            if index in open_calls:
                open_calls.remove(index)
        # Of calls entered together, the longest is the outer one.
        open_calls.extend(sorted(opening.get(left, ()), key=lambda i: -events[i][1]))
        if open_calls:
            name = events[open_calls[-1]][2]
            if names and names[-1] == name and ends[-1] == left:
                ends[-1] = right
            else:
                starts.append(left)
                ends.append(right)
                names.append(name)
    return starts, ends, names


def _blame(timeline, start: int, end: int) -> dict[str, int]:
    """Nanoseconds of ``[start, end)`` the rank spent in each innermost region."""
    starts, ends, names = timeline
    shares: dict[str, int] = defaultdict(int)
    covered = 0
    index = max(0, bisect.bisect_right(starts, start) - 1)
    while index < len(starts) and starts[index] < end:
        overlap = min(end, ends[index]) - max(start, starts[index])
        if overlap > 0:
            shares[names[index]] += overlap
            covered += overlap
        index += 1
    if end - start > covered:
        shares[OUTSIDE] += end - start - covered
    return dict(shares)


def _waits(instance: Instance) -> list[tuple[Call, int, int]]:
    """``(waiting call, late rank, wait end)`` for every call that waited."""
    calls = instance.calls
    if instance.kind == "p2p":
        receive, send = calls
        return [(receive, send.rank, min(send.start, receive.end))]
    if instance.kind == "root-to-all":
        root = next((call for call in calls if call.rank == instance.root), None)
        if root is None:
            return []
        return [
            (call, root.rank, min(root.start, call.end))
            for call in calls
            if call is not root
        ]
    last = max(calls, key=lambda call: call.start)
    if instance.kind == "all-to-root":
        root = next((call for call in calls if call.rank == instance.root), None)
        if root is None or root is last:
            return []
        return [(root, last.rank, min(last.start, root.end))]
    return [
        (call, last.rank, min(last.start, call.end))
        for call in calls
        if call is not last
    ]


@dataclass
class MatchedCalls:
    """The MPI calls of a run, matched across ranks, with their measured waits."""

    calls: dict
    instances: list
    offsets: dict
    aligned: bool
    unmatched: int
    notes: list
    """Rank -> its :class:`Call` objects in start order, on corrected clocks."""
    """Every matched :class:`Instance` (collectives, then point to point)."""
    """Rank -> the clock offset subtracted from its timestamps, in ns."""


def match_mpi_calls(results, align: str = "auto") -> MatchedCalls:
    """Match a run's MPI calls across ranks and measure each call's waiting.

    Sets :attr:`Call.wait` (nanoseconds spent waiting for a late partner) and
    :attr:`Call.late_rank` on every call that waited; see the module
    docstring for the matching and :func:`analyse_mpi_waits` for ``align``.
    """
    if align not in {"auto", "none", "collectives"}:
        raise ValueError(f"align must be auto, none or collectives, got {align!r}")
    calls = _mpi_calls(results)
    notes = []
    ranks = sorted(calls)
    instances = _collective_instances(calls)
    aligned = align == "collectives" or (
        align == "auto" and (results.num_nodes or 1) > 1
    )
    offsets = {rank: 0 for rank in ranks}
    if aligned and ranks:
        offsets = _clock_offsets(instances, ranks)
        if not any(instance.operation in ALIGNING for instance in instances):
            aligned = False
            notes.append(
                "no barrier or allreduce to align the clocks of different nodes "
                "on: the waits use the clocks as recorded",
            )
        for rank_calls in calls.values():
            for call in rank_calls:
                call.start -= offsets[call.rank]
                call.end -= offsets[call.rank]
    p2p, unmatched = _p2p_instances(calls)
    instances.extend(p2p)
    for instance in instances:
        for call, late_rank, wait_end in _waits(instance):
            wait = min(max(0, wait_end - call.start), call.end - call.start)
            if wait > 0:
                call.wait += wait
                call.late_rank = late_rank
    return MatchedCalls(calls, instances, offsets, aligned, unmatched, notes)


def analyse_mpi_waits(results, align: str = "auto") -> dict:
    """Split the MPI time of a run into waiting and transfer, and blame the waits.

    Parameters
    ----------
    results : ProfilingResults
        A run with MPI regions (``profile_mpi_comm`` or the C++ wrappers),
        loaded with its per-call data (:func:`~scope_profiler.read_h5`).
    align : {"auto", "none", "collectives"}, optional
        Clock alignment: ``"none"`` uses the timestamps as recorded (right on
        one node), ``"collectives"`` aligns every rank on the exits of
        barriers and allreduces, ``"auto"`` (default) aligns when the run
        recorded more than one node.

    Returns
    -------
    dict
        ``operations`` (per operation: ``calls``, ``seconds``, ``wait``,
        ``transfer``), ``blame`` (per late rank and region: the ``wait`` it
        caused the others and the number of ``instances``), ``ranks`` (per
        rank: ``waited`` and ``caused``), ``total`` (``mpi``, ``wait``,
        ``transfer``), ``unmatched_receives``, ``aligned`` and ``notes``.
        Times are in seconds.
    """
    matched = match_mpi_calls(results, align)
    calls, instances, offsets = matched.calls, matched.instances, matched.offsets
    ranks = sorted(calls)
    aligned, unmatched, notes = matched.aligned, matched.unmatched, matched.notes

    timelines: dict[int, tuple] = {}
    blame: dict[tuple[int, str], list] = defaultdict(lambda: [0, 0])
    for instance in instances:
        for call in instance.calls:
            if not call.wait:
                continue
            late_rank = call.late_rank
            wait = call.wait
            if late_rank not in timelines:
                timelines[late_rank] = _innermost_timeline(
                    results,
                    late_rank,
                    offsets.get(late_rank, 0),
                )
            shares = _blame(timelines[late_rank], call.start, call.start + wait)
            for name, nanoseconds in shares.items():
                entry = blame[(late_rank, name)]
                entry[0] += nanoseconds
                entry[1] += 1

    operations: dict[str, dict] = {}
    per_rank: dict[int, dict] = {rank: {"waited": 0.0, "caused": 0.0} for rank in ranks}
    total = {"mpi": 0.0, "wait": 0.0, "transfer": 0.0}
    for rank_calls in calls.values():
        for call in rank_calls:
            seconds = (call.end - call.start) / 1e9
            wait = min(call.wait, call.end - call.start) / 1e9
            name = call.operation if call.request is None else f"wait({call.request})"
            entry = operations.setdefault(
                name,
                {"calls": 0, "seconds": 0.0, "wait": 0.0, "transfer": 0.0},
            )
            entry["calls"] += 1
            entry["seconds"] += seconds
            entry["wait"] += wait
            entry["transfer"] += seconds - wait
            per_rank[call.rank]["waited"] += wait
            if call.late_rank is not None:
                per_rank[call.late_rank]["caused"] += wait
            total["mpi"] += seconds
            total["wait"] += wait
            total["transfer"] += seconds - wait
    if unmatched:
        notes.append(
            f"{unmatched} receive(s) from any source or with any tag, or without a "
            "matching send, are counted as transfer",
        )
    return {
        "operations": dict(
            sorted(operations.items(), key=lambda item: -item[1]["seconds"]),
        ),
        "blame": [
            {
                "late_rank": rank,
                "region": name,
                "wait": nanoseconds / 1e9,
                "instances": count,
            }
            for (rank, name), (nanoseconds, count) in sorted(
                blame.items(),
                key=lambda item: -item[1][0],
            )
        ],
        "ranks": per_rank,
        "total": total,
        "unmatched_receives": unmatched,
        "aligned": aligned,
        "offsets": {rank: offset / 1e9 for rank, offset in offsets.items()},
        "notes": notes,
    }


def print_mpi_waits(analysis: dict, stream=None, top: int = 10) -> None:
    """Print the analysis as three tables: operations, blame and ranks."""
    import sys

    from scope_profiler.summary import _print_table

    stream = sys.stdout if stream is None else stream
    total = analysis["total"]
    if not total["mpi"]:
        print("No MPI regions in this run.", file=stream)
        return

    def share(part, whole):
        return f"{100 * part / whole:.1f}%" if whole else "-"

    _print_table(
        [
            [
                name,
                str(entry["calls"]),
                f"{entry['seconds']:.6g}",
                f"{entry['wait']:.6g}",
                share(entry["wait"], entry["seconds"]),
                f"{entry['transfer']:.6g}",
            ]
            for name, entry in analysis["operations"].items()
        ],
        ["operation", "calls", "time [s]", "waiting [s]", "waiting", "transfer [s]"],
        stream,
        title="MPI time, summed over ranks",
    )
    print(file=stream)
    blame = analysis["blame"][:top]
    if blame:
        _print_table(
            [
                [
                    str(entry["late_rank"]),
                    entry["region"],
                    f"{entry['wait']:.6g}",
                    share(entry["wait"], total["wait"]),
                    str(entry["instances"]),
                ]
                for entry in blame
            ],
            ["late rank", "in region", "caused waiting [s]", "of all waiting", "waits"],
            stream,
            title="Who the others waited for",
        )
        print(file=stream)
    _print_table(
        [
            [str(rank), f"{entry['waited']:.6g}", f"{entry['caused']:.6g}"]
            for rank, entry in sorted(
                analysis["ranks"].items(),
                key=lambda item: -item[1]["caused"],
            )[:top]
        ],
        ["rank", "waited [s]", "made others wait [s]"],
        stream,
        title="Ranks",
    )
    print(
        f"\n  {share(total['wait'], total['mpi'])} of the MPI time "
        f"({total['wait']:.6g} of {total['mpi']:.6g} s) is waiting for a late "
        "partner; the rest is transfer.",
        file=stream,
    )
    if analysis["aligned"]:
        print(
            "  Clocks aligned on the exits of barriers and allreduces.",
            file=stream,
        )
    for note in analysis["notes"]:
        print(f"  Note: {note}.", file=stream)


def build_parser():
    """The ``scope-profiler waits`` argument parser."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="scope-profiler waits",
        description=(
            "Split each rank's MPI time into waiting for a late partner and "
            "transfer, and name the rank that arrived late and the region it "
            "was in. Needs MPI regions (profile_mpi_comm or the C++ wrappers)."
        ),
    )
    parser.add_argument("file", help="A profile with per-call data")
    parser.add_argument(
        "--align",
        choices=("auto", "none", "collectives"),
        default="auto",
        help="clock alignment across nodes (default auto: align on the exits of "
        "barriers and allreduces when the run used more than one node)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        metavar="N",
        help="rows of the blame and rank tables (default 10)",
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    return parser


def main(argv=None) -> int:
    """Run ``scope-profiler waits``."""
    import json

    from scope_profiler.profile_io import read_profile

    parser = build_parser()
    args = parser.parse_args(argv)
    analysis = analyse_mpi_waits(read_profile(args.file), align=args.align)
    if args.json:
        print(json.dumps(analysis, indent=2))
    else:
        print_mpi_waits(analysis, top=args.top)
    return 0
