"""Import flat timer reports - per-section totals and call counts - from other codes.

Many simulation codes keep their own timers: a map from section name to a
running total and a call count, printed every so many iterations and reset.
This module reads such reports into scope-profiler's aggregate storage layout,
so ``scope-profiler inspect``, ``diff``, ``report`` and the scaling plots work
on them like on any other profile. One file per MPI rank, each a series of
blocks::

    iteration = 100
    Section `push` : 1.25 s. called 400 times or 3.125 ms/call
    Section `deposit` : 0.5 s. called 400 times or 1.25 ms/call

    iteration = 200
    ...

The ``iteration = N`` headers are optional; every block counts the calls since
the previous one, so the blocks are summed. A file's rank is the number at the
end of its name (``timer_3``, ``timers_00003.txt``).

A flat timer measures each section's total time and call count only. The
imported regions therefore store the mean call duration as both the minimum and
the maximum, and their whole time as exclusive (the timers do not record how
sections nest). Totals, call counts, means, speedups and diffs are exact.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

NS_PER_SECOND = 1_000_000_000

_SECTION = re.compile(
    r"^\s*Section\s+`(?P<name>.*)`\s*:\s*(?P<seconds>\S+)\s*s\.?"
    r"\s+called\s+(?P<calls>\d+)\s+times?",
)
_ITERATION = re.compile(r"^\s*iteration\s*=\s*(?P<iteration>-?\d+)\s*$")
_RANK_SUFFIX = re.compile(r"_(?P<rank>\d+)(\.[A-Za-z0-9]+)?$")


class FlatTimerFormatError(ValueError):
    """A flat timer file could not be read, or two files claim one rank."""


def find_timer_files(inputs: str | Path | Iterable[str | Path]) -> list[Path]:
    """Expand files and directories into the per-rank timer files they hold.

    Parameters
    ----------
    inputs : path or sequence of paths
        Timer files, and/or directories whose files named ``<stem>_<rank>``
        (optionally with an extension) are taken.

    Returns
    -------
    list of Path
        The files, sorted by name.

    Raises
    ------
    FlatTimerFormatError
        If nothing is found.
    """
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    paths: list[Path] = []
    for item in inputs:
        item = Path(item)
        if item.is_dir():
            paths.extend(
                path
                for path in sorted(item.iterdir())
                if path.is_file() and _RANK_SUFFIX.search(path.name)
            )
        elif item.is_file():
            paths.append(item)
        else:
            raise FlatTimerFormatError(f"{item} does not exist")
    if not paths:
        raise FlatTimerFormatError(
            "no timer files found (expected files named <stem>_<rank>)",
        )
    return sorted(dict.fromkeys(paths))


def read_flat_timers(
    path: str | Path,
    min_iteration: int | None = None,
) -> dict[str, tuple[float, int]]:
    """Sum the blocks of one rank's timer file.

    Parameters
    ----------
    path : str or Path
        The file.
    min_iteration : int, optional
        Leave out the blocks headed by an iteration below this one, e.g. to drop
        a warm-up. Blocks without a header are always kept.

    Returns
    -------
    dict
        Section name -> ``(seconds, calls)``, in order of first appearance.

    Raises
    ------
    FlatTimerFormatError
        If the file holds no section line, or a time is not a number.
    """
    path = Path(path)
    sections: dict[str, list] = {}
    iteration = None
    found = False
    with path.open(encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            header = _ITERATION.match(line)
            if header:
                iteration = int(header["iteration"])
                continue
            match = _SECTION.match(line)
            if not match:
                continue
            found = True
            try:
                seconds = float(match["seconds"])
            except ValueError:
                raise FlatTimerFormatError(
                    f"{path}:{number}: time {match['seconds']!r} is not a number",
                ) from None
            if (
                min_iteration is not None
                and iteration is not None
                and iteration < min_iteration
            ):
                continue
            total = sections.setdefault(match["name"], [0.0, 0])
            total[0] += seconds
            total[1] += int(match["calls"])
    if not found:
        raise FlatTimerFormatError(
            f"{path} holds no timer line (Section `name` : <seconds> s. called "
            "<n> times)",
        )
    return {name: (seconds, calls) for name, (seconds, calls) in sections.items()}


def _rank_of(path: Path, fallback: int) -> int:
    match = _RANK_SUFFIX.search(path.name)
    return int(match["rank"]) if match else fallback


def _aggregate(seconds: float, calls: int, work_per_call: float | None = None) -> dict:
    """The aggregate statistics of one section on one rank, in nanoseconds."""
    total = round(seconds * NS_PER_SECOND)
    mean = round(total / calls) if calls else 0
    stats = {
        "count": calls,
        "total": total,
        # A flat timer keeps no per-call durations: the mean stands in for both.
        "minimum": mean,
        "maximum": mean,
        "exclusive": total,
    }
    if work_per_call is not None:
        stats["work"] = float(work_per_call) * calls
    return stats


def load_flat_timers(
    inputs: str | Path | Iterable[str | Path],
    label: str | None = None,
    min_iteration: int | None = None,
    work: dict[str, float] | None = None,
):
    """Read flat timer reports into the standard post-processing API.

    Parameters
    ----------
    inputs : path or sequence of paths
        Timer files and/or directories holding them (see
        :func:`find_timer_files`).
    label : str, optional
        Name for the run in summaries, charts and exports.
    min_iteration : int, optional
        Leave out the blocks of earlier iterations (see :func:`read_flat_timers`).
    work : dict, optional
        Section name -> the work one call of it does on one rank (particles
        pushed, cells updated), for its time per unit of work. A flat timer
        does not record it, so it is given here; the section's work on a rank
        is this times its calls there.

    Returns
    -------
    ProfilingResults
        One region per section, one entry per rank, in the aggregate layout
        (totals and call counts, no call timeline).

    Raises
    ------
    FlatTimerFormatError
        If a file cannot be read, or two files claim the same rank.
    """
    from scope_profiler.mpi_region import MPIRegion
    from scope_profiler.region import Region
    from scope_profiler.results import ProfilingResults

    work = work or {}
    paths = find_timer_files(inputs)
    per_region: dict[str, dict[int, Region]] = {}
    seen: dict[int, Path] = {}
    for position, path in enumerate(paths):
        # A lone file without a rank in its name is rank 0.
        rank = _rank_of(path, position)
        if rank in seen:
            raise FlatTimerFormatError(
                f"{path} and {seen[rank]} both claim rank {rank}"
            )
        seen[rank] = path
        for name, (seconds, calls) in read_flat_timers(path, min_iteration).items():
            per_region.setdefault(name, {})[rank] = Region(
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                aggregate=_aggregate(seconds, calls, work.get(name)),
            )

    metadata = {"source": "flat_timers", "num_ranks": len(seen)}
    if label is not None:
        metadata["label"] = label
    if min_iteration is not None:
        metadata["min_iteration"] = min_iteration
    missing = sorted(set(work) - set(per_region))
    if missing:
        raise FlatTimerFormatError(
            f"--work names section(s) the timers do not have: {', '.join(missing)}",
        )
    return ProfilingResults(
        {
            name: MPIRegion(name=name, regions=dict(sorted(ranks.items())))
            for name, ranks in per_region.items()
        },
        metadata=metadata,
        num_ranks=len(seen),
        file_path=label or "flat_timers",
        event_data_available=False,
    )


def write_aggregate_results(results, output_path: str | Path) -> Path:
    """Write results whose regions hold only aggregate statistics.

    Parameters
    ----------
    results : ProfilingResults
        A run from :func:`load_flat_timers`, or any result whose regions all
        carry :attr:`~scope_profiler.region.Region.stored_summary`.
    output_path : str or Path
        HDF5 file to create.

    Returns
    -------
    Path
        The file that was written; :func:`~scope_profiler.read_h5` reads it.
    """
    from scope_profiler.h5writer import ProfilingWriter
    from scope_profiler.profile_manager import RankPayload

    output_path = Path(output_path)
    by_rank: dict[int, dict] = {}
    for region in results.get_regions():
        for rank, data in region.regions.items():
            by_rank.setdefault(rank, {})[region.name] = data.stored_summary
    with ProfilingWriter(output_path, results.metadata, repack=True) as writer:
        for rank in sorted(by_rank):
            writer.write_rank(
                rank,
                RankPayload(
                    regions={},
                    likwid={},
                    likwid_environment={},
                    aggregate_stats=by_rank[rank],
                ),
            )
    return output_path


def convert_flat_timers(
    inputs: str | Path | Iterable[str | Path],
    output_path: str | Path,
    label: str | None = None,
    min_iteration: int | None = None,
    work: dict[str, float] | None = None,
) -> Path:
    """Convert flat timer reports into a scope-profiler HDF5 file.

    Parameters
    ----------
    inputs : path or sequence of paths
        Timer files and/or directories holding them.
    output_path : str or Path
        HDF5 file to write.
    label : str, optional
        Name for the run; defaults to the output file's stem.
    min_iteration : int, optional
        Leave out the blocks of earlier iterations.
    work : dict, optional
        Section name -> work per call and rank (see :func:`load_flat_timers`).

    Returns
    -------
    Path
        The file that was written.
    """
    output_path = Path(output_path)
    return write_aggregate_results(
        load_flat_timers(
            inputs,
            label=label or output_path.stem,
            min_iteration=min_iteration,
            work=work,
        ),
        output_path,
    )
