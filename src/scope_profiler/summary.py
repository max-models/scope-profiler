"""Shared per-region summary table.

One renderer, used by ``ProfileManager.finalize()``,
:meth:`ProfilingResults.print_summary` and ``scope-profiler inspect``, so the
three agree on columns, units and formatting.

Everything here works off duck-typed results/region objects, so this module has
no scope-profiler imports and cannot introduce an import cycle.
"""

import argparse
import os
import re
import shlex
import sys

import numpy as np
from tabulate import DataRow, Line, TableFormat, tabulate

_REGION_TABLE_FORMAT = TableFormat(
    lineabove=Line("╭", "─", "──", "╮"),
    linebelowheader=Line("├", "─", "──", "┤"),
    linebetweenrows=None,
    linebelow=Line("╰", "─", "──", "╯"),
    headerrow=DataRow("│", "  ", "│"),
    datarow=DataRow("│", "  ", "│"),
    padding=1,
    with_header_hide=None,
)


def _print_table(
    rows, headers, stream, title=None, tablefmt="rounded_outline", colalign=None
) -> None:
    """Print an aligned, header-separated table."""
    lines = tabulate(
        rows,
        headers=headers,
        tablefmt=tablefmt,
        colalign=colalign,
        disable_numparse=True,
        preserve_whitespace=True,
    ).splitlines()
    if title:
        width = max(len(line) for line in lines)
        centered_title = title.center(width - 4).lstrip()
        if getattr(stream, "isatty", lambda: False)():
            centered_title = f"\033[1;36m{centered_title}\033[0m"
        # Keep the heading flush-left so labels are immediately visible and
        # can be consumed reliably by callers parsing summary output.
        print(centered_title, file=stream)
    for line in lines:
        print(f"  {line}", file=stream)


def _print_heading(text, stream) -> None:
    if getattr(stream, "isatty", lambda: False)():
        text = f"\033[1;36m{text}\033[0m"
    print(text, file=stream)


def regions_title(rows, top=None) -> str:
    """``Regions (n)``, or ``Regions (top of n)`` when only ``top`` are shown."""
    if top and top < len(rows):
        return f"Regions ({top} of {len(rows)})"
    return f"Regions ({len(rows)})"


def positive_int(value: str) -> int:
    """The ``argparse`` type of ``--top``: an integer of at least 1."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return number


SORT_KEYS = (
    "start",
    "total",
    "calls",
    "avg",
    "min",
    "max",
    "first",
    "last",
    "std",
    "p50",
    "p95",
    "p99",
    "imbalance",
    "call_spread",
    "per_work",
    "name",
)

_COLUMNS = (
    ("name", "region"),
    ("ranks", "ranks"),
    ("calls", "n"),
    ("total", "total [s]"),
    ("percent", "% session"),
    ("parent_percent", "% parent"),
    ("avg", "avg/call [s]"),
    ("gpu_total", "gpu total [s]"),
    ("gpu_avg", "gpu avg [s]"),
    ("min", "min [s]"),
    ("max", "max [s]"),
    ("first", "first [s]"),
    ("last", "last [s]"),
    ("std", "std [s]"),
    ("p50", "p50 [s]"),
    ("p95", "p95 [s]"),
    ("p99", "p99 [s]"),
    ("imbalance", "imbalance [%]"),
    ("call_spread", "call spread [%]"),
    ("work", "work"),
    ("per_work", "time/work [s]"),
)

REGION_TABLE_COLUMN_NAMES = tuple(key for key, _ in _COLUMNS)
REGION_TABLE_COLUMNS = ("region", *REGION_TABLE_COLUMN_NAMES[1:])
DEFAULT_REGION_TABLE_COLUMNS = (
    "region",
    "percent",
    "total",
)
_COLUMN_ALIASES = {"region": "name", "name": "name"}
_COLUMN_ALIASES.update({key: key for key, _ in _COLUMNS if key != "name"})


def normalize_region_table_columns(columns=None) -> tuple[tuple[str, str], ...]:
    """Return validated ``(row_key, header)`` pairs for a region table."""
    if columns is None:
        columns = DEFAULT_REGION_TABLE_COLUMNS
    if isinstance(columns, str):
        columns = [columns]

    by_key = dict(_COLUMNS)
    normalized = []
    unknown = []
    for column in columns:
        key = _COLUMN_ALIASES.get(column)
        if key is None:
            unknown.append(column)
            continue
        normalized.append((key, by_key[key]))

    if unknown:
        choices = ", ".join(REGION_TABLE_COLUMNS)
        raise ValueError(
            f"Unknown region summary column(s): {unknown}. Choices: {choices}",
        )
    if not normalized:
        raise ValueError("At least one region summary column must be selected.")
    return tuple(normalized)


def _region_durations(region, ranks=None) -> np.ndarray:
    """Pool every recorded call duration of a region, in seconds.

    Pooling the raw per-call durations rather than reusing ``MPIRegion``'s
    aggregates keeps a rank filter working, since those aggregate over every
    rank in the file.
    """
    selected = (
        region.regions
        if ranks is None
        else {rank: region.regions[rank] for rank in ranks if rank in region.regions}
    )
    values = [data.durations for data in selected.values() if data.durations.size]
    if not values:
        return np.array([], dtype=float)
    return np.concatenate(values)


def _first_last_durations(region, ranks=None):
    """Duration of the chronologically first and last call, across ranks.

    Pooling durations (as ``_region_durations`` does) loses call order across
    ranks, so first/last are found from each rank's own first/last call
    instead - the earliest-starting rank supplies "first", the
    latest-ending rank supplies "last".
    """
    selected = (
        region.regions
        if ranks is None
        else {rank: region.regions[rank] for rank in ranks if rank in region.regions}
    )
    timed = [data for data in selected.values() if data.has_timing]
    if not timed:
        return None, None
    first = min(timed, key=lambda data: data.first_start_time).first_duration
    last = max(timed, key=lambda data: data.last_end_time).last_duration
    return first, last


def _rank_imbalance_pct(region, ranks=None) -> float:
    """Compute slowest-rank total excess over the selected-rank mean."""
    selected = (
        region.regions
        if ranks is None
        else {rank: region.regions[rank] for rank in ranks if rank in region.regions}
    )
    totals = [
        data.total_duration for data in selected.values() if data.total_duration > 0
    ]
    if len(totals) < 2:
        return 0.0
    return (max(totals) / float(np.mean(totals)) - 1.0) * 100.0


def _call_spread_pct(region, ranks=None) -> float:
    """Excess of the longest call over the mean call, as a percentage.

    The per-call analogue of :func:`_rank_imbalance_pct`: it describes the
    calls (a slow first call, calls of different sizes), not the ranks, and
    unlike the distribution columns it uses stored statistics for sampled and
    aggregate-only regions.
    """
    selected = (
        region.regions
        if ranks is None
        else {rank: region.regions[rank] for rank in ranks if rank in region.regions}
    )
    calls = 0
    total = 0.0
    longest = 0.0
    for data in selected.values():
        if not data.num_calls:
            continue
        calls += data.num_calls
        total += data.total_duration
        summary = data.stored_summary
        if summary is not None and "maximum" in summary:
            longest = max(longest, float(summary["maximum"]) / 1e9)
        else:
            longest = max(longest, data.max_duration)
    mean = total / calls if calls else 0.0
    if mean <= 0:
        return 0.0
    return (longest / mean - 1.0) * 100.0


def _stored_distribution_statistics(per_rank):
    """Combine fixed-size per-rank moments without loading event arrays."""
    summaries = [
        data.stored_summary
        for data in per_rank.values()
        if data.num_calls and data.stored_summary is not None
    ]
    if not summaries:
        return None, None, None

    first_candidates = [
        item for item in summaries if "first" in item and "start_minimum" in item
    ]
    last_candidates = [
        item for item in summaries if "last" in item and "end_maximum" in item
    ]
    first = (
        min(first_candidates, key=lambda item: item["start_minimum"])["first"] / 1e9
        if first_candidates
        else None
    )
    last = (
        max(last_candidates, key=lambda item: item["end_maximum"])["last"] / 1e9
        if last_candidates
        else None
    )

    if any("mean" not in item or "m2" not in item for item in summaries):
        return first, last, None
    count = sum(int(item["count"]) for item in summaries)
    if not count:
        return first, last, None
    mean = sum(int(item["count"]) * float(item["mean"]) for item in summaries) / count
    m2 = sum(
        float(item["m2"]) + int(item["count"]) * (float(item["mean"]) - mean) ** 2
        for item in summaries
    )
    return first, last, float(np.sqrt(max(m2, 0.0) / count)) / 1e9


def _covered_duration(per_rank) -> float | None:
    """Return wall-clock coverage, counting overlapping calls only once."""
    total = 0.0
    found = False
    for data in per_rank.values():
        if not data.num_calls:
            continue
        if not data.has_timing:
            total += data.total_duration
            found = True
            continue
        intervals = sorted(zip(data.start_times, data.end_times))
        if not intervals:
            total += data.total_duration
            found = True
            continue
        start, end = intervals[0]
        for next_start, next_end in intervals[1:]:
            if next_start <= end:
                end = max(end, next_end)
            else:
                total += end - start
                start, end = next_start, next_end
        total += end - start
        found = True
    return total if found else None


def _work_columns(per_rank) -> dict:
    """The ``work``, ``per_work`` and ``work_unit`` entries of a region row.

    ``per_work`` is the time of the calls that reported work divided by that
    work, so calls without a ``work`` value neither dilute nor inflate it.
    """
    from scope_profiler.region import combine_work_totals

    totals = combine_work_totals(data.work_totals for data in per_rank.values())
    if totals is None:
        return {"work": None, "per_work": None, "work_unit": None}
    work, seconds, unit = totals
    return {
        "work": work,
        "per_work": seconds / work if work else None,
        "work_unit": unit,
    }


def _format_work(work, unit) -> str:
    """Total work with its unit, e.g. ``4e+06 particle-steps``."""
    if work is None:
        return "-"
    return f"{work:.6g}" + (f" {unit}" if unit else "")


def region_row(region, ranks=None, *, include_exclusive: bool = False) -> dict:
    """Collect the summary statistics shown for one region.

    Duration entries are ``None`` when the region has no recorded calls for
    the selected ranks, which the table renders as a dash. ``imbalance`` is
    the slowest rank's total over the mean rank total, while ``call_spread``
    is the longest call over the mean call: the first describes the ranks,
    the second the calls themselves.
    """
    if ranks is None:
        per_rank = region.regions
    else:
        per_rank = {
            rank: region.regions[rank] for rank in ranks if rank in region.regions
        }

    gpu_regions = [data for data in per_rank.values() if data.has_gpu_timing]
    gpu_total = sum(data.gpu_total_duration for data in gpu_regions)
    gpu_count = sum(
        (
            int(data.stored_summary.get("gpu_count", 0))
            if data.stored_summary is not None
            else len(data.gpu_durations_ns)
        )
        for data in gpu_regions
    )
    gpu = {
        "gpu_total": gpu_total if gpu_count else None,
        "gpu_avg": gpu_total / gpu_count if gpu_count else None,
    }
    durations = _region_durations(region, ranks)
    first, last = _first_last_durations(region, ranks)
    work = _work_columns(per_rank)
    calls = sum(data.num_calls for data in per_rank.values())
    coverage = _covered_duration(per_rank)
    exclusive = None
    if include_exclusive:
        from scope_profiler.call_stack import NestingError
        from scope_profiler.region import EventDataUnavailableError

        try:
            exclusive = float(
                sum(data.exclusive_duration for data in per_rank.values()),
            )
        except (NestingError, EventDataUnavailableError):
            # Legacy profiles may contain overlapping events, for which an
            # exclusive call tree cannot be reconstructed.
            exclusive = float(sum(data.total_duration for data in per_rank.values()))
    sampled = any(
        data.stored_summary is not None and len(data.durations_ns) != data.num_calls
        for data in per_rank.values()
    )
    if (not durations.size or sampled) and calls:
        # Aggregate-only regions intentionally have no per-call duration
        # array, and sampled native regions keep only some of their calls as
        # events. Their stored statistics cover every call and are sufficient
        # for the summary table (except distribution statistics such as
        # percentiles).
        totals = [data.total_duration for data in per_rank.values()]
        minimums = [data.min_duration for data in per_rank.values() if data.num_calls]
        maximums = [data.max_duration for data in per_rank.values() if data.num_calls]
        total = float(sum(totals))
        first, last, std = _stored_distribution_statistics(per_rank)
        return {
            "name": region.name,
            **gpu,
            "num_ranks": len(per_rank),
            "calls": calls,
            "total": total,
            "coverage": coverage,
            "exclusive": exclusive,
            "avg": total / calls,
            "min": min(minimums),
            "max": max(maximums),
            "first": first,
            "last": last,
            "std": std,
            "p50": None,
            "p95": None,
            "p99": None,
            "imbalance": (
                region.rank_imbalance_pct
                if ranks is None
                else _rank_imbalance_pct(region, ranks)
            ),
            "call_spread": (
                region.call_spread_pct
                if ranks is None
                else _call_spread_pct(region, ranks)
            ),
            **work,
        }
    return {
        "name": region.name,
        **gpu,
        "num_ranks": len(per_rank),
        "calls": calls,
        "total": float(np.sum(durations)) if durations.size else None,
        "coverage": coverage,
        "exclusive": exclusive,
        "avg": float(np.mean(durations)) if durations.size else None,
        "min": float(np.min(durations)) if durations.size else None,
        "max": float(np.max(durations)) if durations.size else None,
        "first": first,
        "last": last,
        "std": float(np.std(durations)) if durations.size else None,
        "p50": float(np.percentile(durations, 50)) if durations.size else None,
        "p95": float(np.percentile(durations, 95)) if durations.size else None,
        "p99": float(np.percentile(durations, 99)) if durations.size else None,
        "imbalance": (
            region.rank_imbalance_pct
            if ranks is None
            else _rank_imbalance_pct(region, ranks)
        ),
        "call_spread": (
            region.call_spread_pct if ranks is None else _call_spread_pct(region, ranks)
        ),
        **work,
    }


def _nested_in_itself(call) -> bool:
    """Whether a call was made directly from another call of the same region."""
    parts = call["call_path"].rsplit(" > ", 2)
    return len(parts) > 1 and parts[-2] == parts[-1]


def region_rows(
    results,
    include=None,
    exclude=None,
    ranks=None,
    sort: str = "start",
    percentage_mode: str = "coverage",
) -> list:
    """Build the summary rows for every region a result set exposes.

    Parameters
    ----------
    results : ProfilingResults
        Source of the regions; loaded from a file or built in memory alike.
    include, exclude : list of str or str, optional
        Regex patterns selecting which regions to summarize.
    ranks : list of int, optional
        Restrict the statistics to these ranks (default: all).
    sort : str, optional
        One of :data:`SORT_KEYS`: ``start`` (default), ``total``, ``calls``, ``avg``,
        ``min``, ``max``, ``std``, ``imbalance`` (slowest rank over the mean
        rank total) and ``call_spread`` (longest call over the mean call) sort
        descending, ``name`` alphabetically.
    percentage_mode : {"coverage", "exclusive"}, optional
        Quantity used for the ``% session`` column. Wall-clock coverage is the
        default; exclusive time can be selected for attribution-focused tables.
    """
    if percentage_mode not in {"coverage", "exclusive"}:
        raise ValueError("percentage_mode must be 'coverage' or 'exclusive'")
    rows = [
        region_row(region, ranks, include_exclusive=percentage_mode == "exclusive")
        for region in results.get_regions(include=include, exclude=exclude)
    ]
    rows_by_name = {row["name"]: row for row in rows}

    # Build display rows from calls, rather than copying values from the flat
    # region registry.  A registry entry combines every invocation sharing a
    # name, whereas the table is a call tree: ``A > work`` and ``B > work``
    # must therefore pool their calls independently.  Adjacent identical
    # names are collapsed into one path so recursion keeps its established
    # single aggregate row.
    calls_by_path = {}
    selected_ranks = range(results.num_ranks) if ranks is None else ranks
    from scope_profiler.call_stack import NestingError
    from scope_profiler.region import EventDataUnavailableError

    call_tree_available = True
    for rank in selected_ranks:
        try:
            calls = results.call_stack(rank=rank, include=include, exclude=exclude)
            if include is not None or exclude is not None:
                # Hidden children still consume time: filtering the display
                # must not turn their duration into their parent's own time.
                full_calls = results.call_stack(rank=rank)
                exclusive_by_call = {
                    (call["name"], call["start"], call["end"]): call[
                        "exclusive_duration"
                    ]
                    for call in full_calls
                }
                for call in calls:
                    call["exclusive_duration"] = exclusive_by_call[
                        (call["name"], call["start"], call["end"])
                    ]
        except (NestingError, EventDataUnavailableError):
            # Keep summary output available for legacy profiles containing
            # overlapping intervals that cannot form a call tree.  Do not
            # mix partial path statistics with flat statistics from the
            # failed rank: fall back to the complete per-name aggregate.
            call_tree_available = False
            calls_by_path.clear()
            break
        for call in calls:
            name = call["name"]
            if name not in rows_by_name:
                continue
            path = tuple(call["call_path"].split(" > "))
            collapsed_path = tuple(
                part
                for index, part in enumerate(path)
                if index == 0 or part != path[index - 1]
            )
            entry = calls_by_path.setdefault(
                collapsed_path,
                {"calls": [], "recursive": False},
            )
            entry["calls"].append((rank, call))
            # Only a region that calls itself is recursive: a child of a
            # recursive function is pooled over the levels, but its own
            # calls do not nest, so its total needs no correction.
            entry["recursive"] |= _nested_in_itself(call)

    display_rows = []
    path_entries = calls_by_path.items() if call_tree_available else ()
    for path, entry in path_entries:
        calls_for_path = entry["calls"]
        durations = np.asarray(
            [call["duration"] for _, call in calls_for_path],
            dtype=float,
        )
        gpu_durations = []
        path_work = [0.0, 0.0, None, False]  # work, seconds, unit, found
        for rank, call in calls_for_path:
            data = results.get_region(call["name"]).regions[rank]
            values = data.event_metadata[call["call_index"]]
            work = values.get("work") if values else None
            if isinstance(work, (int, float)) and not isinstance(work, bool):
                path_work[0] += float(work)
                path_work[1] += call["duration"]
                path_work[2] = path_work[2] or values.get("work_unit")
                path_work[3] = True
            if data.has_gpu_timing:
                gpu_durations.append(
                    float(data.gpu_durations_ns[call["call_index"]]) / 1_000_000_000
                )
        by_rank = {}
        for rank, call in calls_for_path:
            by_rank.setdefault(rank, []).append(call)
        coverage = 0.0
        for rank_calls in by_rank.values():
            intervals = sorted((call["start"], call["end"]) for call in rank_calls)
            start, end = intervals[0]
            for next_start, next_end in intervals[1:]:
                if next_start <= end:
                    end = max(end, next_end)
                else:
                    coverage += end - start
                    start, end = next_start, next_end
            coverage += end - start
        # A recursive row pools every level of the recursion, and each level's
        # inclusive duration already contains the levels below it. Summing
        # them all would count nested time once per level, so a recursive
        # child could exceed its parent: only the outermost calls add up.
        totals_by_rank = [
            sum(
                call["duration"]
                for call in rank_calls
                if not entry["recursive"] or not _nested_in_itself(call)
            )
            for rank_calls in by_rank.values()
        ]
        mean_rank_total = float(np.mean(totals_by_rank))
        display_rows.append(
            {
                "name": path[-1],
                "call_path": " > ".join(path),
                "num_ranks": len(by_rank),
                "calls": len(calls_for_path),
                "total": float(sum(totals_by_rank)),
                "gpu_total": sum(gpu_durations) if gpu_durations else None,
                "gpu_avg": float(np.mean(gpu_durations)) if gpu_durations else None,
                "coverage": coverage,
                "exclusive": float(
                    sum(call["exclusive_duration"] for _, call in calls_for_path)
                ),
                "avg": float(np.mean(durations)),
                "min": float(np.min(durations)),
                "max": float(np.max(durations)),
                "first": min(calls_for_path, key=lambda item: item[1]["start"])[1][
                    "duration"
                ],
                "last": max(calls_for_path, key=lambda item: item[1]["end"])[1][
                    "duration"
                ],
                "std": float(np.std(durations)),
                "p50": float(np.percentile(durations, 50)),
                "p95": float(np.percentile(durations, 95)),
                "p99": float(np.percentile(durations, 99)),
                "call_spread": (
                    0.0
                    if float(np.mean(durations)) <= 0
                    else (float(np.max(durations)) / float(np.mean(durations)) - 1.0)
                    * 100.0
                ),
                "imbalance": (
                    0.0
                    if len(totals_by_rank) < 2
                    else (max(totals_by_rank) / mean_rank_total - 1.0) * 100.0
                ),
                "depth": len(path) - 1,
                "recursive": entry["recursive"],
                "start": min(call["start"] for _, call in calls_for_path),
                "work": path_work[0] if path_work[3] else None,
                "per_work": (
                    path_work[1] / path_work[0]
                    if path_work[3] and path_work[0]
                    else None
                ),
                "work_unit": path_work[2],
            },
        )

    # Keep regions with no reconstructable call tree in the summary.
    for row in rows:
        if row["name"] not in {path[-1] for path in calls_by_path} and not any(
            display["name"] == row["name"] for display in display_rows
        ):
            fallback = dict(row)
            fallback["depth"] = 0
            fallback["recursive"] = False
            region = results.get_region(row["name"])
            fallback["start"] = (
                region.first_start_time if region.has_timing else float("inf")
            )
            display_rows.append(fallback)

    # Use the same wall-clock coverage quantity as ``% session``.  That
    # counts overlapping recursive calls only once, so a child's share stays
    # meaningful even when a scope recurses or otherwise overlaps itself.
    rows_by_path = {
        tuple(row["call_path"].split(" > ")): row
        for row in display_rows
        if "call_path" in row
    }
    for path, row in rows_by_path.items():
        parent = rows_by_path.get(path[:-1])
        row["parent_coverage"] = parent["coverage"] if parent else None
    for row in display_rows:
        row.setdefault("parent_coverage", None)

    rows = display_rows

    if sort == "start":
        # A summary row pools every invocation of a call path.  Sorting that
        # flat set by its earliest invocation can put a later descendant
        # after an unrelated sibling whose own earliest invocation happened
        # in an earlier (possibly empty) episode.  The table renderer uses
        # indentation, so rows must instead be emitted as complete subtrees.
        # Sort roots and siblings chronologically, then traverse pre-order.
        # This preserves the useful chronological ordering without making a
        # child appear beneath the wrong preceding row.
        paths = {
            tuple(row["call_path"].split(" > ")): row
            for row in rows
            if "call_path" in row
        }
        children = {path: [] for path in paths}
        roots = []
        for path, row in paths.items():
            parent = path[:-1]
            if parent in paths:
                children[parent].append((path, row))
            else:
                roots.append((path, row))

        def subtree_rows(path, row):
            subtree = [row]
            for child_path, child in sorted(
                children[path], key=lambda item: item[1]["start"]
            ):
                subtree.extend(subtree_rows(child_path, child))
            return subtree

        # Rows without a reconstructable call path remain chronological too.
        # They cannot be part of the indented tree, so treat each as a root
        # block when merging the chronologically ordered tree blocks.
        no_path_rows = [row for row in rows if "call_path" not in row]
        blocks = [
            (row["start"], index, subtree_rows(path, row))
            for index, (path, row) in enumerate(roots)
        ]
        root_count = len(blocks)
        blocks.extend(
            (row["start"], root_count + index, [row])
            for index, row in enumerate(no_path_rows)
        )
        rows = [row for _, _, block in sorted(blocks) for row in block]
    else:
        # Sort by name first so that the stable sort below breaks ties
        # alphabetically rather than by whatever order the file happened to use.
        rows.sort(key=lambda row: row["name"])
        # None (nothing recorded for these ranks) sorts last.
        if sort != "name":
            rows.sort(
                key=lambda row: (row[sort] is not None, row[sort] or 0),
                reverse=True,
            )
    return rows


def _format_duration(value, decimals=3) -> str:
    """Format a duration in seconds, or a dash when no timing was recorded."""
    return "-" if value is None else f"{value:.{decimals}f}"


def _format_count(value) -> str:
    """Format a call count compactly while keeping small counts exact."""
    if value is None:
        return "-"
    value = int(value)
    for threshold, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")):
        if value >= threshold:
            return f"{value / threshold:.3g}{suffix}"
    return str(value)


def _format_percentage(value, denominator, decimals=2) -> str:
    """Format a duration as a percentage with the requested precision."""
    if value is None or denominator is None or denominator <= 0:
        return "-"
    percentage = 100.0 * value / denominator
    return f"{percentage:.{decimals}f}%"


def _tree_prefix(row) -> str:
    depth = row.get("depth", 0)
    return f"{'│ ' * (depth - 1)}└─ " if depth else ""


def _display_region_name(row) -> str:
    """Render a hierarchical name, marking a collapsed recursive chain."""
    prefix = _tree_prefix(row)
    recursive = " ↻" if row.get("recursive") else ""
    return f"{prefix}{row['name']}{recursive}"


def _column_indent(row) -> str:
    """Match the region's tree indentation using only spaces."""
    return " " * len(_tree_prefix(row))


def _session_total(rows) -> float | None:
    """Duration of the ``scope_profiler.session`` root, the base of ``% session``."""
    return next(
        (row["total"] for row in rows if row["name"] == "scope_profiler.session"),
        None,
    )


def format_region_table(rows, columns=None, percentage_mode: str = "coverage"):
    """Format :func:`region_rows` output as displayed by the region table.

    Shared by the terminal table and the HTML report so both show the same
    columns, tree indentation, inline call counts and ``(own)`` rows.

    Returns
    -------
    selected_columns : tuple of (key, header)
        The columns to display, in order.
    display_rows : list of (row, display, is_own)
        ``display`` maps every column key to its cell text. ``row`` is the
        source row; for an ``(own)`` row (``is_own`` true) it is the parent
        region whose time excluding children the row shows.
    """
    if percentage_mode not in {"coverage", "exclusive"}:
        raise ValueError("percentage_mode must be 'coverage' or 'exclusive'")
    automatic_columns = columns is None
    session_total = _session_total(rows)
    if columns is None and session_total is None:
        # Percentages are defined relative to the session root. When a
        # filtered table does not contain that root, omit the unusable column
        # from the default layout rather than filling it with dashes.
        columns = ("region", "total")
    if automatic_columns and any(row.get("gpu_total") is not None for row in rows):
        columns = (*(columns or DEFAULT_REGION_TABLE_COLUMNS), "gpu_total", "gpu_avg")
    if automatic_columns and any(row.get("work") is not None for row in rows):
        columns = (*(columns or DEFAULT_REGION_TABLE_COLUMNS), "work", "per_work")
    selected_columns = normalize_region_table_columns(columns)
    inline_counts = not any(key == "calls" for key, _ in selected_columns)

    formatted = [
        {
            "name": _display_region_name(row)
            + (
                f" ({_format_count(row['calls'])}x)"
                if inline_counts and row["calls"] != 1
                else ""
            ),
            "ranks": str(row["num_ranks"]),
            "calls": _format_count(row["calls"]),
            "total": _column_indent(row) + _format_duration(row["total"], decimals=6),
            # The session root represents the complete run, so keep it at
            # 100% even when exclusive attribution is selected.
            "percent": _column_indent(row)
            + _format_percentage(
                (
                    row["total"]
                    if percentage_mode == "exclusive"
                    and row["name"] == "scope_profiler.session"
                    else row.get(percentage_mode)
                ),
                session_total,
                decimals=2,
            ),
            # Match the hierarchy without repeating the region's tree lines.
            "parent_percent": _column_indent(row)
            + _format_percentage(
                row.get("coverage"),
                row.get("parent_coverage"),
            ),
            "avg": _column_indent(row)
            + ("-" if row["avg"] is None else f"{row['avg']:.3e}"),
            "gpu_total": _format_duration(row.get("gpu_total"), decimals=6),
            "gpu_avg": _format_duration(row.get("gpu_avg")),
            "min": _format_duration(row["min"]),
            "max": _format_duration(row["max"]),
            "first": _format_duration(row["first"]),
            "last": _format_duration(row["last"]),
            "std": _format_duration(row["std"]),
            "p50": _format_duration(row["p50"]),
            "p95": _format_duration(row["p95"]),
            "p99": _format_duration(row["p99"]),
            "imbalance": "-" if row["imbalance"] is None else f"{row['imbalance']:.2f}",
            "call_spread": (
                "-" if row.get("call_spread") is None else f"{row['call_spread']:.2f}"
            ),
            "work": _format_work(row.get("work"), row.get("work_unit")),
            "per_work": (
                "-" if row.get("per_work") is None else f"{row['per_work']:.3e}"
            ),
        }
        for row in rows
    ]

    parent_paths = {
        " > ".join(parts[:index])
        for row in rows
        if (parts := row.get("call_path", "").split(" > "))
        for index in range(1, len(parts))
    }
    with_own_rows = []
    for row, display in zip(rows, formatted):
        with_own_rows.append((row, display, False))
        if row.get("call_path") not in parent_paths:
            continue
        own = {"name": "(own)", "depth": row.get("depth", 0) + 1}
        indent = _column_indent(own)
        own_display = {key: "" for key in display}
        own_display.update(
            name=_display_region_name(own),
            total=indent + _format_duration(row.get("exclusive"), decimals=6),
            avg=indent
            + (
                f"{row['exclusive'] / row['calls']:.3e}"
                if row.get("exclusive") is not None and row["calls"]
                else "-"
            ),
            percent=indent
            + _format_percentage(row.get("exclusive"), session_total, decimals=2),
            parent_percent=indent
            + _format_percentage(row.get("exclusive"), row.get("coverage")),
        )
        with_own_rows.append((row, own_display, True))
    return selected_columns, with_own_rows


def gpu_timing_warnings(rows) -> list[str]:
    """Explain CPU enqueue timings when device totals exceed them by over 2x."""
    names = sorted(
        {
            row["name"]
            for row in rows
            if row.get("gpu_total") is not None
            and row.get("total") is not None
            and row["gpu_total"] > 2 * row["total"]
        }
    )
    if not names:
        return []
    return [
        "Warning: GPU time exceeds CPU time by more than 2x for "
        + ", ".join(names)
        + ". This may indicate asynchronous GPU work; CPU time can measure "
        "enqueue time rather than device execution. Use GPU metrics or opt in "
        "to gpu_sync_on_exit=True (disables CPU/GPU overlap)."
    ]


def print_region_table(
    rows,
    title=None,
    stream=None,
    suppress_notes: bool = False,
    total_time: float | None = None,
    columns=None,
    percentage_mode: str = "coverage",
    file_path=None,
) -> None:
    """Print the aligned per-region statistics table.

    Parameters
    ----------
    rows : list of dict
        Rows from :func:`region_rows`.
    title : str, optional
        Heading printed above the table.
    stream : file-like, optional
        Where to write (default: stdout).
    suppress_notes : bool, optional
        Don't print the explanatory notes below the table (default: False).
    total_time : float, optional
        Accepted for compatibility. Session elapsed time is shown in the
        ``scope_profiler.session`` row.
    columns : list of str or str, optional
        Region summary columns to print. Defaults to ``region``,
        ``percent`` and ``total``. An indented ``(own)`` row shows
        time excluding children for each parent region. Call counts other than one
        appear after region names unless a separate ``calls`` column is
        explicitly selected. The percentage is
        relative to ``scope_profiler.session``. The public name for the first
        column is ``region``; ``name`` is accepted as an alias for Python
        callers.
    percentage_mode : {"coverage", "exclusive"}, optional
        Quantity used for the ``% session`` column. Wall-clock coverage is the
        default; exclusive time can be selected for attribution-focused tables.
    file_path : str or Path, optional
        File represented by the table, used for the help hints in the info box.
    """
    stream = sys.stdout if stream is None else stream
    if percentage_mode not in {"coverage", "exclusive"}:
        raise ValueError("percentage_mode must be 'coverage' or 'exclusive'")
    if not rows:
        if title:
            print(title, file=stream)
        print("  (no regions recorded)", file=stream)
        return

    selected_columns, display_rows = format_region_table(rows, columns, percentage_mode)
    headers = [header for _, header in selected_columns]
    table_rows = [
        [display[key] for key, _ in selected_columns] for _, display, _ in display_rows
    ]
    _print_table(table_rows, headers, stream, tablefmt=_REGION_TABLE_FORMAT)
    notes = gpu_timing_warnings(rows)
    if title:
        notes.append(f"Summary: {title}")
    if file_path is not None:
        command_path = shlex.quote(os.path.relpath(str(file_path)))
        notes.extend(
            (
                "",
                "Explore:",
                f"  Inspect: scope-profiler inspect {command_path}",
                f"  TUI:     scope-profiler tui {command_path}",
                "",
                "Visualize and export:",
                f"  Plot:    scope-profiler plot default {command_path} -o plots --show",
                f"  Report:  scope-profiler report {command_path} -o report.html",
                f"  Export:  scope-profiler export plot-data {command_path} -o data",
                f"  Lines:   scope-profiler line-profile {command_path}",
                "",
                "Compare runs:",
                "  Diff:    scope-profiler diff BASE.h5 CANDIDATE.h5",
                "  Check:   scope-profiler check BASE.h5 CANDIDATE.h5",
            ),
        )
        notes.append("")
    notes.append("Durations are in seconds.")
    if len(rows) > 1:
        # Nested regions are counted in both the inner and the outer row, so
        # the summed total legitimately exceeds the run's wall-clock time.
        notes.append(
            "Regions may nest, so the summed total can exceed the wall-clock time.",
        )
    if any(row.get("recursive") for row in rows):
        notes.append(
            "↻ Recursive rows pool every level of the recursion: the call count "
            "includes nested calls, the total only the outermost ones.",
        )
    if _session_total(rows) is not None:
        notes.append(
            (
                "% session uses wall-clock coverage; overlapping recursive calls "
                "count once."
                if percentage_mode == "coverage"
                else "% session uses exclusive time for each region."
            ),
        )
    if any(row["total"] is None for row in rows):
        notes.append(
            "Regions shown without timing recorded no calls on the selected ranks.",
        )
    if not suppress_notes and notes:
        width = max(len(note) for note in notes)
        print(file=stream)
        print(f"  ╭─ Info {'─' * max(1, width - 5)}╮", file=stream)
        for note in notes:
            print(f"  │ {note:<{width}} │", file=stream)
        print(f"  ╰{'─' * (width + 2)}╯", file=stream)

    # Trailing blank line so whatever follows (line-profiler stats, a second
    # file's table) is not pressed against the last row.
    print(file=stream)


# --------------------------------------------------------------------------
# LIKWID hardware counter table
# --------------------------------------------------------------------------


def _name_selected(name: str, include=None, exclude=None) -> bool:
    """Apply the same include/exclude regex rules the region table uses."""
    if isinstance(include, str):
        include = [include]
    if isinstance(exclude, str):
        exclude = [exclude]
    if include is not None and not any(re.match(p, name) for p in include):
        return False
    return not (exclude is not None and any(re.match(p, name) for p in exclude))


def _set_cell(rows: dict, name: str, column: int, value) -> None:
    """Record one cell of the counter table, keyed by row name and column."""
    rows.setdefault(name, {})[column] = value


def _dense(rows: dict, width: int) -> list:
    """Turn the sparse ``{name: {column: value}}`` mapping into ordered rows.

    Insertion order is preserved, so counters keep the order LIKWID reports
    them in. Cells never filled (a region measured with a different event set)
    come back as ``None`` and render as a dash.
    """
    return [
        (name, [cells.get(column) for column in range(width)])
        for name, cells in rows.items()
    ]


def likwid_tables(results, include=None, exclude=None, ranks=None) -> list:
    """Build one LIKWID counter table per (rank, event group).

    Regions become columns and counters become rows: a run typically has a
    handful of regions but a few dozen counters, so this orientation stays
    readable where the transpose would not. Splitting per event group keeps
    every column of a table comparable, since a group fixes which events and
    metrics exist.

    Columns are ordered by descending LIKWID runtime (ties alphabetically), so
    the costliest regions lead, as in the region table.

    Parameters
    ----------
    results : ProfilingResults
        Source of the LIKWID results.
    include, exclude : list of str or str, optional
        Regex patterns selecting which regions to report, matched as for the
        region table.
    ranks : list of int, optional
        Restrict to these ranks (default: all).

    Returns
    -------
    list of dict
        One entry per table, each with ``rank``, ``group``, ``columns`` (the
        region labels) and ``sections`` (``(title, rows)`` pairs, where a row
        is ``(name, values)``). Empty when the file holds no LIKWID data.
    """
    # Collect first, so the columns of each table can be ordered before any
    # cell is placed. HDF5 hands regions back alphabetically; showing the
    # costliest first instead matches how the region table is sorted, so the
    # two tables read together.
    grouped = {}
    for rank, regions in sorted(results.get_likwid_regions().items()):
        if ranks is not None and rank not in ranks:
            continue
        for tag, result in regions.items():
            if not _name_selected(tag, include, exclude):
                continue
            grouped.setdefault((rank, result.group_name), []).append((tag, result))

    for entries in grouped.values():
        entries.sort(
            key=lambda item: (
                -float(np.max(item[1].times)) if len(item[1].times) else 0.0,
                item[0],
            ),
        )

    tables = {}
    for key, entries in grouped.items():
        rank, group_name = key
        for tag, result in entries:
            table = tables.setdefault(
                key,
                {
                    "rank": rank,
                    "group": group_name,
                    "columns": [],
                    "info": {},
                    "events": {},
                    "metrics": {},
                },
            )

            nthreads = len(result.times)
            for thread in range(nthreads):
                cpu = result.cpus[thread] if thread < len(result.cpus) else thread
                # One column per region, unless the region really did span
                # several hardware threads - then name the CPU, rather than
                # inventing an aggregate LIKWID never reported.
                label = tag if nthreads == 1 else f"{tag}@cpu{cpu}"
                table["columns"].append(label)
                column = len(table["columns"]) - 1

                _set_cell(
                    table["info"],
                    "call count",
                    column,
                    result.call_counts[thread],
                )
                _set_cell(table["info"], "runtime [s]", column, result.times[thread])
                # event_labels, not event_names: groups such as MEM_DP program
                # one event per memory channel, so the bare names repeat.
                for name, values in zip(result.event_labels, result.events):
                    _set_cell(table["events"], name, column, values[thread])
                for name, values in zip(result.metric_names, result.metrics):
                    _set_cell(table["metrics"], name, column, values[thread])

    built = []
    for (rank, group), table in sorted(tables.items()):
        width = len(table["columns"])
        built.append(
            {
                "rank": rank,
                "group": group,
                "columns": table["columns"],
                "sections": [
                    ("", _dense(table["info"], width)),
                    ("Events", _dense(table["events"], width)),
                    ("Metrics", _dense(table["metrics"], width)),
                ],
            },
        )
    return built


def _format_counter(value) -> str:
    """Format a counter or metric value for the table.

    Raw event counts are large integers and read far better as such than in
    the exponent notation ``%g`` would pick; derived metrics keep six
    significant digits.
    """
    if value is None:
        return "-"
    value = float(value)
    if value.is_integer() and abs(value) < 1e15:
        return f"{int(value):d}"
    return f"{value:.6g}"


def print_likwid_table(table, title=None, stream=None) -> None:
    """Print one LIKWID counter table from :func:`likwid_tables`."""
    stream = sys.stdout if stream is None else stream

    columns = table["columns"]
    if not columns:
        return

    if title is None:
        title = f"LIKWID counters (rank {table['rank']}"
        title += f", group {table['group']})" if table["group"] else ")"

    sections = [(heading, rows) for heading, rows in table["sections"] if rows]

    _print_heading(title, stream)
    for index, (heading, rows) in enumerate(sections):
        if heading:
            _print_heading(f"  {heading}", stream)
        table_rows = [
            [name, *[_format_counter(value) for value in values]]
            for name, values in rows
        ]
        _print_table(table_rows, ("counter", *columns), stream)
    print(file=stream)


def print_likwid_tables(results, include=None, exclude=None, ranks=None, stream=None):
    """Print every LIKWID counter table a result set exposes.

    A no-op for files recorded without LIKWID, so callers can invoke it
    unconditionally.
    """
    for table in likwid_tables(results, include=include, exclude=exclude, ranks=ranks):
        print_likwid_table(table, stream=stream)


def perf_event_tables(results, include=None, exclude=None, ranks=None) -> list:
    """Build one built-in perf-event counter table per rank.

    These counters are already summed across calls by the collector, so each
    region occupies one row and calls/events occupy columns. Missing events
    use ``-`` rather than being treated as zero.
    """
    tables = []
    for rank, regions in sorted(results.get_perf_events().items()):
        if ranks is not None and rank not in ranks:
            continue
        selected = [
            (name, totals)
            for name, totals in regions.items()
            if _name_selected(name, include, exclude)
        ]
        if not selected:
            continue
        selected.sort(key=lambda item: item[0])
        event_names = sorted(
            {event for _, totals in selected for event in totals.values},
        )
        tables.append(
            {
                "rank": rank,
                "events": event_names,
                "rows": [
                    (
                        name,
                        totals.calls,
                        *[totals.values.get(event) for event in event_names],
                    )
                    for name, totals in selected
                ],
            },
        )
    return tables


def print_perf_event_tables(
    results,
    include=None,
    exclude=None,
    ranks=None,
    stream=None,
):
    """Print every built-in Linux perf-event counter table in ``results``."""
    stream = sys.stdout if stream is None else stream
    for table in perf_event_tables(
        results,
        include=include,
        exclude=exclude,
        ranks=ranks,
    ):
        _print_heading(f"Perf events (rank {table['rank']})", stream)
        _print_table(
            [
                [
                    name,
                    _format_counter(calls),
                    *[_format_counter(value) for value in values],
                ]
                for name, calls, *values in table["rows"]
            ],
            ("region", "calls", *table["events"]),
            stream,
        )
        print(file=stream)


def _format_seconds(value: float) -> str:
    """Format a duration in seconds with a unit that keeps it readable."""
    for scale, unit in ((1.0, "s"), (1e-3, "ms"), (1e-6, "µs")):
        if value >= scale:
            return f"{value / scale:.3f} {unit}"
    return f"{value * 1e9:.0f} ns"


def print_timings(timings: dict, label: str = "", sort="total", stream=None) -> None:
    """Print the live timings of ``ProfileManager.current_timings()`` as a table.

    Parameters
    ----------
    timings : dict
        Region name -> ``{"num_calls", "total", "mean", "min", "max"}`` in
        seconds.
    label : str, optional
        Shown in the title, e.g. ``"timestep 10"``.
    sort : str or None, optional
        Column to sort by, descending, ``"name"``, or None to keep the order.
    stream : file-like, optional
        Where to print; defaults to ``sys.stdout``.
    """
    stream = sys.stdout if stream is None else stream
    title = f"Timings ({label})" if label else "Timings"
    if not timings:
        _print_heading(f"{title}: no regions recorded yet", stream)
        return
    items = list(timings.items())
    if sort == "name":
        items.sort(key=lambda item: item[0])
    elif sort is not None:
        items.sort(key=lambda item: item[1][sort], reverse=True)
    rows = [
        [
            name,
            _format_count(values["num_calls"]),
            _format_seconds(values["total"]),
            _format_seconds(values["mean"]),
            _format_seconds(values["min"]),
            _format_seconds(values["max"]),
        ]
        for name, values in items
    ]
    _print_table(
        rows,
        ["Region", "Calls", "Total", "Mean", "Min", "Max"],
        stream,
        title=title,
        tablefmt=_REGION_TABLE_FORMAT,
        colalign=("left",) + ("right",) * 5,
    )
