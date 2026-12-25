"""CLI entry point for ``scope-profiler diff``: compare two profiling files.

Aligns region statistics between two merged HDF5 profiling files by region
name and reports the change in one metric (default: total duration), so a
regression - or an improvement - between two runs (two commits, two
configs, two job sizes) shows up as a single table instead of two separate
``inspect`` runs a human has to cross-reference by eye.
"""

import argparse
import sys

import numpy as np

from scope_profiler.inspection import print_json
from scope_profiler.profile_io import read_profile, read_profile_summary
from scope_profiler.results import ProfilingResults
from scope_profiler.summary import (
    _REGION_TABLE_FORMAT,
    _print_table,
    gpu_timing_warnings,
    positive_int,
    region_row,
    region_rows,
    regions_title,
)

METRICS = (
    "gpu_total",
    "gpu_avg",
    "total",
    "avg",
    "min",
    "max",
    "p50",
    "p95",
    "p99",
    "imbalance",
    "call_spread",
    "calls",
    "per_work",
)
_SUMMARY_METRICS = {
    "gpu_total",
    "gpu_avg",
    "total",
    "avg",
    "min",
    "max",
    "imbalance",
    "call_spread",
    "calls",
}
SORT_KEYS = ("delta", "pct", "name")

_METRIC_LABELS = {
    "gpu_total": "gpu total [s]",
    "gpu_avg": "gpu avg [s]",
    "total": "total [s]",
    "avg": "avg [s]",
    "min": "min [s]",
    "max": "max [s]",
    "p50": "p50 [s]",
    "p95": "p95 [s]",
    "p99": "p99 [s]",
    "imbalance": "imbalance [%]",
    "call_spread": "call spread [%]",
    "calls": "calls",
    "per_work": "time/work [s]",
}


def _runs(results) -> list:
    """One result set, or a sequence of repeated runs, as a list of runs."""
    return list(results) if isinstance(results, (list, tuple)) else [results]


def _region_values(runs, include, exclude, ranks, metric) -> dict:
    """The metric's value in every run that timed the region, by region name."""
    values: dict = {}
    for results in runs:
        for region in results.get_regions(include=include, exclude=exclude):
            row = region_row(region, ranks)
            if row[metric] is not None:
                values.setdefault(row["name"], []).append(row[metric])
    return values


def _mean_and_error(values):
    """Mean of the runs and its standard error (None from a single run)."""
    if values is None:
        return None, None
    if len(values) == 1:
        return values[0], None
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values)))


def _noise(error_a, error_b) -> float | None:
    """Two standard errors of ``b - a``: the band a change must leave to count.

    Only known when both sides have repeated runs.
    """
    if error_a is None or error_b is None:
        return None
    return 2 * float(np.hypot(error_a, error_b))


def diff_rows(
    results_a,
    results_b,
    include=None,
    exclude=None,
    ranks=None,
    metric: str = "total",
    sort: str = "delta",
    threshold: float | None = None,
) -> list:
    """Build one comparison row per region present in either result set.

    Parameters
    ----------
    results_a, results_b : ProfilingResults or sequence of ProfilingResults
        The "before" (``a``) and "after" (``b``) runs. A sequence is repeated
        runs of the same case: each region is compared by the mean over the
        runs that timed it, and the run-to-run spread gives the noise band.
    include, exclude : list of str or str, optional
        Regex patterns selecting which regions to compare, matched as in
        :func:`~scope_profiler.summary.region_rows`.
    ranks : list of int, optional
        Restrict the statistics to these ranks (default: all).
    metric : str, optional
        Which per-region statistic to compare: one of :data:`METRICS`
        (default: ``total``).
    sort : str, optional
        One of :data:`SORT_KEYS`: ``delta`` and ``pct`` sort by descending
        magnitude of change (default: ``delta``), ``name`` alphabetically.
    threshold : float, optional
        Drop regions whose absolute percent change is below this many
        percent. Regions that only appear in one file always pass, since
        there is no baseline to compute a percentage against.

    Returns
    -------
    list of dict
        Each entry has ``name``, ``a``, ``b`` (the metric's value, or mean over
        the runs, in each side, or None when the region is missing - or timed
        no calls on the selected ranks - there), ``delta`` (``b - a``,
        treating a missing side as 0), ``pct`` (percent change, or None when
        ``a`` is None or 0), ``noise`` (two standard errors of ``delta``, None
        unless both sides have repeated runs) and ``significant`` (whether
        ``|delta|`` exceeds ``noise``; None without a noise estimate).
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    if sort not in SORT_KEYS:
        raise ValueError(f"sort must be one of {SORT_KEYS}, got {sort!r}")

    values_a = _region_values(_runs(results_a), include, exclude, ranks, metric)
    values_b = _region_values(_runs(results_b), include, exclude, ranks, metric)

    rows = []
    for name in sorted(set(values_a) | set(values_b)):
        a, error_a = _mean_and_error(values_a.get(name))
        b, error_b = _mean_and_error(values_b.get(name))

        delta = (b or 0) - (a or 0)
        pct = (delta / a * 100) if a else None

        if threshold is not None and pct is not None and abs(pct) < threshold:
            continue

        noise = _noise(error_a, error_b) if a is not None and b is not None else None
        significant = None if noise is None else abs(delta) > noise
        rows.append(
            {
                "name": name,
                "a": a,
                "b": b,
                "delta": delta,
                "pct": pct,
                "noise": noise,
                "significant": significant,
            },
        )

    # Sort by name first so the stable sort below breaks ties alphabetically,
    # as region_rows() does.
    rows.sort(key=lambda row: row["name"])
    if sort != "name":
        rows.sort(
            key=lambda row: abs(row[sort]) if row[sort] is not None else -1,
            reverse=True,
        )
    return rows


def overall_change(results_a, results_b) -> dict:
    """Compare the whole runs: total time from ``setup()`` to ``finalize()``.

    ``results_a`` and ``results_b`` are result sets, or sequences of repeated
    runs compared by their mean total time.

    Returns
    -------
    dict
        ``absolute_diff_seconds`` (``b - a``), ``relative_change_pct``,
        ``speedup`` (``a / b``, above 1 when ``b`` is faster), ``faster``
        (whether ``b`` took less time), ``noise_seconds`` (two standard errors
        of the difference, None unless both sides have repeated runs) and
        ``significant`` (whether the difference exceeds it). All are None when
        a file lacks the total time (an older file, or a run not set up by
        ``setup()``/``session()``).
    """
    change = {
        "absolute_diff_seconds": None,
        "relative_change_pct": None,
        "speedup": None,
        "faster": None,
        "noise_seconds": None,
        "significant": None,
    }
    totals_a = [results.total_time for results in _runs(results_a)]
    totals_b = [results.total_time for results in _runs(results_b)]
    if None in totals_a or None in totals_b:
        return change
    total_a, error_a = _mean_and_error(totals_a)
    total_b, error_b = _mean_and_error(totals_b)
    noise = _noise(error_a, error_b)
    change["absolute_diff_seconds"] = total_b - total_a
    change["relative_change_pct"] = (
        (total_b - total_a) / total_a * 100 if total_a else None
    )
    change["speedup"] = total_a / total_b if total_b else None
    change["faster"] = total_b < total_a
    change["noise_seconds"] = noise
    change["significant"] = None if noise is None else abs(total_b - total_a) > noise
    return change


def _format_pct(value) -> str:
    """Format a signed percent change, or a dash when there is no baseline."""
    if value is None:
        return "-"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.4g}%"


def format_overall_change(change: dict) -> str:
    """One line for :func:`overall_change`, e.g. ``b is 1.25x faster than a``."""
    if change["faster"] is None:
        return "Overall: no total run time in one of the files"
    diff = change["absolute_diff_seconds"]
    if diff == 0:
        return "Overall: same total time"
    details = f"{diff:+.6g} s"
    if change["relative_change_pct"] is not None:
        details = f"{_format_pct(change['relative_change_pct'])}, {details}"
    if change.get("noise_seconds") is not None:
        side = "beyond" if change["significant"] else "within"
        details += f", {side} the noise of ±{change['noise_seconds']:.3g} s"
    speedup = change["speedup"]
    if change["faster"]:
        return f"Overall: b is {speedup:.3g}x faster than a ({details})"
    if speedup:
        return f"Overall: b is {1 / speedup:.3g}x slower than a ({details})"
    return f"Overall: b is slower than a ({details})"


def _format_value(value, metric) -> str:
    """Format one side's metric value, or a dash when the region is absent."""
    if value is None:
        return "-"
    return str(int(value)) if metric == "calls" else f"{value:.6g}"


def _format_delta(value, metric) -> str:
    """Format a signed delta, always showing the sign for readability."""
    if value is None:
        return "-"
    sign = "+" if value >= 0 else ""
    return f"{sign}{int(value)}" if metric == "calls" else f"{sign}{value:.6g}"


def print_diff_table(
    rows,
    metric: str = "total",
    title=None,
    stream=None,
    top: int | None = None,
) -> None:
    """Print the aligned region comparison table built by :func:`diff_rows`.

    ``top`` keeps only the first ``top`` rows (default: all).
    """
    stream = sys.stdout if stream is None else stream
    rows = rows[:top] if top else rows
    label = _METRIC_LABELS[metric]

    if title:
        print(title, file=stream)
    if not rows:
        print("  (no regions to compare)", file=stream)
        return

    with_noise = any(row.get("noise") is not None for row in rows)
    columns = (
        ("name", "region"),
        ("a", f"{label} (a)"),
        ("b", f"{label} (b)"),
        ("delta", "delta"),
        ("pct", "delta [%]"),
        *((("noise", "noise"),) if with_noise else ()),
    )
    formatted = [
        {
            "name": row["name"],
            "a": _format_value(row["a"], metric),
            "b": _format_value(row["b"], metric),
            "delta": _format_delta(row["delta"], metric),
            # "~": the change is within the run-to-run noise
            "pct": _format_pct(row["pct"])
            + (" ~" if row.get("significant") is False else ""),
            "noise": "-"
            if row.get("noise") is None
            else f"±{_format_value(row['noise'], metric)}",
        }
        for row in rows
    ]

    table_rows = [[row[key] for key, _ in columns] for row in formatted]
    _print_table(
        table_rows,
        [header for _, header in columns],
        stream,
        tablefmt=_REGION_TABLE_FORMAT,
    )

    only_a = [row["name"] for row in rows if row["b"] is None]
    only_b = [row["name"] for row in rows if row["a"] is None]
    if only_a:
        print(f"\n  Only in a: {', '.join(only_a)}", file=stream)
    if only_b:
        print(f"  Only in b: {', '.join(only_b)}", file=stream)
    if with_noise:
        print(
            "\n  noise: two standard errors of the delta over the repeated runs; "
            "~ marks a change within it",
            file=stream,
        )
    print(file=stream)


def _read_for_metric(file_path, metric: str) -> ProfilingResults:
    """Read only the summary when ``metric`` needs no per-call durations."""
    if metric in _SUMMARY_METRICS:
        return read_profile_summary(
            file_path,
            include_likwid=False,
            include_line_profile=False,
        )
    return read_profile(file_path)


def _read_runs(files, metric: str) -> list:
    """Read one file, or each of a sequence of repeated runs, for ``metric``."""
    paths = files if isinstance(files, (list, tuple)) else [files]
    return [_read_for_metric(path, metric) for path in paths]


def _runs_title(runs) -> str:
    """The title of one run, or of the first of several and their count."""
    if len(runs) == 1:
        return runs[0].default_title()
    return f"{runs[0].default_title()} and {len(runs) - 1} more run(s)"


def diff_files(
    file_a,
    file_b,
    include=None,
    exclude=None,
    ranks=None,
    metric: str = "total",
    sort: str = "delta",
    threshold: float | None = None,
    top: int | None = None,
    stream=None,
) -> None:
    """Print a region-by-region comparison of two profiling HDF5 files.

    Parameters
    ----------
    file_a, file_b : str or Path, or a sequence of them
        The "before" and "after" merged profiling files; a sequence is
        repeated runs of the same case (see :func:`diff_rows`).
    include, exclude, ranks, metric, sort, threshold
        See :func:`diff_rows`.
    top : int, optional
        Print only the first ``top`` regions in ``sort`` order (default: all).
    stream : file-like, optional
        Where to write (default: stdout).
    """
    stream = sys.stdout if stream is None else stream
    results_a = _read_runs(file_a, metric)
    results_b = _read_runs(file_b, metric)

    print("=" * 78, file=stream)
    print(f"a: {_runs_title(results_a)}", file=stream)
    print(f"b: {_runs_title(results_b)}", file=stream)
    print(format_overall_change(overall_change(results_a, results_b)), file=stream)
    print("=" * 78 + "\n", file=stream)

    for label, runs in (("a", results_a), ("b", results_b)):
        for warning in gpu_timing_warnings(
            region_rows(runs[0], include=include, exclude=exclude, ranks=ranks)
        ):
            print(f"{label}: {warning}", file=stream)

    rows = diff_rows(
        results_a,
        results_b,
        include=include,
        exclude=exclude,
        ranks=ranks,
        metric=metric,
        sort=sort,
        threshold=threshold,
    )
    print_diff_table(
        rows,
        metric=metric,
        title=regions_title(rows, top),
        stream=stream,
        top=top,
    )


def check_rows(
    results_a: ProfilingResults,
    results_b: ProfilingResults,
    max_regression: float = 0.0,
    include=None,
    exclude=None,
    ranks=None,
    metric: str = "total",
    fail_on_new: bool = False,
) -> list:
    """Return rows that violate a performance regression budget.

    ``max_regression`` is a percentage. New regions have no meaningful
    percentage baseline and are only failures when ``fail_on_new`` is true.
    With repeated runs on both sides, a change within the run-to-run noise
    (see :func:`diff_rows`) is not a violation.
    """
    if max_regression < 0:
        raise ValueError("max_regression must be non-negative")
    rows = diff_rows(
        results_a,
        results_b,
        include=include,
        exclude=exclude,
        ranks=ranks,
        metric=metric,
        sort="pct",
    )
    return [
        row
        for row in rows
        if (
            row["pct"] is not None
            and row["pct"] > max_regression
            and row["significant"] is not False
        )
        or (row["pct"] is None and row["a"] is None and fail_on_new)
    ]


def check_files(
    file_a,
    file_b,
    max_regression: float = 0.0,
    include=None,
    exclude=None,
    ranks=None,
    metric: str = "total",
    fail_on_new: bool = False,
    top: int | None = None,
    stream=None,
) -> int:
    """Print a CI regression report and return 0 for pass, 1 for failure.

    ``top`` shortens the printed table to the regions with the largest percent
    change; every budget violation is still listed and counted.
    """
    stream = sys.stdout if stream is None else stream
    results_a = _read_runs(file_a, metric)
    results_b = _read_runs(file_b, metric)
    failures = check_rows(
        results_a,
        results_b,
        max_regression=max_regression,
        include=include,
        exclude=exclude,
        ranks=ranks,
        metric=metric,
        fail_on_new=fail_on_new,
    )
    all_rows = diff_rows(
        results_a,
        results_b,
        include=include,
        exclude=exclude,
        ranks=ranks,
        metric=metric,
        sort="pct",
    )
    print(f"Baseline: {_runs_title(results_a)}", file=stream)
    print(f"Candidate: {_runs_title(results_b)}", file=stream)
    print(format_overall_change(overall_change(results_a, results_b)), file=stream)
    print(
        f"Regression budget: +{max_regression:g}% ({metric})",
        file=stream,
    )
    print_diff_table(
        all_rows,
        metric=metric,
        title=f"Regression check: {'FAIL' if failures else 'PASS'}",
        stream=stream,
        top=top,
    )
    if failures:
        print(
            "Budget violations: " + ", ".join(row["name"] for row in failures),
            file=stream,
        )
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``scope-profiler diff``."""
    parser = argparse.ArgumentParser(
        prog="scope-profiler diff",
        description="Compare region statistics between two profiling files.",
    )
    parser.add_argument(
        "file_a",
        help="Baseline profiling_data.h5 ('a'), or a glob of repeated runs",
    )
    parser.add_argument(
        "file_b",
        help="Comparison profiling_data.h5 ('b'), or a glob of repeated runs",
    )
    parser.add_argument(
        "--include",
        nargs="+",
        help="Only compare regions whose name matches these regex patterns",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        help="Skip regions whose name matches these regex patterns",
    )
    parser.add_argument(
        "--ranks",
        nargs="+",
        help="Restrict region statistics to these ranks, e.g. 0 2 or 0-3",
    )
    parser.add_argument(
        "--metric",
        choices=METRICS,
        default="total",
        help="Statistic to compare (default: total)",
    )
    parser.add_argument(
        "--sort",
        choices=SORT_KEYS,
        default="delta",
        help="Order regions by descending |delta| (default), |delta %%| or name",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        metavar="PCT",
        help="Only show regions whose absolute percent change is at least this",
    )
    parser.add_argument(
        "--top",
        type=positive_int,
        metavar="N",
        help="Print only the first N regions in --sort order",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print the comparison as JSON (the MCP compare_profiles payload); "
            "regressions/improvements are the changes beyond --threshold (default 0)"
        ),
    )
    return parser


def build_check_parser() -> argparse.ArgumentParser:
    """Build the parser for ``scope-profiler check``."""
    parser = argparse.ArgumentParser(
        prog="scope-profiler check",
        description="Fail when a profiling candidate exceeds a regression budget.",
    )
    parser.add_argument(
        "file_a",
        help="Baseline profiling_data.h5, or a glob of repeated runs",
    )
    parser.add_argument(
        "file_b",
        help="Candidate profiling_data.h5, or a glob of repeated runs",
    )
    parser.add_argument(
        "--max-regression",
        type=float,
        default=0.0,
        metavar="PCT",
        help="Maximum allowed increase in percent (default: 0)",
    )
    parser.add_argument("--include", nargs="+", help="Only check matching regions")
    parser.add_argument("--exclude", nargs="+", help="Skip matching regions")
    parser.add_argument("--ranks", nargs="+", help="Restrict statistics to ranks")
    parser.add_argument("--metric", choices=METRICS, default="total")
    parser.add_argument(
        "--fail-on-new",
        action="store_true",
        help="Treat regions absent from the baseline as failures",
    )
    parser.add_argument(
        "--top",
        type=positive_int,
        metavar="N",
        help="Print only the N regions with the largest change (all are checked)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the result as JSON: the compare_profiles payload plus the verdict",
    )
    return parser


def _expand_runs(args, parser) -> None:
    """Expand a glob in ``file_a``/``file_b`` into the list of repeated runs."""
    from scope_profiler.post_processing import expand_file_patterns

    args.file_a = expand_file_patterns([args.file_a], parser)
    args.file_b = expand_file_patterns([args.file_b], parser)


def _compare_payload(args, ranks, threshold: float) -> dict:
    """The MCP ``compare_profiles`` payload for the parsed CLI arguments."""
    from scope_profiler.mcp_server.tools import compare_profiles

    return compare_profiles(
        args.file_a,
        args.file_b,
        include=args.include,
        exclude=args.exclude,
        ranks=ranks,
        metric=args.metric,
        threshold_pct=threshold,
        top_n=args.top,
    )


def main(argv: list | None = None):
    """Entry point for ``scope-profiler diff``."""
    from scope_profiler.post_processing import parse_ranks

    parser = build_parser()
    args = parser.parse_args(argv)
    _expand_runs(args, parser)

    ranks = None
    if args.ranks:
        ranks = sorted({rank for spec in args.ranks for rank in parse_ranks(spec)})

    if args.json:
        print_json(
            _compare_payload(
                args,
                ranks,
                threshold=args.threshold or 0.0,
            ),
        )
        return 0

    diff_files(
        args.file_a,
        args.file_b,
        include=args.include,
        exclude=args.exclude,
        ranks=ranks,
        metric=args.metric,
        sort=args.sort,
        threshold=args.threshold,
        top=args.top,
    )
    return 0


def check_main(argv: list | None = None):
    """Entry point for ``scope-profiler check``."""
    from scope_profiler.post_processing import parse_ranks

    parser = build_check_parser()
    args = parser.parse_args(argv)
    _expand_runs(args, parser)
    ranks = None
    if args.ranks:
        ranks = sorted({rank for spec in args.ranks for rank in parse_ranks(spec)})
    if args.json:
        payload = _compare_payload(args, ranks, threshold=args.max_regression)
        failures = check_rows(
            _read_runs(args.file_a, args.metric),
            _read_runs(args.file_b, args.metric),
            max_regression=args.max_regression,
            include=args.include,
            exclude=args.exclude,
            ranks=ranks,
            metric=args.metric,
            fail_on_new=args.fail_on_new,
        )
        payload["check"] = {
            "passed": not failures,
            "max_regression_pct": args.max_regression,
            "fail_on_new": args.fail_on_new,
            "violations": [row["name"] for row in failures],
        }
        print_json(payload)
        return 1 if failures else 0
    return check_files(
        args.file_a,
        args.file_b,
        max_regression=args.max_regression,
        include=args.include,
        exclude=args.exclude,
        ranks=ranks,
        metric=args.metric,
        fail_on_new=args.fail_on_new,
        top=args.top,
    )
