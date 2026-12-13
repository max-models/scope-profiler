"""CLI entry point for ``scope-profiler inspect``: summarize a profiling file.

Prints the run metadata in full and a one-line-per-region overview of the
timing data, plus a LIKWID hardware-counter table per rank and event group
when the run recorded any, without producing any plots. The metadata can
also be exported to JSON, either from the CLI (``--export-metadata``) or
with :func:`write_metadata_json`.
"""

import argparse
import glob
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from scope_profiler.profile_io import read_profile, read_profile_summary
from scope_profiler.results import ProfilingResults
from scope_profiler.summary import (
    REGION_TABLE_COLUMNS,
    SORT_KEYS,
    positive_int,
    print_likwid_tables,
    print_perf_event_tables,
    print_region_table,
    region_rows,
    regions_title,
)

# Metadata is printed in these groups, in this order, so the fields that
# identify a run come first and the sprawling environment variables last.
# Anything not listed here still gets printed (see _metadata_sections), so new
# metadata fields never silently disappear from the output.
_RUN_FIELDS = (
    "timestamp",
    "start_time_ns",
    "finalize_time_ns",
    "user",
    "hostname",
    "working_directory",
    "scope_profiler_version",
    "python_version",
)
_SYSTEM_FIELDS = (
    "platform",
    "uname",
    "chip_information",
)
_PARALLELISM_FIELDS = (
    "mpi_size",
    "num_nodes",
    "omp_num_threads",
    "total_cores",
)

_SLURM_PREFIXES = ("SLURM_", "SLURMD_")

# Long values (PATH, LD_LIBRARY_PATH, ...) are clipped unless --full is given.
_DEFAULT_VALUE_WIDTH = 96
_ELLIPSIS = " […]"


def _time_span(results) -> float | None:
    """Wall-clock seconds of the run, or None when nothing was timed."""
    if not any(region.has_timing for region in results.get_regions()):
        return None
    return results.time_span


def _clip(value: str, full: bool) -> str:
    """Shorten an over-long metadata value unless the full text was requested."""
    if full or len(value) <= _DEFAULT_VALUE_WIDTH:
        return value
    return value[: _DEFAULT_VALUE_WIDTH - len(_ELLIPSIS)] + _ELLIPSIS


def _metadata_sections(metadata: dict) -> list:
    """Split metadata into ordered, titled sections.

    Every key is placed in exactly one section; keys that match none of the
    known groups end up under "Other", so the output stays complete as more
    metadata is recorded.
    """
    remaining = dict(metadata)

    def take(names):
        return [(name, remaining.pop(name)) for name in names if name in remaining]

    sections = [
        ("Run", take(_RUN_FIELDS)),
        ("System", take(_SYSTEM_FIELDS)),
        ("Parallelism", take(_PARALLELISM_FIELDS)),
    ]

    # Printed as a grouped summary of its own (see _print_placement), not as
    # a line of JSON blobs under "Other".
    remaining.pop("rank_placement", None)
    modules = remaining.pop("modules", None)

    slurm = sorted(
        (key, remaining.pop(key))
        for key in list(remaining)
        if key.startswith(_SLURM_PREFIXES)
    )
    sections.append(("Slurm", slurm))

    environment = sorted(
        (key, remaining.pop(key)) for key in list(remaining) if key.isupper()
    )
    sections.append(("Environment", environment))
    sections.append(("Other", sorted(remaining.items())))

    return sections, modules


def _print_metadata(metadata: dict, full: bool, stream) -> None:
    """Print the metadata group, one section at a time."""
    if not metadata:
        print("Metadata\n  (none recorded)\n", file=stream)
        return

    sections, modules = _metadata_sections(metadata)
    # Placement has a section of its own (see _print_placement), so it does
    # not set the width of the metadata key column.
    key_width = max(
        (len(str(key)) for key in metadata if key != "rank_placement"),
        default=0,
    )

    print("Metadata", file=stream)
    for title, entries in sections:
        if not entries:
            continue
        print(f"  {title}", file=stream)
        for key, value in entries:
            print(f"    {key:<{key_width}} : {_clip(str(value), full)}", file=stream)

    if modules is not None:
        # `modules` is a list; print one per line rather than as a repr.
        modules = list(modules)
        print(f"  Modules ({len(modules)})", file=stream)
        for module in modules:
            print(f"    {module}", file=stream)
        if not modules:
            print("    (none loaded)", file=stream)
    print(file=stream)


def _print_placement(results, stream) -> None:
    """Print where the ranks ran: ranks per host and NUMA node, and warnings."""
    entries = results.rank_placement
    if not entries:
        return
    from scope_profiler.placement import host_label, number_ranges, placement_report

    report = placement_report(entries)
    print(
        f"Placement ({len(entries)} rank(s) on {len(report['hosts'])} host(s))",
        file=stream,
    )
    for host in report["hosts"]:
        nodes = host["numa"]
        print(
            f"  {host_label(host)}: {len(host['ranks'])} rank(s) "
            f"(ranks {number_ranges(host['ranks'])}), "
            f"{len(nodes) or 'no'} NUMA node(s)",
            file=stream,
        )
        for node, ranks in sorted(nodes.items()):
            print(
                f"    node {node}: {len(ranks)} rank(s) (ranks {number_ranges(ranks)})",
                file=stream,
            )
    for warning in report["warnings"]:
        print(f"  ! {warning}", file=stream)
    print(file=stream)


def _print_region_sources(results, names, stream) -> None:
    """Print the captured call-site source of each region in ``names``.

    An unknown name gets the same "available regions" hint
    :meth:`~scope_profiler.results.ProfilingResults.get_region` would raise,
    printed rather than raised so one bad name in a longer ``--source`` list
    does not stop the rest from printing.
    """
    print(f"Source ({len(names)})", file=stream)
    for name in names:
        if name not in results:
            print(
                f"  {name!r}: no such region. Available regions: "
                f"{results.region_names}",
                file=stream,
            )
            continue
        region = results.get_region(name)
        if not region.has_source or region.source_text is None:
            print(f"  {name}: source not captured", file=stream)
            continue
        print(f"  {name}  ({region.source_file}:{region.source_lineno})", file=stream)
        for line in region.source_text.rstrip("\n").splitlines():
            print(f"    {line}", file=stream)
    print(file=stream)


#: A region whose average call is shorter than this many begin/end pairs is
#: flagged: the profiler's own cost is then more than ~1/SHORT_CALL_FACTOR of
#: what it reports.
SHORT_CALL_FACTOR = 20

#: A region whose calls cost the profiler more than this fraction of the wall
#: clock (per rank) is flagged: the regions enclosing it are inflated by that
#: much.
INFLATION_FRACTION = 0.01


def overhead_report(results, rows=None) -> dict | None:
    """Estimate what the profiler's own begin/end pairs cost a run.

    Needs the cost of one pair, which the native (C/C++) profiler measures
    and stores as ``profiler_overhead_ns`` in the run metadata.

    Parameters
    ----------
    results : ProfilingResults
        The run.
    rows : list of dict, optional
        Region rows as :func:`~scope_profiler.summary.region_rows` builds them
        (default: every region).

    Returns
    -------
    dict or None
        None when the run did not record its overhead. Otherwise
        ``overhead_ns`` (one pair), ``calls``, ``overhead_s`` (per rank, on
        average), ``fraction`` (of the wall clock, when known) and ``flagged``:
        the regions whose calls are too short to time well (``"short"``:
        average below :data:`SHORT_CALL_FACTOR` pairs) or too many (``"many"``:
        their pairs cost more than :data:`INFLATION_FRACTION` of the wall
        clock, which the regions around them absorb), each with ``name``,
        ``calls``, ``avg``, ``overhead_s`` and ``reasons``.
    """
    try:
        overhead_ns = float(results.metadata.get("profiler_overhead_ns", -1.0))
    except (TypeError, ValueError):
        return None
    if not overhead_ns > 0:
        return None
    if rows is None:
        rows = region_rows(results)
    num_ranks = max(int(results.num_ranks or 1), 1)
    span = _time_span(results)
    calls = sum(int(row["calls"] or 0) for row in rows)
    overhead_s = calls * overhead_ns / 1e9 / num_ranks
    flagged = []
    for row in rows:
        row_calls = int(row["calls"] or 0)
        if not row_calls:
            continue
        row_overhead = row_calls * overhead_ns / 1e9 / num_ranks
        reasons = []
        if (
            row["avg"] is not None
            and row["avg"] * 1e9 < SHORT_CALL_FACTOR * overhead_ns
        ):
            reasons.append("short")
        if span and row_overhead > INFLATION_FRACTION * span:
            reasons.append("many")
        if reasons:
            flagged.append(
                {
                    "name": row["name"],
                    "calls": row_calls,
                    "avg": row["avg"],
                    "overhead_s": row_overhead,
                    "reasons": reasons,
                },
            )
    flagged.sort(key=lambda item: item["overhead_s"], reverse=True)
    return {
        "overhead_ns": overhead_ns,
        "calls": calls,
        "overhead_s": overhead_s,
        "fraction": overhead_s / span if span else None,
        "flagged": flagged,
    }


def _print_overhead(report: dict, stream) -> None:
    """Print :func:`overhead_report`'s estimate under the region table."""
    line = (
        f"Profiler overhead: {report['overhead_ns']:.1f} ns per begin/end pair, "
        f"{report['calls']} calls, ~{report['overhead_s']:.3g} s per rank"
    )
    if report["fraction"] is not None:
        line += f" ({100 * report['fraction']:.2g}% of the wall clock)"
    print(line, file=stream)
    for item in report["flagged"]:
        notes = []
        if "short" in item["reasons"]:
            notes.append(
                f"calls of {item['avg'] * 1e9:.0f} ns average are under "
                f"{SHORT_CALL_FACTOR}x the overhead"
            )
        if "many" in item["reasons"]:
            notes.append(
                f"its {item['calls']} calls add ~{item['overhead_s']:.3g} s to "
                "the regions around it"
            )
        print(f"  ! {item['name']}: {'; '.join(notes)}", file=stream)
    if report["flagged"]:
        print(
            "  Turn such regions off, pause them, or keep only their statistics "
            "(see the C/C++ guide, 'Hot loops').",
            file=stream,
        )
    print(file=stream)


def inspect_file(
    file_path,
    include=None,
    exclude=None,
    ranks=None,
    sort: str = "start",
    show_metadata: bool = True,
    show_regions: bool = True,
    full: bool = False,
    source: list | None = None,
    columns=None,
    percentage_mode: str = "coverage",
    top: int | None = None,
    stream=None,
) -> None:
    """Print a summary of one profiling HDF5 file.

    Parameters
    ----------
    file_path : str or Path
        Merged profiling file to inspect.
    include, exclude : list of str or str, optional
        Regex patterns selecting which regions to report.
    ranks : list of int, optional
        Restrict the region statistics to these ranks (default: all).
    sort : str, optional
        Region ordering: one of ``total``, ``calls``, ``avg``, ``max`` (all
        descending) or ``name`` (alphabetical). Default: ``total``.
    show_metadata, show_regions : bool, optional
        Sections to print (both default to True).
    full : bool, optional
        Print long metadata values in full instead of clipping them.
    source : list of str, optional
        Region names to print the captured call-site source of (the ``with``
        block or decorated function that defines each region - see
        ``ProfileManager.profile_region`` and issue #161). Printed after the
        region table, regardless of ``include``/``exclude``.
    columns : list of str or str, optional
        Region summary columns to print. Defaults to ``region``, ``calls``,
        ``percent``, ``total`` and ``avg``.
    percentage_mode : {"coverage", "exclusive"}, optional
        Quantity used for ``% session``. Defaults to wall-clock coverage.
    top : int, optional
        Print only the first ``top`` regions in ``sort`` order (default: all).
    stream : file-like, optional
        Where to write (default: stdout).
    """
    stream = sys.stdout if stream is None else stream
    # Region tables preserve the event-derived call-tree hierarchy. Metadata
    # and source-only inspection needs no event data and uses the compact path.
    results = (
        read_profile(file_path)
        if show_regions
        else read_profile_summary(
            file_path,
            include_likwid=False,
            include_line_profile=False,
        )
    )

    path = Path(results.file_path)
    size_mb = path.stat().st_size / 1024**2
    span = _time_span(results)
    headline = (
        f"{results.num_ranks} rank(s), {len(results.get_regions())} region(s), "
        f"{size_mb:.2f} MiB"
    )
    if span is not None:
        headline += f", {span:.6g} s wall clock"
    if results.total_time is not None:
        headline += f", {results.total_time:.6g} s total (setup to finalize)"

    print("=" * 78, file=stream)
    if results.label is not None:
        print(f"{results.label} - {path}", file=stream)
    else:
        print(path, file=stream)
    print(headline, file=stream)
    print("=" * 78 + "\n", file=stream)

    if show_metadata:
        _print_metadata(results.metadata, full=full, stream=stream)
        _print_placement(results, stream)

    if show_regions:
        rows = region_rows(
            results,
            include=include,
            exclude=exclude,
            ranks=ranks,
            sort=sort,
            percentage_mode=percentage_mode,
        )
        print_region_table(
            rows[:top] if top else rows,
            title=regions_title(rows, top),
            stream=stream,
            total_time=results.total_time,
            columns=columns,
            percentage_mode=percentage_mode,
            file_path=path,
        )
        print_likwid_tables(
            results,
            include=include,
            exclude=exclude,
            ranks=ranks,
            stream=stream,
        )
        print_perf_event_tables(
            results,
            include=include,
            exclude=exclude,
            ranks=ranks,
            stream=stream,
        )

        report = overhead_report(results, rows)
        if report is not None:
            _print_overhead(report, stream)

    if source:
        _print_region_sources(results, source, stream)


def _json_safe(value):
    """Convert a metadata value into something ``json.dump`` accepts.

    Values read back from HDF5 arrive as numpy scalars and arrays, which the
    JSON encoder rejects.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _json_default(value):
    """``json.dumps`` fallback for the numpy values and paths in a payload."""
    if isinstance(value, (np.generic, np.ndarray, bytes)):
        return _json_safe(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def print_json(payload, stream=None) -> None:
    """Print a payload of the MCP tools (``--json`` of the CLI) as JSON."""
    stream = sys.stdout if stream is None else stream
    print(json.dumps(payload, indent=2, default=_json_default), file=stream)


def collect_file_metadata(
    profiling_data: ProfilingResults | str | Path | Sequence,
) -> dict:
    """Collect the run metadata of one or more profiling files.

    Parameters
    ----------
    profiling_data : ProfilingResults, path, or sequence of either
        Files to read the metadata from.

    Returns
    -------
    dict
        ``{"files": [{"file_path": ..., "num_ranks": ..., "metadata": {...}}]}``,
        matching the envelope used by
        :func:`~scope_profiler.plotting_scripts.collect_region_statistics`, so
        a single document can describe several runs.
    """
    if isinstance(profiling_data, (ProfilingResults, str, Path)):
        profiling_data = [profiling_data]

    files = []
    for item in profiling_data:
        results = (
            item
            if isinstance(item, ProfilingResults)
            else read_profile_summary(
                item,
                include_likwid=False,
                include_line_profile=False,
            )
        )
        files.append(
            {
                "file_path": str(Path(results.file_path).resolve()),
                "num_ranks": results.num_ranks,
                "metadata": {
                    key: _json_safe(value) for key, value in results.metadata.items()
                },
            },
        )

    return {"files": files}


def write_metadata_json(
    profiling_data: ProfilingResults | str | Path | Sequence,
    filepath: str | Path,
) -> dict:
    """Write the run metadata of one or more profiling files to JSON.

    Parameters
    ----------
    profiling_data : ProfilingResults, path, or sequence of either
        Files to read the metadata from.
    filepath : str or Path
        Destination JSON file. Parent directories are created as needed.

    Returns
    -------
    dict
        The payload that was written (see :func:`collect_file_metadata`).
    """
    payload = collect_file_metadata(profiling_data)

    output_path = Path(filepath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    return payload


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``scope-profiler inspect``."""
    parser = argparse.ArgumentParser(
        prog="scope-profiler inspect",
        description="Print the metadata and region statistics of profiling files.",
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Paths or glob patterns for profiling_data.h5 files",
    )
    parser.add_argument(
        "--include",
        nargs="+",
        help="Only report regions whose name matches these regex patterns",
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
        "--sort",
        choices=SORT_KEYS,
        default="start",
        help="Order regions by this column (default: start)",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        choices=REGION_TABLE_COLUMNS,
        help="Region table columns to print (default: region calls percent total avg)",
    )
    parser.add_argument(
        "--percentage-mode",
        choices=("coverage", "exclusive"),
        default="coverage",
        help="How to calculate %% session (default: coverage)",
    )
    parser.add_argument(
        "--top",
        type=positive_int,
        metavar="N",
        help="Print only the first N regions in --sort order, e.g. --sort total --top 10",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print the summary as JSON (the MCP inspect_profile payload): "
            "one object for one path, a list for several paths or a glob"
        ),
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Print long metadata values (PATH, LD_LIBRARY_PATH, ...) in full",
    )
    parser.add_argument(
        "--source",
        nargs="+",
        metavar="NAME",
        help=(
            "Print the captured call-site source (the 'with' block or "
            "decorated function that defines it) of these regions"
        ),
    )
    parser.add_argument(
        "--export-metadata",
        metavar="PATH",
        help="Also write the metadata of every inspected file to this JSON file",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress the printed summary (useful with --export-metadata)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--metadata-only",
        action="store_true",
        help="Print only the metadata section",
    )
    group.add_argument(
        "--regions-only",
        action="store_true",
        help="Print only the region statistics",
    )
    return parser


def main(argv: list | None = None):
    """Entry point for ``scope-profiler inspect``."""
    from scope_profiler.post_processing import expand_file_patterns, parse_ranks

    parser = build_parser()
    args = parser.parse_args(argv)
    files = expand_file_patterns(args.files, parser)

    ranks = None
    if args.ranks:
        ranks = sorted({rank for spec in args.ranks for rank in parse_ranks(spec)})

    if args.json:
        from scope_profiler.mcp_server.tools import inspect_profile

        payloads = [
            inspect_profile(
                str(file_path),
                include=args.include,
                exclude=args.exclude,
                ranks=ranks,
                sort=args.sort,
                top_n=args.top,
                full_metadata=args.full,
            )
            for file_path in files
        ]
        # A list whenever the arguments could name several files, so the shape
        # does not depend on how many files a glob happens to match.
        single = len(args.files) == 1 and not glob.has_magic(args.files[0])
        print_json(payloads[0] if single else payloads)
        if args.export_metadata:
            write_metadata_json(files, args.export_metadata)
        return

    printed = 0
    for file_path in files:
        if args.quiet:
            continue
        if printed:
            print(file=sys.stdout)
        inspect_file(
            file_path,
            include=args.include,
            exclude=args.exclude,
            ranks=ranks,
            sort=args.sort,
            show_metadata=not args.regions_only,
            show_regions=not args.metadata_only,
            full=args.full,
            source=args.source,
            columns=args.columns,
            percentage_mode=args.percentage_mode,
            top=args.top,
        )
        printed += 1

    if args.export_metadata:
        write_metadata_json(files, args.export_metadata)
        print(f"Metadata written to {args.export_metadata}", file=sys.stdout)
