"""Command-line entry point: ``scope-profiler <command> ...``.

Also runnable as ``python -m scope_profiler <command> ...``.

Every subcommand that takes a profile reads an HDF5 file or a JSON one
(:mod:`scope_profiler.json_export`) interchangeably; the format is chosen by
the file name.

The subcommands:

- ``scope-profiler run script.py [args...]`` - activates explicit
  ``scope_profiler.profile`` and ``scope_profiler.region`` instrumentation in
  a script without requiring an in-source session. Pass ``--recursive`` for
  function-call tracing similar to ``python -m cProfile``; add ``--all`` to
  include standard-library and installed-package calls. The
  extension of ``-o`` picks the output format: HDF5 by default, a JSON
  profile for ``.json``/``.json.gz``, a rendered report for ``.html``.
- ``scope-profiler plot <kind> file.h5 [...]`` - reads merged HDF5 profiling
  output and renders Gantt/flame/duration/speedup charts. See
  ``scope_profiler.post_processing`` for its full set of options.
- ``scope-profiler export <kind> file.h5 [...]`` - writes plot data,
  cProfile/pstats files, speedscope or Chrome Trace JSON, or the whole run as
  a JSON profile,
  without rendering charts.
- ``scope-profiler inspect file.h5 [...]`` - prints the run metadata and a
  per-region statistics table (including LIKWID hardware counters, when the
  run recorded any) for merged HDF5 profiling output, without producing any
  plots. See ``scope_profiler.inspection``.
- ``scope-profiler report file.h5 -o report.html`` - writes a standalone HTML
  summary with metadata and per-region timing statistics.
- ``scope-profiler catalogue a.html b.html -o catalogue.html`` - writes an
  index page linking several generated HTML reports.
- ``scope-profiler site catalogue.yaml -o docs`` - writes the pages and chart
  data of a profiling catalogue into an Astro/Starlight project.
- ``scope-profiler tui file.h5`` - opens an interactive Textual browser for
  metadata, region statistics, per-rank calls, LIKWID counters and the raw
  HDF5 tree.
- ``scope-profiler line-profile file.h5 [...]`` - prints persisted
  line-profiler timings from an HDF5 profile.
- ``scope-profiler diff a.h5 b.h5`` - compares region statistics between two
  merged HDF5 profiling files, region by region, so a regression (or
  improvement) between two runs shows up in one table. See
  ``scope_profiler.diff``.
- ``scope-profiler tags`` - lists the opt-in region tags of the installed
  packages (found through the ``scope_profiler.opt_in_tags`` entry points, or
  ``--import MODULE``) and the regions behind each, i.e. what
  ``--enable-tag`` can switch on. See ``scope_profiler.tags_cli``.
- ``scope-profiler check a.h5 b.h5`` - applies a regression budget and
  returns a CI-friendly exit code.
- ``scope-profiler benchmark run config.toml`` - runs a repeatable benchmark
  with a correctness gate and writes a JSON manifest.
- ``scope-profiler benchmark compare baseline.json candidate.json`` - makes a
  median-based keep/reject decision for an AI agent or CI.
- ``scope-profiler jobs run case.toml`` - launches a profiling case at
  several rank counts, locally or through SLURM, and packages each run
  (profiles, results, metadata) as it finishes; ``jobs sweep`` runs many
  cases from one process and ``jobs upload`` pushes a packaged case to a git
  results repository. See ``scope_profiler.jobs``.
- ``scope-profiler import-native traces/ -o out.h5`` - merges the per-rank
  files written by the C and Fortran region APIs
  (``scope_profiler/c/scope_profiler.c``,
  ``scope_profiler/fortran/scope_profiler.f90``) into one HDF5 file, so a
  native run post-processes exactly like a Python one. Reads both the ``.spt``
  trace and the ``.h5`` a C build compiled with HDF5 writes directly. See
  ``scope_profiler.native_trace``.
- ``scope-profiler scaling-model run_np*.h5`` - fits a model of each region's
  time over the run size of a scaling series and predicts larger runs. See
  ``scope_profiler.scaling_model``.
- ``scope-profiler waits profiling_data.h5`` - splits each rank's MPI time
  into waiting for a late partner and transfer, and names the late rank and
  the region it was in. See ``scope_profiler.mpi_waits``.
- ``scope-profiler what-if profiling_data.h5`` - replays the recorded ranks
  and their MPI dependencies with each region made faster, and ranks the
  regions by what the whole run would save. See ``scope_profiler.what_if``.
- ``scope-profiler import-timers timer/ -o out.h5`` - reads the flat timer
  reports another code prints (per-section totals and call counts, one file
  per rank) into a profile that ``inspect``, ``diff`` and ``report`` take.
  See ``scope_profiler.flat_timers``.
- ``scope-profiler native-lines profile_rank00000.sps`` - prints the hottest
  source lines of each C region from a sampled run (``sp_start_sampling()``).
  See ``scope_profiler.native_samples``.
"""

import argparse
import os
import sys

from scope_profiler import __version__
from scope_profiler.profile_manager import ProfileManager


def _parse_run_args(argv):
    parser = argparse.ArgumentParser(
        prog="scope-profiler run",
        description="Run a script with explicit regions enabled.",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "-o",
        "--outfile",
        default=None,
        help="Path of the output file (default: profiling_data.h5). The "
        "extension picks the format: .h5 for HDF5, .json / .json.gz for a "
        "JSON profile, .html for a rendered report",
    )
    output_group.add_argument(
        "--no-output",
        action="store_true",
        help="Keep results in memory and do not write a profile file",
    )
    parser.add_argument(
        "--config",
        metavar="FILE",
        help="TOML file containing profiling settings ([profiling] table)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress the per-region summary printed after the run",
    )
    parser.add_argument(
        "--suppress-notes",
        action="store_true",
        help='Leave the "Info" notes box out of the printed summary',
    )
    recursive = parser.add_mutually_exclusive_group()
    recursive.add_argument(
        "--recursive",
        action="store_true",
        default=None,
        help="Profile every Python function in the script (default: explicit regions only)",
    )
    parser.add_argument(
        "--include",
        dest="include_patterns",
        action="append",
        default=[],
        metavar="GLOB",
        help="With recursive tracing, include only matching function names (repeatable)",
    )
    parser.add_argument(
        "--exclude",
        dest="exclude_patterns",
        action="append",
        default=[],
        metavar="GLOB",
        help="With recursive tracing, exclude matching function names (repeatable)",
    )
    recursive.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="Disable recursive tracing, overriding the configuration file",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Recursively instrument all calls, including standard-library and installed packages",
    )
    parser.add_argument(
        "--line-profile",
        action="store_true",
        default=None,
        help="Also collect line-by-line timings via line_profiler "
        "(requires scope-profiler[line-profiler])",
    )
    parser.add_argument(
        "--memory-profile",
        action="store_true",
        default=None,
        help="Record allocations with Memray (requires scope-profiler[extras]); "
        "writes an adjacent .memray.bin capture",
    )
    parser.add_argument(
        "--buffer-limit",
        type=int,
        default=None,
        help="Initial buffer capacity per region; grows as needed (default: 1024)",
    )
    parser.add_argument(
        "--aggregation-mode",
        action="store_true",
        default=None,
        help="Record aggregate timing statistics only; omit per-call timeline events.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Short label stored with the profile for comparison and reporting",
    )
    parser.add_argument(
        "--tag",
        dest="region_tags",
        action="append",
        default=None,
        metavar="TAG",
        help="Record only explicitly defined regions carrying this tag (repeatable)",
    )
    parser.add_argument(
        "--enable-tag",
        dest="enable_tags",
        action="append",
        default=None,
        metavar="TAG",
        help=(
            "Record the regions behind this opt-in tag, such as a library's own "
            "instrumentation; '*' enables every opt-in tag (repeatable)"
        ),
    )
    parser.add_argument(
        "--entrypoint",
        metavar="NAME",
        help="Name the recursively traced entrypoint region",
    )
    mpi_calls = parser.add_mutually_exclusive_group()
    mpi_calls.add_argument(
        "--mpi-calls",
        dest="mpi_calls",
        action="store_true",
        default=None,
        help="Profile mpi4py calls without changing the target script",
    )
    mpi_calls.add_argument(
        "--no-mpi-calls",
        dest="mpi_calls",
        action="store_false",
        help="Do not profile mpi4py communication calls (default)",
    )
    parser.add_argument("script", help="Script to run and profile")
    parser.add_argument(
        "script_args",
        nargs=argparse.REMAINDER,
        help="Arguments passed through to the script",
    )
    return parser.parse_args(argv)


def _convert_run_output(profile_path, output_path, quiet=False, suppress_notes=False):
    """Render the run's HDF5 output as JSON or HTML, then drop the HDF5.

    Under MPI only rank 0 holds the merged file, and only rank 0 wrote it, so
    only rank 0 converts and unlinks it.
    """
    from pathlib import Path

    from scope_profiler.profile_io import (
        FORMAT_JSON,
        profile_format,
        read_profile,
        write_profile,
    )

    config = ProfileManager.get_config()
    if config.comm is not None and config.comm.Get_rank() != 0:
        return
    if config.deactivate_profiling or config.deactivate_file_output:
        return
    try:
        results = read_profile(profile_path)
        # The temporary HDF5 is about to go, so a summary naming it would
        # print `scope-profiler inspect` hints for a file that no longer
        # exists. A JSON profile reads back exactly the same way, so the
        # summary points at that instead.
        if profile_format(output_path) == FORMAT_JSON:
            results._file_path = Path(output_path)
        written = write_profile(results, output_path)
        if not quiet:
            results.print_summary(suppress_notes=suppress_notes)
            print(f"\nwrote {written}")
    finally:
        try:
            os.remove(profile_path)
        except OSError:
            pass


def _run(argv):
    """Handle ``scope-profiler run``: profile a script and write its output.

    The output format follows the ``-o`` extension, as viztracer's does: HDF5
    unless the name asks for a JSON profile or an HTML report. The run itself
    always writes HDF5 - that is the format the parallel and rank-by-rank
    writers produce - and the requested format is rendered from it once the
    script is done, so nothing about the measured run changes with ``-o``.
    """
    from scope_profiler.profile_io import FORMAT_HDF5, profile_format
    from scope_profiler.profile_manager import _ProfilingSession

    args = _parse_run_args(argv)

    if not os.path.isfile(args.script):
        print(
            f"scope-profiler run: can't open file {args.script!r}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    convert = args.outfile is not None and profile_format(args.outfile) != FORMAT_HDF5
    # Beside the requested file, so the writer's atomic publish stays a rename
    # within one directory, and so a read-only $TMPDIR cannot break the run.
    profile_path = args.outfile + ".scope-profiler.h5" if convert else args.outfile

    setup_kwargs = {
        "replace": True,
        "recursive_profile": (
            True if args.recursive or args.all or args.entrypoint else args.recursive
        ),
        "use_likwid": None,
        "use_line_profiler": args.line_profile,
        "use_memray": args.memory_profile,
        "buffer_limit": args.buffer_limit,
        "aggregation_mode": args.aggregation_mode,
        "profile_mpi_calls": args.mpi_calls,
        "label": args.label,
        "region_tags": args.region_tags,
        "enable_tags": args.enable_tags,
        "config_path": args.config,
    }
    if args.no_output:
        setup_kwargs["deactivate_file_output"] = True
    else:
        setup_kwargs["file_path"] = profile_path
    ProfileManager.setup(**setup_kwargs)

    # Same root interval as ProfileManager.session(), so the summary shows
    # `% session` here too.
    root_region = ProfileManager.profile_region(_ProfilingSession.ROOT_REGION_NAME)
    try:
        with root_region:
            ProfileManager.run_script(
                args.script,
                script_args=args.script_args,
                recursive=args.all
                or args.entrypoint is not None
                or ProfileManager.get_config().recursive_profile,
                only_user_code=not args.all,
                include_patterns=args.include_patterns,
                exclude_patterns=args.exclude_patterns,
                entrypoint=args.entrypoint,
            )
    finally:
        # The summary names the file it came from, so with a conversion still
        # to come it is printed afterwards, against the file the user asked
        # for, rather than against a temporary that is about to be deleted.
        finalize_kwargs = {
            "verbose": not args.quiet and not convert,
            "suppress_notes": args.suppress_notes,
        }
        if args.no_output:
            finalize_kwargs["return_results"] = True
        ProfileManager.finalize(**finalize_kwargs)
        if convert:
            _convert_run_output(
                profile_path,
                args.outfile,
                quiet=args.quiet,
                suppress_notes=args.suppress_notes,
            )


def _plot(argv):
    """Handle ``scope-profiler plot``: delegate to the post-processing CLI."""
    from scope_profiler.post_processing import main as plot_main

    return plot_main(argv)


def _export(argv):
    """Handle ``scope-profiler export``: delegate to the export CLI."""
    from scope_profiler.post_processing import export_main

    return export_main(argv)


def _inspect(argv):
    """Handle ``scope-profiler inspect``: delegate to the inspection CLI."""
    from scope_profiler.inspection import main as inspect_main

    return inspect_main(argv)


def _report(argv):
    """Handle ``scope-profiler report``: write a standalone HTML summary."""
    from scope_profiler.html_report import (
        SCALING_MODES,
        SPEEDUP_X_CHOICES,
        SpeedupAxisError,
        create_html_report,
    )
    from scope_profiler.post_processing import expand_file_patterns, parse_ranks
    from scope_profiler.summary import REGION_TABLE_COLUMNS, SORT_KEYS

    parser = argparse.ArgumentParser(
        prog="scope-profiler report",
        description="Write a standalone HTML report from profiling HDF5 files.",
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Profiling HDF5 files or glob patterns",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="report.html",
        metavar="PATH",
        help="HTML file to write (default: report.html)",
    )
    parser.add_argument(
        "--include",
        nargs="+",
        help="Only include matching region names",
    )
    parser.add_argument("--exclude", nargs="+", help="Exclude matching region names")
    parser.add_argument("--ranks", nargs="+", help="Ranks to include, e.g. 0 2 or 0-3")
    parser.add_argument(
        "--sort",
        choices=SORT_KEYS,
        default="start",
        help="Region ordering (default: start)",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        choices=REGION_TABLE_COLUMNS,
        help="Region table columns",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Omit embedded interactive charts",
    )
    parser.add_argument(
        "--charts-cdn",
        action="store_true",
        help=(
            "Load Plotly from https://cdn.plot.ly instead of embedding it: "
            "~4.7 MB smaller, but the charts then need a network connection"
        ),
    )
    parser.add_argument(
        "--scaling",
        choices=SCALING_MODES,
        default="both",
        help=(
            "Scaling chart(s) when the compared runs differ in ranks or "
            "threads: 'strong' (same total problem size; speedup), 'weak' "
            "(same problem size per rank or core; weak-scaling efficiency), "
            "or 'both' (default)"
        ),
    )
    parser.add_argument(
        "--no-individual-reports",
        action="store_true",
        help=(
            "When comparing runs, skip the full per-run reports otherwise "
            "written next to the comparison and linked from it"
        ),
    )
    parser.add_argument(
        "--speedup-x",
        choices=SPEEDUP_X_CHOICES,
        default="auto",
        help=(
            "X-axis of the scaling charts when comparing runs: MPI ranks, "
            "nodes, OpenMP threads, or cores (ranks x threads). 'auto' "
            "(default) uses MPI ranks when they change, otherwise threads; "
            "the report can switch to any other axis the runs differ in"
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the generated report in the default browser",
    )
    args = parser.parse_args(argv)
    ranks = None
    if args.ranks:
        ranks = sorted({rank for spec in args.ranks for rank in parse_ranks(spec)})
    try:
        output = create_html_report(
            expand_file_patterns(args.files, parser),
            args.output,
            include=args.include,
            exclude=args.exclude,
            ranks=ranks,
            sort=args.sort,
            columns=args.columns,
            include_charts=not args.no_charts,
            charts_cdn=args.charts_cdn,
            individual_reports=not args.no_individual_reports,
            scaling=args.scaling,
            speedup_x=args.speedup_x,
        )
    except SpeedupAxisError as exc:
        parser.error(f"--speedup-x {args.speedup_x}: {exc}")
    print(f"Report written to: {output}")
    if args.show:
        import webbrowser

        webbrowser.open(output.resolve().as_uri())
    return 0


def _catalogue(argv):
    """Handle ``scope-profiler catalogue``: index several HTML reports."""
    from scope_profiler.catalogue import create_catalogue

    parser = argparse.ArgumentParser(
        prog="scope-profiler catalogue",
        description="Write an HTML index page linking several HTML reports.",
    )
    parser.add_argument("reports", nargs="+", help="HTML report files")
    parser.add_argument(
        "-o",
        "--output",
        default="catalogue.html",
        help="HTML file to write (default: catalogue.html)",
    )
    parser.add_argument("--title", default="Profiling reports", help="Page title")
    args = parser.parse_args(argv)
    try:
        output = create_catalogue(args.reports, args.output, title=args.title)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    print(f"Catalogue written to: {output}")
    return 0


def _site_init(argv):
    """Handle ``scope-profiler site init``: scaffold a code's Profiling section."""
    from scope_profiler.site_init import DEFAULT_RESULTS_URL, init_section

    parser = argparse.ArgumentParser(
        prog="scope-profiler site init",
        description=(
            "Write the files of a code's Profiling section into its repository: "
            "profiling/profiling.yaml, profiling/fetch_data.sh, an example case "
            "(a script and its jobs case file), the generated directories in "
            "docs/.gitignore and a Makefile target. Existing files are left "
            "alone; what cannot be edited safely is printed as snippets."
        ),
    )
    parser.add_argument(
        "root", nargs="?", default=".", help="the code's repository (default: .)"
    )
    parser.add_argument(
        "--code",
        help="the code's name: its folder of the results repository and its "
        "region tag (default: the repository's directory name)",
    )
    parser.add_argument(
        "--section", default="profiling", help="the docs section (default: profiling)"
    )
    parser.add_argument(
        "--base", help="the docs site's base path (default: '/' plus the code)"
    )
    parser.add_argument(
        "--results-url",
        default=DEFAULT_RESULTS_URL,
        help=f"the results repository (default: {DEFAULT_RESULTS_URL})",
    )
    parser.add_argument(
        "--case", default="example", help="the example case's label (default: example)"
    )
    parser.add_argument(
        "--docs", default="docs", help="the Astro project of the docs (default: docs)"
    )
    args = parser.parse_args(argv)
    try:
        result = init_section(
            args.root,
            code=args.code,
            section=args.section,
            base=args.base,
            results_url=args.results_url,
            case=args.case,
            docs=args.docs,
        )
    except ValueError as exc:
        parser.error(str(exc))
    for path in result.written:
        print(f"wrote   {path}")
    for path in result.skipped:
        print(f"kept    {path} (exists)")
    for where, text in result.snippets:
        print(f"\nAdd to {where}:\n")
        print("    " + text.replace("\n", "\n    "))
    return 0


def _site(argv):
    """Handle ``scope-profiler site``: Astro pages for a catalogue of runs."""
    from scope_profiler.astro_site import SiteError, build_site, load_manifest

    if argv and argv[0] == "init":
        return _site_init(argv[1:])

    parser = argparse.ArgumentParser(
        prog="scope-profiler site",
        description=(
            "Write the pages and chart data of a profiling catalogue, listed in "
            "a YAML manifest, into an Astro/Starlight project. Pages go to "
            "<output>/src/content/docs/<section> and chart data to "
            "<output>/public/<section>; both are replaced on every run. The "
            "components that draw the pages go to "
            "<output>/src/components/scope-profiler."
        ),
    )
    parser.add_argument("manifest", help="YAML manifest listing the cases and runs")
    parser.add_argument(
        "-o",
        "--output",
        default="docs",
        help="the Astro project to write into (default: docs)",
    )
    parser.add_argument(
        "--base",
        help="the site's base path, '/' plus the repository name on GitHub Pages "
        "(default: 'base' in the manifest)",
    )
    parser.add_argument(
        "--section",
        default="catalogue",
        help="the part of the site the catalogue fills, e.g. 'profiling' for a "
        "section of a code's documentation (default: catalogue)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only validate the manifest and the files it lists",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="write pages and tables only (charts need scope-profiler[pproc])",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="write into the generated directories as they are, instead of "
        "replacing them",
    )
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if args.check:
            from scope_profiler.astro_site import _awaiting_note

            for case in manifest.cases:
                if case.awaiting is not None:
                    print(f"warning: {_awaiting_note(case)}", file=sys.stderr)
            runs = sum(len(case.runs) for case in manifest.cases)
            print(f"{args.manifest}: {len(manifest.cases)} case(s), {runs} run(s), ok")
            return 0
        result = build_site(
            manifest,
            args.output,
            base=args.base,
            charts=not args.no_charts,
            clean=not args.no_clean,
            section=args.section,
        )
    except SiteError as exc:
        parser.error(str(exc))
    for note in result.notes:
        print(f"note: {note}", file=sys.stderr)
    print(
        f"Catalogue written to: {args.output} "
        f"({result.cases} case(s), {result.runs} run(s), {len(result.files)} files)"
    )
    return 0


def _tui(argv):
    """Handle ``scope-profiler tui``: open the interactive HDF5 browser."""
    from scope_profiler.tui import main as tui_main

    return tui_main(argv)


def _line_profile(argv):
    """Handle ``scope-profiler line-profile``."""
    from scope_profiler.line_profile_cli import main as line_profile_main

    return line_profile_main(argv)


def _diff(argv):
    """Handle ``scope-profiler diff``: delegate to the diff CLI."""
    from scope_profiler.diff import main as diff_main

    return diff_main(argv)


def _scaling_model(argv):
    """Handle ``scope-profiler scaling-model``: fit per-region scaling models."""
    from scope_profiler.scaling_model import main as scaling_model_main

    return scaling_model_main(argv)


def _waits(argv):
    """Handle ``scope-profiler waits``: MPI waiting, transfer and blame."""
    from scope_profiler.mpi_waits import main as waits_main

    return waits_main(argv)


def _what_if(argv):
    """Handle ``scope-profiler what-if``: replay the run with a region sped up."""
    from scope_profiler.what_if import main as what_if_main

    return what_if_main(argv)


def _tags(argv):
    """Handle ``scope-profiler tags``: list the available opt-in tags."""
    from scope_profiler.tags_cli import main as tags_main

    return tags_main(argv)


def _check(argv):
    """Handle ``scope-profiler check``: enforce a regression budget."""
    from scope_profiler.diff import check_main

    return check_main(argv)


def _benchmark(argv):
    """Run or compare declarative, repeated benchmark manifests."""
    from scope_profiler.benchmark import (
        BenchmarkError,
        compare_benchmarks,
        load_config,
        run_benchmark,
    )

    parser = argparse.ArgumentParser(
        prog="scope-profiler benchmark",
        description="Run or compare repeatable AI/CI benchmark workflows.",
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    run_parser = subparsers.add_parser("run", help="run a benchmark config")
    run_parser.add_argument("config", help="benchmark TOML configuration")
    run_parser.add_argument(
        "--label",
        default="candidate",
        help="baseline or candidate label",
    )
    run_parser.add_argument("--json", action="store_true", help="print only JSON")
    compare_parser = subparsers.add_parser(
        "compare",
        help="compare two benchmark manifests",
    )
    compare_parser.add_argument("baseline")
    compare_parser.add_argument("candidate")
    compare_parser.add_argument("--json", action="store_true", help="print only JSON")
    args = parser.parse_args(argv)
    try:
        if args.action == "run":
            result = run_benchmark(load_config(args.config), label=args.label)
            exit_code = 0 if result["correctness"]["passed"] else 1
        else:
            result = compare_benchmarks(args.baseline, args.candidate)
            exit_code = 0 if result["decision"] == "keep" else 1
    except BenchmarkError as exc:
        parser.error(str(exc))
    print(__import__("json").dumps(result, indent=None if args.json else 2))
    if exit_code:
        raise SystemExit(exit_code)
    return 0


def _import_fortran(argv):
    """Handle ``scope-profiler import-native``: native output -> one HDF5 file."""
    from scope_profiler.native_trace import (
        HDF5_SUFFIX,
        TRACE_SUFFIX,
        apply_work_units,
        convert_traces,
        parse_work_units,
    )

    parser = argparse.ArgumentParser(
        prog="scope-profiler import-native",
        description=(
            "Merge the per-rank files written by the C and Fortran region APIs "
            "into one standard scope-profiler HDF5 file. Both formats are read: "
            f"*{TRACE_SUFFIX} traces, and the *_rank<NNNNN>{HDF5_SUFFIX} profiles "
            "a C build compiled with HDF5 writes directly. They may be mixed."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help=f"*{TRACE_SUFFIX} traces, *_rank<NNNNN>{HDF5_SUFFIX} profiles, "
        "and/or directories containing them",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="profiling_data.h5",
        help="HDF5 file to write (default: profiling_data.h5)",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="name for the run in summaries, charts and exports",
    )
    parser.add_argument(
        "--merge",
        metavar="PROFILE.h5",
        default=None,
        help="an existing profile to combine the native output with, for a run "
        "whose Python side was profiled separately; region names must not clash",
    )
    parser.add_argument(
        "--work-unit",
        metavar="PATTERN=UNIT",
        action="append",
        default=[],
        help="the unit of the work sp_work() reported in the regions whose names "
        "match PATTERN (fnmatch), e.g. 'b4.*=cell'; repeatable, the first match wins",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="do not print the summary table",
    )
    args = parser.parse_args(argv)
    try:
        work_units = parse_work_units(args.work_unit)
    except ValueError as exc:
        parser.error(str(exc))

    if args.merge is None:
        path = convert_traces(
            args.inputs, args.output, label=args.label, work_units=work_units
        )
    else:
        from scope_profiler.h5reader import read_h5
        from scope_profiler.native_trace import load_traces, write_results
        from scope_profiler.results import merge_results

        native = load_traces(args.inputs)
        # Only the imported regions: the merged profile's own keep their units.
        apply_work_units(native, work_units)
        path = write_results(
            merge_results(
                read_h5(args.merge),
                native,
                label=args.label,
                file_path=args.output,
            ),
            args.output,
        )

    if not args.quiet:
        from scope_profiler.h5reader import read_h5

        read_h5(path).print_summary()
        print(f"\nwrote {path}")
    return 0


def _import_timers(argv):
    """Handle ``scope-profiler import-timers``: flat timer reports -> HDF5."""
    from scope_profiler.flat_timers import FlatTimerFormatError, convert_flat_timers

    parser = argparse.ArgumentParser(
        prog="scope-profiler import-timers",
        description=(
            "Convert the flat timer reports a code prints - lines "
            "'Section `NAME` : SECONDS s. called N times ...', in blocks headed "
            "'iteration = N', one file per rank named <stem>_<rank> - into a "
            "scope-profiler HDF5 file. The blocks are summed. Flat timers keep "
            "totals and call counts only: the profile has no timeline, and its "
            "minimum and maximum call durations are the mean."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="timer files and/or directories holding files named <stem>_<rank>",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="profiling_data.h5",
        help="HDF5 file to write (default: profiling_data.h5)",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="name for the run in summaries, charts and exports",
    )
    parser.add_argument(
        "--from-iteration",
        type=int,
        default=None,
        metavar="N",
        help="leave out the blocks of iterations before N, e.g. a warm-up",
    )
    parser.add_argument(
        "--work",
        nargs="+",
        default=[],
        metavar="SECTION=N",
        help="the work one call of a section does on one rank (particles, "
        "cells), for its time per unit of work in inspect and diff",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="do not print the summary table",
    )
    args = parser.parse_args(argv)

    work = {}
    for item in args.work:
        section, _, amount = item.rpartition("=")
        try:
            work[section] = float(amount)
        except ValueError:
            parser.error(f"--work takes SECTION=N, got {item!r}")
        if not section:
            parser.error(f"--work takes SECTION=N, got {item!r}")
    try:
        path = convert_flat_timers(
            args.inputs,
            args.output,
            label=args.label,
            min_iteration=args.from_iteration,
            work=work,
        )
    except FlatTimerFormatError as exc:
        parser.error(str(exc))

    if not args.quiet:
        from scope_profiler.h5reader import read_h5

        read_h5(path).print_summary()
        print(f"\nwrote {path}")
    return 0


def _native_lines(argv):
    """Handle ``scope-profiler native-lines``: sampled addresses -> source lines."""
    from scope_profiler.native_samples import (
        SAMPLES_SUFFIX,
        find_sample_files,
        format_line_profile,
        line_profile,
        read_samples,
    )

    parser = argparse.ArgumentParser(
        prog="scope-profiler native-lines",
        description=(
            "Show which source lines of each C region the sampler caught, from "
            f"the *{SAMPLES_SUFFIX} files written when sampling is on. The "
            "program must be built with -g."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help=f"*{SAMPLES_SUFFIX} files and/or directories containing them",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="lines to show per region (default: 10)",
    )
    parser.add_argument(
        "--no-source",
        action="store_true",
        help="do not print the source text of each line",
    )
    args = parser.parse_args(argv)

    for path in find_sample_files(args.inputs):
        samples = read_samples(path)
        print(f"{path}  (rank {samples.rank}, {samples.hz} Hz)\n")
        print(
            format_line_profile(
                line_profile(samples),
                top=args.top,
                source=not args.no_source,
            ),
        )
        print()
    return 0


def _jobs(argv):
    """Handle ``scope-profiler jobs``: launch and package profiling jobs."""
    from scope_profiler.jobs.cli import main as jobs_main

    return jobs_main(argv)


_COMMANDS = {
    "run": _run,
    "plot": _plot,
    "export": _export,
    "inspect": _inspect,
    "report": _report,
    "catalogue": _catalogue,
    "site": _site,
    "tui": _tui,
    "line-profile": _line_profile,
    "diff": _diff,
    "scaling-model": _scaling_model,
    "waits": _waits,
    "what-if": _what_if,
    "check": _check,
    "tags": _tags,
    "benchmark": _benchmark,
    "import-native": _import_fortran,
    "import-timers": _import_timers,
    "native-lines": _native_lines,
    "jobs": _jobs,
}


def main(argv=None):
    """Dispatch to the requested subcommand."""
    argv = sys.argv[1:] if argv is None else list(argv)

    parser = argparse.ArgumentParser(
        prog="scope-profiler",
        description="Profile scripts and post-process the resulting HDF5 output.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser(
        "run",
        add_help=False,
        help="Run and profile a script (see `scope-profiler run --help`)",
    )
    subparsers.add_parser(
        "plot",
        add_help=False,
        help="Post-process and plot HDF5 profiling data "
        "(see `scope-profiler plot --help`)",
    )
    subparsers.add_parser(
        "export",
        add_help=False,
        help="Export HDF5 profiling data without rendering charts "
        "(see `scope-profiler export --help`)",
    )
    subparsers.add_parser(
        "inspect",
        add_help=False,
        help="Print metadata and region statistics of HDF5 profiling data "
        "(see `scope-profiler inspect --help`)",
    )
    subparsers.add_parser(
        "report",
        add_help=False,
        help="Write a standalone HTML report (see `scope-profiler report --help`)",
    )
    subparsers.add_parser(
        "catalogue",
        add_help=False,
        help="Write an index page linking several HTML reports "
        "(see `scope-profiler catalogue --help`)",
    )
    subparsers.add_parser(
        "site",
        add_help=False,
        help="Write Astro pages for a catalogue of profiling runs, or scaffold "
        "a code's Profiling section with `site init` "
        "(see `scope-profiler site --help`)",
    )
    subparsers.add_parser(
        "tui",
        add_help=False,
        help="Interactively browse HDF5 profiling data "
        "(see `scope-profiler tui --help`)",
    )
    subparsers.add_parser(
        "line-profile",
        add_help=False,
        help="Print persisted line-profiler timings from HDF5 data "
        "(see `scope-profiler line-profile --help`)",
    )
    subparsers.add_parser(
        "diff",
        add_help=False,
        help="Compare region statistics between two HDF5 profiling files "
        "(see `scope-profiler diff --help`)",
    )
    subparsers.add_parser(
        "check",
        add_help=False,
        help="Fail on profiling regressions (see `scope-profiler check --help`)",
    )
    subparsers.add_parser(
        "scaling-model",
        add_help=False,
        help="Fit how each region's time grows with the run size and predict "
        "larger runs (see `scope-profiler scaling-model --help`)",
    )
    subparsers.add_parser(
        "waits",
        add_help=False,
        help="Split MPI time into waiting and transfer and name the late rank "
        "and region (see `scope-profiler waits --help`)",
    )
    subparsers.add_parser(
        "what-if",
        add_help=False,
        help="Predict the run's saving when a region is made faster, by "
        "replaying the ranks (see `scope-profiler what-if --help`)",
    )
    subparsers.add_parser(
        "tags",
        add_help=False,
        help="List the opt-in region tags of the installed packages "
        "(see `scope-profiler tags --help`)",
    )
    subparsers.add_parser(
        "benchmark",
        add_help=False,
        help="Run or compare repeatable benchmarks (see `scope-profiler benchmark --help`)",
    )
    subparsers.add_parser(
        "import-native",
        add_help=False,
        help="Merge C/Fortran API per-rank output into one HDF5 file "
        "(see `scope-profiler import-native --help`)",
    )
    subparsers.add_parser(
        "import-timers",
        add_help=False,
        help="Convert a code's flat timer reports into one HDF5 file "
        "(see `scope-profiler import-timers --help`)",
    )
    subparsers.add_parser(
        "native-lines",
        add_help=False,
        help="Show the hottest source lines of C regions from sampled output "
        "(see `scope-profiler native-lines --help`)",
    )

    subparsers.add_parser(
        "jobs",
        add_help=False,
        help="Launch profiling jobs locally or with SLURM and package the results "
        "(see `scope-profiler jobs --help`)",
    )

    if not argv:
        parser.print_help()
        raise SystemExit(1)
    if argv[0] in ("-h", "--help", "--version"):
        parser.parse_args(argv)  # prints help/version and exits(0)
        return

    command, *rest = argv
    handler = _COMMANDS.get(command)
    if handler is None:
        parser.error(
            f"argument command: invalid choice: {command!r} "
            f"(choose from {', '.join(map(repr, _COMMANDS))})",
        )
    return handler(rest)


if __name__ == "__main__":
    raise SystemExit(main())
