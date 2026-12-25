"""Reading the per-rank output written by the native (C and Fortran) region APIs.

The C and Fortran modules shipped in ``scope_profiler/c/`` and
``scope_profiler/fortran/`` record regions with no Python involved, and write
one small file per rank at ``sp_finalize()``.

A C build compiled with ``SP_USE_HDF5`` writes ``<prefix>_rank<NNNNN>.h5``
directly, in the same schema-2 layout :mod:`scope_profiler.h5writer`
produces: one rank's profile, already readable by
:func:`~scope_profiler.read_h5` with no import step. Everything this module
then does for those files is *merging* the ranks of one run into a single
profile.

Every other native build - Fortran, and C without HDF5 - writes the compact
binary trace documented below instead, one ``.spt`` per rank. Both write a
*compatible* trace format, so a program built from either (or both) lands in
one profile. This module turns those files into the same
:class:`~scope_profiler.results.ProfilingResults` - and the same HDF5 layout
-- a Python run produces, so a Fortran run gets the whole post-processing
stack (summaries, plots, exporters, ``plot``) for free. The two kinds of
input mix freely in one import.

Trace layout, little- or big-endian, as written by ``sp_finalize``::

    char[8]   "SCOPEPRF"
    int32     format version (1 to 5)
    int32     rank
    int64     number of regions
    - version 4 and later -
    float64   cost of one begin/end pair, ns (negative if unknown)
    - end version 4 and later -
    - version 5 only -
    int32     number of threads that recorded calls
    per thread:
        int32     length of the name in bytes
        char[]    name
        int64[5]  ident, native id, start, end and CPU time (ns; the start
                  and end are timestamps, -1 for an end or CPU time that is
                  unknown)
    - end version 5 only -
    per region:
        int32     length of the name in bytes
        char[]    name
        - version 2 and later -
        int32     length of the source file path in bytes (0 if unknown)
        char[]    source file path
        int32     source line (-1 if unknown)
        - version 4 and later -
        int32     length of the tag in bytes (0 if none)
        char[]    tag
        int64[8]  completed calls, total, minimum, maximum, first, last
                  (durations, ns), earliest start, latest end (ns)
        float64[2] mean duration and sum of squared deviations
        - end version 4 and later -
        int64     number of events (fewer than the calls when sampled)
        int64[]   start timestamps, nanoseconds
        int64[]   end timestamps, nanoseconds
        - version 3 and later -
        int32     1 if the calls reported work (sp_work), else 0
        float64[] work of each call, NaN for a call that reported none
                  (only when the flag is 1)
        - end version 3 and later -
        - version 5 only -
        int32[]   index into the thread table of the thread each event ran on
        - end version 5 only -

Version 1 is what the Fortran API writes, and what older C releases wrote: no
per-region source location. Version 2 added one via ``sp_region_at()``.
Version 3 (the current Fortran API) adds the work each call reported, which
becomes the ``work`` metadata of the call (time per unit of work in
``inspect`` and ``diff``). Version 4 (the current C API) adds a tag and the
exact call statistics of each region, so a region that kept only some of its
calls as events (``sp_profiler_set_region_sampling()``) still reports every
call, and the profiler's own cost per call. Version 5 (the current C and
Fortran APIs) adds the threads that recorded calls and the thread each event
ran on, which become :attr:`~scope_profiler.results.ProfilingResults.threads`
and the regions' ``thread_ids``. Events are sorted by start time across
threads. Every version is readable, per file, so a mixed C/Fortran run merges
normally.

The timestamps come from the same clock as :func:`time.perf_counter_ns`, so
Fortran and Python regions from one process tree share a timeline.
"""

from pathlib import Path

import numpy as np

#: Directory holding the Fortran sources shipped with the package.
FORTRAN_DIR = Path(__file__).resolve().parent / "fortran"

#: Directory holding the C sources shipped with the package.
C_DIR = Path(__file__).resolve().parent / "c"


def fortran_source_path() -> Path:
    """Path to ``scope_profiler.f90``, the module to compile into your program.

    It ships with the package, so this works from an installed wheel::

        gfortran -c $(python -c \
            "import scope_profiler.native_trace as t; print(t.fortran_source_path())")

    Returns
    -------
    Path
        The Fortran module source.
    """
    return FORTRAN_DIR / "scope_profiler.f90"


def c_source_path() -> Path:
    """Path to ``scope_profiler.c``, the implementation entry point to compile.

    Its public and private implementation headers sit next to it;
    :func:`c_include_dir` is what to put on the compiler's include path::

        cc -c $(python -c \
            "import scope_profiler.native_trace as t; print(t.c_source_path())") \
           -I$(python -c \
            "import scope_profiler.native_trace as t; print(t.c_include_dir())")

    Returns
    -------
    Path
        The C source file.
    """
    return C_DIR / "scope_profiler.c"


def c_include_dir() -> Path:
    """Directory holding ``scope_profiler.h``, for the compiler's ``-I``.

    Returns
    -------
    Path
        The include directory.
    """
    return C_DIR


MAGIC = b"SCOPEPRF"
"""First eight bytes of every trace file."""

FORMAT_VERSION = 5
"""Newest layout this module writes metadata for; ``sp_finalize`` writes the
same number. Version 1 (older releases) has no per-region source location;
version 2 adds one; version 3 adds the work of each call; version 4 adds tags,
exact call statistics and the profiler's own cost per call; version 5 adds the
thread table and the thread of each event. All are readable - see
:func:`read_trace`."""

KNOWN_FORMAT_VERSIONS = (1, 2, 3, 4, 5)
"""Trace format versions this reader accepts."""

TRACE_SUFFIX = ".spt"
"""Extension ``sp_finalize`` gives a binary trace."""

HDF5_SUFFIX = ".h5"
"""Extension ``sp_finalize`` gives a directly-written HDF5 profile."""

RANK_HDF5_GLOB = f"*_rank[0-9]*{HDF5_SUFFIX}"
"""How :func:`find_traces` recognizes per-rank HDF5 output in a directory.

Matching the ``_rank<NNNNN>`` that ``sp_finalize`` writes, rather than every
``.h5``, keeps a merged profile sitting in the same directory (the output of
a previous import, say) from being swallowed as an input to the next one.
Naming such a file explicitly on the command line still reads it.
"""

_HEADER = np.dtype([("magic", "S8"), ("version", "i4"), ("rank", "i4")])


class TraceFormatError(ValueError):
    """A file is not a scope-profiler Fortran trace, or is truncated."""


class _RegionTrace:
    """Unpacks as ``(start_times, end_times)``, with the region's source
    location, tag, statistics and per-call work (if any) attached as extra
    attributes - so ``starts, ends = regions[name]`` call sites work whether
    or not the trace carried them.

    ``stats`` holds a version-4 region's exact statistics (``count``,
    ``total``, ``minimum``, ``maximum``, ``first``, ``last``,
    ``start_minimum``, ``end_maximum``, ``mean``, ``m2``; nanoseconds), or
    None for older traces.
    """

    __slots__ = (
        "end_times",
        "source_file",
        "source_lineno",
        "start_times",
        "stats",
        "tag",
        "thread_ids",
        "work",
    )

    def __init__(
        self,
        start_times: np.ndarray,
        end_times: np.ndarray,
        source_file: str | None = None,
        source_lineno: int | None = None,
        tag: str | None = None,
        stats: dict | None = None,
        work: np.ndarray | None = None,
        thread_ids: np.ndarray | None = None,
    ):
        self.start_times = start_times
        self.end_times = end_times
        self.source_file = source_file
        self.source_lineno = source_lineno
        self.tag = tag
        self.stats = stats
        self.work = work
        self.thread_ids = thread_ids

    @property
    def sampled(self) -> bool:
        """Whether the region kept fewer events than it had calls."""
        return self.stats is not None and self.stats["count"] != len(self.start_times)

    def to_region(self):
        """Return the :class:`~scope_profiler.region.Region` this trace holds.

        A sampled region carries its exact statistics as its stored summary,
        so its call count, total, minimum and maximum cover every call while
        the events (and the call graph built from them) hold the kept ones.

        Returns
        -------
        Region
            The region.
        """
        from scope_profiler.region import Region

        aggregate = None
        if self.sampled:
            aggregate = {**self.stats, "exclusive": self.stats["total"]}
        return Region(
            self.start_times,
            self.end_times,
            source_file=self.source_file,
            source_lineno=self.source_lineno,
            tags=(self.tag,) if self.tag else (),
            aggregate=aggregate,
            event_metadata=self.event_metadata,
            thread_ids=self.thread_ids,
        )

    @property
    def event_metadata(self) -> list[dict] | None:
        """Per-call ``{"work": x}`` (or ``{}``), or None when no call reported work."""
        if self.work is None:
            return None
        return [
            {} if np.isnan(value) else {"work": float(value)} for value in self.work
        ]

    def __getitem__(self, index):
        return (self.start_times, self.end_times)[index]

    def __iter__(self):
        return iter((self.start_times, self.end_times))

    def __len__(self) -> int:
        return 2


def _byte_order(buffer: bytes, path) -> tuple[str, int]:
    """Return ``("<" or ">", version)`` for the file's endianness and format.

    The magic is byte-order agnostic, so the version field decides: exactly
    one interpretation of it is a version we know.
    """
    for order in ("<", ">"):
        (version,) = np.frombuffer(buffer, dtype=f"{order}i4", count=1, offset=8)
        if int(version) in KNOWN_FORMAT_VERSIONS:
            return order, int(version)

    (little,) = np.frombuffer(buffer, dtype="<i4", count=1, offset=8)
    raise TraceFormatError(
        f"{path}: unsupported trace format version {int(little)} "
        f"(this scope-profiler reads versions {KNOWN_FORMAT_VERSIONS})",
    )


def _read_thread_table(buffer: bytes, offset: int, i4, i8) -> tuple[dict, int]:
    """Parse a version-5 thread table, returning its columns and the new offset."""
    (count,) = np.frombuffer(buffer, dtype=i4, count=1, offset=offset)
    offset += 4
    names = []
    rows = []
    for _ in range(int(count)):
        (name_len,) = np.frombuffer(buffer, dtype=i4, count=1, offset=offset)
        offset += 4
        names.append(buffer[offset : offset + int(name_len)].decode("utf-8"))
        offset += int(name_len)
        rows.append(np.frombuffer(buffer, dtype=i8, count=5, offset=offset))
        offset += 40
    values = np.array(rows, dtype=np.int64).reshape(-1, 5)
    columns = {
        "index": np.arange(len(names), dtype=np.int64),
        "name": names,
        "ident": values[:, 0],
        "native_id": values[:, 1],
        "daemon": np.zeros(len(names), dtype=np.int8),
        "start_ns": values[:, 2],
        "end_ns": values[:, 3],
        "cpu_ns": values[:, 4],
    }
    return columns, offset


def read_trace_with_metadata(path) -> tuple:
    """Read one rank's trace file, with the run-wide values it stores.

    Parameters
    ----------
    path : str or Path
        A ``.spt`` file written by ``sp_finalize()``.

    Returns
    -------
    tuple
        ``(rank, regions, metadata)``: as :func:`read_trace`, plus a dict that
        holds ``profiler_overhead_ns`` (the measured cost of one begin/end
        pair) when the trace recorded it, and ``threads`` (the thread table
        as columns, see :func:`~scope_profiler.concurrency.lane_tables_from_columns`,
        with absolute timestamps) for a version-5 trace.

    Raises
    ------
    TraceFormatError
        If the file is not a trace, is truncated, or was written by a newer
        format version.
    """
    path = Path(path)
    buffer = path.read_bytes()

    if len(buffer) < _HEADER.itemsize + 8:
        raise TraceFormatError(f"{path}: too short to be a trace file")
    if buffer[:8] != MAGIC:
        raise TraceFormatError(
            f"{path}: not a scope-profiler Fortran trace "
            f"(expected {MAGIC!r}, found {buffer[:8]!r})",
        )

    order, version = _byte_order(buffer, path)
    i4 = np.dtype(f"{order}i4")
    i8 = np.dtype(f"{order}i8")

    rank = int(np.frombuffer(buffer, dtype=i4, count=1, offset=12)[0])
    offset = 16
    f8 = np.dtype(f"{order}f8")
    (num_regions,) = np.frombuffer(buffer, dtype=i8, count=1, offset=offset)
    offset += 8
    metadata = {}
    if version >= 4:
        try:
            (overhead,) = np.frombuffer(buffer, dtype=f8, count=1, offset=offset)
        except ValueError as exc:
            raise TraceFormatError(f"{path}: truncated trace file ({exc})") from exc
        offset += 8
        if float(overhead) >= 0:
            metadata["profiler_overhead_ns"] = float(overhead)
    if version >= 5:
        try:
            metadata["threads"], offset = _read_thread_table(buffer, offset, i4, i8)
        except ValueError as exc:
            raise TraceFormatError(f"{path}: truncated trace file ({exc})") from exc

    regions = {}
    for _ in range(int(num_regions)):
        try:
            (name_len,) = np.frombuffer(buffer, dtype=i4, count=1, offset=offset)
            offset += 4
            name = buffer[offset : offset + int(name_len)].decode("utf-8")
            offset += int(name_len)

            source_file = None
            source_lineno = None
            if version >= 2:
                (source_len,) = np.frombuffer(buffer, dtype=i4, count=1, offset=offset)
                offset += 4
                if int(source_len):
                    source_file = buffer[offset : offset + int(source_len)].decode(
                        "utf-8"
                    )
                offset += int(source_len)
                (source_line,) = np.frombuffer(buffer, dtype=i4, count=1, offset=offset)
                offset += 4
                if int(source_line) >= 0:
                    source_lineno = int(source_line)
            tag = None
            stats = None
            if version >= 4:
                (tag_len,) = np.frombuffer(buffer, dtype=i4, count=1, offset=offset)
                offset += 4
                if int(tag_len):
                    tag = buffer[offset : offset + int(tag_len)].decode("utf-8")
                offset += int(tag_len)
                fields = np.frombuffer(buffer, dtype=i8, count=8, offset=offset)
                offset += 64
                moments = np.frombuffer(buffer, dtype=f8, count=2, offset=offset)
                offset += 16
                stats = dict(
                    zip(
                        (
                            "count",
                            "total",
                            "minimum",
                            "maximum",
                            "first",
                            "last",
                            "start_minimum",
                            "end_maximum",
                        ),
                        (int(value) for value in fields),
                    ),
                )
                stats["mean"] = float(moments[0])
                stats["m2"] = float(moments[1])

            (num_calls,) = np.frombuffer(buffer, dtype=i8, count=1, offset=offset)
            offset += 8
            count = int(num_calls)
            starts = np.frombuffer(buffer, dtype=i8, count=count, offset=offset)
            offset += 8 * count
            ends = np.frombuffer(buffer, dtype=i8, count=count, offset=offset)
            offset += 8 * count
            work = None
            if version >= 3:
                (has_work,) = np.frombuffer(buffer, dtype=i4, count=1, offset=offset)
                offset += 4
                if int(has_work):
                    work = np.frombuffer(buffer, dtype=f8, count=count, offset=offset)
                    offset += 8 * count
            thread_ids = None
            if version >= 5:
                thread_ids = np.frombuffer(buffer, dtype=i4, count=count, offset=offset)
                offset += 4 * count
        except ValueError as exc:
            raise TraceFormatError(f"{path}: truncated trace file ({exc})") from exc

        # Copy out of the read-only buffer, and normalize to native int64 so
        # everything downstream sees the same dtype a Python run produces.
        regions[name] = _RegionTrace(
            np.ascontiguousarray(starts, dtype=np.int64),
            np.ascontiguousarray(ends, dtype=np.int64),
            source_file=source_file,
            source_lineno=source_lineno,
            tag=tag,
            stats=stats,
            work=None if work is None else np.array(work, dtype=np.float64),
            thread_ids=None
            if thread_ids is None
            else np.array(thread_ids, dtype=np.int64),
        )

    if offset != len(buffer):
        raise TraceFormatError(
            f"{path}: {len(buffer) - offset} trailing byte(s) after the last region",
        )
    return rank, regions, metadata


def read_trace(path) -> tuple:
    """Read one rank's trace file.

    See :func:`read_trace_with_metadata` for the run-wide values a version-3
    trace also stores.

    Parameters
    ----------
    path : str or Path
        A ``.spt`` file written by ``sp_finalize()``.

    Returns
    -------
    tuple
        ``(rank, regions)``, where ``regions`` maps a region name to
        ``(start_times, end_times)`` int64 arrays in nanoseconds - exactly the
        shape :class:`~scope_profiler.profile_manager.RankPayload` carries.
        Each value also carries ``.source_file`` / ``.source_lineno``
        attributes (both None on a version-1 trace, or a region registered
        without ``sp_region_at()``), without changing how it unpacks.

    Raises
    ------
    TraceFormatError
        If the file is not a trace, is truncated, or was written by a newer
        format version.
    """
    rank, regions, _ = read_trace_with_metadata(path)
    return rank, regions


def find_traces(inputs) -> list:
    """Collect native output files from paths, directories, or a mix of both.

    Parameters
    ----------
    inputs : path or sequence of paths
        Files to read, and/or directories to search (non-recursively) for
        ``*.spt`` traces and ``*_rank<NNNNN>.h5`` per-rank profiles.

    Returns
    -------
    list of Path
        The files, sorted, with duplicates removed.

    Raises
    ------
    FileNotFoundError
        If an input does not exist, or a directory holds neither kind of file.
    """
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]

    found = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            in_dir = sorted(
                [*path.glob(f"*{TRACE_SUFFIX}"), *path.glob(RANK_HDF5_GLOB)],
            )
            if not in_dir:
                raise FileNotFoundError(
                    f"no {TRACE_SUFFIX} traces and no per-rank {HDF5_SUFFIX} "
                    f"profiles in {path}",
                )
            found.extend(in_dir)
        elif path.exists():
            found.append(path)
        else:
            raise FileNotFoundError(f"no such file or directory: {path}")

    return sorted(set(found))


def thread_columns(threads, origin_ns: int = 0) -> dict:
    """Turn :class:`~scope_profiler.concurrency.ThreadInfo` rows back into columns.

    The inverse of :func:`~scope_profiler.concurrency.lane_tables_from_columns`
    for the thread table: timestamps come back as integer nanoseconds, shifted
    by ``origin_ns``, and unknown values as
    :data:`~scope_profiler.concurrency.UNKNOWN`.

    Parameters
    ----------
    threads : list of ThreadInfo
        One rank's threads.
    origin_ns : int, optional
        Added to the start and end times, which the rows hold relative to the
        start of their run.

    Returns
    -------
    dict
        ``index``, ``name``, ``ident``, ``native_id``, ``daemon``,
        ``start_ns``, ``end_ns`` and ``cpu_ns`` columns.
    """
    from scope_profiler.concurrency import UNKNOWN

    def ns(seconds, shift):
        return UNKNOWN if seconds is None else round(seconds * 1e9) + shift

    return {
        "index": np.array([t.index for t in threads], dtype=np.int64),
        "name": [t.name for t in threads],
        "ident": np.array([t.ident for t in threads], dtype=np.int64),
        "native_id": np.array([t.native_id for t in threads], dtype=np.int64),
        "daemon": np.array([t.daemon for t in threads], dtype=np.int8),
        "start_ns": np.array(
            [ns(t.start_time, origin_ns) for t in threads],
            dtype=np.int64,
        ),
        "end_ns": np.array(
            [ns(t.end_time, origin_ns) for t in threads], dtype=np.int64
        ),
        "cpu_ns": np.array([ns(t.cpu_time, 0) for t in threads], dtype=np.int64),
    }


def read_native_h5(path) -> tuple:
    """Read the per-rank HDF5 profile an ``SP_USE_HDF5`` C build writes.

    The file is an ordinary schema-2 profile holding one rank, so this is
    :func:`~scope_profiler.read_h5` plus a regrouping into the ``(rank,
    regions)`` shape :func:`read_trace` returns - which is what lets one
    import mix directly-written HDF5 with ``.spt`` traces from other ranks.

    Parameters
    ----------
    path : str or Path
        An ``.h5`` file written by ``sp_finalize()``. A file holding several
        ranks (a merged profile) is accepted too, and contributes all of them.

    Returns
    -------
    tuple
        ``(ranks, metadata, threads)``, where ``ranks`` maps a rank to its
        ``{region name: Region}``, ``metadata`` is the run metadata stored
        in the file and ``threads`` maps a rank to its thread table, as
        columns with absolute timestamps.
    """
    from scope_profiler.h5reader import read_h5

    results = read_h5(path)
    ranks: dict = {}
    for region in results.get_regions():
        for rank, data in region.regions.items():
            ranks.setdefault(int(rank), {})[region.name] = data
    origin = int(results.metadata.get("start_time_ns", 0))
    threads = {
        int(rank): thread_columns(rows, origin)
        for rank, rows in results.threads.items()
    }
    return ranks, dict(results.metadata), threads


def read_native_ranks(path) -> tuple:
    """Read one native output file, whichever of the two formats it is in.

    The format-agnostic entry point: callers that must accept whatever a
    native build happened to write - :func:`load_traces` and
    ``ProfileManager.finalize(native_traces=...)`` - go through this rather
    than choosing :func:`read_trace` or :func:`read_native_h5` by suffix
    themselves.

    Parameters
    ----------
    path : str or Path
        A ``.spt`` trace or an ``.h5`` profile written by ``sp_finalize()``.

    Returns
    -------
    tuple
        ``(ranks, metadata, threads)``, where ``ranks`` maps a rank to its
        ``{region name: Region}`` and ``threads`` a rank to its thread table
        (columns with absolute timestamps; absent for a rank that recorded
        none). A ``.spt`` trace contributes exactly one rank and the few
        values it stores (see :func:`read_trace_with_metadata`); an ``.h5``
        file contributes every rank it holds (one, as ``sp_finalize()``
        writes it) and the metadata it stores.
    """
    if Path(path).suffix == HDF5_SUFFIX:
        return read_native_h5(path)

    rank, regions, metadata = read_trace_with_metadata(path)
    table = metadata.pop("threads", None)
    threads = {rank: table} if table is not None and len(table["index"]) else {}
    return (
        {
            rank: {
                name: region_trace.to_region() for name, region_trace in regions.items()
            },
        },
        metadata,
        threads,
    )


def load_traces(inputs, label: str | None = None):
    """Read native output into the standard post-processing API.

    Both formats are accepted, and mix: ``.spt`` traces from a Fortran or
    plain C build, and the per-rank ``.h5`` profiles an ``SP_USE_HDF5`` C
    build writes. Every rank of a run lands in one result either way.

    Parameters
    ----------
    inputs : path or sequence of paths
        Files and/or directories containing them (see :func:`find_traces`).
    label : str, optional
        Name for the run in summaries, charts and exports.

    Returns
    -------
    ProfilingResults
        The same object a Python run produces, so every summary, plot and
        exporter works on it unchanged.

    Raises
    ------
    TraceFormatError
        If two files claim the same rank.
    """
    from scope_profiler.concurrency import UNKNOWN, lane_tables_from_columns
    from scope_profiler.mpi_region import MPIRegion
    from scope_profiler.results import ProfilingResults

    paths = find_traces(inputs)
    tables: dict = {}

    per_region: dict = {}
    seen_ranks: dict = {}
    # A directly-written HDF5 file carries the environment its rank recorded
    # (hostname, timestamp, ...). Keep the lowest rank's, the way a merged
    # run stores rank 0's, and let the fields derived below override it.
    file_metadata: dict = {}
    metadata_rank: int | None = None
    earliest = None
    for path in paths:
        ranks, metadata, threads = read_native_ranks(path)
        tables.update(threads)
        for rank, regions in sorted(ranks.items()):
            if rank in seen_ranks:
                raise TraceFormatError(
                    f"{path} and {seen_ranks[rank]} both claim rank {rank}; "
                    f"pass the MPI rank to sp_init() so each rank writes its own",
                )
            seen_ranks[rank] = path
            if metadata and (metadata_rank is None or rank < metadata_rank):
                file_metadata = metadata
                metadata_rank = rank
            for name, region in regions.items():
                per_region.setdefault(name, {})[rank] = region
                starts = region.start_times_ns
                if starts.size:
                    first = int(starts[0])
                    earliest = first if earliest is None else min(earliest, first)

    for table in tables.values():
        # A thread starts before its first call, and the main thread when the
        # profiler was created: the origin is the earliest of all of them.
        starts = table["start_ns"][table["start_ns"] != UNKNOWN]
        if starts.size:
            first = int(starts.min())
            earliest = first if earliest is None else min(earliest, first)

    metadata = dict(file_metadata)
    metadata.update({"source": "native", "trace_format_version": FORMAT_VERSION})
    if earliest is not None:
        # The timeline origin, exactly as a Python run records it at setup().
        metadata["start_time_ns"] = earliest
    if label is not None:
        metadata["label"] = label

    origin = 0 if earliest is None else earliest
    thread_rows = {}
    for rank, table in tables.items():
        shifted = dict(table)
        for column in ("start_ns", "end_ns"):
            values = np.asarray(table[column], dtype=np.int64)
            shifted[column] = np.where(values == UNKNOWN, UNKNOWN, values - origin)
        thread_rows[rank] = lane_tables_from_columns(rank, {"threads": shifted})[0]

    return ProfilingResults(
        {
            name: MPIRegion(name=name, regions=dict(sorted(ranks.items())))
            for name, ranks in per_region.items()
        },
        metadata=metadata,
        num_ranks=len(seen_ranks),
        file_path=label or "native_trace",
        threads=thread_rows,
    )


def parse_work_units(specs) -> list[tuple[str, str]]:
    """``["b4.*=cell", ...]`` as ``[("b4.*", "cell"), ...]``, in the order given.

    Raises
    ------
    ValueError
        If a spec has no ``=``, or an empty pattern or unit.
    """
    pairs = []
    for spec in specs or ():
        pattern, sep, unit = str(spec).partition("=")
        if not sep or not pattern.strip() or not unit.strip():
            raise ValueError(f"--work-unit expects PATTERN=UNIT, got {spec!r}")
        pairs.append((pattern.strip(), unit.strip()))
    return pairs


def apply_work_units(results, work_units) -> int:
    """Give the work of the regions whose names match a pattern its unit.

    ``sp_work()`` in C and Fortran reports an amount without a unit; this sets
    ``work_unit``, the field ``work_unit`` of the Python API writes, on every
    call of a matching region that reported work and has no unit yet. The first
    matching pattern (``fnmatch``, on the region name) wins.

    Parameters
    ----------
    results : ProfilingResults
        The run, changed in place.
    work_units : sequence of (str, str)
        ``(pattern, unit)`` pairs, e.g. ``[("b4.*", "cell")]``.

    Returns
    -------
    int
        The number of regions that got a unit.
    """
    import fnmatch

    changed = 0
    for region in results.get_regions():
        unit = next(
            (
                u
                for pattern, u in work_units
                if fnmatch.fnmatchcase(region.name, pattern)
            ),
            None,
        )
        if unit is None:
            continue
        touched = False
        for data in region.regions.values():
            for values in data.event_metadata:
                if "work" in values and values.get("work_unit") is None:
                    values["work_unit"] = unit
                    touched = True
        changed += touched
    return changed


def write_results(results, output_path):
    """Write any :class:`ProfilingResults` out as a standard HDF5 file.

    Goes through :class:`~scope_profiler.h5writer.ProfilingWriter`, so the
    result has exactly the layout a Python run produces - which is what lets
    an imported (or merged) run be read back by
    :func:`~scope_profiler.read_h5` and fed to every plot and exporter.

    Parameters
    ----------
    results : ProfilingResults
        The run to write.
    output_path : str or Path
        HDF5 file to create.

    Returns
    -------
    Path
        The file that was written.
    """
    from scope_profiler.h5writer import ProfilingWriter
    from scope_profiler.profile_manager import RankPayload

    output_path = Path(output_path)

    # Regroup by rank: the writer emits one group per rank, as finalize() does.
    by_rank: dict = {}
    sources_by_rank: dict = {}
    tags_by_rank: dict = {}
    call_stats_by_rank: dict = {}
    metadata_by_rank: dict = {}
    for region in results.get_regions():
        for rank, data in region.regions.items():
            # Position 5 is the thread column (see RankPayload.regions).
            by_rank.setdefault(rank, {})[region.name] = (
                data.start_times_ns,
                data.end_times_ns,
                None,
                None,
                None,
                data.thread_ids,
            )
            if data.tags:
                tags_by_rank.setdefault(rank, {})[region.name] = tuple(data.tags)
            if data.stored_summary is not None:
                # A sampled region: its events are a subset of its calls, and
                # the stored statistics are the exact ones for every call.
                call_stats_by_rank.setdefault(rank, {})[region.name] = dict(
                    data.stored_summary,
                )
            if any(data.event_metadata):
                # The work sp_work() reported, and any other per-call
                # metadata a merged Python profile carries.
                metadata_by_rank.setdefault(rank, {})[region.name] = list(
                    data.event_metadata,
                )
            if data.source_file is not None:
                # Carried through so an import keeps the location a region was
                # registered at (sp_region_at(), or a Python decorator), which
                # `inspect` and the reports show next to the region name.
                sources_by_rank.setdefault(rank, {})[region.name] = (
                    data.source_file,
                    -1 if data.source_lineno is None else data.source_lineno,
                    data.source_text or "",
                )

    likwid = results.get_likwid_regions()
    with ProfilingWriter(output_path, results.metadata, repack=True) as writer:
        for rank in sorted(set(by_rank) | set(likwid)):
            writer.write_rank(
                rank,
                RankPayload(
                    regions=by_rank.get(rank, {}),
                    likwid=likwid.get(rank, {}),
                    likwid_environment={},
                    sources=sources_by_rank.get(rank),
                    tags=tags_by_rank.get(rank),
                    call_stats=call_stats_by_rank.get(rank),
                    event_metadata=metadata_by_rank.get(rank),
                    lanes={"threads": thread_columns(results.threads[rank])}
                    if results.threads.get(rank)
                    else None,
                ),
            )
    return output_path


def convert_traces(inputs, output_path, label: str | None = None, work_units=None):
    """Convert Fortran traces into a standard scope-profiler HDF5 file.

    The result is indistinguishable from one a Python run wrote, so
    ``scope-profiler plot`` / ``inspect`` and :func:`~scope_profiler.read_h5`
    work on it directly.

    Parameters
    ----------
    inputs : path or sequence of paths
        Trace files and/or directories containing them.
    output_path : str or Path
        HDF5 file to write.
    label : str, optional
        Name for the run; defaults to the output file's stem.
    work_units : sequence of (str, str), optional
        ``(pattern, unit)`` pairs giving the work of matching regions a unit
        (see :func:`apply_work_units`).

    Returns
    -------
    Path
        The file that was written.
    """
    output_path = Path(output_path)
    results = load_traces(inputs, label=label or output_path.stem)
    if work_units:
        apply_work_units(results, work_units)
    return write_results(results, output_path)
