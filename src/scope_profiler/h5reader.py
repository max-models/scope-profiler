"""Parsing of merged HDF5 profiling output files.

The public entry points are
:meth:`ProfilingResults.from_h5 <scope_profiler.results.ProfilingResults.from_h5>`
and its module-level twin :func:`read_h5`; both return a plain
:class:`~scope_profiler.results.ProfilingResults`. This module holds only the
HDF5 parsing that turns a merged file into that object's constructor
arguments.
"""

import json
from copy import copy
from pathlib import Path

import numpy as np

from scope_profiler.h5schema import HDF5SchemaError, migrate_schema, read_schema_version
from scope_profiler.likwid_data import LIKWID_GROUP, LikwidRegionResult
from scope_profiler.mpi_region import MPIRegion
from scope_profiler.perf_events import PerfEventTotals
from scope_profiler.region import Region
from scope_profiler.results import ProfilingResults


class SummaryDataUnavailable(ValueError):
    """Raised when a file predates fixed-size schema-2 summary columns."""


class CorruptProfileError(OSError):
    """Raised when a profiling file cannot be opened as HDF5 at all.

    The common cause is a run that was killed while writing, leaving a
    truncated file behind. h5py reports that as a bare ``OSError`` naming
    neither the file nor what the caller was trying to do, so it is re-raised
    here with both. It stays an ``OSError`` so existing handlers keep working.
    """


def _open_h5(file_path):
    """Open a profiling file, reporting an unreadable one in context."""
    # Imported here, not at module level: ``import scope_profiler`` (and so
    # every library that ships regions) should not pay for h5py up front.
    import h5py

    try:
        return h5py.File(file_path, "r")
    except OSError as exc:
        raise CorruptProfileError(
            f"{file_path} is not a readable HDF5 profiling file. A run that was "
            "interrupted while writing leaves a truncated file behind; the "
            f"underlying error was: {exc}",
        ) from exc


_SUMMARY_DATASET = "summary_statistics"
_SUMMARY_FIELDS = frozenset(
    {
        "total",
        "minimum",
        "maximum",
        "first",
        "last",
        "start_minimum",
        "end_maximum",
        "gpu_count",
        "gpu_total",
        "mean",
        "m2",
    },
)
_SUMMARY_ROW_DATASETS = (
    "region_ids",
    "ranks",
    "event_counts",
    "source_lines",
    "source_files",
    "source_texts",
    "tags",
    _SUMMARY_DATASET,
)


def _validate_summary_index(index, num_region_names: int) -> int:
    """Validate fixed-size row columns before constructing summary objects."""
    missing = [name for name in _SUMMARY_ROW_DATASETS if name not in index]
    if missing:
        raise HDF5SchemaError(
            "schema-2 summary index is missing dataset(s): " + ", ".join(missing),
        )
    row_count = len(index["region_ids"])
    for name in _SUMMARY_ROW_DATASETS:
        dataset = index[name]
        if dataset.ndim != 1 or len(dataset) != row_count:
            raise HDF5SchemaError(
                f"rank_region_index/{name} must be one-dimensional with "
                f"{row_count} rows, got shape {dataset.shape}",
            )

    fields = index[_SUMMARY_DATASET].dtype.names
    missing_fields = sorted(_SUMMARY_FIELDS - set(fields or ()))
    if missing_fields:
        raise HDF5SchemaError(
            "summary_statistics is missing field(s): " + ", ".join(missing_fields),
        )

    region_ids = index["region_ids"][()]
    if len(region_ids) and (
        np.any(region_ids < 0) or np.any(region_ids >= num_region_names)
    ):
        raise HDF5SchemaError("summary index contains an out-of-range region id")
    ranks = index["ranks"][()]
    pairs = list(zip(region_ids.tolist(), ranks.tolist()))
    if len(set(pairs)) != len(pairs):
        raise HDF5SchemaError("summary index contains a duplicate rank/region row")
    return row_count


def _selection_set(values, *, coerce):
    if values is None:
        return None
    if isinstance(values, (str, int)):
        values = [values]
    return {coerce(value) for value in values}


def _decode_attribute(value):
    """Convert an HDF5 attribute into a plain Python value.

    h5py hands back list-valued attributes (e.g. the loaded modules) as numpy
    arrays of bytes; callers want a list of ``str``.
    """
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return [_decode_attribute(item) for item in value.tolist()]
    return value


def _read_rank_placement(metadata_group) -> list[dict]:
    """Per-rank CPU affinity and NUMA nodes from the optional dataset."""
    dataset = metadata_group.get("rank_placement")
    if dataset is None:
        return []
    from scope_profiler.placement import decode_placement

    return decode_placement(dataset[()].tolist())


def _read_likwid_group(group) -> dict:
    """Rebuild the LIKWID results stored under one rank's ``likwid`` group.

    Returns
    -------
    dict
        Region tag -> :class:`~scope_profiler.likwid_data.LikwidRegionResult`.
    """
    results = {}
    regions = group.get("regions")
    if regions is None:
        return results

    for region_grp in regions.values():
        attrs = region_grp.attrs
        tag = _decode_attribute(attrs.get("tag", ""))
        results[tag] = LikwidRegionResult(
            tag=tag,
            group_id=int(attrs.get("group_id", -1)),
            group_name=_decode_attribute(attrs.get("group_name", "")),
            cpus=[int(c) for c in region_grp["cpus"][()]],
            times=region_grp["times"][()],
            call_counts=region_grp["call_counts"][()],
            event_names=list(_decode_attribute(attrs.get("event_names", []))),
            # Absent in files written before counter names were recorded.
            counter_names=list(_decode_attribute(attrs.get("counter_names", []))),
            events=region_grp["events"][()],
            metric_names=list(_decode_attribute(attrs.get("metric_names", []))),
            metrics=region_grp["metrics"][()],
            source=_decode_attribute(attrs.get("source", "")),
        )
    return results


def _read_perf_events_group(group) -> dict:
    """Read aggregated ``perf_event_open`` counts keyed by region name."""
    return {
        name: PerfEventTotals(
            calls=int(region.attrs.get("calls", 0)),
            values={
                event: int(value)
                for event, value in zip(
                    _decode_attribute(region.attrs.get("event_names", [])),
                    region["values"][()],
                )
            },
        )
        for name, region in group.items()
    }


def _read_line_profile_group(group) -> list:
    """Read one rank's persisted line-profiler records."""
    records = []
    for function_grp in group.values():
        attrs = function_grp.attrs
        # Recorded since the source travels with the timings; older files
        # leave a reader to find the source file itself.
        source = (
            {
                "source": _decode_attribute(attrs["source"]),
                "source_first_lineno": int(attrs["source_first_lineno"]),
            }
            if "source" in attrs and "source_first_lineno" in attrs
            else {}
        )
        records.append(
            {
                **source,
                "region": _decode_attribute(attrs.get("region", "")),
                "filename": _decode_attribute(attrs.get("filename", "")),
                "function": _decode_attribute(attrs.get("function", "")),
                "first_lineno": int(attrs.get("first_lineno", 0)),
                "line_numbers": function_grp["line_numbers"][()],
                "hits": function_grp["hits"][()],
                "times": function_grp["times"][()],
                "unit": float(attrs.get("unit", 1.0)),
            },
        )
    return records


def _validate_event_index(offsets, counts, num_events: int, file_path: str) -> None:
    """Check the region index really partitions the shared event columns.

    The writer appends each rank's regions back to back, so the rows are a
    contiguous, non-overlapping cover of the event columns. A file where that
    no longer holds has been damaged - most plausibly truncated - and
    reading it anyway would hand a region another region's calls, or slice
    past the end and silently return fewer calls than the run recorded.
    Neither failure is visible in the numbers that come out, so it is checked
    here rather than trusted.
    """
    if offsets.size == 0:
        return
    starts = offsets.astype(np.int64, copy=False)
    ends = starts + counts.astype(np.int64, copy=False)
    if ends.max() > num_events:
        raise CorruptProfileError(
            f"{file_path} claims {int(ends.max())} recorded events but its event "
            f"columns hold {num_events}. The file is truncated or damaged.",
        )
    order = np.argsort(starts, kind="stable")
    ordered_starts, ordered_ends = starts[order], ends[order]
    if np.any(ordered_starts[1:] < ordered_ends[:-1]):
        raise CorruptProfileError(
            f"{file_path} has overlapping region rows in its event index. "
            "The file is damaged.",
        )


def _read_lane_tables(h5file) -> tuple[dict, dict]:
    """Read the run's thread and task tables, keyed by rank.

    Absent on every file written by a run that did not track threads, which
    is why this returns two empty dicts rather than raising.
    """
    from scope_profiler.concurrency import lane_tables_from_columns

    def columns(group_name, names):
        if group_name not in h5file:
            return {}
        group = h5file[group_name]
        return {name: group[name][()] for name in names if name in group}

    threads = columns(
        "thread_table",
        (
            "ranks",
            "index",
            "ident",
            "native_id",
            "daemon",
            "name",
            "start_ns",
            "end_ns",
            "cpu_ns",
        ),
    )
    tasks = columns(
        "task_table",
        (
            "ranks",
            "index",
            "kind",
            "name",
            "coro_name",
            "thread_index",
            "created_ns",
            "done_ns",
            "steps",
            "running_ns",
            "suspended_ns",
        ),
    )

    def by_rank(table, key, position):
        rows_by_rank: dict[int, list] = {}
        if not table:
            return rows_by_rank
        ranks = table["ranks"]
        for rank in sorted({int(value) for value in ranks}):
            mask = ranks == rank
            sliced = {
                name: values[mask] for name, values in table.items() if name != "ranks"
            }
            rows = lane_tables_from_columns(rank, {key: sliced})[position]
            if rows:
                rows_by_rank[rank] = rows
        return rows_by_rank

    return by_rank(threads, "threads", 0), by_rank(tasks, "tasks", 1)


def _summary_aggregate(summary_statistics, row: int, count: int) -> dict:
    """Return one summary row as the ``aggregate`` dict a Region stores.

    Exclusive time is not part of the row; it defaults to the total, which is
    exact for a region with no children.
    """
    aggregate = {
        "count": count,
        **{
            field: (
                float(summary_statistics[field][row])
                if field in {"mean", "m2"}
                else int(summary_statistics[field][row])
            )
            for field in summary_statistics.dtype.names
        },
    }
    aggregate["exclusive"] = aggregate["total"]
    return aggregate


def _read_columnar_regions(h5file) -> tuple[dict, list[str], dict]:
    """Read schema-2 shared event columns into the existing Region API.

    Every column is read once, whole, and then sliced in memory. Indexing the
    HDF5 datasets row by row instead costs a file round trip per row and per
    field, which dominates the read of any real run: on a 128-rank file with
    40 regions each (5120 rows, 2.6M events) that was 2.3s against 0.1s here.
    The per-region timing arrays are numpy *views* into the shared columns
    rather than copies, so holding them costs no more than the columns do.
    """
    names = [_decode_attribute(value) for value in h5file["region_table/names"][()]]
    index = h5file["rank_region_index"]
    events = h5file["events"]

    region_ids = index["region_ids"][()]
    ranks = index["ranks"][()]
    offsets = index["event_offsets"][()]
    counts = index["event_counts"][()]
    source_lines = index["source_lines"][()]
    source_files = index["source_files"][()]
    source_texts = index["source_texts"][()]
    tag_blobs = index["tags"][()]
    metadata_blobs = index["event_metadata"][()] if "event_metadata" in index else None
    # Absent in files written before the run stored its own exclusive totals;
    # _NO_EXCLUSIVE_TOTAL marks a row whose writer did not compute one. Either
    # way the reader falls back to reconstructing the nesting on demand.
    totals_column = (
        index["exclusive_totals"][()] if "exclusive_totals" in index else None
    )
    # Present only in files where some region kept fewer events than calls
    # (native timeline sampling); such a row's summary holds the exact
    # statistics of every call.
    call_counts = index["call_counts"][()] if "call_counts" in index else None
    summary_column = (
        index[_SUMMARY_DATASET][()]
        if call_counts is not None and _SUMMARY_DATASET in index
        else None
    )

    # Schema 3 stores each run's start gaps and durations rather than absolute
    # timestamps (see h5writer.encode_start_deltas). Both encodings hold the
    # same information; which one a file uses is visible from the column names,
    # so a schema-2 file written by an older version still reads here.
    delta_encoded = "start_deltas" in events
    if delta_encoded:
        start_times = events["start_deltas"][()]
        end_times = events["durations"][()]
    else:
        start_times = events["start_times"][()]
        end_times = events["end_times"][()]
    _validate_event_index(offsets, counts, start_times.size, file_path=h5file.filename)
    gpu_column = events["gpu_durations"][()] if "gpu_durations" in events else None
    call_column = events["call_ids"][()] if "call_ids" in events else None
    parent_column = events["parent_ids"][()] if "parent_ids" in events else None
    thread_column = events["thread_ids"][()] if "thread_ids" in events else None
    task_column = events["task_ids"][()] if "task_ids" in events else None
    await_column = events["await_ns"][()] if "await_ns" in events else None

    per_region: dict[str, dict[int, Region]] = {name: {} for name in names}
    exclusive_totals: dict[str, dict[int, int]] = {}
    for row in range(len(region_ids)):
        name = names[int(region_ids[row])]
        rank = int(ranks[row])
        if totals_column is not None and totals_column[row] >= 0:
            exclusive_totals.setdefault(name, {})[rank] = int(totals_column[row])
        offset = int(offsets[row])
        event_slice = slice(offset, offset + int(counts[row]))
        if delta_encoded:
            # Each (rank, region) row is one encoded run, so it decodes on its
            # own: a cumulative sum for the starts, then the durations added
            # back on to recover the ends.
            row_starts = np.cumsum(start_times[event_slice])
            row_ends = row_starts + end_times[event_slice]
        else:
            row_starts = start_times[event_slice]
            row_ends = end_times[event_slice]
        gpu_durations = None
        if gpu_column is not None:
            candidate = gpu_column[event_slice]
            if np.any(candidate >= 0):
                gpu_durations = candidate
        call_ids = call_column[event_slice] if call_column is not None else None
        parent_ids = parent_column[event_slice] if parent_column is not None else None
        thread_ids = thread_column[event_slice] if thread_column is not None else None
        task_ids = task_column[event_slice] if task_column is not None else None
        await_times = await_column[event_slice] if await_column is not None else None
        event_metadata = (
            json.loads(_decode_attribute(metadata_blobs[row]) or "[]")
            if metadata_blobs is not None
            else None
        )
        if not event_metadata:
            event_metadata = None
        source_line = int(source_lines[row])
        aggregate = None
        if (
            call_counts is not None
            and summary_column is not None
            and int(call_counts[row]) != int(counts[row])
        ):
            aggregate = _summary_aggregate(summary_column, row, int(call_counts[row]))
            if totals_column is not None and totals_column[row] >= 0:
                aggregate["exclusive"] = int(totals_column[row])
        per_region[name][rank] = Region(
            row_starts,
            row_ends,
            aggregate=aggregate,
            gpu_durations=gpu_durations,
            call_ids=call_ids,
            parent_ids=parent_ids,
            thread_ids=thread_ids,
            task_ids=task_ids,
            await_times=await_times,
            event_metadata=event_metadata,
            source_file=_decode_attribute(source_files[row]) or None,
            source_lineno=source_line if source_line >= 0 else None,
            source_text=_decode_attribute(source_texts[row]) or None,
            tags=tuple(json.loads(_decode_attribute(tag_blobs[row]) or "[]")),
        )
    return per_region, names, exclusive_totals


def _read_aggregate_regions(h5file):
    """Read the compact aggregate-only storage layout."""
    names = [_decode_attribute(value) for value in h5file["region_table/names"][()]]
    index = h5file["rank_region_index"]
    per_region = {name: {} for name in names}
    fields = [
        (key, index[key][()])
        for key in (
            "region_ids",
            "ranks",
            "aggregate_counts",
            "aggregate_totals",
            "aggregate_minimums",
            "aggregate_maximums",
            "aggregate_exclusives",
        )
    ]
    work = index["aggregate_work"][()] if "aggregate_work" in index else None
    for row, values in enumerate(zip(*(array for _, array in fields))):
        region_id, rank, count, total, minimum, maximum, exclusive = values
        aggregate = {
            "count": int(count),
            "total": int(total),
            "minimum": int(minimum),
            "maximum": int(maximum),
            "exclusive": int(exclusive),
        }
        if work is not None and np.isfinite(work[row]):
            aggregate["work"] = float(work[row])
        per_region[names[int(region_id)]][int(rank)] = Region(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            aggregate=aggregate,
        )
    return per_region, names, {}


def load_h5(file_path: str | Path, verbose: bool = False) -> dict:
    """
    Parse a merged profiling file into :class:`ProfilingResults` arguments.

    This is the parsing half of
    :meth:`~scope_profiler.results.ProfilingResults.from_h5`, kept separate so
    the analysis layer does not depend on h5py. Call ``from_h5`` or
    :func:`read_h5` instead unless you are building a ``ProfilingResults``
    subclass of your own.

    Parameters
    ----------
    file_path : str | Path
        Path to the merged HDF5 file containing profiling data.
    verbose : bool, optional
        Print each rank group as it is read (default: False).

    Returns
    -------
    dict
        Keyword arguments for :class:`~scope_profiler.results.ProfilingResults`.

    Raises
    ------
    FileNotFoundError
        If the specified HDF5 file does not exist.
    """
    # Importing registers optional third-party HDF5 filters (notably Zstd)
    # before any compressed dataset is opened. Built-in filters need nothing.
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass

    file_path = Path(file_path)
    num_ranks = 0
    metadata: dict = {}
    # rank -> {tag: LikwidRegionResult}; empty unless the run used LIKWID.
    likwid: dict[int, dict[str, LikwidRegionResult]] = {}
    perf_events: dict[int, dict] = {}
    line_profile: dict[int, list] = {}
    # Empty unless the run tracked threads; see _read_lane_tables.
    threads: dict[int, list] = {}
    tasks: dict[int, list] = {}
    if not file_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {file_path}")

    # Read the file
    _region_dict = {}
    region_names = []
    exclusive_totals: dict[str, dict[int, int]] = {}
    with _open_h5(file_path) as f:
        schema_version = read_schema_version(f)
        migrate_schema(f, schema_version)
        if "metadata" in f:
            metadata = {
                key: _decode_attribute(value)
                for key, value in f["metadata"].attrs.items()
            }
            placement = _read_rank_placement(f["metadata"])
            if placement:
                metadata["rank_placement"] = placement

        # Schema 2 introduced the shared event columns and schema 3 changed how
        # those columns are encoded, not where they live, so both are read by
        # the same path - a version check that is not >= silently reads a
        # newer file as the pre-columnar layout and finds no regions at all.
        if schema_version >= 2:
            reader = (
                _read_aggregate_regions
                if f.attrs.get("storage_layout", "columnar") == "aggregate"
                else _read_columnar_regions
            )
            _region_dict, region_names, exclusive_totals = reader(f)
            threads, tasks = _read_lane_tables(f)
            recorded_ranks = f["rank_region_index/ranks"][()]
            inferred_ranks = (
                int(np.max(recorded_ranks)) + 1 if len(recorded_ranks) else 0
            )
            num_ranks = (
                max(int(metadata.get("mpi_size", 1)), inferred_ranks)
                if len(recorded_ranks)
                else 0
            )

        # Iterate over the rank groups in rank order. h5py yields them in
        # name order, which puts "rank10" before "rank2"; pooled statistics
        # sum per-rank arrays in this order, so a stable numeric order is what
        # makes the numbers reproducible and identical to the ones
        # ProfileManager.finalize(return_results=True) computes in memory.
        rank_group_names = sorted(
            (name for name in f if name.startswith("rank") and name[4:].isdigit()),
            key=lambda name: int(name.replace("rank", "")),
        )
        for rank_group_name in rank_group_names:
            rank_group = f[rank_group_name]
            if schema_version == 1:
                num_ranks += 1
            if verbose:
                print(f"{rank_group_name =}")
                print(rank_group_name, rank_group)
            rank = int(rank_group_name.replace("rank", ""))

            if LIKWID_GROUP in rank_group:
                likwid[rank] = _read_likwid_group(rank_group[LIKWID_GROUP])
            if "perf_events" in rank_group:
                perf_events[rank] = _read_perf_events_group(rank_group["perf_events"])
            if "line_profile" in rank_group:
                line_profile[rank] = _read_line_profile_group(
                    rank_group["line_profile"],
                )

            # The per-rank region groups only exist in schema 1; from schema 2
            # on the regions came from the shared columns above.
            if schema_version >= 2 or "regions" not in rank_group:
                continue
            regions_group = rank_group["regions"]

            for region_name, region_grp in regions_group.items():
                region_names.append(region_name)
                attrs = region_grp.attrs
                region = Region(
                    region_grp["start_times"][()],
                    region_grp["end_times"][()],
                    gpu_durations=(
                        region_grp["gpu_durations"][()]
                        if "gpu_durations" in region_grp
                        else None
                    ),
                    call_ids=(
                        region_grp["call_ids"][()] if "call_ids" in region_grp else None
                    ),
                    parent_ids=(
                        region_grp["parent_ids"][()]
                        if "parent_ids" in region_grp
                        else None
                    ),
                    source_file=(
                        _decode_attribute(attrs["source_file"])
                        if "source_file" in attrs
                        else None
                    ),
                    source_lineno=(
                        int(attrs["source_lineno"])
                        if "source_lineno" in attrs
                        else None
                    ),
                    source_text=(
                        _decode_attribute(attrs["source_text"])
                        if "source_text" in attrs
                        else None
                    ),
                    tags=tuple(
                        _decode_attribute(attrs["tags"]) if "tags" in attrs else (),
                    ),
                )
                # Merge if region already exists (from another rank)
                if region_name in _region_dict:
                    _region_dict[region_name][rank] = region
                else:
                    _region_dict[region_name] = {rank: region}

    regions = {
        region_name: MPIRegion(name=region_name, regions=_region_dict[region_name])
        for region_name in dict.fromkeys(region_names)
    }

    return {
        "regions": regions,
        "metadata": metadata,
        "num_ranks": num_ranks,
        "likwid": likwid,
        "perf_events": perf_events,
        "line_profile": line_profile,
        "threads": threads,
        "tasks": tasks,
        "file_path": file_path,
        "exclusive_totals": exclusive_totals,
    }


def load_h5_summary(
    file_path: str | Path,
    verbose: bool = False,
    *,
    include_likwid: bool = True,
    include_line_profile: bool = True,
    regions: str | list[str] | tuple[str, ...] | None = None,
    ranks: int | list[int] | tuple[int, ...] | None = None,
) -> dict:
    """Parse fixed-size profile statistics without reading event datasets.

    Summary columns were added compatibly within schema 2. Files that predate
    them raise :class:`SummaryDataUnavailable`; callers that require broad
    compatibility should use :func:`read_h5_summary`, which falls back to the
    normal eager reader by default.
    """
    file_path = Path(file_path)
    selected_names = _selection_set(regions, coerce=str)
    selected_ranks = _selection_set(ranks, coerce=int)
    if not file_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {file_path}")

    metadata = {}
    likwid = {}
    line_profile = {}
    exclusive_totals = {}
    threads: dict[int, list] = {}
    tasks: dict[int, list] = {}
    with _open_h5(file_path) as h5file:
        schema_version = read_schema_version(h5file)
        migrate_schema(h5file, schema_version)
        # Summary-only reads need the fixed-size rank_region_index, which
        # arrived in schema 2 and is unchanged since. They never touch the
        # event columns, so schema 3's re-encoding of those does not matter
        # here - but an exact ``!= 2`` would refuse every future schema.
        if schema_version < 2:
            raise SummaryDataUnavailable(
                "summary-only reads require a schema-2 or newer profiling file",
            )
        if "metadata" in h5file:
            metadata = {
                key: _decode_attribute(value)
                for key, value in h5file["metadata"].attrs.items()
            }
            placement = _read_rank_placement(h5file["metadata"])
            if placement:
                metadata["rank_placement"] = placement

        # Small enough to read even here: the lane tables have a row per
        # thread and task, not per event, which is what this reader exists to
        # avoid touching.
        threads, tasks = _read_lane_tables(h5file)
        if selected_ranks is not None:
            threads = {
                rank: rows for rank, rows in threads.items() if rank in selected_ranks
            }
            tasks = {
                rank: rows for rank, rows in tasks.items() if rank in selected_ranks
            }

        layout = h5file.attrs.get("storage_layout", "columnar")
        if layout == "aggregate":
            per_region, region_names, exclusive_totals = _read_aggregate_regions(h5file)
            region_names = [
                name
                for name in region_names
                if selected_names is None or name in selected_names
            ]
            per_region = {
                name: {
                    rank: region
                    for rank, region in per_region[name].items()
                    if selected_ranks is None or rank in selected_ranks
                }
                for name in region_names
            }
            region_names = [name for name in region_names if per_region[name]]
            exclusive_totals = {
                name: {
                    rank: total
                    for rank, total in rank_totals.items()
                    if selected_ranks is None or rank in selected_ranks
                }
                for name, rank_totals in exclusive_totals.items()
                if name in per_region
            }
        else:
            index = h5file["rank_region_index"]
            if _SUMMARY_DATASET not in index:
                raise SummaryDataUnavailable(
                    "profiling file has no fixed-size summary statistics",
                )

            all_region_names = [
                _decode_attribute(value) for value in h5file["region_table/names"][()]
            ]
            row_count = _validate_summary_index(index, len(all_region_names))
            all_region_ids = index["region_ids"][()]
            all_ranks = index["ranks"][()]
            keep = np.ones(row_count, dtype=bool)
            if selected_names is not None:
                keep &= np.fromiter(
                    (
                        all_region_names[int(region_id)] in selected_names
                        for region_id in all_region_ids
                    ),
                    dtype=bool,
                    count=row_count,
                )
            if selected_ranks is not None:
                keep &= np.isin(all_ranks, list(selected_ranks))
            selected_rows = np.flatnonzero(keep)

            def read_selected(name):
                dataset = index[name]
                if len(selected_rows):
                    return dataset[selected_rows]
                return np.empty(0, dtype=dataset.dtype)

            region_ids = all_region_ids[selected_rows]
            row_ranks = all_ranks[selected_rows]
            counts = (
                read_selected("call_counts")
                if "call_counts" in index
                else read_selected("event_counts")
            )
            source_lines = read_selected("source_lines")
            source_files = read_selected("source_files")
            source_texts = read_selected("source_texts")
            tag_blobs = read_selected("tags")
            summary_statistics = read_selected(_SUMMARY_DATASET)
            exclusive_column = (
                read_selected("exclusive_totals")
                if "exclusive_totals" in index
                else None
            )

            used_region_ids = {int(region_id) for region_id in region_ids}
            region_names = [
                name
                for region_id, name in enumerate(all_region_names)
                if region_id in used_region_ids
            ]
            per_region = {name: {} for name in region_names}
            for row, (region_id, rank, count) in enumerate(
                zip(region_ids, row_ranks, counts),
            ):
                name = all_region_names[int(region_id)]
                rank = int(rank)
                aggregate = {
                    "count": int(count),
                    **{
                        field: (
                            float(summary_statistics[field][row])
                            if field in {"mean", "m2"}
                            else int(summary_statistics[field][row])
                        )
                        for field in summary_statistics.dtype.names
                    },
                }
                exclusive = (
                    int(exclusive_column[row])
                    if exclusive_column is not None and exclusive_column[row] >= 0
                    else aggregate["total"]
                )
                aggregate["exclusive"] = exclusive
                if exclusive_column is not None and exclusive_column[row] >= 0:
                    exclusive_totals.setdefault(name, {})[rank] = exclusive
                source_line = int(source_lines[row])
                per_region[name][rank] = Region(
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    aggregate=aggregate,
                    source_file=_decode_attribute(source_files[row]) or None,
                    source_lineno=source_line if source_line >= 0 else None,
                    source_text=_decode_attribute(source_texts[row]) or None,
                    tags=tuple(json.loads(_decode_attribute(tag_blobs[row]) or "[]")),
                    event_data_available=False,
                )

        rank_group_names = sorted(
            (name for name in h5file if name.startswith("rank") and name[4:].isdigit()),
            key=lambda name: int(name[4:]),
        )
        for rank_group_name in rank_group_names:
            rank_group = h5file[rank_group_name]
            rank = int(rank_group_name[4:])
            if selected_ranks is not None and rank not in selected_ranks:
                continue
            if verbose:
                print(f"rank_group_name = {rank_group_name!r}")
            if include_likwid and LIKWID_GROUP in rank_group:
                likwid[rank] = _read_likwid_group(rank_group[LIKWID_GROUP])
            if include_line_profile and "line_profile" in rank_group:
                line_profile[rank] = _read_line_profile_group(
                    rank_group["line_profile"],
                )

        recorded_ranks = h5file["rank_region_index/ranks"][()]
        inferred_ranks = int(np.max(recorded_ranks)) + 1 if len(recorded_ranks) else 0
        num_ranks = (
            max(int(metadata.get("mpi_size", 1)), inferred_ranks)
            if len(recorded_ranks)
            else 0
        )

    regions = {
        name: MPIRegion(name=name, regions=per_region[name]) for name in region_names
    }
    return {
        "regions": regions,
        "metadata": metadata,
        "num_ranks": num_ranks,
        "likwid": likwid,
        "line_profile": line_profile,
        "threads": threads,
        "tasks": tasks,
        "file_path": file_path,
        "exclusive_totals": exclusive_totals,
        "event_data_available": False,
    }


def read_h5(file_path: str | Path, verbose: bool = False) -> ProfilingResults:
    """
    Load a merged profiling file for post-processing.

    The discoverable spelling of
    :meth:`ProfilingResults.from_h5
    <scope_profiler.results.ProfilingResults.from_h5>`; the two are
    interchangeable::

        from scope_profiler import read_h5

        results = read_h5("profiling_data.h5")
        results.print_summary()

        solve = results["solve"]        # same as results.get_region("solve")
        solve[0].average_duration       # rank 0, in seconds

    Parameters
    ----------
    file_path : str | Path
        Path to the merged HDF5 file containing profiling data.
    verbose : bool, optional
        Print each rank group as it is read (default: False).

    Returns
    -------
    ProfilingResults
        The run's profiling data. All durations are reported in seconds.

    Raises
    ------
    FileNotFoundError
        If the specified HDF5 file does not exist.
    """
    return ProfilingResults.from_h5(file_path, verbose=verbose)


def read_h5_summary(
    file_path: str | Path,
    verbose: bool = False,
    *,
    fallback: bool = True,
    include_likwid: bool = True,
    include_line_profile: bool = True,
    regions: str | list[str] | tuple[str, ...] | None = None,
    ranks: int | list[int] | tuple[int, ...] | None = None,
) -> ProfilingResults:
    """Load fixed-size statistics, optionally falling back for older files.

    The returned object supports metadata and scalar region statistics. Event,
    timeline, call-stack and percentile APIs intentionally have no per-call
    data; use :func:`read_h5` when those are required.
    """
    try:
        return ProfilingResults(
            **load_h5_summary(
                file_path,
                verbose=verbose,
                include_likwid=include_likwid,
                include_line_profile=include_line_profile,
                regions=regions,
                ranks=ranks,
            ),
        )
    except SummaryDataUnavailable:
        if not fallback:
            raise
        results = read_h5(file_path, verbose=verbose)
        selected_names = _selection_set(regions, coerce=str)
        selected_ranks = _selection_set(ranks, coerce=int)
        if selected_names is not None or selected_ranks is not None:
            results = copy(results)
            results._region_dict = {
                name: MPIRegion(
                    name=name,
                    regions={
                        rank: region
                        for rank, region in mpi_region.regions.items()
                        if selected_ranks is None or rank in selected_ranks
                    },
                )
                for name, mpi_region in results._region_dict.items()
                if selected_names is None or name in selected_names
            }
            results._region_dict = {
                name: region
                for name, region in results._region_dict.items()
                if region.regions
            }
        if not include_likwid or selected_ranks is not None:
            results._likwid = (
                {
                    rank: data
                    for rank, data in results._likwid.items()
                    if selected_ranks is None or rank in selected_ranks
                }
                if include_likwid
                else {}
            )
        if not include_line_profile or selected_ranks is not None:
            results._line_profile = (
                {
                    rank: data
                    for rank, data in results._line_profile.items()
                    if selected_ranks is None or rank in selected_ranks
                }
                if include_line_profile
                else {}
            )
        return results
