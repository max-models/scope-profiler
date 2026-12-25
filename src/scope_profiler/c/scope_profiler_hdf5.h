/* The optional HDF5 backend for the C region API; see scope_profiler.h.
 *
 * Compiled in only when SP_USE_HDF5 is defined, and included from
 * scope_profiler_impl.h so a build without it keeps its "libc and nothing
 * else" dependency set. When it is in, sp_profiler_finalize() writes
 * "<prefix>_rank<NNNNN>.h5" directly, in the same schema-2 layout
 * scope_profiler/h5writer.py produces - so `scope-profiler inspect`, `plot`
 * and read_h5() open a C run's output with no import step.
 *
 * The layout written here is the one-rank case of that schema, and the two
 * files must change together:
 *
 *     /                       attrs: scope_profiler_schema = 2
 *                                    storage_layout = "columnar"
 *     /metadata               attrs only: the run's environment
 *     /region_table/names     [R] variable-length UTF-8, region name per id
 *     /rank_region_index/     [R] one row per (rank, region) pair
 *         region_ids          uint32   id into region_table/names
 *         ranks               uint32   this process's rank, on every row
 *         event_offsets       uint64   where the row's events start
 *         event_counts        uint64   how many it has
 *         source_lines        int64    -1 where unknown
 *         exclusive_totals    int64    -1: "not computed", as for an import
 *         source_files        vlen str "" where unknown
 *         source_texts        vlen str always "" - no source is read here
 *         tags                vlen str JSON list: the region's tag, or "[]"
 *         summary_statistics  compound fixed-size stats, for summary readers
 *         call_counts         uint64   completed calls; only written when a
 *                                      region kept fewer events than calls
 *                                      (sp_profiler_set_region_sampling()),
 *                                      and then its summary row holds the
 *                                      exact statistics of every call
 *     /events/                [N] every event of every region, back to back
 *         start_times         int64    nanoseconds
 *         end_times           int64    nanoseconds
 *         thread_ids          int64    row of thread_table that made the call
 *     /thread_table/          [T] one row per thread, as h5writer writes it
 *         ranks, index, ident, native_id, daemon (always 0), name,
 *         start_ns, end_ns, cpu_ns   times relative to start_time_ns, -1
 *                                    where unknown
 *
 * The other optional per-call columns of that schema (call_ids, parent_ids,
 * gpu_durations, task lanes) are *absent*, which is how the reader is told
 * this run did not record them - it then reconstructs the nesting from the
 * timestamps, thread by thread. Writing them filled with a "missing" value
 * instead would be read as data: every call would share one id and the call
 * graph would collapse to a single node.
 *
 * The writer takes "parts", one per rank: sp_finalize() writes a file of
 * one part, "<prefix>_rank<NNNNN>.h5"; sp_write_merged_profile() writes the
 * parts every rank packed (sp_profiler_finalize_to_buffer()) and rank 0
 * gathered (sp::mpi::finalize() in scope_profiler_mpi.hpp) as one multi-rank
 * file - region names unified, one rank_region_index row per (rank, region),
 * thread_table rows carrying their rank, and mpi_size in the metadata.
 * Nothing here needs MPI or a parallel HDF5 build.
 *
 * The file is published atomically: it is built at a sibling temporary path
 * and rename()d over the destination only once it has closed cleanly, so an
 * interrupted run leaves the previous profile intact rather than a truncated
 * one.
 */
#ifndef SCOPE_PROFILER_HDF5_H
#define SCOPE_PROFILER_HDF5_H

#include <hdf5.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Mirrors h5writer._SUMMARY_DTYPE, field for field. h5py reads the compound
 * back as that numpy dtype, so member names, types and count must match. */
typedef struct {
    int64_t total;
    int64_t minimum;
    int64_t maximum;
    int64_t first;
    int64_t last;
    int64_t start_minimum;
    int64_t end_maximum;
    uint64_t gpu_count;
    int64_t gpu_total;
    double mean;
    double m2;
} sp_h5_summary;

/* h5writer._NO_EXCLUSIVE_TOTAL: an index row whose writer did not compute an
 * exclusive total. Unlike the event columns, this one is a per-row field that
 * has to be present, and the reader does check it for -1. */
#define SP_H5_NOT_RECORDED (-1)

/* Every handle a write needs, so one cleanup path can close whatever was
 * opened - including on the first failure, halfway through. */
typedef struct {
    hid_t file;
    hid_t string_type;
    hid_t summary_type;
} sp_h5_context;

static hid_t sp_h5_string_type(void)
{
    hid_t type = H5Tcopy(H5T_C_S1);

    if (type < 0) {
        return -1;
    }
    if (H5Tset_size(type, H5T_VARIABLE) < 0 || H5Tset_cset(type, H5T_CSET_UTF8) < 0) {
        H5Tclose(type);
        return -1;
    }
    return type;
}

static hid_t sp_h5_summary_type(void)
{
    hid_t type = H5Tcreate(H5T_COMPOUND, sizeof(sp_h5_summary));
    int failed = 0;

    if (type < 0) {
        return -1;
    }
#define SP_H5_FIELD(name, member_type) \
    (failed |= H5Tinsert(type, #name, HOFFSET(sp_h5_summary, name), member_type) < 0)
    SP_H5_FIELD(total, H5T_NATIVE_INT64);
    SP_H5_FIELD(minimum, H5T_NATIVE_INT64);
    SP_H5_FIELD(maximum, H5T_NATIVE_INT64);
    SP_H5_FIELD(first, H5T_NATIVE_INT64);
    SP_H5_FIELD(last, H5T_NATIVE_INT64);
    SP_H5_FIELD(start_minimum, H5T_NATIVE_INT64);
    SP_H5_FIELD(end_maximum, H5T_NATIVE_INT64);
    SP_H5_FIELD(gpu_count, H5T_NATIVE_UINT64);
    SP_H5_FIELD(gpu_total, H5T_NATIVE_INT64);
    SP_H5_FIELD(mean, H5T_NATIVE_DOUBLE);
    SP_H5_FIELD(m2, H5T_NATIVE_DOUBLE);
#undef SP_H5_FIELD
    if (failed) {
        H5Tclose(type);
        return -1;
    }
    return type;
}

/* Attach a scalar attribute of `type` to `target`. */
static int sp_h5_scalar_attribute(hid_t target, const char *name, hid_t type, const void *value)
{
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attribute;
    int failed;

    if (space < 0) {
        return 1;
    }
    attribute = H5Acreate2(target, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Sclose(space);
    if (attribute < 0) {
        return 1;
    }
    failed = H5Awrite(attribute, type, value) < 0;
    H5Aclose(attribute);
    return failed;
}

static int sp_h5_int_attribute(hid_t target, const char *name, int64_t value)
{
    return sp_h5_scalar_attribute(target, name, H5T_NATIVE_INT64, &value);
}

static int sp_h5_string_attribute(hid_t target, hid_t string_type, const char *name, const char *value)
{
    /* A variable-length string attribute is written from a pointer *to* the
     * pointer: the element itself is the char*. */
    const char *element = value != NULL ? value : "";

    return sp_h5_scalar_attribute(target, name, string_type, &element);
}

/* Create a one-dimensional dataset of `count` elements and write `data` into
 * it. A NULL `data` creates the dataset without filling it, for a column
 * written afterwards one hyperslab at a time. */
static int sp_h5_write_dataset(
    hid_t parent,
    const char *name,
    hid_t type,
    hsize_t count,
    const void *data)
{
    hsize_t dims[1];
    hid_t space;
    hid_t dataset;
    int failed;

    dims[0] = count;
    space = H5Screate_simple(1, dims, NULL);
    if (space < 0) {
        return 1;
    }
    dataset = H5Dcreate2(parent, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dataset < 0) {
        H5Sclose(space);
        return 1;
    }
    failed = 0;
    if (count > 0 && data != NULL) {
        failed = H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0;
    }
    H5Dclose(dataset);
    H5Sclose(space);
    return failed;
}

/* Create an empty int64 event column of `count` elements, to be filled one
 * region-sized hyperslab at a time by sp_h5_write_event_slice(). */
static int sp_h5_create_event_column(hid_t events, const char *name, hsize_t count)
{
    return sp_h5_write_dataset(events, name, H5T_NATIVE_INT64, count, NULL);
}

/* Write `count` int64 values at `offset` into an existing event column. */
static int sp_h5_write_event_slice(
    hid_t events,
    const char *name,
    hsize_t offset,
    hsize_t count,
    const int64_t *values)
{
    hsize_t start[1];
    hsize_t block[1];
    hid_t dataset;
    hid_t file_space;
    hid_t memory_space;
    int failed;

    if (count == 0) {
        return 0;
    }
    dataset = H5Dopen2(events, name, H5P_DEFAULT);
    if (dataset < 0) {
        return 1;
    }
    file_space = H5Dget_space(dataset);
    memory_space = H5Screate_simple(1, &count, NULL);
    start[0] = offset;
    block[0] = count;
    failed = file_space < 0 || memory_space < 0 ||
             H5Sselect_hyperslab(file_space, H5S_SELECT_SET, start, NULL, block, NULL) < 0 ||
             H5Dwrite(dataset, H5T_NATIVE_INT64, memory_space, file_space, H5P_DEFAULT, values) < 0;
    if (memory_space >= 0) {
        H5Sclose(memory_space);
    }
    if (file_space >= 0) {
        H5Sclose(file_space);
    }
    H5Dclose(dataset);
    return failed;
}

/* The fixed-size statistics for one region's events, matching
 * h5writer._timing_summary(). Two passes, because m2 is the sum of squared
 * deviations from the mean and the mean is not known until the first is
 * done; the alternative (a running Welford update) is what the reader uses to
 * *combine* these across ranks, not what the writer needs. */
static void sp_h5_summarize(
    const int64_t *starts,
    const int64_t *ends,
    int64_t count,
    sp_h5_summary *summary)
{
    int64_t i;
    double sum = 0.0;
    double m2 = 0.0;

    memset(summary, 0, sizeof(*summary));
    if (count <= 0) {
        return;
    }

    summary->minimum = ends[0] - starts[0];
    summary->maximum = summary->minimum;
    summary->first = summary->minimum;
    summary->last = ends[count - 1] - starts[count - 1];
    summary->start_minimum = starts[0];
    summary->end_maximum = ends[0];
    for (i = 0; i < count; ++i) {
        int64_t duration = ends[i] - starts[i];

        summary->total += duration;
        if (duration < summary->minimum) {
            summary->minimum = duration;
        }
        if (duration > summary->maximum) {
            summary->maximum = duration;
        }
        if (starts[i] < summary->start_minimum) {
            summary->start_minimum = starts[i];
        }
        if (ends[i] > summary->end_maximum) {
            summary->end_maximum = ends[i];
        }
        sum += (double)duration;
    }
    summary->mean = sum / (double)count;
    for (i = 0; i < count; ++i) {
        double deviation = (double)(ends[i] - starts[i]) - summary->mean;

        m2 += deviation * deviation;
    }
    summary->m2 = m2;
    /* No GPU timing in the C API: gpu_count/gpu_total stay 0, which is what
     * the reader reads as "this run measured no GPU work". */
}

/* An ISO-8601 UTC timestamp, the format metadata.collect_metadata() writes. */
static void sp_h5_timestamp(char *buffer, size_t size)
{
    time_t now = time(NULL);
    struct tm utc;

    if (gmtime_r(&now, &utc) == NULL || strftime(buffer, size, "%Y-%m-%dT%H:%M:%S+00:00", &utc) == 0) {
        snprintf(buffer, size, "unknown");
    }
}

/* The /metadata group. Only what a C process actually knows: the reader
 * treats a missing key as unmeasured, and merging ranks later fills in what
 * a Python side recorded. */
static int sp_h5_write_metadata(
    sp_h5_context *context,
    int rank,
    int mpi_size,
    int64_t start_time_ns,
    const char *label,
    double overhead_ns)
{
    hid_t group = H5Gcreate2(context->file, "metadata", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    char hostname[256];
    char timestamp[64];
    int failed = 0;

    if (group < 0) {
        return 1;
    }
    if (gethostname(hostname, sizeof(hostname)) != 0) {
        snprintf(hostname, sizeof(hostname), "unknown");
    }
    hostname[sizeof(hostname) - 1] = '\0';
    sp_h5_timestamp(timestamp, sizeof(timestamp));

    /* "native" is what native_trace.load_traces() stamps on an imported run,
     * so a directly-written file and an imported one describe themselves the
     * same way. */
    failed |= sp_h5_string_attribute(group, context->string_type, "source", "native");
    failed |= sp_h5_string_attribute(group, context->string_type, "source_language", "c");
    failed |= sp_h5_int_attribute(group, "trace_format_version", SP_FORMAT_VERSION);
    failed |= sp_h5_string_attribute(
        group, context->string_type, "native_clock", sp_uses_cycle_counter() ? "cycle_counter" : "os");
    if (overhead_ns >= 0.0) {
        failed |= sp_h5_scalar_attribute(group, "profiler_overhead_ns", H5T_NATIVE_DOUBLE, &overhead_ns);
    }
    if (rank >= 0) {
        failed |= sp_h5_int_attribute(group, "mpi_rank", rank);
    }
    if (mpi_size > 0) {
        failed |= sp_h5_int_attribute(group, "mpi_size", mpi_size);
    }
    failed |= sp_h5_string_attribute(group, context->string_type, "hostname", hostname);
    failed |= sp_h5_string_attribute(group, context->string_type, "timestamp", timestamp);
    if (label != NULL) {
        failed |= sp_h5_string_attribute(group, context->string_type, "label", label);
    }
    if (start_time_ns >= 0) {
        /* The timeline origin, as a Python run records it at setup(). */
        failed |= sp_h5_int_attribute(group, "start_time_ns", start_time_ns);
    }
    H5Gclose(group);
    return failed;
}

/* A JSON list holding `tag` (or nothing), for the tags column. Returns a
 * malloc()ed string, or NULL if out of memory. */
static char *sp_h5_tag_json(const char *tag)
{
    size_t length = tag != NULL ? strlen(tag) : 0;
    char *json = (char *)malloc(2 * length + 5);
    size_t out = 0;
    size_t i;

    if (json == NULL) {
        return NULL;
    }
    json[out++] = '[';
    if (tag != NULL) {
        json[out++] = '"';
        for (i = 0; i < length; ++i) {
            if (tag[i] == '"' || tag[i] == '\\') {
                json[out++] = '\\';
            }
            json[out++] = tag[i];
        }
        json[out++] = '"';
    }
    json[out++] = ']';
    json[out] = '\0';
    return json;
}

/* The event_metadata cell of one region: a JSON list with one object per
 * call, {"work": x} for a call that reported work and {} otherwise, or "[]"
 * when no call did. Returns a malloc'd string, or NULL when out of memory. */
static char *sp_h5_work_metadata(const sp_part_region *region)
{
    char *text;
    size_t used = 0;
    size_t size;
    int64_t i;

    if (region->work == NULL || region->count == 0) {
        return strdup("[]");
    }
    /* Enough for ", {\"work\": " + a %.17g double + "}" per call. */
    size = (size_t)region->count * 48 + 3;
    text = (char *)malloc(size);
    if (text == NULL) {
        return NULL;
    }
    text[used++] = '[';
    for (i = 0; i < region->count; ++i) {
        if (i > 0) {
            text[used++] = ',';
            text[used++] = ' ';
        }
        if (isnan(region->work[i]) || isinf(region->work[i])) {
            used += (size_t)snprintf(text + used, size - used, "{}");
        } else {
            used += (size_t)snprintf(
                text + used, size - used, "{\"work\": %.17g}", region->work[i]);
        }
    }
    text[used++] = ']';
    text[used] = '\0';
    return text;
}

/* The thread_table group, the counterpart of h5writer.write_lane_tables():
 * one row per thread of every part, its timestamps relative to `origin` like
 * the Python writer's (UNKNOWN, -1, left alone). The index column is the
 * thread's row within its own rank, which is what thread_ids refer to. */
static int sp_h5_write_thread_table(
    sp_h5_context *context,
    const sp_part *parts,
    int n_parts,
    int64_t origin)
{
    hsize_t rows = 0;
    size_t n;
    hid_t group;
    uint32_t *ranks;
    int64_t *columns[6];
    int8_t *daemon;
    const char **names;
    int failed = 0;
    size_t row;
    int p;
    int c;
    int t;

    for (p = 0; p < n_parts; ++p) {
        rows += (hsize_t)parts[p].n_threads;
    }
    n = rows > 0 ? (size_t)rows : 1;
    ranks = (uint32_t *)malloc(n * sizeof(uint32_t));
    daemon = (int8_t *)calloc(n, sizeof(int8_t));
    names = (const char **)malloc(n * sizeof(char *));
    for (c = 0; c < 6; ++c) {
        columns[c] = (int64_t *)malloc(n * sizeof(int64_t));
    }
    failed = ranks == NULL || daemon == NULL || names == NULL;
    for (c = 0; c < 6; ++c) {
        failed |= columns[c] == NULL;
    }
    if (failed) {
        goto done;
    }
    row = 0;
    for (p = 0; p < n_parts; ++p) {
        for (t = 0; t < parts[p].n_threads; ++t, ++row) {
            const sp_part_thread *thread = &parts[p].threads[t];

            ranks[row] = (uint32_t)parts[p].rank;
            names[row] = thread->name;
            columns[0][row] = t;
            columns[1][row] = thread->ident;
            columns[2][row] = thread->native_id;
            columns[3][row] = thread->start_ns - origin;
            columns[4][row] = thread->end_ns < 0 ? -1 : thread->end_ns - origin;
            columns[5][row] = thread->cpu_ns;
        }
    }
    group = H5Gcreate2(context->file, "thread_table", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (group < 0) {
        failed = 1;
        goto done;
    }
    failed |= sp_h5_write_dataset(group, "ranks", H5T_NATIVE_UINT32, rows, ranks);
    failed |= sp_h5_write_dataset(group, "name", context->string_type, rows, names);
    failed |= sp_h5_write_dataset(group, "daemon", H5T_NATIVE_INT8, rows, daemon);
    failed |= sp_h5_write_dataset(group, "index", H5T_NATIVE_INT64, rows, columns[0]);
    failed |= sp_h5_write_dataset(group, "ident", H5T_NATIVE_INT64, rows, columns[1]);
    failed |= sp_h5_write_dataset(group, "native_id", H5T_NATIVE_INT64, rows, columns[2]);
    failed |= sp_h5_write_dataset(group, "start_ns", H5T_NATIVE_INT64, rows, columns[3]);
    failed |= sp_h5_write_dataset(group, "end_ns", H5T_NATIVE_INT64, rows, columns[4]);
    failed |= sp_h5_write_dataset(group, "cpu_ns", H5T_NATIVE_INT64, rows, columns[5]);
    H5Gclose(group);
done:
    free(ranks);
    free(daemon);
    free(names);
    for (c = 0; c < 6; ++c) {
        free(columns[c]);
    }
    return failed;
}

/* Write a schema-2 profile of one or more ranks' parts. Every region name
 * gets one id in region_table, in order of first appearance, and every
 * (rank, region) pair one row of rank_region_index, each owning a slice of
 * the event columns. `mpi_size` is written for a merged run (more than one
 * part), and the rank as mpi_rank for a single one. 0 on success; *no_memory
 * is set when that was the cause of a failure. */
static int sp_h5_write_profile(
    sp_h5_context *context,
    const sp_part *parts,
    int n_parts,
    int mpi_size,
    const char *label,
    int *no_memory)
{
    char **tags = NULL;
    char **cells = NULL;
    int sampled = 0;
    hid_t index_group = -1;
    hid_t table_group = -1;
    hid_t events_group = -1;
    const char **strings = NULL;
    const sp_part_region **row_region = NULL;
    uint32_t *row_rank = NULL;
    uint32_t *row_id = NULL;
    const char **names = NULL;
    int n_names = 0;
    uint32_t *uint32_column = NULL;
    uint64_t *uint64_column = NULL;
    int64_t *int64_column = NULL;
    sp_h5_summary *summaries = NULL;
    hsize_t rows = 0;
    size_t n;
    hsize_t total_events = 0;
    int64_t start_time_ns = -1;
    int failed = 0;
    size_t i;
    int p;
    int r;

    *no_memory = 0;
    for (p = 0; p < n_parts; ++p) {
        rows += (hsize_t)parts[p].n_regions;
    }
    n = rows > 0 ? (size_t)rows : 1;

    /* One allocation per column shape, reused across the columns of that
     * shape: a row count and an event count, never a copy of the whole file. */
    strings = (const char **)malloc(n * sizeof(*strings));
    row_region = (const sp_part_region **)malloc(n * sizeof(*row_region));
    row_rank = (uint32_t *)malloc(n * sizeof(*row_rank));
    row_id = (uint32_t *)malloc(n * sizeof(*row_id));
    names = (const char **)malloc(n * sizeof(*names));
    uint32_column = (uint32_t *)malloc(n * sizeof(*uint32_column));
    uint64_column = (uint64_t *)malloc(n * sizeof(*uint64_column));
    int64_column = (int64_t *)malloc(n * sizeof(*int64_column));
    summaries = (sp_h5_summary *)malloc(n * sizeof(*summaries));
    tags = (char **)calloc(n, sizeof(*tags));
    cells = (char **)calloc(n, sizeof(*cells));
    if (strings == NULL || row_region == NULL || row_rank == NULL || row_id == NULL ||
        names == NULL || uint32_column == NULL || uint64_column == NULL ||
        int64_column == NULL || summaries == NULL || tags == NULL || cells == NULL) {
        *no_memory = 1;
        failed = 1;
        goto cleanup;
    }

    /* The rows, rank by rank, and the union of the region names. A linear
     * search per row: regions number in the hundreds, not the millions. */
    i = 0;
    for (p = 0; p < n_parts; ++p) {
        for (r = 0; r < parts[p].n_regions; ++r, ++i) {
            const sp_part_region *region = &parts[p].regions[r];
            int id;

            row_region[i] = region;
            row_rank[i] = (uint32_t)parts[p].rank;
            for (id = 0; id < n_names && strcmp(names[id], region->name) != 0; ++id) {
            }
            if (id == n_names) {
                names[n_names++] = region->name;
            }
            row_id[i] = (uint32_t)id;
            total_events += (hsize_t)region->count;
            if (region->count > 0 &&
                (start_time_ns < 0 || region->starts[0] < start_time_ns)) {
                start_time_ns = region->starts[0];
            }
            if (region->stats.calls != region->count) {
                sampled = 1;
            }
        }
    }

    failed |= sp_h5_int_attribute(context->file, "scope_profiler_schema", 2);
    failed |= sp_h5_string_attribute(context->file, context->string_type, "storage_layout", "columnar");
    failed |= sp_h5_write_metadata(
        context,
        n_parts == 1 ? parts[0].rank : -1,
        n_parts == 1 ? 0 : mpi_size,
        start_time_ns,
        label,
        n_parts > 0 ? parts[0].overhead_ns : -1.0);
    if (failed) {
        goto cleanup;
    }

    /* region_table: the name of every region id in this file. */
    table_group = H5Gcreate2(context->file, "region_table", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (table_group < 0) {
        failed = 1;
        goto cleanup;
    }
    failed |= sp_h5_write_dataset(table_group, "names", context->string_type, (hsize_t)n_names, names);
    if (failed) {
        goto cleanup;
    }

    /* rank_region_index: one row per (rank, region). */
    index_group = H5Gcreate2(context->file, "rank_region_index", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (index_group < 0) {
        failed = 1;
        goto cleanup;
    }
    failed |= sp_h5_write_dataset(index_group, "region_ids", H5T_NATIVE_UINT32, rows, row_id);
    failed |= sp_h5_write_dataset(index_group, "ranks", H5T_NATIVE_UINT32, rows, row_rank);

    /* Rows are written back to back, so each owns a consecutive slice of the
     * event columns. */
    {
        uint64_t offset = 0;

        for (i = 0; i < rows; ++i) {
            uint64_column[i] = offset;
            offset += (uint64_t)row_region[i]->count;
        }
    }
    failed |= sp_h5_write_dataset(index_group, "event_offsets", H5T_NATIVE_UINT64, rows, uint64_column);
    for (i = 0; i < rows; ++i) {
        uint64_column[i] = (uint64_t)row_region[i]->count;
    }
    failed |= sp_h5_write_dataset(index_group, "event_counts", H5T_NATIVE_UINT64, rows, uint64_column);

    for (i = 0; i < rows; ++i) {
        int64_column[i] = row_region[i]->source_file != NULL ? row_region[i]->source_line : -1;
    }
    failed |= sp_h5_write_dataset(index_group, "source_lines", H5T_NATIVE_INT64, rows, int64_column);
    for (i = 0; i < rows; ++i) {
        /* Nesting is not recorded here, so exclusive time is left for the
         * reader to reconstruct from the timestamps, exactly as it does for
         * an imported trace. */
        int64_column[i] = SP_H5_NOT_RECORDED;
    }
    failed |= sp_h5_write_dataset(index_group, "exclusive_totals", H5T_NATIVE_INT64, rows, int64_column);

    for (i = 0; i < rows; ++i) {
        strings[i] = row_region[i]->source_file != NULL ? row_region[i]->source_file : "";
    }
    failed |= sp_h5_write_dataset(index_group, "source_files", context->string_type, rows, strings);
    for (i = 0; i < rows; ++i) {
        strings[i] = "";
    }
    failed |= sp_h5_write_dataset(index_group, "source_texts", context->string_type, rows, strings);
    for (i = 0; i < rows; ++i) {
        tags[i] = sp_h5_tag_json(row_region[i]->tag);
        if (tags[i] == NULL) {
            *no_memory = 1;
            failed = 1;
            goto cleanup;
        }
        strings[i] = tags[i];
    }
    failed |= sp_h5_write_dataset(index_group, "tags", context->string_type, rows, strings);

    /* Per-call metadata, as the Python writer stores it: here only the work
     * sp_work() reported. */
    for (i = 0; i < rows; ++i) {
        cells[i] = sp_h5_work_metadata(row_region[i]);
        if (cells[i] == NULL) {
            *no_memory = 1;
            failed = 1;
            goto cleanup;
        }
        strings[i] = cells[i];
    }
    failed |= sp_h5_write_dataset(index_group, "event_metadata", context->string_type, rows, strings);

    for (i = 0; i < rows; ++i) {
        const sp_part_region *region = row_region[i];
        const sp_stats_ns *stats = &region->stats;

        if (stats->calls == region->count) {
            /* Every call has its event: summarize them exactly as
             * h5writer._timing_summary() does. */
            sp_h5_summarize(region->starts, region->ends, region->count, &summaries[i]);
            continue;
        }
        /* Sampled: the events are a subset, the running statistics exact. */
        memset(&summaries[i], 0, sizeof(summaries[i]));
        summaries[i].total = stats->total;
        summaries[i].minimum = stats->minimum;
        summaries[i].maximum = stats->maximum;
        summaries[i].first = stats->first;
        summaries[i].last = stats->last;
        summaries[i].start_minimum = stats->start_minimum;
        summaries[i].end_maximum = stats->end_maximum;
        summaries[i].mean = stats->mean;
        summaries[i].m2 = stats->m2;
    }
    failed |= sp_h5_write_dataset(
        index_group, "summary_statistics", context->summary_type, rows, summaries);
    if (sampled) {
        for (i = 0; i < rows; ++i) {
            uint64_column[i] = (uint64_t)row_region[i]->stats.calls;
        }
        failed |= sp_h5_write_dataset(
            index_group, "call_counts", H5T_NATIVE_UINT64, rows, uint64_column);
    }
    if (failed) {
        goto cleanup;
    }

    /* events: every row's timestamps and threads, concatenated in row order. */
    events_group = H5Gcreate2(context->file, "events", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (events_group < 0) {
        failed = 1;
        goto cleanup;
    }
    failed |= sp_h5_create_event_column(events_group, "start_times", total_events);
    failed |= sp_h5_create_event_column(events_group, "end_times", total_events);
    failed |= sp_h5_create_event_column(events_group, "thread_ids", total_events);
    if (failed) {
        goto cleanup;
    }

    /* The columns this API records. Call/parent ids, GPU durations and task
     * lanes are left out, which tells the reader to derive the nesting from
     * the timestamps - within each thread - instead of trusting ids that
     * were never assigned. */
    {
        hsize_t offset = 0;
        int64_t *threads = NULL;

        for (i = 0; i < rows && !failed; ++i) {
            const sp_part_region *region = row_region[i];
            hsize_t count = (hsize_t)region->count;
            int64_t *bigger;
            hsize_t e;

            failed |= sp_h5_write_event_slice(events_group, "start_times", offset, count, region->starts);
            failed |= sp_h5_write_event_slice(events_group, "end_times", offset, count, region->ends);
            bigger = (int64_t *)realloc(threads, (size_t)(count > 0 ? count : 1) * sizeof(int64_t));
            if (bigger == NULL) {
                *no_memory = 1;
                failed = 1;
                break;
            }
            threads = bigger;
            for (e = 0; e < count; ++e) {
                threads[e] = region->threads[e];
            }
            failed |= sp_h5_write_event_slice(events_group, "thread_ids", offset, count, threads);
            offset += count;
        }
        free(threads);
    }
    if (!failed) {
        failed |= sp_h5_write_thread_table(
            context, parts, n_parts, start_time_ns >= 0 ? start_time_ns : 0);
    }

cleanup:
    if (events_group >= 0) {
        H5Gclose(events_group);
    }
    if (index_group >= 0) {
        H5Gclose(index_group);
    }
    if (table_group >= 0) {
        H5Gclose(table_group);
    }
    if (tags != NULL) {
        for (i = 0; i < rows; ++i) {
            free(tags[i]);
        }
    }
    if (cells != NULL) {
        for (i = 0; i < rows; ++i) {
            free(cells[i]);
        }
    }
    free(tags);
    free(cells);
    free(strings);
    free(row_region);
    free(row_rank);
    free(row_id);
    free(names);
    free(uint32_column);
    free(uint64_column);
    free(int64_column);
    free(summaries);
    return failed;
}

/* The label a run gets in summaries and plots: the prefix's last path
 * component, so "out/run3" is reported as "run3". Returns a pointer into
 * `prefix`, or NULL if there is nothing usable. */
static const char *sp_h5_label(const char *prefix)
{
    const char *separator;

    if (prefix == NULL || *prefix == '\0') {
        return NULL;
    }
    separator = strrchr(prefix, '/');
    return separator != NULL ? (separator[1] != '\0' ? separator + 1 : NULL) : prefix;
}

/* Write `parts` to `path`, published atomically: built beside the
 * destination and renamed over it, so a run killed mid-write leaves the
 * previous profile readable instead of a truncated file. Returns SP_OK,
 * SP_ERR_NO_MEMORY or SP_ERR_IO, having printed what went wrong. */
static int sp_h5_publish(
    const char *path,
    const sp_part *parts,
    int n_parts,
    int mpi_size,
    const char *label)
{
    sp_h5_context context;
    char *temporary;
    size_t temporary_size;
    int no_memory = 0;
    int failed = 0;

    temporary_size = strlen(path) + 32;
    temporary = (char *)malloc(temporary_size);
    if (temporary == NULL) {
        fprintf(stderr, "scope_profiler: out of memory writing %s\n", path);
        return SP_ERR_NO_MEMORY;
    }
    snprintf(temporary, temporary_size, "%s.tmp%d", path, (int)getpid());

    context.string_type = sp_h5_string_type();
    context.summary_type = sp_h5_summary_type();
    context.file = context.string_type < 0 || context.summary_type < 0
                       ? -1
                       : H5Fcreate(temporary, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (context.file < 0) {
        fprintf(stderr, "scope_profiler: cannot write %s\n", path);
        failed = 1;
    } else {
        failed = sp_h5_write_profile(&context, parts, n_parts, mpi_size, label, &no_memory);
        if (H5Fclose(context.file) < 0) {
            failed = 1;
        }
    }
    if (!failed && rename(temporary, path) != 0) {
        fprintf(stderr, "scope_profiler: cannot publish %s\n", path);
        failed = 1;
    }
    if (failed) {
        remove(temporary);
        fprintf(stderr, "scope_profiler: failed to write %s\n", path);
    }
    if (context.summary_type >= 0) {
        H5Tclose(context.summary_type);
    }
    if (context.string_type >= 0) {
        H5Tclose(context.string_type);
    }
    free(temporary);
    return !failed ? SP_OK : (no_memory ? SP_ERR_NO_MEMORY : SP_ERR_IO);
}

/* Write "<prefix>_rank<NNNNN>.h5", the counterpart of write_trace(). Does not
 * modify `profiler`, beyond its cached path and last error. */
static int write_hdf5(sp_profiler *profiler)
{
    sp_part part;
    const char *path;
    int status;

    path = output_path(profiler);
    if (path == NULL || sp_profiler_part(profiler, &part) != 0) {
        fprintf(stderr, "scope_profiler: out of memory writing the profile\n");
        set_error(profiler, SP_ERR_NO_MEMORY);
        return 1;
    }
    status = sp_h5_publish(path, &part, 1, 1, sp_h5_label(profiler->output_prefix));
    part_free(&part);
    if (status != SP_OK) {
        set_error(profiler, (sp_status)status);
        return 1;
    }
    return 0;
}

SP_IMPL_API int sp_write_merged_profile(
    const char *path,
    const char *label,
    const void *const *buffers,
    const size_t *sizes,
    int count)
{
    sp_part *parts;
    int status;
    int i;

    if (path == NULL || buffers == NULL || sizes == NULL || count <= 0) {
        return SP_ERR_INACTIVE;
    }
    parts = (sp_part *)calloc((size_t)count, sizeof(sp_part));
    if (parts == NULL) {
        return SP_ERR_NO_MEMORY;
    }
    status = SP_OK;
    for (i = 0; i < count; ++i) {
        if (part_from_buffer(buffers[i], sizes[i], &parts[i]) != 0) {
            fprintf(stderr, "scope_profiler: rank buffer %d is malformed or out of memory\n", i);
            status = SP_ERR_IO;
            break;
        }
    }
    if (status == SP_OK) {
        status = sp_h5_publish(path, parts, count, count, label);
    }
    for (i = 0; i < count; ++i) {
        part_free(&parts[i]);
    }
    free(parts);
    return status;
}

#endif /* SCOPE_PROFILER_HDF5_H */
