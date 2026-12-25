/* Region profiling for C and C++, on the same timeline as scope-profiler.
 *
 * Records nanosecond start/end timestamps for named regions and writes them
 * out at sp_finalize(), so a C run gets the same summaries, plots and exports
 * as a Python one. Two output formats, chosen with
 * sp_profiler_set_output_format() (see sp_output_format):
 *
 *   - "<prefix>_rank<NNNNN>.h5" - the preferred format, and the default
 *     where available: the same schema-2 HDF5 layout the Python API writes,
 *     readable directly by `scope-profiler inspect`/`plot` and `read_h5()`.
 *     Needs a build compiled with SP_USE_HDF5 and linked against libhdf5.
 *   - "<prefix>_rank<NNNNN>.spt" - a compact binary trace that
 *     `scope-profiler import-native` converts afterwards. The format is
 *     shared with the Fortran API, so a program built from both lands in one
 *     profile. Needs nothing beyond libc.
 *
 * Self-contained C99: compile scope_profiler.c with the adjacent headers. The
 * default build has no dependencies beyond libc, no HDF5 and no MPI; HDF5
 * output is opt-in at compile time and is the only thing that adds one. Safe
 * to include from C++ (everything is extern "C").
 *
 * Two ways to use it:
 *
 * 1. Global convenience functions, for a single profiler per process:
 *
 *        #include "scope_profiler.h"
 *
 *        sp_init("profile", my_rank);          // rank 0 if you are serial
 *        int solve = sp_region("solve");       // resolve the name once
 *        for (int step = 0; step < nsteps; ++step) {
 *            sp_begin(solve);
 *            solve_system();
 *            sp_end(solve);
 *        }
 *        sp_finalize();                        // writes profile_rank00000.h5
 *
 *    These operate on a hidden default context, and are always safe to call
 *    even before sp_init() - sp_region() returns SP_INVALID_REGION and
 *    sp_begin/sp_end silently ignore it, so instrumentation can stay in a
 *    build that never profiles.
 *
 * 2. Explicit `sp_profiler` contexts, for library code that must not
 *    interfere with a caller's own profiling (or with another instance of
 *    itself):
 *
 *        sp_profiler *p = sp_create("solver", my_rank);
 *        int solve = sp_profiler_region(p, "solve");
 *        sp_profiler_begin(p, solve);
 *        solve_system();
 *        sp_profiler_end(p, solve);
 *        sp_profiler_finalize(p);
 *        sp_destroy(p);
 *
 *    Every sp_profiler_*() function accepts a NULL or inactive profiler
 *    harmlessly, the same way the global functions tolerate calls before
 *    sp_init().
 *
 * Timestamps come from the same OS clock CPython's `time.perf_counter_ns()`
 * uses, so regions recorded here share an epoch with regions recorded by the
 * Python API in the same process, and land on one timeline.
 *
 * Threads. Any number of threads (pthreads, OpenMP, std::thread) may record
 * into one profiler at once. Each thread records into its own lane, with no
 * lock on the way in or out of a region, and the output keeps which thread
 * made every call: the readers show a thread table and per-thread time, and
 * reconstruct each thread's call stack separately. A region's statistics are
 * over all its threads. Register regions from any thread; a handle is valid
 * on every thread. Pauses (sp_profiler_pause()) and the cross-region stack
 * of sp_profiler_end_last()/sp_profiler_work() are per thread; tags, enabled
 * states and sampling rates are shared. Write and reset only while no other
 * thread is inside a region - sp_profiler_flush(), sp_profiler_finalize()
 * and sp_profiler_reset() read every thread's data - e.g. after an OpenMP
 * parallel region, or once the workers are joined. Link with -pthread.
 */
#ifndef SCOPE_PROFILER_H
#define SCOPE_PROFILER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Trace format version written for this profiler; keep in step with
 * native_trace.py. Version 2 added per-region source location, version 3 the
 * work of each call (sp_work()), version 4 per-region tags and exact call
 * statistics (so a region can keep fewer timeline events than it had calls,
 * see sp_profiler_set_region_sampling()) and the measured cost of one
 * begin/end pair, version 5 the thread table and the thread of every call.
 * Readers accept every earlier version. */
#define SP_FORMAT_VERSION 5

/* Returned by sp_region()/sp_region_at() when profiling is not running.
 * sp_begin/sp_end ignore it, so unprofiled builds need no conditionals at the
 * call sites. */
#define SP_INVALID_REGION (-1)

/* An opaque profiler instance; see sp_create(). */
typedef struct sp_profiler sp_profiler;

/* What went wrong in the most recent call against a profiler, readable with
 * sp_profiler_last_error() / sp_last_error(). */
typedef enum {
    SP_OK = 0,
    SP_ERR_INACTIVE,       /* the profiler is NULL, or not (yet, or still) active */
    SP_ERR_NO_CLOCK,       /* clock_gettime rejected every candidate clock */
    SP_ERR_NO_MEMORY,      /* malloc/realloc failed */
    SP_ERR_IO,             /* the output file could not be written */
    SP_ERR_UNMATCHED_END,  /* sp_end()/sp_scope_end() with no open call to close */
    SP_ERR_OPEN_SCOPES,    /* an operation refused because a region is still open */
    SP_ERR_UNSUPPORTED     /* asked for an output format this build cannot write */
} sp_status;

/* A human-readable name for a status, e.g. for logging. Never NULL. */
const char *sp_error_string(sp_status status);

/* Counters read back with sp_get_region_stats() / sp_profiler_get_region_stats(). */
typedef struct {
    int64_t calls;     /* number of completed sp_begin/sp_end pairs */
    int64_t total_ns;  /* sum of their durations */
    int64_t min_ns;    /* shortest duration seen (0 if calls == 0) */
    int64_t max_ns;    /* longest duration seen (0 if calls == 0) */
} sp_region_stats;

/* A single open call, returned by sp_scope_begin()/sp_profiler_scope_begin()
 * and consumed by sp_scope_end()/sp_profiler_scope_end(). Opaque: a C++ RAII
 * wrapper stores one of these per scope and passes it to sp_scope_end() in
 * its destructor. Ending it twice, or after a move, is harmless - the second
 * call finds nothing open and returns SP_ERR_UNMATCHED_END rather than
 * corrupting another call's timing. */
typedef struct {
    sp_profiler *profiler;
    int region;
    int64_t slot;  /* internal; -1 marks a scope with nothing left to end */
    void *lane;    /* internal: the thread that opened it */
} sp_scope;

/* ---------------------------------------------------------------------- */
/* Output format.                                                          */
/* ---------------------------------------------------------------------- */

/* What sp_profiler_finalize()/sp_profiler_flush() writes.
 *
 * SP_OUTPUT_HDF5 is the preferred format: it produces the same schema-2 HDF5
 * layout a Python run produces, so `scope-profiler inspect`/`plot`,
 * `read_h5()` and every exporter work on it directly, with no import step.
 * It is available only in a build compiled with SP_USE_HDF5 and linked
 * against libhdf5; sp_hdf5_available() reports whether this one is.
 *
 * SP_OUTPUT_TRACE is the dependency-free fallback: the compact
 * "<prefix>_rank<NNNNN>.spt" binary shared with the Fortran API, which
 * `scope-profiler import-native` converts afterwards. Always available.
 *
 * A build with HDF5 defaults to SP_OUTPUT_HDF5; one without defaults to
 * SP_OUTPUT_TRACE. */
typedef enum {
    SP_OUTPUT_HDF5 = 0,
    SP_OUTPUT_TRACE = 1
} sp_output_format;

/* Whether this build can write SP_OUTPUT_HDF5 (compiled with SP_USE_HDF5). */
int sp_hdf5_available(void);

/* The format a profiler created by sp_create()/sp_init() starts with:
 * SP_OUTPUT_HDF5 where sp_hdf5_available(), else SP_OUTPUT_TRACE. */
sp_output_format sp_default_output_format(void);

/* Choose what this profiler writes. Call before sp_profiler_finalize()/
 * sp_profiler_flush(); the output path changes with the format, so
 * sp_profiler_output_path() reflects the new one afterwards.
 *
 * Returns SP_OK, SP_ERR_INACTIVE for a NULL or finalized profiler, or
 * SP_ERR_UNSUPPORTED when SP_OUTPUT_HDF5 is asked of a build without HDF5 -
 * in which case the profiler keeps the format it had, so a program that
 * always asks for HDF5 still produces a trace on a build without it. */
int sp_profiler_set_output_format(sp_profiler *profiler, sp_output_format format);

/* The format this profiler will write (the default for a NULL profiler). */
sp_output_format sp_profiler_output_format(const sp_profiler *profiler);

/* ---------------------------------------------------------------------- */
/* Explicit-context API.                                                   */
/* ---------------------------------------------------------------------- */

/* Create a profiler that writes "<prefix>_rank<NNNNN>.h5" (or .spt, on a
 * build without HDF5) at sp_profiler_finalize()/sp_profiler_flush().
 *
 * prefix: output path prefix.
 * rank:   MPI rank of this process, so each rank writes its own trace.
 *
 * Returns a new, empty, inactive-only-if-no-clock-was-found profiler; NULL
 * only if the sp_profiler struct itself could not be allocated. A profiler
 * returned because no clock was available is safe to use - every call
 * against it is a harmless no-op - and sp_profiler_last_error() reports
 * SP_ERR_NO_CLOCK. Never NULL to check for that case; check
 * sp_profiler_is_active() or sp_profiler_last_error() instead. */
sp_profiler *sp_create(const char *prefix, int rank);

/* Release a profiler and everything it owns. Does not write a trace - call
 * sp_profiler_finalize() first if you want one. Safe to call with NULL. */
void sp_destroy(sp_profiler *profiler);

/* Handle for a region name, created on first use.
 *
 * Resolve once, outside hot loops, and pass the handle to sp_profiler_begin/
 * sp_profiler_end. Returns SP_INVALID_REGION if the profiler is NULL,
 * inactive, or memory ran out. */
int sp_profiler_region(sp_profiler *profiler, const char *name);

/* Like sp_profiler_region(), but also records where the region is defined.
 * source_file may be NULL if unknown; source_line is ignored when
 * source_file is NULL.
 *
 * A name registered for the first time without a source location (via
 * sp_profiler_region(), or sp_profiler_region_at() with a NULL source_file)
 * can still pick one up later: the next sp_profiler_region_at() call for the
 * same name backfills it onto the existing handle. Once a handle has a
 * source location, later calls never overwrite it - first writer wins. */
int sp_profiler_region_at(
    sp_profiler *profiler,
    const char *name,
    const char *source_file,
    int source_line);

/* sp_profiler_region_at(profiler, name, ...) with source_file and
 * source_line filled in from the call site automatically. */
#define SP_PROFILER_REGION_AT(profiler, name) \
    sp_profiler_region_at((profiler), (name), __FILE__, __LINE__)

/* Enter a region. Reserves this call's slot before the work starts, so a
 * recursive re-entry cannot overwrite it. */
void sp_profiler_begin(sp_profiler *profiler, int region);

/* Leave a region, writing the end time into the slot sp_profiler_begin
 * reserved. Sets SP_ERR_UNMATCHED_END if this region has no open call. */
void sp_profiler_end(sp_profiler *profiler, int region);

/* Leave whichever region was most recently entered (and not yet left) on this
 * profiler, regardless of which region that is. Supports call sites that
 * track "the current section" themselves instead of naming it again to close
 * it. Returns SP_ERR_UNMATCHED_END if nothing is open. */
int sp_profiler_end_last(sp_profiler *profiler);

/* Report the work done by the innermost call still open (of any region), e.g.
 * the particles it pushed: scope-profiler then shows the region's total work
 * and its time per unit of work (`inspect`, `diff --metric per_work`). A
 * second call before the region ends replaces the value. Returns SP_OK,
 * SP_ERR_INACTIVE, SP_ERR_UNMATCHED_END (no call open) or SP_ERR_NO_MEMORY. */
int sp_profiler_work(sp_profiler *profiler, double amount);

/* Enter a region and return a token for exactly this call. */
sp_scope sp_profiler_scope_begin(sp_profiler *profiler, int region);

/* Leave the call `scope` was returned for.
 *
 * Checked: if another call on the same region was opened after this one and
 * has not yet been closed, ending it here is refused (SP_ERR_UNMATCHED_END)
 * instead of mistiming whichever call is actually on top - the token stays
 * valid, so ending it again later (once it is on top, e.g. after an inner
 * scope opened after it has ended) succeeds normally. If this scope was
 * already ended, ending it again is also refused, but harmlessly: it is left
 * inert. Returns an sp_status, as an int for a stable C ABI. */
int sp_scope_end(sp_scope *scope);

/* Discard every recorded call and reset each region's statistics, but keep
 * every region name and handle valid - resolve them again is unnecessary.
 * For periodic reporting followed by a fresh measurement window.
 *
 * Refuses (SP_ERR_OPEN_SCOPES) if any region has a call still open; finish or
 * abandon it first. */
int sp_profiler_reset(sp_profiler *profiler);

/* Read a region's call count and duration statistics. Returns SP_OK, or
 * SP_ERR_INACTIVE if profiler/stats is NULL or region is out of range. */
int sp_profiler_get_region_stats(
    const sp_profiler *profiler,
    int region,
    sp_region_stats *stats);

/* Number of distinct regions registered so far (0 if profiler is NULL). */
int sp_profiler_num_regions(const sp_profiler *profiler);

/* The name a region was registered with, or NULL if region is out of range. */
const char *sp_profiler_region_name(const sp_profiler *profiler, int region);

/* Write everything recorded so far to sp_profiler_output_path(), without
 * stopping profiling or discarding anything - calls still open are simply
 * not yet in the file. For long-running applications that want to publish
 * completed data before the run ends. Returns 0 on success, non-zero if the
 * file could not be written (also recorded as SP_ERR_IO). */
int sp_profiler_flush(sp_profiler *profiler);

/* Write this profiler's output, release its recording buffers, and stop
 * profiling. Region names and statistics remain readable afterwards.
 *
 * A region still open is reported on stderr and its unterminated call
 * dropped, rather than written with a missing end time (also recorded as
 * SP_ERR_OPEN_SCOPES).
 *
 * Returns 0 on success, non-zero if the file could not be written. */
int sp_profiler_finalize(sp_profiler *profiler);

/* Whether this profiler is running (created with a clock and not yet
 * finalized). False for NULL. */
int sp_profiler_is_active(const sp_profiler *profiler);

/* The path sp_profiler_finalize()/sp_profiler_flush() writes (or wrote), or
 * NULL for a NULL profiler. */
const char *sp_profiler_output_path(const sp_profiler *profiler);

/* The status of the most recent call against this profiler. SP_OK for NULL
 * (nothing has gone wrong on behalf of a profiler that does not exist). */
sp_status sp_profiler_last_error(const sp_profiler *profiler);

/* ---------------------------------------------------------------------- */
/* Turning regions off: tags, single regions, pauses, sampling.            */
/* ---------------------------------------------------------------------- */

/* Like sp_profiler_region_at(), but the region also carries `tag`, which
 * makes it opt-in: it records nothing until the tag is enabled with
 * sp_profiler_enable_tag(), or through the SCOPE_PROFILER_ENABLE_TAGS
 * environment variable (a comma-separated list read by sp_create(); "*"
 * enables every tag) - the same variable the Python API reads for its
 * library regions. A region without a tag is always on.
 *
 * A disabled region costs a few nanoseconds per begin/end pair and reads no
 * clock. tag may be NULL (an ordinary region). The first tag a name is
 * registered with sticks, as for the source location: a later registration
 * with a different tag keeps the first one, and one without a tag never
 * removes it. */
int sp_profiler_region_tagged(
    sp_profiler *profiler,
    const char *name,
    const char *tag,
    const char *source_file,
    int source_line);

/* sp_profiler_region_tagged() with the call site filled in. */
#define SP_PROFILER_REGION_TAGGED(profiler, name, tag) \
    sp_profiler_region_tagged((profiler), (name), (tag), __FILE__, __LINE__)

/* Enable or disable every region carrying `tag`. "*" stands for every tag:
 * enabling it turns on all tagged regions, disabling it forgets every tag
 * enabled so far. A tag disabled after "*" was enabled stays off, until it is
 * enabled again. Regions given an explicit state with
 * sp_profiler_set_region_enabled() keep it. Returns SP_OK, or
 * SP_ERR_INACTIVE for a NULL profiler or tag (SP_ERR_NO_MEMORY if the tag
 * could not be stored). */
int sp_profiler_enable_tag(sp_profiler *profiler, const char *tag);
int sp_profiler_disable_tag(sp_profiler *profiler, const char *tag);

/* Whether regions carrying `tag` are enabled on this profiler. */
int sp_profiler_tag_enabled(const sp_profiler *profiler, const char *tag);

/* The tag a region was registered with, or NULL if it has none or region is
 * out of range. */
const char *sp_profiler_region_tag(const sp_profiler *profiler, int region);

/* Turn one region on (1) or off (0), overriding its tag; -1 returns it to
 * following its tag. Calls already open finish normally. Returns SP_OK, or
 * SP_ERR_INACTIVE for a NULL profiler or an invalid region. */
int sp_profiler_set_region_enabled(sp_profiler *profiler, int region, int enabled);

/* Whether a region currently records (its own state, ignoring pauses). */
int sp_profiler_region_enabled(const sp_profiler *profiler, int region);

/* Stop recording every region on the calling thread until the matching
 * sp_profiler_resume(), for the dynamic extent of a hot loop - including
 * regions inside library code it calls, which need no change. Other threads
 * keep recording: a pause belongs to the code that took it. Pauses nest:
 * recording resumes when every pause has been resumed. Calls opened before
 * the pause finish and are timed normally; calls opened during it record
 * nothing, even if they end after it. */
void sp_profiler_pause(sp_profiler *profiler);
void sp_profiler_resume(sp_profiler *profiler);

/* Whether the calling thread is inside at least one sp_profiler_pause(). */
int sp_profiler_is_paused(const sp_profiler *profiler);

/* Name the calling thread in the thread table, e.g. "io" or "worker 3".
 * Threads are otherwise called "main" and "thread <index>". Returns SP_OK,
 * SP_ERR_INACTIVE for a NULL or inactive profiler or a NULL name, or
 * SP_ERR_NO_MEMORY. Names are cut at 63 bytes. */
int sp_profiler_set_thread_name(sp_profiler *profiler, const char *name);

/* The calling thread's row in the thread table, giving it one if it has
 * none yet; -1 for a NULL or inactive profiler, or when no row can be made. */
int sp_profiler_thread_index(sp_profiler *profiler);

/* How many threads have used the profiler. */
int sp_profiler_num_threads(const sp_profiler *profiler);

/* How many of a region's calls keep their start/end timestamps in the
 * timeline: every one (keep_every = 1, the default), the first and then one
 * in every keep_every calls (> 1), or none (0: statistics only). Every call
 * is still timed and counted, so the region's count, total, minimum,
 * maximum, mean and spread stay exact; only the per-call events, and with
 * them the memory (16 bytes per kept call), are thinned out.
 *
 * For hot loops whose regions would otherwise fill memory. Readers report
 * such a region with its exact statistics; the timeline and the call graph
 * see only the kept calls, so the time of the other calls stays in the
 * enclosing region's exclusive time. Returns SP_OK, or SP_ERR_INACTIVE for a
 * NULL profiler, an invalid region or a negative keep_every. */
int sp_profiler_set_region_sampling(sp_profiler *profiler, int region, int64_t keep_every);

/* A number identifying this profiler instance, unique within the process and
 * never reused (0 for NULL). Lets a cache of region handles tell that the
 * profiler it resolved them on has been replaced, e.g. by a second
 * sp_init(), even if the new one landed at the same address. */
uint64_t sp_profiler_id(const sp_profiler *profiler);

/* What one sp_profiler_begin()/sp_profiler_end() pair costs on this machine,
 * in nanoseconds, measured once per process (a negative value if it could
 * not be). Written into the output, where `scope-profiler inspect` uses it
 * to flag regions whose calls are too short, or too many, to time
 * accurately. */
double sp_call_overhead_ns(void);

/* Whether region timestamps come from the CPU's cycle counter (1) or from
 * the OS clock (0). The cycle counter (x86-64 invariant TSC, AArch64
 * CNTVCT) is read in a few nanoseconds instead of the ~20 ns clock_gettime()
 * takes, and is converted to the OS clock's nanoseconds on output, so the
 * timeline stays the one Python shares. Off when the CPU does not guarantee
 * a constant rate, when compiled with SP_NO_TSC, or when the environment
 * sets SCOPE_PROFILER_NATIVE_CLOCK=os. */
int sp_uses_cycle_counter(void);

/* ---------------------------------------------------------------------- */
/* Global convenience API: a hidden default sp_profiler, one per process.  */
/* ---------------------------------------------------------------------- */

/* Start profiling on the default context. Call once, before any other global
 * function below. A second call replaces the previous default context (as if
 * sp_destroy() had been called on it).
 *
 * Returns 0 on success, non-zero if no monotonic clock is available (in which
 * case profiling stays off rather than recording meaningless timestamps). */
int sp_init(const char *prefix, int rank);

/* sp_profiler_region() against the default context. */
int sp_region(const char *name);

/* sp_profiler_region_at() against the default context. */
int sp_region_at(const char *name, const char *source_file, int source_line);

/* sp_region_at(name, ...) with source_file and source_line filled in from
 * the call site automatically. */
#define SP_REGION_AT(name) sp_region_at((name), __FILE__, __LINE__)

/* sp_profiler_begin() against the default context. */
void sp_begin(int region);

/* sp_profiler_end() against the default context. */
void sp_end(int region);

/* sp_profiler_work() against the default context. */
int sp_work(double amount);

/* sp_profiler_region_tagged() against the default context. */
int sp_region_tagged(
    const char *name,
    const char *tag,
    const char *source_file,
    int source_line);

/* sp_region_tagged(name, tag, ...) with the call site filled in. */
#define SP_REGION_TAGGED(name, tag) sp_region_tagged((name), (tag), __FILE__, __LINE__)

/* The tag, region, pause and sampling switches against the default context. */
int sp_enable_tag(const char *tag);
int sp_disable_tag(const char *tag);
int sp_set_region_enabled(int region, int enabled);
int sp_set_region_sampling(int region, int64_t keep_every);
void sp_pause(void);
void sp_resume(void);

/* sp_profiler_set_thread_name() and sp_profiler_thread_index() against the
 * default context. */
int sp_set_thread_name(const char *name);
int sp_thread_index(void);

/* Number of times a region was entered. Readable after sp_finalize(). */
int64_t sp_num_calls(int region);

/* Nanoseconds on the same clock as Python's time.perf_counter_ns().
 * Negative if no clock could be resolved. Shared by every profiler. */
int64_t sp_now_ns(void);

/* Whether the default context is running (sp_init succeeded, sp_finalize not
 * yet called). */
int sp_is_active(void);

/* sp_profiler_set_output_format() against the default context. Call after
 * sp_init(), which resets the default context to sp_default_output_format(). */
int sp_set_output_format(sp_output_format format);

/* sp_profiler_output_format() against the default context. */
sp_output_format sp_current_output_format(void);

/* The path sp_finalize() writes, against the default context. NULL before
 * sp_init(). */
const char *sp_output_path(void);

/* sp_profiler_finalize() against the default context. */
int sp_finalize(void);

/* One file for a whole MPI run, without a merge step.
 *
 * sp_profiler_finalize_to_buffer() ends `profiler` like sp_profiler_finalize()
 * but writes nothing: it packs the regions, their events and the thread table
 * into a malloc()ed buffer (free() it), for sending to another rank of the
 * same program. sp_write_merged_profile() then writes the buffers of every
 * rank to `path` as one profile, in the multi-rank layout of a Python MPI
 * run - no `scope-profiler import-native` needed. It needs an SP_USE_HDF5
 * build (SP_ERR_UNSUPPORTED otherwise), and the buffers must come from the
 * same build. `label` names the run (NULL for none). Both return an
 * sp_status; scope_profiler_mpi.hpp's sp::mpi::finalize() does the gather.
 * The line samples of sp_start_sampling() are not carried. */
int sp_profiler_finalize_to_buffer(sp_profiler *profiler, void **buffer, size_t *size);
int sp_write_merged_profile(
    const char *path,
    const char *label,
    const void *const *buffers,
    const size_t *sizes,
    int count);

/* The prefix the profiler was created with (NULL for a NULL profiler). */
const char *sp_profiler_output_prefix(const sp_profiler *profiler);

/* Starting without sp_init().
 *
 * When the environment sets SCOPE_PROFILER_NATIVE_PREFIX, the default context
 * starts itself on its first use - the first sp_region*() call, or the first
 * SP_PROFILE_SCOPE in C++ - as if sp_init(prefix, rank) had been called, and
 * writes its output when the process exits. The rank is read from
 * SCOPE_PROFILER_NATIVE_RANK, else from the MPI launcher (OMPI_COMM_WORLD_RANK,
 * PMI_RANK, PMIX_RANK, MV2_COMM_WORLD_RANK, SLURM_PROCID), else 0. So a
 * program needs only its regions:
 *
 *     SCOPE_PROFILER_NATIVE_PREFIX=profile ./program   # profile_rank00000.h5
 *
 * An explicit sp_init() always wins: it is never replaced by an automatic
 * start, and one made before the first use leaves the variable unread. With
 * SCOPE_PROFILER_NATIVE_PID also set, only the process with that id starts,
 * so child processes that inherit the environment stay off.
 *
 * This is how the Python API collects the native regions of a library loaded
 * into a profiled Python process: setup() sets these variables, and
 * finalize() calls sp_handoff() in every loaded library that exports it. */

/* Finalize the default context if it was started automatically (see above)
 * and return the path it wrote, or NULL if there was nothing to write or the
 * write failed; an sp_init() context is left alone. Either way, the next use
 * of the default context reads the environment again, so a later run can
 * start it anew. The returned string stays valid until the next call. Has
 * default symbol visibility even in a build with -fvisibility=hidden (as
 * Python extension modules are), so a host can find it with dlsym(). */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("default")))
#endif
const char *sp_handoff(void);

/* The profiler behind every function above. NULL until sp_init() has been
 * called at least once (or the default context started itself, see above); non-NULL (though possibly inactive, e.g. after
 * sp_finalize()) from then on, even across a later sp_finalize().
 *
 * Exists so wrapper code (e.g. scope_profiler.hpp's RAII class) can use the
 * checked explicit-context primitives, such as sp_profiler_scope_begin(),
 * against the same default context sp_region()/sp_begin()/sp_end() use,
 * instead of duplicating that default. */
sp_profiler *sp_default_profiler(void);

/* Line-level sampling of native code, on top of the regions.
 *
 * While sampling, a SIGPROF timer (CPU time) fires `hz` times per second and
 * records the interrupted instruction address together with the innermost
 * open region. sp_profiler_finalize() writes them to "<prefix>_rank<NNNNN>.sps"
 * next to the trace; `scope-profiler native-lines` maps the addresses to
 * file:line afterwards, which needs the program built with -g.
 *
 * It is statistical: a region needs a few hundred samples for stable line
 * numbers, and time spent outside every region is not recorded. The timer
 * counts the CPU time of the whole process and interrupts whichever thread
 * is running, so a sample is attributed to that thread's innermost region;
 * busy threads are sampled in proportion to the CPU they use. Available on
 * Linux and macOS (x86-64, arm64);
 * elsewhere, or with SP_NO_SAMPLING defined, SP_ERR_UNSUPPORTED is returned.
 * Setting SCOPE_PROFILER_SAMPLE_HZ makes sp_init() start sampling itself.
 *
 * Start it once the profiler exists (after sp_init()); stop it, or let
 * sp_profiler_finalize() do so. Returns SP_OK, SP_ERR_INACTIVE (NULL or
 * finalized profiler), SP_ERR_UNSUPPORTED or SP_ERR_NO_MEMORY. */
int sp_profiler_start_sampling(sp_profiler *profiler, int hz);

/* Stop sampling, keeping the samples for the next finalize. A no-op when not
 * sampling. */
int sp_profiler_stop_sampling(sp_profiler *profiler);

/* The two above against the default context. */
int sp_start_sampling(int hz);
int sp_stop_sampling(void);

#ifdef __cplusplus
}
#endif

#endif /* SCOPE_PROFILER_H */
