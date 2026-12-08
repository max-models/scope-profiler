/* Implementation of the C region API; see scope_profiler.h.
 *
 * Two output formats. The preferred one is HDF5, written directly in the
 * schema-2 layout scope_profiler/h5writer.py produces; it lives in
 * scope_profiler_hdf5.h and is compiled in only when SP_USE_HDF5 is defined,
 * so the default build keeps libc as its only dependency. The fallback, and
 * the only format a build without HDF5 can write, is the binary trace below.
 *
 * The trace format extends the one the Fortran API writes (documented in
 * scope_profiler/native_trace.py) with a source location, per-call work, a
 * tag and exact statistics per region, gated on the format version so older
 * files keep reading exactly as before:
 *
 *     char[8]   "SCOPEPRF"
 *     int32     format version (1 to 4)
 *     int32     rank
 *     int64     number of regions
 *     - version 4 only -
 *     float64   cost of one begin/end pair, ns (negative if unknown)
 *     - end version 4 only -
 *     per region:
 *         int32     length of the name in bytes
 *         char[]    name
 *         - version 2 and later -
 *         int32     length of the source file path in bytes (0 if unknown)
 *         char[]    source file path
 *         int32     source line (-1 if unknown)
 *         - version 4 only -
 *         int32     length of the tag in bytes (0 if none)
 *         char[]    tag
 *         int64[8]  completed calls, total, minimum, maximum, first, last
 *                   (durations, ns), earliest start, latest end (ns)
 *         float64[2] mean duration and sum of squared deviations (ns, ns^2)
 *         - end version 4 only -
 *         int64     number of events, at most the number of calls (fewer
 *                   when sampling kept only some)
 *         int64[]   start timestamps, nanoseconds
 *         int64[]   end timestamps, nanoseconds
 *         - version 3 and later -
 *         int32     1 if the calls reported work (sp_work), else 0
 *         float64[] work of each kept call, NaN for one that reported none
 *                   (only when the flag is 1)
 *         - end version 3 and later -
 *
 * This file is also included by scope_profiler.hpp when SP_HEADER_ONLY is
 * defined. Public definitions become C++17 inline functions/variables in
 * that mode, so one profiler state is shared across translation units.
 */
#ifndef SCOPE_PROFILER_IMPL_H
#define SCOPE_PROFILER_IMPL_H

#if defined(SP_HEADER_ONLY) && defined(__cplusplus)
#  if __cplusplus < 201703L
#    error "SP_HEADER_ONLY requires C++17 or newer"
#  endif
#  define SP_IMPL_API inline
#  define SP_IMPL_GLOBAL inline
#else
#  define SP_IMPL_API
#  define SP_IMPL_GLOBAL static
#endif
/* Feature macros, per platform and for opposite reasons.
 *
 * glibc needs _POSIX_C_SOURCE >= 200809 to declare clock_gettime and strdup
 * under a strict -std=c99. macOS needs the *opposite*: defining
 * _POSIX_C_SOURCE there hides CLOCK_UPTIME_RAW, which is a Darwin extension -
 * and that is the only clock on macOS that both matches CPython's
 * perf_counter_ns() epoch and has nanosecond resolution (its CLOCK_MONOTONIC
 * is microsecond-granular and starts from a different origin). Getting this
 * wrong silently costs a factor of 1000 in precision and puts C regions on a
 * different timeline than Python ones. */
#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#else
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
/* The line sampler needs dladdr() and the register names in ucontext_t. */
#  ifndef _GNU_SOURCE
#    define _GNU_SOURCE
#  endif
#endif

#include "scope_profiler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The line sampler is POSIX-only; elsewhere sp_start_sampling() reports
 * SP_ERR_UNSUPPORTED and everything else is unaffected. */
#if !defined(_WIN32) && !defined(SP_NO_SAMPLING)
#  define SP_HAVE_SAMPLING 1
#  include <dlfcn.h>
#  include <signal.h>
#  include <stdint.h>
#  include <sys/time.h>
#  include <sys/ucontext.h>
#endif

static const char SP_MAGIC[8] = {'S', 'C', 'O', 'P', 'E', 'P', 'R', 'F'};

/* Initial slots per region; the buffers double from here as needed. */
#define SP_INITIAL_CAPACITY 1024

/* Deepest nesting of a single region that can be open at once. Also the
 * width of the per-region bit stack that remembers which open entries are
 * skipped (disabled or paused) calls, so it must stay at most 64. */
#define SP_MAX_DEPTH 64

/* Deepest total nesting of open calls (any regions) sp_profiler_end_last()
 * can track at once. Overflowing this only degrades sp_profiler_end_last();
 * sp_profiler_begin/sp_profiler_end are unaffected, since they use each
 * region's own stack instead. */
#define SP_MAX_OPEN 1024

/* How long the cycle counter is compared against the OS clock, at least,
 * before its rate is trusted: the conversion error is about the clock's read
 * jitter (tens of ns) over this interval. */
#define SP_CALIBRATION_NS 10000000LL

/* The CPU cycle counter, where one is known to tick at a constant rate. */
#if !defined(SP_NO_TSC) && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__aarch64__))
#  define SP_HAVE_CYCLE_COUNTER 1
#  if defined(__x86_64__)
#    include <cpuid.h>
#    include <x86intrin.h>
#  endif
#endif

typedef struct {
    char *name;
    char *source_file;   /* NULL if unknown */
    int32_t source_line; /* -1 if unknown */
    char *tag;           /* NULL: untagged, always on */
    int user_enabled;    /* -1: follow the tag; 0/1: set explicitly */
    int enabled;         /* effective state, kept up to date */
    int64_t keep_every;  /* timeline sampling: 1 all, N one in N, 0 none */
    int64_t keep_phase;  /* calls since the last kept one */
    int64_t *start_times; /* in ticks, see sp_ticks() */
    int64_t *end_times;
    double *work;        /* work per kept call, NaN if none; NULL until sp_work() */
    int64_t ptr;         /* slots used */
    int64_t capacity;
    int64_t num_calls;   /* timed sp_begin()s */
    /* Every open entry, innermost last. A timed entry has its start time, a
     * serial number (what an sp_scope token names) and its timeline slot (-1
     * when sampling keeps no event for it); a skipped one - an sp_begin()
     * while the region was disabled or the profiler paused - only a bit in
     * skip_bits, so that its sp_end() closes it instead of a timed call. */
    int64_t open_starts[SP_MAX_DEPTH];
    int64_t open_serials[SP_MAX_DEPTH];
    int64_t open_slots[SP_MAX_DEPTH];
    uint64_t skip_bits;
    int depth;           /* entries on the stack, timed or skipped */
    int timed_depth;     /* timed entries on the stack */
    int overflow;        /* sp_begin()s past SP_MAX_DEPTH, not on the stack */
    /* Exact statistics of every completed call, kept or not, in ticks. */
    int64_t stat_calls;
    int64_t total;
    int64_t minimum;
    int64_t maximum;
    int64_t first;
    int64_t last;
    int64_t start_minimum;
    int64_t end_maximum;
    double shifted_sum;    /* sum of (duration - first), and of its square: */
    double shifted_square; /* the variance without a division per call */
} sp_region_t;

typedef struct {
    char **items;
    int count;
    int capacity;
} sp_tag_list;

struct sp_profiler {
    sp_region_t *regions;
    int n_regions;
    int regions_capacity;
    int rank_id;
    uint64_t id;
    char *output_prefix;
    char *cached_path;  /* built lazily by output_path(); freed when the
                         * output format changes, since the suffix does */
    sp_output_format format;
    int active;
    sp_status last_error;
    int paused;
    /* Enabled tags; all_tags for "*", minus the tags disabled since. */
    sp_tag_list tags;
    sp_tag_list excluded;
    int all_tags;
    /* Tick -> nanosecond conversion: identity for the OS clock; for the
     * cycle counter, the line through (tick0, ns0) and the latest
     * calibration point. */
    int cycle_counter;
    int64_t tick0;
    int64_t ns0;
    double ns_per_tick;
    /* Set once a file has been written: the rate is then fixed, so every
     * file this profiler writes converts the same ticks to the same ns. */
    int rate_frozen;
    /* Cross-region stack of open entries, for sp_profiler_end_last(): a
     * region id, or -(id + 1) for a skipped entry. */
    int open_stack[SP_MAX_OPEN];
    int open_depth;
};

/* Resolved on first use; -1 means "not yet probed", -2 "none works". Shared
 * by every profiler: which clock exists is a property of the machine, not of
 * any one instance.
 *
 * CLOCK_MONOTONIC is what CPython's perf_counter_ns() reads on Linux;
 * CLOCK_UPTIME_RAW is what it reads on macOS. Sharing that clock is what puts
 * C regions and Python regions on one timeline. */
SP_IMPL_GLOBAL clockid_t clock_id = (clockid_t)-1;
SP_IMPL_GLOBAL int clock_resolved = 0;

/* Whether region timestamps come from the cycle counter: -1 not yet
 * decided. */
SP_IMPL_GLOBAL int g_cycle_counter = -1;

/* What one begin/end pair costs, measured once; negative until then. */
SP_IMPL_GLOBAL double g_call_overhead_ns = -1.0;
SP_IMPL_GLOBAL int g_overhead_measured = 0;

/* Source of sp_profiler_id(). */
SP_IMPL_GLOBAL uint64_t g_next_profiler_id = 1;

#ifdef SP_HAVE_SAMPLING
#define SP_SAMPLE_MAGIC "SCOPESMP"
#define SP_SAMPLE_VERSION 1

/* 2^20 samples is 16 MB, about 17 minutes at 1 kHz. Later ones are dropped. */
#define SP_SAMPLE_CAPACITY (1 << 20)

typedef struct {
    int32_t region;
    uint64_t ip;
} sp_sample_t;

/* Written by the signal handler, so no allocation or locking there: the
 * buffer is allocated up front and the handler only fills in slots. */
SP_IMPL_GLOBAL sp_sample_t *g_samples = NULL;
SP_IMPL_GLOBAL volatile size_t g_sample_count = 0;
SP_IMPL_GLOBAL volatile size_t g_tick_count = 0;
SP_IMPL_GLOBAL sp_profiler *g_sampled = NULL;
SP_IMPL_GLOBAL int g_sample_hz = 0;      /* non-zero while the timer runs */
SP_IMPL_GLOBAL int g_sample_hz_used = 0; /* rate of the last run, kept for the file */
SP_IMPL_GLOBAL struct sigaction g_old_action;
#endif

/* The profiler behind sp_init()/sp_region()/sp_begin()/sp_end()/sp_finalize(). */
SP_IMPL_GLOBAL sp_profiler *g_default = NULL;

static void resolve_clock(void)
{
    static const clockid_t candidates[] = {
#ifdef CLOCK_UPTIME_RAW
        CLOCK_UPTIME_RAW, /* macOS: what perf_counter_ns() uses there */
#endif
        CLOCK_MONOTONIC,
    };
    struct timespec ts;
    size_t i;

    clock_resolved = 1;
    for (i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        if (clock_gettime(candidates[i], &ts) == 0) {
            clock_id = candidates[i];
            return;
        }
    }
    clock_id = (clockid_t)-2;
}

SP_IMPL_API int64_t sp_now_ns(void)
{
    struct timespec ts;

    if (!clock_resolved) {
        resolve_clock();
    }
    if (clock_id == (clockid_t)-2) {
        return -1;
    }
    if (clock_gettime(clock_id, &ts) != 0) {
        return -1;
    }
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

#ifdef SP_HAVE_CYCLE_COUNTER
static int64_t sp_read_cycle_counter(void)
{
#  if defined(__x86_64__)
    return (int64_t)__rdtsc();
#  else
    uint64_t value;

    __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(value));
    return (int64_t)value;
#  endif
}

/* Whether the counter ticks at a constant rate, independent of frequency
 * scaling and sleep states: CPUID's "invariant TSC" bit on x86-64; always on
 * AArch64, whose generic timer is constant-rate by definition. */
static int sp_cycle_counter_is_invariant(void)
{
#  if defined(__x86_64__)
    unsigned int eax, ebx, ecx, edx;

    if (!__get_cpuid(0x80000007u, &eax, &ebx, &ecx, &edx)) {
        return 0;
    }
    return (int)((edx >> 8) & 1u);
#  else
    return 1;
#  endif
}
#endif

static void resolve_cycle_counter(void)
{
#ifdef SP_HAVE_CYCLE_COUNTER
    const char *choice = getenv("SCOPE_PROFILER_NATIVE_CLOCK");

    g_cycle_counter = sp_cycle_counter_is_invariant() &&
                      !(choice != NULL && strcmp(choice, "os") == 0);
#else
    g_cycle_counter = 0;
#endif
}

SP_IMPL_API int sp_uses_cycle_counter(void)
{
    if (g_cycle_counter < 0) {
        resolve_cycle_counter();
    }
    return g_cycle_counter;
}

/* The timestamp regions record: cycle counter ticks, or OS nanoseconds. */
static int64_t sp_ticks(const sp_profiler *profiler)
{
#ifdef SP_HAVE_CYCLE_COUNTER
    if (profiler->cycle_counter) {
        return sp_read_cycle_counter();
    }
#else
    (void)profiler;
#endif
    return sp_now_ns();
}

#ifdef SP_HAVE_CYCLE_COUNTER
/* One (tick, ns) pair read as close together as possible: the tick between
 * two clock reads, against their midpoint, best of a few tries. */
static void sp_clock_pair(int64_t *tick, int64_t *ns)
{
    int64_t best = -1;
    int attempt;

    for (attempt = 0; attempt < 5; ++attempt) {
        int64_t before = sp_now_ns();
        int64_t t = sp_read_cycle_counter();
        int64_t after = sp_now_ns();

        if (best < 0 || after - before < best) {
            best = after - before;
            *tick = t;
            *ns = before + (after - before) / 2;
        }
    }
}
#endif

/* Refresh the tick -> ns rate from the whole interval since creation,
 * waiting until it is at least SP_CALIBRATION_NS long. */
static void calibrate(sp_profiler *profiler)
{
#ifdef SP_HAVE_CYCLE_COUNTER
    int64_t tick;
    int64_t ns;

    if (!profiler->cycle_counter || profiler->rate_frozen) {
        return;
    }
    while (sp_now_ns() - profiler->ns0 < SP_CALIBRATION_NS) {
        /* spin: a short run is calibrated over the minimum interval */
    }
    sp_clock_pair(&tick, &ns);
    if (tick > profiler->tick0) {
        profiler->ns_per_tick = (double)(ns - profiler->ns0) / (double)(tick - profiler->tick0);
    }
#else
    (void)profiler;
#endif
}

static int64_t sp_round(double value)
{
    return (int64_t)(value >= 0.0 ? value + 0.5 : value - 0.5);
}

/* A recorded timestamp, in nanoseconds on sp_now_ns()'s clock. */
static int64_t time_ns(const sp_profiler *profiler, int64_t ticks)
{
    if (!profiler->cycle_counter) {
        return ticks;
    }
    return profiler->ns0 + sp_round((double)(ticks - profiler->tick0) * profiler->ns_per_tick);
}

/* A recorded duration, in nanoseconds. */
static int64_t span_ns(const sp_profiler *profiler, int64_t ticks)
{
    if (!profiler->cycle_counter) {
        return ticks;
    }
    return sp_round((double)ticks * profiler->ns_per_tick);
}

SP_IMPL_API const char *sp_error_string(sp_status status)
{
    switch (status) {
        case SP_OK: return "ok";
        case SP_ERR_INACTIVE: return "profiler is not active";
        case SP_ERR_NO_CLOCK: return "no monotonic clock available";
        case SP_ERR_NO_MEMORY: return "out of memory";
        case SP_ERR_IO: return "output file could not be written";
        case SP_ERR_UNMATCHED_END: return "no open call to end";
        case SP_ERR_OPEN_SCOPES: return "a region is still open";
        case SP_ERR_UNSUPPORTED: return "output format not available in this build";
    }
    return "unknown status";
}

SP_IMPL_API int sp_profiler_is_active(const sp_profiler *profiler)
{
    return profiler != NULL && profiler->active;
}

SP_IMPL_API sp_status sp_profiler_last_error(const sp_profiler *profiler)
{
    return profiler != NULL ? profiler->last_error : SP_OK;
}

SP_IMPL_API uint64_t sp_profiler_id(const sp_profiler *profiler)
{
    return profiler != NULL ? profiler->id : 0;
}

SP_IMPL_API int sp_profiler_num_regions(const sp_profiler *profiler)
{
    return profiler != NULL ? profiler->n_regions : 0;
}

SP_IMPL_API const char *sp_profiler_region_name(const sp_profiler *profiler, int region)
{
    if (profiler == NULL || region < 0 || region >= profiler->n_regions) {
        return NULL;
    }
    return profiler->regions[region].name;
}

/* Release a region's timestamp buffers but keep its name, source location and
 * counters. Used by sp_profiler_finalize(): call counts and stats stay
 * readable afterwards, matching the Fortran and Python APIs. */
static void release_buffers(sp_profiler *profiler)
{
    int i;

    for (i = 0; i < profiler->n_regions; ++i) {
        free(profiler->regions[i].start_times);
        free(profiler->regions[i].end_times);
        free(profiler->regions[i].work);
        profiler->regions[i].start_times = NULL;
        profiler->regions[i].end_times = NULL;
        profiler->regions[i].work = NULL;
        profiler->regions[i].capacity = 0;
        profiler->regions[i].ptr = 0;
        profiler->regions[i].depth = 0;
        profiler->regions[i].timed_depth = 0;
        profiler->regions[i].overflow = 0;
        profiler->regions[i].skip_bits = 0;
    }
    profiler->open_depth = 0;
}

/* ---------------------------------------------------------------------- */
/* Tags and enabled state.                                                 */
/* ---------------------------------------------------------------------- */

static int tag_list_find(const sp_tag_list *list, const char *tag, size_t length)
{
    int i;

    for (i = 0; i < list->count; ++i) {
        if (strlen(list->items[i]) == length && strncmp(list->items[i], tag, length) == 0) {
            return i;
        }
    }
    return -1;
}

/* Returns an sp_status. */
static int tag_list_add(sp_tag_list *list, const char *tag, size_t length)
{
    char *copy;

    if (tag_list_find(list, tag, length) >= 0) {
        return SP_OK;
    }
    if (list->count == list->capacity) {
        int capacity = list->capacity == 0 ? 8 : list->capacity * 2;
        char **bigger = (char **)realloc(list->items, (size_t)capacity * sizeof(char *));

        if (bigger == NULL) {
            return SP_ERR_NO_MEMORY;
        }
        list->items = bigger;
        list->capacity = capacity;
    }
    copy = (char *)malloc(length + 1);
    if (copy == NULL) {
        return SP_ERR_NO_MEMORY;
    }
    memcpy(copy, tag, length);
    copy[length] = '\0';
    list->items[list->count++] = copy;
    return SP_OK;
}

static void tag_list_remove(sp_tag_list *list, const char *tag)
{
    int i = tag_list_find(list, tag, strlen(tag));

    if (i >= 0) {
        free(list->items[i]);
        list->items[i] = list->items[list->count - 1];
        list->count -= 1;
    }
}

static void tag_list_clear(sp_tag_list *list)
{
    int i;

    for (i = 0; i < list->count; ++i) {
        free(list->items[i]);
    }
    list->count = 0;
}

static void tag_list_free(sp_tag_list *list)
{
    tag_list_clear(list);
    free(list->items);
    list->items = NULL;
    list->capacity = 0;
}

SP_IMPL_API int sp_profiler_tag_enabled(const sp_profiler *profiler, const char *tag)
{
    size_t length;

    if (profiler == NULL || tag == NULL) {
        return 0;
    }
    length = strlen(tag);
    if (tag_list_find(&profiler->tags, tag, length) >= 0) {
        return 1;
    }
    return profiler->all_tags && tag_list_find(&profiler->excluded, tag, length) < 0;
}

static void update_enabled(sp_profiler *profiler, sp_region_t *region)
{
    if (region->user_enabled >= 0) {
        region->enabled = region->user_enabled;
    } else {
        region->enabled = region->tag == NULL || sp_profiler_tag_enabled(profiler, region->tag);
    }
}

static void update_all_enabled(sp_profiler *profiler)
{
    int i;

    for (i = 0; i < profiler->n_regions; ++i) {
        update_enabled(profiler, &profiler->regions[i]);
    }
}

/* Enable one tag, given by pointer and length (no update of the regions).
 * Returns an sp_status. */
static int add_tag(sp_profiler *profiler, const char *tag, size_t length)
{
    if (length == 1 && tag[0] == '*') {
        profiler->all_tags = 1;
        tag_list_clear(&profiler->excluded);
        return SP_OK;
    }
    if (length == 0) {
        return SP_OK;
    }
    {
        int excluded = tag_list_find(&profiler->excluded, tag, length);

        if (excluded >= 0) {
            free(profiler->excluded.items[excluded]);
            profiler->excluded.items[excluded] =
                profiler->excluded.items[profiler->excluded.count - 1];
            profiler->excluded.count -= 1;
        }
    }
    return tag_list_add(&profiler->tags, tag, length);
}

SP_IMPL_API int sp_profiler_enable_tag(sp_profiler *profiler, const char *tag)
{
    int status;

    if (profiler == NULL || tag == NULL) {
        return SP_ERR_INACTIVE;
    }
    status = add_tag(profiler, tag, strlen(tag));
    update_all_enabled(profiler);
    profiler->last_error = (sp_status)status;
    return status;
}

SP_IMPL_API int sp_profiler_disable_tag(sp_profiler *profiler, const char *tag)
{
    int status = SP_OK;

    if (profiler == NULL || tag == NULL) {
        return SP_ERR_INACTIVE;
    }
    if (strcmp(tag, "*") == 0) {
        profiler->all_tags = 0;
        tag_list_clear(&profiler->tags);
        tag_list_clear(&profiler->excluded);
    } else {
        tag_list_remove(&profiler->tags, tag);
        if (profiler->all_tags) {
            status = tag_list_add(&profiler->excluded, tag, strlen(tag));
        }
    }
    update_all_enabled(profiler);
    profiler->last_error = (sp_status)status;
    return status;
}

/* SCOPE_PROFILER_ENABLE_TAGS: comma-separated tags, "*" for all. */
static void enable_tags_from_environment(sp_profiler *profiler)
{
    const char *value = getenv("SCOPE_PROFILER_ENABLE_TAGS");

    while (value != NULL && *value != '\0') {
        const char *comma = strchr(value, ',');
        size_t length = comma != NULL ? (size_t)(comma - value) : strlen(value);
        const char *begin = value;

        while (length > 0 && (*begin == ' ' || *begin == '\t')) {
            ++begin;
            --length;
        }
        while (length > 0 && (begin[length - 1] == ' ' || begin[length - 1] == '\t')) {
            --length;
        }
        add_tag(profiler, begin, length);
        value = comma != NULL ? comma + 1 : NULL;
    }
}

SP_IMPL_API const char *sp_profiler_region_tag(const sp_profiler *profiler, int region)
{
    if (profiler == NULL || region < 0 || region >= profiler->n_regions) {
        return NULL;
    }
    return profiler->regions[region].tag;
}

SP_IMPL_API int sp_profiler_set_region_enabled(sp_profiler *profiler, int region, int enabled)
{
    if (profiler == NULL || region < 0 || region >= profiler->n_regions) {
        return SP_ERR_INACTIVE;
    }
    profiler->regions[region].user_enabled = enabled < 0 ? -1 : (enabled != 0);
    update_enabled(profiler, &profiler->regions[region]);
    profiler->last_error = SP_OK;
    return SP_OK;
}

SP_IMPL_API int sp_profiler_region_enabled(const sp_profiler *profiler, int region)
{
    if (profiler == NULL || region < 0 || region >= profiler->n_regions) {
        return 0;
    }
    return profiler->regions[region].enabled;
}

SP_IMPL_API void sp_profiler_pause(sp_profiler *profiler)
{
    if (profiler != NULL) {
        profiler->paused += 1;
    }
}

SP_IMPL_API void sp_profiler_resume(sp_profiler *profiler)
{
    if (profiler != NULL && profiler->paused > 0) {
        profiler->paused -= 1;
    }
}

SP_IMPL_API int sp_profiler_is_paused(const sp_profiler *profiler)
{
    return profiler != NULL && profiler->paused > 0;
}

SP_IMPL_API int sp_profiler_set_region_sampling(
    sp_profiler *profiler,
    int region,
    int64_t keep_every)
{
    if (profiler == NULL || region < 0 || region >= profiler->n_regions || keep_every < 0) {
        return SP_ERR_INACTIVE;
    }
    profiler->regions[region].keep_every = keep_every;
    profiler->regions[region].keep_phase = 0;
    profiler->last_error = SP_OK;
    return SP_OK;
}

/* ---------------------------------------------------------------------- */
/* Creation and registration.                                              */
/* ---------------------------------------------------------------------- */

static sp_profiler *create_profiler(const char *prefix, int rank, int read_environment)
{
    sp_profiler *profiler = (sp_profiler *)calloc(1, sizeof(*profiler));

    if (profiler == NULL) {
        return NULL;
    }
    /* Before the early returns below, so even a profiler that never records
     * anything reports the format (and the output path) this build writes. */
    profiler->format = sp_default_output_format();
    profiler->id = g_next_profiler_id++;
    profiler->ns_per_tick = 1.0;

    resolve_clock();
    if (clock_id == (clockid_t)-2) {
        fprintf(stderr,
                "scope_profiler: no monotonic clock available "
                "(clock_gettime rejected every candidate); profiling is disabled\n");
        profiler->last_error = SP_ERR_NO_CLOCK;
        return profiler;
    }

    profiler->output_prefix = strdup(prefix != NULL ? prefix : "scope_profile");
    if (profiler->output_prefix == NULL) {
        fprintf(stderr, "scope_profiler: out of memory in sp_create\n");
        profiler->last_error = SP_ERR_NO_MEMORY;
        return profiler;
    }

    profiler->cycle_counter = sp_uses_cycle_counter();
#ifdef SP_HAVE_CYCLE_COUNTER
    if (profiler->cycle_counter) {
        int64_t tick1;
        int64_t ns1;

        /* A first rate from a short interval, so a stats query right after
         * creation is already about right; calibrate() refines it. */
        sp_clock_pair(&profiler->tick0, &profiler->ns0);
        do {
            sp_clock_pair(&tick1, &ns1);
        } while (ns1 - profiler->ns0 < 100000);
        profiler->ns_per_tick =
            (double)(ns1 - profiler->ns0) / (double)(tick1 - profiler->tick0);
    }
#endif
    if (read_environment) {
        enable_tags_from_environment(profiler);
    }

    profiler->rank_id = rank;
    profiler->active = 1;
    profiler->last_error = SP_OK;
    return profiler;
}

SP_IMPL_API sp_profiler *sp_create(const char *prefix, int rank)
{
    return create_profiler(prefix, rank, 1);
}

SP_IMPL_API void sp_destroy(sp_profiler *profiler)
{
    int i;

    if (profiler == NULL) {
        return;
    }
#ifdef SP_HAVE_SAMPLING
    if (g_sampled == profiler) {
        sp_profiler_stop_sampling(profiler);
        g_sampled = NULL;
    }
#endif
    for (i = 0; i < profiler->n_regions; ++i) {
        free(profiler->regions[i].name);
        free(profiler->regions[i].source_file);
        free(profiler->regions[i].tag);
        free(profiler->regions[i].start_times);
        free(profiler->regions[i].end_times);
        free(profiler->regions[i].work);
    }
    tag_list_free(&profiler->tags);
    tag_list_free(&profiler->excluded);
    free(profiler->regions);
    free(profiler->output_prefix);
    free(profiler->cached_path);
    free(profiler);
}

static int sp_profiler_region_impl(
    sp_profiler *profiler,
    const char *name,
    const char *tag,
    const char *source_file,
    int source_line)
{
    sp_region_t *bigger;
    sp_region_t *region;
    int i;

    if (profiler == NULL) {
        return SP_INVALID_REGION;
    }
    if (!profiler->active || name == NULL) {
        profiler->last_error = SP_ERR_INACTIVE;
        return SP_INVALID_REGION;
    }

    for (i = 0; i < profiler->n_regions; ++i) {
        if (strcmp(profiler->regions[i].name, name) == 0) {
            /* Backfill: a name first seen via plain sp_region() may be
             * re-registered later with a source location or a tag - take
             * them if this handle does not have them yet. Never overwrites
             * what it already has. */
            if (source_file != NULL && profiler->regions[i].source_file == NULL) {
                profiler->regions[i].source_file = strdup(source_file);
                profiler->regions[i].source_line =
                    profiler->regions[i].source_file != NULL ? source_line : -1;
            }
            if (tag != NULL && profiler->regions[i].tag == NULL) {
                profiler->regions[i].tag = strdup(tag);
                update_enabled(profiler, &profiler->regions[i]);
            }
            profiler->last_error = SP_OK;
            return i;
        }
    }

    if (profiler->n_regions == profiler->regions_capacity) {
        int capacity = profiler->regions_capacity == 0 ? 16 : profiler->regions_capacity * 2;

        bigger = (sp_region_t *)realloc(
            profiler->regions, (size_t)capacity * sizeof(*profiler->regions));
        if (bigger == NULL) {
            fprintf(stderr, "scope_profiler: out of memory registering '%s'\n", name);
            profiler->last_error = SP_ERR_NO_MEMORY;
            return SP_INVALID_REGION;
        }
        profiler->regions = bigger;
        profiler->regions_capacity = capacity;
    }

    region = &profiler->regions[profiler->n_regions];
    memset(region, 0, sizeof(*region));
    region->name = strdup(name);
    region->source_line = -1;
    region->user_enabled = -1;
    region->keep_every = 1;
    region->start_times = (int64_t *)malloc(SP_INITIAL_CAPACITY * sizeof(int64_t));
    region->end_times = (int64_t *)malloc(SP_INITIAL_CAPACITY * sizeof(int64_t));
    if (tag != NULL) {
        region->tag = strdup(tag);
    }
    if (region->name == NULL || region->start_times == NULL ||
        region->end_times == NULL || (tag != NULL && region->tag == NULL)) {
        free(region->name);
        free(region->tag);
        free(region->start_times);
        free(region->end_times);
        fprintf(stderr, "scope_profiler: out of memory registering '%s'\n", name);
        profiler->last_error = SP_ERR_NO_MEMORY;
        return SP_INVALID_REGION;
    }
    if (source_file != NULL) {
        region->source_file = strdup(source_file);
        region->source_line = region->source_file != NULL ? source_line : -1;
    }
    region->capacity = SP_INITIAL_CAPACITY;
    update_enabled(profiler, region);

    profiler->last_error = SP_OK;
    return profiler->n_regions++;
}

SP_IMPL_API int sp_profiler_region(sp_profiler *profiler, const char *name)
{
    return sp_profiler_region_impl(profiler, name, NULL, NULL, -1);
}

SP_IMPL_API int sp_profiler_region_at(
    sp_profiler *profiler,
    const char *name,
    const char *source_file,
    int source_line)
{
    return sp_profiler_region_impl(profiler, name, NULL, source_file, source_line);
}

SP_IMPL_API int sp_profiler_region_tagged(
    sp_profiler *profiler,
    const char *name,
    const char *tag,
    const char *source_file,
    int source_line)
{
    return sp_profiler_region_impl(profiler, name, tag, source_file, source_line);
}

/* Double a region's timestamp buffers. Returns 0 on success. */
static int grow(sp_region_t *region)
{
    int64_t capacity = region->capacity > 0 ? region->capacity * 2 : 1;
    int64_t *starts;
    int64_t *ends;

    starts = (int64_t *)realloc(region->start_times, (size_t)capacity * sizeof(int64_t));
    if (starts == NULL) {
        return 1;
    }
    region->start_times = starts;

    ends = (int64_t *)realloc(region->end_times, (size_t)capacity * sizeof(int64_t));
    if (ends == NULL) {
        return 1;
    }
    region->end_times = ends;

    if (region->work != NULL) {
        double *work = (double *)realloc(region->work, (size_t)capacity * sizeof(double));
        int64_t slot;

        if (work == NULL) {
            return 1;
        }
        for (slot = region->capacity; slot < capacity; ++slot) {
            work[slot] = NAN;
        }
        region->work = work;
    }

    region->capacity = capacity;
    return 0;
}

/* ---------------------------------------------------------------------- */
/* Entering and leaving regions.                                           */
/* ---------------------------------------------------------------------- */

static void push_open(sp_profiler *profiler, int entry)
{
    if (profiler->open_depth < SP_MAX_OPEN) {
        profiler->open_stack[profiler->open_depth] = entry;
    }
    profiler->open_depth += 1;
}

static void pop_open(sp_profiler *profiler)
{
    if (profiler->open_depth > 0) {
        profiler->open_depth -= 1;
    }
}

/* Push a timed entry onto `r`'s stack (which has room) and start its clock
 * last, so the bookkeeping is not part of the call. Returns its serial. */
static int64_t begin_timed(sp_profiler *profiler, sp_region_t *r, int region)
{
    int64_t slot = -1;
    int d = r->depth;

    if (r->keep_every == 1 || (r->keep_every > 1 && r->keep_phase == 0)) {
        if (r->ptr < r->capacity || grow(r) == 0) {
            slot = r->ptr;
            r->ptr += 1;
        } else {
            fprintf(stderr, "scope_profiler: out of memory recording '%s'; "
                            "this call is counted but keeps no event\n",
                    r->name);
            profiler->last_error = SP_ERR_NO_MEMORY;
        }
    }
    if (r->keep_every > 1) {
        r->keep_phase += 1;
        if (r->keep_phase >= r->keep_every) {
            r->keep_phase = 0;
        }
    }
    if (slot >= 0 && r->work != NULL) {
        r->work[slot] = NAN;
    }
    r->num_calls += 1;
    r->open_slots[d] = slot;
    r->open_serials[d] = r->num_calls;
    r->skip_bits &= ~((uint64_t)1 << d);
    r->depth = d + 1;
    r->timed_depth += 1;
    push_open(profiler, region);
    r->open_starts[d] = sp_ticks(profiler);
    return r->num_calls;
}

SP_IMPL_API void sp_profiler_begin(sp_profiler *profiler, int region)
{
    sp_region_t *r;

    if (profiler == NULL || !profiler->active || region < 0 || region >= profiler->n_regions) {
        return;
    }
    r = &profiler->regions[region];

    if (r->depth >= SP_MAX_DEPTH) {
        if (r->overflow == 0) {
            fprintf(stderr,
                    "scope_profiler: region '%s' nested deeper than %d; "
                    "the deeper calls are not timed\n",
                    r->name, SP_MAX_DEPTH);
        }
        r->overflow += 1;
        return;
    }
    if (!r->enabled || profiler->paused) {
        r->skip_bits |= (uint64_t)1 << r->depth;
        r->depth += 1;
        push_open(profiler, -(region + 1));
        return;
    }
    begin_timed(profiler, r, region);
    profiler->last_error = SP_OK;
}

SP_IMPL_API int sp_profiler_work(sp_profiler *profiler, double amount)
{
    sp_region_t *r;
    int entry;
    int64_t slot;

    if (profiler == NULL || !profiler->active) {
        return SP_ERR_INACTIVE;
    }
    if (profiler->open_depth <= 0 || profiler->open_depth > SP_MAX_OPEN) {
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    entry = profiler->open_stack[profiler->open_depth - 1];
    if (entry < 0) {
        /* The innermost call is skipped (disabled or paused): nothing to
         * attach the work to, and nothing wrong either. */
        profiler->last_error = SP_OK;
        return SP_OK;
    }
    r = &profiler->regions[entry];
    if (r->depth <= 0) {
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    slot = r->open_slots[r->depth - 1];
    if (slot < 0) {
        /* Timed, but sampling keeps no event for this call. */
        profiler->last_error = SP_OK;
        return SP_OK;
    }
    if (r->work == NULL) {
        int64_t i;

        r->work = (double *)malloc((size_t)r->capacity * sizeof(double));
        if (r->work == NULL) {
            profiler->last_error = SP_ERR_NO_MEMORY;
            return SP_ERR_NO_MEMORY;
        }
        for (i = 0; i < r->capacity; ++i) {
            r->work[i] = NAN;
        }
    }
    r->work[slot] = amount;
    profiler->last_error = SP_OK;
    return SP_OK;
}

/* End `region`'s innermost entry, which is timed, recording it into the
 * statistics and, if it kept a slot, the timeline. Does not touch the
 * cross-region open_stack; callers pop that themselves. */
static void end_timed(sp_profiler *profiler, sp_region_t *region)
{
    int64_t end = sp_ticks(profiler);
    int64_t start;
    int64_t slot;
    int64_t duration;
    double shifted;
    int d;

    d = region->depth - 1;
    region->depth = d;
    region->timed_depth -= 1;
    slot = region->open_slots[d];
    start = region->open_starts[d];
    if (slot >= 0) {
        region->start_times[slot] = start;
        region->end_times[slot] = end;
    }

    duration = end - start;
    if (region->stat_calls == 0) {
        region->minimum = duration;
        region->maximum = duration;
        region->first = duration;
        region->start_minimum = start;
        region->end_maximum = end;
    } else {
        if (duration < region->minimum) {
            region->minimum = duration;
        }
        if (duration > region->maximum) {
            region->maximum = duration;
        }
        if (start < region->start_minimum) {
            region->start_minimum = start;
        }
        if (end > region->end_maximum) {
            region->end_maximum = end;
        }
    }
    shifted = (double)(duration - region->first);
    region->shifted_sum += shifted;
    region->shifted_square += shifted * shifted;
    region->last = duration;
    region->total += duration;
    region->stat_calls += 1;
    profiler->last_error = SP_OK;
}

/* Close `r`'s innermost entry, whichever kind it is. */
static void end_entry(sp_profiler *profiler, sp_region_t *r)
{
    if ((r->skip_bits >> (r->depth - 1)) & 1u) {
        r->depth -= 1;
        r->skip_bits &= ~((uint64_t)1 << r->depth);
        return;
    }
    end_timed(profiler, r);
}

SP_IMPL_API void sp_profiler_end(sp_profiler *profiler, int region)
{
    sp_region_t *r;

    if (profiler == NULL || !profiler->active || region < 0 || region >= profiler->n_regions) {
        return;
    }
    r = &profiler->regions[region];

    if (r->overflow > 0) {
        r->overflow -= 1;
        return;
    }
    if (r->depth <= 0) {
        fprintf(stderr, "scope_profiler: sp_end('%s') without a matching sp_begin\n",
                r->name);
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return;
    }
    pop_open(profiler);
    end_entry(profiler, r);
}

SP_IMPL_API int sp_profiler_end_last(sp_profiler *profiler)
{
    int entry;
    int region;
    sp_region_t *r;

    if (profiler == NULL || !profiler->active || profiler->open_depth <= 0) {
        if (profiler != NULL) {
            profiler->last_error = SP_ERR_UNMATCHED_END;
        }
        return SP_ERR_UNMATCHED_END;
    }
    profiler->open_depth -= 1;
    if (profiler->open_depth >= SP_MAX_OPEN) {
        /* This entry's region id was never recorded (stack overflowed while
         * it was pushed); nothing safe to end. */
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    entry = profiler->open_stack[profiler->open_depth];
    region = entry >= 0 ? entry : -entry - 1;
    if (region >= profiler->n_regions || profiler->regions[region].depth <= 0) {
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    r = &profiler->regions[region];
    end_entry(profiler, r);
    profiler->last_error = SP_OK;
    return SP_OK;
}

SP_IMPL_API sp_scope sp_profiler_scope_begin(sp_profiler *profiler, int region)
{
    sp_scope scope;
    sp_region_t *r;

    scope.profiler = profiler;
    scope.region = region;
    scope.slot = -1;

    if (profiler == NULL || !profiler->active || region < 0 || region >= profiler->n_regions) {
        return scope;
    }
    r = &profiler->regions[region];
    /* A disabled or paused scope pushes nothing: its token is inert, and its
     * destructor ends nothing. */
    if (!r->enabled || profiler->paused) {
        return scope;
    }
    if (r->depth >= SP_MAX_DEPTH) {
        fprintf(stderr,
                "scope_profiler: region '%s' nested deeper than %d; "
                "this call is not timed\n",
                r->name, SP_MAX_DEPTH);
        return scope;
    }
    scope.slot = begin_timed(profiler, r, region);
    profiler->last_error = SP_OK;
    return scope;
}

SP_IMPL_API int sp_scope_end(sp_scope *scope)
{
    sp_profiler *profiler;
    sp_region_t *r;
    int top;

    if (scope == NULL || scope->slot < 0) {
        return SP_ERR_UNMATCHED_END;
    }
    profiler = scope->profiler;
    if (profiler == NULL || !profiler->active ||
        scope->region < 0 || scope->region >= profiler->n_regions) {
        scope->slot = -1;
        return SP_ERR_UNMATCHED_END;
    }
    r = &profiler->regions[scope->region];
    top = r->depth - 1;

    if (top < 0 || ((r->skip_bits >> top) & 1u) || r->open_serials[top] != scope->slot) {
        /* Something else is on top - ending this token now would mistime
         * whichever call actually is. The call this token names is still
         * open; leave the token valid so it can be ended once it is on top
         * (e.g. an inner scope, opened after this one, ends first). A token
         * whose call is no longer open at all is left inert. */
        int i;
        int open = 0;

        for (i = 0; i < r->depth; ++i) {
            if (!((r->skip_bits >> i) & 1u) && r->open_serials[i] == scope->slot) {
                open = 1;
            }
        }
        if (!open) {
            scope->slot = -1;
        }
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }

    pop_open(profiler);
    end_timed(profiler, r);
    scope->slot = -1;
    return SP_OK;
}

SP_IMPL_API int sp_profiler_reset(sp_profiler *profiler)
{
    int i;

    if (profiler == NULL) {
        return SP_ERR_INACTIVE;
    }
    for (i = 0; i < profiler->n_regions; ++i) {
        if (profiler->regions[i].depth != 0) {
            profiler->last_error = SP_ERR_OPEN_SCOPES;
            return SP_ERR_OPEN_SCOPES;
        }
    }
    for (i = 0; i < profiler->n_regions; ++i) {
        sp_region_t *r = &profiler->regions[i];

        r->ptr = 0;
        r->num_calls = 0;
        r->keep_phase = 0;
        r->stat_calls = 0;
        r->total = 0;
        r->minimum = 0;
        r->maximum = 0;
        r->first = 0;
        r->last = 0;
        r->start_minimum = 0;
        r->end_maximum = 0;
        r->shifted_sum = 0.0;
        r->shifted_square = 0.0;
    }
    profiler->open_depth = 0;
    profiler->last_error = SP_OK;
    return SP_OK;
}

SP_IMPL_API int sp_profiler_get_region_stats(
    const sp_profiler *profiler,
    int region,
    sp_region_stats *stats)
{
    const sp_region_t *r;

    if (profiler == NULL || stats == NULL || region < 0 || region >= profiler->n_regions) {
        return SP_ERR_INACTIVE;
    }
    /* The rate is a cache of the clock, not observable state. */
    calibrate((sp_profiler *)profiler);
    r = &profiler->regions[region];
    stats->calls = r->num_calls;
    stats->total_ns = span_ns(profiler, r->total);
    stats->min_ns = span_ns(profiler, r->minimum);
    stats->max_ns = span_ns(profiler, r->maximum);
    return SP_OK;
}

/* A region's exact statistics, in nanoseconds, for the writers. Call after
 * calibrate(). */
typedef struct {
    int64_t calls;
    int64_t total;
    int64_t minimum;
    int64_t maximum;
    int64_t first;
    int64_t last;
    int64_t start_minimum;
    int64_t end_maximum;
    double mean;
    double m2;
} sp_stats_ns;

static void region_stats_ns(const sp_profiler *profiler, const sp_region_t *r, sp_stats_ns *out)
{
    double scale = profiler->cycle_counter ? profiler->ns_per_tick : 1.0;

    memset(out, 0, sizeof(*out));
    out->calls = r->stat_calls;
    if (r->stat_calls == 0) {
        return;
    }
    out->total = span_ns(profiler, r->total);
    out->minimum = span_ns(profiler, r->minimum);
    out->maximum = span_ns(profiler, r->maximum);
    out->first = span_ns(profiler, r->first);
    out->last = span_ns(profiler, r->last);
    out->start_minimum = time_ns(profiler, r->start_minimum);
    out->end_maximum = time_ns(profiler, r->end_maximum);
    out->mean = ((double)r->first + r->shifted_sum / (double)r->stat_calls) * scale;
    out->m2 = (r->shifted_square - r->shifted_sum * r->shifted_sum / (double)r->stat_calls) *
              scale * scale;
    if (out->m2 < 0.0) {
        out->m2 = 0.0;
    }
}

/* ---------------------------------------------------------------------- */
/* Overhead.                                                               */
/* ---------------------------------------------------------------------- */

SP_IMPL_API double sp_call_overhead_ns(void)
{
    sp_profiler *scratch;
    int region;
    int batch;
    int i;
    double best = -1.0;

    if (g_overhead_measured) {
        return g_call_overhead_ns;
    }
    g_overhead_measured = 1;
    /* A private profiler, without the environment's tags: the pair timed is
     * exactly what an enabled region costs. */
    scratch = create_profiler("scope_profiler_calibration", 0, 0);
    if (scratch == NULL || !scratch->active) {
        sp_destroy(scratch);
        return g_call_overhead_ns;
    }
    region = sp_profiler_region(scratch, "calibration");
    for (batch = 0; batch < 7 && region >= 0; ++batch) {
        int64_t start;
        int64_t elapsed;

        sp_profiler_reset(scratch);
        start = sp_now_ns();
        for (i = 0; i < 256; ++i) {
            sp_profiler_begin(scratch, region);
            sp_profiler_end(scratch, region);
        }
        elapsed = sp_now_ns() - start;
        if (batch > 0 && (best < 0.0 || (double)elapsed / 256.0 < best)) {
            best = (double)elapsed / 256.0;
        }
    }
    sp_destroy(scratch);
    g_call_overhead_ns = best;
    return g_call_overhead_ns;
}

/* ---------------------------------------------------------------------- */
/* Output format.                                                          */
/* ---------------------------------------------------------------------- */

SP_IMPL_API int sp_hdf5_available(void)
{
#ifdef SP_USE_HDF5
    return 1;
#else
    return 0;
#endif
}

SP_IMPL_API sp_output_format sp_default_output_format(void)
{
    return sp_hdf5_available() ? SP_OUTPUT_HDF5 : SP_OUTPUT_TRACE;
}

SP_IMPL_API sp_output_format sp_profiler_output_format(const sp_profiler *profiler)
{
    return profiler != NULL ? profiler->format : sp_default_output_format();
}

SP_IMPL_API int sp_profiler_set_output_format(sp_profiler *profiler, sp_output_format format)
{
    if (profiler == NULL || !profiler->active) {
        return SP_ERR_INACTIVE;
    }
    if (format == SP_OUTPUT_HDF5 && !sp_hdf5_available()) {
        /* Keep the format the profiler already has: a program that always
         * asks for HDF5 still gets a trace out of a build without it. */
        profiler->last_error = SP_ERR_UNSUPPORTED;
        return SP_ERR_UNSUPPORTED;
    }
    if (format != SP_OUTPUT_HDF5 && format != SP_OUTPUT_TRACE) {
        profiler->last_error = SP_ERR_UNSUPPORTED;
        return SP_ERR_UNSUPPORTED;
    }
    if (format != profiler->format) {
        /* The suffix is part of the cached path, so it has to be rebuilt. */
        free(profiler->cached_path);
        profiler->cached_path = NULL;
        profiler->format = format;
    }
    profiler->last_error = SP_OK;
    return SP_OK;
}

/* "<prefix>_rank<NNNNN>.<suffix>" for the selected format, cached on the
 * profiler after the first call. */
static const char *output_path(sp_profiler *profiler)
{
    const char *prefix;
    const char *suffix;
    size_t length;

    if (profiler->cached_path != NULL) {
        return profiler->cached_path;
    }

    prefix = profiler->output_prefix != NULL ? profiler->output_prefix : "scope_profile";
    suffix = profiler->format == SP_OUTPUT_HDF5 ? "h5" : "spt";
    length = strlen(prefix) + 32;
    profiler->cached_path = (char *)malloc(length);
    if (profiler->cached_path == NULL) {
        return NULL;
    }
    snprintf(
        profiler->cached_path, length, "%s_rank%05d.%s", prefix, profiler->rank_id, suffix);
    return profiler->cached_path;
}

SP_IMPL_API const char *sp_profiler_output_path(const sp_profiler *profiler)
{
    if (profiler == NULL) {
        return NULL;
    }
    /* output_path() only mutates the cache, not anything observable; cast
     * away const to share the lazy-build logic with the writers below. */
    return output_path((sp_profiler *)profiler);
}

/* How many of a region's kept slots have both a start and an end time:
 * everything, unless a call that kept a slot is still open, in which case its
 * slot (and any nested ones after it) has no end time yet and is excluded. */
static int64_t written_count(const sp_region_t *region)
{
    int i;

    for (i = 0; i < region->depth; ++i) {
        if (!((region->skip_bits >> i) & 1u) && region->open_slots[i] >= 0) {
            return region->open_slots[i];
        }
    }
    return region->ptr;
}

/* Whether the writers include a region: it has events, or completed calls
 * whose events sampling dropped. */
static int has_output(const sp_region_t *region)
{
    return written_count(region) > 0 || region->stat_calls > 0;
}

/* A region's first `count` start (or end) times converted to nanoseconds,
 * `chunk` values at a time starting at `offset`, into `buffer`. */
static void export_times(
    const sp_profiler *profiler,
    const int64_t *ticks,
    int64_t offset,
    int64_t chunk,
    int64_t *buffer)
{
    int64_t i;

    for (i = 0; i < chunk; ++i) {
        buffer[i] = time_ns(profiler, ticks[offset + i]);
    }
}

/* Write `count` timestamps converted to nanoseconds; 0 on success. */
static int write_times(const sp_profiler *profiler, const int64_t *ticks, int64_t count, FILE *out)
{
    int64_t buffer[4096];
    int64_t offset;

    if (!profiler->cycle_counter) {
        return fwrite(ticks, sizeof(int64_t), (size_t)count, out) != (size_t)count;
    }
    for (offset = 0; offset < count; offset += 4096) {
        int64_t chunk = count - offset < 4096 ? count - offset : 4096;

        export_times(profiler, ticks, offset, chunk, buffer);
        if (fwrite(buffer, sizeof(int64_t), (size_t)chunk, out) != (size_t)chunk) {
            return 1;
        }
    }
    return 0;
}

/* Shared by sp_profiler_flush() and sp_profiler_finalize(). Does not modify
 * what `profiler` recorded - flush must be safe to call while profiling
 * continues. */
static int write_trace(sp_profiler *profiler)
{
    const char *path;
    FILE *out;
    int32_t version = SP_FORMAT_VERSION;
    int32_t rank = (int32_t)profiler->rank_id;
    int64_t written_regions = 0;
    double overhead = sp_call_overhead_ns();
    int i;
    int failed = 0;

    for (i = 0; i < profiler->n_regions; ++i) {
        if (has_output(&profiler->regions[i])) {
            written_regions += 1;
        }
    }

    path = output_path(profiler);
    if (path == NULL) {
        fprintf(stderr, "scope_profiler: out of memory writing the trace\n");
        profiler->last_error = SP_ERR_NO_MEMORY;
        return 1;
    }

    out = fopen(path, "wb");
    if (out == NULL) {
        fprintf(stderr, "scope_profiler: cannot write %s\n", path);
        profiler->last_error = SP_ERR_IO;
        return 1;
    }

    failed |= fwrite(SP_MAGIC, sizeof(SP_MAGIC), 1, out) != 1;
    failed |= fwrite(&version, sizeof(version), 1, out) != 1;
    failed |= fwrite(&rank, sizeof(rank), 1, out) != 1;
    failed |= fwrite(&written_regions, sizeof(written_regions), 1, out) != 1;
    failed |= fwrite(&overhead, sizeof(overhead), 1, out) != 1;

    for (i = 0; i < profiler->n_regions && !failed; ++i) {
        sp_region_t *region = &profiler->regions[i];
        sp_stats_ns stats;
        int64_t fields[8];
        double moments[2];
        int32_t name_len;
        int32_t source_len;
        int32_t source_line;
        int32_t tag_len;
        int64_t count;

        if (!has_output(region)) {
            continue;
        }
        count = written_count(region);
        region_stats_ns(profiler, region, &stats);
        name_len = (int32_t)strlen(region->name);
        source_len = region->source_file != NULL ? (int32_t)strlen(region->source_file) : 0;
        source_line = region->source_file != NULL ? region->source_line : -1;
        tag_len = region->tag != NULL ? (int32_t)strlen(region->tag) : 0;

        failed |= fwrite(&name_len, sizeof(name_len), 1, out) != 1;
        failed |= fwrite(region->name, 1, (size_t)name_len, out) != (size_t)name_len;
        failed |= fwrite(&source_len, sizeof(source_len), 1, out) != 1;
        failed |= source_len > 0 &&
                  fwrite(region->source_file, 1, (size_t)source_len, out) != (size_t)source_len;
        failed |= fwrite(&source_line, sizeof(source_line), 1, out) != 1;
        failed |= fwrite(&tag_len, sizeof(tag_len), 1, out) != 1;
        failed |= tag_len > 0 && fwrite(region->tag, 1, (size_t)tag_len, out) != (size_t)tag_len;
        fields[0] = stats.calls;
        fields[1] = stats.total;
        fields[2] = stats.minimum;
        fields[3] = stats.maximum;
        fields[4] = stats.first;
        fields[5] = stats.last;
        fields[6] = stats.start_minimum;
        fields[7] = stats.end_maximum;
        moments[0] = stats.mean;
        moments[1] = stats.m2;
        failed |= fwrite(fields, sizeof(int64_t), 8, out) != 8;
        failed |= fwrite(moments, sizeof(double), 2, out) != 2;
        failed |= fwrite(&count, sizeof(count), 1, out) != 1;
        failed |= write_times(profiler, region->start_times, count, out);
        failed |= write_times(profiler, region->end_times, count, out);
        {
            int32_t has_work = region->work != NULL ? 1 : 0;

            failed |= fwrite(&has_work, sizeof(has_work), 1, out) != 1;
            failed |= has_work &&
                      fwrite(region->work, sizeof(double), (size_t)count, out) != (size_t)count;
        }
    }

    if (fclose(out) != 0) {
        failed = 1;
    }
    if (failed) {
        fprintf(stderr, "scope_profiler: failed to write %s\n", path);
        profiler->last_error = SP_ERR_IO;
    }
    return failed;
}

#ifdef SP_USE_HDF5
/* Defines write_hdf5(), which uses output_path() and written_count() above. */
#include "scope_profiler_hdf5.h"
#endif

/* Write whichever format this profiler was configured for. */
static int write_output(sp_profiler *profiler)
{
    calibrate(profiler);
    profiler->rate_frozen = 1;
#ifdef SP_USE_HDF5
    if (profiler->format == SP_OUTPUT_HDF5) {
        return write_hdf5(profiler);
    }
#endif
    return write_trace(profiler);
}

/* ---------------------------------------------------------------------- */
/* Line sampler.                                                           */
/* ---------------------------------------------------------------------- */

#ifdef SP_HAVE_SAMPLING

static uint64_t interrupted_ip(void *context)
{
    ucontext_t *uc = (ucontext_t *)context;

#if defined(__APPLE__) && defined(__aarch64__)
    return (uint64_t)uc->uc_mcontext->__ss.__pc;
#elif defined(__APPLE__) && defined(__x86_64__)
    return (uint64_t)uc->uc_mcontext->__ss.__rip;
#elif defined(__linux__) && defined(__x86_64__)
    return (uint64_t)uc->uc_mcontext.gregs[REG_RIP];
#elif defined(__linux__) && defined(__aarch64__)
    return (uint64_t)uc->uc_mcontext.pc;
#else
    (void)uc;
    return 0;
#endif
}

static void sample_handler(int signal_number, siginfo_t *info, void *context)
{
    sp_profiler *profiler = g_sampled;
    size_t slot;
    int depth;
    uint64_t ip;

    (void)signal_number;
    (void)info;
    g_tick_count += 1;
    if (profiler == NULL || g_samples == NULL) {
        return;
    }
    depth = profiler->open_depth;
    slot = g_sample_count;
    if (depth <= 0 || depth > SP_MAX_OPEN || slot >= SP_SAMPLE_CAPACITY) {
        return;
    }
    ip = interrupted_ip(context);
    if (ip == 0) {
        return;
    }
    if (profiler->open_stack[depth - 1] < 0) {
        return; /* a skipped (disabled or paused) call: not profiled */
    }
    g_samples[slot].region = profiler->open_stack[depth - 1];
    g_samples[slot].ip = ip;
    g_sample_count = slot + 1;
}

SP_IMPL_API int sp_profiler_stop_sampling(sp_profiler *profiler)
{
    struct itimerval off;

    (void)profiler;
    if (g_sample_hz == 0) {
        return SP_OK;
    }
    memset(&off, 0, sizeof(off));
    setitimer(ITIMER_PROF, &off, NULL);
    sigaction(SIGPROF, &g_old_action, NULL);
    g_sample_hz = 0;
    return SP_OK;
}

SP_IMPL_API int sp_profiler_start_sampling(sp_profiler *profiler, int hz)
{
    struct sigaction action;
    struct itimerval timer;

    if (profiler == NULL || !profiler->active) {
        return SP_ERR_INACTIVE;
    }
    if (hz <= 0 || hz > 1000000) {
        return SP_ERR_UNSUPPORTED;
    }
    if (g_sample_hz != 0) {
        sp_profiler_stop_sampling(profiler);
    }
    if (g_samples == NULL) {
        g_samples = (sp_sample_t *)malloc(sizeof(sp_sample_t) * SP_SAMPLE_CAPACITY);
        if (g_samples == NULL) {
            return SP_ERR_NO_MEMORY;
        }
    }
    g_sample_count = 0;
    g_tick_count = 0;
    g_sampled = profiler;

    memset(&action, 0, sizeof(action));
    action.sa_sigaction = sample_handler;
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGPROF, &action, &g_old_action) != 0) {
        return SP_ERR_UNSUPPORTED;
    }

    timer.it_interval.tv_sec = hz == 1 ? 1 : 0;
    timer.it_interval.tv_usec = hz == 1 ? 0 : (suseconds_t)(1000000 / hz);
    timer.it_value = timer.it_interval;
    if (setitimer(ITIMER_PROF, &timer, NULL) != 0) {
        sigaction(SIGPROF, &g_old_action, NULL);
        return SP_ERR_UNSUPPORTED;
    }
    g_sample_hz = hz;
    g_sample_hz_used = hz;
    return SP_OK;
}

static int write_str(FILE *out, const char *text)
{
    int32_t length = (int32_t)strlen(text);

    return fwrite(&length, sizeof(length), 1, out) != 1 ||
           fwrite(text, 1, (size_t)length, out) != (size_t)length;
}

/* "<prefix>_rank<NNNNN>.sps": region names, the modules the samples fell in,
 * and the raw samples. Addresses are turned into lines afterwards, by
 * scope_profiler.native_samples, so nothing slow runs in the profiled
 * program. */
static int write_samples(sp_profiler *profiler)
{
    const char *prefix = profiler->output_prefix != NULL ? profiler->output_prefix
                                                         : "scope_profile";
    size_t path_len = strlen(prefix) + 32;
    char *path = (char *)malloc(path_len);
    FILE *out;
    int32_t version = SP_SAMPLE_VERSION;
    int32_t rank = (int32_t)profiler->rank_id;
    int32_t hz = (int32_t)g_sample_hz_used;
    int64_t ticks = (int64_t)g_tick_count;
    int32_t n_regions = (int32_t)profiler->n_regions;
    int32_t n_modules = 0;
    int32_t *module_of;
    const char **module_path = NULL;
    uint64_t *module_base = NULL;
    int64_t n_samples = (int64_t)g_sample_count;
    int64_t i;
    int32_t m;
    int failed = 0;

    if (path == NULL) {
        return 1;
    }
    snprintf(path, path_len, "%s_rank%05d.sps", prefix, profiler->rank_id);

    /* Resolve each sample's module with dladdr(), remembering the modules in
     * order of first appearance. */
    module_of = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n_samples > 0 ? n_samples : 1));
    module_path = (const char **)malloc(sizeof(char *) * 256);
    module_base = (uint64_t *)malloc(sizeof(uint64_t) * 256);
    if (module_of == NULL || module_path == NULL || module_base == NULL) {
        free(module_of);
        free(module_path);
        free(module_base);
        free(path);
        return 1;
    }
    for (i = 0; i < n_samples; ++i) {
        Dl_info info;

        module_of[i] = -1;
        if (dladdr((void *)(uintptr_t)g_samples[i].ip, &info) == 0 || info.dli_fname == NULL) {
            continue;
        }
        for (m = 0; m < n_modules; ++m) {
            if (module_base[m] == (uint64_t)(uintptr_t)info.dli_fbase) {
                break;
            }
        }
        if (m == n_modules) {
            if (n_modules == 256) {
                continue;
            }
            module_path[m] = info.dli_fname;
            module_base[m] = (uint64_t)(uintptr_t)info.dli_fbase;
            n_modules += 1;
        }
        module_of[i] = m;
    }

    out = fopen(path, "wb");
    if (out == NULL) {
        fprintf(stderr, "scope_profiler: cannot write %s\n", path);
        free(module_of);
        free(module_path);
        free(module_base);
        free(path);
        return 1;
    }
    failed |= fwrite(SP_SAMPLE_MAGIC, 8, 1, out) != 1;
    failed |= fwrite(&version, sizeof(version), 1, out) != 1;
    failed |= fwrite(&rank, sizeof(rank), 1, out) != 1;
    failed |= fwrite(&hz, sizeof(hz), 1, out) != 1;
    failed |= fwrite(&ticks, sizeof(ticks), 1, out) != 1;
    failed |= fwrite(&n_regions, sizeof(n_regions), 1, out) != 1;
    for (m = 0; m < n_regions && !failed; ++m) {
        failed |= write_str(out, profiler->regions[m].name);
    }
    failed |= fwrite(&n_modules, sizeof(n_modules), 1, out) != 1;
    for (m = 0; m < n_modules && !failed; ++m) {
        failed |= write_str(out, module_path[m]);
        failed |= fwrite(&module_base[m], sizeof(uint64_t), 1, out) != 1;
    }
    failed |= fwrite(&n_samples, sizeof(n_samples), 1, out) != 1;
    for (i = 0; i < n_samples && !failed; ++i) {
        failed |= fwrite(&g_samples[i].region, sizeof(int32_t), 1, out) != 1;
        failed |= fwrite(&module_of[i], sizeof(int32_t), 1, out) != 1;
        failed |= fwrite(&g_samples[i].ip, sizeof(uint64_t), 1, out) != 1;
    }
    if (fclose(out) != 0) {
        failed = 1;
    }
    if (failed) {
        fprintf(stderr, "scope_profiler: failed to write %s\n", path);
    }
    free(module_of);
    free(module_path);
    free(module_base);
    free(path);
    return failed;
}

#else /* !SP_HAVE_SAMPLING */

SP_IMPL_API int sp_profiler_stop_sampling(sp_profiler *profiler)
{
    (void)profiler;
    return SP_OK;
}

SP_IMPL_API int sp_profiler_start_sampling(sp_profiler *profiler, int hz)
{
    (void)profiler;
    (void)hz;
    return SP_ERR_UNSUPPORTED;
}

#endif /* SP_HAVE_SAMPLING */

SP_IMPL_API int sp_profiler_flush(sp_profiler *profiler)
{
    if (profiler == NULL || !profiler->active) {
        return 0;
    }
    return write_output(profiler);
}

SP_IMPL_API int sp_profiler_finalize(sp_profiler *profiler)
{
    int i;
    int failed;

    if (profiler == NULL || !profiler->active) {
        return 0;
    }

    for (i = 0; i < profiler->n_regions; ++i) {
        if (profiler->regions[i].timed_depth != 0) {
            fprintf(stderr,
                    "scope_profiler: region '%s' still open at sp_finalize "
                    "(depth %d); its last call(s) are dropped\n",
                    profiler->regions[i].name, profiler->regions[i].timed_depth);
            profiler->last_error = SP_ERR_OPEN_SCOPES;
        }
    }

    failed = write_output(profiler);

#ifdef SP_HAVE_SAMPLING
    if (g_sampled == profiler) {
        sp_profiler_stop_sampling(profiler);
        if (g_sample_hz_used != 0) {
            failed |= write_samples(profiler);
        }
        g_sampled = NULL;
        g_sample_count = 0;
        g_sample_hz_used = 0;
    }
#endif

    profiler->active = 0;
    release_buffers(profiler);
    return failed;
}

/* ---------------------------------------------------------------------- */
/* Global convenience API: delegates to a hidden default sp_profiler.      */
/* ---------------------------------------------------------------------- */

SP_IMPL_API int sp_init(const char *prefix, int rank)
{
    sp_destroy(g_default);
    g_default = sp_create(prefix, rank);
    if (g_default == NULL) {
        fprintf(stderr, "scope_profiler: out of memory in sp_init\n");
        return 1;
    }
#ifdef SP_HAVE_SAMPLING
    if (g_default->active && getenv("SCOPE_PROFILER_SAMPLE_HZ") != NULL) {
        int hz = atoi(getenv("SCOPE_PROFILER_SAMPLE_HZ"));

        if (hz > 0 && sp_profiler_start_sampling(g_default, hz) != SP_OK) {
            fprintf(stderr, "scope_profiler: could not start line sampling\n");
        }
    }
#endif
    return g_default->active ? 0 : 1;
}

SP_IMPL_API int sp_region(const char *name)
{
    return sp_profiler_region(g_default, name);
}

SP_IMPL_API int sp_region_at(const char *name, const char *source_file, int source_line)
{
    return sp_profiler_region_at(g_default, name, source_file, source_line);
}

SP_IMPL_API int sp_region_tagged(
    const char *name,
    const char *tag,
    const char *source_file,
    int source_line)
{
    return sp_profiler_region_tagged(g_default, name, tag, source_file, source_line);
}

SP_IMPL_API int sp_enable_tag(const char *tag)
{
    return sp_profiler_enable_tag(g_default, tag);
}

SP_IMPL_API int sp_disable_tag(const char *tag)
{
    return sp_profiler_disable_tag(g_default, tag);
}

SP_IMPL_API int sp_set_region_enabled(int region, int enabled)
{
    return sp_profiler_set_region_enabled(g_default, region, enabled);
}

SP_IMPL_API int sp_set_region_sampling(int region, int64_t keep_every)
{
    return sp_profiler_set_region_sampling(g_default, region, keep_every);
}

SP_IMPL_API void sp_pause(void)
{
    sp_profiler_pause(g_default);
}

SP_IMPL_API void sp_resume(void)
{
    sp_profiler_resume(g_default);
}

SP_IMPL_API void sp_begin(int region)
{
    sp_profiler_begin(g_default, region);
}

SP_IMPL_API void sp_end(int region)
{
    sp_profiler_end(g_default, region);
}

SP_IMPL_API int sp_work(double amount)
{
    return sp_profiler_work(g_default, amount);
}

SP_IMPL_API int64_t sp_num_calls(int region)
{
    sp_region_stats stats;

    if (sp_profiler_get_region_stats(g_default, region, &stats) != SP_OK) {
        return 0;
    }
    return stats.calls;
}

SP_IMPL_API int sp_is_active(void)
{
    return sp_profiler_is_active(g_default);
}

SP_IMPL_API int sp_set_output_format(sp_output_format format)
{
    return sp_profiler_set_output_format(g_default, format);
}

SP_IMPL_API sp_output_format sp_current_output_format(void)
{
    return sp_profiler_output_format(g_default);
}

SP_IMPL_API const char *sp_output_path(void)
{
    return sp_profiler_output_path(g_default);
}

SP_IMPL_API int sp_finalize(void)
{
    return sp_profiler_finalize(g_default);
}

SP_IMPL_API int sp_start_sampling(int hz)
{
    return sp_profiler_start_sampling(g_default, hz);
}

SP_IMPL_API int sp_stop_sampling(void)
{
    return sp_profiler_stop_sampling(g_default);
}

SP_IMPL_API sp_profiler *sp_default_profiler(void)
{
    return g_default;
}

#undef SP_IMPL_API
#undef SP_IMPL_GLOBAL

#endif /* SCOPE_PROFILER_IMPL_H */
