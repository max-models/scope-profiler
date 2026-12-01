/* Implementation of the C region API; see scope_profiler.h.
 *
 * Two output formats. The preferred one is HDF5, written directly in the
 * schema-2 layout scope_profiler/h5writer.py produces; it lives in
 * scope_profiler_hdf5.h and is compiled in only when SP_USE_HDF5 is defined,
 * so the default build keeps libc as its only dependency. The fallback, and
 * the only format a build without HDF5 can write, is the binary trace below.
 *
 * The trace format extends the one the Fortran API writes (documented in
 * scope_profiler/native_trace.py) with an optional source location per
 * region, gated on the format version so version-1 (Fortran) files keep
 * reading exactly as before:
 *
 *     char[8]   "SCOPEPRF"
 *     int32     format version (1 or 2)
 *     int32     rank
 *     int64     number of regions
 *     per region:
 *         int32     length of the name in bytes
 *         char[]    name
 *         - version 2 only --
 *         int32     length of the source file path in bytes (0 if unknown)
 *         char[]    source file path
 *         int32     source line (-1 if unknown)
 *         - end version 2 only --
 *         int64     number of calls
 *         int64[]   start timestamps, nanoseconds
 *         int64[]   end timestamps, nanoseconds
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
 * _POSIX_C_SOURCE there hides CLOCK_UPTIME_RAW, which is a Darwin extension --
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

/* Deepest recursion of a single region that can be open at once. */
#define SP_MAX_DEPTH 64

/* Deepest total nesting of open calls (any regions) sp_profiler_end_last()
 * can track at once. Overflowing this only degrades sp_profiler_end_last();
 * sp_profiler_begin/sp_profiler_end are unaffected, since they use each
 * region's own open_slots stack instead. */
#define SP_MAX_OPEN 1024

typedef struct {
    char *name;
    char *source_file;  /* NULL if unknown */
    int32_t source_line; /* -1 if unknown */
    int64_t *start_times;
    int64_t *end_times;
    double *work;     /* work per call, NaN if none; NULL until sp_work() */
    int64_t ptr;      /* slots used */
    int64_t capacity;
    int64_t num_calls;
    /* Slots reserved by calls still open, innermost last, so a recursive
     * re-entry reserves its own slot instead of overwriting the outer one. */
    int64_t open_slots[SP_MAX_DEPTH];
    int depth;
    int64_t total_ns;
    int64_t min_ns;
    int64_t max_ns;
    int64_t stat_calls;  /* completed sp_end()s; distinguishes "no calls yet"
                          * from "one call that happened to take 0ns" for
                          * min_ns/max_ns initialization */
} sp_region_t;

struct sp_profiler {
    sp_region_t *regions;
    int n_regions;
    int regions_capacity;
    int rank_id;
    char *output_prefix;
    char *cached_path;  /* built lazily by output_path(); freed when the
                         * output format changes, since the suffix does */
    sp_output_format format;
    int active;
    sp_status last_error;
    /* Cross-region stack of open calls, for sp_profiler_end_last(). */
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
    }
    profiler->open_depth = 0;
}

SP_IMPL_API sp_profiler *sp_create(const char *prefix, int rank)
{
    sp_profiler *profiler = (sp_profiler *)calloc(1, sizeof(*profiler));

    if (profiler == NULL) {
        return NULL;
    }
    /* Before the early returns below, so even a profiler that never records
     * anything reports the format (and the output path) this build writes. */
    profiler->format = sp_default_output_format();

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

    profiler->rank_id = rank;
    profiler->active = 1;
    profiler->last_error = SP_OK;
    return profiler;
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
        free(profiler->regions[i].start_times);
        free(profiler->regions[i].end_times);
        free(profiler->regions[i].work);
    }
    free(profiler->regions);
    free(profiler->output_prefix);
    free(profiler->cached_path);
    free(profiler);
}

static int sp_profiler_region_impl(
    sp_profiler *profiler,
    const char *name,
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
             * re-registered later with a source location (or vice versa,
             * which is a no-op here) - take it if this handle does not have
             * one yet. Never overwrites a location it already has. */
            if (source_file != NULL && profiler->regions[i].source_file == NULL) {
                profiler->regions[i].source_file = strdup(source_file);
                profiler->regions[i].source_line =
                    profiler->regions[i].source_file != NULL ? source_line : -1;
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
    region->start_times = (int64_t *)malloc(SP_INITIAL_CAPACITY * sizeof(int64_t));
    region->end_times = (int64_t *)malloc(SP_INITIAL_CAPACITY * sizeof(int64_t));
    if (region->name == NULL || region->start_times == NULL ||
        region->end_times == NULL) {
        free(region->name);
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

    profiler->last_error = SP_OK;
    return profiler->n_regions++;
}

SP_IMPL_API int sp_profiler_region(sp_profiler *profiler, const char *name)
{
    return sp_profiler_region_impl(profiler, name, NULL, -1);
}

SP_IMPL_API int sp_profiler_region_at(
    sp_profiler *profiler,
    const char *name,
    const char *source_file,
    int source_line)
{
    return sp_profiler_region_impl(profiler, name, source_file, source_line);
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

SP_IMPL_API void sp_profiler_begin(sp_profiler *profiler, int region)
{
    sp_region_t *r;

    if (profiler == NULL || !profiler->active || region < 0 || region >= profiler->n_regions) {
        return;
    }
    r = &profiler->regions[region];

    if (r->ptr >= r->capacity && grow(r) != 0) {
        fprintf(stderr, "scope_profiler: out of memory recording '%s'; "
                        "this call is not timed\n",
                r->name);
        profiler->last_error = SP_ERR_NO_MEMORY;
        return;
    }
    r->num_calls += 1;

    if (r->depth >= SP_MAX_DEPTH) {
        fprintf(stderr,
                "scope_profiler: region '%s' nested deeper than %d; "
                "this call is not timed\n",
                r->name, SP_MAX_DEPTH);
        return;
    }

    r->open_slots[r->depth] = r->ptr;
    r->depth += 1;
    r->ptr += 1;
    if (profiler->open_depth < SP_MAX_OPEN) {
        profiler->open_stack[profiler->open_depth] = region;
    }
    profiler->open_depth += 1;
    if (r->work != NULL) {
        r->work[r->open_slots[r->depth - 1]] = NAN;
    }
    r->start_times[r->open_slots[r->depth - 1]] = sp_now_ns();
    profiler->last_error = SP_OK;
}

SP_IMPL_API int sp_profiler_work(sp_profiler *profiler, double amount)
{
    sp_region_t *r;
    int region;

    if (profiler == NULL || !profiler->active) {
        return SP_ERR_INACTIVE;
    }
    if (profiler->open_depth <= 0 || profiler->open_depth > SP_MAX_OPEN) {
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    region = profiler->open_stack[profiler->open_depth - 1];
    r = &profiler->regions[region];
    if (r->depth <= 0) {
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    if (r->work == NULL) {
        int64_t slot;

        r->work = (double *)malloc((size_t)r->capacity * sizeof(double));
        if (r->work == NULL) {
            profiler->last_error = SP_ERR_NO_MEMORY;
            return SP_ERR_NO_MEMORY;
        }
        for (slot = 0; slot < r->capacity; ++slot) {
            r->work[slot] = NAN;
        }
    }
    r->work[r->open_slots[r->depth - 1]] = amount;
    profiler->last_error = SP_OK;
    return SP_OK;
}

/* End the call currently open in `region` (its innermost, per open_slots),
 * recording it into the running stats. Does not touch the cross-region
 * open_stack; callers pop that themselves. */
static void end_region(sp_profiler *profiler, sp_region_t *region)
{
    int64_t slot;
    int64_t duration;

    region->depth -= 1;
    slot = region->open_slots[region->depth];
    region->end_times[slot] = sp_now_ns();

    duration = region->end_times[slot] - region->start_times[slot];
    if (region->stat_calls == 0) {
        region->min_ns = duration;
        region->max_ns = duration;
    } else {
        if (duration < region->min_ns) {
            region->min_ns = duration;
        }
        if (duration > region->max_ns) {
            region->max_ns = duration;
        }
    }
    region->total_ns += duration;
    region->stat_calls += 1;
    profiler->last_error = SP_OK;
}

SP_IMPL_API void sp_profiler_end(sp_profiler *profiler, int region)
{
    sp_region_t *r;

    if (profiler == NULL || !profiler->active || region < 0 || region >= profiler->n_regions) {
        return;
    }
    r = &profiler->regions[region];

    if (r->depth <= 0) {
        fprintf(stderr, "scope_profiler: sp_end('%s') without a matching sp_begin\n",
                r->name);
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return;
    }

    if (profiler->open_depth > 0) {
        profiler->open_depth -= 1;
    }
    end_region(profiler, r);
}

SP_IMPL_API int sp_profiler_end_last(sp_profiler *profiler)
{
    int region;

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
    region = profiler->open_stack[profiler->open_depth];
    if (region < 0 || region >= profiler->n_regions || profiler->regions[region].depth <= 0) {
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    end_region(profiler, &profiler->regions[region]);
    return SP_OK;
}

SP_IMPL_API sp_scope sp_profiler_scope_begin(sp_profiler *profiler, int region)
{
    sp_scope scope;

    scope.profiler = profiler;
    scope.region = region;
    scope.slot = -1;

    if (profiler == NULL || !profiler->active || region < 0 || region >= profiler->n_regions) {
        return scope;
    }
    sp_profiler_begin(profiler, region);
    if (profiler->regions[region].depth > 0) {
        scope.slot = profiler->regions[region].open_slots[profiler->regions[region].depth - 1];
    }
    return scope;
}

SP_IMPL_API int sp_scope_end(sp_scope *scope)
{
    sp_profiler *profiler;
    sp_region_t *r;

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

    if (r->depth <= 0 || r->open_slots[r->depth - 1] != scope->slot) {
        /* Something else is on top - ending this token now would mistime
         * whichever call actually is. The call this token names is still
         * open; leave the token valid so it can be ended once it is on top
         * (e.g. an inner scope, opened after this one, ends first). */
        profiler->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }

    if (profiler->open_depth > 0) {
        profiler->open_depth -= 1;
    }
    end_region(profiler, r);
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
        r->total_ns = 0;
        r->min_ns = 0;
        r->max_ns = 0;
        r->stat_calls = 0;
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
    r = &profiler->regions[region];
    stats->calls = r->num_calls;
    stats->total_ns = r->total_ns;
    stats->min_ns = r->min_ns;
    stats->max_ns = r->max_ns;
    return SP_OK;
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

/* How many of a region's reserved slots have both a start and an end time:
 * everything, unless a call is still open, in which case its slot (and any
 * nested ones after it) has no end time yet and is excluded. */
static int64_t written_count(const sp_region_t *region)
{
    return region->depth > 0 ? region->open_slots[0] : region->ptr;
}

/* Shared by sp_profiler_flush() and sp_profiler_finalize(). Does not modify
 * `profiler` - flush must be safe to call while profiling continues. */
static int write_trace(sp_profiler *profiler)
{
    const char *path;
    FILE *out;
    int32_t version = SP_FORMAT_VERSION;
    int32_t rank = (int32_t)profiler->rank_id;
    int64_t written_regions = 0;
    int i;
    int failed = 0;

    for (i = 0; i < profiler->n_regions; ++i) {
        if (written_count(&profiler->regions[i]) > 0) {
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

    for (i = 0; i < profiler->n_regions && !failed; ++i) {
        sp_region_t *region = &profiler->regions[i];
        int32_t name_len;
        int32_t source_len;
        int32_t source_line;
        int64_t count;

        count = written_count(region);
        if (count == 0) {
            continue;
        }
        name_len = (int32_t)strlen(region->name);
        source_len = region->source_file != NULL ? (int32_t)strlen(region->source_file) : 0;
        source_line = region->source_file != NULL ? region->source_line : -1;

        failed |= fwrite(&name_len, sizeof(name_len), 1, out) != 1;
        failed |= fwrite(region->name, 1, (size_t)name_len, out) != (size_t)name_len;
        failed |= fwrite(&source_len, sizeof(source_len), 1, out) != 1;
        failed |= source_len > 0 &&
                  fwrite(region->source_file, 1, (size_t)source_len, out) != (size_t)source_len;
        failed |= fwrite(&source_line, sizeof(source_line), 1, out) != 1;
        failed |= fwrite(&count, sizeof(count), 1, out) != 1;
        failed |= fwrite(region->start_times, sizeof(int64_t), (size_t)count, out) != (size_t)count;
        failed |= fwrite(region->end_times, sizeof(int64_t), (size_t)count, out) != (size_t)count;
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
        if (profiler->regions[i].depth != 0) {
            fprintf(stderr,
                    "scope_profiler: region '%s' still open at sp_finalize "
                    "(depth %d); its last call(s) are dropped\n",
                    profiler->regions[i].name, profiler->regions[i].depth);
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
