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
 *     int32     format version (1 to 5)
 *     int32     rank
 *     int64     number of regions
 *     - version 4 and later -
 *     float64   cost of one begin/end pair, ns (negative if unknown)
 *     - end version 4 and later -
 *     - version 5 only -
 *     int32     number of threads, then per thread, in index order:
 *         int32     length of the name in bytes
 *         char[]    name
 *         int64     ident (pthread_self(), or the OpenMP thread number)
 *         int64     OS thread id (0 if unknown)
 *         int64     first use, ns (on sp_now_ns()'s clock)
 *         int64     exit, ns (-1 if the thread had not exited)
 *         int64     CPU time, ns (-1 if unknown)
 *     - end version 5 only -
 *     per region:
 *         int32     length of the name in bytes
 *         char[]    name
 *         - version 2 and later -
 *         int32     length of the source file path in bytes (0 if unknown)
 *         char[]    source file path
 *         int32     source line (-1 if unknown)
 *         - version 4 and later -
 *         int32     length of the tag in bytes (0 if none)
 *         char[]    tag
 *         int64[8]  completed calls, total, minimum, maximum, first, last
 *                   (durations, ns), earliest start, latest end (ns)
 *         float64[2] mean duration and sum of squared deviations (ns, ns^2)
 *         - end version 4 and later -
 *         int64     number of events, at most the number of calls (fewer
 *                   when sampling kept only some)
 *         int64[]   start timestamps, nanoseconds
 *         int64[]   end timestamps, nanoseconds
 *         - version 3 and later -
 *         int32     1 if the calls reported work (sp_work), else 0
 *         float64[] work of each kept call, NaN for one that reported none
 *                   (only when the flag is 1)
 *         - end version 3 and later -
 *         - version 5 only -
 *         int32[]   index of the thread that made each kept call
 *         - end version 5 only -
 *
 * Events are in order of their start time, across threads.
 *
 * Threads. Every thread records into a lane of its own: its open calls, its
 * buffers and its statistics, which no other thread touches, so recording
 * takes no lock. What a region *is* - its name, tag, enabled state and
 * sampling - is shared, registered under the profiler's lock and never moved.
 * A thread finds its lane through a one-entry thread-local cache. Writing a
 * file (flush, finalize) and reset read every lane, so they must run while
 * no other thread is inside a region: after an OpenMP parallel region, say,
 * or once worker threads have been joined.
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

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#  include <sys/syscall.h>
#endif

/* Thread-local storage, in whichever spelling this compiler has. */
#if defined(__cplusplus)
#  define SP_TLS thread_local
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#  define SP_TLS _Thread_local
#else
#  define SP_TLS __thread
#endif

/* Loads and stores of values other threads read while this one writes them:
 * relaxed where only the value matters, release/acquire where it publishes
 * memory written before it (a new region, a new lane). */
#if defined(__GNUC__) || defined(__clang__)
#  define SP_LOAD(x) __atomic_load_n(&(x), __ATOMIC_RELAXED)
#  define SP_STORE(x, v) __atomic_store_n(&(x), (v), __ATOMIC_RELAXED)
#  define SP_ACQUIRE(x) __atomic_load_n(&(x), __ATOMIC_ACQUIRE)
#  define SP_RELEASE(x, v) __atomic_store_n(&(x), (v), __ATOMIC_RELEASE)
#  define SP_FETCH_ADD(x, v) __atomic_fetch_add(&(x), (v), __ATOMIC_RELAXED)
#else
#  define SP_LOAD(x) (x)
#  define SP_STORE(x, v) ((x) = (v))
#  define SP_ACQUIRE(x) (x)
#  define SP_RELEASE(x, v) ((x) = (v))
#  define SP_FETCH_ADD(x, v) (((x) += (v)) - (v))
#endif

/* The line sampler is POSIX-only; elsewhere sp_start_sampling() reports
 * SP_ERR_UNSUPPORTED and everything else is unaffected. */
#if !defined(_WIN32) && !defined(SP_NO_SAMPLING)
#  define SP_HAVE_SAMPLING 1
#  include <dlfcn.h>
#  include <signal.h>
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

/* Regions live in chunks of this many, which never move once allocated, so
 * a thread reading a region's definition never races a registration growing
 * the table. SP_MAX_REGION_CHUNKS chunks bound the number of regions. */
#define SP_CHUNK_SHIFT 8
#define SP_CHUNK_SIZE (1 << SP_CHUNK_SHIFT)
#define SP_MAX_REGION_CHUNKS 1024

/* Most threads one profiler records; calls on further threads are ignored,
 * with a warning. */
#define SP_MAX_THREADS 1024

/* Longest thread name kept, including the terminator. */
#define SP_THREAD_NAME 64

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

/* What a region is, shared by every thread. Written under the profiler's
 * lock; `enabled` and `keep_every` are read on every call, with relaxed
 * loads. */
typedef struct {
    char *name;
    char *source_file;   /* NULL if unknown */
    int32_t source_line; /* -1 if unknown */
    char *tag;           /* NULL: untagged, always on */
    int user_enabled;    /* -1: follow the tag; 0/1: set explicitly */
    int enabled;         /* effective state, kept up to date */
    int64_t keep_every;  /* timeline sampling: 1 all, N one in N, 0 none */
} sp_region_t;

/* What one thread recorded of one region. Only that thread writes it. */
typedef struct {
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
} sp_record_t;

/* One thread's view of one profiler: its records, its open calls, and its
 * row of the thread table. */
typedef struct {
    sp_record_t *records; /* indexed by region id */
    int n_records;        /* records allocated: ids below this one */
    /* Cross-region stack of open entries, for sp_profiler_end_last(): a
     * region id, or -(id + 1) for a skipped entry. */
    int open_stack[SP_MAX_OPEN];
    int open_depth;
    int paused;
    sp_status last_error;
    int index;            /* row in the thread table */
    pthread_t thread;
    int64_t native_id;    /* the OS's thread id, 0 if unknown */
    char name[SP_THREAD_NAME];
    int64_t start_ns;     /* when it first used the profiler */
    int64_t end_ns;       /* when it exited, -1 while alive */
    int64_t cpu_ns;       /* its CPU time at exit, -1 until then */
} sp_lane;

typedef struct {
    char **items;
    int count;
    int capacity;
} sp_tag_list;

struct sp_profiler {
    sp_region_t *chunks[SP_MAX_REGION_CHUNKS];
    int n_regions;      /* published with release once a region is complete */
    sp_lane *lanes[SP_MAX_THREADS];
    int n_lanes;        /* likewise */
    int lanes_full;     /* set once a thread found no free lane */
    pthread_mutex_t lock; /* registration, tags, lanes */
    pthread_key_t exit_key; /* runs lane_thread_exit() as a thread ends */
    int has_key;
    int rank_id;
    uint64_t id;
    char *output_prefix;
    char *cached_path;  /* built lazily by output_path(); freed when the
                         * output format changes, since the suffix does */
    sp_output_format format;
    int active;
    sp_status last_error; /* for a thread with no lane */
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
};

/* The lane the calling thread last used, and whose profiler it belongs to.
 * Profiler ids are never reused, so an entry for a destroyed profiler can
 * never match a live one. */
typedef struct {
    uint64_t profiler_id;
    sp_lane *lane;
} sp_lane_cache;

SP_IMPL_GLOBAL SP_TLS sp_lane_cache g_lane_cache = {0, NULL};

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
SP_IMPL_GLOBAL size_t g_sample_count = 0;
SP_IMPL_GLOBAL size_t g_tick_count = 0;
SP_IMPL_GLOBAL sp_profiler *g_sampled = NULL;
SP_IMPL_GLOBAL int g_sample_hz = 0;      /* non-zero while the timer runs */
SP_IMPL_GLOBAL int g_sample_hz_used = 0; /* rate of the last run, kept for the file */
SP_IMPL_GLOBAL struct sigaction g_old_action;
#endif

/* The profiler behind sp_init()/sp_region()/sp_begin()/sp_end()/sp_finalize(). */
SP_IMPL_GLOBAL sp_profiler *g_default = NULL;

/* The automatic start of the default context (see sp_handoff()).
 * g_auto_checked: the environment was read since the last hand-off, so the
 * fast path of default_profiler() is one load. g_auto_started: g_default is
 * the automatic one. g_auto_prefix: the prefix it started with, compared at
 * exit. */
SP_IMPL_GLOBAL int g_auto_checked = 0;
SP_IMPL_GLOBAL int g_auto_started = 0;
SP_IMPL_GLOBAL int g_auto_exit_registered = 0;
SP_IMPL_GLOBAL char *g_auto_prefix = NULL;
SP_IMPL_GLOBAL char *g_handoff_path = NULL;
SP_IMPL_GLOBAL pthread_mutex_t g_auto_lock = PTHREAD_MUTEX_INITIALIZER;
/* Holds sp_handoff()'s address once a context starts itself, so a header-
 * only C++ build, where it is an inline function, still emits it for dlsym(). */
SP_IMPL_GLOBAL const char *(*volatile g_handoff_entry)(void) = NULL;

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

/* ---------------------------------------------------------------------- */
/* Regions and lanes.                                                      */
/* ---------------------------------------------------------------------- */

/* Region `id`'s definition; `id` must be below n_regions. */
static sp_region_t *region_at(const sp_profiler *profiler, int id)
{
    return &profiler->chunks[id >> SP_CHUNK_SHIFT][id & (SP_CHUNK_SIZE - 1)];
}

/* Number of regions, as published to every thread. */
static int region_count(const sp_profiler *profiler)
{
    return SP_ACQUIRE(((sp_profiler *)profiler)->n_regions);
}

/* Number of lanes, as published to every thread. */
static int lane_count(const sp_profiler *profiler)
{
    return SP_ACQUIRE(((sp_profiler *)profiler)->n_lanes);
}

/* The calling thread's CPU time, ns, or -1. */
static int64_t thread_cpu_ns(void)
{
#ifdef CLOCK_THREAD_CPUTIME_ID
    struct timespec ts;

    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
    }
#endif
    return -1;
}

/* A lane's CPU time: at exit if it has exited, else now, where the OS lets
 * one thread read another's clock (Linux), or this is the calling thread. */
static int64_t lane_cpu_ns(const sp_lane *lane)
{
    if (lane->end_ns >= 0) {
        return lane->cpu_ns;
    }
    if (pthread_equal(lane->thread, pthread_self())) {
        return thread_cpu_ns();
    }
#if defined(__linux__)
    {
        clockid_t clock;
        struct timespec ts;

        if (pthread_getcpuclockid(lane->thread, &clock) == 0 &&
            clock_gettime(clock, &ts) == 0) {
            return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
        }
    }
#endif
    return -1;
}

/* pthread key destructor: the thread owning `value`'s lane is exiting. */
static void lane_thread_exit(void *value)
{
    sp_lane *lane = (sp_lane *)value;

    lane->cpu_ns = thread_cpu_ns();
    SP_STORE(lane->end_ns, sp_now_ns());
}

/* The OS's id for the calling thread, and whether it is the main thread. */
static int64_t current_native_id(int *is_main)
{
#if defined(__linux__)
    long tid = syscall(SYS_gettid);

    *is_main = tid == (long)getpid();
    return (int64_t)tid;
#elif defined(__APPLE__)
    uint64_t tid = 0;

    pthread_threadid_np(NULL, &tid);
    *is_main = pthread_main_np() != 0;
    return (int64_t)tid;
#else
    *is_main = 0;
    return 0;
#endif
}

/* The calling thread's live lane on `profiler`, created if `create` and
 * missing. NULL when there is none and none can be made. */
static sp_lane *find_lane(sp_profiler *profiler, int create)
{
    pthread_t self = pthread_self();
    sp_lane *lane = NULL;
    int count;
    int i;
    int is_main;

    if (g_lane_cache.profiler_id == profiler->id) {
        return g_lane_cache.lane;
    }
    pthread_mutex_lock(&profiler->lock);
    count = profiler->n_lanes;
    /* A dead thread's id can be reused by a new one; only live lanes match. */
    for (i = 0; i < count; ++i) {
        if (pthread_equal(profiler->lanes[i]->thread, self) &&
            SP_LOAD(profiler->lanes[i]->end_ns) < 0) {
            lane = profiler->lanes[i];
            break;
        }
    }
    if (lane == NULL && create) {
        if (count == SP_MAX_THREADS) {
            if (!profiler->lanes_full) {
                fprintf(stderr,
                        "scope_profiler: more than %d threads; calls on the "
                        "further ones are not recorded\n",
                        SP_MAX_THREADS);
                profiler->lanes_full = 1;
            }
        } else if ((lane = (sp_lane *)calloc(1, sizeof(*lane))) != NULL) {
            lane->index = count;
            lane->thread = self;
            lane->native_id = current_native_id(&is_main);
            if (is_main) {
                snprintf(lane->name, sizeof(lane->name), "main");
            } else {
                snprintf(lane->name, sizeof(lane->name), "thread %d", count);
            }
            lane->start_ns = sp_now_ns();
            lane->end_ns = -1;
            lane->cpu_ns = -1;
            if (profiler->has_key) {
                pthread_setspecific(profiler->exit_key, lane);
            }
            profiler->lanes[count] = lane;
            SP_RELEASE(profiler->n_lanes, count + 1);
        }
    }
    pthread_mutex_unlock(&profiler->lock);
    if (lane != NULL) {
        g_lane_cache.profiler_id = profiler->id;
        g_lane_cache.lane = lane;
    }
    return lane;
}

/* The calling thread's lane, created on first use. */
static sp_lane *current_lane(sp_profiler *profiler)
{
    if (g_lane_cache.profiler_id == profiler->id) {
        return g_lane_cache.lane;
    }
    return find_lane(profiler, 1);
}

/* Make room in `lane` for the record of region `id`. 0 on success. */
static int reserve_records(sp_lane *lane, int id)
{
    int capacity = lane->n_records > 0 ? lane->n_records : 16;
    sp_record_t *bigger;

    while (capacity <= id) {
        capacity *= 2;
    }
    bigger = (sp_record_t *)realloc(lane->records, (size_t)capacity * sizeof(*bigger));
    if (bigger == NULL) {
        return 1;
    }
    memset(bigger + lane->n_records, 0,
           (size_t)(capacity - lane->n_records) * sizeof(*bigger));
    lane->records = bigger;
    lane->n_records = capacity;
    return 0;
}

/* Record `status` as the calling thread's last error. */
static void set_error(sp_profiler *profiler, sp_status status)
{
    sp_lane *lane = find_lane(profiler, 0);

    if (lane != NULL) {
        lane->last_error = status;
    } else {
        profiler->last_error = status;
    }
}

SP_IMPL_API int sp_profiler_set_thread_name(sp_profiler *profiler, const char *name)
{
    sp_lane *lane;

    if (profiler == NULL || !profiler->active || name == NULL) {
        return SP_ERR_INACTIVE;
    }
    lane = current_lane(profiler);
    if (lane == NULL) {
        return SP_ERR_NO_MEMORY;
    }
    pthread_mutex_lock(&profiler->lock);
    snprintf(lane->name, sizeof(lane->name), "%s", name);
    pthread_mutex_unlock(&profiler->lock);
    lane->last_error = SP_OK;
    return SP_OK;
}

SP_IMPL_API int sp_profiler_num_threads(const sp_profiler *profiler)
{
    return profiler != NULL ? lane_count(profiler) : 0;
}

SP_IMPL_API int sp_profiler_thread_index(sp_profiler *profiler)
{
    sp_lane *lane;

    if (profiler == NULL || !profiler->active) {
        return -1;
    }
    lane = current_lane(profiler);
    return lane != NULL ? lane->index : -1;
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
    sp_lane *lane;

    if (profiler == NULL) {
        return SP_OK;
    }
    lane = profiler->active || profiler->n_lanes > 0
               ? find_lane((sp_profiler *)profiler, 0)
               : NULL;
    return lane != NULL ? lane->last_error : profiler->last_error;
}

SP_IMPL_API uint64_t sp_profiler_id(const sp_profiler *profiler)
{
    return profiler != NULL ? profiler->id : 0;
}

SP_IMPL_API int sp_profiler_num_regions(const sp_profiler *profiler)
{
    return profiler != NULL ? region_count(profiler) : 0;
}

SP_IMPL_API const char *sp_profiler_region_name(const sp_profiler *profiler, int region)
{
    if (profiler == NULL || region < 0 || region >= region_count(profiler)) {
        return NULL;
    }
    return region_at(profiler, region)->name;
}

/* Release a region's timestamp buffers but keep its name, source location and
 * counters. Used by sp_profiler_finalize(): call counts and stats stay
 * readable afterwards, matching the Fortran and Python APIs. */
static void release_buffers(sp_profiler *profiler)
{
    int l;
    int i;

    for (l = 0; l < profiler->n_lanes; ++l) {
        sp_lane *lane = profiler->lanes[l];

        for (i = 0; i < lane->n_records; ++i) {
            sp_record_t *r = &lane->records[i];

            free(r->start_times);
            free(r->end_times);
            free(r->work);
            r->start_times = NULL;
            r->end_times = NULL;
            r->work = NULL;
            r->capacity = 0;
            r->ptr = 0;
            r->depth = 0;
            r->timed_depth = 0;
            r->overflow = 0;
            r->skip_bits = 0;
        }
        lane->open_depth = 0;
    }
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

/* Call with the lock held. */
static void update_enabled(sp_profiler *profiler, sp_region_t *region)
{
    int enabled;

    if (region->user_enabled >= 0) {
        enabled = region->user_enabled;
    } else {
        enabled = region->tag == NULL || sp_profiler_tag_enabled(profiler, region->tag);
    }
    SP_STORE(region->enabled, enabled);
}

/* Call with the lock held. */
static void update_all_enabled(sp_profiler *profiler)
{
    int i;

    for (i = 0; i < profiler->n_regions; ++i) {
        update_enabled(profiler, region_at(profiler, i));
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
    pthread_mutex_lock(&profiler->lock);
    status = add_tag(profiler, tag, strlen(tag));
    update_all_enabled(profiler);
    pthread_mutex_unlock(&profiler->lock);
    set_error(profiler, (sp_status)status);
    return status;
}

SP_IMPL_API int sp_profiler_disable_tag(sp_profiler *profiler, const char *tag)
{
    int status = SP_OK;

    if (profiler == NULL || tag == NULL) {
        return SP_ERR_INACTIVE;
    }
    pthread_mutex_lock(&profiler->lock);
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
    pthread_mutex_unlock(&profiler->lock);
    set_error(profiler, (sp_status)status);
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
    if (profiler == NULL || region < 0 || region >= region_count(profiler)) {
        return NULL;
    }
    return region_at(profiler, region)->tag;
}

SP_IMPL_API int sp_profiler_set_region_enabled(sp_profiler *profiler, int region, int enabled)
{
    if (profiler == NULL || region < 0 || region >= region_count(profiler)) {
        return SP_ERR_INACTIVE;
    }
    pthread_mutex_lock(&profiler->lock);
    region_at(profiler, region)->user_enabled = enabled < 0 ? -1 : (enabled != 0);
    update_enabled(profiler, region_at(profiler, region));
    pthread_mutex_unlock(&profiler->lock);
    set_error(profiler, SP_OK);
    return SP_OK;
}

SP_IMPL_API int sp_profiler_region_enabled(const sp_profiler *profiler, int region)
{
    if (profiler == NULL || region < 0 || region >= region_count(profiler)) {
        return 0;
    }
    return SP_LOAD(region_at(profiler, region)->enabled);
}

/* Pauses are per thread: they belong to the block of code that took them. */
SP_IMPL_API void sp_profiler_pause(sp_profiler *profiler)
{
    sp_lane *lane;

    if (profiler != NULL && profiler->active && (lane = current_lane(profiler)) != NULL) {
        lane->paused += 1;
    }
}

SP_IMPL_API void sp_profiler_resume(sp_profiler *profiler)
{
    sp_lane *lane;

    if (profiler != NULL && profiler->active && (lane = current_lane(profiler)) != NULL &&
        lane->paused > 0) {
        lane->paused -= 1;
    }
}

SP_IMPL_API int sp_profiler_is_paused(const sp_profiler *profiler)
{
    sp_lane *lane;

    if (profiler == NULL || !profiler->active) {
        return 0;
    }
    lane = find_lane((sp_profiler *)profiler, 0);
    return lane != NULL && lane->paused > 0;
}

SP_IMPL_API int sp_profiler_set_region_sampling(
    sp_profiler *profiler,
    int region,
    int64_t keep_every)
{
    if (profiler == NULL || region < 0 || region >= region_count(profiler) || keep_every < 0) {
        return SP_ERR_INACTIVE;
    }
    /* Each thread keeps its own phase; a new rate starts every thread's
     * count afresh at its next call. */
    SP_STORE(region_at(profiler, region)->keep_every, keep_every);
    set_error(profiler, SP_OK);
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
    profiler->id = SP_FETCH_ADD(g_next_profiler_id, 1);
    profiler->ns_per_tick = 1.0;
    pthread_mutex_init(&profiler->lock, NULL);
    profiler->has_key = pthread_key_create(&profiler->exit_key, lane_thread_exit) == 0;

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
    /* First, so no thread exiting from here on calls into a freed lane. */
    if (profiler->has_key) {
        pthread_key_delete(profiler->exit_key);
    }
    if (g_lane_cache.profiler_id == profiler->id) {
        g_lane_cache.profiler_id = 0;
        g_lane_cache.lane = NULL;
    }
    release_buffers(profiler);
    for (i = 0; i < profiler->n_lanes; ++i) {
        free(profiler->lanes[i]->records);
        free(profiler->lanes[i]);
    }
    for (i = 0; i < profiler->n_regions; ++i) {
        free(region_at(profiler, i)->name);
        free(region_at(profiler, i)->source_file);
        free(region_at(profiler, i)->tag);
    }
    for (i = 0; i < SP_MAX_REGION_CHUNKS && profiler->chunks[i] != NULL; ++i) {
        free(profiler->chunks[i]);
    }
    tag_list_free(&profiler->tags);
    tag_list_free(&profiler->excluded);
    pthread_mutex_destroy(&profiler->lock);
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
    sp_region_t *region;
    int chunk;
    int i;
    int id;

    if (profiler == NULL) {
        return SP_INVALID_REGION;
    }
    if (!profiler->active || name == NULL) {
        set_error(profiler, SP_ERR_INACTIVE);
        return SP_INVALID_REGION;
    }

    pthread_mutex_lock(&profiler->lock);
    for (i = 0; i < profiler->n_regions; ++i) {
        region = region_at(profiler, i);
        if (strcmp(region->name, name) == 0) {
            /* Backfill: a name first seen via plain sp_region() may be
             * re-registered later with a source location or a tag - take
             * them if this handle does not have them yet. Never overwrites
             * what it already has. */
            if (source_file != NULL && region->source_file == NULL) {
                region->source_file = strdup(source_file);
                region->source_line = region->source_file != NULL ? source_line : -1;
            }
            if (tag != NULL && region->tag == NULL) {
                region->tag = strdup(tag);
                update_enabled(profiler, region);
            }
            pthread_mutex_unlock(&profiler->lock);
            set_error(profiler, SP_OK);
            return i;
        }
    }

    id = profiler->n_regions;
    chunk = id >> SP_CHUNK_SHIFT;
    if (chunk >= SP_MAX_REGION_CHUNKS) {
        pthread_mutex_unlock(&profiler->lock);
        fprintf(stderr, "scope_profiler: too many regions registering '%s'\n", name);
        set_error(profiler, SP_ERR_NO_MEMORY);
        return SP_INVALID_REGION;
    }
    if (profiler->chunks[chunk] == NULL) {
        profiler->chunks[chunk] =
            (sp_region_t *)calloc(SP_CHUNK_SIZE, sizeof(sp_region_t));
    }
    if (profiler->chunks[chunk] == NULL) {
        pthread_mutex_unlock(&profiler->lock);
        fprintf(stderr, "scope_profiler: out of memory registering '%s'\n", name);
        set_error(profiler, SP_ERR_NO_MEMORY);
        return SP_INVALID_REGION;
    }

    region = region_at(profiler, id);
    memset(region, 0, sizeof(*region));
    region->name = strdup(name);
    region->source_line = -1;
    region->user_enabled = -1;
    region->keep_every = 1;
    if (tag != NULL) {
        region->tag = strdup(tag);
    }
    if (region->name == NULL || (tag != NULL && region->tag == NULL)) {
        free(region->name);
        free(region->tag);
        region->name = NULL;
        region->tag = NULL;
        pthread_mutex_unlock(&profiler->lock);
        fprintf(stderr, "scope_profiler: out of memory registering '%s'\n", name);
        set_error(profiler, SP_ERR_NO_MEMORY);
        return SP_INVALID_REGION;
    }
    if (source_file != NULL) {
        region->source_file = strdup(source_file);
        region->source_line = region->source_file != NULL ? source_line : -1;
    }
    update_enabled(profiler, region);
    /* Publish: a thread that sees the new count sees the whole region. */
    SP_RELEASE(profiler->n_regions, id + 1);
    pthread_mutex_unlock(&profiler->lock);

    set_error(profiler, SP_OK);
    return id;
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

/* Double a record's timestamp buffers. Returns 0 on success. */
static int grow(sp_record_t *region)
{
    int64_t capacity = region->capacity > 0 ? region->capacity * 2 : SP_INITIAL_CAPACITY;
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

static void push_open(sp_lane *lane, int entry)
{
    if (lane->open_depth < SP_MAX_OPEN) {
        lane->open_stack[lane->open_depth] = entry;
    }
    lane->open_depth += 1;
}

static void pop_open(sp_lane *lane)
{
    if (lane->open_depth > 0) {
        lane->open_depth -= 1;
    }
}

/* The calling thread's lane and its record of `region`, for a call on
 * `profiler`. Returns NULL (and leaves *lane_out alone) when the call cannot
 * be recorded: an inactive profiler, an unknown region, or no lane. */
static sp_record_t *lane_record(sp_profiler *profiler, int region, sp_lane **lane_out)
{
    sp_lane *lane;

    if (profiler == NULL || !profiler->active || region < 0 || region >= region_count(profiler)) {
        return NULL;
    }
    lane = current_lane(profiler);
    if (lane == NULL) {
        return NULL;
    }
    if (region >= lane->n_records && reserve_records(lane, region) != 0) {
        lane->last_error = SP_ERR_NO_MEMORY;
        return NULL;
    }
    *lane_out = lane;
    return &lane->records[region];
}

/* Push a timed entry onto `r`'s stack (which has room) and start its clock
 * last, so the bookkeeping is not part of the call. Returns its serial. */
static int64_t begin_timed(
    sp_profiler *profiler,
    sp_lane *lane,
    const sp_region_t *def,
    sp_record_t *r,
    int region)
{
    int64_t slot = -1;
    int64_t keep_every = SP_LOAD(((sp_region_t *)def)->keep_every);
    int d = r->depth;

    if (keep_every == 1 || (keep_every > 1 && r->keep_phase == 0)) {
        if (r->ptr < r->capacity || grow(r) == 0) {
            slot = r->ptr;
            r->ptr += 1;
        } else {
            fprintf(stderr, "scope_profiler: out of memory recording '%s'; "
                            "this call is counted but keeps no event\n",
                    def->name);
            lane->last_error = SP_ERR_NO_MEMORY;
        }
    }
    if (keep_every > 1) {
        r->keep_phase += 1;
        if (r->keep_phase >= keep_every) {
            r->keep_phase = 0;
        }
    } else {
        r->keep_phase = 0;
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
    push_open(lane, region);
    r->open_starts[d] = sp_ticks(profiler);
    return r->num_calls;
}

SP_IMPL_API void sp_profiler_begin(sp_profiler *profiler, int region)
{
    sp_lane *lane;
    sp_record_t *r = lane_record(profiler, region, &lane);
    sp_region_t *def;

    if (r == NULL) {
        return;
    }
    def = region_at(profiler, region);

    if (r->depth >= SP_MAX_DEPTH) {
        if (r->overflow == 0) {
            fprintf(stderr,
                    "scope_profiler: region '%s' nested deeper than %d; "
                    "the deeper calls are not timed\n",
                    def->name, SP_MAX_DEPTH);
        }
        r->overflow += 1;
        return;
    }
    if (!SP_LOAD(def->enabled) || lane->paused) {
        r->skip_bits |= (uint64_t)1 << r->depth;
        r->depth += 1;
        push_open(lane, -(region + 1));
        return;
    }
    begin_timed(profiler, lane, def, r, region);
    lane->last_error = SP_OK;
}

SP_IMPL_API int sp_profiler_work(sp_profiler *profiler, double amount)
{
    sp_lane *lane;
    sp_record_t *r;
    int entry;
    int64_t slot;

    if (profiler == NULL || !profiler->active) {
        return SP_ERR_INACTIVE;
    }
    lane = current_lane(profiler);
    if (lane == NULL) {
        return SP_ERR_NO_MEMORY;
    }
    if (lane->open_depth <= 0 || lane->open_depth > SP_MAX_OPEN) {
        lane->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    entry = lane->open_stack[lane->open_depth - 1];
    if (entry < 0) {
        /* The innermost call is skipped (disabled or paused): nothing to
         * attach the work to, and nothing wrong either. */
        lane->last_error = SP_OK;
        return SP_OK;
    }
    r = &lane->records[entry];
    if (r->depth <= 0) {
        lane->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    slot = r->open_slots[r->depth - 1];
    if (slot < 0) {
        /* Timed, but sampling keeps no event for this call. */
        lane->last_error = SP_OK;
        return SP_OK;
    }
    if (r->work == NULL) {
        int64_t i;

        r->work = (double *)malloc((size_t)r->capacity * sizeof(double));
        if (r->work == NULL) {
            lane->last_error = SP_ERR_NO_MEMORY;
            return SP_ERR_NO_MEMORY;
        }
        for (i = 0; i < r->capacity; ++i) {
            r->work[i] = NAN;
        }
    }
    r->work[slot] = amount;
    lane->last_error = SP_OK;
    return SP_OK;
}

/* End `region`'s innermost entry, which is timed, recording it into the
 * statistics and, if it kept a slot, the timeline. Does not touch the
 * cross-region open_stack; callers pop that themselves. */
static void end_timed(sp_profiler *profiler, sp_lane *lane, sp_record_t *region)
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
    lane->last_error = SP_OK;
}

/* Close `r`'s innermost entry, whichever kind it is. */
static void end_entry(sp_profiler *profiler, sp_lane *lane, sp_record_t *r)
{
    if ((r->skip_bits >> (r->depth - 1)) & 1u) {
        r->depth -= 1;
        r->skip_bits &= ~((uint64_t)1 << r->depth);
        return;
    }
    end_timed(profiler, lane, r);
}

SP_IMPL_API void sp_profiler_end(sp_profiler *profiler, int region)
{
    sp_lane *lane;
    sp_record_t *r = lane_record(profiler, region, &lane);

    if (r == NULL) {
        return;
    }
    if (r->overflow > 0) {
        r->overflow -= 1;
        return;
    }
    if (r->depth <= 0) {
        fprintf(stderr, "scope_profiler: sp_end('%s') without a matching sp_begin\n",
                region_at(profiler, region)->name);
        lane->last_error = SP_ERR_UNMATCHED_END;
        return;
    }
    pop_open(lane);
    end_entry(profiler, lane, r);
}

SP_IMPL_API int sp_profiler_end_last(sp_profiler *profiler)
{
    sp_lane *lane;
    int entry;
    int region;
    sp_record_t *r;

    if (profiler == NULL || !profiler->active) {
        return SP_ERR_UNMATCHED_END;
    }
    lane = current_lane(profiler);
    if (lane == NULL) {
        return SP_ERR_UNMATCHED_END;
    }
    if (lane->open_depth <= 0) {
        lane->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    lane->open_depth -= 1;
    if (lane->open_depth >= SP_MAX_OPEN) {
        /* This entry's region id was never recorded (stack overflowed while
         * it was pushed); nothing safe to end. */
        lane->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    entry = lane->open_stack[lane->open_depth];
    region = entry >= 0 ? entry : -entry - 1;
    if (region >= lane->n_records || lane->records[region].depth <= 0) {
        lane->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }
    r = &lane->records[region];
    end_entry(profiler, lane, r);
    lane->last_error = SP_OK;
    return SP_OK;
}

SP_IMPL_API sp_scope sp_profiler_scope_begin(sp_profiler *profiler, int region)
{
    sp_scope scope;
    sp_lane *lane = NULL;
    sp_record_t *r;
    sp_region_t *def;

    scope.profiler = profiler;
    scope.region = region;
    scope.slot = -1;
    scope.lane = NULL;

    r = lane_record(profiler, region, &lane);
    if (r == NULL) {
        return scope;
    }
    def = region_at(profiler, region);
    /* A disabled or paused scope pushes nothing: its token is inert, and its
     * destructor ends nothing. */
    if (!SP_LOAD(def->enabled) || lane->paused) {
        return scope;
    }
    if (r->depth >= SP_MAX_DEPTH) {
        fprintf(stderr,
                "scope_profiler: region '%s' nested deeper than %d; "
                "this call is not timed\n",
                def->name, SP_MAX_DEPTH);
        return scope;
    }
    scope.lane = lane;
    scope.slot = begin_timed(profiler, lane, def, r, region);
    lane->last_error = SP_OK;
    return scope;
}

SP_IMPL_API int sp_scope_end(sp_scope *scope)
{
    sp_profiler *profiler;
    sp_lane *lane;
    sp_record_t *r;
    int top;

    if (scope == NULL || scope->slot < 0) {
        return SP_ERR_UNMATCHED_END;
    }
    profiler = scope->profiler;
    if (profiler == NULL || !profiler->active ||
        scope->region < 0 || scope->region >= region_count(profiler)) {
        scope->slot = -1;
        return SP_ERR_UNMATCHED_END;
    }
    lane = current_lane(profiler);
    if (lane == NULL || lane != (sp_lane *)scope->lane) {
        /* A token belongs to the thread that opened it; ending it from
         * another would close that thread's call with this one's clock. */
        if (lane != NULL) {
            lane->last_error = SP_ERR_UNMATCHED_END;
        }
        return SP_ERR_UNMATCHED_END;
    }
    r = &lane->records[scope->region];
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
        lane->last_error = SP_ERR_UNMATCHED_END;
        return SP_ERR_UNMATCHED_END;
    }

    pop_open(lane);
    end_timed(profiler, lane, r);
    scope->slot = -1;
    return SP_OK;
}

SP_IMPL_API int sp_profiler_reset(sp_profiler *profiler)
{
    int l;
    int i;

    if (profiler == NULL) {
        return SP_ERR_INACTIVE;
    }
    for (l = 0; l < profiler->n_lanes; ++l) {
        sp_lane *lane = profiler->lanes[l];

        for (i = 0; i < lane->n_records; ++i) {
            if (lane->records[i].depth != 0) {
                set_error(profiler, SP_ERR_OPEN_SCOPES);
                return SP_ERR_OPEN_SCOPES;
            }
        }
    }
    for (l = 0; l < profiler->n_lanes; ++l) {
        sp_lane *lane = profiler->lanes[l];

        for (i = 0; i < lane->n_records; ++i) {
            sp_record_t *r = &lane->records[i];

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
        lane->open_depth = 0;
    }
    set_error(profiler, SP_OK);
    return SP_OK;
}

SP_IMPL_API int sp_profiler_get_region_stats(
    const sp_profiler *profiler,
    int region,
    sp_region_stats *stats)
{
    sp_profiler *mutable_profiler = (sp_profiler *)profiler;
    int64_t total = 0;
    int64_t minimum = 0;
    int64_t maximum = 0;
    int64_t completed = 0;
    int lanes;
    int l;

    if (profiler == NULL || stats == NULL || region < 0 || region >= region_count(profiler)) {
        return SP_ERR_INACTIVE;
    }
    /* The rate is a cache of the clock, not observable state. */
    pthread_mutex_lock(&mutable_profiler->lock);
    calibrate(mutable_profiler);
    pthread_mutex_unlock(&mutable_profiler->lock);
    stats->calls = 0;
    lanes = lane_count(profiler);
    /* Summed over threads. Exact once they are done; while they run, each
     * thread's part is as of some recent moment. */
    for (l = 0; l < lanes; ++l) {
        const sp_lane *lane = profiler->lanes[l];
        const sp_record_t *r;

        if (region >= lane->n_records) {
            continue;
        }
        r = &lane->records[region];
        stats->calls += r->num_calls;
        if (r->stat_calls == 0) {
            continue;
        }
        if (completed == 0 || r->minimum < minimum) {
            minimum = r->minimum;
        }
        if (completed == 0 || r->maximum > maximum) {
            maximum = r->maximum;
        }
        completed += r->stat_calls;
        total += r->total;
    }
    stats->total_ns = span_ns(profiler, total);
    stats->min_ns = span_ns(profiler, minimum);
    stats->max_ns = span_ns(profiler, maximum);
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

static void region_stats_ns(const sp_profiler *profiler, const sp_record_t *r, sp_stats_ns *out)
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
        set_error(profiler, SP_ERR_UNSUPPORTED);
        return SP_ERR_UNSUPPORTED;
    }
    if (format != SP_OUTPUT_HDF5 && format != SP_OUTPUT_TRACE) {
        set_error(profiler, SP_ERR_UNSUPPORTED);
        return SP_ERR_UNSUPPORTED;
    }
    if (format != profiler->format) {
        /* The suffix is part of the cached path, so it has to be rebuilt. */
        free(profiler->cached_path);
        profiler->cached_path = NULL;
        profiler->format = format;
    }
    set_error(profiler, SP_OK);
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

/* How many of a record's kept slots have both a start and an end time:
 * everything, unless a call that kept a slot is still open, in which case its
 * slot (and any nested ones after it) has no end time yet and is excluded. */
static int64_t written_count(const sp_record_t *region)
{
    int i;

    for (i = 0; i < region->depth; ++i) {
        if (!((region->skip_bits >> i) & 1u) && region->open_slots[i] >= 0) {
            return region->open_slots[i];
        }
    }
    return region->ptr;
}

/* Fold one thread's statistics of a region into `total`. */
static void merge_stats(sp_stats_ns *total, const sp_stats_ns *part)
{
    int64_t calls;
    double delta;

    if (part->calls == 0) {
        return;
    }
    if (total->calls == 0) {
        *total = *part;
        return;
    }
    calls = total->calls + part->calls;
    delta = part->mean - total->mean;
    total->m2 += part->m2 + delta * delta * (double)total->calls * (double)part->calls / (double)calls;
    total->mean += delta * (double)part->calls / (double)calls;
    total->total += part->total;
    if (part->minimum < total->minimum) {
        total->minimum = part->minimum;
    }
    if (part->maximum > total->maximum) {
        total->maximum = part->maximum;
    }
    /* First and last are the calls that started first and ended last. */
    if (part->start_minimum < total->start_minimum) {
        total->start_minimum = part->start_minimum;
        total->first = part->first;
    }
    if (part->end_maximum > total->end_maximum) {
        total->end_maximum = part->end_maximum;
        total->last = part->last;
    }
    total->calls = calls;
}

/* One region as the writers see it: every thread's kept events merged in
 * start order, in nanoseconds, and the statistics of all their calls. */
typedef struct {
    const sp_region_t *def;
    int64_t count;     /* events */
    int64_t *starts;
    int64_t *ends;
    double *work;      /* NULL when no call reported any */
    int32_t *threads;  /* thread table index of each event */
    sp_stats_ns stats; /* every completed call, kept or not */
} sp_export;

static void export_free(sp_export *region)
{
    free(region->starts);
    free(region->ends);
    free(region->work);
    free(region->threads);
    memset(region, 0, sizeof(*region));
}

/* Whether the writers include region `id`: some thread has events of it, or
 * completed calls whose events sampling dropped. */
static int region_has_output(const sp_profiler *profiler, int id)
{
    int l;

    for (l = 0; l < profiler->n_lanes; ++l) {
        const sp_lane *lane = profiler->lanes[l];

        if (id < lane->n_records &&
            (written_count(&lane->records[id]) > 0 || lane->records[id].stat_calls > 0)) {
            return 1;
        }
    }
    return 0;
}

/* Build region `id`'s export. Call after calibrate(). 0 on success, else out
 * of memory (and `out` is left empty). */
static int export_region(const sp_profiler *profiler, int id, sp_export *out)
{
    int n_lanes = profiler->n_lanes;
    int64_t *next = NULL;
    int64_t *count = NULL;
    int has_work = 0;
    int64_t total = 0;
    int64_t e;
    int l;

    memset(out, 0, sizeof(*out));
    out->def = region_at(profiler, id);
    next = (int64_t *)calloc((size_t)(n_lanes > 0 ? n_lanes : 1), sizeof(int64_t));
    count = (int64_t *)calloc((size_t)(n_lanes > 0 ? n_lanes : 1), sizeof(int64_t));
    if (next == NULL || count == NULL) {
        free(next);
        free(count);
        return 1;
    }
    for (l = 0; l < n_lanes; ++l) {
        const sp_lane *lane = profiler->lanes[l];
        sp_stats_ns part;

        if (id >= lane->n_records) {
            continue;
        }
        count[l] = written_count(&lane->records[id]);
        total += count[l];
        has_work |= count[l] > 0 && lane->records[id].work != NULL;
        region_stats_ns(profiler, &lane->records[id], &part);
        merge_stats(&out->stats, &part);
    }

    out->count = total;
    out->starts = (int64_t *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int64_t));
    out->ends = (int64_t *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int64_t));
    out->threads = (int32_t *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int32_t));
    if (has_work) {
        out->work = (double *)malloc((size_t)(total > 0 ? total : 1) * sizeof(double));
    }
    if (out->starts == NULL || out->ends == NULL || out->threads == NULL ||
        (has_work && out->work == NULL)) {
        free(next);
        free(count);
        export_free(out);
        return 1;
    }

    /* Each thread's events are already in start order; merge them. Picking
     * the earliest head is linear in the number of threads, which is small
     * next to the number of events. */
    for (e = 0; e < total; ++e) {
        int best = -1;
        int64_t best_start = 0;
        const sp_record_t *r;
        int64_t slot;

        for (l = 0; l < n_lanes; ++l) {
            int64_t start;

            if (next[l] >= count[l]) {
                continue;
            }
            start = profiler->lanes[l]->records[id].start_times[next[l]];
            if (best < 0 || start < best_start) {
                best = l;
                best_start = start;
            }
        }
        r = &profiler->lanes[best]->records[id];
        slot = next[best]++;
        out->starts[e] = time_ns(profiler, r->start_times[slot]);
        out->ends[e] = time_ns(profiler, r->end_times[slot]);
        out->threads[e] = (int32_t)best;
        if (has_work) {
            out->work[e] = r->work != NULL ? r->work[slot] : NAN;
        }
    }
    free(next);
    free(count);
    return 0;
}

/* Write a length-prefixed string; 0 on success. */
/* ---------------------------------------------------------------------- */
/* Parts: one rank's profile, as the HDF5 writer and the MPI gather see it. */
/* ---------------------------------------------------------------------- */

/* One region of one rank. The pointers belong to whoever built the part: a
 * profiler's exports (sp_profiler_part()) or a received buffer
 * (sp_part_from_buffer()). */
typedef struct {
    const char *name;
    const char *source_file; /* NULL where unknown */
    const char *tag;         /* NULL for none */
    int64_t source_line;     /* -1 where unknown */
    sp_stats_ns stats;       /* every completed call, kept or not */
    int64_t count;           /* events */
    const int64_t *starts;
    const int64_t *ends;
    const int32_t *threads;  /* row of this rank's thread table */
    const double *work;      /* NULL when no call reported any */
} sp_part_region;

/* One thread of one rank: a row of the thread table. Times in ns, on the
 * shared clock (not yet relative to the run's start). */
typedef struct {
    const char *name;
    int64_t ident;
    int64_t native_id;
    int64_t start_ns;
    int64_t end_ns; /* -1 while alive */
    int64_t cpu_ns; /* -1 if unknown */
} sp_part_thread;

typedef struct {
    int rank;
    double overhead_ns;
    int n_regions;
    sp_part_region *regions;
    int n_threads;
    sp_part_thread *threads;
    /* Storage the part owns: the exports it was built from, or nothing. */
    sp_export *exports;
    char *thread_names;
} sp_part;

static void part_free(sp_part *part)
{
    int i;

    if (part->exports != NULL) {
        for (i = 0; i < part->n_regions; ++i) {
            export_free(&part->exports[i]);
        }
    }
    free(part->exports);
    free(part->regions);
    free(part->threads);
    free(part->thread_names);
    memset(part, 0, sizeof(*part));
}

/* Build a profiler's part: its regions with output, merged across threads,
 * and its thread table. Call with the clock calibrated (write_output() and
 * sp_profiler_finalize_to_buffer() do). 0 on success, else out of memory. */
static int sp_profiler_part(sp_profiler *profiler, sp_part *part)
{
    int i;
    int l;

    memset(part, 0, sizeof(*part));
    part->rank = profiler->rank_id;
    part->overhead_ns = sp_call_overhead_ns();
    if (profiler->n_regions > 0) {
        part->exports = (sp_export *)calloc((size_t)profiler->n_regions, sizeof(sp_export));
        part->regions =
            (sp_part_region *)calloc((size_t)profiler->n_regions, sizeof(sp_part_region));
        if (part->exports == NULL || part->regions == NULL) {
            part_free(part);
            return 1;
        }
    }
    for (i = 0; i < profiler->n_regions; ++i) {
        sp_export *out;
        sp_part_region *region;

        if (!region_has_output(profiler, i)) {
            continue;
        }
        out = &part->exports[part->n_regions];
        if (export_region(profiler, i, out) != 0) {
            part_free(part);
            return 1;
        }
        region = &part->regions[part->n_regions];
        region->name = out->def->name;
        region->source_file = out->def->source_file;
        region->tag = out->def->tag;
        region->source_line = out->def->source_file != NULL ? out->def->source_line : -1;
        region->stats = out->stats;
        region->count = out->count;
        region->starts = out->starts;
        region->ends = out->ends;
        region->threads = out->threads;
        region->work = out->work;
        part->n_regions += 1;
    }

    pthread_mutex_lock(&profiler->lock);
    part->n_threads = profiler->n_lanes;
    part->threads = (sp_part_thread *)calloc(
        (size_t)(profiler->n_lanes > 0 ? profiler->n_lanes : 1), sizeof(sp_part_thread));
    part->thread_names = (char *)calloc(
        (size_t)(profiler->n_lanes > 0 ? profiler->n_lanes : 1), SP_THREAD_NAME);
    if (part->threads == NULL || part->thread_names == NULL) {
        pthread_mutex_unlock(&profiler->lock);
        part_free(part);
        return 1;
    }
    for (l = 0; l < profiler->n_lanes; ++l) {
        const sp_lane *lane = profiler->lanes[l];
        char *name = part->thread_names + (size_t)l * SP_THREAD_NAME;

        memcpy(name, lane->name, SP_THREAD_NAME);
        name[SP_THREAD_NAME - 1] = '\0';
        part->threads[l].name = name;
        part->threads[l].ident = (int64_t)(uintptr_t)lane->thread;
        part->threads[l].native_id = lane->native_id;
        part->threads[l].start_ns = lane->start_ns;
        part->threads[l].end_ns = SP_LOAD(((sp_lane *)lane)->end_ns);
        part->threads[l].cpu_ns = lane_cpu_ns(lane);
    }
    pthread_mutex_unlock(&profiler->lock);
    return 0;
}

/* The buffer layout of a part, for sending it to another rank of the same
 * program: native byte order and sizes, every field 8-byte aligned.
 *
 *     char[8]   "SPPART1\0"
 *     int64     rank, number of threads, number of regions
 *     float64   overhead_ns
 *     per thread:  string name; int64 ident, native_id, start_ns, end_ns, cpu_ns
 *     per region:  string name, source_file, tag; int64 source_line;
 *                  sp_stats_ns; int64 count, has_work;
 *                  int64[count] starts, ends; int32[count] threads (padded);
 *                  float64[count] work (only if has_work)
 *
 * A string is an int64 length (-1 for NULL) and its bytes, padded to 8. */
#define SP_PART_MAGIC "SPPART1"

typedef struct {
    unsigned char *data;
    size_t size;
    size_t capacity;
    int failed;
} sp_buffer;

static void buffer_put(sp_buffer *buffer, const void *bytes, size_t length)
{
    size_t padded = (length + 7u) & ~(size_t)7u;

    if (buffer->failed) {
        return;
    }
    if (buffer->size + padded > buffer->capacity) {
        size_t capacity = buffer->capacity > 0 ? buffer->capacity : 4096;
        unsigned char *bigger;

        while (capacity < buffer->size + padded) {
            capacity *= 2;
        }
        bigger = (unsigned char *)realloc(buffer->data, capacity);
        if (bigger == NULL) {
            buffer->failed = 1;
            return;
        }
        buffer->data = bigger;
        buffer->capacity = capacity;
    }
    if (length > 0) {
        memcpy(buffer->data + buffer->size, bytes, length);
    }
    memset(buffer->data + buffer->size + length, 0, padded - length);
    buffer->size += padded;
}

static void buffer_int(sp_buffer *buffer, int64_t value)
{
    buffer_put(buffer, &value, sizeof(value));
}

static void buffer_string(sp_buffer *buffer, const char *text)
{
    buffer_int(buffer, text != NULL ? (int64_t)strlen(text) : -1);
    if (text != NULL) {
        buffer_put(buffer, text, strlen(text));
    }
}

static int part_to_buffer(const sp_part *part, void **out, size_t *size)
{
    sp_buffer buffer = {NULL, 0, 0, 0};
    double overhead = part->overhead_ns;
    int i;

    buffer_put(&buffer, SP_PART_MAGIC, 8);
    buffer_int(&buffer, part->rank);
    buffer_int(&buffer, part->n_threads);
    buffer_int(&buffer, part->n_regions);
    buffer_put(&buffer, &overhead, sizeof(overhead));
    for (i = 0; i < part->n_threads; ++i) {
        const sp_part_thread *thread = &part->threads[i];

        buffer_string(&buffer, thread->name);
        buffer_int(&buffer, thread->ident);
        buffer_int(&buffer, thread->native_id);
        buffer_int(&buffer, thread->start_ns);
        buffer_int(&buffer, thread->end_ns);
        buffer_int(&buffer, thread->cpu_ns);
    }
    for (i = 0; i < part->n_regions; ++i) {
        const sp_part_region *region = &part->regions[i];
        size_t count = (size_t)region->count;

        buffer_string(&buffer, region->name);
        buffer_string(&buffer, region->source_file);
        buffer_string(&buffer, region->tag);
        buffer_int(&buffer, region->source_line);
        buffer_put(&buffer, &region->stats, sizeof(region->stats));
        buffer_int(&buffer, region->count);
        buffer_int(&buffer, region->work != NULL);
        buffer_put(&buffer, region->starts, count * sizeof(int64_t));
        buffer_put(&buffer, region->ends, count * sizeof(int64_t));
        buffer_put(&buffer, region->threads, count * sizeof(int32_t));
        if (region->work != NULL) {
            buffer_put(&buffer, region->work, count * sizeof(double));
        }
    }
    if (buffer.failed) {
        free(buffer.data);
        return 1;
    }
    *out = buffer.data;
    *size = buffer.size;
    return 0;
}

/* Reading a part back is only needed by the merged HDF5 writer. */
#ifdef SP_USE_HDF5
typedef struct {
    const unsigned char *data;
    size_t size;
    size_t at;
    int failed;
} sp_reader;

static const void *reader_take(sp_reader *reader, size_t length)
{
    size_t padded = (length + 7u) & ~(size_t)7u;
    const void *here;

    if (reader->failed || padded < length || reader->size - reader->at < padded) {
        reader->failed = 1;
        return NULL;
    }
    here = reader->data + reader->at;
    reader->at += padded;
    return here;
}

static int64_t reader_int(sp_reader *reader)
{
    int64_t value = 0;
    const void *here = reader_take(reader, sizeof(value));

    if (here != NULL) {
        memcpy(&value, here, sizeof(value));
    }
    return value;
}

/* A string of the buffer. Its bytes are followed by padding, not a NUL, so
 * it is copied, NUL-terminated, into `strings` at `*offset`. Returns 1 for a
 * string, 0 for NULL, -1 for a malformed buffer. */
static int reader_string(sp_reader *reader, sp_buffer *strings, size_t *offset)
{
    int64_t length = reader_int(reader);
    const char *bytes;

    if (reader->failed) {
        return -1;
    }
    if (length < 0) {
        return 0;
    }
    bytes = (const char *)reader_take(reader, (size_t)length);
    if (bytes == NULL) {
        return -1;
    }
    *offset = strings->size;
    buffer_put(strings, bytes, (size_t)length);
    buffer_put(strings, "", 1);
    return strings->failed ? -1 : 1;
}

/* Read a part back from a buffer made by part_to_buffer(). The arrays point
 * into `data`, which must outlive the part and be 8-byte aligned (malloc'd
 * memory is); the strings are copied. 0 on success. */
static int part_from_buffer(const void *data, size_t size, sp_part *part)
{
    sp_reader reader;
    sp_buffer strings = {NULL, 0, 0, 0};
    size_t *thread_names = NULL;
    size_t (*region_strings)[3] = NULL;
    const char *magic;
    int64_t n_threads;
    int64_t n_regions;
    const void *overhead;
    int64_t i;
    int k;

    memset(part, 0, sizeof(*part));
    reader.data = (const unsigned char *)data;
    reader.size = size;
    reader.at = 0;
    reader.failed = ((uintptr_t)data % 8) != 0;
    magic = (const char *)reader_take(&reader, 8);
    if (magic == NULL || memcmp(magic, SP_PART_MAGIC, 8) != 0) {
        return 1;
    }
    part->rank = (int)reader_int(&reader);
    n_threads = reader_int(&reader);
    n_regions = reader_int(&reader);
    overhead = reader_take(&reader, sizeof(double));
    if (reader.failed || n_threads < 0 || n_regions < 0 || n_threads > (int64_t)size ||
        n_regions > (int64_t)size) {
        return 1;
    }
    memcpy(&part->overhead_ns, overhead, sizeof(double));
    part->n_threads = (int)n_threads;
    part->n_regions = (int)n_regions;
    part->threads = (sp_part_thread *)calloc((size_t)(n_threads > 0 ? n_threads : 1), sizeof(sp_part_thread));
    part->regions = (sp_part_region *)calloc((size_t)(n_regions > 0 ? n_regions : 1), sizeof(sp_part_region));
    thread_names = (size_t *)calloc((size_t)(n_threads > 0 ? n_threads : 1), sizeof(size_t));
    region_strings = (size_t (*)[3])calloc((size_t)(n_regions > 0 ? n_regions : 1), sizeof(*region_strings));
    if (part->threads == NULL || part->regions == NULL || thread_names == NULL ||
        region_strings == NULL) {
        reader.failed = 1;
        goto done;
    }
    for (i = 0; i < n_threads && !reader.failed; ++i) {
        sp_part_thread *thread = &part->threads[i];

        if (reader_string(&reader, &strings, &thread_names[i]) != 1) {
            reader.failed = 1;
        }
        thread->ident = reader_int(&reader);
        thread->native_id = reader_int(&reader);
        thread->start_ns = reader_int(&reader);
        thread->end_ns = reader_int(&reader);
        thread->cpu_ns = reader_int(&reader);
    }
    for (i = 0; i < n_regions && !reader.failed; ++i) {
        sp_part_region *region = &part->regions[i];
        const void *stats;
        int64_t count;
        int64_t has_work;

        for (k = 0; k < 3; ++k) {
            int found = reader_string(&reader, &strings, &region_strings[i][k]);

            if (found < 0 || (k == 0 && found == 0)) {
                reader.failed = 1; /* malformed, or a region without a name */
            } else if (found == 0) {
                region_strings[i][k] = (size_t)-1;
            }
        }
        region->source_line = reader_int(&reader);
        stats = reader_take(&reader, sizeof(sp_stats_ns));
        count = reader_int(&reader);
        has_work = reader_int(&reader);
        if (stats == NULL || count < 0 || count > (int64_t)size) {
            reader.failed = 1;
            break;
        }
        memcpy(&region->stats, stats, sizeof(sp_stats_ns));
        region->count = count;
        region->starts = (const int64_t *)reader_take(&reader, (size_t)count * sizeof(int64_t));
        region->ends = (const int64_t *)reader_take(&reader, (size_t)count * sizeof(int64_t));
        region->threads = (const int32_t *)reader_take(&reader, (size_t)count * sizeof(int32_t));
        if (has_work) {
            region->work = (const double *)reader_take(&reader, (size_t)count * sizeof(double));
        }
    }
    if (strings.failed) {
        reader.failed = 1;
    }
    if (!reader.failed) {
        /* `strings` is final: turn the offsets into pointers. */
        part->thread_names = (char *)strings.data;
        strings.data = NULL;
        for (i = 0; i < n_threads; ++i) {
            part->threads[i].name = part->thread_names + thread_names[i];
        }
        for (i = 0; i < n_regions; ++i) {
            part->regions[i].name = part->thread_names + region_strings[i][0];
            part->regions[i].source_file =
                region_strings[i][1] == (size_t)-1 ? NULL : part->thread_names + region_strings[i][1];
            part->regions[i].tag =
                region_strings[i][2] == (size_t)-1 ? NULL : part->thread_names + region_strings[i][2];
        }
    }
done:
    free(strings.data);
    free(thread_names);
    free(region_strings);
    if (reader.failed) {
        part_free(part);
        return 1;
    }
    return 0;
}

#endif /* SP_USE_HDF5 */

SP_IMPL_API const char *sp_profiler_output_prefix(const sp_profiler *profiler)
{
    return profiler != NULL ? profiler->output_prefix : NULL;
}

static int write_text(FILE *out, const char *text)
{
    int32_t length = (int32_t)strlen(text);

    return fwrite(&length, sizeof(length), 1, out) != 1 ||
           fwrite(text, 1, (size_t)length, out) != (size_t)length;
}

/* The thread table, as format version 5 stores it; 0 on success. */
static int write_thread_table(sp_profiler *profiler, FILE *out)
{
    int32_t n_threads = (int32_t)profiler->n_lanes;
    int failed = 0;
    int l;

    failed |= fwrite(&n_threads, sizeof(n_threads), 1, out) != 1;
    pthread_mutex_lock(&profiler->lock);
    for (l = 0; l < profiler->n_lanes && !failed; ++l) {
        const sp_lane *lane = profiler->lanes[l];
        int64_t fields[5];

        fields[0] = (int64_t)(uintptr_t)lane->thread;
        fields[1] = lane->native_id;
        fields[2] = lane->start_ns;
        fields[3] = SP_LOAD(((sp_lane *)lane)->end_ns);
        fields[4] = lane_cpu_ns(lane);
        failed |= write_text(out, lane->name);
        failed |= fwrite(fields, sizeof(int64_t), 5, out) != 5;
    }
    pthread_mutex_unlock(&profiler->lock);
    return failed;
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
        if (region_has_output(profiler, i)) {
            written_regions += 1;
        }
    }

    path = output_path(profiler);
    if (path == NULL) {
        fprintf(stderr, "scope_profiler: out of memory writing the trace\n");
        set_error(profiler, SP_ERR_NO_MEMORY);
        return 1;
    }

    out = fopen(path, "wb");
    if (out == NULL) {
        fprintf(stderr, "scope_profiler: cannot write %s\n", path);
        set_error(profiler, SP_ERR_IO);
        return 1;
    }

    failed |= fwrite(SP_MAGIC, sizeof(SP_MAGIC), 1, out) != 1;
    failed |= fwrite(&version, sizeof(version), 1, out) != 1;
    failed |= fwrite(&rank, sizeof(rank), 1, out) != 1;
    failed |= fwrite(&written_regions, sizeof(written_regions), 1, out) != 1;
    failed |= fwrite(&overhead, sizeof(overhead), 1, out) != 1;
    failed |= write_thread_table(profiler, out);

    for (i = 0; i < profiler->n_regions && !failed; ++i) {
        const sp_region_t *region;
        sp_export merged;
        int64_t fields[8];
        double moments[2];
        int32_t source_line;
        int32_t has_work;
        size_t count;

        if (!region_has_output(profiler, i)) {
            continue;
        }
        if (export_region(profiler, i, &merged) != 0) {
            fprintf(stderr, "scope_profiler: out of memory writing %s\n", path);
            set_error(profiler, SP_ERR_NO_MEMORY);
            failed = 1;
            break;
        }
        region = merged.def;
        count = (size_t)merged.count;
        source_line = region->source_file != NULL ? region->source_line : -1;

        failed |= write_text(out, region->name);
        failed |= write_text(out, region->source_file != NULL ? region->source_file : "");
        failed |= fwrite(&source_line, sizeof(source_line), 1, out) != 1;
        failed |= write_text(out, region->tag != NULL ? region->tag : "");
        fields[0] = merged.stats.calls;
        fields[1] = merged.stats.total;
        fields[2] = merged.stats.minimum;
        fields[3] = merged.stats.maximum;
        fields[4] = merged.stats.first;
        fields[5] = merged.stats.last;
        fields[6] = merged.stats.start_minimum;
        fields[7] = merged.stats.end_maximum;
        moments[0] = merged.stats.mean;
        moments[1] = merged.stats.m2;
        failed |= fwrite(fields, sizeof(int64_t), 8, out) != 8;
        failed |= fwrite(moments, sizeof(double), 2, out) != 2;
        failed |= fwrite(&merged.count, sizeof(merged.count), 1, out) != 1;
        failed |= fwrite(merged.starts, sizeof(int64_t), count, out) != count;
        failed |= fwrite(merged.ends, sizeof(int64_t), count, out) != count;
        has_work = merged.work != NULL ? 1 : 0;
        failed |= fwrite(&has_work, sizeof(has_work), 1, out) != 1;
        failed |= has_work && fwrite(merged.work, sizeof(double), count, out) != count;
        failed |= fwrite(merged.threads, sizeof(int32_t), count, out) != count;
        export_free(&merged);
    }

    if (fclose(out) != 0) {
        failed = 1;
    }
    if (failed) {
        fprintf(stderr, "scope_profiler: failed to write %s\n", path);
        if (sp_profiler_last_error(profiler) != SP_ERR_NO_MEMORY) {
            set_error(profiler, SP_ERR_IO);
        }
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
    pthread_mutex_lock(&profiler->lock);
    calibrate(profiler);
    profiler->rate_frozen = 1;
    pthread_mutex_unlock(&profiler->lock);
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

static void sample_record(void *context)
{
    sp_profiler *profiler = g_sampled;
    pthread_t self;
    sp_lane *lane = NULL;
    size_t slot;
    int depth;
    int lanes;
    int l;
    uint64_t ip;

    SP_FETCH_ADD(g_tick_count, 1);
    if (profiler == NULL || g_samples == NULL) {
        return;
    }
    /* The timer interrupts whichever thread is running; attribute the
     * sample to that thread's innermost call. A scan of the lanes, not the
     * thread-local cache: reading thread-local storage is not
     * async-signal-safe in a shared library. */
    self = pthread_self();
    lanes = lane_count(profiler);
    for (l = 0; l < lanes; ++l) {
        if (pthread_equal(profiler->lanes[l]->thread, self) &&
            SP_LOAD(profiler->lanes[l]->end_ns) < 0) {
            lane = profiler->lanes[l];
            break;
        }
    }
    if (lane == NULL) {
        return;
    }
    depth = lane->open_depth;
    slot = SP_LOAD(g_sample_count);
    if (depth <= 0 || depth > SP_MAX_OPEN || slot >= SP_SAMPLE_CAPACITY) {
        return;
    }
    ip = interrupted_ip(context);
    if (ip == 0) {
        return;
    }
    if (lane->open_stack[depth - 1] < 0) {
        return; /* a skipped (disabled or paused) call: not profiled */
    }
    /* Two threads can be interrupted at once; claim the slot atomically. */
    slot = SP_FETCH_ADD(g_sample_count, 1);
    if (slot >= SP_SAMPLE_CAPACITY) {
        return;
    }
    g_samples[slot].region = lane->open_stack[depth - 1];
    g_samples[slot].ip = ip;
}

static void sample_handler(int signal_number, siginfo_t *info, void *context)
{
    int saved_errno = errno; /* the interrupted code may be reading it */

    (void)signal_number;
    (void)info;
    sample_record(context);
    errno = saved_errno;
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
    int64_t ticks = (int64_t)SP_LOAD(g_tick_count);
    int32_t n_regions = (int32_t)profiler->n_regions;
    int32_t n_modules = 0;
    int32_t *module_of;
    const char **module_path = NULL;
    uint64_t *module_base = NULL;
    int64_t n_samples = (int64_t)g_sample_count < SP_SAMPLE_CAPACITY
                            ? (int64_t)g_sample_count
                            : SP_SAMPLE_CAPACITY;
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
        failed |= write_text(out, region_at(profiler, m)->name);
    }
    failed |= fwrite(&n_modules, sizeof(n_modules), 1, out) != 1;
    for (m = 0; m < n_modules && !failed; ++m) {
        failed |= write_text(out, module_path[m]);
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

SP_IMPL_API int sp_set_thread_name(const char *name)
{
    return sp_profiler_set_thread_name(g_default, name);
}

SP_IMPL_API int sp_thread_index(void)
{
    return sp_profiler_thread_index(g_default);
}

SP_IMPL_API int sp_profiler_finalize(sp_profiler *profiler)
{
    int l;
    int i;
    int failed;
    int open_calls = 0;

    if (profiler == NULL || !profiler->active) {
        return 0;
    }

    for (l = 0; l < profiler->n_lanes; ++l) {
        const sp_lane *lane = profiler->lanes[l];

        for (i = 0; i < lane->n_records; ++i) {
            if (lane->records[i].timed_depth != 0) {
                fprintf(stderr,
                        "scope_profiler: region '%s' still open at sp_finalize "
                        "on %s (depth %d); its last call(s) are dropped\n",
                        region_at(profiler, i)->name, lane->name,
                        lane->records[i].timed_depth);
                open_calls = 1;
            }
        }
    }

    failed = write_output(profiler);
    if (open_calls) {
        set_error(profiler, SP_ERR_OPEN_SCOPES);
    }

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

SP_IMPL_API int sp_profiler_finalize_to_buffer(
    sp_profiler *profiler,
    void **buffer,
    size_t *size)
{
    sp_part part;
    int failed;

    if (buffer == NULL || size == NULL) {
        return SP_ERR_INACTIVE;
    }
    *buffer = NULL;
    *size = 0;
    if (profiler == NULL || !profiler->active) {
        return SP_ERR_INACTIVE;
    }
    pthread_mutex_lock(&profiler->lock);
    calibrate(profiler);
    profiler->rate_frozen = 1;
    pthread_mutex_unlock(&profiler->lock);

    failed = sp_profiler_part(profiler, &part) != 0;
    if (!failed) {
        failed = part_to_buffer(&part, buffer, size) != 0;
        part_free(&part);
    }
    if (failed) {
        fprintf(stderr, "scope_profiler: out of memory packing the profile\n");
        set_error(profiler, SP_ERR_NO_MEMORY);
    }
#ifdef SP_HAVE_SAMPLING
    if (g_sampled == profiler) {
        /* The samples stay with the rank: the gather carries regions only. */
        sp_profiler_stop_sampling(profiler);
        g_sampled = NULL;
        g_sample_count = 0;
        g_sample_hz_used = 0;
    }
#endif
    profiler->active = 0;
    release_buffers(profiler);
    return failed ? SP_ERR_NO_MEMORY : SP_OK;
}

#ifndef SP_USE_HDF5
SP_IMPL_API int sp_write_merged_profile(
    const char *path,
    const char *label,
    const void *const *buffers,
    const size_t *sizes,
    int count)
{
    (void)path;
    (void)label;
    (void)buffers;
    (void)sizes;
    (void)count;
    return SP_ERR_UNSUPPORTED;
}
#endif

/* ---------------------------------------------------------------------- */
/* Global convenience API: delegates to a hidden default sp_profiler.      */
/* ---------------------------------------------------------------------- */

/* The rank of an automatically started context: SCOPE_PROFILER_NATIVE_RANK,
 * else the variable an MPI launcher sets, else 0. */
static int auto_rank(void)
{
    static const char *const names[] = {
        "SCOPE_PROFILER_NATIVE_RANK",
        "OMPI_COMM_WORLD_RANK",
        "PMI_RANK",
        "PMIX_RANK",
        "MV2_COMM_WORLD_RANK",
        "SLURM_PROCID",
    };
    size_t i;

    for (i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        const char *value = getenv(names[i]);

        if (value != NULL && *value != '\0') {
            return atoi(value);
        }
    }
    return 0;
}

static int start_default(const char *prefix, int rank);

/* At exit: write what an automatic context recorded, unless the host that
 * set the variable (the Python API) has unset it since - then its directory
 * may be gone, and the hand-off it would have made was missed. */
static void auto_exit(void)
{
    const char *now;

    pthread_mutex_lock(&g_auto_lock);
    if (g_auto_started && g_default != NULL && g_default->active) {
        now = getenv("SCOPE_PROFILER_NATIVE_PREFIX");
        if (now != NULL && g_auto_prefix != NULL && strcmp(now, g_auto_prefix) == 0) {
            sp_profiler_finalize(g_default);
        } else {
            fprintf(stderr,
                    "scope_profiler: the native regions started from "
                    "SCOPE_PROFILER_NATIVE_PREFIX=%s were not collected "
                    "(sp_handoff() was not called); nothing written\n",
                    g_auto_prefix != NULL ? g_auto_prefix : "");
        }
    }
    g_auto_started = 0;
    pthread_mutex_unlock(&g_auto_lock);
}

/* Start the default context from the environment, once per hand-off. */
static void auto_start(void)
{
    const char *prefix;
    const char *pid;

    pthread_mutex_lock(&g_auto_lock);
    if (!SP_ACQUIRE(g_auto_checked)) {
        prefix = getenv("SCOPE_PROFILER_NATIVE_PREFIX");
        pid = getenv("SCOPE_PROFILER_NATIVE_PID");
        if (prefix != NULL && *prefix != '\0'
            && (g_default == NULL || !g_default->active)
            && (pid == NULL || *pid == '\0' || atol(pid) == (long)getpid())) {
            free(g_auto_prefix);
            g_auto_prefix = strdup(prefix);
            if (g_auto_prefix != NULL && start_default(prefix, auto_rank()) == 0) {
                g_auto_started = 1;
                g_handoff_entry = sp_handoff;
                if (!g_auto_exit_registered && atexit(auto_exit) == 0) {
                    g_auto_exit_registered = 1;
                }
            }
        }
        SP_RELEASE(g_auto_checked, 1);
    }
    pthread_mutex_unlock(&g_auto_lock);
}

/* The default context, started from the environment on first use. One load
 * once the environment has been read. */
static sp_profiler *default_profiler(void)
{
    if (!SP_ACQUIRE(g_auto_checked)) {
        auto_start();
    }
    return g_default;
}

SP_IMPL_API const char *sp_handoff(void)
{
    const char *path = NULL;

    pthread_mutex_lock(&g_auto_lock);
    if (g_auto_started && g_default != NULL && g_default->active) {
        const char *written = sp_profiler_output_path(g_default);
        char *copy = written != NULL ? strdup(written) : NULL;

        if (sp_profiler_finalize(g_default) == 0 && copy != NULL) {
            free(g_handoff_path);
            g_handoff_path = copy;
            path = g_handoff_path;
        } else {
            free(copy);
        }
    }
    g_auto_started = 0;
    SP_RELEASE(g_auto_checked, 0);
    pthread_mutex_unlock(&g_auto_lock);
    return path;
}

SP_IMPL_API int sp_init(const char *prefix, int rank)
{
    pthread_mutex_lock(&g_auto_lock);
    g_auto_started = 0;
    /* An explicit context is never replaced by an automatic one. */
    SP_RELEASE(g_auto_checked, 1);
    pthread_mutex_unlock(&g_auto_lock);
    return start_default(prefix, rank);
}

static int start_default(const char *prefix, int rank)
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
    return sp_profiler_region(default_profiler(), name);
}

SP_IMPL_API int sp_region_at(const char *name, const char *source_file, int source_line)
{
    return sp_profiler_region_at(default_profiler(), name, source_file, source_line);
}

SP_IMPL_API int sp_region_tagged(
    const char *name,
    const char *tag,
    const char *source_file,
    int source_line)
{
    return sp_profiler_region_tagged(default_profiler(), name, tag, source_file, source_line);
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
    return default_profiler();
}

#undef SP_IMPL_API
#undef SP_IMPL_GLOBAL

#endif /* SCOPE_PROFILER_IMPL_H */
