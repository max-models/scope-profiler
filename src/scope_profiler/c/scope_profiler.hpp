/* A C++ RAII wrapper around the checked scope-token API in scope_profiler.h.
 *
 * Header-only wrapper, C++11, with no dependencies beyond scope_profiler.h.
 * Link scope_profiler.c normally, or define SP_HEADER_ONLY under C++17 to
 * include inline definitions and require no separately compiled source. Use
 * it from translation units that want automatic sp_scope_end() on every exit
 * path (return, break,
 * exception) instead of a hand-written sp_begin()/sp_end() pair, or a
 * hand-written wrapper of one's own.
 *
 *     #include "scope_profiler.hpp"
 *
 *     sp_profiler *p = sp_create("solver", rank);
 *     int solve = sp_profiler_region(p, "solve");
 *
 *     void step()
 *     {
 *         sp::Scope timed(p, solve);
 *         solve_system();               // sp_scope_end() runs however this
 *                                        // function exits, including a throw
 *     }
 *
 * Or, against the default context sp_init()/sp_region() set up:
 *
 *     sp_init("profile", rank);
 *     int solve = sp_region("solve");
 *     ...
 *     sp::Scope timed(solve);           // no profiler pointer needed
 *
 * sp::Scope is move-only, matching the token it wraps: a moved-from Scope
 * ends nothing at its own destruction, and ending the same call twice
 * (through two different Scope objects, say) is harmless - the second finds
 * nothing left to end.
 */
#ifndef SCOPE_PROFILER_HPP
#define SCOPE_PROFILER_HPP

/* The inline backend needs the clock declarations before scope_profiler.h
 * includes the first system header. Applications may also define their own
 * compatible feature-test level before including this file. */
#ifdef SP_HEADER_ONLY
#  if defined(__APPLE__)
#    ifndef _DARWIN_C_SOURCE
#      define _DARWIN_C_SOURCE
#    endif
#  elif !defined(_POSIX_C_SOURCE)
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "scope_profiler.h"

#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
#  include <likwid-marker.h>
#endif

namespace sp {

class Scope {
public:
    /* Enter `region` on `profiler` now; leave it when this Scope is
     * destroyed (or moved from). */
    Scope(sp_profiler *profiler, int region) noexcept
        : scope_(sp_profiler_scope_begin(profiler, region))
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
          , counter_name_(sp_profiler_region_name(profiler, region)),
          counter_active_(counter_name_ != 0 && scope_.slot >= 0)
#endif
    {
        counter_start();
    }

    /* Enter `region` on the default context - the one sp_init()/sp_region()/
     * sp_begin()/sp_end() operate on. */
    explicit Scope(int region) noexcept
        : scope_(sp_profiler_scope_begin(sp_default_profiler(), region))
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
          , counter_name_(sp_profiler_region_name(sp_default_profiler(), region)),
          counter_active_(counter_name_ != 0 && scope_.slot >= 0)
#endif
    {
        counter_start();
    }

    ~Scope()
    {
        counter_stop();
        sp_scope_end(&scope_);
    }

    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

    Scope(Scope &&other) noexcept
        : scope_(other.scope_)
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
          , counter_name_(other.counter_name_),
          counter_active_(other.counter_active_)
#endif
    {
        other.scope_.slot = -1;
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
        other.counter_active_ = false;
#endif
    }

    Scope &operator=(Scope &&other) noexcept
    {
        if (this != &other) {
            counter_stop();
            sp_scope_end(&scope_);
            scope_ = other.scope_;
            other.scope_.slot = -1;
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
            counter_name_ = other.counter_name_;
            counter_active_ = other.counter_active_;
            other.counter_active_ = false;
#endif
        }
        return *this;
    }

private:
    void counter_start() noexcept
    {
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
        if (counter_active_) {
            LIKWID_MARKER_START(counter_name_);
        }
#endif
    }

    void counter_stop() noexcept
    {
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
        if (counter_active_) {
            LIKWID_MARKER_STOP(counter_name_);
            counter_active_ = false;
        }
#endif
    }

    sp_scope scope_;
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
    const char *counter_name_;
    bool counter_active_;
#endif
};

/* Own LIKWID's process-wide marker session when native counter collection is
 * enabled. LIKWID itself decides whether counters are active (the executable
 * normally runs under `likwid-perfctr -m`). */
class LikwidSession {
public:
    LikwidSession() noexcept
    {
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
        LIKWID_MARKER_INIT;
        LIKWID_MARKER_THREADINIT;
#endif
    }

    ~LikwidSession()
    {
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
        LIKWID_MARKER_CLOSE;
#endif
    }

    LikwidSession(const LikwidSession &) = delete;
    LikwidSession &operator=(const LikwidSession &) = delete;
};

/* Report the work done by the innermost open call (particles, cells,
 * unknowns), for the region's time per unit of work: sp_work(). */
inline int work(double amount) noexcept
{
    return sp_work(amount);
}

/* Register a worker thread with LIKWID before it enters marker scopes. It is
 * an inline no-op unless native LIKWID support is enabled. */
inline void likwid_thread_init() noexcept
{
#if defined(SP_USE_LIKWID) && !defined(SP_DISABLE_PROFILING)
    LIKWID_MARKER_THREADINIT;
#endif
}

/* Stop recording every region of a profiler on this thread for this object's
 * lifetime - sp_profiler_pause()/sp_profiler_resume() as a scope. Other
 * threads keep recording. For a hot loop whose
 * regions (its own, or those of library code it calls) should not be timed:
 *
 *     {
 *         sp::Pause quiet;              // or SP_PROFILE_PAUSE();
 *         for (long i = 0; i < n; ++i) {
 *             deposit(particle[i]);     // regions inside record nothing
 *         }
 *     }
 *
 * Pauses nest. Calls already open when the pause starts are timed normally. */
class Pause {
public:
    /* Pause the default context. */
    Pause() noexcept
        : profiler_(sp_default_profiler()), id_(sp_profiler_id(profiler_)), default_(true)
    {
        sp_profiler_pause(profiler_);
    }

    explicit Pause(sp_profiler *profiler) noexcept
        : profiler_(profiler), id_(sp_profiler_id(profiler)), default_(false)
    {
        sp_profiler_pause(profiler_);
    }

    ~Pause()
    {
        /* A second sp_init() inside the pause replaces the default context;
         * the one paused no longer exists, and the new one was never paused. */
        if (!default_ || sp_profiler_id(sp_default_profiler()) == id_) {
            sp_profiler_resume(profiler_);
        }
    }

    Pause(const Pause &) = delete;
    Pause &operator=(const Pause &) = delete;

private:
    sp_profiler *profiler_;
    uint64_t id_;
    bool default_;
};

namespace detail {

/* The region handle one SP_PROFILE_SCOPE* call site resolved, kept in a
 * function-local thread_local so the name is looked up once per profiler
 * and thread rather than on every pass: the lookup takes the profiler's lock
 * and compares the name against every registered region, which cost ~90 ns
 * per scope with 50 regions. One per thread, so threads never race on it;
 * zero-initialized, so it needs no guard. Re-resolved when the profiler is replaced (a new id) or
 * the name pointer changes. */
struct Site {
    uint64_t profiler_id;
    const char *name;
    int region;
};

inline int site_region(
    Site &site,
    sp_profiler *profiler,
    const char *name,
    const char *tag,
    const char *file,
    int line) noexcept
{
    uint64_t id = sp_profiler_id(profiler);
    int region;

    if (id != 0 && site.profiler_id == id && site.name == name) {
        return site.region;
    }
    region = sp_profiler_region_tagged(profiler, name, tag, file, line);
    if (region != SP_INVALID_REGION) {
        site.profiler_id = id;
        site.name = name;
        site.region = region;
    }
    return region;
}

} // namespace detail

/* The object emitted by SP_PROFILE_SCOPE*. It always records the native
 * timeline and, with SP_USE_LIKWID, wraps that same named region in LIKWID's
 * marker API. */
class ProfileScope {
public:
    /* A call site with a cached handle (every macro but
     * SP_PROFILE_SCOPE_DYNAMIC). */
    ProfileScope(
        detail::Site &site,
        sp_profiler *profiler,
        const char *name,
        const char *tag,
        const char *file,
        int line) noexcept
        : scope_(profiler, detail::site_region(site, profiler, name, tag, file, line))
    {
    }

    /* A name looked up on every pass. */
    ProfileScope(
        sp_profiler *profiler,
        const char *name,
        const char *tag,
        const char *file,
        int line) noexcept
        : scope_(profiler, sp_profiler_region_tagged(profiler, name, tag, file, line))
    {
    }

    ~ProfileScope() = default;

    ProfileScope(const ProfileScope &) = delete;
    ProfileScope &operator=(const ProfileScope &) = delete;
    ProfileScope(ProfileScope &&) = delete;
    ProfileScope &operator=(ProfileScope &&) = delete;

private:
    Scope scope_;
};

} // namespace sp

#define SP_DETAIL_JOIN_INNER(a, b) a##b
#define SP_DETAIL_JOIN(a, b) SP_DETAIL_JOIN_INNER(a, b)

#if defined(_MSC_VER)
#  define SP_DETAIL_FUNCTION_NAME __FUNCSIG__
#elif defined(__GNUC__) || defined(__clang__)
#  define SP_DETAIL_FUNCTION_NAME __PRETTY_FUNCTION__
#else
#  define SP_DETAIL_FUNCTION_NAME __func__
#endif

/* Compile-time detail levels. A scope of level L is compiled in when
 * L <= SP_PROFILE_LEVEL, and otherwise compiled out completely, as with
 * SP_DISABLE_PROFILING: no code, no strings, arguments not evaluated.
 *
 *   1  coarse regions - what SP_PROFILE_SCOPE and SP_PROFILE_FUNCTION are
 *   2  finer regions
 *   3  hot loops
 *
 * The default, 1, keeps fine and hot-loop scopes out of normal builds;
 * -DSP_PROFILE_LEVEL=3 compiles them all in, 0 none. The level argument of
 * the *_L macros must be the literal 1, 2 or 3. */
#ifndef SP_PROFILE_LEVEL
#  define SP_PROFILE_LEVEL 1
#endif
#if SP_PROFILE_LEVEL >= 1 && !defined(SP_DISABLE_PROFILING)
#  define SP_DETAIL_AT_LEVEL_1(statement) statement
#else
#  define SP_DETAIL_AT_LEVEL_1(statement) ((void)0)
#endif
#if SP_PROFILE_LEVEL >= 2 && !defined(SP_DISABLE_PROFILING)
#  define SP_DETAIL_AT_LEVEL_2(statement) statement
#else
#  define SP_DETAIL_AT_LEVEL_2(statement) ((void)0)
#endif
#if SP_PROFILE_LEVEL >= 3 && !defined(SP_DISABLE_PROFILING)
#  define SP_DETAIL_AT_LEVEL_3(statement) statement
#else
#  define SP_DETAIL_AT_LEVEL_3(statement) ((void)0)
#endif
#define SP_DETAIL_AT_LEVEL(level, statement) SP_DETAIL_AT_LEVEL_##level(statement)

/* One scope with a cached handle: a function-local, per-thread site and the
 * object timing the enclosing block. */
#define SP_DETAIL_SCOPE(profiler, tag, name) \
    static thread_local ::sp::detail::Site SP_DETAIL_JOIN(sp_profile_site_, __LINE__); \
    ::sp::ProfileScope SP_DETAIL_JOIN(sp_profile_scope_, __LINE__)( \
        SP_DETAIL_JOIN(sp_profile_site_, __LINE__), (profiler), (name), (tag), \
        __FILE__, __LINE__)

/* The call-site macros. With SP_DISABLE_PROFILING (or a level above
 * SP_PROFILE_LEVEL) they do not evaluate their arguments, retain region
 * strings, instantiate objects, or reference the profiler ABI.
 *
 * `name` must point to the same string on every pass through a call site -
 * a literal, __func__, or any string that outlives the program's use of the
 * site - because the handle is cached against it. For a name built at run
 * time, use SP_PROFILE_SCOPE_DYNAMIC, which looks it up on every pass.
 *
 * A `tag` makes the region opt-in: it records nothing unless the tag is
 * enabled (sp_enable_tag(), or SCOPE_PROFILER_ENABLE_TAGS=<tag>), and a
 * disabled region costs a few nanoseconds, with no clock read. */
#define SP_PROFILE_SCOPE_L_CTX(profiler, level, name) \
    SP_DETAIL_AT_LEVEL(level, SP_DETAIL_SCOPE((profiler), 0, (name)))
#define SP_PROFILE_SCOPE_TAG_L_CTX(profiler, level, tag, name) \
    SP_DETAIL_AT_LEVEL(level, SP_DETAIL_SCOPE((profiler), (tag), (name)))

#define SP_PROFILE_SCOPE(name) SP_PROFILE_SCOPE_L_CTX(sp_default_profiler(), 1, name)
#define SP_PROFILE_SCOPE_CTX(profiler, name) SP_PROFILE_SCOPE_L_CTX(profiler, 1, name)
#define SP_PROFILE_FUNCTION() SP_PROFILE_SCOPE(SP_DETAIL_FUNCTION_NAME)
#define SP_PROFILE_FUNCTION_CTX(profiler) SP_PROFILE_SCOPE_CTX(profiler, SP_DETAIL_FUNCTION_NAME)

#define SP_PROFILE_SCOPE_L(level, name) \
    SP_PROFILE_SCOPE_L_CTX(sp_default_profiler(), level, name)
#define SP_PROFILE_FUNCTION_L(level) SP_PROFILE_SCOPE_L(level, SP_DETAIL_FUNCTION_NAME)

#define SP_PROFILE_SCOPE_TAG(tag, name) \
    SP_PROFILE_SCOPE_TAG_L_CTX(sp_default_profiler(), 1, tag, name)
#define SP_PROFILE_SCOPE_TAG_CTX(profiler, tag, name) \
    SP_PROFILE_SCOPE_TAG_L_CTX(profiler, 1, tag, name)
#define SP_PROFILE_SCOPE_TAG_L(level, tag, name) \
    SP_PROFILE_SCOPE_TAG_L_CTX(sp_default_profiler(), level, tag, name)
#define SP_PROFILE_FUNCTION_TAG(tag) SP_PROFILE_SCOPE_TAG(tag, SP_DETAIL_FUNCTION_NAME)

/* A scope whose name is computed at run time: looked up on every pass. */
#define SP_PROFILE_SCOPE_DYNAMIC(name) \
    SP_DETAIL_AT_LEVEL(1, ::sp::ProfileScope SP_DETAIL_JOIN(sp_profile_scope_, __LINE__)( \
        sp_default_profiler(), (name), 0, __FILE__, __LINE__))

/* sp::Pause on the default context for the rest of the enclosing block;
 * compiled out with SP_DISABLE_PROFILING. */
#define SP_PROFILE_PAUSE() \
    SP_DETAIL_AT_LEVEL(1, ::sp::Pause SP_DETAIL_JOIN(sp_profile_pause_, __LINE__))

/* Include last: the declarations and C++ wrappers above must already be
 * visible, and the implementation's feature-test macros must precede its own
 * system headers. */
#ifdef SP_HEADER_ONLY
#  include "scope_profiler_impl.h"
#endif

#endif /* SCOPE_PROFILER_HPP */
