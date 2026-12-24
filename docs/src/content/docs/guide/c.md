---
title: C and C++
---

> **Install for this page:** `uv pip install scope-profiler` supplies the C/C++
> sources. Building the examples requires a C99 compiler (and a C++11 compiler
> for the RAII wrapper); no Python extra is required.

scope-profiler ships a C region API with the same model as the Python one. A C
program marks regions and writes one file per rank at `sp_finalize()`, so a C
run gets the same summaries, charts, exporters and `plot` workflow as a Python
one.

Built with HDF5 — the preferred output format — that file *is* the profile:
`<prefix>_rank<NNNNN>.h5`, the same layout a Python run writes, opened
directly by `scope-profiler inspect`/`plot` and `read_h5()`. Without HDF5 the
program writes a compact `.spt` trace instead, which `scope-profiler
import-native` converts afterwards. See [Output format](#output-format).

The compiled backend is a small C99 entry source plus adjacent headers: with
no dependencies beyond libc, no MPI, and nothing else to link unless you opt
into HDF5. Keep the shipped `scope_profiler_impl.h` and
`scope_profiler_hdf5.h` beside `scope_profiler.c` when vendoring them. The
public header is `extern "C"`, so C++ codes can include it directly - or
reach for the optional `scope_profiler.hpp` RAII wrapper described below.

C++ projects can instead use the C++17 header-only backend, and CMake projects
can consume exported `scope-profiler::native`, `scope-profiler::cpp`, and
`scope-profiler::header-only` targets.

The trace format is shared with [the Fortran API](/scope-profiler/guide/fortran/), so a program
built from both lands in a single profile — and so does a run whose ranks
wrote different formats.

## Getting the source

It ships inside the installed package:

```bash
cc -c $(python -c "import scope_profiler.native_trace as t; print(t.c_source_path())") \
   -I$(python -c "import scope_profiler.native_trace as t; print(t.c_include_dir())")
```

or from a checkout, `src/scope_profiler/c/`. A `Makefile` and a runnable
`example.c` sit next to it.

## Marking regions

```c
#include "scope_profiler.h"

int main(void)
{
    int step, solve, assemble;

    sp_init("profile", 0);              /* prefix, MPI rank */

    solve = sp_region("solve");         /* resolve names once... */
    assemble = sp_region("assemble");

    for (step = 0; step < nsteps; ++step) {
        sp_begin(assemble);             /* ...then use the handles */
        assemble_matrix();
        sp_end(assemble);

        sp_begin(solve);
        solve_system();
        sp_end(solve);
    }

    sp_finalize();                      /* writes profile_rank00000.h5 */
    return 0;
}
```

Regions may nest, and a region may re-enter itself recursively — each entry
reserves its own slot, exactly as in the Python API.

Nesting must be *proper*: a region entered inside another has to be left
before it. Post-processing reconstructs the call graph from the recorded
intervals, so a `sp_begin`/`sp_end` pair that crosses another region's
boundary — rather than sitting inside or outside it — has no call stack to
recover, and reading the trace back raises `NestingError`. The timings
themselves are still recorded and readable; it is the nesting, the flame
chart and the exclusive times that cannot be derived.

## Starting without sp_init

With `SCOPE_PROFILER_NATIVE_PREFIX` set, the default context starts itself on
its first use — the first `sp_region*()` call, or the first `SP_PROFILE_SCOPE`
in C++ — and writes its file when the process exits. A program then needs only
its regions:

```bash
SCOPE_PROFILER_NATIVE_PREFIX=profile ./program     # writes profile_rank00000.h5
```

The rank comes from `SCOPE_PROFILER_NATIVE_RANK`, else from the MPI launcher
(`OMPI_COMM_WORLD_RANK`, `PMI_RANK`, `PMIX_RANK`, `MV2_COMM_WORLD_RANK`,
`SLURM_PROCID`), else 0, so `mpirun -n 4` gives four files. An explicit
`sp_init()` always wins. With `SCOPE_PROFILER_NATIVE_PID` also set, only the
process with that id starts, so child processes that inherit the environment
stay off. This is what a Python run sets for the libraries it loads; see
[Python calling C](#python-calling-c).

## The API

The default-context convenience functions:

| Call | Purpose |
| — | — |
| `int sp_init(const char *prefix, int rank)` | Start profiling. Returns non-zero if no monotonic clock is available. |
| `int sp_region(const char *name)` | Handle for a region name, created on first use. |
| `int sp_region_at(const char *name, const char *file, int line)` | Like `sp_region()`, also recording where it is defined. |
| `void sp_begin(int region)` / `void sp_end(int region)` | Enter and leave a region. |
| `int64_t sp_num_calls(int region)` | How often a region was entered; readable after `sp_finalize()`. |
| `int64_t sp_now_ns(void)` | The raw clock, in nanoseconds. Shared by every profiler. |
| `int sp_is_active(void)` | Whether profiling is running. |
| `int sp_finalize(void)` | Write `<prefix>_rank<NNNNN>.h5` (or `.spt`) and stop. Returns non-zero on write failure. |
| `int sp_set_output_format(sp_output_format)` | Choose HDF5 or trace output; see [Output format](#output-format). |
| `sp_output_format sp_current_output_format(void)` / `const char *sp_output_path(void)` | What will be written, and where. |

Calls made before `sp_init()` are harmless: `sp_region()` returns
`SP_INVALID_REGION` and `sp_begin`/`sp_end` ignore it. Instrumentation can stay
in a build that never profiles, with no `#ifdef` at the call sites.

The explicit-context API, each taking an `sp_profiler *` from `sp_create()`:

| Call | Purpose |
| — | — |
| `sp_profiler *sp_create(const char *prefix, int rank)` / `void sp_destroy(sp_profiler *)` | Create and release a profiler instance. |
| `int sp_profiler_region(sp_profiler *, const char *name)` | Handle for a region name, created on first use. |
| `int sp_profiler_region_at(sp_profiler *, const char *name, const char *file, int line)` | Like above, also recording where it is defined. |
| `void sp_profiler_begin(sp_profiler *, int region)` / `void sp_profiler_end(sp_profiler *, int region)` | Enter and leave a region. |
| `int sp_profiler_end_last(sp_profiler *)` | End whichever call, in any region, was opened most recently. |
| `sp_scope sp_profiler_scope_begin(sp_profiler *, int region)` / `int sp_scope_end(sp_scope *)` | A checked token for one exact call. |
| `int sp_profiler_reset(sp_profiler *)` | Discard recorded calls and statistics; keep region handles valid. |
| `int sp_profiler_get_region_stats(const sp_profiler *, int region, sp_region_stats *)` | Call count, total/min/max duration. |
| `int sp_profiler_num_regions(const sp_profiler *)` / `const char *sp_profiler_region_name(const sp_profiler *, int)` | Enumerate registered regions. |
| `int sp_profiler_flush(sp_profiler *)` | Write what has been recorded so far, without stopping profiling. |
| `int sp_profiler_finalize(sp_profiler *)` | Write the output file and stop. |
| `int sp_profiler_set_output_format(sp_profiler *, sp_output_format)` / `sp_output_format sp_profiler_output_format(const sp_profiler *)` | The format this profiler writes. |
| `int sp_profiler_is_active(const sp_profiler *)` / `const char *sp_profiler_output_path(const sp_profiler *)` | Introspection. |
| `sp_status sp_profiler_last_error(const sp_profiler *)` / `const char *sp_error_string(sp_status)` | What went wrong, if anything. |

Every one of these accepts a `NULL` or inactive profiler harmlessly, the same
way the default-context functions tolerate calls before `sp_init()`.

## Multiple profilers: explicit contexts

`sp_init()`/`sp_region()`/`sp_begin()`/`sp_end()`/`sp_finalize()` all operate
on one hidden default profiler per process. Library code that must not
interfere with a caller's own profiling - or with another instance of
itself - creates its own instead:

```c
sp_profiler *p = sp_create("solver", rank);

int solve = sp_profiler_region(p, "solve");
sp_profiler_begin(p, solve);
solve_system();
sp_profiler_end(p, solve);

sp_profiler_finalize(p);   /* writes solver_rank00000.h5 */
sp_destroy(p);
```

Every `sp_create()`d instance owns its own regions, buffers and open calls;
nothing about one can corrupt another. `sp_create()` never returns `NULL`
except on outright allocation failure - if no clock is available, it hands
back a profiler that is simply inactive (every call against it a harmless
no-op, same as the default context before `sp_init()`), so check
`sp_profiler_is_active()` or `sp_profiler_last_error()` rather than a `NULL`
return.

## A checked call token

`sp_begin()`/`sp_end()` identify a call only by region, so an incorrectly
ordered `sp_end()` is caught only later, on import. `sp_profiler_scope_begin()`
returns a token for the exact call instead:

```c
sp_scope call = sp_profiler_scope_begin(p, solve);
solve_system();
sp_scope_end(&call);
```

Ending a token whose call is not the innermost one open in its region is
refused (`SP_ERR_UNMATCHED_END`) rather than mistiming whichever call
actually is - the token stays valid, so ending it again later, once it is on
top, succeeds normally. Ending it twice is harmless: the second call finds
nothing left to end. This is what a C++ RAII wrapper should store per scope,
since a moved-from token is naturally inert.

For code that tracks "the currently open section" itself instead of naming a
region to close it, `sp_profiler_end_last(p)` ends whichever call - in any region --
was opened most recently and not yet closed.

## Source-aware registration

`sp_region_at()` records where a region is defined alongside its name, using
the same `(source_file, source_line)` shape `scope-profiler`'s own source
navigation and exports already understand:

```c
int solve = sp_profiler_region_at(p, "solve", __FILE__, __LINE__);
```

It exists on both the default context (`sp_region_at`) and explicit ones
(`sp_profiler_region_at`). A name registered without a source location (via
`sp_region()`, or `sp_region_at()` called with `NULL`) can still pick one up
later - the next `sp_region_at()` call for that name backfills it onto the
existing handle - but once a handle has a location, later calls never
overwrite it.

`SP_REGION_AT(name)` / `SP_PROFILER_REGION_AT(profiler, name)` are macros
that fill in `__FILE__`/`__LINE__` for you:

```c
int solve = SP_REGION_AT("solve");                    /* default context */
int solve = SP_PROFILER_REGION_AT(p, "solve");         /* explicit context */
```

## C++: RAII scopes

`scope_profiler.hpp`, next to the C header, wraps a checked scope token in a
move-only C++11 class so a region is left however its scope exits --
`return`, `break`, or an exception - instead of a hand-written
`sp_begin`/`sp_end` pair (or a hand-written wrapper of one's own):

```cpp
#include "scope_profiler.hpp"

sp_profiler *p = sp_create("solver", rank);
int solve = sp_profiler_region(p, "solve");

void step()
{
    sp::Scope timed(p, solve);
    solve_system();   // sp_scope_end() runs on every exit path, throw included
}
```

Against the default context instead of an explicit one, drop the profiler
argument:

```cpp
sp_init("profile", rank);
int solve = sp_region("solve");
...
sp::Scope timed(solve);
```

It is header-only and pulls in nothing beyond `scope_profiler.h`, so it never
needs to be compiled or linked on its own - only included from C++
translation units. `make hpp-check` (in `src/scope_profiler/c/`) compile-checks
it in CI.

### Scoped instrumentation macros

The recommended C++ call-site API captures source locations and closes regions
on every exit path:

```cpp
void solve()
{
    SP_PROFILE_FUNCTION();
    SP_PROFILE_SCOPE("assemble");
    assemble_matrix();
}
```

`SP_PROFILE_SCOPE_CTX(profiler, "assemble")` and
`SP_PROFILE_FUNCTION_CTX(profiler)` select an explicit profiler. Give each
macro its own lexical scope when two invocations would otherwise be on the
same source line.

Each call site looks its region up once per profiler and keeps the handle in a
function-local static, so a macro costs the same as an `sp::Scope` on a handle
however many regions the program has. The name must therefore be the same
string on every pass: a literal, `__func__`, or a string that outlives the
call site. For a name built at run time use `SP_PROFILE_SCOPE_DYNAMIC(name)`,
which looks it up on every pass.

Define `SP_DISABLE_PROFILING` for an uninstrumented build. All the macros then
expand to no-ops: their arguments are not evaluated, their strings are not
retained, and no profiler symbol is referenced. The same source can therefore
remain instrumented without linking scope-profiler:

```bash
c++ -DSP_DISABLE_PROFILING application.cpp -o application
```

### C++17 header-only backend

Defining `SP_HEADER_ONLY` before including `scope_profiler.hpp` supplies inline
definitions of the complete recording backend. It is safe across multiple
translation units and needs no separately compiled `scope_profiler.c`:

```cpp
#define SP_HEADER_ONLY
#include "scope_profiler.hpp"
```

This mode requires C++17 for inline process-wide state. The ordinary compiled
backend and RAII wrapper continue to support C++11.

### Native LIKWID counters

Define `SP_USE_LIKWID` and `LIKWID_PERFMON`, include LIKWID's headers, and link
`liblikwid`. `SP_PROFILE_SCOPE*` then starts and stops a LIKWID marker with the
same name as its timing region. An RAII session owns LIKWID initialization and
finalization without involving Python:

```cpp
#define SP_USE_LIKWID
#include "scope_profiler.hpp"

int main()
{
    sp::LikwidSession counters;
    sp_init("profile", 0);
    {
        SP_PROFILE_SCOPE("solve");
        solve();
    }
    return sp_finalize();
}
```

Run the executable under `likwid-perfctr -m`. Worker threads must call
`sp::likwid_thread_init()` once before entering markers. The optional CMake
target described below supplies the definitions, include directory, and
library automatically.

## CMake package

An installed source distribution exports namespaced targets:

```cmake
find_package(scope-profiler CONFIG REQUIRED)
target_link_libraries(simulation PRIVATE scope-profiler::cpp)
```

- `scope-profiler::native` is the compiled C99 recorder.
- `scope-profiler::cpp` adds the C++11 RAII/macro API and links the recorder.
- `scope-profiler::header-only` selects the C++17 header-only recorder.
- `scope-profiler::likwid` is available when scope-profiler was configured
  with `-DSCOPE_PROFILER_ENABLE_LIKWID=ON`; link this add-on alongside either
  `scope-profiler::cpp` or `scope-profiler::header-only`.
- `scope-profiler::mpi` similarly adds `scope_profiler_mpi.hpp` and MPI linkage
  when configured with `-DSCOPE_PROFILER_ENABLE_MPI=ON`.
- `-DSCOPE_PROFILER_ENABLE_HDF5=ON` needs no separate target: it puts
  `SP_USE_HDF5` and the HDF5 link on `scope-profiler::native` and
  `scope-profiler::header-only`, so everything built against them writes
  `.h5` profiles. See [Output format](#output-format).

The same targets work through `FetchContent_MakeAvailable(scope-profiler)`.
See `examples/cmake/` for both the installed-package and FetchContent paths.

## Hot loops

A region inside a loop that runs millions of times costs time (one begin/end
pair is about 35 ns with the cycle counter, see below) and memory (16 bytes
per call). Four switches turn such regions off, from free to flexible:

| Switch | Scope | Cost when off |
| --- | --- | --- |
| Detail level, `SP_PROFILE_SCOPE_L(3, ...)` | compile time, per call site | none: compiled out |
| Tag, `SP_PROFILE_SCOPE_TAG("pic", ...)` | run time, every region with the tag | ~1 ns, no clock read |
| `sp_set_region_enabled(region, 0)` | run time, one region | ~1 ns, no clock read |
| `sp::Pause` / `sp_pause()` | run time, everything inside a block | ~1 ns, no clock read |

A fifth keeps a region on but thins out what it stores:
`sp_set_region_sampling(region, n)`.

**Detail levels.** A scope of level 1, 2 or 3 is compiled in only when its
level is at most `SP_PROFILE_LEVEL` (default 1). `SP_PROFILE_SCOPE` and
`SP_PROFILE_FUNCTION` are level 1. Above the level a scope is compiled out as
with `SP_DISABLE_PROFILING`:

```cpp
void deposit(Particles &p)
{
    SP_PROFILE_FUNCTION();                      // level 1: always compiled in
    for (long i = 0; i < p.size(); ++i) {
        SP_PROFILE_SCOPE_L(3, "deposit.particle");   // only with -DSP_PROFILE_LEVEL=3
        deposit_one(p, i);
    }
}
```

**Tags.** A region with a tag is opt-in: it records nothing until the tag is
enabled, with `sp_enable_tag("pic")` or the environment variable
`SCOPE_PROFILER_ENABLE_TAGS=pic` (comma-separated, `*` for every tag). It is
the variable the Python API reads for its library regions, so one switch turns
on Python and C++ regions alike. `sp_disable_tag("pic")` turns them off again,
also after `*`.

```cpp
SP_PROFILE_SCOPE_TAG("pic", "deposit.cell");             // C++
int cell = SP_REGION_TAGGED("deposit.cell", "pic");      // C
```

**One region.** `sp_set_region_enabled(region, 0)` turns a region off, `1` on
whatever its tag says, `-1` back to following its tag.

**Pauses.** `sp::Pause` (or `SP_PROFILE_PAUSE()`, which compiles out with
`SP_DISABLE_PROFILING`) stops every region of the profiler for the rest of the
block, including the regions of library code the loop calls:

```cpp
{
    sp::Pause quiet;
    for (long i = 0; i < n; ++i) {
        library_step(i);        // its regions record nothing
    }
}
```

`sp_pause()`/`sp_resume()` (`sp_profiler_pause`/`sp_profiler_resume`) do the
same in C, and nest. Switching a region off or pausing never breaks the
pairing of `sp_begin`/`sp_end`: a call opened while on is closed and timed
normally, and one opened while off records nothing even if it ends later.

**Sampling.** `sp_set_region_sampling(region, n)` keeps the start and end of
the first call and then one in every `n` as events; `0` keeps none. Every call
is still timed, so the call count, total, minimum, maximum, mean and spread
stay exact, while memory drops by a factor `n`. `inspect`, reports and
`import-native` show the exact statistics; the timeline and the call graph show
the kept calls, so the time of the others stays in the exclusive time of the
region around them, and percentiles are not available.

```c
int hot = sp_region("deposit.particle");
sp_set_region_sampling(hot, 0);     /* statistics only, no events */
```

**What the profiler costs.** The first file written measures one begin/end
pair on the machine and stores it (`profiler_overhead_ns`). `scope-profiler
inspect` then estimates the profiler's share of the run and flags the regions
whose calls are shorter than 20 pairs, or whose pairs add more than 1% of the
wall clock to the regions around them:

```text
Profiler overhead: 34.0 ns per begin/end pair, 30002 calls, ~0.00102 s per rank (76% of the wall clock)
  ! deposit.particle: calls of 20 ns average are under 20x the overhead; its 10000 calls add ~0.00034 s to the regions around it
```

## Time per unit of work

`sp_work(amount)` reports the work done by the innermost call still open - the
particles it pushed, the cells it updated - so scope-profiler shows the region's
total work and its time per unit of work next to its time (the `work` and
`time/work [s]` columns of `inspect`, `diff --metric per_work`). Runs of
different sizes, and different codes, then compare per particle-step rather
than per call:

```c
sp_begin(push);
push_particles(particles, n_local);
sp_work((double)n_local);
sp_end(push);
```

A second `sp_work()` before the call ends replaces the value; a call without
one counts towards neither the work nor its time. It returns
`SP_ERR_UNMATCHED_END` when no call is open, and `sp_profiler_work()` is the
explicit-context form. C++: `sp::work(amount)`. Both output formats carry the
work, and `import-native` and `finalize(native_traces=...)` keep it.

The amount has no unit. `import-native --work-unit PATTERN=UNIT` gives the work
of the regions whose names match `PATTERN` (fnmatch) a unit, the same
`work_unit` the Python API writes, so the native regions read like the Python
ones in `inspect`, a catalogue and `diff --metric per_work`; repeat it for
several patterns (the first match wins):

```bash
scope-profiler import-native traces/ -o profiling_data.h5 \
    --work-unit 'b4.*=cell' --work-unit 'b6.*=marker'
```

## Reset, statistics and flushing

`sp_profiler_reset()` discards every recorded call and each region's
statistics but keeps every region name and handle valid, so a long-running
application can report periodically without re-resolving anything:

```c
sp_region_stats stats;
sp_profiler_get_region_stats(p, solve, &stats);
printf("solve: %lld calls, %lld ns total\n",
       (long long)stats.calls, (long long)stats.total_ns);

sp_profiler_reset(p);   /* refuses with SP_ERR_OPEN_SCOPES if solve is still open */
```

`sp_profiler_flush(p)` writes everything recorded so far to the trace file
without stopping profiling - a call still open is simply left out until a
later flush or `sp_profiler_finalize()` includes it.

## Errors

Every explicit-context function accepts a `NULL` or inactive profiler
harmlessly, and records what went wrong on the profiler itself:

```c
if (sp_profiler_last_error(p) != SP_OK) {
    fprintf(stderr, "scope_profiler: %s\n",
            sp_error_string(sp_profiler_last_error(p)));
}
```

`sp_profiler_output_path(p)` returns the path `sp_profiler_finalize()` /
`sp_profiler_flush()` write (or wrote), so callers do not need to reconstruct
`<prefix>_rank<NNNNN>.h5` — or `.spt` — themselves.

## Threads

Regions can be recorded from any number of threads at once: pthreads,
`std::thread`, OpenMP. Each thread records into its own lane, so `sp_begin`
and `sp_end` take no lock and cost the same as on one thread; registering a
region (`sp_region`, or the first pass through a C++ scope macro) takes a
mutex. Link with `-pthread`.

```c
sp_init("profile", rank);
int solve = sp_region("solve");
#pragma omp parallel for
for (int cell = 0; cell < n_cells; ++cell) {
    sp_begin(solve);
    update(cell);
    sp_end(solve);
}
sp_finalize();
```

The output carries the thread of every call and a thread table: the name
(`main` for the process's main thread, `thread N` for the others, or what
`sp_set_thread_name("solver")` set), the thread's ids, when it started and
ended, and its CPU time. After the import, `results.threads[rank]` lists them
and each region's `thread_ids` say which thread ran each call, so per-thread
load imbalance inside a parallel loop shows up per region; the call graph is
built per thread. `sp_thread_index()` gives the calling thread's row.

A call is entered and left on the same thread; an `sp_scope` token refuses to be
ended from another thread (`SP_ERR_UNMATCHED_END`). Pauses (`sp_pause`,
`sp::Pause`) are per thread. Region switches, tags and sampling rates are
shared: set them, and call `sp_reset`, `sp_flush` and `sp_finalize`, while no
other thread is recording. A thread that exits keeps its calls; at most
`SP_MAX_THREADS` (1024) threads per profiler are recorded.

## Output format

`sp_finalize()` writes one file per rank, in one of two formats.

**HDF5 — preferred.** `<prefix>_rank<NNNNN>.h5` is an ordinary
scope-profiler profile, byte-layout-identical to what a Python run writes, so
there is nothing to convert:

```bash
./simulation
scope-profiler inspect profile_rank00000.h5
scope-profiler plot default profile_rank00000.h5 -o figures
```

It is opt-in at compile time, because it is the only thing that gives the
library a dependency. Define `SP_USE_HDF5` and link `libhdf5`:

```bash
cc -std=c99 -O2 -DSP_USE_HDF5 -c scope_profiler.c $(pkg-config --cflags hdf5)
cc -O2 -pthread main.o scope_profiler.o $(pkg-config --libs hdf5) -o simulation
```

or, under CMake, `-DSCOPE_PROFILER_ENABLE_HDF5=ON`, which puts the definition
and the link on the `scope-profiler::native` and `scope-profiler::header-only`
targets for you. Serial HDF5 is enough — each rank writes its own file, so
nothing here needs parallel HDF5 or MPI.

**Trace — the fallback.** Without `SP_USE_HDF5` the program writes
`<prefix>_rank<NNNNN>.spt`, the compact binary trace shared with
[the Fortran API](/scope-profiler/guide/fortran/), and `scope-profiler import-native` turns it
into the same HDF5 output afterwards. It needs nothing but libc, which is what
makes it the right choice where the profiled machine has no HDF5 to link, or
where the run must not carry the library at all.

A build with HDF5 defaults to it, so most programs never touch the format API.
To pin one explicitly:

```c
sp_init("profile", rank);
sp_set_output_format(SP_OUTPUT_TRACE);   /* or SP_OUTPUT_HDF5 */
printf("writing %s\n", sp_output_path());
```

`sp_hdf5_available()` reports whether this build has the HDF5 backend at all.
Asking a build without it for `SP_OUTPUT_HDF5` returns `SP_ERR_UNSUPPORTED`
and leaves the format alone, so instrumentation that always asks for HDF5
still runs — and still produces a trace — where it is not available.

Both formats record exactly the same measurements. The difference is what the
file already is: an HDF5 profile carries the region names, source locations,
per-event timestamps and the fixed-size summary statistics a reader needs,
while a trace carries the names, source locations and timestamps and lets the
import derive the rest.

## Under MPI

Pass each rank's id so the output files do not collide:

```c
int rank;
MPI_Comm_rank(MPI_COMM_WORLD, &rank);
sp_init("profile", rank);
```

Every rank writes its own file; nothing is communicated, so `sp_finalize()` is
not collective and a rank that dies takes only its own output with it. Merging
the ranks into one profile is a post-processing step, in either format:

```bash
mpirun -n 128 ./simulation
scope-profiler import-native . -o profiling_data.h5
scope-profiler plot default profiling_data.h5 -o figures
```

`import-native` reads both, and mixes them: it picks up `*.spt` traces and
per-rank `*_rank<NNNNN>.h5` profiles from a directory and merges every rank it
finds into one file. A merged profile sitting in the same directory is left
alone — only the per-rank naming is treated as input — so re-running the
import does not fold a previous result back into the next one.

With one rank there is nothing to merge: an HDF5 build's output file is the
profile, and `import-native` is only worth running to rename it.

### One file at finalize

In C++ with an HDF5 build, `sp::mpi::finalize()` from `scope_profiler_mpi.hpp`
replaces `sp_finalize()` and the merge step: every rank packs its regions, rank
0 gathers them and writes one profile, `<prefix>.h5`, in the layout of a Python
MPI run. Together with [Starting without sp_init](#starting-without-sp_init)
the program holds only its regions and this one call:

```cpp
#include "scope_profiler_mpi.hpp"

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    // ... SP_PROFILE_SCOPE("step") wherever it is needed ...
    sp::mpi::finalize();          // collective: writes profile.h5 on rank 0
    MPI_Finalize();
}
```

```bash
SCOPE_PROFILER_NATIVE_PREFIX=profile mpirun -n 128 ./simulation
scope-profiler plot default profile.h5 -o figures
```

It is collective, and returns the same status on every rank. Where it cannot
merge — a build without HDF5, or a rank whose profiler is not running or was
set to the trace format — every rank writes its own file as `sp_finalize()`
does, for `import-native` afterwards. The packed profiles of all ranks
together must stay below 2 GiB (MPI's int counts); a larger run is refused
with a message rather than truncated. Line samples stay per rank. In C, the
two halves are `sp_profiler_finalize_to_buffer()` and
`sp_write_merged_profile()`, for a gather of your own.

## Python calling C

The case this is really for. Compile the kernels and the profiler into one
shared library and load it with `ctypes` — no binding generator, no build
backend:

```bash
cc -std=c99 -O2 -fPIC -shared kernels.c $(python -c \
    "import scope_profiler.native_trace as t; print(t.c_source_path())") \
   -I$(python -c "import scope_profiler.native_trace as t; print(t.c_include_dir())") \
   -o libkernels.so
```

```python
import ctypes
import scope_profiler as sp

kernels = ctypes.CDLL("./libkernels.so")
kernels.kernels_jacobi_solve.argtypes = [ctypes.c_int, ctypes.c_int]
kernels.kernels_jacobi_solve.restype = ctypes.c_double  # see the trap below

with sp.session(file_path="profiling_data.h5"):
    for step in range(nsteps):
        with sp.region("python:step"):
            kernels.kernels_jacobi_solve(n, sweeps)  # records its own regions
```

**One file comes out**, `profiling_data.h5`, holding both languages. The C
code holds only its regions: no `sp_init()`, no `sp_finalize()`, no
`native_traces=` and no `scope-profiler import-native`. The same holds for
`scope-profiler run app.py`, for a C++ extension module (pybind11, nanobind,
Cython) built with the header-only backend, and for several libraries in one
process, each with its own copy of the profiler.

How it works: `setup()` sets `SCOPE_PROFILER_NATIVE_PREFIX` (see
[Starting without sp_init](#starting-without-sp_init)) to a private temporary
folder, so the default context of every library starts on its first region.
`finalize()` finds the loaded libraries that export `sp_handoff()` —
`/proc/self/maps` on Linux, the dyld image list on macOS — and calls it in
each: the library writes its file, in whichever [output format](#output-format)
it was built for, and Python folds it in and removes the folder. Every
`finalize()` collects what was recorded since the last one.
`native_regions=False` in `setup()` turns this off.

Because both APIs read the same clock, the C regions nest inside the Python
region that called them and `call_stack()` sees a single tree:

```
  python:setup                   11.970 ms   [python]
  python:timestep                 0.331 ms   [python]
    python:call_solver              0.320 ms   [python]
      c:stencil                       0.023 ms   [c]
      c:residual                      0.040 ms   [c]
```

**Give the two sides distinct region names.** A name recorded by both raises,
rather than silently double-counting a wrapper and the region inside it. A
`python:` / `c:` prefix is the simplest convention.

A library that calls `sp_init()` itself keeps doing so: an explicit context is
never replaced, and `sp_handoff()` leaves it alone. Write its output with
`sp_finalize()` before `finalize()`, and pass the folder as `native_traces=`:

```python
kernels.kernels_start_profiling(b"trace", 0)  # sp_init("trace", 0)
...
kernels.kernels_stop_profiling()  # sp_finalize()
sp.finalize(native_traces=".")
```

### One ctypes trap

`ctypes` assumes a function returns `int` unless told otherwise, so a `double`
return comes back as garbage without `restype`. The regions are still recorded
correctly, which makes it easy to miss. Declare `argtypes` and `restype` for
everything you call.

## One timeline with Python

The API reads the same OS clock CPython's `time.perf_counter_ns()` uses —
`CLOCK_MONOTONIC` on Linux, `CLOCK_UPTIME_RAW` on macOS — resolved by probing
at run time.

The macOS case is worth knowing about if you ever vendor this file: defining
`_POSIX_C_SOURCE` there *hides* `CLOCK_UPTIME_RAW`, and the fallback
`CLOCK_MONOTONIC` is both microsecond-granular and on a different epoch. The
implementation therefore defines `_DARWIN_C_SOURCE` on Apple platforms and
`_POSIX_C_SOURCE` elsewhere — for opposite reasons on each.

Regions themselves are timed with the CPU's cycle counter where it ticks at a
constant rate (x86-64 with an invariant TSC, AArch64): it is read in a few
nanoseconds instead of the ~20 ns `clock_gettime()` takes. The ticks are
converted to that same OS clock when the file is written, against a line
through two clock readings at least 10 ms apart, so the regions stay on
Python's timeline. `sp_uses_cycle_counter()` reports which clock is in use;
`SCOPE_PROFILER_NATIVE_CLOCK=os` (or compiling with `SP_NO_TSC`) keeps the OS
clock. `sp_now_ns()` always reads the OS clock.

## The trace format

This is the `.spt` fallback format; a build with HDF5 writes the schema
described in [HDF5 output & post-processing from Python](/scope-profiler/guide/hdf5-and-python-api/) instead. Compatible with the Fortran
API's; see [Profiling Fortran code](/scope-profiler/guide/fortran/) for the shared layout.
20 bytes per recorded call. The C and Fortran APIs write format version 5:
version 2 added an optional source
file and line per region (empty when a region was registered with
`sp_region()` rather than `sp_region_at()`), version 3 the work of each call
(`sp_work()`), 8 more bytes per call for the regions that report it, version 4
each region's tag and exact statistics (96 bytes per region, so a sampled
region reports every call) and the profiler's cost per begin/end pair, version
5 the thread table and the thread of each call (4 bytes per call). Version-1 traces have no source fields. Every version remains readable from the same trace directory, so a
mixed C/Fortran run still merges into one profile.

## Line-level sampling

Regions give timings per named block; sampling shows which *lines* of C code
inside a region are hot. While it is on, a CPU-time timer fires `hz` times per
second and records the interrupted instruction address together with the
innermost open region. Nothing slow runs in your program: the addresses are
turned into `file:line` afterwards.

```c
sp_init("profile", 0);
sp_start_sampling(1000);   // or: SCOPE_PROFILER_SAMPLE_HZ=1000 ./program
// ... regions as usual ...
sp_finalize();             // also writes profile_rank00000.sps
```

Build the program with `-g` and look at the result:

```bash
cc -g -O2 program.c scope_profiler.c -lm -o program
./program
scope-profiler native-lines .
```

For each region this prints the hottest lines with their source text and share
of the region's samples. Lines in code without debug info (libm, say) are
grouped as `??:0`. Mapping addresses needs `atos` (macOS) or `llvm-symbolizer`
or `addr2line` (Linux).

It is statistical, so a region needs a few hundred samples for stable numbers,
and the timer's effective rate can be below the one requested (macOS delivers
fewer ticks than asked for), which is why shares are shown rather than
seconds. With optimisation, inlined and reordered code can make lines look
surprising; `-O0 -g` gives the most literal picture.
Every thread is sampled, each sample going to the interrupted thread's
innermost region; time outside every region is not recorded. Available on Linux and macOS (x86-64 and arm64); with
`SP_NO_SAMPLING` defined, or elsewhere, `sp_start_sampling()` returns
`SP_ERR_UNSUPPORTED`.

## Limitations

- **No line-level profiling.** Regions are timed as a whole; see
  [Line-by-line profiling](/scope-profiler/guide/line-profiler/) for how to get line-level detail for native code.
- **One thread per call.** A call must be entered and left by the same
  thread, and the switches (region enable, tags, sampling) and
  `sp_reset`/`sp_flush`/`sp_finalize` must not race with recording threads.
- **Counter storage is owned by LIKWID.** Native C++ scopes write the ordinary
  timing output and LIKWID writes its marker output; neither native format
  carries counters.
- **The HDF5 output is timing-only**, like the trace: no GPU durations, no
  line profile, no per-call parent ids. Post-processing reconstructs the call
  graph and exclusive times from the recorded intervals, exactly as it does
  for an imported trace.
- **Recursion depth** per region is capped at `SP_MAX_DEPTH` (64); deeper
  nesting is reported on stderr and left untimed rather than corrupting the
  buffer.
- **A region still open at `sp_finalize()`** is reported on stderr and dropped,
  rather than written with a missing end time.
