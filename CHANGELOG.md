# Changelog

## Unreleased

### Changed

- `import scope_profiler` loads the readers, exporters and MPI wrappers on first use and takes about
  half as long on top of NumPy. The names stay where they were (`sp.read_h5`, ...).
- The machine's metadata (chip, platform, versions) is collected when a run is set up, not when the
  first `@profile` decorator is applied without one, which cost a subprocess at import.
- CI: a pull request into `devel` runs the tests on Python 3.12 and 3.14, in parallel. The other
  Pythons, macOS and the coverage run every night on `devel` and on pull requests into `main`. A
  failure of the nightly run opens an issue.

## 0.10.0 - 2026-12-25

### Changed

- A `session()` turns profiling off when its block exits: the manager is left as `reset()`
  leaves it, with `is_active()` False and instrumented code calling straight through until the
  next `setup()` or `session()`, instead of recording at full cost into buffers that were never
  written. `run.results` and `last_results()` are kept. `setup()`/`finalize()` used directly
  still keep recording after `finalize()`.
- The docs, docstrings and error messages install with uv (`uv add`, `uv pip install`,
  `uv sync --extra dev` in a clone), and `make docs-install` works in an environment without pip.
- The budgets for writing and reading a profile are in CPU time, so a slow disk no longer fails
  them, and a new test compares the writer with plain h5py and fails when it is twice as slow.
- The titles of the scripts in `examples/` have at most four words; the detail is in the description.

### Added

- One HDF5 file for an MPI C++ run, with no `import-native`: `sp::mpi::finalize(comm)` in
  `scope_profiler_mpi.hpp` gathers every rank's regions to rank 0, which writes `<prefix>.h5`
  in the multi-rank layout of a Python MPI run. With `SCOPE_PROFILER_NATIVE_PREFIX` the program
  needs no `sp_init()` either. The C halves are `sp_profiler_finalize_to_buffer()` and
  `sp_write_merged_profile()`; a build without HDF5 keeps writing one file per rank.

- Native regions are collected by themselves. The C/C++ default context starts on its first
  region when `SCOPE_PROFILER_NATIVE_PREFIX` is set (rank from `SCOPE_PROFILER_NATIVE_RANK` or
  the MPI launcher) and writes at exit, so a program needs no `sp_init()`. A Python run sets it
  at `setup()` and calls the new `sp_handoff()` of every loaded library at `finalize()`, so a
  Python application calling instrumented C or C++ code (ctypes, pybind11, nanobind) gets one
  file with both languages without `sp_init()`, `sp_finalize()`, `native_traces=` or
  `scope-profiler import-native`. `setup(native_regions=False)` turns it off.

- `scope_profiler.system_monitor.SystemMonitor`: the machine's CPU (total and per core), this
  process's CPU and memory, the system memory and the load of an NVIDIA GPU (NVML) or the MLX
  memory on Apple silicon in one `sample()`, for a live dashboard or a log; the `system-monitor`
  and `nvml` extras bring psutil and nvidia-ml-py, and each reading is optional. picnic's GUI
  system panel uses it.

- `call_spread` separates the spread of a region's calls from the load
  imbalance of the ranks: the longest call over the mean call, as a
  percentage (`MPIRegion.call_spread`/`call_spread_pct`, the `call spread [%]`
  column of `inspect`/`report`, `--sort call_spread`, `diff --metric
  call_spread` and the `call_spread`/`call_spread_pct` keys of
  `results.summary()`). The existing `imbalance` column keeps its documented
  MPI meaning - the slowest rank's total over the mean rank total - so a
  first, much slower call or calls of different sizes no longer reads as a
  straggler rank (#399).

- Each rank's placement is recorded in the profile: CPU affinity
  (`os.sched_getaffinity`), the NUMA node(s) of those CPUs and how many the
  host has, and the host name at `metadata_detail="full"` (a minimal run keeps
  a host index, since it names no machine). `inspect` groups the ranks by host
  and NUMA node and warns when the ranks of one host sit on fewer NUMA nodes
  than it has while others are idle, or when several ranks share a CPU; the
  records are `results.rank_placement`. The node count now comes from the same
  single collective that gathers the placement (#400).

- `region(..., collective=comm)` splits the wait before an MPI collective
  from the collective itself: entering the region first calls
  `comm.Barrier()` inside a region named `<name>.wait`, then times the body as
  `<name>`, so `inspect` shows the time a rank spent waiting for the slowest
  one next to the work. Opt-in and off by default, because the extra barrier
  is a synchronisation the program would not otherwise do; a
  `ProfiledMPIComm` is unwrapped so the barrier is not recorded twice, and it
  composes with `work=`. The MPI guide has an example (#401).

- `session(..., reuse_active=True)` joins a run that is already set up and not finalized (for
  example under `scope-profiler run`) instead of raising; the joined block records into that
  run and leaves its finalization to it. Without such a run it is an ordinary session.
- Tests of a downstream app instrumented like GVEC (`tests/test_downstream_app.py`, and
  `tests/check_downstream_mpi.py` on three ranks in the MPI job): repeated, failing and joined
  runs, `scope-profiler run`, threads and a Fortran kernel in the same process.

- `work=` and `work_unit=` on `sp.profile` (a number, or a callable of the decorated
  function's arguments) and on `sp.region` (a number), also through `sp.library`: only that
  region's calls report the work, and only when they are recorded, so a library can declare it
  at no cost while its opt-in tag is off; in `aggregation_mode` it is skipped instead of
  raising.
- `scope-profiler site init` scaffolds a code's Profiling section: `profiling/profiling.yaml`,
  `profiling/fetch_data.sh`, an example case and its jobs case file, the generated directories
  in `docs/.gitignore` and a `profiling` Makefile target, without overwriting a file; it prints
  the sidebar, workflow, npm and Python snippets it cannot edit safely.
- Facts about a run as columns of a catalogue's runs table: a run's `info` in the manifest, the
  `info` of a profiling job's launch (`[[launch]] info = {...}`, with `{ntasks}`, `{nodes}`,
  `{launch_id}` and `{label}` filled in), and with a case's `columns` the keys picked from
  these and from the `run_metadata.json` the program wrote (`application_metadata`), which is
  published only for the keys listed. Unlike a launch's `metadata`, `info` does not name the run.
- `scope-profiler import-native --work-unit PATTERN=UNIT` (repeatable, fnmatch on region
  names, the first match wins) gives the work `sp_work()` reported in native regions a unit,
  the same `work_unit` the Python API writes; with `--merge` only the imported regions get it.
- A catalogue case whose `executions` pattern matches nothing yet (a profiling case before its
  first upload) gets a page saying it has no runs yet, with its description, tags and code,
  listed as such on the index; `site --check` warns instead of failing. A `runs` path that
  matches nothing is still an error.

- Hot loops in C and C++: detail levels (`SP_PROFILE_SCOPE_L(3, ...)`, compiled out above
  `SP_PROFILE_LEVEL`, default 1), opt-in tags (`SP_PROFILE_SCOPE_TAG`, `sp_region_tagged`,
  `sp_enable_tag`, and `SCOPE_PROFILER_ENABLE_TAGS` as for Python), one region on or off
  (`sp_set_region_enabled`), pauses (`sp::Pause`, `SP_PROFILE_PAUSE()`, `sp_pause`/`sp_resume`)
  and timeline sampling (`sp_set_region_sampling`: one call in n kept as an event, or none, with
  exact statistics for every call). A switched-off region costs about 1 ns and reads no clock.
- The C++ macros look a region up once per call site and profiler instead of on every pass
  (158 ns to about 45 ns per scope with 50 regions registered); `SP_PROFILE_SCOPE_DYNAMIC` keeps
  the lookup for names built at run time.
- Native regions are timed with the CPU's cycle counter where it is invariant (x86-64,
  AArch64) and converted to the OS clock on output (about 35 ns per begin/end pair instead of
  65 ns); `SCOPE_PROFILER_NATIVE_CLOCK=os` or `SP_NO_TSC` keeps the OS clock.
- The native profiler measures its own cost per begin/end pair and stores it
  (`profiler_overhead_ns`); `inspect` estimates the profiler's share of the run and flags
  regions too short or too frequent to time accurately.
- Trace format version 4 (C API) adds each region's tag, exact statistics and that cost;
  versions 1 to 3 stay readable. HDF5 files gain an optional `call_counts` column for regions
  that kept fewer events than calls, and the C HDF5 output stores region tags.

- Thread-safe native profiling, for regions inside OpenMP loops and on any thread: the C and
  C++ APIs record every thread into its own lane without a lock (pthreads, `std::thread`,
  OpenMP), and the Fortran module does the same for OpenMP threads (`threadprivate` lanes, a
  critical section only for registration). Trace format version 5 and the C HDF5 output carry
  a thread table and the thread of each call, which the import turns into
  `results.threads` and the regions' `thread_ids`, so load imbalance across threads shows per
  region. New calls: `sp_set_thread_name`, `sp_thread_index` (C and Fortran),
  `sp_profiler_num_threads` and `sp_num_threads`. Pauses are per thread, the line sampler
  samples every thread, and the Fortran module now writes the exact statistics of each region.
  `ThreadInfo.cpu_time` is None where the CPU time is unknown.

- `current_timings` also returns each region's `exclusive` time (its own, without the regions
  called inside it), so a live view can stack the regions into a breakdown of each step. In
  `aggregation_mode` it comes from the running aggregates at a constant cost per read;
  otherwise it is rebuilt from the buffered calls, and is None where they do not nest.

### Fixed

- The `profiling/fetch_data.sh` that `scope-profiler site init` writes no longer fails without
  network and no longer deletes the runs fetched before: it warns and keeps them, so the docs
  still build. The `profiling` Makefile target is now phony; next to the folder `profiling/`,
  `make profiling` said "up to date" and did nothing.
- The TUI's LIKWID view shows one column per CPU; it had exchanged the counters and the CPUs.
- Line samples resolved with `llvm-symbolizer` name the source line; they had its column.
- The speedup, weak-scaling and efficiency plots accept `ranks` as a single number, as documented.

## 0.9.0 - 2026-12-01
### Added

- Reports and catalogue pages show the new analyses: an **MPI waits and what-if** section on a
  multi-rank MPI run (waiting against transfer, who the others waited for, what speeding up
  each region saves), a **Scaling model** section on a comparison of three or more run sizes,
  and a **Time per unit of work** chart when regions report work. `plot durations --metrics
  per_work` draws the same chart.
- Guide "Where to optimise": time per unit of work, scaling models, MPI waits and what-if,
  each on a small run.
- Time per unit of work from native code: `sp_work(amount)` in C (`sp::work` in C++,
  `sp_profiler_work` for an explicit context) and `sp_work(id, amount)` in Fortran report the
  work of the open call. Trace format version 3 carries it (8 bytes per call, only for the
  regions that report it; versions 1 and 2 stay readable), the C HDF5 output stores it as
  per-call metadata, and `import-native` and `finalize(native_traces=...)` keep it.
  `import-timers --work SECTION=N` gives a code's flat timers the work per call, stored in a
  new optional `aggregate_work` column of the aggregate layout.
- MCP tools `what_if`, `mpi_waits` and `scaling_model`, thin wrappers over the analyses of the
  same names, so an agent picks its next target by the whole run's predicted saving.
- `scope-profiler what-if` (`scope_profiler.what_if`) predicts how much the whole run saves
  when a region is made faster (or removed), by replaying every rank's recorded timeline with
  its MPI dependencies (collectives, roots, late senders); next to the naive estimate, it
  shows when the others set the pace and a speed-up saves nothing. `(MPI transfer)` tries a
  faster network.
- `scope-profiler waits` (`scope_profiler.mpi_waits`) splits each rank's MPI time into
  waiting for a late partner and transfer, and charges the waiting to the rank that arrived
  last and the innermost region it was in: collectives are matched across ranks by
  communicator and order, blocking receives and the waits of `irecv`s with their sends (late
  sender), and the clocks of different nodes are aligned on the exits of barriers and
  allreduces.
- `scope-profiler scaling-model` (`scope_profiler.scaling_model`) fits each region's time over
  the run size of a scaling series with one Extra-P-style term, `c0 + c1 * p^i * log2(p)^j`,
  chosen by leave-one-out prediction error, and reports the predicted time at larger runs,
  Amdahl's serial fraction, the run size at which another region takes over as the most
  expensive, and the one at which the whole run's parallel efficiency falls below 50 %.
- Time per unit of work: `sp.work(amount, unit)` (per-call `work` and `work_unit` metadata)
  gives a region a total work and a time per unit of it, shown as the `work` and
  `time/work [s]` columns of `inspect` and the summary, sortable with `--sort per_work`,
  compared with `diff --metric per_work`, and available as `MPIRegion.work_totals` and
  `time_per_work`; runs of different sizes and different codes compare per particle-step or
  cell-update rather than per call.
- `scope-profiler import-timers` (`scope_profiler.flat_timers`) reads the flat timer reports
  a code prints - per-section totals and call counts, one file per rank, in blocks per
  iteration - into an aggregate HDF5 profile, so `inspect`, `diff`, `check`, `report` and the
  scaling charts compare that code's runs; `--from-iteration` leaves out a warm-up.
- `plot speedup --loglog` (and `loglog=True` in `plot_speedup`) draws the speedup on base-2
  log-log axes with ticks at powers of two, so that ideal scaling is the diagonal and runs over
  a wide range of resources stay readable; `export plot-data --loglog` records it in the JSON,
  and the HTML report's speedup chart has a "log-log" button that switches to it.
- Catalogues (`scope-profiler site`): runs named by their parallelism and variant when their
  file names say nothing or repeat (`np4`, `np4 x 2 threads`, `np4 · cupy`), scaling charts per
  variant, executions on different machines kept apart (a line per run and machine over time,
  comparisons within one machine), runs that got slower or faster than in the previous
  execution on the same machine flagged (`regression`, 0.1 by default), and failed runs of a
  profiling job listed with their job state.
- Profiling jobs: a `prepare` command run once before the first launch (e.g. a build), recorded
  in the case metadata; placeholders (`{run_dir}`, `{ntasks}`, ...) in `env`, `setup` and
  `#SBATCH` values; `redact=True` (and stores marked `public`) replaces host names and private
  paths in the packaged metadata; `after_push` commands of a store (e.g. to rebuild the docs
  that show the results); runs that left no output listed as failed in `case_metadata.json`
  with their state and the end of their output.
- `scope-profiler jobs check DIR` checks a results repository (metadata, missing runs,
  profiles that do not open, file sizes) and `scope-profiler jobs prune DIR --keep N` removes
  all but the newest executions of every case.

- `scope-profiler site --section NAME` writes a catalogue into a section of any
  Astro/Starlight site (`src/content/docs/NAME`, `public/NAME`), such as a "Profiling"
  section of a code's documentation, instead of only into `catalogue/` of a site of its own.
- A results repository shared by several codes: `path` of the `[store]` table
  (`GitResultsStore(path=...)`, `jobs upload --path`) puts the uploaded case folders into a
  directory such as `mycode/{label}`.
- `scope-profiler site` reads the case folders that `scope-profiler jobs` uploads as executions
  of a case (`executions: {path: "<label>/{execution}/run*/profiling_data.h5"}`), with the date,
  commit, branch and cluster from `case_metadata.json` and each run named by its ranks.

### Changed

- The Astro components that draw the catalogue pages ship with scope-profiler and
  `scope-profiler site` copies them into `src/components/scope-profiler/` of the site, so the
  pages and their components always match; a site no longer keeps its own copy in
  `src/components/report/`. It prints a note when the site's `package.json` lacks the npm
  packages the components import.

## 0.8.0 - 2026-11-16

### Added

- **Profiling jobs for any program (`scope_profiler.jobs`, `scope-profiler
  jobs`).** A `ProfilingCase` (in Python or a TOML file) runs a command at
  several rank counts, as SLURM batch jobs where `sbatch` exists and as local
  bash scripts otherwise, then packages every run as soon as its job
  finishes: the profiles, files a post-processing command wrote, and
  `case_metadata.json`/`run_metadata.json` with the git state, environment,
  job script and final SLURM state. Cluster presets (`#SBATCH` pragmas,
  module setup, node hardware, detection) come from TOML files in
  `$SCOPE_PROFILER_CLUSTERS`; `--upload` pushes each package to a git results
  repository; `scope-profiler jobs sweep` runs many cases from one process.
  No new dependency: `sbatch`, `squeue` and `sacct` are called directly. See
  the "Profiling jobs" guide and `examples/jobs`.
- `sp.library("mylib")` registers a library's opt-in tag and returns its profiler, whose
  `profile` decorator and `region` name the regions `mylib.<name>` and tag them `mylib`
  (`@prof.profile("solve")`, `with prof.region("assemble"):`).
- `scope_profiler.testing`: `assert_opt_in_tag(tag, run, expected)` checks in one test that a
  library's regions are off by default, recorded once the tag is enabled, and that the package
  declares the entry point; `recorded_region_names(run, **setup_kwargs)` and `fresh_profiler()`
  help with the other tests, and the pytest plugin provides `fresh_profiler` as a fixture.
- NVTX ranges (`use_nvtx`) fall back to CuPy's bundled `cupy.cuda.nvtx` when the `nvtx` package
  is not installed.
- `scope-profiler tags` lists the opt-in tags of the installed packages and the regions behind
  each (`--json` for a JSON document). It imports the modules a library declares in the
  `scope_profiler.opt_in_tags` entry-point group, and any named with `--import MODULE`.
  `sp.opt_in_tags()` returns the same map in Python.
- `--top N` for `scope-profiler inspect`, `diff` and `check`: print only the first `N` regions of
  the table (in `--sort` order; for `check` the largest changes, while every region is still
  checked), so a run with many regions gives a short answer.
- `scope-profiler diff` and `check` print the whole-run comparison above the table, e.g.
  `Overall: b is 1.25x faster than a (-20%, -2 s)`. `scope_profiler.diff.overall_change` computes
  it; the MCP `compare_profiles` tool now uses it for its `overall` field.
- `suppress_notes` for `session()` and `finalize()`, and `--suppress-notes` for
  `scope-profiler run`, leave the "Info" box out of the printed summary.
- `--json` for `scope-profiler inspect`, `diff` and `check`: the same payloads as the MCP
  `inspect_profile` and `compare_profiles` tools (`check` adds its verdict and keeps the exit
  code), for scripts and coding agents without the MCP server.
- Repeated runs in `scope-profiler diff` and `check`: either side can be a glob of runs of the same
  case (`'base_*.h5' 'cand_*.h5'`). Regions and the total time are compared by their means, with a
  noise band of two standard errors of the difference; changes within it are marked `~`, are not
  `check` violations and are not listed as MCP `compare_profiles` regressions or improvements
  (which now takes lists of paths too). `benchmark compare` also keeps a candidate only when its
  speedup exceeds the noise of the repeated runs (`noise_seconds`, `significant`).

### Fixed

- `scope-profiler run` records the `scope_profiler.session` root region like `session()` does, so
  the summary shows the `% session` column.
- `tabulate>=0.10.0` is required; older versions fail on `preserve_whitespace`.
- The profiling jobs no longer call `socket.getfqdn()`, whose reverse DNS lookup stalled for about
  30 s per launch on hosts without it (`submit_host` is now the short hostname).
- `AGENTS.md`, which the README, the examples page and the MCP guide link to for the measured
  benchmark workflow, did not exist; it now describes the development setup and the
  benchmark-change-compare loop, and the agent workflow example points to it instead of a missing
  `CLAUDE.md`.
- `import scope_profiler` works on Pyodide, whose `time` has no `thread_time_ns`; the process
  clock stands in for it there.

## 0.7.5 - 2026-10-22

### Added

- `sp.reset()`, for test suites: it forgets the configuration and what was recorded but keeps the
  instrumentation, so a library's `@sp.profile` functions record again after the next `setup()`.
  Before, the private `ProfileManager._reset()` dropped them for good, and calling one before the
  next `setup()` raised `AttributeError`.
- Opt-in region tags, so a library can ship its own instrumentation switched off by default:
  it calls `sp.register_opt_in_tag("mylib")` and tags its regions (`region`, `profile`,
  `define_region` and `instrument` take `tags=`). A run records them only when it enables the
  tag, with `enable_tags` (a `setup()`/`session()` setting, `ProfilingOptions` field and TOML
  key), the `SCOPE_PROFILER_ENABLE_TAGS` environment variable or `scope-profiler run
  --enable-tag`; `"*"` enables every opt-in tag.
- The user guide pages that run in Python or the CLI are Jupyter notebooks
  (`notebooks/guides/`), executed on every docs build like the tutorials, which moved to
  `notebooks/tutorials/`. All of them are served under `/guide/`; the old `/tutorials/<name>/`
  addresses redirect. A new tutorial covers reports, comparisons and regression gates.
- C API: line-level sampling of regions (`sp_start_sampling()` or
  `SCOPE_PROFILER_SAMPLE_HZ`), written to `.sps` files, and
  `scope-profiler native-lines` to show the hottest source lines per region.
- `scope-profiler site` writes the pages and chart data of a profiling catalogue
  into an Astro/Starlight project from a YAML manifest listing the runs of each
  case. Its run and case pages show everything `scope-profiler report` does
  (headline numbers and findings, hotspots, the region table with its call tree
  and per-region detail, load balance and rank matrix, line profiles, hardware
  counters, comparison tables, and the charts), as MDX pages plus JSON data
  files drawn by components, linked under the site's `base` path. It is the
  engine of the `scope-profiler-catalog` template for catalogue websites. New
  `site` extra (PyYAML, also part of `pproc`).
- Catalogue pages: a case page lets the reader pick the two runs to compare (a
  scaling study can have hundreds), with the comparison computed in the browser from a
  compact dataset; the sidebar lists a case once instead of every run; charts have linear,
  log2 and log10 axis scales, a "stack children" checkbox on a run's durations chart, and
  the rank imbalance and rank heatmap charts over the compared runs; "every run against
  the baseline" is off by default.
- Catalogue pages: scripts and parameter files can be attached to a run (`files`, under a run or
  a case), shown with syntax highlighting and offered for download; a case's `info` is shown as
  metadata instead of a table of its own; the axis scales sit at their axes.
- `scope_profiler.report_model`: what a report says (findings, hotspots, tables,
  comparisons, chart panels) as plain data, shared by the HTML report and the
  catalogue pages; the HTML report is unchanged.
- `scope-profiler site`: a case can list `executions` (a nightly job's runs); the case page is the
  latest one, with a table of the executions and a trend chart of each run's wall time.
- `scope-profiler site`: `executions` can be found by a pattern (`path: data/{execution}/np*.h5`,
  with an optional `meta.yml` per execution); runs and cases take `images` (shown as a gallery
  with a lightbox) and cases take `code` (files and links shown at the bottom of the page).
- `scope-profiler catalogue` writes an index page linking several HTML reports.
- Fortran API: optional `stat`/`errmsg` error outputs, recoverable allocation
  and output failures, `sp_flush` snapshots, handle-preserving `sp_reset`,
  and on-demand completed-call statistics through `sp_get_region_stats`.
- Fortran regions accept optional source files and line numbers, written in
  native trace format v2 and preserved by HDF5 conversion.
- `metadata_detail` setting: `"minimal"` (the default) records only versions,
  platform, CPU model and thread/rank counts, and stores source files relative
  to the working directory (outside it, relative to the `sys.path` entry they
  were imported from). `"full"` opts into the
  user name, host name, working directory, loaded modules, environment
  variables (`PATH`, `VIRTUAL_ENV`, ...), `SLURM_*` variables and absolute
  source paths. **Previously all of that was recorded by default.**
- Line profiles store the source lines of each profiled function, so the HTML
  report shows the code without the source file, on any machine. scope-profiler's
  own frames are no longer recorded in line profiles.
- The "Run metadata" guide now lists what a profiling file can identify about
  its author and machine, and where it flows into exports.
- HTML report: MPI runs get a **Load balance** table (per-rank own time,
  slowest rank, imbalance and excess per region) and a **Rank comparison**
  matrix coloring each rank against the region mean. Every chart has an
  **Open in new tab** button.
- `scope-profiler report` with several files writes a comparison report --
  runs, the largest own-time improvements and regressions, and a durations
  table matched by call path - plus a full report per run, linked from it.
  `--no-individual-reports` (`individual_reports=False`) skips those.
- HTML report: a comparison of runs that differ in ranks or threads gets a
  **Weak scaling** chart next to **Speedup** - each region's weak-scaling
  efficiency, the smallest run's mean call duration over each run's, against
  an ideal of 1. A profile does not record the problem size, so
  `scope-profiler report --scaling {strong,weak,both}`
  (`create_html_report(..., scaling=...)`) says which study the runs are:
  `strong` (same total problem size) keeps the speedup, `weak` (same problem
  size per rank or core) the weak-scaling chart, and `both`, the default,
  shows the speedup open and the weak-scaling chart collapsed.
- Speedup x-axis choice (#301): `scope-profiler report --speedup-x
  {auto,ranks,nodes,threads,cores}` (`create_html_report(speedup_x=...)`) picks
  the comparison report's speedup axis - MPI ranks, nodes, OpenMP threads or
  ranks × threads. `auto`, the default, uses MPI ranks whenever they change
  (previously ranks × threads when threads changed too), and threads when only
  they change. A named axis that
  some run did not record is an error naming those runs. Buttons on the chart
  switch it to every other axis the runs differ in. `plot_speedup`,
  `scope-profiler plot --x` and the MCP `plot_profile` tool (new `x_field`)
  accept `num_nodes`.
- Run metadata records `num_nodes`, the number of distinct hosts the ranks ran
  on, at the minimal detail level: 1 without MPI, and under MPI one
  `allgather` of host names in `finalize()`. `ProfilingResults.num_nodes`
  reads it, answering 1 for single-rank files written before it existed and
  None for older multi-rank ones.

### Changed

- A decorated function whose region is disabled (before `setup()`, or behind an opt-in tag that is
  off) calls straight through: it skips `metadata` and no longer starts recursive tracing.
- `register_opt_in_tag()` also re-resolves the regions and decorated functions that already exist,
  so a library may call it after its own imports.
- `sp.profile` keeps the decorated function's signature for type checkers, and `with sp.region(...)`
  type-checks (`BaseProfileRegion` declares `__enter__`/`__exit__`).
- `import scope_profiler` no longer imports h5py or `importlib.metadata`, about half its import
  time on top of NumPy.
- The docs no longer claim that disabled instrumentation costs nothing: it costs one Python call.
- The `pproc` extra takes any `maxplotlibx >= 0.1.9` instead of pinning 0.1.9.
- The documentation site moved from Sphinx to Astro + Starlight with the shared
  [starlight-theme](https://github.com/max-models/starlight-theme): the pages
  are Markdown/MDX in `docs/src/content/docs/`, the tutorials Jupyter
  notebooks (`tutorials/*.ipynb`, formerly `.qmd`) executed at build time, and
  the API reference generated from the docstrings. Page URLs drop `.html`
  (`guide/plot_cli.html` is now `guide/plot-cli/`); the old URLs redirect.
  `make docs-build` builds it, and `docs/Makefile` is gone.
- Report generation benchmark (`benchmarks/report.toml`, five synthetic
  profile shapes up to 1550 nested regions and a two-run comparison) and
  `slow` tests holding each shape to a time and size limit, plus a check that
  ten times the regions costs about ten times the time. Stacked region
  durations fill in only the segments each bar has: a 1550-region report is
  about 40% faster.
- HTML report rendering: the timeline draws its lanes on a categorical axis
  (1000 regions: 3.6 s to 0.6 s in Chrome), each chart is drawn once on load
  instead of twice, and a chart in a collapsed panel is drawn when the panel
  opens.
- HTML report styling: a flat theme with each section, the header and every
  chart in an outlined white box on a grey page, the headline numbers as small
  cards and the contents as link buttons.
- HTML report: a single run's region durations chart comes first and starts
  unfolded, above the timeline.
- HTML report: the region filter bar leads the page and stays at the top
  while scrolling, in single-run and comparison reports. It adds a **Regions**
  slider, keeping the N regions with the most time (opening on 500 when there
  are more), and a **Depth** slider, hiding regions nested deeper than the
  chosen number of levels; both limit every chart and table to the same
  regions, and the timeline also hides the deeper calls. Gantt JSON data
  gives each interval its call `depth` (when the rank's calls nest), and the
  Gantt data export no longer fails for a region missing from a selected rank.
- Stacked region durations export a child segment only under the bars it
  belongs to: a profile of 1550 nested regions wrote 2.3 million rows, and its
  report shrank from 313 MB to 7.2 MB.
- HTML report: the summary at the top is now a row of headline numbers and a
  findings list, and **Hotspots** (formerly **Hot spots**) now ranks the
  leaves of the call tree, per call path, with the path each sits on. Line profiles moved
  into the region table: clicking a region's row shows its functions' source,
  syntax-highlighted and summed over ranks, with the hottest line highlighted, in a scrolling box that opens at that
  line. Clicking a chart no longer scrolls the page
  to the table; it offers a **Show in table** jump instead.
- `scope-profiler report -o/--output` defaults to `report.html`.
- HTML report: the ranked list of the most expensive regions, briefly called
  **Bottlenecks** during development, is named **Hotspots** throughout - its
  heading, the "Top hotspot" headline and "largest hotspot" finding, section
  anchors (`#<run>-hotspots`) and CSS classes (`.hotspots`, `.hotspot`,
  `.hs-*`).
- Plots of a single-rank run no longer label regions and titles with
  `(rank 0)`: Gantt lanes, flame, call-graph, heatmap, imbalance, roofline,
  LIKWID and perf-event labels and hovers, and the report's timeline. Gantt,
  flame and roofline plot data gain an optional `file_ranks` field so the
  `@scope-profiler/plotly` builders do the same.
- HTML report: the flame graph, flame chart and duration-over-time chart are
  no longer embedded; `scope-profiler plot` still draws them.
- Comparing runs with different MPI rank or OpenMP thread counts adds a
  **Speedup** chart, a threads column when thread counts differ, and compares
  durations per rank rather than summed over ranks.
- A multi-file report no longer repeats each run's tables and per-run charts;
  those are in the individual reports.

### Fixed

- Summary: a recursive row's total sums only the outermost calls, so it no longer
  exceeds the time of its caller, and the regions called from a recursive
  function are no longer marked with the recursive symbol (#313).
- HTML report: a single-run report shows the **Region durations** chart
  again, collapsed below the timeline. Each bar splits the region's total into
  its own time and the regions it calls directly; aggregated profiles, which
  record no call nesting, get plain bars, open since they have no timeline.
- Fortran recursion-limit overflow no longer writes uninitialized records or
  closes outer invocations. Long names now resolve consistently after
  truncation, and finalization retains completed recursive children when an
  outer call remains open.

## 0.7.0 - 2026-09-15

### Fixed

- `--metrics` with more than one statistic kept only the last one. Every
  metric was plotted by its own `plot_durations` call, and each was handed the
  same `durations_data.json` path and the same image path, so each overwrote
  what the one before it had written. The metrics are now rendered in one
  call, which exports all of them and gives each figure its own
  `durations_plot_<metric>.png`.
- The HDF5 guide now identifies schema 3 as the current Python output schema,
  and a test keeps the documented HDF5, JSON, and native format versions tied
  to their implementation constants.
- Platform-independent perf-event tests no longer depend on the host being
  Linux, and the native-import test invokes the active Python interpreter
  instead of assuming a `python` command exists.
- Reading a profile written by a newer schema silently reported zero regions.
  Both the full and the summary-only reader tested the schema version for
  equality with 2 rather than a lower bound, so any later schema fell through
  to the pre-columnar layout, which finds nothing.
- `hdf5_chunk_size` now applies to every dataset in the file. It reached only
  the four event columns; the eleven `rank_region_index` and `region_table`
  datasets kept h5py's default guess of 1024 elements whatever was configured.
- `call_graph()` returned a single collapsed node for any profile written by
  the C or Fortran API, or imported from one. Native output records no parent
  links, but the writer stored a full `call_ids`/`parent_ids` column of `-1`
  rather than omitting it; the reader took that at face value, every call
  collided on id `-1`, and the graph degenerated. Those columns are now
  written only by a run that actually numbered its calls - as
  `gpu_durations` and the thread/task lanes already were - so the reader
  falls back to reconstructing the nesting from the timestamps, which
  `call_stack()` was doing correctly all along. Native profiles also halve in
  size, having stored two int64 columns per event that carried nothing.

### Changed

- `scope-profiler run` now activates explicit regions by default. Recursive
  Python-call tracing is opt-in with `--recursive`; `--all` implies recursive
  tracing and additionally includes dependencies and the standard library.
- **HDF5 schema 3.** A region's calls are stored as the gap since its previous
  call and the duration of each call, rather than two absolute nanosecond
  timestamps: `events/start_deltas` and `events/durations` replace
  `events/start_times` and `events/end_times`. The information is identical
  and the round trip is exact - the first value of each run is absolute --
  but the magnitudes drop from ~60 bits to ~15, which is most of what makes
  compression effective: 290 KiB to 74 KiB on a 100,000-event profile at the
  same gzip level. Each run is encoded independently, so a rank still writes
  the events it owns without needing any other rank's data and the parallel
  HDF5 writer stays a plain per-rank slice write. Schema 1 and 2 files
  continue to read.
- A finished profile is repacked when it is published, storing small datasets
  contiguously. HDF5 allocates a full chunk and a chunk-index B-tree for a
  growable dataset as soon as its first element is written, and never returns
  freed space to the file, so a one-region run spent 193 KiB to hold 0.4 KiB
  of data; it is now 17 KiB. Files large enough for the overhead not to matter
  are left alone.

### Added

- `define_region()` creates reusable handles that follow configuration changes;
  `setup()` now returns a run handle, `last_results()` exposes the most recent
  requested in-memory result, and `output=` provides direct HDF5/JSON/HTML or
  in-memory output selection. Active setup replacement now requires
  `replace=True`.
- `metadata(**values)` attaches nested, scoped dictionaries to individual
  recorded calls and preserves them through HDF5 and JSON round trips.
- `setup(auto_finalize=True)` can finalize a script at normal interpreter
  exit, and `session()` can now decorate an application entry point as well as
  serving as a context manager. Explicit finalization cancels the exit hook.
- `is_configured()` and `is_active()` expose profiler lifecycle state, while
  `registered_regions()` and `recorded_regions()` distinguish known
  instrumentation points from regions that have collected calls. All four are
  also available from the package root.
- **A drag-and-drop "try it" page.** The `docs/source/guide/try_it.qmd` guide
  page renders any `scope-profiler export plot-data --format json` file in the
  browser, with no build step and nothing uploaded anywhere: drop the files
  onto the page and `@scope-profiler/plotly`'s `buildFigure` dispatches each
  one to its figure by the `plot` field it carries. It is the smallest
  possible version of the recipe in the `dashboard` guide.
- **A baseline/candidate comparison chart in `scope-profiler report`.** A
  report built from exactly two profiles now includes a "Change" chart: one
  signed bar per region, the percent change in total duration from the first
  run to the second, for the regions both recorded. `plot_durations()`'s
  grouped bars already answer "where did each run spend its time?"; this
  answers "what changed?" without a viewer subtracting two bars by eye - the
  reading the optimization workflow in `AGENTS.md` needs to tell a real
  speedup from noise.
- **`export plot-data --format parquet`.** Every tabular exporter (`gantt`,
  `durations`, `callgraph`, `flame_chart`, `flame_graph`, `histogram`,
  `density`, `imbalance`, `rank_heatmap`, `likwid`, `roofline`, and the
  `speedup`/`weak_scaling`/`scaling_efficiency` family) joins `csv` and `json`
  with a columnar Parquet file, for a typed load into pandas, polars, or
  DuckDB without parsing delimited text. `region_statistics.json` stays JSON
  regardless of `--format`: it is a nested per-region document, not a table.
  Requires a Parquet engine (`pip install "scope-profiler[pproc]"`, which now
  pulls in `pyarrow`, or `pip install pyarrow` directly).
- `buildComparisonFigure`'s side-by-side reading (the default, without
  `comparison: "percent" | "absolute"`) now compares every run in a
  `region_statistics` document by default, matching
  `buildRegionSummaryFigure`. It previously defaulted to only the first two
  runs (`options.files ?? [0, 1]`), so a payload with three or more runs
  silently dropped everything past the second unless a caller listed every
  index by hand.
- **Weak-scaling efficiency.** `plot_weak_scaling_efficiency()` (and
  `scope-profiler plot weak_scaling_efficiency`) plots baseline runtime over
  runtime at each scale, against a flat ideal of 1.0. This is the reading a
  weak-scaling study needs, and the existing `plot_scaling_efficiency` is not
  it: that one divides by an ideal speedup proportional to the rank count,
  which is right for a fixed problem size and reports a near-zero efficiency
  that means nothing when the problem grows with the machine. Pass
  `work_per_rank` - one value per file, in any unit - to have the runs
  checked for the constant work per rank the plot assumes, rather than
  silently comparing runs that did different amounts of it. The npm package
  builds it as `buildWeakScalingEfficiencyFigure`.
- `plot_durations()` takes `metrics=[...]` for several statistics in one call.
  Each still gets its own figure, but they share one data export with the
  metric named per row, so a single JSON can back a chart whose metric the
  viewer switches.
- `first` and `last` join `avg`/`min`/`max`/`total` as duration metrics, in
  `plot_durations()` and `--metrics`: the chronologically first and last
  call's duration, which separate one-off warmup - JIT, allocation, the first
  device transfer - from steady state. `write_region_statistics_json` already
  reported both; now they can be plotted.
- `export_flamegraph_svg()` and `scope-profiler export flamegraph` render the
  reconstructed call tree to a standalone SVG through
  [flameprof](https://pypi.org/project/flameprof/) (added to the `pproc`
  extra): the aggregated flame graph as a self-contained document with no
  JavaScript, for a static site or a report. It carries a `viewBox` rather
  than flameprof's fixed pixel width, so a page can inline it - which is also
  the only way the per-frame tooltips survive - and scale it; `--fixed-width`
  keeps the standalone form.
- The npm package takes a `theme`: `"light"`, `"dark"`, or your own tokens,
  per build call or once through `setTheme()`. It colours text, gridlines, the
  hover surface and the dashed ideal lines. The default `auto` is what every
  figure did before - no text colour, a grey grid that reads on any
  background - so nothing changes for a page that does not ask.
- `buildComparisonFigure` puts two runs of a `region_statistics` document side
  by side over the regions both recorded, vertically and without a top-N cap:
  the "what changed between these two runs?" reading of
  `buildRegionSummaryFigure`, which grew `files`, `orientation`,
  `commonRegionsOnly` and short metric names (`total`, `avg`, …) to serve it.
- CI now runs the ordinary test suite on every supported Python version
  (3.10--3.14) and adds a native macOS job for portable functionality. The
  macOS environment includes Open MPI and mpi4py so it also exercises the
  lazy MPI initialization contract.
- Immutable compatibility fixtures cover HDF5 schemas 1--3, JSON profile v1,
  and native trace v1/v2, so reader compatibility is checked against committed
  fixed representative bytes rather than only files emitted by the current
  writer.
- `examples/benchmark_io.py` reports storage alongside its timings: the merged
  file in bytes per recorded event, written plain and again through
  `hdf5_compression="auto"`, with what the filter costs to write and to read.
  `--figure` draws bytes-per-event against run size, showing the fixed cost
  amortising away and the point at which automatic compression starts
  applying. It also writes through the real publication path now, so the sizes
  it reports are the ones a user gets.
- `examples/benchmark_overhead.py` covers the `track_threads` and
  `track_async` modes, so its figure and the budgets in `test_overhead.py`
  describe the same set of region types.
- Overhead and file-size analysis is now measured by the test suite, not only
  by the benchmark scripts. `test_overhead_io.py` budgets what `finalize()`
  spends writing a profile and what post-processing spends reading one back
  --- including the publication pass, automatic compression, summary-only
  reads and the timestamp codec --- and joins `test_overhead.py` under the
  `overhead` marker that CI already runs in an isolated job.
  `test_storage_size.py` covers bytes per event, the fixed floor, and how both
  scale with events, ranks and regions; file size is deterministic, so its
  budgets are tight rather than an order of magnitude clear. Alongside the
  absolute budgets each module asserts _scaling_ --- a ratio between the same
  measurement at two sizes --- which is what catches a change in the shape of
  a cost rather than only one large enough to blow a budget.
- `hdf5_compression="auto"` compresses a run's event columns only once it is
  large enough for the saving to repay the write CPU, and leaves small
  profiles uncompressed. With the schema-3 encoding above, a 100,000-event
  profile drops from 3313 KiB to 142 KiB (23x) for about 12 ms of extra write
  time.
- `session()`, `region()`, `profile`, `setup()` and `finalize()` are
  importable from the package root, so everyday instrumentation needs no class
  name: `with sp.region("solve"):`. They are the `ProfileManager` class
  methods themselves, acting on the same process-wide manager, not wrappers.
- `ProfileManager.region()` is the new name for `profile_region()`, which it
  describes better --- it gets or creates a region rather than profiling one.
  `profile_region` remains available as an alias for existing instrumentation;
  the two are the same object.
- `load()` reads a profile back whatever format it is in, choosing by the
  file's contents rather than its name, so a JSON profile under a `.h5` name
  still opens. `sniff_profile_format()` exposes that detection on its own, and
  `read_h5()`/`read_json()`/`read_profile()` remain for a known format. An
  HTML report is refused with an explanation rather than a parse error.
- Settings that share a prefix can be given as groups --- `MemrayOptions`,
  `GPUOptions` and `HDF5Options` --- on `ProfilingOptions` or as
  `[profiling.memray]`, `[profiling.gpu]` and `[profiling.hdf5]` sub-tables in
  a TOML config. They spell the same settings without the prefix; setting one
  thing both ways raises rather than picking a winner.

### Changed

- `setup()` and `session()` take their settings as `**overrides` instead of
  restating 28 keyword parameters. `ProfilingOptions` is now the single place
  each setting is declared: the accepted names are derived from it, and their
  defaults live only in `ProfilingConfig.__init__`, so the four places a
  setting used to be repeated can no longer drift. An unrecognised keyword
  raises `TypeError` naming the closest real setting, as an unrecognised TOML
  key now does too.

- The C API can write its profile as HDF5 directly, in the same schema-2
  layout a Python run produces, so `scope-profiler inspect`/`plot` and
  `read_h5()` open a C run's output with no import step. It is opt-in at
  compile time (`-DSP_USE_HDF5` plus libhdf5, or CMake's
  `-DSCOPE_PROFILER_ENABLE_HDF5=ON`), because it is the only thing that gives
  the library a dependency, and is the default format wherever it is compiled
  in; `sp_set_output_format()` / `sp_profiler_set_output_format()` pin either
  format explicitly, and asking for HDF5 in a build without it returns
  `SP_ERR_UNSUPPORTED` and keeps writing the `.spt` trace.
- `scope-profiler import-native` and `finalize(native_traces=...)` both read
  the per-rank `.h5` files an HDF5 C build writes, mixed freely with `.spt`
  traces from other ranks or from Fortran; `import-native` picks both up from
  a directory. A merged profile in that
  directory is not treated as input, so re-running an import does not fold a
  previous result into the next one.
- An import now carries each region's source location through into the HDF5
  file it writes, instead of dropping it.

- Optional C++11 MPI wrappers and a matching mpi4py communicator proxy profile
  point-to-point, collective, nonblocking-initiation, and wait operations with
  a shared label schema for message bytes, peer/root, tag, communicator, and
  request origin. The Python layer imports no MPI module itself, while the
  CMake `scope-profiler::mpi` add-on supplies native MPI headers and linkage.
- `scope-profiler run` automatically profiles mpi4py programs that use
  `MPI.COMM_WORLD`, `MPI.COMM_SELF`, or communicators derived from them without
  modifying their source code. The same behavior is available to normal
  sessions through `ProfilingOptions(profile_mpi_calls=True)` or TOML;
  `--no-mpi-calls` disables the CLI interception.
- Added a runnable mpi4py example using
  `ProfilingOptions(profile_mpi_calls=True)` with predefined and derived
  communicators.
- C++ call sites can use `SP_PROFILE_SCOPE`, `SP_PROFILE_FUNCTION`, and their
  explicit-context variants. Defining `SP_DISABLE_PROFILING` removes the
  instrumentation completely, including argument evaluation, region strings,
  and references to the native profiler ABI.
- C++17 projects can define `SP_HEADER_ONLY` (or link the corresponding CMake
  target) to get inline recorder definitions shared across translation units,
  without compiling or distributing `scope_profiler.c`.
- Native C++ scopes can drive LIKWID marker counters directly with
  `SP_USE_LIKWID`, `sp::LikwidSession`, and `sp::likwid_thread_init()`, while
  still recording the normal scope-profiler timeline.
- A first-class CMake package exports `scope-profiler::native`,
  `scope-profiler::cpp`, `scope-profiler::header-only`, and, when configured,
  `scope-profiler::likwid`; the same targets work from an installed package or
  through FetchContent.
- The C API gained an explicit-context form for library code that must not
  interfere with a caller's own profiling (or with another instance of
  itself): `sp_create()`/`sp_destroy()` plus `sp_profiler_region()`,
  `sp_profiler_begin()`/`sp_profiler_end()`, `sp_profiler_finalize()` and the
  rest, each taking an `sp_profiler *`. The existing `sp_init()`/`sp_region()`/
  `sp_begin()`/`sp_end()`/`sp_finalize()` globals are unchanged and now
  delegate to a hidden default context, so no existing call site needs to
  change.
- `sp_profiler_scope_begin()`/`sp_scope_end()` return a checked token for one
  exact call rather than identifying it by region alone, so an incorrectly
  ordered end is refused (rather than silently mistiming the wrong call, to be
  caught later on import) and a moved-from token is naturally inert.
  `sp_profiler_end_last()` ends whichever call, in any region, was opened most
  recently.
- `sp_profiler_reset()` discards recorded calls and per-region statistics
  while keeping every region handle valid, for periodic reporting followed by
  a fresh measurement window; `sp_profiler_get_region_stats()` reads a
  region's call count and total/min/max duration; `sp_profiler_flush()` writes
  what has been recorded so far without stopping profiling.
- `sp_region_at()` / `sp_profiler_region_at()` record where a region is
  defined (source file and line) alongside its name, using the same shape the
  Python API's own source navigation and exports already understand. The
  native trace format gained a version 2 to carry it; version 1 (written by
  the Fortran API) keeps reading exactly as before, so a mixed C/Fortran run
  still merges into one profile. A name first registered without a location
  (via `sp_region()`) can pick one up on a later `sp_region_at()` call for the
  same name - the location backfills onto the existing handle rather than
  being dropped - and `SP_REGION_AT()`/`SP_PROFILER_REGION_AT()` macros fill
  in `__FILE__`/`__LINE__` automatically.
- `scope_profiler.hpp`, a header-only C++11 addition next to the C API, wraps
  the checked scope token in a move-only RAII class (`sp::Scope`) so a region
  is left however its scope exits - return, break, or an exception - via
  `sp_profiler_scope_begin()`/`sp_scope_end()` under the hood, against either
  an explicit `sp_profiler *` or (via `sp_default_profiler()`, also new) the
  default context.
- Structured status codes (`sp_status`, `sp_error_string()`) and introspection
  (`sp_profiler_last_error()`, `sp_profiler_output_path()`,
  `sp_profiler_is_active()`, `sp_profiler_num_regions()`,
  `sp_profiler_region_name()`) replace the previous single `SP_INVALID_REGION`
  sentinel for the explicit-context API.
- Standalone HTML reports now embed the version-matched
  `@scope-profiler/plotly` builders and render the report's plot-data JSON with
  them. The Plotly runtime remains embedded too, so reports share the web
  package's figure definitions without requiring a CDN or network access.
- Every `export plot-data --format json` document now carries the same
  envelope - `format`, `format_version` and the `plot` kind that produced it
  - instead of only four of the kinds carrying it. It is stamped centrally
  when the file is written, so a new plot kind cannot ship without it, and
  `region_statistics.json` carries it too.
- `@scope-profiler/plotly` gained `buildFigure(payload)`, which dispatches on
  that `plot` field, so a page can render whatever the profiler wrote without
  naming a builder. It rejects a foreign document or a `format_version` newer
  than the package supports, and falls back to `inferPlotKind(payload)` for
  JSON written before the envelope covered every kind.
- `@scope-profiler/plotly` gained builders for the payloads that had none:
  `buildDensityFigure` (timeline occupancy), `buildCallgraphFigure` (a Sankey
  of either callgraph shape), `buildRegionSummaryFigure` (the slowest regions
  in `region_statistics.json`), `buildLikwidFigure`, and
  `buildWeakScalingFigure` / `buildScalingEfficiencyFigure`.
- The weak-scaling and scaling-efficiency exports now write the `colors` and
  `options` blocks their speedup sibling already wrote, so all three plot with
  the same axis labels and baseline.
- The HTML report's overview names the region with the most _exclusive_ time
  as the hot spot, rather than the largest inclusive total. An enclosing
  region's total is mostly its children's, so the old line reliably named a
  wrapper: a run whose overview read "`setup: total` dominates the recorded
  time: 0.126519 s" now reads "`setup: derham` dominates the recorded time:
  0.0524961 s in the region itself, excluding nested regions", with a second
  line noting that `setup: total` has the largest total but spends 0.126152 s
  of it inside nested regions. The percentage is now a share of the time
  attributed to regions, which sums to a whole, instead of a share of a total
  that counted nested time once per level.
- `scope-profiler report --charts-cdn` loads Plotly from `https://cdn.plot.ly`
  instead of embedding it. The embedded runtime is ~4.7 MB of every report
  whatever the profile size, so this takes a typical report from ~4.8 MB to
  ~80 kB, for one that needs a network connection to draw its charts. The
  version is pinned to the one that would have been embedded, and a report
  that cannot reach the CDN replaces its charts with a message saying so.
  Embedding remains the default: a report copied off a compute node still
  opens with no network.
- The HTML report has a region search box, filtering the statistics tables and
  every embedded chart from one control. Terms are comma-separated and matched
  case-insensitively anywhere in a region name, `^` anchors a term to the start
  of it, and an empty box shows everything - the syntax the profiling-data
  site already uses. The charts are redrawn through the builders' own
  `filterRegion` option and `Plotly.react`, so filtering never introduces a
  second notion of what a region match is.
- HTML reports now add duration-over-time, rank-imbalance, compact call-graph,
  and (when recorded) LIKWID metric charts, plus complete conditional LIKWID
  and Linux perf-event tables. A contents bar, links from overview findings to
  their region rows, and expand/collapse-all chart controls make larger reports
  easier to navigate.
- Region selections are now linked across HTML-report tables and charts.
  Clicking a table row or Plotly point highlights the same region everywhere;
  chart clicks also open and scroll to its detailed statistics, with a clear
  action beside the region filter.
- `@scope-profiler/plotly` is tested against JSON the exporter really wrote:
  `packages/plotly/test/fixtures/` holds a two-run export of every plot kind,
  regenerated by `generate_fixtures.py`, and a Python test asserts the package
  has a builder for every kind the export can write.
- Added a JSON output format, chosen by the output file's extension the way
  viztracer's is: `scope-profiler run -o profile.json` (or `.json.gz`) writes
  the run as JSON, `-o report.html` writes a rendered HTML report, and
  anything else stays HDF5, which remains the default. The run itself always
  writes HDF5 and the requested format is rendered from it afterwards, so
  `-o` never changes what a run measures; under MPI rank 0 does the
  conversion.
- Added `scope-profiler export json`, `--gzip` and `--indent` included, which
  converts an existing profile the same way.
- The JSON document is a lossless copy of the run rather than a view for one
  viewer: per-call timestamps in integer nanoseconds, thread and task tables,
  LIKWID counters and line-profiler records. `read_json()` rebuilds a
  `ProfilingResults` indistinguishable from `read_h5()`'s, and `write_json()`
  / `export_json()` write one from any result set.
- `inspect`, `plot`, `report`, `diff`, `check`, `tui`, `line-profile`,
  `benchmark` and the exporters read a JSON profile wherever they read an
  HDF5 one, through the new `read_profile()` / `write_profile()` dispatch on
  the file name.
- Added `track_threads=True`, which profiles every thread rather than
  assuming one. Each thread gets its own timestamp buffers and its own scope
  stack, so regions entered concurrently no longer reserve and close each
  other's slots, and every recorded call carries the thread it ran on.
  Nesting, exclusive time and the call graph are reconstructed per thread.
  The run also describes each thread - name, OS ids, exact start and end
  times, and CPU time - through `ProfilingResults.threads` and
  `ProfilingResults.thread_summary()`, and `Region.for_thread()` slices a
  region down to one thread.
- Added `track_async=True` (which implies `track_threads`), following every
  asyncio task and, when `greenlet` is installed, every greenlet. Interleaved
  tasks become separate lanes instead of bogus nesting, each call records the
  time its task spent suspended inside it (`Region.await_times`), and
  `ProfilingResults.tasks` reports per-task step counts with running and
  awaiting totals. Loops are found through `BaseEventLoop.run_forever` and
  `create_task`, an application's own task factory is chained rather than
  replaced, and `tracker.instrument_loop(loop)` covers loop implementations
  that reach neither.
- Added the per-call `thread_ids`, `task_ids` and `await_ns` event columns and
  the `thread_table` / `task_table` groups to the HDF5 layout, within schema 2. They are written only by a run that tracked threads, and a file without
  them reads back exactly as before.

### Changed

- A process forked out of an active `track_threads`/`track_async` session now
  stands down: the thread, asyncio and greenlet hooks are removed in the child
  and the inherited lane tables dropped, since nothing in the child will ever
  finalize that run. Without it a forked worker running an event loop
  accumulated a task record per task for its whole life. The child tracks
  again as soon as it opens a session of its own, which is how a
  multiprocessing worker is meant to be profiled - one run, one file, per
  process.
- `export_speedscope` writes one profile per lane - named after its thread or
  task - rather than one per rank, and `call_stack.split_by_lane()` exposes
  the same split. An evented speedscope profile's timestamps must not go
  backwards, which two interleaved lanes walked as one call tree produce.
- `ProfileManager.session()` now removes the thread, asyncio and greenlet
  hooks when the session ends. The lower-level `setup()`/`finalize()` pair
  keeps them until the next `setup()`, since `finalize()` there can be a
  checkpoint in the middle of a run.

### Fixed

- `scope-profiler export plot-data --plots callgraph` no longer fails with
  `AttributeError: 'Namespace' object has no attribute 'compact_callgraph'`.
  `callgraph` was a valid `--plots` choice for the export, but its two flags
  were registered only on `scope-profiler plot`; both commands now share them.
- `@scope-profiler/plotly`'s flame builder honours the documented
  `filterRegion` option, which it silently ignored. Calls whose parent the
  filter removed are re-parented onto their nearest surviving ancestor rather
  than dropped, so the icicle stays one tree.
- `@scope-profiler/plotly` no longer merges two runs into one series. The rank
  heatmap keyed its cells by rank alone, so a second file's values silently
  overwrote the first's - a 30-row, two-run export drew 15 cells and showed
  one run's numbers under both. Imbalance, the duration time series and the
  histogram likewise pooled runs into a single trace, which for imbalance drew
  a line that revisited every rank. All four now key their series by file as
  well, label it, and tell runs apart by marker symbol or bar pattern while
  the region keeps its colour.
- `@scope-profiler/plotly` builds large figures in one grouping pass instead of
  filtering the whole row array once per series. Building a 200k-interval,
  400-region gantt went from 770 ms to 58 ms.
- The HTML report's "Timeline" chart is a Gantt chart again. The browser
  builder gave each rank one lane and drew every region of that rank onto it,
  so a nested profile collapsed into a single striped row in which the
  outermost region covered everything inside it - for a single-rank run, one
  bar. It now draws a lane per region and rank, bottom-up so the enclosing
  region is the bottom lane - the same layout `scope-profiler plot gantt` has
  always drawn - with `{ laneBy: "rank" }` for the old one-row-per-rank view
  of a flat profile.
- `%%scope_recursive` reports a failing cell with its source again, on every
  IPython version. The magic sliced its own frame off the traceback and then
  left the renderer's `tb_offset` at its default, which on some versions
  drops an outermost frame too - between them they removed the cell's only
  frame, leaving the exception with no code shown at all, while on versions
  that drop nothing the magic's own frame appeared beside the cell. The
  slice is now the only one that happens: `tb_offset=0` is passed
  explicitly, so no version's default takes part.
- `call_stack.build_call_arrays` leaves `CallArrays.lane` empty for a run that
  tracked no threads, instead of materializing a full-length column of `-1`.
  Filling it would have added an allocation, a concatenate and a gather over
  every event to the reconstruction of every single-threaded run (~8 ms and
  48 MB per two million events) to say only "one stack".
- `call_stack.build_call_arrays` reconstructs each lane separately instead of
  treating a whole rank as one stack, so overlapping calls from different
  threads or tasks no longer raise `NestingError` on a run that recorded
  which lane they belong to.

## 0.5.0 - 2026-09-01

### Added

- Added independent `ProfileManager()` instances, allowing multiple profiling
  sessions with separate configurations, regions, decorators, call IDs, and
  output files to coexist. The class-level `ProfileManager` API remains the
  backward-compatible process-wide default manager.
- Added Jupyter/IPython magics via `%load_ext scope_profiler.ipython_magics`,
  and a tutorial notebook covering them. Installed with the new `notebook`
  extra. Recording: `%%scope`, `%scope_timeit`, `%%scope_line`,
  `%%scope_recursive` (every call in a cell, nothing instrumented) and
  `%%scope_agg` (aggregation mode). Working with recorded runs:
  `%scope_load` (an HDF5 run from an MPI job or `scope-profiler run`),
  `%scope_df` (pandas), `%scope_last`, `%scope_compare`, `%scope_export`
  and `%scope_reset`.

## 0.4.2 - 2026-08-31

### Fixed

- Included the refactored `scope_profiler.plotting_scripts` package in the
  release artifact so top-level plotting imports work after installation.

## 0.4.0 - 2026-08-31

### Fixed

- Restored the `TOTAL` row in summaries printed during finalization while
  keeping `inspect` output focused on individual regions.
- Fixed HTML reports that requested the default percentage column.
- Updated the C and Fortran standalone examples to invoke the profiler with
  the configured Python interpreter, so source-tree environments work without
  an installed console-script entry point.
- Kept Plotly hover data backend-neutral by relying on `maxplotlibx` to remove
  it before Matplotlib rendering.

- Added MIT licensing metadata and release-package validation.
- Made run timestamps explicit UTC ISO-8601 values.
- Added incremental mypy checking for the core public result and configuration
  APIs.

## 0.3.6

- Added support for HTML profiling reports and expanded post-processing plots.
