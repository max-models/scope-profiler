"""scope-profiler: lightweight region-based profiling for Python and HPC applications."""

from typing import TYPE_CHECKING, Any

from scope_profiler.call_stack import (
    CallArrays,
    NestingError,
    build_call_arrays,
    build_call_stack,
    call_stack_children,
    call_stack_roots,
)
from scope_profiler.library import LibraryProfiler, library
from scope_profiler.perf_events import PerfEventError, PerfEventTotals
from scope_profiler.profile_config import (
    GPUOptions,
    HDF5Options,
    MemrayOptions,
    ProfilingOptions,
)
from scope_profiler.profile_manager import (
    CollectiveRegion,
    ProfileManager,
    ProfilingRun,
    RegionFactory,
    RegionHandle,
)

# `region`, `metadata` and `library` are also submodules: importing one later would
# replace the function of that name below, so they are loaded here, not on first use.
from scope_profiler.region import EventDataUnavailableError, Region

#: Module-level spellings of the instrumentation API, so the common calls
#: need no class name::
#:
#:     import scope_profiler as sp
#:
#:     with sp.session(file_path="run.h5") as run:
#:         with sp.region("solve"):
#:             solve()
#:
#: These are the ``ProfileManager`` class methods themselves rather than
#: forwarding wrappers - ``region()`` runs on the per-event path, and an
#: extra frame there is measurable overhead. They act on the same global
#: manager state the class methods do.
finalize = ProfileManager.finalize
current_timings = ProfileManager.current_timings
define_region = ProfileManager.define_region
is_active = ProfileManager.is_active
is_configured = ProfileManager.is_configured
instrument = ProfileManager.instrument
last_results = ProfileManager.last_results
metadata = ProfileManager.metadata
work = ProfileManager.work
profile_command = ProfileManager.profile_command
print_timings = ProfileManager.print_timings
profile_script = ProfileManager.profile_script
profile = ProfileManager.profile
region_factory = ProfileManager.region_factory
recorded_regions = ProfileManager.recorded_regions
region = ProfileManager.region
register_opt_in_tag = ProfileManager.register_opt_in_tag
opt_in_tags = ProfileManager.opt_in_tags
reset = ProfileManager.reset
registered_regions = ProfileManager.registered_regions
session = ProfileManager.session
setup = ProfileManager.setup
setup_from_env = ProfileManager.setup_from_env
run = ProfileManager.run

# Loaded on first use (`_LAZY`): recording needs none of the readers, exporters, MPI
# wrappers and plots, and they were half of the import time. The imports below keep
# them visible to hover, completion, and static type checkers.
if TYPE_CHECKING:
    __version__: str

    from scope_profiler.chrome_trace_export import export_chrome_trace
    from scope_profiler.h5reader import CorruptProfileError, read_h5, read_h5_summary
    from scope_profiler.html_report import create_html_report
    from scope_profiler.inspection import collect_file_metadata, inspect_file
    from scope_profiler.json_export import (
        JSONProfileError,
        export_json,
        read_json,
        write_json,
    )
    from scope_profiler.likwid_data import LikwidRegionResult
    from scope_profiler.mpi_region import MPIRegion
    from scope_profiler.mpi_wrappers import (
        MPIRegionMetadata,
        ProfiledMPIComm,
        ProfiledMPIRequest,
        format_mpi_region,
        message_nbytes,
        parse_mpi_region,
        profile_mpi4py,
        profile_mpi_comm,
    )
    from scope_profiler.plotting_scripts import (
        collect_region_statistics,
        collect_roofline_points,
        plot_duration_timeseries,
        plot_durations,
        plot_flame,
        plot_flame_chart,
        plot_flame_graph,
        plot_gantt,
        plot_perf_events,
        plot_rank_heatmap,
        plot_roofline,
        plot_scaling_efficiency,
        plot_speedup,
        plot_weak_scaling,
        plot_weak_scaling_efficiency,
        write_region_statistics_json,
    )
    from scope_profiler.prof_export import (
        export_flamegraph_svg,
        export_prof,
        load_prof,
        to_pstats,
    )
    from scope_profiler.profile_io import (
        load,
        read_profile,
        sniff_profile_format,
        write_profile,
    )
    from scope_profiler.results import ProfilingResults, merge_results
    from scope_profiler.speedscope_export import export_speedscope

__all__ = [
    "CallArrays",
    "CollectiveRegion",
    "CorruptProfileError",
    "EventDataUnavailableError",
    "GPUOptions",
    "HDF5Options",
    "JSONProfileError",
    "LibraryProfiler",
    "LikwidRegionResult",
    "MPIRegion",
    "MPIRegionMetadata",
    "MemrayOptions",
    "NestingError",
    "PerfEventError",
    "PerfEventTotals",
    "ProfileManager",
    "ProfiledMPIComm",
    "ProfiledMPIRequest",
    "ProfilingOptions",
    "ProfilingResults",
    "ProfilingRun",
    "Region",
    "RegionFactory",
    "RegionHandle",
    "build_call_arrays",
    "build_call_stack",
    "call_stack_children",
    "call_stack_roots",
    "collect_file_metadata",
    "collect_region_statistics",
    "collect_roofline_points",
    "create_html_report",
    "current_timings",
    "define_region",
    "export_chrome_trace",
    "export_flamegraph_svg",
    "export_json",
    "export_prof",
    "export_speedscope",
    "finalize",
    "format_mpi_region",
    "inspect_file",
    "instrument",
    "is_active",
    "is_configured",
    "last_results",
    "library",
    "load",
    "load_prof",
    "merge_results",
    "message_nbytes",
    "metadata",
    "opt_in_tags",
    "parse_mpi_region",
    "plot_duration_timeseries",
    "plot_durations",
    "plot_flame",
    "plot_flame_chart",
    "plot_flame_graph",
    "plot_gantt",
    "plot_perf_events",
    "plot_rank_heatmap",
    "plot_roofline",
    "plot_scaling_efficiency",
    "plot_speedup",
    "plot_weak_scaling",
    "plot_weak_scaling_efficiency",
    "print_timings",
    "profile",
    "profile_command",
    "profile_mpi4py",
    "profile_mpi_comm",
    "profile_script",
    "read_h5",
    "read_h5_summary",
    "read_json",
    "read_profile",
    "recorded_regions",
    "region",
    "region_factory",
    "register_opt_in_tag",
    "registered_regions",
    "reset",
    "run",
    "session",
    "setup",
    "setup_from_env",
    "sniff_profile_format",
    "to_pstats",
    "work",
    "write_json",
    "write_profile",
    "write_region_statistics_json",
]


#: Module of each name that is loaded on first use.
_LAZY = {
    name: module
    for module, names in {
        "chrome_trace_export": ("export_chrome_trace",),
        "h5reader": (
            "CorruptProfileError",
            "read_h5",
            "read_h5_summary",
        ),
        "html_report": ("create_html_report",),
        "inspection": (
            "collect_file_metadata",
            "inspect_file",
        ),
        "json_export": (
            "JSONProfileError",
            "export_json",
            "read_json",
            "write_json",
        ),
        "likwid_data": ("LikwidRegionResult",),
        "mpi_region": ("MPIRegion",),
        "mpi_wrappers": (
            "MPIRegionMetadata",
            "ProfiledMPIComm",
            "ProfiledMPIRequest",
            "format_mpi_region",
            "message_nbytes",
            "parse_mpi_region",
            "profile_mpi4py",
            "profile_mpi_comm",
        ),
        "plotting_scripts": (
            "collect_region_statistics",
            "collect_roofline_points",
            "plot_duration_timeseries",
            "plot_durations",
            "plot_flame",
            "plot_flame_chart",
            "plot_flame_graph",
            "plot_gantt",
            "plot_perf_events",
            "plot_rank_heatmap",
            "plot_roofline",
            "plot_scaling_efficiency",
            "plot_speedup",
            "plot_weak_scaling",
            "plot_weak_scaling_efficiency",
            "write_region_statistics_json",
        ),
        "prof_export": (
            "export_flamegraph_svg",
            "export_prof",
            "load_prof",
            "to_pstats",
        ),
        "profile_io": (
            "load",
            "read_profile",
            "sniff_profile_format",
            "write_profile",
        ),
        "results": (
            "ProfilingResults",
            "merge_results",
        ),
        "speedscope_export": ("export_speedscope",),
    }.items()
    for name in names
}


def __getattr__(name: str) -> Any:
    """Load the names of `_LAZY` and the version only when they are first used."""
    if name == "__version__":
        # Looked up on first use: importlib.metadata is about half the cost of
        # ``import scope_profiler`` on top of NumPy.
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("scope-profiler")
        except PackageNotFoundError:
            return "unknown"
    if name in _LAZY:
        from importlib import import_module

        return getattr(import_module(f"scope_profiler.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    """Include the lazily-resolved helpers in ``dir()``."""
    return sorted(set(globals()) | set(__all__))
