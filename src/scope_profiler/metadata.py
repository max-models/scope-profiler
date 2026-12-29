"""Collects descriptive metadata about the environment a profiling run executed in.

Metadata is gathered on every rank but only rank 0's copy is persisted (see
``ProfileManager.finalize``), so it describes the run as a whole. Per-task
values such as ``SLURM_PROCID`` therefore reflect rank 0. The one exception is
``rank_placement`` (see :mod:`scope_profiler.placement`), which finalize
gathers from every rank.
"""

import ctypes
import os
import platform
from datetime import datetime, timezone

MetadataValue = str | int | list[str]

#: The accepted ``metadata_detail`` levels. ``"minimal"``, the default, keeps
#: only what describes the run's shape and software (versions, platform, CPU
#: model, thread and rank counts) and leaves out anything that names a
#: person, a machine, a directory or a job. ``"full"`` records everything this
#: module can collect.
METADATA_DETAILS = ("minimal", "full")

# Common OpenMP runtime library names across platforms/compilers.
_OMP_LIBRARY_NAMES = (
    "libomp.so",
    "libgomp.so.1",
    "libiomp5.so",
    "libomp.dylib",
    "libiomp5.dylib",
)

# Environment variables recorded verbatim, under their own (upper-case) names,
# when set. These are what usually explains "why did this run behave
# differently" on a cluster: the toolchain, the module stack and the
# interpreter it resolved to.
_ENVIRONMENT_VARIABLES = (
    "LD_LIBRARY_PATH",
    "LOADEDMODULES",
    "MODULEPATH",
    "MODULESHOME",
    "MODULES_CMD",
    "MODULES_RUN_QUARANTINE",
    "PATH",
    "PYTHON_HOME",
    "PYTHON_INC",
    "PYTHON_INCLUDE",
    "PYTHON_LIB",
    "VIRTUAL_ENV",
)

# Every SLURM_*/SLURMD_* variable present is captured, so a run can be traced
# back to its batch job without knowing which fields the site exports.
_SLURM_PREFIXES = ("SLURM_", "SLURMD_")

# HDF5 attributes cannot exceed 64 KB; a pathological PATH or LD_LIBRARY_PATH
# would otherwise make finalize() fail at the very end of a run.
_MAX_VALUE_CHARS = 60_000
_TRUNCATION_MARKER = "...[truncated]"


def _detect_omp_num_threads() -> int:
    """Best-effort detection of the number of OpenMP threads available.

    Tries to query the OpenMP runtime directly via ``omp_get_max_threads``,
    so the recorded value is correct even when ``OMP_NUM_THREADS`` is unset
    (OpenMP then defaults to the number of available cores rather than 1).
    Falls back to the ``OMP_NUM_THREADS`` environment variable, then to 1.
    """
    for libname in _OMP_LIBRARY_NAMES:
        try:
            lib = ctypes.CDLL(libname)
            return int(lib.omp_get_max_threads())
        except (OSError, AttributeError):
            continue

    env_value = os.environ.get("OMP_NUM_THREADS")
    if env_value:
        try:
            # OMP_NUM_THREADS may be a comma-separated list for nested
            # parallelism; the first value is the outermost level.
            return int(env_value.split(",")[0].strip())
        except ValueError:
            pass

    return 1


def _detect_chip_information() -> str:
    """Best-effort description of the CPU this run executed on.

    ``platform.processor()`` is close to useless on both Linux (empty) and
    macOS (just ``arm``), so the model name is read from the platform's own
    source first and only then falls back to what ``platform`` reports.
    """

    import subprocess

    system = platform.system()

    if system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    # x86 uses "model name", arm64 "Model name" via lscpu-style
                    # kernels; both appear as "<key> : <value>".
                    key, _, value = line.partition(":")
                    if key.strip().lower() in ("model name", "cpu model"):
                        return value.strip()
        except OSError:
            pass
    elif system == "Darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass

    return platform.processor() or platform.machine() or "unknown"


def _collect_environment_variables() -> dict[str, str]:
    """Return the recorded environment variables that are actually set."""
    collected = {
        name: os.environ[name]
        for name in _ENVIRONMENT_VARIABLES
        if os.environ.get(name)
    }
    collected.update(
        {
            name: value
            for name, value in os.environ.items()
            if name.startswith(_SLURM_PREFIXES) and value
        },
    )
    return collected


def _loaded_modules() -> list[str]:
    """Parse ``LOADEDMODULES`` into a list of module names.

    Environment Modules and Lmod both export a colon-separated list; the
    variable is absent (and the list empty) off a module-based system.
    """
    loaded = os.environ.get("LOADEDMODULES", "")
    return [module for module in loaded.split(":") if module]


def _truncate(value: MetadataValue) -> MetadataValue:
    """Clip over-long strings so they remain storable as HDF5 attributes."""
    if isinstance(value, str) and len(value) > _MAX_VALUE_CHARS:
        return value[: _MAX_VALUE_CHARS - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
    return value


def count_nodes(comm) -> int:
    """Number of distinct hosts the ranks of ``comm`` run on.

    Collective: every rank of ``comm`` must call it, and every rank gets the
    same count back. One small ``allgather`` of host names, run once per
    run, never per event.
    """

    import socket

    return len(set(comm.allgather(socket.gethostname())))


def check_metadata_detail(detail: str) -> str:
    """Return ``detail`` if it is a known level, else raise ``ValueError``."""
    if detail not in METADATA_DETAILS:
        raise ValueError(
            f"metadata_detail must be one of {METADATA_DETAILS}, got {detail!r}",
        )
    return detail


def collect_metadata(
    mpi_size: int = 1,
    detail: str = "minimal",
) -> dict[str, MetadataValue]:
    """Gather metadata describing the current run's environment.

    Parameters
    ----------
    mpi_size : int, optional
        Number of MPI ranks the run was launched with (default: 1). Used to
        derive ``total_cores`` (``mpi_size * omp_num_threads``), a single
        combined parallelism value useful as a scaling-plot x-axis.
    detail : {"minimal", "full"}, optional
        ``"minimal"`` (default) records only ``timestamp``, ``platform``,
        ``chip_information``, ``python_version``, ``scope_profiler_version``,
        ``omp_num_threads``, ``mpi_size``, ``total_cores`` and, for a
        single-process run, ``num_nodes`` (1): no user name,
        host name (also part of ``uname``), working directory, loaded
        modules, environment variables or ``SLURM_*`` variables. ``"full"``
        records everything below.

    Returns
    -------
    dict
        Mapping of metadata field name to a str, int or list-of-str value,
        suitable for storing as HDF5 attributes. Derived fields use
        lower-case names; captured environment variables keep their own
        upper-case names (``PATH``, ``SLURM_JOB_ID``, ...) and are only
        present when set.
    """

    import getpass
    import socket

    check_metadata_detail(detail)
    from importlib.metadata import PackageNotFoundError, version

    try:
        scope_profiler_version = version("scope-profiler")
    except PackageNotFoundError:
        scope_profiler_version = "unknown"

    omp_num_threads = _detect_omp_num_threads()

    metadata: dict[str, MetadataValue] = {
        # Wall-clock metadata is explicitly UTC. Timing data itself remains
        # on perf_counter_ns(), whose monotonic origin is process-local.
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "chip_information": _detect_chip_information(),
        "python_version": platform.python_version(),
        "scope_profiler_version": scope_profiler_version,
        "omp_num_threads": omp_num_threads,
        "mpi_size": mpi_size,
        "total_cores": mpi_size * omp_num_threads,
    }
    if mpi_size == 1:
        # One process runs on one node. Under MPI the count needs every
        # rank's host name, so ProfileManager.finalize() adds it with one
        # collective (see count_nodes); a count names no machine, so it is
        # part of the minimal level either way.
        metadata["num_nodes"] = 1
    if detail == "full":
        metadata.update(
            {
                "hostname": socket.gethostname(),
                # platform.uname() includes the node name, so it is as
                # identifying as ``hostname`` and belongs to the full level.
                "uname": " ".join(platform.uname()),
                "working_directory": os.getcwd(),
                "user": getpass.getuser(),
                "modules": _loaded_modules(),
            },
        )
        metadata.update(_collect_environment_variables())

    return {key: _truncate(value) for key, value in metadata.items()}
