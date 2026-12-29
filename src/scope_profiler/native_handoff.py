"""Collect the native regions of libraries loaded into a profiled Python process.

The C and C++ region APIs start their default context by themselves when
``SCOPE_PROFILER_NATIVE_PREFIX`` is set (see ``sp_handoff()`` in
``scope_profiler.h``). :class:`NativeCollector` is the Python half of that:

- at ``setup()`` it points the variable at a private temporary directory, so
  any library that records a region from then on starts profiling;
- at ``finalize()`` it calls ``sp_handoff()`` in every loaded library that
  exports it, which writes that library's profile and returns its path, and
  hands the paths to the same merge ``finalize(native_traces=...)`` uses;
- then it restores the environment and removes the directory.

So a Python program calling instrumented C or C++ code gets one file with
both languages, with no ``sp_init()``/``sp_finalize()`` call, no
``native_traces=`` and no ``scope-profiler import-native``.

The libraries are found among those the process has loaded:
``/proc/self/maps`` on Linux, the dyld image list on macOS. Each library
carries its own copy of the profiler (extension modules are loaded with
``RTLD_LOCAL``), so each is handed off separately; one ``sp_handoff`` reached
through two handles is called once.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import sys
import weakref
from pathlib import Path

PREFIX_ENV = "SCOPE_PROFILER_NATIVE_PREFIX"
RANK_ENV = "SCOPE_PROFILER_NATIVE_RANK"
PID_ENV = "SCOPE_PROFILER_NATIVE_PID"
_ENVIRONMENT = (PREFIX_ENV, RANK_ENV, PID_ENV)

#: The symbol a library carrying the native profiler exports.
HANDOFF_SYMBOL = "sp_handoff"

#: Collectors not closed yet; closed at interpreter exit, before the C
#: libraries' own exit handlers run, which then report a missed hand-off
#: instead of writing into a removed folder. One hook for the module, so a
#: run registers nothing with atexit of its own.
_OPEN: weakref.WeakSet = weakref.WeakSet()


def _close_open_collectors() -> None:
    for collector in list(_OPEN):
        collector.close()


atexit.register(_close_open_collectors)


def _is_library(path: str) -> bool:
    name = os.path.basename(path)
    return ".so" in name or name.endswith(".dylib")


def _linux_libraries() -> list[str]:
    paths: dict[str, None] = {}
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            for line in maps:
                fields = line.split(None, 5)
                if len(fields) == 6:
                    path = fields[5].strip()
                    if path.startswith("/") and _is_library(path):
                        paths[path] = None
    except OSError:
        return []
    return list(paths)


def _macos_libraries() -> list[str]:
    try:
        libc = ctypes.CDLL(None)
        count = libc._dyld_image_count
        name = libc._dyld_get_image_name
    except (OSError, AttributeError):
        return []
    count.restype = ctypes.c_uint32
    name.restype = ctypes.c_char_p
    name.argtypes = [ctypes.c_uint32]
    paths = []
    for index in range(count()):
        raw = name(index)
        if raw is None:
            continue
        path = os.fsdecode(raw)
        if not path.startswith(("/usr/lib/", "/System/")) and _is_library(path):
            paths.append(path)
    return paths


def loaded_libraries() -> list[str]:
    """Paths of the shared libraries this process has loaded, in load order.

    Empty where the platform offers no way to list them (Windows, where the
    native API does not run).
    """
    if sys.platform.startswith("linux"):
        return _linux_libraries()
    if sys.platform == "darwin":
        return _macos_libraries()
    return []


def handoff_functions() -> list:
    """``sp_handoff`` of every loaded library that carries the profiler.

    Opens each library with ``RTLD_NOLOAD``, so nothing new is loaded, and
    keeps one function per address: a library reached both directly and as a
    dependency of another is handed off once.
    """
    noload = getattr(os, "RTLD_NOLOAD", None)
    if noload is None:
        return []
    handles = []
    try:
        handles.append(ctypes.CDLL(None))  # the executable (embedded Python)
    except OSError:
        pass
    for path in loaded_libraries():
        try:
            handles.append(ctypes.CDLL(path, mode=noload | os.RTLD_LOCAL))
        except OSError:
            continue

    functions = []
    seen = set()
    for handle in handles:
        try:
            function = getattr(handle, HANDOFF_SYMBOL)
        except AttributeError:
            continue
        address = ctypes.cast(function, ctypes.c_void_p).value
        if address in seen:
            continue
        seen.add(address)
        function.argtypes = []
        function.restype = ctypes.c_char_p
        functions.append(function)
    return functions


class NativeCollector:
    """One run's automatic collection of native regions; see the module doc.

    Parameters
    ----------
    rank : int
        This process's rank, given to the native side as its rank.
    """

    def __init__(self, rank: int):
        import tempfile

        self.directory = Path(tempfile.mkdtemp(prefix="scope-profiler-native-"))
        self._previous = {name: os.environ.get(name) for name in _ENVIRONMENT}
        os.environ[PREFIX_ENV] = str(self.directory / "native")
        os.environ[RANK_ENV] = str(int(rank))
        os.environ[PID_ENV] = str(os.getpid())
        # Re-arm the libraries already loaded, so one that was used before
        # this run (or in an earlier one) reads the variables again. Whatever
        # an earlier automatic start recorded is written to its own prefix.
        for function in handoff_functions():
            function()
        _OPEN.add(self)

    def collect(self) -> list[Path]:
        """Hand off every library's regions; return the files they wrote.

        Every library writes to the same prefix, so each file is moved to a
        name of its own before the next library is handed off.
        """
        paths = []
        for index, function in enumerate(handoff_functions()):
            written = function()
            if not written:
                continue
            source = Path(os.fsdecode(written))
            if not source.exists():
                continue
            target = self.directory / f"lib{index:03d}_{source.name}"
            source.replace(target)
            paths.append(target)
        return paths

    def close(self) -> None:
        """Restore the environment and remove the directory. Idempotent."""

        import shutil

        _OPEN.discard(self)
        for name, value in self._previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._previous = {}
        shutil.rmtree(self.directory, ignore_errors=True)
