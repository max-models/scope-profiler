"""Finding the loaded libraries that carry the native profiler."""

import ctypes
import os

import pytest

from scope_profiler import native_handoff


def test_linux_libraries_are_read_from_the_process_map(monkeypatch, tmp_path):
    maps = tmp_path / "maps"
    maps.write_text(
        "7f00-7f01 r-xp 00000000 08:01 1 /usr/lib/libm.so.6\n"
        "7f01-7f02 r--p 00000000 08:01 1 /usr/lib/libm.so.6\n"
        "7f02-7f03 r-xp 00000000 08:01 2 /opt/my app/libsolver.so\n"
        "7f03-7f04 r-xp 00000000 08:01 3 /usr/bin/python3\n"
        "7f04-7f05 rw-p 00000000 00:00 0 [heap]\n"
        "7f05-7f06 rw-p 00000000 00:00 0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        native_handoff,
        "open",
        lambda *a, **k: maps.open(encoding="utf-8"),
        raising=False,
    )
    monkeypatch.setattr(native_handoff.sys, "platform", "linux")
    assert native_handoff.loaded_libraries() == [
        "/usr/lib/libm.so.6",
        "/opt/my app/libsolver.so",
    ]

    def unreadable(*args, **kwargs):
        raise OSError

    monkeypatch.setattr(native_handoff, "open", unreadable, raising=False)
    assert native_handoff.loaded_libraries() == []


def test_macos_libraries_skip_the_system(monkeypatch):
    images = [
        b"/usr/lib/libSystem.B.dylib",
        b"/System/Library/A.dylib",
        None,
        b"/opt/libsolver.dylib",
        b"/opt/bin/app",
    ]

    class Function:
        def __init__(self, call):
            self.call = call

        def __call__(self, *args):
            return self.call(*args)

    class Libc:
        _dyld_image_count = Function(lambda: len(images))
        _dyld_get_image_name = Function(lambda index: images[index])

    monkeypatch.setattr(native_handoff.sys, "platform", "darwin")
    monkeypatch.setattr(native_handoff.ctypes, "CDLL", lambda name: Libc)
    assert native_handoff.loaded_libraries() == ["/opt/libsolver.dylib"]
    monkeypatch.setattr(native_handoff.ctypes, "CDLL", lambda name: object())
    assert native_handoff.loaded_libraries() == []


def test_other_platforms_have_no_handoff(monkeypatch):
    monkeypatch.setattr(native_handoff.sys, "platform", "win32")
    assert native_handoff.loaded_libraries() == []
    monkeypatch.delattr(os, "RTLD_NOLOAD", raising=False)
    assert native_handoff.handoff_functions() == []


@pytest.mark.skipif(not hasattr(os, "RTLD_NOLOAD"), reason="no RTLD_NOLOAD")
def test_a_library_reached_twice_is_handed_off_once(monkeypatch):
    callback = ctypes.CFUNCTYPE(ctypes.c_char_p)(lambda: None)

    class Library:
        sp_handoff = callback

    def load(path, mode=0):
        if path == "/unloadable.so":
            raise OSError(path)
        return object() if path is None else Library()

    monkeypatch.setattr(
        native_handoff, "loaded_libraries", lambda: ["/unloadable.so", "/a.so", "/b.so"]
    )
    monkeypatch.setattr(native_handoff.ctypes, "CDLL", load)
    assert native_handoff.handoff_functions() == [callback]


def test_collect_moves_each_library_file_aside(monkeypatch):
    monkeypatch.setattr(native_handoff, "handoff_functions", list)
    collector = native_handoff.NativeCollector(rank=3)
    try:
        assert os.environ[native_handoff.RANK_ENV] == "3"
        output = collector.directory / "native_rank3.txt"

        def writes(text):
            def function():
                output.write_text(text)
                return os.fsencode(output)

            return function

        functions = [
            writes("first"),
            lambda: None,
            lambda: os.fsencode(collector.directory / "never-written"),
            writes("second"),
        ]
        monkeypatch.setattr(native_handoff, "handoff_functions", lambda: functions)
        paths = collector.collect()
        assert [path.read_text() for path in paths] == ["first", "second"]
        assert [path.name[:6] for path in paths] == ["lib000", "lib003"]
        monkeypatch.setattr(native_handoff, "handoff_functions", list)
    finally:
        native_handoff._close_open_collectors()
    assert not collector.directory.exists()
