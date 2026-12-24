"""The sample-file reader and the symbolizers, without a compiled program."""

import subprocess

import numpy as np
import pytest

from scope_profiler import native_samples
from scope_profiler.native_samples import (
    MAGIC,
    LineStat,
    SampleFormatError,
    SymbolizerError,
    find_sample_files,
    format_line_profile,
    line_profile,
    read_samples,
    symbolize,
)


def _text(value):
    raw = value.encode()
    return np.int32(len(raw)).tobytes() + raw


def _sample_file(module="/app", version=1, samples=((0, 0, 0x1010),)):
    return b"".join(
        [
            MAGIC,
            np.array([version, 2, 100], dtype="i4").tobytes(),
            np.int64(7).tobytes(),
            np.int32(1).tobytes(),
            _text("solve"),
            np.int32(1).tobytes(),
            _text(module),
            np.uint64(0x1000).tobytes(),
            np.int64(len(samples)).tobytes(),
            np.array(list(samples), dtype=native_samples._SAMPLE).tobytes(),
        ],
    )


def test_read_samples_reads_every_field(tmp_path):
    path = tmp_path / "rank2.sps"
    path.write_bytes(_sample_file())

    samples = read_samples(path)
    assert (samples.rank, samples.hz, samples.ticks) == (2, 100, 7)
    assert samples.regions == ["solve"]
    assert samples.modules == [("/app", 0x1000)]
    assert samples.samples.tolist() == [(0, 0, 0x1010)]


def test_damaged_files_are_refused(tmp_path):
    content = _sample_file()
    damaged = {
        "not a scope-profiler sample file": b"something else",
        "unsupported sample format version 99": _sample_file(version=99),
        "truncated or oversized": content + b"x",
        # Cut inside the header, a number and a string.
        "truncated sample file": content[:10],
    }
    path = tmp_path / "bad.sps"
    for message, data in damaged.items():
        path.write_bytes(data)
        with pytest.raises(SampleFormatError, match=message):
            read_samples(path)
    for size in range(len(MAGIC), len(content)):
        path.write_bytes(content[:size])
        with pytest.raises(SampleFormatError, match="truncated"):
            read_samples(path)


def test_find_sample_files_takes_files_and_folders(tmp_path):
    (tmp_path / "empty").mkdir()
    first, second = tmp_path / "a.sps", tmp_path / "b.sps"
    first.touch()
    second.touch()

    assert find_sample_files(tmp_path) == [first, second]
    assert find_sample_files([second, tmp_path]) == [first, second]
    with pytest.raises(FileNotFoundError, match=r"no \.sps files"):
        find_sample_files(tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="no such file"):
        find_sample_files(tmp_path / "missing.sps")


def _fake_tool(monkeypatch, tool, output, system="Linux"):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if output is None:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(native_samples.platform, "system", lambda: system)
    monkeypatch.setattr(
        native_samples.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name == tool else None,
    )
    monkeypatch.setattr(native_samples.subprocess, "run", run)
    return commands


@pytest.fixture
def module(tmp_path):
    path = tmp_path / "app"
    path.touch()
    return str(path)


@pytest.mark.parametrize(
    ("tool", "system", "output", "addresses"),
    [
        (
            "atos",
            "Darwin",
            "hot (in app) (hot.c:12)\ncold (in app)\nnot understood\n",
            ["0x1010", "0x1020", "0x1030"],
        ),
        (
            "llvm-symbolizer",
            "Linux",
            "hot\nhot.c:12:5\n\ncold\n??:0:0\n\n??\n",
            ["0x10", "0x20", "0x30"],
        ),
        (
            "addr2line",
            "Linux",
            "hot\nhot.c:12 (discriminator 3)\ncold\n??:0\n??\n??:?\n",
            ["0x10", "0x20", "0x30"],
        ),
    ],
)
def test_each_symbolizer_is_read(monkeypatch, module, tool, system, output, addresses):
    commands = _fake_tool(monkeypatch, tool, output, system)
    places = symbolize(module, 0x1000, [0x1010, 0x1020, 0x1030])

    assert places[0] == ("hot", "hot.c", 12)
    assert places[1][0] == "cold"
    assert [place[2] for place in places[1:]] == [0, 0]
    # atos takes absolute addresses, the others offsets into the module.
    assert commands[0][-3:] == addresses


def test_symbolizer_failures(monkeypatch, module):
    _fake_tool(monkeypatch, "addr2line", None)
    assert symbolize(module, 0, [1, 2]) == [("??", "??", 0)] * 2
    _fake_tool(monkeypatch, "none", "")
    with pytest.raises(SymbolizerError, match="neither llvm-symbolizer nor addr2line"):
        symbolize(module, 0, [1])
    assert symbolize("linux-vdso.so.1", 0, [1]) == [("??", "??", 0)]
    assert symbolize(module, 0, []) == []


def test_samples_are_counted_per_line(monkeypatch, tmp_path, module):
    source = tmp_path / "hot.c"
    source.write_text("int a;\n  a += 1;\n", encoding="utf-8")
    _fake_tool(monkeypatch, "addr2line", f"hot\n{source}:2\n")
    path = tmp_path / "rank.sps"
    # Two samples of one line, one outside any module, one outside any region.
    path.write_bytes(
        _sample_file(
            module, samples=[(0, 0, 0x1010)] * 2 + [(0, -1, 5), (-1, 0, 0x1010)]
        ),
    )

    profile = line_profile(read_samples(path))
    assert profile == {
        "solve": [LineStat(str(source), 2, "hot", 2), LineStat("??", 0, "??", 1)],
    }
    text = format_line_profile(profile)
    assert "hot.c:2" in text and "a += 1;" in text and "66.7%" in text
