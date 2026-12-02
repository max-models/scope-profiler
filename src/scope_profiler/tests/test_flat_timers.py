import h5py
import pytest

from scope_profiler import read_h5
from scope_profiler.__main__ import main
from scope_profiler.diff import diff_rows
from scope_profiler.flat_timers import (
    FlatTimerFormatError,
    convert_flat_timers,
    find_timer_files,
    load_flat_timers,
    read_flat_timers,
)


def _write_timers(directory, rank, blocks):
    """Write one rank's timer file: ``blocks`` is [(iteration, [(name, s, n)])]."""
    directory.mkdir(exist_ok=True)
    lines = []
    for iteration, sections in blocks:
        if iteration is not None:
            lines.append(f"iteration = {iteration}")
        for name, seconds, calls in sections:
            lines.append(
                f"Section `{name}` : {seconds} s. called {calls} times or "
                f"{seconds / calls * 1000.0} ms/call ",
            )
        lines.append("")
    path = directory / f"timer_{rank}"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _two_ranks(directory):
    for rank in (0, 1):
        _write_timers(
            directory,
            rank,
            [
                (0, [("push", 0.5, 10), ("field solve", 2.5e-05, 1)]),
                (100, [("push", 1.0 + rank, 100), ("field solve", 0.25, 10)]),
            ],
        )


def test_blocks_are_summed_per_section(tmp_path):
    path = _write_timers(
        tmp_path,
        0,
        [
            (0, [("push", 0.5, 10), ("field solve", 2.5e-05, 1)]),
            (100, [("push", 1.5, 90)]),
        ],
    )

    sections = read_flat_timers(path)

    assert list(sections) == ["push", "field solve"]
    assert sections["push"] == pytest.approx((2.0, 100))
    assert sections["field solve"] == pytest.approx((2.5e-05, 1))


def test_min_iteration_drops_the_warm_up(tmp_path):
    path = _write_timers(
        tmp_path,
        0,
        [(0, [("push", 5.0, 1)]), (100, [("push", 1.0, 100)])],
    )

    assert read_flat_timers(path, min_iteration=1)["push"] == pytest.approx(
        (1.0, 100),
    )


def test_blocks_without_a_header_are_kept(tmp_path):
    path = _write_timers(tmp_path, 0, [(None, [("push", 1.0, 4)])])

    assert read_flat_timers(path, min_iteration=10)["push"] == pytest.approx(
        (1.0, 4),
    )


def test_ranks_come_from_the_file_names_and_load_as_aggregates(tmp_path):
    _two_ranks(tmp_path / "timer")

    results = load_flat_timers(tmp_path / "timer", label="run")

    assert results.num_ranks == 2
    push = results["push"]
    assert sorted(push.regions) == [0, 1]
    rank_1 = push.regions[1]
    assert rank_1.num_calls == 110
    assert rank_1.total_duration == pytest.approx(2.5)
    # Only totals and counts were measured: the mean stands in for min and max.
    assert rank_1.min_duration == pytest.approx(2.5 / 110, rel=1e-6)
    assert rank_1.max_duration == pytest.approx(2.5 / 110, rel=1e-6)
    assert rank_1.total_exclusive_duration == pytest.approx(2.5)
    assert results.metadata["source"] == "flat_timers"
    assert results.metadata["label"] == "run"


def test_converted_file_reads_back_and_diffs(tmp_path):
    _two_ranks(tmp_path / "timer")

    path = convert_flat_timers(tmp_path / "timer", tmp_path / "base.h5")
    later = convert_flat_timers(
        tmp_path / "timer",
        tmp_path / "later.h5",
        min_iteration=50,
    )

    with h5py.File(path, "r") as handle:
        assert handle.attrs["storage_layout"] == "aggregate"
    base = read_h5(path)
    assert base.metadata["label"] == "base"
    assert base["push"].regions[0].num_calls == 110
    assert base["field solve"].regions[1].total_duration == pytest.approx(0.250025)

    rows = {row["name"]: row for row in diff_rows(base, read_h5(later))}
    # Leaving out the first block removes 0.5 s of push on each rank.
    assert rows["push"]["delta"] == pytest.approx(-1.0)


def test_a_single_file_without_a_rank_suffix_is_rank_0(tmp_path):
    path = tmp_path / "timings.txt"
    path.write_text("Section `push` : 1 s. called 2 times or 500 ms/call\n")

    results = load_flat_timers(path)

    assert list(results["push"].regions) == [0]


def test_errors(tmp_path):
    with pytest.raises(FlatTimerFormatError, match="does not exist"):
        find_timer_files(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FlatTimerFormatError, match="no timer files"):
        find_timer_files(empty)

    no_sections = tmp_path / "other_0"
    no_sections.write_text("iteration = 0\nsomething else\n")
    with pytest.raises(FlatTimerFormatError, match="no timer line"):
        read_flat_timers(no_sections)

    bad_number = tmp_path / "bad_0"
    bad_number.write_text("Section `push` : fast s. called 2 times\n")
    with pytest.raises(FlatTimerFormatError, match="not a number"):
        read_flat_timers(bad_number)

    twice = tmp_path / "twice"
    _write_timers(twice, 0, [(0, [("push", 1.0, 1)])])
    (twice / "timer_00").write_text("Section `push` : 1 s. called 1 times\n")
    with pytest.raises(FlatTimerFormatError, match="both claim rank 0"):
        load_flat_timers(twice)


def test_cli_import_timers(tmp_path, capsys):
    _two_ranks(tmp_path / "timer")
    output = tmp_path / "out.h5"

    assert (
        main(
            [
                "import-timers",
                str(tmp_path / "timer"),
                "-o",
                str(output),
                "--label",
                "baseline",
                "--from-iteration",
                "50",
            ],
        )
        == 0
    )

    printed = capsys.readouterr().out
    assert "push" in printed and f"wrote {output}" in printed
    results = read_h5(output)
    assert results.metadata["label"] == "baseline"
    assert results["push"].regions[0].num_calls == 100

    with pytest.raises(SystemExit):
        main(["import-timers", str(tmp_path / "missing"), "-o", str(output)])
    assert "does not exist" in capsys.readouterr().err


def test_work_per_call_gives_time_per_work(tmp_path):
    _two_ranks(tmp_path / "timer")

    path = convert_flat_timers(
        tmp_path / "timer",
        tmp_path / "run.h5",
        work={"push": 1000.0},
    )

    results = read_h5(path)
    # 110 calls per rank of 1000 units each, over both ranks.
    work, seconds, _ = results["push"].work_totals
    assert work == 2 * 110 * 1000.0
    assert seconds == pytest.approx(results["push"].total_duration)
    assert results["push"].time_per_work == pytest.approx(seconds / work)
    assert results["field solve"].work_totals is None

    with pytest.raises(FlatTimerFormatError, match="do not have: nope"):
        load_flat_timers(tmp_path / "timer", work={"nope": 1.0})


def test_cli_import_timers_work(tmp_path, capsys):
    _two_ranks(tmp_path / "timer")
    output = tmp_path / "out.h5"

    main(
        [
            "import-timers",
            str(tmp_path / "timer"),
            "-o",
            str(output),
            "-q",
            "--work",
            "push=4",
            "field solve=2",
        ],
    )
    assert read_h5(output)["field solve"].work_totals[0] == 2 * 11 * 2.0

    for bad in ("push", "=3", "push=fast"):
        with pytest.raises(SystemExit):
            main(["import-timers", str(tmp_path / "timer"), "--work", bad])
        assert "SECTION=N" in capsys.readouterr().err
