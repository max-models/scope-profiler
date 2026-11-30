import csv
import json
import re
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pytest

from scope_profiler import post_processing, read_h5
from scope_profiler.call_stack import build_call_stack
from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.likwid_data import LikwidRegionResult
from scope_profiler.perf_events import PerfEventTotals
from scope_profiler.plotting_scripts import (
    _aggregate_gantt_intervals,
    _display_matplotlib_figure_in_notebook,
    _duration_timeseries,
    _group_regions,
    _hover_summary,
    _render,
    _set_xticks,
    _stacked_segments,
    available_likwid_metrics,
    available_perf_event_metrics,
    collect_region_statistics,
    collect_roofline_points,
    plot_duration_histogram,
    plot_duration_timeseries,
    plot_durations,
    plot_flame,
    plot_flame_graph,
    plot_gantt,
    plot_imbalance,
    plot_likwid,
    plot_perf_events,
    plot_rank_heatmap,
    plot_roofline,
    plot_scaling_efficiency,
    plot_speedup,
    plot_timeline_density,
    plot_weak_scaling,
    plot_weak_scaling_efficiency,
)
from scope_profiler.post_processing import (
    _PLOT_CATALOG,
    build_parser,
    export_main,
    main,
)
from scope_profiler.profile_manager import RankPayload
from scope_profiler.results import ProfilingResults


def _write_sample_h5(path, rank_regions, metadata=None):
    with h5py.File(path, "w") as h5file:
        if metadata:
            meta_grp = h5file.create_group("metadata")
            for key, value in metadata.items():
                meta_grp.attrs[key] = value
        for rank, regions in rank_regions.items():
            rank_group = h5file.create_group(f"rank{rank}")
            regions_group = rank_group.create_group("regions")
            for region_name, (start_times, end_times) in regions.items():
                region_group = regions_group.create_group(region_name)
                region_group.create_dataset(
                    "start_times",
                    data=np.asarray(start_times, dtype=np.int64),
                )
                region_group.create_dataset(
                    "end_times",
                    data=np.asarray(end_times, dtype=np.int64),
                )


def _seconds(nanoseconds):
    """Timestamps are written in nanoseconds; the API reports seconds."""
    return [value / 1e9 for value in nanoseconds]


def test_aggregate_gantt_intervals_filters_windows_and_coalesces():
    intervals = [(0.0, 0.00001), (0.1, 0.2), (0.3, 0.4), (0.5, 0.6)]
    assert _aggregate_gantt_intervals(
        intervals,
        min_duration=0.05,
        start_time=0.15,
        end_time=0.55,
        block_size=2,
    ) == [(0.15, 0.4, 2), (0.5, 0.55, 1)]


def test_aggregate_gantt_intervals_rejects_invalid_options():
    with pytest.raises(ValueError, match="block_size"):
        _aggregate_gantt_intervals([], block_size=0)
    with pytest.raises(ValueError, match="end_time"):
        _aggregate_gantt_intervals([], start_time=2, end_time=1)


def _sample_file_data(rank_count, setup_duration, solve_duration):
    return {
        rank: {
            "setup": ([0], [setup_duration]),
            "solve": ([20], [20 + solve_duration]),
        }
        for rank in range(rank_count)
    }


def test_matplotlib_show_uses_ipython_display_in_jupyter(monkeypatch):
    displayed = []
    fig = object()

    ipython = types.ModuleType("IPython")
    ipython.get_ipython = lambda: types.SimpleNamespace(config={"IPKernelApp": {}})
    ipython_display = types.ModuleType("IPython.display")
    ipython_display.display = displayed.append

    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", ipython_display)

    assert _display_matplotlib_figure_in_notebook(fig) is True
    assert displayed == [fig]


def test_matplotlib_show_falls_back_outside_jupyter(monkeypatch):
    shown = []

    class _Figure:
        def savefig(self, *args, **kwargs):
            raise AssertionError("show-only render should not save")

    class _Canvas:
        def render(self, **kwargs):
            return _Figure(), []

    ipython = types.ModuleType("IPython")
    ipython.get_ipython = lambda: types.SimpleNamespace(config={})
    ipython_display = types.ModuleType("IPython.display")
    ipython_display.display = lambda fig: shown.append(("display", fig))

    import matplotlib.pyplot as plt

    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", ipython_display)
    monkeypatch.setattr(plt, "show", lambda: shown.append(("show", None)))

    _render(_Canvas(), filepath=None, show=True, backend="matplotlib")

    assert shown == [("show", None)]


def test_set_xticks_reports_whether_label_options_are_supported():
    class _NewCanvas:
        def __init__(self):
            self.calls = []

        def set_xticks(self, ticks, labels=None, **kwargs):
            self.calls.append((list(ticks), labels, kwargs))

    class _OldCanvas:
        def __init__(self):
            self.calls = []

        def set_xticks(self, ticks, labels=None):
            self.calls.append((list(ticks), labels))

    new_canvas = _NewCanvas()
    old_canvas = _OldCanvas()

    assert _set_xticks(new_canvas, [0], labels=["a"], rotation=45, ha="right") is True
    assert new_canvas.calls == [([0], ["a"], {"rotation": 45, "ha": "right"})]

    assert _set_xticks(old_canvas, [0], labels=["a"], rotation=45, ha="right") is False
    assert old_canvas.calls == [([0], ["a"])]


def test_plot_durations_comparison(tmp_path):
    file_one = tmp_path / "run_one.h5"
    file_two = tmp_path / "run_two.h5"
    out_file = tmp_path / "durations_plot.png"

    _write_sample_h5(file_one, _sample_file_data(2, 10, 20))
    _write_sample_h5(file_two, _sample_file_data(2, 20, 40))

    runs = [read_h5(file_one), read_h5(file_two)]

    saved_paths = plot_durations(
        runs,
        metric="avg",
        filepath=out_file,
        show=False,
        verbose=False,
    )

    assert len(saved_paths) == 1
    metric_file = out_file
    assert metric_file.exists()
    assert metric_file.stat().st_size > 0


def test_plot_timeline_density_exports_binned_data(tmp_path):
    file_path = tmp_path / "density.h5"
    image_path = tmp_path / "density.png"
    data_path = tmp_path / "density.csv"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))
    plot_timeline_density(
        read_h5(file_path),
        bins=4,
        start_time=0.0,
        end_time=1e-7,
        filepath=image_path,
        data_filepath=data_path,
        verbose=False,
    )
    assert image_path.exists() and image_path.stat().st_size > 0
    assert data_path.read_text(encoding="utf-8").count("\n") == 9


def _nested_file_data(rank_count=1):
    """One outer region per rank, with two children and some self time."""
    return {
        rank: {
            "step": ([0, 1000], [500, 1500]),
            "assemble": ([10], [110]),
            "solve": ([200], [400]),
            "inner": ([250], [300]),
        }
        for rank in range(rank_count)
    }


def test_stacked_segments_split_self_time_from_children(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())
    run = read_h5(file_path)

    _, members = _group_regions([region.name for region in run.get_regions()], None)
    segments = _stacked_segments(run, members)

    # "step" spans 0-500 and 1000-1500: 100 ns in assemble, 200 in solve,
    # and everything else its own.
    assert segments["step"] == {"self": 700.0, "assemble": 100.0, "solve": 200.0}
    # "inner" is a child of "solve", not of "step" - only direct children
    # become segments, and solve's self time excludes it.
    assert segments["solve"] == {"self": 150.0, "inner": 50.0}
    assert segments["inner"] == {"self": 50.0}


def test_stacked_segments_fold_same_bar_nesting_into_self(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())
    run = read_h5(file_path)

    names = [region.name for region in run.get_regions()]
    _, members = _group_regions(names, {"solver": ["solve", "inner"]})
    segments = _stacked_segments(run, members)

    # "inner" nests inside "solve", and both are the same bar, so its time
    # stays in that bar's self time instead of becoming a segment of itself.
    assert segments["solver"] == {"self": 200.0}
    assert segments["step"]["solver"] == 200.0


def test_plot_durations_stacked_bars_sum_to_the_plain_bar(tmp_path):
    file_path = tmp_path / "nested.h5"
    data_path = tmp_path / "durations.csv"
    _write_sample_h5(file_path, _nested_file_data())

    saved_paths = plot_durations(
        read_h5(file_path),
        metric="total",
        stack_children=True,
        filepath=tmp_path / "durations.png",
        data_filepath=data_path,
        show=False,
        verbose=False,
    )

    assert len(saved_paths) == 1
    rows = list(csv.DictReader(data_path.open()))
    assert {row["segment"] for row in rows} == {"self", "assemble", "solve", "inner"}
    stacked = sum(
        float(row["value_seconds"]) for row in rows if row["region"] == "step"
    )
    # 500 + 500 ns of "step", split across its own time and its children.
    assert stacked == pytest.approx(1000 / 1e9)
    # A row per segment a bar has, not per segment any bar has: every bar
    # keeps its own time, and a child only appears under its parent.
    assert sorted(
        (row["region"], row["segment"]) for row in rows if row["segment"] != "self"
    ) == [("solve", "inner"), ("step", "assemble"), ("step", "solve")]
    assert len([row for row in rows if row["segment"] == "self"]) == 4


def test_plot_durations_rejects_stacking_a_min_or_max(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())

    with pytest.raises(ValueError, match="stack_children"):
        plot_durations(
            read_h5(file_path),
            metric="max",
            stack_children=True,
            show=False,
            verbose=False,
        )


def _plotly_figure(plot_func, *args, **kwargs):
    """Render one plot to a Plotly figure, hover text included."""
    pytest.importorskip("plotly")
    return plot_func(
        *args,
        backend="plotly",
        return_fig=True,
        show=False,
        verbose=False,
        **kwargs,
    )


def _hover_texts(figure):
    """Every hover string in a figure, flattened out of its traces."""
    texts = []
    for trace in figure.data:
        hovertext = getattr(trace, "hovertext", None)
        if hovertext is None:
            continue
        if isinstance(hovertext, str):
            texts.append(hovertext)
            continue
        for entry in hovertext:
            texts.extend(entry if isinstance(entry, (list, tuple)) else [entry])
    return [text for text in texts if text]


def test_hover_summary_reports_every_statistic_the_region_does(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())
    region = read_h5(file_path).get_region("step")

    text = _hover_summary(region)
    lines = text.split("<br>")

    assert lines[0] == "<b>step</b>"
    # The hover box is the region's own get_summary(), not a second list of
    # statistics that could drift from it.
    # The heading replaces "name"; "inclusive_duration" is an alias of
    # "total_duration" and is not repeated.
    assert len(lines) == 1 + len(region.get_summary()) - 2
    assert "calls: 2" in lines
    assert any(line.startswith("total: 1e-06 s") for line in lines)


def test_hover_summary_survives_a_broken_call_graph(tmp_path):
    file_path = tmp_path / "overlapping.h5"
    # "solve" starts inside "setup" and ends after it: no nesting, so no
    # exclusive time - but the other statistics are still recorded.
    _write_sample_h5(
        file_path,
        {0: {"setup": ([0], [100]), "solve": ([20], [220])}},
    )
    region = read_h5(file_path).get_region("setup")

    text = _hover_summary(region)

    assert "calls: 1" in text
    assert "self:" not in text


def test_plotly_duration_bars_hover_with_the_region_summary(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())

    figure = _plotly_figure(plot_durations, read_h5(file_path))

    texts = _hover_texts(figure)
    assert len(texts) == 4  # one per region bar
    assert any(text.startswith("<b>step</b>") for text in texts)
    assert all("calls: " in text and "total: " in text for text in texts)


def test_plotly_combined_duration_bar_names_its_members(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())

    figure = _plotly_figure(
        plot_durations,
        read_h5(file_path),
        combine_regions={"work": ["assemble", "solve"]},
    )

    # A combined bar has no region object behind it, so it says what it
    # pools instead of borrowing one member's summary.
    combined = [text for text in _hover_texts(figure) if text.startswith("<b>work")]
    assert combined and "combines: assemble, solve" in combined[0]


def test_plotly_gantt_hover_names_the_rank_and_the_call(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data(rank_count=2))

    figure = _plotly_figure(plot_gantt, read_h5(file_path))

    texts = _hover_texts(figure)
    assert any(text.startswith("<b>step (rank 1)</b>") for text in texts)
    assert all("this call: " in text for text in texts)


def test_plotly_flame_hover_names_each_call(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())

    figure = _plotly_figure(plot_flame, read_h5(file_path))

    # maxplotlib draws flame frames as a single Bar trace, one frame per
    # point, and carries hover text on that trace directly. Additional
    # zero-point traces provide the region-color legend.
    assert figure.data[0].type == "bar"
    texts = _hover_texts(figure)
    assert len(texts) == 5  # one per call
    assert any(
        "call: step &gt; solve" in text or "call: step > solve" in text
        for text in texts
    )


def test_plotly_flame_shows_frame_names_and_tight_depth_rows(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())

    figure = _plotly_figure(plot_flame, read_h5(file_path))
    trace = figure.data[0]

    assert trace.width == 1.0
    assert figure.layout.bargap == 0
    assert figure.layout.legend.title.text == "Regions"
    assert {trace.name for trace in figure.data[1:]}.issuperset(
        {"step", "solve", "assemble"},
    )


def test_plotly_heatmap_hovers_each_rank_region_cell(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data(rank_count=2))

    figure = _plotly_figure(plot_rank_heatmap, read_h5(file_path))

    texts = _hover_texts(figure)
    assert len(texts) == 2 * 4  # ranks x regions
    assert any(text.startswith("<b>solve (rank 1)</b>") for text in texts)


def test_plotly_scaling_hover_describes_the_run_behind_each_point(tmp_path):
    slow, fast = tmp_path / "slow.h5", tmp_path / "fast.h5"
    _write_sample_h5(slow, _sample_file_data(1, 10, 40), {"num_ranks": 1})
    _write_sample_h5(fast, _sample_file_data(2, 10, 20), {"num_ranks": 2})

    figure = _plotly_figure(plot_speedup, [read_h5(slow), read_h5(fast)])

    texts = _hover_texts(figure)
    assert any("@ num_ranks = 2" in text for text in texts)
    assert all("speedup: " in text for text in texts)


def test_plotly_timeseries_hover_sits_on_the_line_not_the_band(tmp_path):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())

    figure = _plotly_figure(plot_duration_timeseries, read_h5(file_path))

    with_hover = [trace for trace in figure.data if trace.hovertext is not None]
    # One band plus one line per region; only the lines carry hover.
    assert len(figure.data) == 8
    assert len(with_hover) == 4


def test_plotly_hover_is_written_into_the_exported_html(tmp_path):
    pytest.importorskip("plotly")
    file_path = tmp_path / "nested.h5"
    out_file = tmp_path / "imbalance.html"
    _write_sample_h5(file_path, _nested_file_data(rank_count=2))

    # plot_imbalance renders without handing back a figure, so the exported
    # document is where its hover text can be checked.
    plot_imbalance(
        read_h5(file_path),
        filepath=str(out_file),
        backend="plotly",
        show=False,
        verbose=False,
    )

    assert "step (rank 1)" in out_file.read_text(encoding="utf-8")


def test_matplotlib_plots_skip_building_hover_text(tmp_path, monkeypatch):
    file_path = tmp_path / "nested.h5"
    _write_sample_h5(file_path, _nested_file_data())

    def fail(*args, **kwargs):
        raise AssertionError("hover text must not be built for matplotlib")

    monkeypatch.setattr("scope_profiler.plotting_scripts._hover_summary", fail)
    plot_durations(
        read_h5(file_path),
        filepath=tmp_path / "durations.png",
        show=False,
        verbose=False,
    )


def test_simple_plotext_backend_writes_terminal_plot(tmp_path):
    file_path = tmp_path / "run.h5"
    out_file = tmp_path / "durations.txt"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))

    saved_paths = plot_durations(
        read_h5(file_path),
        metric="avg",
        filepath=out_file,
        backend="plotext",
        show=False,
        verbose=False,
    )

    assert saved_paths == [out_file]
    assert "Region duration comparison" in out_file.read_text()


def test_pyvis_backend_rejects_flame_before_rendering(tmp_path, capsys):
    """PyVis only renders the explicit callgraph, not time-based charts."""
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))

    with pytest.raises(SystemExit):
        main(["flame", str(file_path), "--backend", "pyvis"])

    assert "pyvis supports the interactive callgraph only" in capsys.readouterr().err


def test_plot_helpers_can_return_rendered_figures(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))
    results = read_h5(file_path)

    fig, axes = plot_gantt(results, return_fig=True, show=False, verbose=False)
    assert fig is not None
    assert axes is not None

    fig, axes = plot_durations(
        results,
        metric="avg",
        return_fig=True,
        show=False,
        verbose=False,
    )
    assert fig is not None
    assert axes is not None


def test_duration_timeseries_bands_span_ranks(tmp_path):
    file_path = tmp_path / "run.h5"
    # Two calls of "solve" per rank, with rank 1 slower on the second call, so
    # the band has to widen between the two points.
    _write_sample_h5(
        file_path,
        {
            0: {"solve": ([0, 100], [10, 110])},
            1: {"solve": ([0, 100], [20, 140])},
        },
    )
    results = read_h5(file_path)

    series = _duration_timeseries(results.get_region("solve"), None, 0.0)

    assert list(series["num_ranks"]) == [2, 2]
    assert series["min"] == pytest.approx(_seconds([10, 10]))
    assert series["max"] == pytest.approx(_seconds([20, 40]))
    assert series["mean"] == pytest.approx(_seconds([15, 25]))
    assert series["time"] == pytest.approx(_seconds([0, 100]))


def test_duration_timeseries_handles_ragged_call_counts(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(
        file_path,
        {
            0: {"solve": ([0, 100], [10, 130])},
            1: {"solve": ([0], [20])},
        },
    )
    results = read_h5(file_path)

    series = _duration_timeseries(results.get_region("solve"), None, 0.0)

    # The second call exists on rank 0 only, so its band collapses to a point.
    assert list(series["num_ranks"]) == [2, 1]
    assert series["min"] == pytest.approx(_seconds([10, 30]))
    assert series["max"] == pytest.approx(_seconds([20, 30]))


def test_duration_timeseries_respects_rank_selection(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(
        file_path,
        {
            0: {"solve": ([0], [10])},
            1: {"solve": ([0], [50])},
        },
    )
    results = read_h5(file_path)

    series = _duration_timeseries(results.get_region("solve"), [0], 0.0)

    assert list(series["num_ranks"]) == [1]
    assert series["min"] == pytest.approx(series["max"])
    assert series["max"] == pytest.approx(_seconds([10]))


def test_plot_duration_timeseries_export_data_json(tmp_path):
    file_path = tmp_path / "run.h5"
    data_file = tmp_path / "duration_timeseries_data.json"

    _write_sample_h5(file_path, _sample_file_data(2, 10, 20))
    results = read_h5(file_path)

    plot_duration_timeseries(
        results,
        filepath=tmp_path / "duration_timeseries_plot.png",
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
    )

    assert (tmp_path / "duration_timeseries_plot.png").stat().st_size > 0
    payload = json.loads(data_file.read_text(encoding="utf-8"))
    assert {point["region"] for point in payload["points"]} == {"setup", "solve"}
    for point in payload["points"]:
        assert point["min_duration_seconds"] <= point["mean_duration_seconds"]
        assert point["mean_duration_seconds"] <= point["max_duration_seconds"]
        assert point["num_ranks"] == 2
    assert set(payload["colors"]) == {"setup", "solve"}


def test_plot_gantt_combined(tmp_path):
    file_one = tmp_path / "run_one.h5"
    file_two = tmp_path / "run_two.h5"
    out_file = tmp_path / "gantt_plot.png"

    _write_sample_h5(file_one, _sample_file_data(2, 10, 20))
    _write_sample_h5(file_two, _sample_file_data(2, 20, 40))

    runs = [read_h5(file_one), read_h5(file_two)]

    plot_gantt(runs, filepath=out_file, show=False, verbose=False)

    assert out_file.exists()
    assert out_file.stat().st_size > 0


def test_plot_durations_renders_a_long_native_region_name(tmp_path):
    file_path = tmp_path / "native.h5"
    # Demangled C++ signatures can easily exceed 500 characters.  The label
    # margin must not cross Matplotlib's top boundary as the figure grows.
    region_name = "bool solve(" + "const SomeTemplate<Argument> &, " * 20 + ")"
    _write_sample_h5(file_path, {0: {region_name: ([0], [100])}})

    figure, _ = plot_durations(
        read_h5(file_path),
        return_fig=True,
        show=False,
        verbose=False,
    )

    assert figure.subplotpars.bottom < figure.subplotpars.top

    import matplotlib.pyplot as plt

    plt.close(figure)


def test_plot_gantt_puts_every_call_of_a_region_on_one_lane(tmp_path, monkeypatch):
    """Repeated calls of a region share one row per rank, not a row each."""
    h5_path = tmp_path / "run.h5"
    _write_sample_h5(
        h5_path,
        {
            rank: {
                "setup": ([0], [10]),
                "solve": ([20, 40, 60], [30, 50, 70]),
            }
            for rank in range(2)
        },
    )

    bars_by_lane = {}

    class _RecordingCanvas:
        """Collect what plot_gantt draws instead of rendering it."""

        def __init__(self, *args, **kwargs):
            self.lanes = None

        def gantt(self, tasks, start_times, durations, **kwargs):
            self.lanes = tasks
            for lane, start in enumerate(start_times):
                if not np.isnan(start):
                    bars_by_lane.setdefault(lane, []).append(float(start))

        def __getattr__(self, name):
            # set_yticks, set_xlim, set_title, ... are all no-ops here.
            return lambda *args, **kwargs: None

    from scope_profiler import plotting_scripts

    canvas = _RecordingCanvas()
    monkeypatch.setattr(
        plotting_scripts,
        "_get_canvas",
        lambda: lambda *a, **kw: canvas,
    )
    monkeypatch.setattr(plotting_scripts, "_render", lambda *a, **kw: None)

    plot_gantt(read_h5(h5_path), show=False, verbose=False)

    # One lane per (region, rank), and solve's three calls share their lane.
    assert canvas.lanes == [
        "setup (rank 0)",
        "setup (rank 1)",
        "solve (rank 0)",
        "solve (rank 1)",
    ]
    assert sorted(bars_by_lane) == [0, 1, 2, 3]
    assert [len(bars_by_lane[lane]) for lane in sorted(bars_by_lane)] == [1, 1, 3, 3]


def test_build_call_stack_reconstructs_nesting(tmp_path):
    # "outer" [0, 100) encloses two sequential "inner" calls, [10, 40) and
    # [50, 90), which in turn each enclose a "leaf" call.
    rank_regions = {
        0: {
            "outer": ([0], [100]),
            "inner": ([10, 50], [40, 90]),
            "leaf": ([15, 55], [20, 60]),
        },
    }
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, rank_regions)
    results = read_h5(file_path)
    calls = build_call_stack(results.get_regions(), rank=0)

    # Region.start_times converts stored nanoseconds to seconds.
    depths = {(call["name"], call["start"]): call["depth"] for call in calls}
    assert depths[("outer", 0.0)] == 0
    assert depths[("inner", 10e-9)] == 1
    assert depths[("inner", 50e-9)] == 1
    assert depths[("leaf", 15e-9)] == 2
    assert depths[("leaf", 55e-9)] == 2


def test_plot_flame_reconstructs_recursive_calls(tmp_path):
    out_file = tmp_path / "flame_plot.png"
    file_path = tmp_path / "run.h5"

    # Three nested "fib" calls emulating a self-recursive region: the
    # buffer-slot fix means each recursive call gets its own (start, end)
    # pair rather than overwriting the outer call's.
    rank_regions = {
        0: {
            "fib": ([0, 10, 60], [100, 90, 80]),
        },
    }
    _write_sample_h5(file_path, rank_regions)
    results = read_h5(file_path)

    fig, _ = plot_flame(
        results,
        filepath=out_file,
        show=False,
        verbose=False,
        return_fig=True,
    )

    assert out_file.exists()
    assert out_file.stat().st_size > 0
    assert fig.legends
    assert fig.legends[0].get_title().get_text() == "Regions"

    calls = build_call_stack(results.get_regions(), rank=0)
    assert len(calls) == 3
    depths = sorted(call["depth"] for call in calls)
    assert depths == [0, 1, 2]


def test_plot_flame_graph_aggregates_repeated_call_paths(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(
        file_path,
        {0: {"outer": ([0, 100], [100, 200]), "inner": ([10, 110], [50, 150])}},
    )

    figure = plot_flame_graph(
        read_h5(file_path),
        backend="plotly",
        show=False,
        verbose=False,
        return_fig=True,
    )
    frame = figure.data[0]

    assert list(frame.customdata) == ["outer", "inner"]
    assert list(frame.x) == [200e-9, 80e-9]
    assert list(frame.base) == [0.0, 0.0]


def test_plot_durations_exports_every_metric_to_one_file(tmp_path):
    profile = tmp_path / "run.h5"
    # Three calls of rising duration, so first and last differ from each
    # other and from min/max/avg.
    _write_sample_h5(profile, {0: {"solve": ([0, 10, 30], [1, 15, 90])}})
    run = read_h5(profile)
    data_file = tmp_path / "durations_data.json"
    out_file = tmp_path / "durations_plot.png"

    written = plot_durations(
        run,
        metrics=["total", "first", "last"],
        filepath=str(out_file),
        data_filepath=data_file,
        data_format="json",
        show=False,
        verbose=False,
    )

    # One figure per metric, each under its own name: a shared name would
    # have every metric overwrite the last.
    assert [Path(path).name for path in written] == [
        "durations_plot_total.png",
        "durations_plot_first.png",
        "durations_plot_last.png",
    ]
    document = json.loads(data_file.read_text())
    assert document["metrics"] == ["total", "first", "last"]
    values = {
        bar["metric"]: bar["value_seconds"]
        for bar in document["bars"]
        if bar["region"] == "solve"
    }
    assert values["first"] == pytest.approx(1e-9)
    assert values["last"] == pytest.approx(60e-9)
    assert values["total"] == pytest.approx(66e-9)


def test_plot_durations_rejects_an_unknown_or_empty_metric_list(tmp_path):
    profile = tmp_path / "run.h5"
    _write_sample_h5(profile, {0: {"solve": ([0], [10])}})
    run = read_h5(profile)

    with pytest.raises(ValueError, match="Unknown metric"):
        plot_durations(run, metrics=["total", "median"], show=False, verbose=False)
    with pytest.raises(ValueError, match="at least one duration metric"):
        plot_durations(run, metrics=[], show=False, verbose=False)
    # first/last are a statistic over calls, not a sum, so they cannot be
    # decomposed into self time plus children.
    with pytest.raises(ValueError, match="stack_children does not apply"):
        plot_durations(
            run,
            metrics=["first"],
            stack_children=True,
            show=False,
            verbose=False,
        )


def test_plot_speedup(tmp_path):
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    file_four = tmp_path / "run_4.h5"
    out_file = tmp_path / "speedup_plot.png"

    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 50, 100))
    _write_sample_h5(file_four, _sample_file_data(4, 25, 50))

    runs = [
        read_h5(file_one),
        read_h5(file_two),
        read_h5(file_four),
    ]

    plot_speedup(runs, filepath=out_file, show=False, verbose=False)

    assert out_file.exists()
    assert out_file.stat().st_size > 0


def test_plot_weak_scaling(tmp_path):
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    file_four = tmp_path / "run_4.h5"
    out_file = tmp_path / "weak_scaling_plot.png"
    data_file = tmp_path / "weak_scaling_data.json"

    # Constant per-region runtime is ideal weak scaling.
    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 100, 200))
    _write_sample_h5(file_four, _sample_file_data(4, 100, 200))
    runs = [read_h5(path) for path in (file_one, file_two, file_four)]

    plot_weak_scaling(
        runs,
        filepath=out_file,
        data_filepath=data_file,
        data_format="json",
        show=False,
        verbose=False,
    )

    assert out_file.exists()
    points = json.loads(data_file.read_text())["points"]
    assert {point["normalized_runtime"] for point in points} == {1.0}


def test_plot_weak_scaling_efficiency(tmp_path):
    paths = [tmp_path / f"run_{n}.h5" for n in (1, 2, 4)]
    # The same work per rank at every scale, taking 100, 125 and 200 units:
    # ideal weak scaling would have held at 100 throughout.
    for path, ranks, duration in zip(paths, (1, 2, 4), (100, 125, 200)):
        _write_sample_h5(path, _sample_file_data(ranks, 10, duration))
    runs = [read_h5(path) for path in paths]
    data_file = tmp_path / "weak_efficiency.json"
    out_file = tmp_path / "weak_efficiency.png"

    plot_weak_scaling_efficiency(
        runs,
        filepath=out_file,
        data_filepath=data_file,
        data_format="json",
        show=False,
        verbose=False,
    )

    assert out_file.exists()
    document = json.loads(data_file.read_text())
    assert document["plot"] == "weak_scaling_efficiency"
    efficiencies = {
        point["num_ranks"]: point["efficiency"]
        for point in document["points"]
        if point["region"] == "solve"
    }
    # Baseline runtime over runtime - no division by an ideal speedup, which
    # is what separates this from plot_scaling_efficiency.
    assert efficiencies == {1: 1.0, 2: 0.8, 4: 0.5}


def test_weak_scaling_efficiency_rejects_unequal_work_per_rank(tmp_path):
    paths = [tmp_path / f"run_{n}.h5" for n in (1, 2)]
    for path, ranks in zip(paths, (1, 2)):
        _write_sample_h5(path, _sample_file_data(ranks, 10, 100))
    runs = [read_h5(path) for path in paths]

    # A study that kept the problem fixed is a strong-scaling study; plotting
    # it as weak-scaling efficiency would silently compare unlike runs.
    with pytest.raises(ValueError, match="same work per rank"):
        plot_weak_scaling_efficiency(
            runs,
            work_per_rank=[1000, 500],
            data_format="json",
            show=False,
            verbose=False,
        )

    with pytest.raises(ValueError, match="one value per profiling file"):
        plot_weak_scaling_efficiency(
            runs,
            work_per_rank=[1000],
            show=False,
            verbose=False,
        )

    # Equal work passes, and is recorded for whoever reads the export.
    data_file = tmp_path / "weak_efficiency.json"
    plot_weak_scaling_efficiency(
        runs,
        work_per_rank=[1000, 1000],
        data_filepath=data_file,
        data_format="json",
        show=False,
        verbose=False,
    )
    assert json.loads(data_file.read_text())["options"]["work_per_rank"] == 1000


def test_plot_rank_heatmap(tmp_path):
    file_path = tmp_path / "run.h5"
    out_file = tmp_path / "rank_heatmap.png"
    _write_sample_h5(
        file_path,
        {
            0: {"setup": ([0], [10]), "solve": ([20], [120])},
            1: {"setup": ([0], [20]), "solve": ([20], [220])},
        },
    )
    results = read_h5(file_path)

    fig, axes = plot_rank_heatmap(
        results,
        filepath=out_file,
        return_fig=True,
        show=False,
        verbose=False,
    )

    assert out_file.exists()
    assert fig is not None
    assert axes is not None


def test_plot_scaling_efficiency(tmp_path):
    paths = [tmp_path / f"run_{n}.h5" for n in (1, 2, 4)]
    # Runtime grows by 1.0, 1.25, 1.5 while ideal speedup grows by 1, 2, 4.
    for path, ranks, duration in zip(paths, (1, 2, 4), (100, 125, 150)):
        _write_sample_h5(path, _sample_file_data(ranks, 10, duration))
    runs = [read_h5(path) for path in paths]
    data_file = tmp_path / "efficiency.json"

    plot_scaling_efficiency(
        runs,
        data_filepath=data_file,
        data_format="json",
        show=False,
        verbose=False,
    )

    efficiencies = {
        point["efficiency"]
        for point in json.loads(data_file.read_text())["points"]
        if point["region"] == "solve"
    }
    assert efficiencies == {1.0, 0.4, 1 / 6}


def test_plot_speedup_x_field_omp_num_threads(tmp_path):
    file_4 = tmp_path / "threads_4.h5"
    file_1 = tmp_path / "threads_1.h5"
    file_2 = tmp_path / "threads_2.h5"

    # Written out of numeric order to confirm the x-axis is sorted
    # numerically rather than following file/CLI order.
    _write_sample_h5(
        file_4,
        _sample_file_data(1, 25, 50),
        metadata={"omp_num_threads": 4},
    )
    _write_sample_h5(
        file_1,
        _sample_file_data(1, 100, 200),
        metadata={"omp_num_threads": 1},
    )
    _write_sample_h5(
        file_2,
        _sample_file_data(1, 50, 100),
        metadata={"omp_num_threads": 2},
    )
    runs = [
        read_h5(file_4),
        read_h5(file_1),
        read_h5(file_2),
    ]

    data_file = tmp_path / "speedup_data.csv"
    plot_speedup(
        runs,
        x_field="omp_num_threads",
        show=False,
        verbose=False,
        data_filepath=data_file,
    )

    rows = [row.split(",") for row in data_file.read_text().strip().splitlines()[1:]]
    thread_values = sorted({int(row[1]) for row in rows})
    assert thread_values == [1, 2, 4]

    # Baseline (1 thread) should have speedup 1.0 for both regions.
    baseline_speedups = {float(row[2]) for row in rows if row[1] == "1"}
    assert baseline_speedups == {1.0}


def test_plot_speedup_x_field_total_cores(tmp_path):
    file_small = tmp_path / "small.h5"
    file_big = tmp_path / "big.h5"

    _write_sample_h5(
        file_small,
        _sample_file_data(1, 100, 200),
        metadata={"omp_num_threads": 1},
    )
    _write_sample_h5(
        file_big,
        _sample_file_data(2, 25, 50),
        metadata={"omp_num_threads": 2},
    )
    runs = [read_h5(file_small), read_h5(file_big)]

    data_file = tmp_path / "speedup_data.csv"
    plot_speedup(
        runs,
        x_field="total_cores",
        show=False,
        verbose=False,
        data_filepath=data_file,
    )

    rows = [row.split(",") for row in data_file.read_text().strip().splitlines()[1:]]
    core_values = sorted({int(row[1]) for row in rows})
    # file_small: 1 rank * 1 thread = 1; file_big: 2 ranks * 2 threads = 4.
    assert core_values == [1, 4]


def test_plot_speedup_categorical_field_preserves_cli_order_and_skips_ideal_line(
    tmp_path,
    monkeypatch,
):
    import matplotlib.pyplot as plt

    file_b = tmp_path / "b.h5"
    file_a = tmp_path / "a.h5"

    # Intentionally not alphabetically ordered on disk, so a value-based sort
    # would reorder them; the CLI order below (b, then a) must be preserved.
    _write_sample_h5(
        file_b,
        _sample_file_data(1, 50, 100),
        metadata={"build_variant": "b_variant"},
    )
    _write_sample_h5(
        file_a,
        _sample_file_data(1, 100, 200),
        metadata={"build_variant": "a_variant"},
    )
    runs = [read_h5(file_b), read_h5(file_a)]

    captured = {}
    original_close = plt.close

    def fake_close(fig=None):
        ax = fig.get_axes()[0]
        captured["labels"] = [line.get_label() for line in ax.get_lines()]
        captured["xticklabels"] = [t.get_text() for t in ax.get_xticklabels()]
        original_close(fig)

    monkeypatch.setattr(plt, "close", fake_close)

    # A figure is only built when the plot is actually saved or shown, so
    # write one out to inspect the axes maxplotlib produced.
    plot_speedup(
        runs,
        x_field="build_variant",
        filepath=str(tmp_path / "speedup.png"),
        show=False,
        verbose=False,
    )

    assert captured["xticklabels"] == ["b_variant", "a_variant"]
    assert "Ideal scaling" not in captured["labels"]


def test_plot_speedup_unknown_metadata_field_raises(tmp_path):
    file_a = tmp_path / "a.h5"
    file_b = tmp_path / "b.h5"
    _write_sample_h5(file_a, _sample_file_data(1, 10, 20))
    _write_sample_h5(file_b, _sample_file_data(2, 5, 10))
    runs = [read_h5(file_a), read_h5(file_b)]

    with pytest.raises(ValueError, match="not found"):
        plot_speedup(runs, x_field="nonexistent_field", show=False, verbose=False)


def test_post_processing_cli_supports_multiple_files(tmp_path):
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    file_four = tmp_path / "run_4.h5"
    output_dir = tmp_path / "figures"

    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 50, 100))
    _write_sample_h5(file_four, _sample_file_data(4, 25, 50))

    main(["quick", str(file_one), str(file_two), str(file_four), "-o", str(output_dir)])

    speedup_plot = output_dir / "speedup_plot.png"
    stats_json = output_dir / "region_statistics.json"

    durations_plot = output_dir / "durations_plot.png"
    assert durations_plot.exists()
    assert durations_plot.stat().st_size > 0
    assert speedup_plot.exists()
    assert speedup_plot.stat().st_size > 0
    assert stats_json.exists()
    assert stats_json.stat().st_size > 0
    payload = json.loads(stats_json.read_text(encoding="utf-8"))
    assert payload["units"]["durations"] == "seconds"
    assert payload["common_regions"] == ["setup", "solve"]
    assert len(payload["files"]) == 3
    assert payload["files"][0]["region_statistics"]["setup"]["count"] == 1
    assert payload["files"][1]["region_statistics"]["setup"]["count"] == 2
    assert payload["files"][2]["region_statistics"]["setup"]["count"] == 4


def test_post_processing_cli_defaults_when_plot_kind_is_omitted(tmp_path):
    file_one = tmp_path / "run_1.h5"
    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    output_dir = tmp_path / "figures"

    main([str(file_one), "-o", str(output_dir)])

    assert (output_dir / "gantt_plot.png").exists()
    assert (output_dir / "durations_plot.png").exists()
    assert not (output_dir / "flame_plot.png").exists()
    assert not (output_dir / "duration_timeseries_plot.png").exists()
    assert not (output_dir / "speedup_plot.png").exists()


def test_post_processing_cli_supports_wildcard_file_patterns(tmp_path):
    file_one = tmp_path / "file_1.h5"
    file_two = tmp_path / "file_2.h5"
    output_dir = tmp_path / "figures"

    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 50, 100))

    wildcard_pattern = str(tmp_path / "file_*.h5")
    main(["quick", wildcard_pattern, "-o", str(output_dir)])

    speedup_plot = output_dir / "speedup_plot.png"
    stats_json = output_dir / "region_statistics.json"

    durations_plot = output_dir / "durations_plot.png"
    assert durations_plot.exists()
    assert durations_plot.stat().st_size > 0
    assert speedup_plot.exists()
    assert speedup_plot.stat().st_size > 0
    assert stats_json.exists()
    payload = json.loads(stats_json.read_text(encoding="utf-8"))
    assert len(payload["files"]) == 2
    assert payload["common_regions"] == ["setup", "solve"]


def test_plot_gantt_export_data_json(tmp_path):
    file_path = tmp_path / "run.h5"
    data_file = tmp_path / "gantt_data.json"

    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))
    results = read_h5(file_path)

    plot_gantt(
        results,
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
    )

    payload = json.loads(data_file.read_text(encoding="utf-8"))
    assert {"setup", "solve"} <= set(payload["colors"])
    assert all(color.startswith("#") for color in payload["colors"].values())
    regions = {interval["region"] for interval in payload["intervals"]}
    assert regions == {"setup", "solve"}


def test_plot_gantt_export_data_json_carries_call_depth(tmp_path):
    file_path = tmp_path / "run.h5"
    data_file = tmp_path / "gantt_data.json"
    _write_sample_h5(
        file_path,
        {
            0: {
                "outer": ([0], [100]),
                "mid": ([10, 50], [40, 90]),
                "leaf": ([20], [30]),
            },
            # Overlapping without nesting: rank 1's depths are unknown.
            1: {"outer": ([0], [50]), "mid": ([25], [75])},
        },
    )
    results = read_h5(file_path)

    # The depth comes from the whole run, so excluding the parent keeps it.
    plot_gantt(
        results,
        include=["mid", "leaf"],
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
    )

    intervals = json.loads(data_file.read_text(encoding="utf-8"))["intervals"]
    assert sorted(
        (row["region"], row["depth"]) for row in intervals if row["rank"] == 0
    ) == [("leaf", 2), ("mid", 1), ("mid", 1)]
    assert all("depth" not in row for row in intervals if row["rank"] == 1)

    # leaf ran on rank 0 only; the CSV export skips rank 1 for it too.
    csv_file = tmp_path / "gantt_data.csv"
    plot_gantt(
        results,
        show=False,
        verbose=False,
        data_filepath=csv_file,
        data_format="csv",
    )
    rows = csv_file.read_text(encoding="utf-8").splitlines()[1:]
    assert sum(",leaf," in row for row in rows) == 1


def test_plot_flame_export_data_json(tmp_path, monkeypatch):
    file_path = tmp_path / "run.h5"
    data_file = tmp_path / "flame_data.json"

    rank_regions = {
        0: {
            "phase_a": ([0], [100]),
            "phase_b": ([200], [300]),
            "work": ([10, 210], [90, 290]),
        },
    }
    _write_sample_h5(file_path, rank_regions)
    with h5py.File(file_path, "a") as h5file:
        source_attrs = h5file["rank0/regions/work"].attrs
        source_attrs["source_file"] = "solver.py"
        source_attrs["source_lineno"] = 42
        source_attrs["source_text"] = "with ProfileManager.profile_region('work'):"
    results = read_h5(file_path)

    frame_labels = []

    class _RecordingCanvas:
        def __init__(self, *args, **kwargs):
            pass

        def flame_chart(self, labels, *args, **kwargs):
            frame_labels.extend(labels)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    from scope_profiler import plotting_scripts

    monkeypatch.setattr(plotting_scripts, "_get_canvas", lambda: _RecordingCanvas)
    monkeypatch.setattr(plotting_scripts, "_render", lambda *args, **kwargs: None)

    plot_flame(
        results,
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
    )

    payload = json.loads(data_file.read_text(encoding="utf-8"))
    assert payload["colors"]["work"].startswith("#")
    calls = {call["call_path"]: call for call in payload["calls"]}
    assert set(calls) == {"phase_a", "phase_a > work", "phase_b", "phase_b > work"}
    assert calls["phase_a > work"]["parent_call_id"] == calls["phase_a"]["call_id"]
    assert calls["phase_b > work"]["parent_call_id"] == calls["phase_b"]["call_id"]
    assert calls["phase_a > work"]["exclusive_duration_seconds"] == pytest.approx(80e-9)
    assert calls["phase_a > work"]["source_file"] == "solver.py"
    assert calls["phase_a > work"]["source_lineno"] == 42
    assert frame_labels == ["phase_a", "phase_a > work", "phase_b", "phase_b > work"]


def test_plot_durations_export_data_json(tmp_path):
    file_one = tmp_path / "run_one.h5"
    file_two = tmp_path / "run_two.h5"
    data_file = tmp_path / "durations_data.json"

    _write_sample_h5(file_one, _sample_file_data(2, 10, 20))
    _write_sample_h5(file_two, _sample_file_data(2, 20, 40))
    runs = [read_h5(file_one), read_h5(file_two)]

    plot_durations(
        runs,
        filepath=tmp_path / "durations_plot.png",
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
        metric="avg",
    )

    payload = json.loads(data_file.read_text(encoding="utf-8"))
    assert set(payload["metrics"]) == {"avg"}
    assert set(payload["colors"]) == {"run_one", "run_two"}
    assert all(color.startswith("#") for color in payload["colors"].values())
    assert {bar["metric"] for bar in payload["bars"]} == {"avg"}


def test_collect_region_statistics_includes_total_time(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(
        file_path,
        {0: {"solve": ([100 * 1_000_000_000], [130 * 1_000_000_000])}},
        metadata={
            "start_time_ns": 80 * 1_000_000_000,
            "finalize_time_ns": 140 * 1_000_000_000,
        },
    )

    payload = collect_region_statistics(read_h5(file_path))

    assert payload["files"][0]["total_time_seconds"] == pytest.approx(60.0)


def test_collect_region_statistics_total_time_none_without_metadata(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))

    payload = collect_region_statistics(read_h5(file_path))

    assert payload["files"][0]["total_time_seconds"] is None


def test_plot_durations_sort_by_and_top_n(tmp_path):
    file_path = tmp_path / "run.h5"
    # "solve" totals more than "setup" for every rank, so descending sort by
    # total puts it first regardless of region-declaration order.
    _write_sample_h5(
        file_path,
        {
            0: {"setup": ([0], [10]), "solve": ([20], [220])},
            1: {"setup": ([0], [10]), "solve": ([20], [220])},
        },
    )
    results = read_h5(file_path)
    data_file = tmp_path / "durations_data.json"

    plot_durations(
        results,
        filepath=tmp_path / "durations_plot.png",
        show=False,
        verbose=False,
        metric="total",
        sort_by="total",
        top_n=1,
        data_filepath=data_file,
        data_format="json",
    )

    payload = json.loads(data_file.read_text(encoding="utf-8"))
    assert {bar["region"] for bar in payload["bars"]} == {"solve"}


def test_plot_durations_log_scale_renders(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(2, 10, 20))
    results = read_h5(file_path)
    out_file = tmp_path / "durations_plot.png"

    plot_durations(
        results,
        filepath=out_file,
        show=False,
        verbose=False,
        metric="total",
        log_scale=True,
    )

    assert out_file.stat().st_size > 0


def test_plot_durations_combine_regions_pools_stats(tmp_path):
    file_path = tmp_path / "run.h5"
    ns = 1_000_000_000
    _write_sample_h5(
        file_path,
        {
            0: {
                "setup: read_input": ([0], [10 * ns]),
                "setup: init_grid": ([10 * ns], [15 * ns]),
                "solve": ([15 * ns], [35 * ns]),
            },
        },
    )
    results = read_h5(file_path)
    data_file = tmp_path / "durations_data.json"

    plot_durations(
        results,
        filepath=tmp_path / "durations_plot.png",
        show=False,
        verbose=False,
        metric="total",
        combine_regions={"setup": ["^setup:.*"]},
        data_filepath=data_file,
        data_format="json",
    )

    payload = json.loads(data_file.read_text(encoding="utf-8"))
    bars = {
        (bar["region"], bar["metric"]): bar["value_seconds"] for bar in payload["bars"]
    }
    assert {bar["region"] for bar in payload["bars"]} == {"setup", "solve"}
    assert bars[("setup", "total")] == pytest.approx(15.0)
    assert ("setup", "avg") not in bars
    assert bars[("solve", "total")] == pytest.approx(20.0)


def test_plot_durations_combine_regions_no_match_raises(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))
    results = read_h5(file_path)

    with pytest.raises(ValueError, match="matched no regions"):
        plot_durations(
            results,
            filepath=tmp_path / "durations_plot.png",
            show=False,
            verbose=False,
            combine_regions={"nope": ["^does_not_exist.*"]},
        )


def test_plot_durations_combine_regions_name_collision_raises(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))
    results = read_h5(file_path)

    with pytest.raises(ValueError, match="collide"):
        plot_durations(
            results,
            filepath=tmp_path / "durations_plot.png",
            show=False,
            verbose=False,
            combine_regions={"solve": ["^setup$"]},
        )


def test_post_processing_cli_combine_regions(tmp_path):
    file_path = tmp_path / "run.h5"
    output_dir = tmp_path / "figures"
    _write_sample_h5(
        file_path,
        {
            0: {
                "setup: read_input": ([0], [10]),
                "setup: init_grid": ([10], [15]),
                "solve": ([15], [35]),
            },
        },
    )

    main(
        [
            "durations",
            str(file_path),
            "-o",
            str(output_dir),
            "--combine-regions",
            "setup=^setup:.*",
        ],
    )

    plot_file = output_dir / "durations_plot.png"
    assert plot_file.exists()
    assert plot_file.stat().st_size > 0


def test_post_processing_cli_combine_regions_bad_spec_errors(tmp_path, capsys):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))

    with pytest.raises(SystemExit):
        main(["durations", str(file_path), "--combine-regions", "not-a-valid-spec"])

    assert "NAME=PATTERN" in capsys.readouterr().err


def test_plot_duration_histogram_export_data_json(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(
        file_path,
        {
            0: {"solve": ([0, 100, 200], [10, 130, 260])},
            1: {"solve": ([0, 100], [15, 135])},
        },
    )
    results = read_h5(file_path)
    data_file = tmp_path / "histogram_data.json"

    plot_duration_histogram(
        results,
        filepath=tmp_path / "histogram_plot.png",
        show=False,
        verbose=False,
        bins=5,
        data_filepath=data_file,
        data_format="json",
    )

    assert (tmp_path / "histogram_plot.png").stat().st_size > 0
    payload = json.loads(data_file.read_text(encoding="utf-8"))
    assert {b["region"] for b in payload["bins"]} == {"solve"}
    # Every recorded call lands in exactly one bin.
    assert sum(b["count"] for b in payload["bins"]) == 5


def test_plot_imbalance_export_data_json(tmp_path):
    file_path = tmp_path / "run.h5"
    # Rank 1 is twice as slow as rank 0 in "solve" - an obvious imbalance.
    _write_sample_h5(
        file_path,
        {
            0: {"solve": ([0], [10])},
            1: {"solve": ([0], [20])},
        },
    )
    results = read_h5(file_path)
    data_file = tmp_path / "imbalance_data.json"

    plot_imbalance(
        results,
        metric="total",
        filepath=tmp_path / "imbalance_plot.png",
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
    )

    assert (tmp_path / "imbalance_plot.png").stat().st_size > 0
    payload = json.loads(data_file.read_text(encoding="utf-8"))
    points = {point["rank"]: point["value_seconds"] for point in payload["points"]}
    assert points[0] == pytest.approx(_seconds([10])[0])
    assert points[1] == pytest.approx(_seconds([20])[0])
    mean_values = {point["mean_over_ranks_seconds"] for point in payload["points"]}
    assert len(mean_values) == 1
    assert mean_values.pop() == pytest.approx(_seconds([15])[0])


def _likwid_results(rank_values: dict[int, float]) -> ProfilingResults:
    """Build a ProfilingResults with one LIKWID region ("solve") per rank."""
    likwid = {
        rank: {
            "solve": LikwidRegionResult(
                tag="solve",
                group_name="FLOPS_DP",
                cpus=[rank],
                times=np.array([1.0]),
                call_counts=np.array([1]),
                metric_names=["MFlops/s"],
                metrics=np.array([[value]]),
            ),
        }
        for rank, value in rank_values.items()
    }
    return ProfilingResults(
        regions={},
        num_ranks=len(rank_values),
        likwid=likwid,
        file_path="synthetic.h5",
    )


def _roofline_results() -> ProfilingResults:
    return ProfilingResults(
        regions={},
        num_ranks=1,
        likwid={
            0: {
                "solve": LikwidRegionResult(
                    tag="solve",
                    group_name="FLOPS_DP",
                    cpus=[0, 1],
                    times=np.array([1.0, 2.0]),
                    call_counts=np.array([1, 1]),
                    metric_names=["DP [MFLOP/s]", "Memory bandwidth [MBytes/s]"],
                    metrics=np.array([[1000.0, 2000.0], [500.0, 500.0]]),
                ),
                "setup": LikwidRegionResult(
                    tag="setup",
                    group_name="FLOPS_DP",
                    cpus=[0],
                    times=np.array([0.5]),
                    call_counts=np.array([1]),
                    metric_names=["DP [MFLOP/s]", "Memory bandwidth [MBytes/s]"],
                    metrics=np.array([[500.0], [1000.0]]),
                ),
            },
        },
        file_path="synthetic.h5",
    )


def test_available_likwid_metrics_lists_metrics_and_events():
    results = _likwid_results({0: 500.0, 1: 550.0})

    assert available_likwid_metrics(results) == ["MFlops/s"]


def _perf_event_results():
    return ProfilingResults(
        regions={},
        num_ranks=1,
        perf_events={
            0: {
                "compute": PerfEventTotals(
                    calls=2,
                    values={"cycles": 100, "instructions": 300, "cache-misses": 2},
                ),
                "stream": PerfEventTotals(
                    calls=1,
                    values={"cycles": 200, "instructions": 100, "cache-misses": 20},
                ),
            },
        },
        file_path="synthetic.h5",
    )


def test_perf_event_metrics_and_plots(tmp_path):
    results = _perf_event_results()
    assert available_perf_event_metrics(results) == [
        "ipc",
        "cache-misses-per-ki",
        "cache-misses",
        "cycles",
        "instructions",
    ]

    output = tmp_path / "ipc.png"
    plot_perf_events(results, metric="ipc", filepath=output, show=False, verbose=False)
    assert output.stat().st_size > 0
    with pytest.raises(ValueError, match="unavailable"):
        plot_perf_events(results, metric="not-an-event", show=False, verbose=False)
    with pytest.raises(ValueError, match="None of the selected"):
        plot_perf_events(ProfilingResults({}), show=False, verbose=False)
    with pytest.raises(ValueError, match="No perf-event regions"):
        plot_perf_events(results, include="does-not-match", show=False, verbose=False)


def test_post_processing_cli_plots_perf_events(tmp_path):
    path = tmp_path / "perf.h5"
    payload = RankPayload(
        regions={"work": (np.asarray([0]), np.asarray([10]))},
        likwid={},
        likwid_environment={},
        perf_events={
            "work": PerfEventTotals(calls=1, values={"cycles": 10, "instructions": 20}),
        },
    )
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload)

    output = tmp_path / "ipc.png"
    main(["perf_events", str(path), "--metric", "ipc", "-o", str(output)])
    assert output.stat().st_size > 0


def test_plot_likwid_export_data_json(tmp_path):
    results = _likwid_results({0: 500.0, 1: 550.0})
    data_file = tmp_path / "likwid_data.json"

    plot_likwid(
        results,
        metric="MFlops/s",
        filepath=tmp_path / "likwid_plot.png",
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
    )

    assert (tmp_path / "likwid_plot.png").stat().st_size > 0
    payload = json.loads(data_file.read_text(encoding="utf-8"))
    assert payload["metric"] == "MFlops/s"
    values = {bar["series"]: bar["value"] for bar in payload["bars"]}
    assert values["rank 0"] == pytest.approx(500.0)
    assert values["rank 1"] == pytest.approx(550.0)


def test_plot_likwid_export_data_parquet(tmp_path):
    pd = pytest.importorskip("pandas")
    results = _likwid_results({0: 500.0, 1: 550.0})
    data_file = tmp_path / "likwid_data.parquet"

    plot_likwid(
        results,
        metric="MFlops/s",
        filepath=tmp_path / "likwid_plot.png",
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="parquet",
    )

    frame = pd.read_parquet(data_file)
    assert set(frame["series"]) == {"rank 0", "rank 1"}


def test_plot_likwid_without_likwid_data_raises(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))
    results = read_h5(file_path)

    with pytest.raises(ValueError, match="LIKWID"):
        plot_likwid(results, metric="MFlops/s", show=False, verbose=False)


def test_roofline_derives_per_region_intensity_and_exports_json(tmp_path):
    results = _roofline_results()
    points = collect_roofline_points(results)
    solve = next(point for point in points if point["region"] == "solve")
    assert solve["performance_gflops"] == pytest.approx(3.0)
    assert solve["bandwidth_gbs"] == pytest.approx(1.0)
    assert solve["arithmetic_intensity_flops_per_byte"] == pytest.approx(3.0)
    assert solve["runtime_seconds"] == pytest.approx(2.0)

    data_file = tmp_path / "roofline_data.json"
    payload = plot_roofline(
        results,
        peak_flops=10.0,
        peak_bandwidth=4.0,
        filepath=tmp_path / "roofline.png",
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
    )
    assert (tmp_path / "roofline.png").stat().st_size > 0
    assert payload["empirical_ceilings"] is False
    assert payload["roofline"][-1]["performance_gflops"] == pytest.approx(10.0)
    document = json.loads(data_file.read_text(encoding="utf-8"))
    assert document["plot"] == "roofline"
    assert len(document["points"]) == 2


def test_roofline_export_data_parquet(tmp_path):
    pd = pytest.importorskip("pandas")
    results = _roofline_results()
    parquet_file = tmp_path / "roofline_data.parquet"

    plot_roofline(
        results,
        peak_flops=10.0,
        peak_bandwidth=4.0,
        show=False,
        verbose=False,
        data_filepath=parquet_file,
        data_format="parquet",
    )

    frame = pd.read_parquet(parquet_file)
    assert set(frame["region"]) == {"solve", "setup"}


def test_roofline_filters_and_rejects_missing_or_invalid_metrics():
    results = _roofline_results()
    assert [
        point["region"] for point in collect_roofline_points(results, include="solve")
    ] == ["solve"]
    assert collect_roofline_points(results, flops_metric="missing") == []
    with pytest.raises(ValueError, match="No LIKWID roofline points"):
        plot_roofline(results, flops_metric="missing", show=False, verbose=False)
    with pytest.raises(ValueError, match="peak_flops"):
        plot_roofline(results, peak_flops=0, show=False, verbose=False)


def test_roofline_metric_detection_units_and_empirical_csv_export(tmp_path):
    from scope_profiler.plotting_scripts.roofline import (
        _find_metric,
        _metric_value,
        _rate_to_giga,
    )

    result = next(iter(_roofline_results().get_likwid_regions(0).values()))
    assert _metric_value(result, "missing") is None
    assert _find_metric(result, "missing", "flops") is None
    assert _find_metric(result, None, "unavailable") is None
    assert _rate_to_giga(1, "DP [GFLOP/s]", "flops") == pytest.approx(1)
    assert _rate_to_giga(1, "DP [MFLOP/s]", "flops") == pytest.approx(1e-3)
    assert _rate_to_giga(1, "DP [KFLOP/s]", "flops") == pytest.approx(1e-6)
    assert _rate_to_giga(1, "DP [FLOP/s]", "flops") == pytest.approx(1e-9)
    assert _rate_to_giga(1, "CPI", "flops") is None
    assert _rate_to_giga(
        1, "Memory bandwidth [GBytes/s]", "bandwidth"
    ) == pytest.approx(1)
    assert _rate_to_giga(
        1, "Memory bandwidth [KBytes/s]", "bandwidth"
    ) == pytest.approx(1e-6)
    assert _rate_to_giga(1, "Memory bandwidth [Bytes/s]", "bandwidth") == pytest.approx(
        1e-9
    )
    assert _rate_to_giga(
        1, "Memory bandwidth [GiBytes/s]", "bandwidth"
    ) == pytest.approx(2**30 / 1e9)
    assert _rate_to_giga(1, "Memory bandwidth [GB/s]", "bandwidth") is None
    assert collect_roofline_points(_roofline_results(), ranks=[9]) == []

    csv_file = tmp_path / "roofline_data.csv"
    payload = plot_roofline(
        _roofline_results(), data_filepath=csv_file, show=False, verbose=True
    )
    assert payload["empirical_ceilings"] is True
    assert csv_file.read_text(encoding="utf-8").startswith("file,region,rank,")


def test_roofline_cli_accepts_ceilings_and_metric_overrides():
    args = build_parser().parse_args(
        [
            "roofline",
            "run.h5",
            "--flops-metric",
            "DP [MFLOP/s]",
            "--bandwidth-metric",
            "Memory bandwidth [MBytes/s]",
            "--peak-flops",
            "1000",
            "--peak-bandwidth",
            "500",
        ],
    )
    assert args.peak_flops == 1000.0
    assert args.peak_bandwidth == 500.0


def test_roofline_helpers_are_available_from_the_top_level_api():
    import scope_profiler

    assert scope_profiler.collect_roofline_points is collect_roofline_points
    assert scope_profiler.plot_roofline is plot_roofline


def test_post_processing_cli_dispatches_roofline_and_plot_data(tmp_path, monkeypatch):
    profile = tmp_path / "run.h5"
    _write_sample_h5(profile, _sample_file_data(1, 10, 20))
    calls = []

    def fake_roofline(runs, **kwargs):
        calls.append((runs, kwargs))
        return {"points": []}

    monkeypatch.setattr(post_processing, "plot_roofline", fake_roofline)
    main(
        [
            "roofline",
            str(profile),
            "--peak-flops",
            "1000",
            "--peak-bandwidth",
            "500",
            "-o",
            str(tmp_path / "roofline.png"),
        ],
    )
    export_main(
        [
            "plot-data",
            str(profile),
            "--plots",
            "roofline",
            "-o",
            str(tmp_path / "data"),
        ],
    )
    assert calls[0][1]["peak_flops"] == 1000.0
    assert calls[0][1]["peak_bandwidth"] == 500.0
    assert calls[1][1]["data_filepath"].endswith("roofline_data.csv")


def test_post_processing_cli_plots_likwid_requires_metric(tmp_path):
    file_path = tmp_path / "run.h5"
    _write_sample_h5(file_path, _sample_file_data(1, 10, 20))

    with pytest.raises(SystemExit):
        main(["likwid", str(file_path), "-o", str(tmp_path / "figures")])


def test_post_processing_cli_new_plots_and_options(tmp_path):
    file_path = tmp_path / "run.h5"
    output_dir = tmp_path / "figures"
    _write_sample_h5(file_path, _sample_file_data(2, 10, 20))

    main(["durations", str(file_path), "-o", str(output_dir), "--sort-by", "total"])
    main(
        [
            "histogram",
            str(file_path),
            "-o",
            str(output_dir),
            "--log-scale",
            "--bins",
            "5",
        ],
    )
    main(["imbalance", str(file_path), "-o", str(output_dir), "--metric", "avg"])

    for name in ("durations_plot.png", "histogram_plot.png", "imbalance_plot.png"):
        plot_file = output_dir / name
        assert plot_file.exists()
        assert plot_file.stat().st_size > 0


def test_plot_speedup_export_data_json(tmp_path):
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    data_file = tmp_path / "speedup_data.json"

    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 50, 100))
    runs = [read_h5(file_one), read_h5(file_two)]

    plot_speedup(
        runs,
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
    )

    payload = json.loads(data_file.read_text(encoding="utf-8"))
    assert {"setup", "solve"} <= set(payload["colors"])
    assert all(color.startswith("#") for color in payload["colors"].values())
    assert {point["region"] for point in payload["points"]} == {"setup", "solve"}


def test_post_processing_cli_export_data_format_json(tmp_path):
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    output_dir = tmp_path / "figures"

    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 50, 100))

    export_main(
        [
            "plot-data",
            str(file_one),
            str(file_two),
            "-o",
            str(output_dir),
            "--format",
            "json",
            "--plots",
            "durations",
            "speedup",
        ],
    )

    for name in (
        "durations_data.json",
        "speedup_data.json",
    ):
        data_file = output_dir / name
        assert data_file.exists()
        json.loads(data_file.read_text(encoding="utf-8"))
        assert not (output_dir / name.replace(".json", ".csv")).exists()


def test_write_parquet_reports_missing_pandas_clearly(tmp_path, monkeypatch):
    from scope_profiler.plotting_scripts._utils import _write_parquet

    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="Parquet export requires pandas"):
        _write_parquet(tmp_path / "out.parquet", ["a"], [[1]])


def test_write_parquet_reports_a_missing_engine_clearly(tmp_path, monkeypatch):
    from scope_profiler.plotting_scripts._utils import _write_parquet

    pytest.importorskip("pandas")
    import pandas as pd

    def _no_engine(self, *args, **kwargs):
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _no_engine)
    with pytest.raises(ImportError, match="Parquet export requires a Parquet engine"):
        _write_parquet(tmp_path / "out.parquet", ["a"], [[1]])


def test_post_processing_cli_export_data_format_parquet(tmp_path):
    """Every tabular exporter also writes Parquet, alongside its own header."""
    pd = pytest.importorskip("pandas")
    file_path = tmp_path / "run.h5"
    output_dir = tmp_path / "figures"
    _write_sample_h5(file_path, _sample_file_data(2, 10, 20))

    export_main(
        [
            "plot-data",
            str(file_path),
            "-o",
            str(output_dir),
            "--format",
            "parquet",
            "--plots",
            "gantt",
            "durations",
            "callgraph",
            "flame_chart",
            "flame_graph",
            "histogram",
            "density",
            "imbalance",
            "rank_heatmap",
        ],
    )

    expected = {
        "gantt_data.parquet": {"file", "rank", "region", "start_seconds"},
        "durations_data.parquet": {"file", "region", "metric", "value_seconds"},
        "callgraph_data.parquet": {"call_id", "parent_id", "name", "depth"},
        "flame_chart_data.parquet": {"file", "rank", "call_id", "region"},
        "flame_graph_data.parquet": {"file", "rank", "call_id", "region"},
        "histogram_data.parquet": {"file", "region", "count"},
        "timeline_density_data.parquet": {"file", "region", "occupied_seconds"},
        "imbalance_data.parquet": {"file", "region", "rank", "value_seconds"},
        "rank_heatmap_data.parquet": {"file", "rank", "region"},
    }
    for name, expected_columns in expected.items():
        data_file = output_dir / name
        assert data_file.exists(), name
        frame = pd.read_parquet(data_file)
        assert not frame.empty
        assert expected_columns <= set(frame.columns)
        assert not (output_dir / name.replace(".parquet", ".csv")).exists()

    # region_statistics is always JSON: it is a nested document, not a table.
    assert (output_dir / "region_statistics.json").exists()
    assert not (output_dir / "region_statistics.parquet").exists()


def test_post_processing_cli_export_scaling_family_parquet(tmp_path):
    """speedup/weak_scaling/scaling_efficiency share scaling.py's exporter."""
    pd = pytest.importorskip("pandas")
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    output_dir = tmp_path / "figures"
    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 50, 100))

    export_main(
        [
            "plot-data",
            str(file_one),
            str(file_two),
            "-o",
            str(output_dir),
            "--format",
            "parquet",
            "--plots",
            "speedup",
            "weak_scaling",
            "scaling_efficiency",
        ],
    )

    for name in (
        "speedup_data.parquet",
        "weak_scaling_data.parquet",
        "scaling_efficiency_data.parquet",
    ):
        frame = pd.read_parquet(output_dir / name)
        assert not frame.empty
        assert "region" in frame.columns


def test_post_processing_cli_export_plot_data_without_images(tmp_path):
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    output_dir = tmp_path / "figures"

    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 50, 100))

    export_main(
        [
            "plot-data",
            str(file_one),
            str(file_two),
            "-o",
            str(output_dir),
            "--format",
            "json",
            "--plots",
            "durations",
            "speedup",
        ],
    )

    for name in (
        "durations_data.json",
        "speedup_data.json",
        "region_statistics.json",
    ):
        assert (output_dir / name).exists()

    assert list(output_dir.glob("*.png")) == []


def test_plot_data_with_writes_the_companion_exports_a_dashboard_embeds(tmp_path):
    """`--with` saves a second and third pass over the same profiles.

    A page that shows a call tree and a timeline next to the charts used to
    need three `scope-profiler export` invocations reading the same files.
    """
    profile = tmp_path / "run.h5"
    output_dir = tmp_path / "figures"
    # The .prof and speedscope exports reconstruct a call tree, so the sample
    # has to be properly nested; the flat one raises NestingError by design.
    _write_sample_h5(profile, _nested_file_data(2))

    export_main(
        [
            "plot-data",
            str(profile),
            "-o",
            str(output_dir),
            "--format",
            "json",
            "--plots",
            "gantt",
            "--with",
            "prof",
            "speedscope",
        ],
    )

    assert (output_dir / "gantt_data.json").exists()
    assert (output_dir / "profile.speedscope.json").exists()
    assert list(output_dir.glob("profile*.prof")), "no .prof written"
    # A companion is opt-in: the same export without --with writes plot data
    # only, which is what every existing caller relies on.
    plain = tmp_path / "plain"
    export_main(
        [
            "plot-data",
            str(profile),
            "-o",
            str(plain),
            "--format",
            "json",
            "--plots",
            "gantt",
        ],
    )
    assert not list(plain.glob("profile*"))


def test_plot_data_with_all_skips_a_companion_whose_extra_is_missing(
    tmp_path, monkeypatch
):
    """Asking for everything means whatever this install can produce.

    The flame graph needs the `pproc` extra. Letting its ImportError escape
    would throw away the plot data already written, so a bare `--with` reports
    the skip; naming the companion outright still fails, because then the
    caller asked for that file specifically.
    """
    profile = tmp_path / "run.h5"
    _write_sample_h5(profile, _nested_file_data(2))

    def refuse(*args, **kwargs):
        raise ImportError("export_flamegraph_svg needs flameprof")

    monkeypatch.setattr(post_processing, "export_flamegraph_svg", refuse)

    output_dir = tmp_path / "figures"
    export_main(
        [
            "plot-data",
            str(profile),
            "-o",
            str(output_dir),
            "--format",
            "json",
            "--plots",
            "gantt",
            "--with",
        ],
    )
    assert (output_dir / "gantt_data.json").exists()
    assert (output_dir / "profile.speedscope.json").exists()
    assert not (output_dir / "flamegraph.svg").exists()

    with pytest.raises(ImportError):
        export_main(
            [
                "plot-data",
                str(profile),
                "-o",
                str(tmp_path / "named"),
                "--format",
                "json",
                "--plots",
                "gantt",
                "--with",
                "flamegraph",
            ],
        )


def test_every_plot_data_document_carries_the_format_envelope(tmp_path):
    """The envelope is what lets a consumer dispatch on the file itself.

    It is stamped centrally in `_write_json`, so this covers every kind the
    export can write rather than the handful that once stamped it by hand.
    """
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    output_dir = tmp_path / "figures"

    _write_sample_h5(file_one, _sample_file_data(2, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(4, 50, 100))

    export_main(
        [
            "plot-data",
            str(file_one),
            str(file_two),
            "-o",
            str(output_dir),
            "--format",
            "json",
            "--plots",
            "gantt",
            "density",
            "durations",
            "timeseries",
            "histogram",
            "imbalance",
            "rank_heatmap",
            "speedup",
            "weak_scaling",
            "scaling_efficiency",
        ],
    )

    written = sorted(output_dir.glob("*.json"))
    assert len(written) >= 11
    kinds = set()
    for path in written:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["format"] == "scope-profiler-plot-data", path.name
        assert payload["format_version"] == 1, path.name
        kinds.add(payload["plot"])

    assert {
        "gantt",
        "density",
        "durations",
        "timeseries",
        "histogram",
        "imbalance",
        "rank_heatmap",
        "speedup",
        "weak_scaling",
        "scaling_efficiency",
        "region_statistics",
    } <= kinds


def test_pproc_keeps_every_requested_metric_in_one_durations_export(tmp_path):
    """Several --metrics used to leave only the last one in the export.

    Each metric was plotted by its own call, and every call was handed the
    same durations_data path and the same image path, so each rewrote the
    file the one before it had written.
    """
    profile = tmp_path / "run.h5"
    _write_sample_h5(profile, {0: {"solve": ([0, 10, 30], [1, 15, 90])}})
    output = tmp_path / "figures"
    metrics = ["total", "avg", "first", "last"]

    main(["durations", str(profile), "-o", str(output), "--metrics", *metrics])
    export_main(
        [
            "plot-data",
            str(profile),
            "-o",
            str(output),
            "--format",
            "json",
            "--plots",
            "durations",
            "--metrics",
            *metrics,
        ],
    )

    document = json.loads((output / "durations_data.json").read_text())
    assert document["metrics"] == ["total", "avg", "first", "last"]
    assert {bar["metric"] for bar in document["bars"]} == {
        "total",
        "avg",
        "first",
        "last",
    }
    assert sorted(path.name for path in output.glob("*.png")) == [
        "durations_plot_avg.png",
        "durations_plot_first.png",
        "durations_plot_last.png",
        "durations_plot_total.png",
    ]


def test_the_plotly_package_has_a_builder_for_every_exported_kind(tmp_path):
    """The JS package must keep up with the kinds the exporter can write.

    A new plot kind is otherwise only discovered to be unrenderable by whoever
    fetches its JSON in a browser. Reads the builder table out of the package
    source rather than running node, so the check costs nothing in CI.
    """
    package = (
        Path(__file__).resolve().parents[3] / "packages" / "plotly" / "src" / "index.js"
    )
    if not package.exists():  # pragma: no cover - an installed wheel has no packages/
        pytest.skip("the npm package is not part of an installed distribution")

    source = package.read_text(encoding="utf-8")
    table = re.search(r"PLOT_BUILDERS = \{(.*?)\n\};", source, re.DOTALL)
    assert table, "could not find PLOT_BUILDERS in the package source"
    builders = set(re.findall(r"^\s*(\w+):", table.group(1), re.MULTILINE))

    def nested(rank_count, scale):
        # Disjoint calls rather than _sample_file_data's overlapping pair: the
        # flame kinds reconstruct a call stack and reject improper nesting.
        return {
            rank: {
                "setup": ([0], [100 * scale]),
                "solve": ([200], [200 + 300 * scale]),
            }
            for rank in range(rank_count)
        }

    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    output_dir = tmp_path / "figures"
    _write_sample_h5(file_one, nested(2, 2))
    _write_sample_h5(file_two, nested(4, 1))

    # Every kind the export supports: `perf_events` is rejected outright and
    # `likwid` needs counters this run does not have.
    kinds = [
        name
        for name in _PLOT_CATALOG
        if name not in {"perf_events", "likwid", "roofline", "callgraph"}
    ]
    export_main(
        [
            "plot-data",
            str(file_one),
            str(file_two),
            "-o",
            str(output_dir),
            "--format",
            "json",
            "--plots",
            *kinds,
        ],
    )

    written = {
        json.loads(path.read_text(encoding="utf-8"))["plot"]
        for path in output_dir.glob("*.json")
    }
    assert written, "the export wrote nothing"
    assert written <= builders, (
        f"@scope-profiler/plotly has no builder for {sorted(written - builders)}"
    )


def test_scaling_exports_share_their_axis_options(tmp_path):
    """All three scaling kinds carry the baseline and label a chart needs."""
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    output_dir = tmp_path / "figures"

    _write_sample_h5(file_one, _sample_file_data(2, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(4, 50, 100))

    export_main(
        [
            "plot-data",
            str(file_one),
            str(file_two),
            "-o",
            str(output_dir),
            "--format",
            "json",
            "--plots",
            "speedup",
            "weak_scaling",
            "scaling_efficiency",
        ],
    )

    for name in ("speedup", "weak_scaling", "scaling_efficiency"):
        payload = json.loads(
            (output_dir / f"{name}_data.json").read_text(encoding="utf-8"),
        )
        assert payload["options"] == {
            "x_field": "num_ranks",
            "x_label": "MPI ranks",
            "baseline": 2,
        }
        assert all(color.startswith("#") for color in payload["colors"].values())


def test_post_processing_cli_single_plot_can_write_file(tmp_path):
    file_one = tmp_path / "run_1.h5"
    output_file = tmp_path / "duration.png"
    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))

    main(["durations", str(file_one), "-o", str(output_file)])

    assert output_file.exists()
    assert output_file.stat().st_size > 0


def test_rank_suffix_names_a_rank_only_with_others_to_tell_apart():
    from scope_profiler.plotting_scripts._utils import _hover_region, _rank_suffix

    assert _rank_suffix(1, 0) == ""
    assert _rank_suffix(4, 0) == " (rank 0)"
    # An unknown rank count keeps the rank, as before.
    assert _rank_suffix(None, 2) == " (rank 2)"

    class _Region:
        name = "solve"

        def __contains__(self, rank):
            return rank == 0

        def __getitem__(self, rank):
            return f"solve on {rank}"

    assert _hover_region(_Region(), [0], 1) == ("solve on 0", "solve")
    assert _hover_region(_Region(), [0], 2) == ("solve on 0", "solve (rank 0)")
    assert _hover_region(_Region(), [0]) == ("solve on 0", "solve (rank 0)")


def test_plot_gantt_leaves_the_rank_out_for_a_single_rank_run(tmp_path, monkeypatch):
    h5_path = tmp_path / "run.h5"
    _write_sample_h5(h5_path, _sample_file_data(1, 10, 20))

    class _RecordingCanvas:
        lanes = None

        def __init__(self, *args, **kwargs):
            pass

        def gantt(self, tasks, *args, **kwargs):
            _RecordingCanvas.lanes = tasks

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    from scope_profiler import plotting_scripts

    monkeypatch.setattr(
        plotting_scripts, "_get_canvas", lambda: lambda *a, **kw: _RecordingCanvas()
    )
    monkeypatch.setattr(plotting_scripts, "_render", lambda *a, **kw: None)

    data_path = tmp_path / "gantt.json"
    plot_gantt(
        read_h5(h5_path),
        show=False,
        verbose=False,
        data_filepath=data_path,
        data_format="json",
    )

    assert _RecordingCanvas.lanes == ["setup", "solve"]
    # The exported data tells the browser builders the same thing.
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    assert payload["file_ranks"] == {"run": 1}


def test_plot_speedup_over_nodes_is_a_scaling_axis(tmp_path):
    paths = []
    for index, (ranks, nodes) in enumerate([(4, 2), (2, 1), (8, 4)]):
        path = tmp_path / f"n{index}.h5"
        _write_sample_h5(
            path,
            _sample_file_data(ranks, 10, 400 // nodes),
            metadata={"num_nodes": nodes},
        )
        paths.append(path)

    data_file = tmp_path / "speedup.json"
    plot_speedup(
        [read_h5(path) for path in paths],
        x_field="num_nodes",
        show=False,
        verbose=False,
        data_filepath=data_file,
        data_format="json",
        backend="data-only",
    )
    payload = json.loads(data_file.read_text())
    assert payload["options"] == {
        "x_field": "num_nodes",
        "x_label": "nodes",
        "baseline": 1,
    }
    # Sorted by value, not file order, like any scaling axis.
    solve = [point for point in payload["points"] if point["region"] == "solve"]
    assert [point["num_nodes"] for point in solve] == [1, 2, 4]
    assert [point["speedup"] for point in solve] == pytest.approx([1, 2, 4])


def test_plot_speedup_over_nodes_names_a_file_without_a_node_count(tmp_path):
    old = tmp_path / "old.h5"
    new = tmp_path / "new.h5"
    _write_sample_h5(old, _sample_file_data(2, 0, 100))
    _write_sample_h5(new, _sample_file_data(4, 0, 50), metadata={"num_nodes": 2})

    with pytest.raises(ValueError, match=r"'num_nodes' not found .*old\.h5"):
        plot_speedup(
            [read_h5(old), read_h5(new)],
            x_field="num_nodes",
            show=False,
            verbose=False,
        )


def test_plot_durations_comparison_includes_regions_missing_from_a_run(tmp_path):
    base_path = tmp_path / "base.h5"
    other_path = tmp_path / "other.h5"
    data_path = tmp_path / "durations.json"
    _write_sample_h5(base_path, {0: {"setup": ([0], [10]), "old": ([20], [30])}})
    _write_sample_h5(other_path, {0: {"setup": ([0], [10]), "new": ([20], [40])}})

    plot_durations(
        [read_h5(base_path), read_h5(other_path)],
        data_filepath=data_path,
        data_format="json",
        backend="data-only",
        show=False,
        verbose=False,
    )

    names = {bar["region"] for bar in json.loads(data_path.read_text())["bars"]}
    assert names == {"setup", "old", "new"}


def test_plot_speedup_loglog_uses_base_two_log_axes(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    runs = []
    for num_ranks, scale in ((1, 1), (2, 2), (8, 4)):
        path = tmp_path / f"ranks_{num_ranks}.h5"
        _write_sample_h5(
            path,
            _sample_file_data(num_ranks, 100 // scale, 200 // scale),
        )
        runs.append(read_h5(path))

    captured = {}
    original_close = plt.close

    def fake_close(fig=None):
        ax = fig.get_axes()[0]
        captured["scales"] = (ax.get_xscale(), ax.get_yscale())
        captured["xticks"] = list(ax.get_xticks())
        captured["yticks"] = list(ax.get_yticks())
        captured["yticklabels"] = [t.get_text() for t in ax.get_yticklabels()]
        original_close(fig)

    monkeypatch.setattr(plt, "close", fake_close)

    data_file = tmp_path / "speedup.json"
    plot_speedup(
        runs,
        filepath=str(tmp_path / "speedup.png"),
        verbose=False,
        loglog=True,
        data_filepath=data_file,
        data_format="json",
    )

    assert captured["scales"] == ("log", "log")
    assert captured["xticks"] == [1, 2, 8]
    # Powers of two from the baseline up to the ideal speedup of 8.
    assert captured["yticks"] == [1, 2, 4, 8]
    assert captured["yticklabels"] == ["1", "2", "4", "8"]
    assert json.loads(data_file.read_text())["options"]["loglog"] is True


def test_plot_speedup_loglog_rejects_a_categorical_x_field(tmp_path):
    runs = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.h5"
        _write_sample_h5(
            path,
            _sample_file_data(1, 100, 200),
            metadata={"build_variant": name},
        )
        runs.append(read_h5(path))

    with pytest.raises(ValueError, match="log-log"):
        plot_speedup(runs, x_field="build_variant", verbose=False, loglog=True)


def test_power_of_two_tick_labels():
    from scope_profiler.plotting_scripts.scaling import (
        _power_of_two_label,
        _powers_of_two,
    )

    assert _powers_of_two([0.3, 1.0, 3.0]) == [0.25, 0.5, 1.0, 2.0, 4.0]
    assert [_power_of_two_label(t) for t in (0.25, 1.0, 4.0)] == ["1/4", "1", "4"]


def test_post_processing_cli_export_plot_data_loglog(tmp_path):
    file_one = tmp_path / "run_1.h5"
    file_two = tmp_path / "run_2.h5"
    output_dir = tmp_path / "figures"
    _write_sample_h5(file_one, _sample_file_data(1, 100, 200))
    _write_sample_h5(file_two, _sample_file_data(2, 50, 100))

    export_main(
        [
            "plot-data",
            str(file_one),
            str(file_two),
            "-o",
            str(output_dir),
            "--format",
            "json",
            "--plots",
            "speedup",
            "--loglog",
        ],
    )

    payload = json.loads((output_dir / "speedup_data.json").read_text())
    assert payload["options"]["loglog"] is True
