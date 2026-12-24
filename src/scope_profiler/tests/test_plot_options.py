"""The options and refusals of the counter and scaling plots, and their CLI."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scope_profiler import post_processing, read_h5
from scope_profiler.__main__ import main as cli_main
from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.likwid_data import LikwidRegionResult
from scope_profiler.plotting_scripts import (
    _utils,
    plot_likwid,
    plot_scaling_efficiency,
    plot_speedup,
    plot_weak_scaling,
)
from scope_profiler.profile_manager import RankPayload
from scope_profiler.tests.test_post_processing import _write_sample_h5

NS = 1_000_000_000


def _likwid_file(path, values):
    """One rank per value, each with the counters of a region "solve"."""
    with ProfilingWriter(path) as writer:
        for rank, value in enumerate(values):
            counters = LikwidRegionResult(
                tag="solve",
                group_name="CLOCK",
                cpus=[0, 1],
                times=np.array([1.0, 1.0]),
                call_counts=np.array([1, 1]),
                event_names=["CYCLES"],
                events=np.array([[4.0, 6.0]]),
                metric_names=["CPI"],
                metrics=np.array([[value, value + 1]]),
            )
            writer.write_rank(
                rank,
                RankPayload(
                    regions={"solve": (np.asarray([0]), np.asarray([NS]))},
                    likwid={"solve": counters},
                    likwid_environment={},
                ),
            )
    return path


@pytest.fixture
def scaling_runs(tmp_path):
    """Regions of 8 s, 4 s and 2 s on 1, 2 and 4 ranks."""
    runs = []
    for size in (1, 2, 4):
        path = tmp_path / f"n{size}.h5"
        end = 8 * NS // size
        _write_sample_h5(
            path,
            {rank: {"solve": ([0], [end]), "io": ([0], [NS])} for rank in range(size)},
            metadata={"machine": f"m{size}"},
        )
        runs.append(read_h5(path))
    return runs


def _points(path, key="points"):
    return json.loads(path.read_text(encoding="utf-8"))[key]


# --- LIKWID -----------------------------------------------------------------


def test_likwid_values_are_averaged_over_threads(tmp_path):
    run = read_h5(_likwid_file(tmp_path / "run.h5", [1.0, 3.0]))
    data = tmp_path / "data.json"
    options = {"data_filepath": data, "data_format": "json", "verbose": False}

    plot_likwid(run, metric="CPI", **options)
    assert [p["value"] for p in _points(data, "bars")] == [1.5, 3.5]
    plot_likwid(run, metric="CYCLES", ranks=1, log_scale=True, **options)
    assert [p["value"] for p in _points(data, "bars")] == [5.0]


def test_likwid_hover_shows_the_region_or_only_the_value(tmp_path):
    from scope_profiler.plotting_scripts.likwid import _likwid_bar_hover

    run = read_h5(_likwid_file(tmp_path / "run.h5", [1.0]))
    known = _likwid_bar_hover(run, 0, "solve", "rank 0", "CPI", 1.5)
    assert "solve - rank 0" in known and "CPI: 1.5" in known and "calls: 1" in known
    native = _likwid_bar_hover(run, 0, "native-only", "rank 0", "CPI", 2.0)
    assert native == "<b>native-only - rank 0</b><br>CPI: 2"


def test_likwid_plot_refuses_what_it_cannot_draw(tmp_path, scaling_runs):
    run = read_h5(_likwid_file(tmp_path / "run.h5", [1.0, 3.0]))
    with pytest.raises(ValueError, match="recorded LIKWID data"):
        plot_likwid(scaling_runs[0], metric="CPI")
    with pytest.raises(ValueError, match="No LIKWID data found"):
        plot_likwid(run, metric="CPI", ranks=7)
    with pytest.raises(ValueError, match="No regions matched"):
        plot_likwid(run, metric="CPI", include="nothing")
    with pytest.raises(ValueError, match="labels must match"):
        plot_likwid(run, metric="CPI", labels=["one"])


def test_likwid_plot_of_several_runs_names_run_and_rank(tmp_path, capsys):
    runs = [read_h5(_likwid_file(tmp_path / f"{n}.h5", [1.0, 2.0])) for n in "ab"]
    plot_likwid(runs, metric="CPI")
    assert "a (rank 0), a (rank 1), b (rank 0), b (rank 1)" in capsys.readouterr().out


def test_cli_draws_a_likwid_metric(tmp_path):
    path = _likwid_file(tmp_path / "run.h5", [1.0])
    output = tmp_path / "cpi.png"
    post_processing.main(["likwid", str(path), "--metric", "CPI", "-o", str(output)])
    assert output.read_bytes().startswith(b"\x89PNG")


# --- Scaling ----------------------------------------------------------------


@pytest.mark.parametrize(
    "plot", [plot_speedup, plot_weak_scaling, plot_scaling_efficiency]
)
def test_scaling_plots_refuse_too_little_data(scaling_runs, plot):
    with pytest.raises(ValueError, match="at least two"):
        plot(scaling_runs[:1])
    with pytest.raises(ValueError, match="No regions matched"):
        plot(scaling_runs, include="nothing")


def test_speedup_of_named_runs_uses_their_order(scaling_runs, tmp_path):
    data = tmp_path / "speedup.json"
    plot_speedup(
        scaling_runs,
        x_field="machine",
        include="solve",
        data_filepath=data,
        data_format="json",
    )
    assert [(p["machine"], p["speedup"]) for p in _points(data)] == [
        ("m1", 1.0),
        ("m2", 2.0),
        ("m4", 4.0),
    ]
    with pytest.raises(ValueError, match="log-log speedup plot needs"):
        plot_speedup(scaling_runs, x_field="machine", loglog=True)


def test_one_rank_can_be_given_as_a_number(scaling_runs, tmp_path):
    data = tmp_path / "speedup.json"
    for ranks in (0, [0]):
        plot_speedup(
            scaling_runs,
            ranks=ranks,
            include="solve",
            data_filepath=data,
            data_format="json",
        )
        assert [p["speedup"] for p in _points(data)] == [1.0, 2.0, 4.0]


def test_regions_missing_from_the_baseline_ranks_are_left_out(scaling_runs):
    # Only the 2- and 4-rank runs have a rank 1, so nothing has a baseline.
    for plot in (plot_speedup, plot_weak_scaling, plot_scaling_efficiency):
        with pytest.raises(ValueError, match="No valid"):
            plot(scaling_runs, ranks=1, verbose=False)


# --- Shared helpers ---------------------------------------------------------


def test_unknown_colormap_falls_back_to_the_fixed_palette():
    colors = _utils._get_cmap_colors("not-a-colormap", 3)
    assert colors == list(_utils._FALLBACK_COLORS[:3])
    assert _utils._to_hex((1.0, 0.0, 0.0, 1.0)) == "#ff0000"
    assert _utils._to_hex("red") == "red"


def test_hover_values_are_formatted_by_kind():
    assert _utils._hover_value("total_duration", 0.25) == "0.25 s"
    assert _utils._hover_value("num_calls", np.int64(3)) == "3"
    assert _utils._hover_value("num_calls", None) == "-"


def test_failed_plotly_image_export_explains_kaleido():
    class Figure:
        def update_layout(self, **layout):
            self.layout = layout

        def write_image(self, path):
            raise OSError("no browser")

    figure = Figure()
    canvas = SimpleNamespace(plot_plotly=lambda show: figure)
    with pytest.raises(RuntimeError, match="kaleido"):
        _utils._render(canvas, "out.png", False, "plotly", x_tick_rotation=45)
    assert figure.layout["xaxis_tickangle"] == 45


# --- Command line -----------------------------------------------------------


def test_plot_list_names_every_plot(capsys):
    post_processing.main(["list"])
    out = capsys.readouterr().out
    assert all(name in out for name in post_processing._PLOT_CATALOG)
    assert "(default)" in out and "(optional)" in out


def test_presets_leave_the_counter_plots_out():
    def selected(kind):
        return post_processing._selected_plots(SimpleNamespace(plot_kind=kind))

    assert selected("quick") == set(post_processing._QUICK_PLOTS)
    assert selected("all") == set(post_processing._PLOT_CATALOG) - {
        "likwid",
        "perf_events",
        "roofline",
    }
    assert selected("gantt") == {"gantt"}


def test_run_without_durations_lists_its_call_counts(tmp_path, capsys):
    region = SimpleNamespace(
        name="solve",
        regions={0: SimpleNamespace(num_calls=2), 1: SimpleNamespace(num_calls=3)},
    )
    run = SimpleNamespace(file_path="run.h5", get_regions=lambda: [region])
    post_processing._report_no_timing_data([run])
    out = capsys.readouterr().out
    assert "No timing data found" in out
    assert "run.h5:\n  solve: 5 calls" in out


def test_benchmark_compare_exit_code_follows_the_decision(tmp_path, capsys):
    def manifest(name, median):
        path = tmp_path / f"{name}.json"
        content = {
            "label": name,
            "total_time_seconds": {"median": median},
            "correctness": {"passed": True},
        }
        path.write_text(json.dumps(content), encoding="utf-8")
        return str(path)

    slow, fast = manifest("slow", 10.0), manifest("fast", 5.0)
    cli_main(["benchmark", "compare", slow, fast, "--json"])
    assert json.loads(capsys.readouterr().out)["decision"] == "keep"
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["benchmark", "compare", fast, slow])
    assert exc_info.value.code == 1
    assert json.loads(capsys.readouterr().out)["decision"] == "reject"
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["benchmark", "run", str(tmp_path / "missing.toml")])
    assert exc_info.value.code == 2
    assert "Could not read benchmark config" in capsys.readouterr().err
