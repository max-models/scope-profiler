"""The key bindings, plot settings and less common detail views of the TUI."""

import asyncio
import json
import sys

import h5py
import numpy as np
import pytest

from scope_profiler import tui
from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.likwid_data import LikwidRegionResult
from scope_profiler.profile_manager import RankPayload
from scope_profiler.tests.test_inspection import _write_sample_h5
from scope_profiler.tui import (
    BrowserNode,
    _build_textual_app_class,
    build_browser_model,
    node_detail_text,
    render_plot,
    render_plotext_text,
)

NS = 1_000_000_000


def _find(node, label):
    if node.label == label:
        return node
    for child in node.children:
        found = _find(child, label)
        if found is not None:
            return found
    return None


def _record(function, times, hits=(1, 5), region="solve"):
    return {
        "region": region,
        "filename": "/nowhere/app.py",
        "function": function,
        "first_lineno": 10,
        "line_numbers": np.asarray([11, 12])[: len(times)],
        "hits": np.asarray(hits)[: len(times)],
        "times": np.asarray(times, dtype=float),
        "unit": 1e-3,
    }


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "profile.h5"
    _write_sample_h5(
        path,
        {
            0: {"setup": ([0], [NS]), "solve": ([2 * NS], [4 * NS])},
            1: {"setup": ([0], [NS]), "solve": ([2 * NS], [5 * NS])},
        },
        metadata={"timestamp": "2026-08-20T12:00:00", "modules": ["gcc", "python"]},
    )
    return build_browser_model(path)


@pytest.fixture
def counters_model(tmp_path):
    """A run with LIKWID counters and two profiled functions in one region."""
    path = tmp_path / "counters.h5"
    counters = LikwidRegionResult(
        tag="solve",
        group_id=0,
        group_name="CLOCK",
        cpus=[0, 1],
        times=np.array([0.1, 0.2]),
        call_counts=np.array([1, 2]),
        event_names=["INSTR_RETIRED_ANY"],
        events=np.array([[11.0, 22.0]]),
        metric_names=["Clock [MHz]"],
        metrics=np.array([[2400.0, 2401.0]]),
        source="full_api",
    )
    payload = RankPayload(
        regions={"solve": (np.asarray([0]), np.asarray([NS]))},
        likwid={"solve": counters},
        likwid_environment={},
        line_profile=[
            _record("solve", [1000.0, 3000.0]),
            _record("helper", [500.0]),
            _record("lonely", [250.0], region="only-lines"),
        ],
    )
    with ProfilingWriter(path) as writer:
        writer.write_rank(0, payload)
    return build_browser_model(path)


def _drive(app, scenario):
    async def session():
        async with app.run_test(size=(120, 60)) as pilot:
            await pilot.pause()
            await scenario(pilot)

    asyncio.run(session())


def _app(model, monkeypatch, output_dir=None):
    """An app whose notifications are collected as (message, severity)."""
    app = _build_textual_app_class()(model, output_dir=output_dir)
    messages = []
    monkeypatch.setattr(
        app,
        "notify",
        lambda message, *, severity="information", **_: messages.append(
            (message, severity)
        ),
    )
    return app, messages


# --- Detail views -----------------------------------------------------------


def test_line_profile_views_total_the_records(counters_model):
    regions = _find(counters_model.root, "Regions")
    region = _find(_find(regions, "solve"), "Line Profile")
    text = node_detail_text(region)
    assert "Line profile | solve" in text
    assert "/nowhere/app.py:10" in text
    assert "4 s" in text and "0.5 s" in text

    rank = region.children[0]
    assert rank.label == "Rank 0 (2 record(s))"
    assert [child.label for child in rank.children] == ["solve", "helper"]
    text = node_detail_text(rank)
    assert "Line profile rank 0" in text
    assert text.splitlines()[-1].split() == ["solve", "2", "4.5", "s"]


def test_region_known_only_to_the_line_profiler_is_listed(counters_model):
    node = _find(_find(counters_model.root, "Regions"), "only-lines")

    assert node.kind == "line_profile_region"
    assert "lonely" in node_detail_text(node)
    assert "0.25 s" in node_detail_text(node)


def test_line_profile_overview_counts_records_per_rank():
    records = {
        1: [_record("b", [2000.0])],
        0: [_record("a", [1000.0]), _record("c", [500.0])],
    }
    text = node_detail_text(BrowserNode("", "line_profile", {"line_profile": records}))

    assert [line.split() for line in text.splitlines()[1:]] == [
        ["0", "2", "1.5", "s"],
        ["1", "1", "2", "s"],
    ]


def test_line_profile_region_of_one_rank_names_the_rank():
    node = BrowserNode(
        "",
        "line_profile_region",
        {"rank": 3, "region": "solve", "records": [_record("a", [1000.0])]},
    )
    text = node_detail_text(node)

    assert "Line profile rank 3 | solve" in text
    assert text.splitlines()[-1].split()[0] == "3"


@pytest.mark.parametrize(
    ("kind", "payload", "message"),
    [
        ("metadata", {"metadata": {}}, "No metadata recorded."),
        ("modules", {"modules": []}, "No modules recorded."),
        ("line_profile", {"line_profile": {}}, "No line-profiler records stored"),
        ("line_profile_rank", {"rank": 0, "records": []}, "for this rank"),
    ],
)
def test_empty_sections_say_so(kind, payload, message):
    assert message in node_detail_text(BrowserNode("", kind, payload))


def test_unknown_node_shows_its_label():
    assert node_detail_text(BrowserNode("profile.h5", "root")) == "profile.h5"


def test_empty_profile_says_that_no_region_was_recorded(tmp_path):
    path = tmp_path / "empty.h5"
    _write_sample_h5(path, {0: {}})
    model = build_browser_model(path)

    assert "No regions recorded." in node_detail_text(_find(model.root, "Overview"))
    assert node_detail_text(_find(model.root, "Regions")) == "No regions recorded."


def test_rank_and_module_views(model):
    region = model.results["solve"]
    text = node_detail_text(
        BrowserNode("", "rank_region", {"region": region, "rank": 1}),
    )
    assert "solve on rank 1" in text
    assert "3 s" in text
    assert node_detail_text(_find(model.root, "Modules")) == "gcc\npython"
    assert (
        node_detail_text(BrowserNode("", "source", {"region": region}))
        == "Source not captured."
    )
    table = node_detail_text(_find(model.root, "Regions"))
    assert "setup" in table and "solve" in table and "5 s" in table


def test_likwid_counters_are_shown_per_cpu(counters_model):
    text = node_detail_text(_find(counters_model.root, "LIKWID rank 0"))

    assert "Group: CLOCK" in text
    assert "CPUs: 0, 1" in text
    event = next(line for line in text.splitlines() if "INSTR_RETIRED_ANY" in line)
    assert "11.0" in event and "22.0" in event
    metric = next(line for line in text.splitlines() if "Clock [MHz]" in line)
    assert "2400.0" in metric and "2401.0" in metric


def test_plot_views_list_the_keys_and_the_metric(counters_model):
    assert "One chart per selected hardware metric" in node_detail_text(
        _find(counters_model.root, "Plots"),
    )
    assert "Metric: Clock [MHz]" in node_detail_text(
        _find(counters_model.root, "LIKWID: Clock [MHz]"),
    )
    assert "Snakeviz" in node_detail_text(_find(counters_model.root, "Flame chart"))


def test_raw_datasets_are_previewed(tmp_path):
    path = tmp_path / "raw.h5"
    with h5py.File(path, "w") as h5file:
        h5file.attrs["names"] = np.array([b"a", b"b"])
        h5file["scalar"] = 7
        h5file["empty"] = np.zeros(0)
        h5file["long"] = np.arange(20)
        root = tui._build_raw_h5_node("/", h5file)

    preview = {node.label: node.payload["preview"] for node in root.children}
    assert preview["scalar"] == "7"
    assert preview["empty"] == "empty"
    assert preview["long"] == "[0 1 2 3 4 5 6 7] ..."
    text = node_detail_text(root)
    assert "Children: 3" in text
    assert "a, b" in text


# --- Rendering --------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "function", "settings", "expected"),
    [
        ("Histogram", "plot_duration_histogram", {"bins": "7"}, {"bins": 7}),
        (
            "Imbalance",
            "plot_imbalance",
            {"imbalance_metric": "max", "log_scale": True},
            {"metric": "max", "log_scale": True},
        ),
        ("Timeseries", "plot_duration_timeseries", {}, {"log_scale": False}),
        ("Callgraph", "plot_callgraph", {"ranks": "1"}, {"rank": 1}),
        ("Callgraph", "plot_callgraph", {}, {"rank": 0}),
    ],
)
def test_each_plot_gets_its_own_settings(
    model, monkeypatch, label, function, settings, expected
):
    calls = []
    monkeypatch.setattr(tui, function, lambda results, **kw: calls.append(kw))

    assert render_plot(_find(model.root, label), settings=settings) is None

    assert len(calls) == 1
    assert {key: calls[0][key] for key in expected} == expected


def test_flame_chart_replaces_the_default_colormap(model, tmp_path):
    output = tmp_path / "flame.png"
    render_plot(_find(model.root, "Flame chart"), filepath=output)
    assert output.read_bytes().startswith(b"\x89PNG")


def test_likwid_plot_draws_the_metric_of_its_node(counters_model, monkeypatch):
    calls = []
    monkeypatch.setattr(tui, "plot_likwid", lambda results, **kw: calls.append(kw))
    render_plot(_find(counters_model.root, "LIKWID: Clock [MHz]"))
    assert calls[0]["metric"] == "Clock [MHz]"


def test_only_plots_can_be_rendered(model):
    overview = _find(model.root, "Overview")
    with pytest.raises(ValueError, match="Select an individual plot"):
        render_plot(overview)
    with pytest.raises(ValueError, match="Select an individual plot"):
        render_plotext_text(overview)
    with pytest.raises(ValueError, match="simple plots only"):
        render_plotext_text(_find(model.root, "Gantt"))


# --- Key bindings -----------------------------------------------------------


def test_saving_a_plot_writes_it_next_to_the_profile(model, monkeypatch):
    app, messages = _app(model, monkeypatch)
    expected = model.file_path.parent / "profile_plots" / "histogram.png"

    async def scenario(pilot):
        app.selected_browser_node = _find(model.root, "Histogram")
        app.query_one("#bins").value = "5"
        app.action_save_plot()

    _drive(app, scenario)
    assert expected.read_bytes().startswith(b"\x89PNG")
    assert messages == [(f"Saved {expected}", "information")]
    assert app.plot_settings["bins"] == "5"


def test_likwid_plot_is_saved_under_its_metric(counters_model, monkeypatch, tmp_path):
    app, _ = _app(counters_model, monkeypatch, output_dir=tmp_path / "out")
    saved = []
    monkeypatch.setattr(
        tui,
        "render_plot",
        lambda node, *, filepath, **_: saved.append(filepath) or str(filepath),
    )
    monkeypatch.setattr(tui.webbrowser, "open", lambda url: None)

    async def scenario(pilot):
        app.selected_browser_node = _find(counters_model.root, "LIKWID: Clock [MHz]")
        app.action_save_plot()
        app.action_show_plotly()

    _drive(app, scenario)
    assert saved == [
        tmp_path / "out" / "likwid_Clock.png",
        tmp_path / "out" / "likwid_Clock.html",
    ]


def test_actions_need_a_plot(model, monkeypatch):
    app, messages = _app(model, monkeypatch)

    async def scenario(pilot):
        app.selected_browser_node = _find(model.root, "Overview")
        app.action_save_plot()
        app.action_show_plotly()
        app.action_show_plotext()
        app.action_show_snakeviz()
        app.selected_browser_node = _find(model.root, "Gantt")
        app._run_selected_plot(show=False, backend="plotext")

    _drive(app, scenario)
    assert messages == [
        ("Select an individual plot first.", "warning"),
        ("Select an individual plot first.", "warning"),
        ("Plotext is available in the TUI for simple plots only.", "warning"),
        ("Select the Flame plot first.", "warning"),
        ("Plotext is available in the TUI for simple plots only.", "warning"),
    ]


def test_failing_plot_is_reported(model, monkeypatch):
    app, messages = _app(model, monkeypatch)

    def broken(*args, **kwargs):
        raise ValueError("nothing to draw")

    monkeypatch.setattr(tui, "render_plot", broken)

    async def scenario(pilot):
        app.selected_browser_node = _find(model.root, "Gantt")
        app.action_save_plot()
        app.action_show_plotly()

    _drive(app, scenario)
    assert messages == [("nothing to draw", "error")] * 2


def test_matplotlib_opens_in_a_child_process(model, monkeypatch):
    app, messages = _app(model, monkeypatch)
    commands = []
    monkeypatch.setattr(
        tui.subprocess, "Popen", lambda command, **_: commands.append(command)
    )

    async def scenario(pilot):
        app.selected_browser_node = _find(model.root, "Gantt")
        app.query_one("#include").value = "solve"
        app.action_show_matplotlib()

    _drive(app, scenario)
    (command,) = commands
    assert command[0] == sys.executable
    assert command[3:6] == [str(model.file_path), "gantt", ""]
    settings = json.loads(command[6])
    assert settings["backend"] == "matplotlib"
    assert settings["include"] == "solve"
    assert messages == [("Plot opened in Matplotlib.", "information")]


def test_plotly_opens_the_written_page(model, monkeypatch, tmp_path):
    pytest.importorskip("plotly")
    app, messages = _app(model, monkeypatch, output_dir=tmp_path / "out")
    opened = []
    monkeypatch.setattr(tui.webbrowser, "open", opened.append)
    page = tmp_path / "out" / "durations.html"

    async def scenario(pilot):
        app.selected_browser_node = _find(model.root, "Durations")
        app.action_show_plotly()

    _drive(app, scenario)
    assert "plotly" in page.read_text(encoding="utf-8").lower()
    assert opened == [page.resolve().as_uri()]
    assert messages == [(f"Opened {page} in the browser.", "information")]


def test_snakeviz_gets_the_selected_ranks(model, monkeypatch, tmp_path):
    app, messages = _app(model, monkeypatch, output_dir=tmp_path / "out")
    commands, timers = [], []
    monkeypatch.setattr(
        tui.subprocess, "Popen", lambda command, **_: commands.append(command)
    )

    async def scenario(pilot):
        monkeypatch.setattr(app, "set_timer", lambda delay, call: timers.append(call))
        app.selected_browser_node = _find(model.root, "Flame graph")
        app.plot_settings.update({"ranks": "1", "include": "solve"})
        app.action_show_snakeviz()

    _drive(app, scenario)
    (command,) = commands
    assert command[:2] == ["snakeviz", "--server"]
    (profile,) = (tmp_path / "out").glob("*.prof")
    assert command[-1] == str(profile)
    port = command[command.index("--port") + 1]
    opened = []
    monkeypatch.setattr(tui.webbrowser, "open", opened.append)
    timers[-1]()
    assert opened[0].startswith(f"http://127.0.0.1:{port}/snakeviz/")
    assert messages[-1][1] == "information"


@pytest.mark.parametrize(
    ("popen_error", "include", "message"),
    [
        (FileNotFoundError("snakeviz"), "", "Snakeviz is not installed"),
        (OSError("no more processes"), "", "no more processes"),
    ],
)
def test_snakeviz_failures_are_reported(
    model, monkeypatch, popen_error, include, message
):
    app, messages = _app(model, monkeypatch)

    def broken(*args, **kwargs):
        raise popen_error

    monkeypatch.setattr(tui.subprocess, "Popen", broken)

    async def scenario(pilot):
        app.selected_browser_node = _find(model.root, "Flame chart")
        app.action_show_snakeviz()

    _drive(app, scenario)
    assert len(messages) == 1
    assert message in messages[0][0]
    assert messages[0][1] == "error"


# --- Settings ---------------------------------------------------------------


def test_region_filters_update_the_selected_regions(model, monkeypatch):
    app, _ = _app(model, monkeypatch)
    shown = []

    async def scenario(pilot):
        async def show(include, exclude):
            app.query_one("#include").value = include
            app.query_one("#exclude").value = exclude
            await pilot.pause()
            shown.append(str(app.query_one("#selected-regions").render()))

        await show("", "")
        await show("so", "")
        await show("", "solve")
        await show("missing", "")
        await show("(", "")

    _drive(app, scenario)
    assert shown[:4] == ["setup, solve", "solve", "setup", "No matching regions"]
    assert shown[4].startswith("Invalid filter:")


def test_changed_settings_refresh_the_chart(model, monkeypatch):
    app, _ = _app(model, monkeypatch)
    refreshed = []

    async def scenario(pilot):
        monkeypatch.setattr(
            app, "_schedule_plotext_refresh", lambda: refreshed.append(True)
        )
        app.query_one("#log_scale").value = True
        await pilot.pause()
        assert len(refreshed) == 1
        app.query_one("#metric").value = "avg"
        await pilot.pause()
        assert len(refreshed) == 2
        app.query_one("#apply-settings").press()
        await pilot.pause()

    _drive(app, scenario)
    assert app.plot_settings["log_scale"] is True
    assert app.plot_settings["metric"] == "avg"


def test_plotext_chart_is_drawn_in_the_detail_pane(model, monkeypatch):
    app, messages = _app(model, monkeypatch)

    async def scenario(pilot):
        detail = app.query_one("#detail")
        app.selected_browser_node = _find(model.root, "Durations")
        monkeypatch.setattr(tui, "render_plotext_text", lambda *a, **k: "a chart")
        app.action_show_plotext()
        await pilot.pause()
        assert str(detail.render()) == "a chart"

        # An unfinished filter keeps the last chart, any other error does not.
        def invalid(*args, **kwargs):
            raise ValueError("Invalid region filter: (")

        monkeypatch.setattr(tui, "render_plotext_text", invalid)
        app.action_show_plotext()
        await pilot.pause()
        assert str(detail.render()) == "a chart"
        assert messages == []

        def broken(*args, **kwargs):
            raise ValueError("no plotext")

        monkeypatch.setattr(tui, "render_plotext_text", broken)
        app.action_show_plotext()
        await pilot.pause()
        assert "Plot: durations" in str(detail.render())
        assert messages == [("no plotext", "error")]

        app.action_focus_navigation()
        await pilot.pause()
        assert app.focused.id == "nav"

    _drive(app, scenario)


def test_region_names_are_suggested_for_the_last_token(model):
    suggester = _build_textual_app_class().RegionSuggester(["setup", "solve"])

    def suggest(value):
        return asyncio.run(suggester.get_suggestion(value))

    assert suggest("SO") == "solve"
    assert suggest("setup, so") == "setup, solve"
    assert suggest("x") is None


# --- Command line -----------------------------------------------------------


def test_main_opens_the_given_file(model, monkeypatch, tmp_path):
    started = []

    class FakeApp:
        def __init__(self, browser, output_dir=None):
            started.append((browser.file_path, output_dir))

        def run(self):
            started.append("run")

    monkeypatch.setattr(tui, "_build_textual_app_class", lambda: FakeApp)
    assert tui.main([str(model.file_path), "--plot-output", str(tmp_path)]) == 0
    assert started == [(model.file_path, str(tmp_path)), "run"]


def test_main_explains_missing_textual(model, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "textual.app", None)
    with pytest.raises(SystemExit) as exc_info:
        tui.main([str(model.file_path)])
    assert exc_info.value.code == 1
    assert "scope-profiler[tui]" in capsys.readouterr().err
