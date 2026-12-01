"""The MPI-wait, what-if, scaling-model and per-work sections of reports and sites."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("plotly")

from scope_profiler import read_h5
from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.html_report import create_html_report
from scope_profiler.mpi_wrappers import format_mpi_region
from scope_profiler.profile_manager import RankPayload
from scope_profiler.report_model import (
    comparison_page_model,
    mpi_analysis_model,
    run_page_model,
    scaling_model_model,
)

MS = 1_000_000
ALLREDUCE = format_mpi_region("allreduce", bytes=8, communicator=0)


def _write(path, ranks, metadata=None, event_metadata=None):
    """``ranks``: rank -> region -> list of (start_ms, end_ms)."""
    with ProfilingWriter(path, metadata or {"num_nodes": 1}) as writer:
        for rank, regions in ranks.items():
            writer.write_rank(
                rank,
                RankPayload(
                    regions={
                        name: (
                            np.array([round(a * MS) for a, _ in calls]),
                            np.array([round(b * MS) for _, b in calls]),
                        )
                        for name, calls in regions.items()
                    },
                    likwid={},
                    likwid_environment={},
                    event_metadata=(event_metadata or {}).get(rank),
                ),
            )
    return path


def _mpi_run(path):
    ranks = {}
    for rank in range(4):
        name, duration = ("slow", 30) if rank == 3 else ("fast", 10)
        ranks[rank] = {
            name: [(31 * s, 31 * s + duration) for s in range(3)],
            ALLREDUCE: [(31 * s + duration, 31 * s + 31) for s in range(3)],
        }
    return _write(path, ranks)


def _series(directory, sizes=(1, 2, 4, 8)):
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in sizes:
        push = 800 / p
        halo = 5 * np.log2(p) + 0.01
        paths.append(
            _write(
                directory / f"np{p}.h5",
                {
                    rank: {"push": [(0, push)], "halo": [(push, push + halo)]}
                    for rank in range(p)
                },
                metadata={"num_nodes": 1, "mpi_size": p},
            ),
        )
    return paths


def test_mpi_model_blames_the_slow_rank_and_ranks_what_if(tmp_path):
    model = mpi_analysis_model(read_h5(_mpi_run(tmp_path / "mpi.h5")))

    assert model["blame"][0]["rank"] == "3"
    assert model["blame"][0]["region"] == "slow"
    assert model["what_if"][0]["region"] == "slow"
    text = json.dumps(model["findings"])
    assert "waiting for a late partner" in text
    assert '"region": "slow"' in text
    assert "other ranks set the pace" not in text or '"region": "fast"' in text


def test_mpi_model_is_none_without_mpi_or_with_one_rank(tmp_path):
    single = _write(tmp_path / "one.h5", {0: {"work": [(0, 5)]}})
    assert mpi_analysis_model(read_h5(single)) is None
    no_mpi = _write(tmp_path / "two.h5", {0: {"a": [(0, 5)]}, 1: {"a": [(0, 6)]}})
    assert mpi_analysis_model(read_h5(no_mpi)) is None
    assert run_page_model(read_h5(no_mpi))["mpi"] is None


def test_html_report_has_an_mpi_section(tmp_path):
    report = create_html_report(_mpi_run(tmp_path / "mpi.h5"), tmp_path / "mpi.html")
    document = report.read_text(encoding="utf-8")

    assert "MPI waits and what-if" in document
    assert 'href="#run-0-mpi"' in document
    assert "Who the others waited for" in document
    assert "What if a region were twice as fast" in document


def test_scaling_model_in_comparison_report_and_model(tmp_path):
    paths = _series(tmp_path)
    runs = [read_h5(path) for path in paths]

    model = scaling_model_model(runs)
    assert model["x_label"] == "MPI ranks"
    assert model["sizes"] == ["1", "2", "4", "8"]
    rows = {row["region"]: row for row in model["rows"]}
    assert rows["push"]["formula"] == "0.8 * p^(-1)"
    assert "(whole run)" not in rows or rows["(whole run)"]["formula"]
    assert any("halo" in json.dumps(item) for item in model["findings"])
    assert comparison_page_model(runs)["scaling_model"] is not None

    document = create_html_report(
        paths, tmp_path / "compare.html", individual_reports=False
    ).read_text(encoding="utf-8")
    assert '<section id="compare-scaling"><h2>Scaling model</h2>' in document
    assert "0.8 * p^(-1)" in document

    two = create_html_report(
        paths[:2], tmp_path / "two.html", individual_reports=False
    ).read_text(encoding="utf-8")
    assert "compare-scaling" not in two
    assert scaling_model_model(runs[:2]) is None


def test_per_work_chart_when_regions_report_work(tmp_path):
    path = _write(
        tmp_path / "work.h5",
        {0: {"push": [(0, 10), (10, 30)], "io": [(30, 31)]}},
        event_metadata={0: {"push": [{"work": 100}, {"work": 200}]}},
    )
    document = create_html_report(path, tmp_path / "work.html").read_text(
        encoding="utf-8"
    )
    assert "Time per unit of work" in document
    assert "time/work [s]" in document

    plain = _write(tmp_path / "plain.h5", {0: {"io": [(0, 1)]}})
    assert "Time per unit of work" not in create_html_report(
        plain, tmp_path / "plain.html"
    ).read_text(encoding="utf-8")


def test_site_pages_use_the_new_components(tmp_path):
    pytest.importorskip("yaml")
    from scope_profiler.astro_site import build_site, load_manifest

    _series(tmp_path / "data")
    _mpi_run(tmp_path / "data" / "mpi.h5")
    manifest = tmp_path / "catalogue.yaml"
    manifest.write_text(
        "base: /cat\n"
        "title: Cat\n"
        "cases:\n"
        "  - title: Scaling\n"
        "    runs:\n"
        "      - path: data/np*.h5\n"
        "  - title: Imbalanced\n"
        "    runs:\n"
        "      - {path: data/mpi.h5, label: run}\n",
        encoding="utf-8",
    )
    out = tmp_path / "site"
    build_site(load_manifest(manifest), out)

    content = out / "src/content/docs/catalogue"
    case_page = (content / "scaling.mdx").read_text(encoding="utf-8")
    assert "## Scaling model\n\n<ScalingModel data={data} />" in case_page
    assert "ScalingModel.astro" in case_page
    run_pages = list((content / "imbalanced").glob("*.mdx")) or [
        content / "imbalanced.mdx"
    ]
    run_page = run_pages[0].read_text(encoding="utf-8")
    assert "<MpiWaits data={data} />" in run_page
    assert (out / "src/components/scope-profiler/MpiWaits.astro").is_file()
    data = json.loads(run_pages[0].with_suffix(".data.json").read_text())
    assert data["report"]["mpi"]["blame"][0]["rank"] == "3"
