import io
import json

import numpy as np
import pytest

from scope_profiler import read_h5
from scope_profiler.__main__ import main
from scope_profiler.h5writer import ProfilingWriter
from scope_profiler.profile_manager import RankPayload
from scope_profiler.scaling_model import (
    ScalingModel,
    fit_scaling_model,
    print_scaling_models,
    scaling_models,
)

SIZES = np.array([1, 2, 4, 8, 16, 32], dtype=float)


@pytest.mark.parametrize(
    ("times", "exponent", "log_exponent"),
    [
        (0.5 + 10 / SIZES, -1.0, 0),
        (0.002 + 0.01 * np.log2(SIZES), 0.0, 1),
        (0.2 * np.sqrt(SIZES), 0.5, 0),
        (0.05 * SIZES * np.log2(SIZES) + 0.1, 1.0, 1),
    ],
)
def test_the_true_model_is_chosen(times, exponent, log_exponent):
    noise = 1 + 0.005 * np.random.default_rng(1).standard_normal(len(SIZES))

    model = fit_scaling_model("region", SIZES, times * noise)

    assert (model.exponent, model.log_exponent) == (exponent, log_exponent)
    assert model.error < 0.05
    assert model(64) > 0


def test_amdahl_serial_fraction_and_formula():
    model = fit_scaling_model("solve", SIZES, 1.0 + 9.0 / SIZES)

    assert model.constant == pytest.approx(1.0)
    assert model.coefficient == pytest.approx(9.0)
    assert model.serial_fraction == pytest.approx(0.1)
    assert model.formula == "1 + 9 * p^(-1)"
    assert model(9) == pytest.approx(2.0)
    assert model.to_dict()["formula"] == model.formula


def test_constant_regions_and_formulas():
    constant = fit_scaling_model("io", SIZES, np.full(len(SIZES), 3.0))
    assert constant.formula == "3"
    assert constant.serial_fraction is None
    assert ScalingModel("r", 0.0, 2.0, 1.0, 2, 0.0).formula == "2 * p * log2(p)^2"


def test_three_points_are_enough_and_fewer_are_not():
    model = fit_scaling_model("solve", [1, 2, 4], [8.0, 4.0, 2.0])
    assert (model.exponent, model.log_exponent) == (-1.0, 0)

    with pytest.raises(ValueError, match="at least three run sizes"):
        fit_scaling_model("solve", [1, 2, 2], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        fit_scaling_model("solve", [0, 1, 2], [1.0, 1.0, 1.0])


def _series(directory, sizes=(1, 2, 4, 8, 16)):
    paths = []
    for p in sizes:
        push = int(1e9 * 8 / p)
        halo = int(1e9 * 0.05 * np.log2(p)) + 1000
        path = directory / f"np{p}.h5"
        total = push + halo + int(1e9 * 0.5)
        with ProfilingWriter(
            path,
            {"label": f"np{p}", "start_time_ns": 0, "finalize_time_ns": total},
        ) as writer:
            for rank in range(p):
                writer.write_rank(
                    rank,
                    RankPayload(
                        regions={
                            "push": (np.array([0]), np.array([push])),
                            "halo_exchange": (
                                np.array([push]),
                                np.array([push + halo]),
                            ),
                        },
                        likwid={},
                        likwid_environment={},
                    ),
                )
        paths.append(path)
    return paths


def test_scaling_models_of_a_series(tmp_path):
    runs = [read_h5(path) for path in _series(tmp_path)]

    result = scaling_models(runs, predict=[64, 1024])

    assert result["sizes"] == [1, 2, 4, 8, 16]
    push, halo = result["regions"]
    assert push["name"] == "push"
    assert push["formula"] == "8 * p^(-1)"
    assert halo["log_exponent"] == 1
    assert [item["extrapolated"] for item in push["predictions"]] == [False, True]
    assert push["predictions"][0]["seconds"] == pytest.approx(0.125)
    assert result["crossover"] == {
        "size": 32,
        "region": "halo_exchange",
        "overtakes": "push",
    }
    assert result["run"]["serial_fraction"] > 0
    assert result["efficiency_limit"]["efficiency"] < 0.5

    stream = io.StringIO()
    print_scaling_models(result, stream)
    printed = stream.getvalue()
    assert "8 * p^(-1)" in printed
    assert "(whole run)" in printed
    assert "halo_exchange is predicted to take more time than push" in printed
    assert "an extrapolation" in printed


def test_regions_on_too_few_sizes_are_skipped(tmp_path):
    runs = [read_h5(path) for path in _series(tmp_path)]
    result = scaling_models(runs, include=["halo"], metric="mean", top=None)
    assert [entry["name"] for entry in result["regions"]] == ["halo_exchange"]

    with pytest.raises(ValueError, match="three or more"):
        scaling_models(runs[:2])
    with pytest.raises(ValueError, match="metric"):
        scaling_models(runs, metric="median")


def test_cli_scaling_model(tmp_path, capsys):
    _series(tmp_path)

    assert main(["scaling-model", str(tmp_path / "np*.h5"), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    # By default: 2x, 4x and 16x the largest run.
    assert [item["size"] for item in result["regions"][0]["predictions"]] == [
        32,
        64,
        256,
    ]

    assert main(["scaling-model", str(tmp_path / "np*.h5"), "--top", "1"]) == 0
    assert "push" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        main(["scaling-model", str(tmp_path / "np1.h5"), str(tmp_path / "np2.h5")])
    assert "three or more" in capsys.readouterr().err


def test_metadata_run_size_and_regions_on_few_sizes(tmp_path):
    runs = []
    for index, cells in enumerate((100, 200, 400, 800)):
        path = tmp_path / f"cells{cells}.h5"
        regions = {"assemble": (np.array([0]), np.array([cells * 1000]))}
        if index < 2:
            regions["setup"] = (np.array([0]), np.array([5000]))
        with ProfilingWriter(path, {"cells": cells}) as writer:
            writer.write_rank(
                0,
                RankPayload(regions=regions, likwid={}, likwid_environment={}),
            )
        runs.append(read_h5(path))

    result = scaling_models(runs, x_field="cells", predict=[1600])

    assert [entry["name"] for entry in result["regions"]] == ["assemble"]
    assert result["regions"][0]["exponent"] == 1.0
    assert result["skipped"] == ["setup"]
    stream = io.StringIO()
    print_scaling_models(result, stream)
    assert "No model for 1 region(s)" in stream.getvalue()

    with pytest.raises(ValueError, match="no 'grid' recorded"):
        scaling_models(runs, x_field="grid")
