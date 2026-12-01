"""Per-region scaling models: fit how each region's time grows with the run size.

Given the runs of a scaling series (one profile per rank count, node count,
thread count, ...), every region's time is fitted with one term of the
performance-model normal form of Extra-P (Calotoiu et al., SC'13)::

    t(p) = c0 + c1 * p**i * log2(p)**j

for ``i`` in a fixed set of exponents (negative ones for the shrinking time of
a strong-scaling study, positive ones for growing communication) and ``j`` in
0, 1, 2. The hypothesis with the smallest leave-one-out prediction error wins,
so a model is chosen for how well it predicts a run it was not fitted on, not
for how closely it passes through the points. From the models:

- the time each region is predicted to take at larger runs,
- the serial fraction of a shrinking region (``c0 / t(p_min)``, Amdahl's
  ``s``),
- the run size at which another region overtakes the one that dominates
  today, and
- the run size at which the whole run's parallel efficiency drops below 50 %.

A region's time is that of its slowest rank (its total over the run), since
the slowest rank is what the others wait for; ``metric="mean"`` takes the mean
over ranks instead. Three runs are the minimum and five or more make the
choice of model meaningful. Predictions far beyond the measured range are
extrapolations, and are flagged as such.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

#: Exponents ``i`` of ``p**i`` tried for every region.
EXPONENTS = (
    -1.0,
    -3 / 4,
    -2 / 3,
    -1 / 2,
    -1 / 3,
    -1 / 4,
    0.0,
    1 / 4,
    1 / 3,
    1 / 2,
    2 / 3,
    3 / 4,
    1.0,
    4 / 3,
    3 / 2,
    2.0,
)
#: Exponents ``j`` of ``log2(p)**j``.
LOG_EXPONENTS = (0, 1, 2)
#: Predictions beyond this multiple of the largest measured run are flagged.
EXTRAPOLATION_LIMIT = 4.0
#: The whole run is called inefficient below this parallel efficiency.
EFFICIENCY_THRESHOLD = 0.5

_FRACTIONS = {
    -1.0: "-1",
    -3 / 4: "-3/4",
    -2 / 3: "-2/3",
    -1 / 2: "-1/2",
    -1 / 3: "-1/3",
    -1 / 4: "-1/4",
    1 / 4: "1/4",
    1 / 3: "1/3",
    1 / 2: "1/2",
    2 / 3: "2/3",
    3 / 4: "3/4",
    1.0: "",
    4 / 3: "4/3",
    3 / 2: "3/2",
    2.0: "2",
}


def _term(p: np.ndarray, exponent: float, log_exponent: int) -> np.ndarray:
    values = np.power(p, exponent)
    if log_exponent:
        values = values * np.power(np.log2(np.maximum(p, 1.0)), log_exponent)
    return values


@dataclass
class ScalingModel:
    """The fitted model of one region (or of the whole run)."""

    name: str
    constant: float
    coefficient: float
    exponent: float
    log_exponent: int
    error: float
    x: list = field(default_factory=list)
    times: list = field(default_factory=list)
    """Mean relative leave-one-out error of the chosen hypothesis."""

    @property
    def formula(self) -> str:
        """The model as text, e.g. ``0.12 + 3.4 * p^-1``."""
        if self.coefficient == 0.0 or (self.exponent == 0 and self.log_exponent == 0):
            return f"{self.constant + self.coefficient:.4g}"
        parts = []
        if self.exponent != 0:
            power = _FRACTIONS.get(self.exponent, f"{self.exponent:g}")
            if power and ("/" in power or power.startswith("-")):
                power = f"({power})"
            parts.append("p" + (f"^{power}" if power else ""))
        if self.log_exponent:
            parts.append(
                "log2(p)" + (f"^{self.log_exponent}" if self.log_exponent > 1 else "")
            )
        term = f"{self.coefficient:.4g} * " + " * ".join(parts)
        return f"{self.constant:.4g} + {term}" if self.constant else term

    @property
    def serial_fraction(self) -> float | None:
        """``c0 / t(p_min)`` for a shrinking region, else None (Amdahl's ``s``)."""
        if self.exponent >= 0 or not self.x:
            return None
        base = self(min(self.x))
        return self.constant / base if base > 0 else None

    def to_dict(self) -> dict:
        """The model as plain JSON-ready values, with its formula."""
        values = asdict(self)
        values["formula"] = self.formula
        values["serial_fraction"] = self.serial_fraction
        return values

    def __call__(self, p) -> np.ndarray | float:
        """Predicted time in seconds at run size(s) ``p``."""
        values = self.constant + self.coefficient * _term(
            np.asarray(p, dtype=float),
            self.exponent,
            self.log_exponent,
        )
        return float(values) if np.ndim(values) == 0 else values


def _fit(x: np.ndarray, y: np.ndarray, exponent: float, log_exponent: int):
    """Least-squares ``c0 + c1 * term`` with both coefficients non-negative.

    Returns ``(c0, c1)`` or None when the term cannot be fitted (it is
    constant over ``x``, e.g. ``log2(p)`` on runs that all have p = 1).
    """
    term = _term(x, exponent, log_exponent)
    if exponent == 0 and log_exponent == 0:
        return float(np.mean(y)), 0.0
    if np.ptp(term) == 0:
        return None
    matrix = np.column_stack([np.ones_like(term), term])
    (c0, c1), *_ = np.linalg.lstsq(matrix, y, rcond=None)
    if c0 < 1e-9 * float(np.max(np.abs(y))):
        # A negative constant has no meaning for a time, and one at round-off
        # level is none: the term alone.
        c0, c1 = 0.0, float(np.dot(term, y) / np.dot(term, term))
    if c1 < 0 or c1 * float(np.max(term)) < 1e-9 * float(np.max(np.abs(y))):
        # A shrinking time fitted by a growing term, or a term at round-off
        # level: the constant model.
        return float(np.mean(y)), 0.0
    return float(c0), float(c1)


def _relative_error(predicted: float, measured: float) -> float:
    scale = (abs(predicted) + abs(measured)) / 2
    return abs(predicted - measured) / scale if scale else 0.0


def _complexity(exponent: float, log_exponent: int) -> float:
    """Tie-breaker between equally good hypotheses: simpler terms first."""
    return abs(exponent) + 0.5 * log_exponent


def fit_scaling_model(name: str, x: Sequence[float], times: Sequence[float]):
    """Choose and fit the best one-term model of ``times`` over ``x``.

    Parameters
    ----------
    name : str
        Name stored with the model.
    x : sequence of float
        Run sizes (ranks, nodes, threads, ...), all positive.
    times : sequence of float
        Seconds at each run size.

    Returns
    -------
    ScalingModel
        The hypothesis with the smallest mean relative leave-one-out error
        (with three points, the smallest error over all points), refitted on
        every point.

    Raises
    ------
    ValueError
        With fewer than three distinct run sizes, or a run size of zero.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(times, dtype=float)
    if np.any(x <= 0):
        raise ValueError("run sizes must be positive")
    if len(np.unique(x)) < 3:
        raise ValueError(
            f"{name}: a scaling model needs at least three run sizes, got "
            f"{len(np.unique(x))}",
        )
    cross_validate = len(x) >= 4
    best = None
    for exponent in EXPONENTS:
        for log_exponent in LOG_EXPONENTS:
            coefficients = _fit(x, y, exponent, log_exponent)
            if coefficients is None:
                continue
            if cross_validate:
                errors = []
                for left_out in range(len(x)):
                    keep = np.arange(len(x)) != left_out
                    if len(np.unique(x[keep])) < 2:
                        break
                    partial = _fit(x[keep], y[keep], exponent, log_exponent)
                    if partial is None:
                        break
                    predicted = partial[0] + partial[1] * float(
                        _term(x[left_out], exponent, log_exponent),
                    )
                    errors.append(_relative_error(predicted, y[left_out]))
                else:
                    error = float(np.mean(errors))
                if len(errors) != len(x):
                    continue
            else:
                predicted = coefficients[0] + coefficients[1] * _term(
                    x,
                    exponent,
                    log_exponent,
                )
                error = float(
                    np.mean([_relative_error(a, b) for a, b in zip(predicted, y)]),
                )
            key = (round(error, 6), _complexity(exponent, log_exponent))
            if best is None or key < best[0]:
                best = (key, exponent, log_exponent, coefficients, error)
    _, exponent, log_exponent, (c0, c1), error = best
    return ScalingModel(
        name=name,
        constant=c0,
        coefficient=c1,
        exponent=exponent,
        log_exponent=log_exponent,
        error=error,
        x=[float(value) for value in x],
        times=[float(value) for value in y],
    )


def _run_size(run, x_field: str) -> float:
    from scope_profiler.report_data import _scaling_value

    if x_field in {"num_ranks", "num_nodes", "omp_num_threads", "total_cores"}:
        value = _scaling_value(run, x_field)
    else:
        value = run.metadata.get(x_field)
    if value is None:
        raise ValueError(f"{run.file_path}: no {x_field!r} recorded")
    return float(value)


def _region_time(region, metric: str) -> float:
    totals = [data.total_duration for data in region.regions.values()]
    if not totals:
        return math.nan
    return float(max(totals) if metric == "max" else np.mean(totals))


def _run_time(run) -> float:
    total = run.total_time
    return float(total) if total is not None else float(run.time_span)


def _grid(start: float, stop: float) -> list[float]:
    """Run sizes from ``start`` to ``stop``, doubling."""
    values = []
    value = start
    while value <= stop:
        values.append(value)
        value *= 2
    return values


def scaling_models(
    runs,
    x_field: str = "num_ranks",
    include=None,
    exclude=None,
    metric: str = "max",
    predict: Sequence[float] = (),
    top: int | None = 8,
    horizon: float = 1024.0,
) -> dict:
    """Fit a scaling model to every region of a series of runs.

    Parameters
    ----------
    runs : sequence of ProfilingResults
        One run per run size; repeated runs of one size are averaged.
    x_field : str, optional
        The run size: ``num_ranks`` (default), ``num_nodes``,
        ``omp_num_threads``, ``total_cores`` or any numeric metadata field.
    include, exclude : optional
        Region filters, as for :meth:`~scope_profiler.results.ProfilingResults.get_regions`.
    metric : {"max", "mean"}, optional
        A region's time on a run: its slowest rank's total (default), or the
        mean over ranks.
    predict : sequence of float, optional
        Run sizes to predict every region's time at.
    top : int or None, optional
        Keep the regions with the most time on the largest run (default 8).
    horizon : float, optional
        How far beyond the largest run, as a multiple of it, to look for a
        crossover and for the efficiency limit (default 1024).

    Returns
    -------
    dict
        ``x_field``, ``sizes``, ``regions`` (one model dict per region, most
        time on the largest run first, each with its ``predictions``),
        ``run`` (the model of the whole run, when every run has a total
        time), ``crossover`` and ``efficiency_limit`` (see below), and
        ``skipped`` (regions without a time on enough run sizes).

        ``crossover`` is the first run size (doubling from the largest one)
        where the region predicted to take the most time differs from the one
        that does today: ``{"size", "region", "overtakes"}``, or None.
        ``efficiency_limit`` is the first run size where the whole run's
        predicted parallel efficiency, ``t(p0) * p0 / (t(p) * p)``, falls below
        50 %: ``{"size", "efficiency"}``, or None.
    """
    if metric not in {"max", "mean"}:
        raise ValueError(f"metric must be 'max' or 'mean', got {metric!r}")
    runs = list(runs)
    sizes = [_run_size(run, x_field) for run in runs]
    distinct = sorted(set(sizes))
    if len(distinct) < 3:
        raise ValueError(
            f"a scaling model needs runs at three or more {x_field} values, got "
            f"{len(distinct)}",
        )
    largest = distinct[-1]
    names = list(
        dict.fromkeys(
            region.name
            for run in runs
            for region in run.get_regions(include=include, exclude=exclude)
        ),
    )

    def averaged(values_by_size):
        x = sorted(values_by_size)
        return x, [float(np.mean(values_by_size[size])) for size in x]

    models = []
    skipped = []
    for name in names:
        values: dict = {}
        for run, size in zip(runs, sizes):
            if name not in run:
                continue
            value = _region_time(run.get_region(name), metric)
            if np.isfinite(value) and value > 0:
                values.setdefault(size, []).append(value)
        if len(values) < 3:
            skipped.append(name)
            continue
        models.append(fit_scaling_model(name, *averaged(values)))
    # Largest first on the biggest measured run: where the time goes now.
    models.sort(key=lambda model: -model(largest))
    if top:
        models = models[:top]

    run_model = None
    run_times: dict = {}
    for run, size in zip(runs, sizes):
        value = _run_time(run)
        if value > 0:
            run_times.setdefault(size, []).append(value)
    if len(run_times) >= 3:
        run_model = fit_scaling_model("run", *averaged(run_times))

    grid = _grid(largest, largest * horizon)
    crossover = None
    if len(models) > 1:
        leader = models[0].name
        for size in grid[1:]:
            ahead = max(models, key=lambda model: model(size))
            if ahead.name != leader:
                crossover = {"size": size, "region": ahead.name, "overtakes": leader}
                break

    efficiency_limit = None
    if run_model is not None:
        smallest = distinct[0]
        base = run_model(smallest) * smallest
        for size in [*distinct, *grid[1:]]:
            efficiency = base / (run_model(size) * size)
            if efficiency < EFFICIENCY_THRESHOLD:
                efficiency_limit = {"size": size, "efficiency": efficiency}
                break

    def described(model):
        values = model.to_dict()
        values["predictions"] = [
            {
                "size": float(size),
                "seconds": float(model(size)),
                "extrapolated": size > largest * EXTRAPOLATION_LIMIT,
            }
            for size in predict
        ]
        return values

    return {
        "x_field": x_field,
        "metric": metric,
        "sizes": distinct,
        "regions": [described(model) for model in models],
        "run": described(run_model) if run_model is not None else None,
        "crossover": crossover,
        "efficiency_limit": efficiency_limit,
        "skipped": skipped,
    }


def _size_text(value: float) -> str:
    return f"{value:g}"


def print_scaling_models(result: dict, stream=None) -> None:
    """Print the models as a table, with the findings below it."""
    import sys

    from scope_profiler.summary import _print_table

    stream = sys.stdout if stream is None else stream
    entries = list(result["regions"])
    if result["run"] is not None:
        entries.append(result["run"])
    predict = [item["size"] for item in entries[0]["predictions"]] if entries else []
    headers = [
        "region",
        "model",
        "error",
        "serial",
        *[f"t({_size_text(size)}) [s]" for size in predict],
    ]
    rows = []
    for entry in entries:
        serial = entry["serial_fraction"]
        rows.append(
            [
                "(whole run)" if entry is result["run"] else entry["name"],
                entry["formula"],
                f"{100 * entry['error']:.1f}%",
                "-" if serial is None else f"{100 * serial:.1f}%",
                *[
                    f"{item['seconds']:.4g}" + ("*" if item["extrapolated"] else "")
                    for item in entry["predictions"]
                ],
            ],
        )
    _print_table(
        rows,
        headers,
        stream,
        title=(
            f"Scaling models, p = {result['x_field']} "
            f"({', '.join(_size_text(size) for size in result['sizes'])})"
        ),
    )
    notes = [
        (
            "error: mean relative error predicting each run from the others; "
            "serial: the constant share of a shrinking region at the smallest run"
        ),
    ]
    if any(item["extrapolated"] for entry in entries for item in entry["predictions"]):
        notes.append(
            f"*: more than {EXTRAPOLATION_LIMIT:g}x the largest measured run, an "
            "extrapolation",
        )
    crossover = result["crossover"]
    if crossover is not None:
        notes.append(
            f"At {result['x_field']} = {_size_text(crossover['size'])}, "
            f"{crossover['region']} is predicted to take more time than "
            f"{crossover['overtakes']}.",
        )
    limit = result["efficiency_limit"]
    if limit is not None:
        notes.append(
            "The whole run's parallel efficiency is predicted to fall below "
            f"{EFFICIENCY_THRESHOLD:.0%} at {result['x_field']} = "
            f"{_size_text(limit['size'])} ({limit['efficiency']:.0%}).",
        )
    if result["skipped"]:
        notes.append(
            f"No model for {len(result['skipped'])} region(s) timed on fewer than "
            "three run sizes.",
        )
    for note in notes:
        print(f"  {note}", file=stream)


def build_parser():
    """The ``scope-profiler scaling-model`` argument parser."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="scope-profiler scaling-model",
        description=(
            "Fit how each region's time grows with the run size, from the "
            "profiles of a scaling series (three or more run sizes), and "
            "predict larger runs: c0 + c1 * p^i * log2(p)^j per region, chosen "
            "by how well it predicts each run from the others."
        ),
    )
    parser.add_argument("files", nargs="+", help="Profiles or glob patterns")
    parser.add_argument(
        "--x",
        default="num_ranks",
        metavar="FIELD",
        help="the run size p: num_ranks (default), num_nodes, omp_num_threads, "
        "total_cores or a numeric metadata field",
    )
    parser.add_argument(
        "--predict",
        nargs="+",
        type=float,
        default=None,
        metavar="P",
        help="run sizes to predict at (default: 2x, 4x and 16x the largest run)",
    )
    parser.add_argument("--include", nargs="+", default=None, metavar="REGEX")
    parser.add_argument("--exclude", nargs="+", default=None, metavar="REGEX")
    parser.add_argument(
        "--metric",
        choices=("max", "mean"),
        default="max",
        help="a region's time on a run: its slowest rank (default) or the "
        "mean over ranks",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=8,
        metavar="N",
        help="model the N regions with the most time on the largest run "
        "(default 8, 0 for all)",
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    return parser


def main(argv=None) -> int:
    """Run ``scope-profiler scaling-model``."""
    import json

    from scope_profiler.post_processing import expand_file_patterns
    from scope_profiler.profile_io import read_profile_summary

    parser = build_parser()
    args = parser.parse_args(argv)
    files = expand_file_patterns(args.files, parser)
    runs = [
        read_profile_summary(path, include_likwid=False, include_line_profile=False)
        for path in files
    ]
    try:
        sizes = [_run_size(run, args.x) for run in runs]
        largest = max(sizes)
        predict = args.predict or [2 * largest, 4 * largest, 16 * largest]
        result = scaling_models(
            runs,
            x_field=args.x,
            include=args.include,
            exclude=args.exclude,
            metric=args.metric,
            predict=predict,
            top=args.top or None,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_scaling_models(result)
    return 0
