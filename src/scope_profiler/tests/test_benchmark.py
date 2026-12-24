import json
import subprocess
import sys

import pytest

from scope_profiler.benchmark import (
    BenchmarkConfig,
    BenchmarkError,
    _run_correctness,
    compare_benchmarks,
    load_config,
    run_benchmark,
)


def test_load_config_resolves_script_and_defaults(tmp_path):
    script = tmp_path / "bench.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    config = tmp_path / "bench.toml"
    config.write_text(
        '[benchmark]\nscript = "bench.py"\nruns = 2\n[correctness]\ncommand = []\n',
        encoding="utf-8",
    )

    loaded = load_config(config)

    assert loaded.script == str(script.resolve())
    assert loaded.runs == 2
    assert loaded.correctness_command == ()


def test_missing_script_is_rejected(tmp_path):
    config = tmp_path / "bench.toml"
    config.write_text('[benchmark]\nscript = "missing.py"\n', encoding="utf-8")

    with pytest.raises(BenchmarkError, match="does not exist"):
        load_config(config)


def test_run_benchmark_writes_repeated_manifest(tmp_path):
    script = tmp_path / "bench.py"
    script.write_text(
        "from scope_profiler import ProfileManager\n"
        "with ProfileManager.profile_region('work'):\n"
        "    pass\n",
        encoding="utf-8",
    )
    config = BenchmarkConfig(
        name="test",
        script=str(script),
        runs=2,
        warmups=0,
        timeout_seconds=30.0,
        output_dir=str(tmp_path / "out"),
    )

    manifest = run_benchmark(config, label="baseline")

    assert manifest["correctness"]["passed"] is True
    assert len(manifest["profiles"]) == 2
    manifest_path = tmp_path / "out" / "test" / "baseline" / "benchmark.json"
    assert json.loads(manifest_path.read_text())["format"] == 1


def test_compare_benchmarks_requires_speedup_and_correctness():
    baseline = {"label": "baseline", "total_time_seconds": {"median": 10.0}}
    candidate = {
        "label": "candidate",
        "total_time_seconds": {"median": 9.0},
        "correctness": {"passed": True},
        "config": {"threshold_pct": 2.0},
    }

    result = compare_benchmarks(baseline, candidate)

    assert result["speedup"] == pytest.approx(10 / 9)
    assert result["decision"] == "keep"
    assert result["noise_seconds"] is None


def test_compare_benchmarks_rejects_a_speedup_within_the_noise():
    def manifest(median, stdev):
        stats = {"median": median, "stdev": stdev, "count": 5}
        return {
            "total_time_seconds": stats,
            "correctness": {"passed": True},
            "config": {"threshold_pct": 2.0},
        }

    noisy = compare_benchmarks(manifest(10.0, 2.0), manifest(9.5, 2.0))
    assert noisy["noise_seconds"] == pytest.approx(2 * 2.0 * (2 / 5) ** 0.5)
    assert noisy["significant"] is False
    assert noisy["decision"] == "reject"

    quiet = compare_benchmarks(manifest(10.0, 0.05), manifest(9.5, 0.05))
    assert quiet["significant"] is True
    assert quiet["decision"] == "keep"


def _config(tmp_path, body="pass\n", **settings):
    script = tmp_path / "bench.py"
    script.write_text(body, encoding="utf-8")
    return BenchmarkConfig(
        name="test",
        script=str(script),
        output_dir=str(tmp_path / "out"),
        **{"runs": 2, "warmups": 0, "timeout_seconds": 60.0, **settings},
    )


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "Could not read benchmark config"),
        ("[benchmark", "Invalid benchmark TOML"),
        ("[benchmark]\nruns = 3\n", "must define benchmark.script"),
        ('[benchmark]\nscript = "bench.py"\nruns = 1\n', "at least 2"),
        ('[benchmark]\nscript = "bench.py"\nwarmups = -1\n', "non-negative"),
        ('[benchmark]\nscript = "bench.py"\ntimeout_seconds = 0\n', "positive"),
        ('[benchmark]\nscript = "bench.py"\nthreshold_pct = -1\n', "threshold_pct"),
    ],
)
def test_bad_config_is_rejected(tmp_path, content, message):
    (tmp_path / "bench.py").write_text("pass\n", encoding="utf-8")
    config = tmp_path / "bench.toml"
    if content is not None:
        config.write_text(content, encoding="utf-8")

    with pytest.raises(BenchmarkError, match=message):
        load_config(config)


def test_single_word_correctness_command_is_one_argument(tmp_path):
    (tmp_path / "bench.py").write_text("pass\n", encoding="utf-8")
    config = tmp_path / "bench.toml"
    config.write_text(
        '[benchmark]\nscript = "bench.py"\n[correctness]\ncommand = "check.sh"\n',
        encoding="utf-8",
    )
    assert load_config(config).correctness_command == ("check.sh",)


def test_failing_script_fails_the_benchmark(tmp_path):
    config = _config(tmp_path, "raise SystemExit('broken input')\n")
    with pytest.raises(BenchmarkError, match=r"exit code 1: [\s\S]*broken input"):
        run_benchmark(config)


def test_slow_script_is_stopped(tmp_path):
    config = _config(tmp_path, "import time\ntime.sleep(60)\n", timeout_seconds=0.5)
    with pytest.raises(BenchmarkError, match=r"exceeded 0\.5s"):
        run_benchmark(config)


def test_run_without_a_profile_is_an_error(tmp_path, monkeypatch):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    config = _config(tmp_path, only_user_code=False, args=("--size", "4"))
    with pytest.raises(BenchmarkError, match="produced no profile"):
        run_benchmark(config)
    assert commands[0][-4:] == ["--all", config.script, "--size", "4"]


def test_correctness_command_decides_whether_a_run_passed(tmp_path):
    def check(code, **settings):
        config = _config(
            tmp_path, correctness_command=("python", "-c", code), **settings
        )
        return _run_correctness(config)

    passed = check("print('fine')")
    assert (passed["configured"], passed["passed"]) == (True, True)
    assert passed["stdout_tail"] == "fine\n"
    assert passed["command"][0] == sys.executable

    failed = check("raise SystemExit(3)")
    assert (failed["passed"], failed["returncode"]) == (False, 3)

    late = check("import time; time.sleep(60)", correctness_timeout_seconds=0.5)
    assert (late["passed"], late["error"]) == (False, "timeout")


def test_manifests_are_compared_from_their_files(tmp_path):
    paths = []
    for name, median in (("a", 10.0), ("b", 12.0)):
        path = tmp_path / f"{name}.json"
        stats = {"median": median, "count": 3}
        path.write_text(json.dumps({"label": name, "total_time_seconds": stats}))
        paths.append(str(path))

    result = compare_benchmarks(*paths)
    assert result["relative_change_pct"] == pytest.approx(20.0)
    # Three runs, but without their spread there is no noise to compare with.
    assert result["noise_seconds"] is None
    assert result["decision"] == "reject"
