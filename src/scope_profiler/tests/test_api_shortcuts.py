"""The module-level API, the ``region`` name, option groups, and ``load``.

These cover the four surfaces added on top of the original
``ProfileManager``-only API: the module-level shortcuts, ``region()`` and its
``profile_region`` alias, the grouped option bags, and format-sniffing
``load()``.
"""

import gzip
import json
import subprocess
import sys

import pytest

from scope_profiler import (
    GPUOptions,
    HDF5Options,
    MemrayOptions,
    ProfileManager,
    ProfilingOptions,
    read_h5,
)
from scope_profiler.profile_config import (
    _CONFIG_FIELDS,
    SetupOptions,
    load_profiling_config,
)
from scope_profiler.profile_io import (
    FORMAT_HDF5,
    FORMAT_HTML,
    FORMAT_JSON,
    sniff_profile_format,
)


@pytest.fixture(autouse=True)
def _reset():
    yield
    ProfileManager._reset()


# --- module-level shortcuts -------------------------------------------------


def test_module_level_names_are_the_manager_methods():
    import scope_profiler as sp

    assert sp.setup.__func__ is ProfileManager.setup.__func__
    assert sp.finalize.__func__ is ProfileManager.finalize.__func__
    assert sp.region.__func__ is ProfileManager.region.__func__
    assert sp.session.__func__ is ProfileManager.session.__func__
    assert sp.profile.__func__ is ProfileManager.profile.__func__
    assert sp.is_active.__func__ is ProfileManager.is_active.__func__
    assert sp.is_configured.__func__ is ProfileManager.is_configured.__func__
    assert sp.registered_regions.__func__ is ProfileManager.registered_regions.__func__
    assert sp.recorded_regions.__func__ is ProfileManager.recorded_regions.__func__
    assert sp.define_region.__func__ is ProfileManager.define_region.__func__
    assert sp.last_results.__func__ is ProfileManager.last_results.__func__
    assert sp.metadata.__func__ is ProfileManager.metadata.__func__


def test_a_whole_run_through_the_module_level_api(tmp_path):
    import scope_profiler as sp

    with sp.session(
        file_path=str(tmp_path / "run.h5"),
        verbose=False,
        return_results=True,
    ) as run:

        @sp.profile
        def decorated():
            sum(range(100))

        with sp.region("solve"):
            decorated()

    assert "solve" in run.results.region_names
    assert "decorated" in run.results.region_names


def test_session_can_decorate_a_function(tmp_path):
    import scope_profiler as sp

    output = tmp_path / "decorated-session.h5"

    @sp.session(file_path=str(output), verbose=False)
    def application():
        with sp.region("work"):
            pass
        return 42

    assert application() == 42
    assert read_h5(output)["work"].num_calls == 1


def test_lifecycle_and_region_queries_distinguish_definition_from_recording(
    tmp_path,
):
    import scope_profiler as sp

    assert not sp.is_configured()
    assert not sp.is_active()

    @sp.profile("work")
    def work():
        pass

    work()
    assert sp.registered_regions() == ("work",)
    assert sp.recorded_regions() == ()
    assert not sp.is_configured()
    assert not sp.is_active()

    sp.setup(file_path=str(tmp_path / "lifecycle.h5"))
    assert sp.is_configured()
    assert sp.is_active()
    assert sp.registered_regions() == ("work",)

    work()
    assert sp.recorded_regions() == ("work",)
    sp.finalize(verbose=False)

    # Explicit finalize remains a checkpoint for backward compatibility.
    assert sp.is_configured()
    assert sp.is_active()


def test_setup_can_finalize_automatically_at_process_exit(tmp_path, monkeypatch):
    import scope_profiler as sp
    from scope_profiler import profile_manager as profile_manager_module

    registered = []
    unregistered = []
    monkeypatch.setattr(profile_manager_module.atexit, "register", registered.append)
    monkeypatch.setattr(
        profile_manager_module.atexit, "unregister", unregistered.append
    )

    output = tmp_path / "automatic.h5"
    sp.setup(file_path=str(output), auto_finalize=True)
    with sp.region("work"):
        pass

    assert len(registered) == 1
    assert not output.exists()

    registered[0]()

    assert read_h5(output)["work"].num_calls == 1
    assert ProfileManager._auto_finalize_callback is None


def test_auto_finalize_writes_during_normal_interpreter_exit(tmp_path):
    output = tmp_path / "at-exit.h5"
    script = tmp_path / "automatic.py"
    script.write_text(
        f"""\
import scope_profiler as sp

sp.setup(file_path={str(output)!r}, auto_finalize=True)
with sp.region("work"):
    pass
""",
        encoding="utf-8",
    )

    subprocess.run([sys.executable, str(script)], check=True, timeout=120)

    assert read_h5(output)["work"].num_calls == 1


def test_explicit_finalize_cancels_automatic_finalization(tmp_path, monkeypatch):
    import scope_profiler as sp
    from scope_profiler import profile_manager as profile_manager_module

    registered = []
    unregistered = []
    monkeypatch.setattr(profile_manager_module.atexit, "register", registered.append)
    monkeypatch.setattr(
        profile_manager_module.atexit, "unregister", unregistered.append
    )

    sp.setup(file_path=str(tmp_path / "manual.h5"), auto_finalize=True)
    sp.finalize(verbose=False)

    assert unregistered == registered
    assert ProfileManager._auto_finalize_callback is None


def test_setup_returns_a_run_handle_and_last_results(tmp_path):
    import scope_profiler as sp

    run = sp.setup(output=None)
    with sp.region("work"):
        pass

    results = run.finalize(verbose=False)

    assert run.results is results
    assert sp.last_results() is results
    assert results["work"].num_calls == 1


def test_defined_region_handle_survives_new_sessions(tmp_path):
    import scope_profiler as sp

    work = sp.define_region("work", tags=("persistent",))
    assert sp.registered_regions() == ("work",)

    outputs = [tmp_path / "first.h5", tmp_path / "second.h5"]
    for output in outputs:
        with sp.session(file_path=str(output), verbose=False):
            with work:
                pass

    assert all(read_h5(output)["work"].num_calls == 1 for output in outputs)


def test_output_alias_can_disable_files_and_rejects_ambiguous_spelling(
    tmp_path,
    monkeypatch,
):
    import scope_profiler as sp

    monkeypatch.chdir(tmp_path)
    sp.setup(output=None)
    with sp.region("work"):
        pass
    sp.finalize(verbose=False)
    assert not (tmp_path / "profiling_data.h5").exists()

    with pytest.raises(TypeError, match="output cannot be combined"):
        sp.setup(output=tmp_path / "unused.h5", file_path=tmp_path / "other.h5")


def test_output_alias_dispatches_json_and_updates_the_run_handle(tmp_path):
    import scope_profiler as sp

    output = tmp_path / "profile.json"
    run = sp.setup(output=output)
    with sp.region("work"):
        pass
    results = run.finalize(verbose=False)

    assert run.file_path == str(output)
    assert output.exists()
    assert not (tmp_path / "profile.json.scope-profiler.h5").exists()
    assert results["work"].num_calls == 1
    assert sp.read_profile(output)["work"].num_calls == 1


def test_scoped_metadata_round_trips_per_call(tmp_path):
    import scope_profiler as sp

    output = tmp_path / "metadata.h5"
    sp.setup(output=output)
    with sp.metadata(step=1, phase="warmup"):
        with sp.region("work"):
            pass
    with sp.metadata(step=2):
        with sp.metadata(phase="solve"):
            with sp.region("work"):
                pass

    results = sp.finalize(verbose=False, return_results=True)

    expected = ({"step": 1, "phase": "warmup"}, {"step": 2, "phase": "solve"})
    assert results["work"][0].event_metadata == expected
    assert read_h5(output)["work"][0].event_metadata == expected
    json_output = tmp_path / "metadata.json"
    sp.write_profile(results, json_output)
    assert sp.read_profile(json_output)["work"][0].event_metadata == expected


def test_scoped_metadata_rejects_aggregation_mode():
    import scope_profiler as sp

    sp.setup(output=None, aggregation_mode=True)

    with pytest.raises(RuntimeError, match="requires per-call data"):
        with sp.metadata(step=1):
            pass


def test_setup_rejects_accidental_replacement(tmp_path):
    import scope_profiler as sp

    first = sp.setup(output=tmp_path / "first.h5")
    with pytest.raises(RuntimeError, match="already configured"):
        sp.setup(output=tmp_path / "second.h5")

    sp.setup(output=tmp_path / "second.h5", replace=True)
    assert ProfileManager.get_config().file_path == str(tmp_path / "second.h5")
    assert not first.is_active
    with pytest.raises(RuntimeError, match="run has been replaced"):
        first.finalize(verbose=False)


def test_run_callable_profiles_without_manual_lifecycle(tmp_path):
    import scope_profiler as sp

    output = tmp_path / "callable.h5"

    def application():
        with sp.region("work"):
            return 42

    assert sp.run(application, output=output) == 42
    assert sp.load(output)["work"].num_calls == 1


def test_profile_metadata_callback_and_outcome(tmp_path):
    import scope_profiler as sp

    output = tmp_path / "decorated.h5"
    sp.setup(output=output)

    @sp.profile(
        "work",
        metadata=lambda value: {"input": value},
        record_outcome=True,
    )
    def work(value):
        return value

    assert work(3) == 3
    sp.finalize(verbose=False)
    assert sp.load(output)["work"][0].event_metadata[0] == {
        "input": 3,
        "status": "ok",
    }


def test_profile_script_and_command_helpers(tmp_path):
    import scope_profiler as sp

    script = tmp_path / "app.py"
    script.write_text(
        'import scope_profiler as sp\nwith sp.region("work"):\n    pass\n',
        encoding="utf-8",
    )
    script_results = sp.profile_script(script, output=tmp_path / "script.h5")
    assert script_results["work"].num_calls == 1

    completed = sp.profile_command(
        [sys.executable, str(script)],
        output=tmp_path / "command.h5",
    )
    assert completed.returncode == 0
    assert completed.profile_results["work"].num_calls == 1


def test_instrument_region_factory_and_environment_setup(tmp_path, monkeypatch):
    import types

    import scope_profiler as sp

    module = types.ModuleType("instrumented")

    def work():
        return 1

    module.work = work
    sp.setup(output=None)
    sp.instrument(module, include=["work"])
    assert module.work() == 1
    assert sp.recorded_regions() == ("instrumented.work",)
    sp.finalize(verbose=False)

    ProfileManager._reset()
    monkeypatch.setenv("SCOPE_PROFILER_OUTPUT", str(tmp_path / "env.h5"))
    monkeypatch.setenv("SCOPE_PROFILER_AUTO_FINALIZE", "false")
    sp.setup_from_env()
    with sp.region_factory("iteration")(step=1):
        pass
    sp.finalize(verbose=False)
    assert sp.load(tmp_path / "env.h5")["iteration"].num_calls == 1


# --- region / profile_region ------------------------------------------------


def test_region_and_profile_region_are_the_same_method():
    assert ProfileManager.region.__func__ is ProfileManager.profile_region.__func__


def test_both_spellings_reach_the_same_region():
    ProfileManager.setup(deactivate_file_output=True)

    assert ProfileManager.region("shared") is ProfileManager.profile_region("shared")


# --- option groups ----------------------------------------------------------


def test_groups_expand_to_the_flat_setting_names():
    options = ProfilingOptions(
        memray=MemrayOptions(enabled=True, native_traces=True),
        gpu=GPUOptions(timing=True, backend="cupy", nvtx=True),
        hdf5=HDF5Options(compression="gzip", compression_level=4, chunk_size=8),
    )

    assert options.to_kwargs() == {
        "use_memray": True,
        "memray_native_traces": True,
        "use_gpu_timing": True,
        "gpu_timing_backend": "cupy",
        "use_nvtx": True,
        "hdf5_compression": "gzip",
        "hdf5_compression_level": 4,
        "hdf5_chunk_size": 8,
    }


def test_group_settings_reach_the_config(tmp_path):
    options = ProfilingOptions(
        file_path=str(tmp_path / "run.h5"),
        hdf5=HDF5Options(compression="gzip", compression_level=4),
    )

    ProfileManager.setup(options=options)
    config = ProfileManager.get_config()

    assert config.hdf5_compression == "gzip"
    assert config.hdf5_compression_level == 4


def test_setting_one_thing_both_ways_is_an_error():
    options = ProfilingOptions(
        hdf5_compression="lzf",
        hdf5=HDF5Options(compression="gzip"),
    )

    with pytest.raises(ValueError, match="both directly and on the 'hdf5'"):
        options.to_kwargs()


def test_an_empty_group_contributes_nothing():
    assert ProfilingOptions(hdf5=HDF5Options()).to_kwargs() == {}


# --- TOML group tables ------------------------------------------------------


def _write_toml(tmp_path, text):
    path = tmp_path / "profiling.toml"
    path.write_text(text)
    return path


def test_toml_sub_tables_flatten_to_flat_settings(tmp_path):
    path = _write_toml(
        tmp_path,
        """
        [profiling]
        file_path = "run.h5"

        [profiling.hdf5]
        compression = "gzip"
        compression_level = 4

        [profiling.memray]
        enabled = true
        """,
    )

    assert load_profiling_config(path) == {
        "file_path": "run.h5",
        "hdf5_compression": "gzip",
        "hdf5_compression_level": 4,
        "use_memray": True,
    }


def test_toml_group_and_flat_spelling_of_one_setting_conflict(tmp_path):
    path = _write_toml(
        tmp_path,
        """
        [profiling]
        hdf5_compression = "lzf"

        [profiling.hdf5]
        compression = "gzip"
        """,
    )

    with pytest.raises(ValueError, match="both directly and as hdf5.compression"):
        load_profiling_config(path)


def test_toml_rejects_an_unknown_key_inside_a_group(tmp_path):
    path = _write_toml(tmp_path, '[profiling.hdf5]\ncompressionn = "gzip"\n')

    with pytest.raises(ValueError, match=r"Unknown \[hdf5\] profiling setting"):
        load_profiling_config(path)


def test_toml_rejects_a_group_that_is_not_a_table(tmp_path):
    path = _write_toml(tmp_path, '[profiling]\nhdf5 = "gzip"\n')

    with pytest.raises(ValueError, match="must be a TOML table"):
        load_profiling_config(path)


def test_toml_group_settings_reach_the_config(tmp_path):
    path = _write_toml(
        tmp_path,
        "[profiling]\ndeactivate_file_output = true\n\n[profiling.gpu]\nnvtx = true\n",
    )

    ProfileManager.setup(config_path=path)

    assert ProfileManager.get_config().use_nvtx is True


# --- setup() keyword handling ----------------------------------------------


def test_setup_options_typed_dict_matches_the_declared_settings():
    """The one place a setting is declared is ``ProfilingOptions``.

    ``SetupOptions`` exists only to give type checkers the ``**overrides``
    keyword names, so it has to be kept equal to the dataclass by hand. This
    is what makes that drift a build failure rather than a silent gap.
    """
    assert set(SetupOptions.__annotations__) == set(_CONFIG_FIELDS)


def test_an_unknown_setup_keyword_names_the_closest_match():
    with pytest.raises(TypeError, match=r"'use_likwd' \(did you mean 'use_likwid'\?\)"):
        ProfileManager.setup(use_likwd=True)


def test_an_unknown_setup_keyword_with_no_near_match_still_raises():
    with pytest.raises(TypeError, match="Unknown profiling setting"):
        ProfileManager.setup(zzzzzzzz=True)


def test_precedence_runs_config_path_then_options_then_keywords(tmp_path):
    path = _write_toml(
        tmp_path,
        '[profiling]\nlabel = "from-toml"\nbuffer_limit = 111\noutput_mode = "direct"\n',
    )

    ProfileManager.setup(
        config_path=path,
        options=ProfilingOptions(label="from-options", buffer_limit=222),
        label="from-keyword",
        deactivate_file_output=True,
    )
    config = ProfileManager.get_config()

    assert config.label == "from-keyword"  # keyword beats options
    assert config.buffer_limit == 222  # options beats the TOML file
    assert config.output_mode == "direct"  # only the TOML file set it


# --- load() -----------------------------------------------------------------


@pytest.fixture
def results(tmp_path):
    ProfileManager.setup(file_path=str(tmp_path / "run.h5"))
    with ProfileManager.region("solve"):
        sum(range(100))
    return ProfileManager.finalize(verbose=False, return_results=True)


def test_load_reads_hdf5(tmp_path, results):
    from scope_profiler import load

    assert "solve" in load(tmp_path / "run.h5").region_names


def test_load_reads_json_and_gzipped_json(tmp_path, results):
    from scope_profiler import load, write_profile

    write_profile(results, tmp_path / "run.json")
    write_profile(results, tmp_path / "run.json.gz")

    assert "solve" in load(tmp_path / "run.json").region_names
    assert "solve" in load(tmp_path / "run.json.gz").region_names


def test_load_goes_by_contents_not_by_name(tmp_path, results):
    """A JSON profile under a ``.h5`` name still reads."""
    from scope_profiler import load, write_profile

    written = write_profile(results, tmp_path / "run.json")
    misnamed = tmp_path / "misnamed.h5"
    misnamed.write_bytes(written.read_bytes())

    assert "solve" in load(misnamed).region_names


def test_load_refuses_an_html_report(tmp_path, results):
    from scope_profiler import load, write_profile

    write_profile(results, tmp_path / "report.html")

    with pytest.raises(ValueError, match="write-only"):
        load(tmp_path / "report.html")


def test_load_reports_a_missing_file(tmp_path):
    from scope_profiler import load

    with pytest.raises(FileNotFoundError, match="No profile at"):
        load(tmp_path / "absent.h5")


def test_sniff_recognises_each_format(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 8)
    (tmp_path / "b.bin").write_text(json.dumps({"regions": {}}))
    (tmp_path / "c.bin").write_bytes(gzip.compress(b"{}"))
    (tmp_path / "d.bin").write_text("<!doctype html>")

    assert sniff_profile_format(tmp_path / "a.bin") == FORMAT_HDF5
    assert sniff_profile_format(tmp_path / "b.bin") == FORMAT_JSON
    assert sniff_profile_format(tmp_path / "c.bin") == FORMAT_JSON
    assert sniff_profile_format(tmp_path / "d.bin") == FORMAT_HTML


def test_sniff_falls_back_to_the_file_name(tmp_path):
    """Unrecognisable leading bytes leave the name as the only evidence."""
    (tmp_path / "mystery.json").write_bytes(b"garbage!")
    (tmp_path / "mystery.dat").write_bytes(b"garbage!")

    assert sniff_profile_format(tmp_path / "mystery.json") == FORMAT_JSON
    assert sniff_profile_format(tmp_path / "mystery.dat") == FORMAT_HDF5


def test_sniff_reports_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        sniff_profile_format(tmp_path / "absent.h5")


def test_session_forwards_options_and_config_path(tmp_path):
    path = _write_toml(tmp_path, "[profiling]\nbuffer_limit = 333\n")

    with ProfileManager.session(
        ProfilingOptions(label="from-options"),
        config_path=path,
        file_path=str(tmp_path / "run.h5"),
        verbose=False,
    ):
        config = ProfileManager.get_config()

    assert config.label == "from-options"
    assert config.buffer_limit == 333
    assert config.file_path == str(tmp_path / "run.h5")


def test_session_rejects_an_unknown_setting():
    with pytest.raises(TypeError, match="Unknown profiling setting"):
        with ProfileManager.session(file_pth="run.h5"):
            pass


def _run_python(code):
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_import_leaves_the_readers_and_their_modules_unloaded():
    _run_python(
        "import sys, numpy\n"
        "before = set(sys.modules)\n"
        "import scope_profiler\n"
        "loaded = set(sys.modules) - before\n"
        "late = {'h5py', 'json', 'socket', 'subprocess', 'tempfile', 'tomllib'}\n"
        "late |= {'scope_profiler.' + name for name in scope_profiler._LAZY.values()}\n"
        "assert not loaded & late, loaded & late\n"
    )


def test_functions_named_like_a_submodule_survive_the_late_imports():
    # `region`, `metadata` and `library` are functions and submodules: a submodule
    # first imported by a late name would take the place of the function
    _run_python(
        "import importlib, types\n"
        "import scope_profiler as sp\n"
        "for module in sorted(set(sp._LAZY.values())):\n"
        "    try:\n"
        "        importlib.import_module('scope_profiler.' + module)\n"
        "    except ModuleNotFoundError as error:\n"
        "        assert not error.name.startswith('scope_profiler'), error\n"
        "for name in sp.__all__:\n"
        "    assert not isinstance(vars(sp).get(name), types.ModuleType), name\n"
    )


def test_late_names_are_exported_and_resolve():
    import scope_profiler as sp

    assert set(sp._LAZY) <= set(sp.__all__)
    for name, module in sp._LAZY.items():
        if module not in ("plotting_scripts", "html_report"):  # optional packages
            assert getattr(sp, name).__name__ == name


def test_a_decorator_does_not_collect_the_metadata_of_a_run():
    _run_python(
        "import sys\n"
        "import scope_profiler as sp\n"
        "@sp.profile('f')\n"
        "def f(): return 1\n"
        "assert f() == 1\n"
        "config = sp.ProfileManager.get_config()\n"
        "assert config._metadata is None\n"
        "assert 'subprocess' not in sys.modules\n"
        "assert config.metadata is config.metadata\n"
    )


def test_setup_collects_the_metadata_at_the_start_of_the_run():
    ProfileManager.setup(deactivate_file_output=True)
    config = ProfileManager.get_config()
    assert config._metadata["start_time_ns"] == config.start_time_ns
    assert config._metadata["timestamp"]
