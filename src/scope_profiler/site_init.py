"""``scope-profiler site init``: the files of a code's Profiling section, scaffolded.

A code puts its profiling catalogue into its own docs site as a section (``scope-profiler
site --section profiling``). :func:`init_section` writes what that needs into the code's
repository: ``profiling/profiling.yaml`` (the manifest), ``profiling/fetch_data.sh`` (a
sparse clone of the code's folder of the results repository), an example case (a script
and its ``scope-profiler jobs`` case file), the generated directories in
``docs/.gitignore`` and a ``profiling`` target in the Makefile. It never overwrites a
file; what it cannot edit safely (the sidebar, the docs workflow, the npm and Python
packages) it returns as snippets to paste.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

#: The public results repository of the max-models codes.
DEFAULT_RESULTS_URL = "https://github.com/max-models/profiling-catalog"

_MANIFEST = """\
# The {title} section of the docs: `make {section}` fetches the runs (fetch_data.sh) and
# writes the pages with `scope-profiler site profiling/profiling.yaml -o {docs} --section {section}`.
# The runs come from {results_url}, where `scope-profiler jobs run <case>.toml --upload`
# puts them; every uploaded folder is an execution of its case, so new runs need no change here.
# Keys: https://max-models.github.io/scope-profiler/reference/cli/#scope-profiler-site
title: {title}
description: Profiling runs of {code}, with the {code} regions turned on.
base: "{base}"

cases:
  - id: {case_id}
    title: {case_title}
    description: An example case; replace it with one of {code}'s.
    tags: [cpu, mpi, strong-scaling]
    scaling: strong
    code:
      - path: {case}.py
    executions:
      path: "data/{code}/{case}/{{execution}}/run*/profiling_data.h5"
"""

_FETCH = """\
#!/usr/bin/env bash
# Fetch {code}'s runs from the results repository into profiling/data (only {code}'s folder).
# When that fails (no network), it warns and keeps the runs fetched before, if any: the docs
# build without them.
set -euo pipefail
cd "$(dirname "$0")"
new=$(mktemp -d data.XXXXXX)
trap 'rm -rf "$new"' EXIT
if git clone -q --depth 1 --filter=blob:none --sparse {results_url} "$new" &&
    git -C "$new" sparse-checkout set {code}; then
    rm -rf data
    mv "$new" data
else
    echo "warning: the profiling runs could not be fetched; the docs show those of the last fetch" >&2
fi
"""

_SCRIPT = '''\
"""An example profiling case of {code}: replace the body with a real workload."""

import argparse

import scope_profiler as sp


def main() -> None:
    """Run the workload with {code}'s own regions turned on and write the profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-out", default="profiling_data.h5")
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    with sp.session(file_path=args.profile_out, enable_tags=["{code}"], verbose=False):
        for _ in range(args.steps):
            with sp.region("step"):
                sum(i * i for i in range(100_000))


if __name__ == "__main__":
    main()
'''

_CASE = """\
# {case_title}: the example case of {code} ({case}.py).
#
#   scope-profiler jobs run profiling/{case}.toml --upload            # on a cluster: SLURM jobs
#   scope-profiler jobs run profiling/{case}.toml --scheduler dry-run
#
# --upload pushes every finished run to the results repository, where the {title} section of
# the docs picks it up (profiling.yaml).

[case]
label = "{case}"
name = "{case_title}"
command = ["python", "{{case_dir}}/{case}.py", "--profile-out", "{{profile}}", "{{args}}"]
inputs = ["{case}.py"]
env = {{ OMP_NUM_THREADS = "1" }}

[[launch]]
ntasks = [1, 2, 4, 8]
args = ["--steps", "10"]
# Facts about each run, shown as columns of the runs table (not part of its name).
info = {{ steps = 10, ranks = "{{ntasks}}" }}
sbatch = {{ time = "00:10:00" }}

[store]
url = "{results_push_url}"
path = "{code}/{{label}}"
# The results repository is public: host names and private paths are left out.
public = true
"""

# Phony: the folder profiling/ would otherwise make the target "up to date".
_MAKE_TARGET = """
.PHONY: {section}
{section}:  ## fetch the profiling runs and write the {title} section of the docs
\tbash profiling/fetch_data.sh
\t$(or $(PYTHON),python) -m scope_profiler site profiling/profiling.yaml -o {docs} --section {section}
"""


@dataclass
class InitResult:
    """What :func:`init_section` did: the files written, those it left alone, the snippets."""

    written: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    snippets: list[tuple[str, str]] = field(default_factory=list)


def _write_new(path: Path, text: str, result: InitResult, executable=False) -> None:
    if path.exists():
        result.skipped.append(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(0o755)
    result.written.append(path)


def init_section(
    root: str | Path = ".",
    code: str | None = None,
    section: str = "profiling",
    base: str | None = None,
    results_url: str = DEFAULT_RESULTS_URL,
    case: str = "example",
    docs: str = "docs",
) -> InitResult:
    """Scaffold a code's Profiling section in the repository at ``root``.

    Parameters
    ----------
    root : str or Path
        The code's repository.
    code : str or None
        The code's name: its folder in the results repository and its region tag.
        Defaults to the name of ``root``.
    section : str
        The section of the docs site (``src/content/docs/<section>``).
    base : str or None
        The docs site's base path; ``/<code>`` by default.
    results_url : str
        The results repository the runs are fetched from and uploaded to.
    case : str
        The label of the example case (``profiling/<case>.toml`` and ``.py``).
    docs : str
        The Astro project of the docs, relative to ``root``.

    Returns
    -------
    InitResult
        The files written, those skipped because they exist, and the snippets to paste.
    """
    root = Path(root).resolve()
    code = code or root.name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", code):
        raise ValueError(f"code name {code!r}: use letters, digits, '.', '_' and '-'")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case):
        raise ValueError(f"case label {case!r}: use letters, digits, '_' and '-'")
    if not re.fullmatch(r"[a-z0-9-]+", section):
        raise ValueError(f"section {section!r}: use lower-case letters, digits and '-'")
    base = base if base is not None else f"/{code}"
    title = section.replace("-", " ").capitalize()
    values = {
        "code": code,
        "section": section,
        "title": title,
        "base": base,
        "docs": docs,
        "case": case,
        "case_id": case.replace("_", "-").lower(),
        "case_title": f"{case.replace('_', ' ').capitalize()} case",
        "results_url": results_url,
        "results_push_url": (
            results_url if results_url.endswith(".git") else f"{results_url}.git"
        ),
    }
    result = InitResult()
    folder = root / "profiling"
    _write_new(folder / "profiling.yaml", _MANIFEST.format(**values), result)
    _write_new(
        folder / "fetch_data.sh", _FETCH.format(**values), result, executable=True
    )
    _write_new(folder / f"{case}.py", _SCRIPT.format(**values), result)
    _write_new(folder / f"{case}.toml", _CASE.format(**values), result)

    ignored = [
        f"src/content/docs/{section}/",
        f"public/{section}/",
        "src/components/scope-profiler/",
    ]
    docs_dir = root / docs
    gitignore = docs_dir / ".gitignore"
    if docs_dir.is_dir():
        present = (
            gitignore.read_text(encoding="utf-8").splitlines()
            if gitignore.is_file()
            else []
        )
        missing = [line for line in ignored if line not in present]
        if missing:
            text = "\n".join(present).rstrip("\n")
            lines = [
                f"# written by `scope-profiler site --section {section}`",
                *missing,
            ]
            gitignore.write_text(
                (text + "\n\n" if text else "") + "\n".join(lines) + "\n",
                encoding="utf-8",
            )
            result.written.append(gitignore)
        else:
            result.skipped.append(gitignore)
    else:
        result.snippets.append((f"{docs}/.gitignore", "\n".join(ignored)))
    root_ignore = root / ".gitignore"
    data_line = "profiling/data/"
    if (
        not root_ignore.is_file()
        or data_line not in root_ignore.read_text(encoding="utf-8").splitlines()
    ):
        result.snippets.append((".gitignore", data_line))

    makefile = root / "Makefile"
    target = _MAKE_TARGET.format(**values)
    if makefile.is_file():
        text = makefile.read_text(encoding="utf-8")
        if re.search(rf"(?m)^{re.escape(section)}\s*:", text):
            result.skipped.append(makefile)
        else:
            makefile.write_text(text.rstrip("\n") + "\n" + target, encoding="utf-8")
            result.written.append(makefile)
            result.snippets.append(
                (
                    "Makefile",
                    (
                        f"docs-dev: {section}   # and the same for docs-build, so the "
                        "pages are written first"
                    ),
                )
            )
    else:
        result.snippets.append(("Makefile", target.strip("\n")))

    result.snippets.extend(
        [
            (
                f"{docs}/astro.config.mjs",
                (
                    f"nav: [/* ... */ {{ label: '{title}', link: '/{section}/' }}],\n"
                    "sidebar: [\n"
                    "\t/* ... */\n"
                    f"\t{{ label: '{title}', items: [{{ autogenerate: "
                    f"{{ directory: '{section}', collapsed: true }} }}] }},\n"
                    "],"
                ),
            ),
            (
                ".github/workflows/docs.yml (the shared workflow's input)",
                f"pre-build: make {section} PYTHON=.venv/bin/python",
            ),
            (
                f"{docs}/ (npm)",
                "npm install @scope-profiler/plotly plotly.js-dist-min",
            ),
            (
                "pyproject.toml (the docs extra)",
                '"scope-profiler[pproc,site]>=0.9.0",',
            ),
        ]
    )
    return result
