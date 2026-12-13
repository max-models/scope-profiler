"""Where the ranks ran: CPU affinity and NUMA nodes per rank.

A profile's timing numbers say nothing about *where* the ranks were placed:
``mpirun --bind-to core -n 16`` on a four-socket node packs all 16 ranks on
the first socket, while ``--map-by numa`` spreads them, and the same regions
then take very different times. This module records each rank's CPU affinity,
the NUMA node(s) of those CPUs and its host in the run metadata, and
summarizes them (ranks per NUMA node, idle nodes, CPUs shared between ranks)
for ``scope-profiler inspect``.

Nothing here imports MPI: the caller passes a communicator when there is one.
"""

from __future__ import annotations

import json
import os
import socket
from collections.abc import Iterable, Mapping
from pathlib import Path

# The kernel's view of CPUs and NUMA nodes. Missing on macOS and in
# containers without sysfs mounted; every field is then simply empty.
_CPU_SYSFS = Path("/sys/devices/system/cpu")
_NODE_SYSFS = Path("/sys/devices/system/node")


def _affinity_cpus() -> list[int] | None:
    """CPU ids this process may run on, or None where the OS cannot say."""
    get_affinity = getattr(os, "sched_getaffinity", None)
    if get_affinity is None:
        return None
    try:
        return sorted(get_affinity(0))
    except OSError:
        return None


def _numa_nodes(cpus: Iterable[int] | None) -> list[int]:
    """Sorted NUMA node ids of ``cpus``, from sysfs; empty when unknown.

    Every CPU of a NUMA node has a ``nodeN`` entry in its sysfs directory, so
    the union over the CPUs is the rank's set of nodes. A rank bound to more
    than one node reports all of them.
    """
    if not cpus:
        return []
    nodes: set[int] = set()
    for cpu in cpus:
        try:
            entries = os.listdir(_CPU_SYSFS / f"cpu{cpu}")
        except OSError:
            continue
        for name in entries:
            if name.startswith("node") and name[4:].isdigit():
                nodes.add(int(name[4:]))
    return sorted(nodes)


def _host_numa_nodes() -> int | None:
    """Number of NUMA nodes the host has, or None when sysfs is unavailable."""
    try:
        return sum(
            1
            for name in os.listdir(_NODE_SYSFS)
            if name.startswith("node") and name[4:].isdigit()
        )
    except OSError:
        return None


def collect_placement() -> dict:
    """This process's placement: host name, CPUs and NUMA node(s)."""
    cpus = _affinity_cpus()
    return {
        "hostname": socket.gethostname(),
        # None rather than [] when the OS cannot report affinity: an empty
        # list would read as "allowed on no CPU at all".
        "cpus": cpus,
        "numa_nodes": _numa_nodes(cpus),
        "host_numa_nodes": _host_numa_nodes(),
    }


def prepare_placement(
    entries: Iterable[Mapping], detail: str = "minimal"
) -> list[dict]:
    """Normalize per-rank placement records for storage.

    Host names become small indices, so ``num_nodes`` grouping survives in a
    ``metadata_detail="minimal"`` run, which promises that no machine is
    named anywhere in the file. A ``"full"`` run keeps the host name as well.
    """
    hosts: dict[str | None, int] = {}
    prepared = []
    for entry in entries:
        item = dict(entry)
        hostname = item.pop("hostname", None)
        host = hosts.setdefault(hostname, len(hosts))
        record = {
            "host": host,
            "cpus": item.get("cpus"),
            "numa_nodes": list(item.get("numa_nodes") or ()),
            "host_numa_nodes": item.get("host_numa_nodes"),
        }
        if detail == "full" and hostname is not None:
            record["hostname"] = hostname
        prepared.append(record)
    return prepared


def gather_placement(comm, detail: str = "minimal") -> tuple[list[dict], int]:
    """All ranks' placement over ``comm``, and the number of distinct hosts.

    Collective: every rank calls it once at finalize, and gets the same list
    back. The single ``allgather`` carries both the placement records and the
    host names the node count is derived from.
    """
    entries = comm.allgather(collect_placement())
    prepared = prepare_placement(entries, detail)
    return prepared, len({entry.get("hostname") for entry in entries})


def serialize_placement(entries: Iterable[Mapping]) -> list[str]:
    """One JSON document per rank, for an HDF5 dataset or a text export."""
    return [json.dumps(dict(entry), separators=(",", ":")) for entry in entries]


def decode_placement(value) -> list[dict]:
    """Per-rank placement records from what a file or result set stored.

    Accepts the list of dicts the in-memory results carry, the list of JSON
    documents the HDF5 reader returns, and None (a file from before placement
    was recorded, or a run with no output).
    """
    if not value:
        return []
    if isinstance(value, Mapping):
        value = [value]
    decoded = []
    for item in value:
        if isinstance(item, Mapping):
            decoded.append(dict(item))
        elif isinstance(item, (bytes, str)):
            text = (
                item.decode("utf-8", errors="replace")
                if isinstance(item, bytes)
                else item
            )
            try:
                parsed = json.loads(text)
            except ValueError:
                continue
            if isinstance(parsed, Mapping):
                decoded.append(dict(parsed))
    return decoded


def number_ranges(items: Iterable[int]) -> str:
    """``0, 1, 2, 5`` as ``0-2, 5``."""
    numbers = sorted({int(item) for item in items})
    if not numbers:
        return "-"
    runs = []
    start = previous = numbers[0]
    for number in numbers[1:]:
        if number == previous + 1:
            previous = number
            continue
        runs.append((start, previous))
        start = previous = number
    runs.append((start, previous))
    return ", ".join(
        str(start) if start == end else f"{start}-{end}" for start, end in runs
    )


def host_label(host: Mapping) -> str:
    name = host.get("hostname")
    return str(name) if name else f"host {host['host']}"


def placement_report(entries: Iterable[Mapping]) -> dict:
    """Group per-rank placement by host and flag packing problems.

    Parameters
    ----------
    entries : iterable of mapping
        Per-rank records as :func:`prepare_placement` produces them.

    Returns
    -------
    dict
        ``hosts`` (one entry per host, with its ``ranks``, the ``ranks`` per
        NUMA ``numa`` node, the ``ranks`` per ``cpu`` and the host's own
        ``host_numa_nodes``) and ``warnings``: human-readable strings for the
        ranks of one host sitting on fewer NUMA nodes than it has while
        others are idle, and for several ranks of a host sharing a CPU.
        Hosts are labelled by name at ``metadata_detail="full"`` and by index
        otherwise. A rank bound to several NUMA nodes counts on each, so the
        per-node counts can exceed the host's rank count.
    """
    hosts: dict[int, dict] = {}
    for rank, entry in enumerate(entries):
        host = hosts.setdefault(
            int(entry.get("host", 0)),
            {
                "host": int(entry.get("host", 0)),
                "hostname": entry.get("hostname"),
                "host_numa_nodes": entry.get("host_numa_nodes"),
                # Whether any rank of this host reported its CPU set. A
                # container or OS without affinity has nothing to judge.
                "affinity_known": entry.get("cpus") is not None,
                "ranks": [],
                "numa": {},
                "cpus": {},
            },
        )
        host["ranks"].append(rank)
        host["affinity_known"] |= entry.get("cpus") is not None
        for node in entry.get("numa_nodes") or ():
            host["numa"].setdefault(int(node), []).append(rank)
        for cpu in entry.get("cpus") or ():
            host["cpus"].setdefault(int(cpu), []).append(rank)

    warnings = []
    for host in sorted(hosts.values(), key=lambda item: item["host"]):
        label = host_label(host)
        total = host["host_numa_nodes"]
        used = sorted(host["numa"])
        if not host["affinity_known"]:
            continue
        if total and len(used) < total:
            idle = [node for node in range(int(total)) if node not in used]
            warnings.append(
                f"{label}: its {len(host['ranks'])} rank(s) sit on "
                f"{len(used)} of its {total} NUMA nodes; node(s) "
                f"{number_ranges(idle)} are idle",
            )
        shared = {cpu: ranks for cpu, ranks in host["cpus"].items() if len(ranks) > 1}
        if shared:
            examples = ", ".join(
                f"CPU {cpu} by ranks {number_ranges(ranks)}"
                for cpu, ranks in sorted(shared.items())[:3]
            )
            more = f" and {len(shared) - 3} more" if len(shared) > 3 else ""
            warnings.append(
                f"{label}: {len(shared)} CPU(s) are shared by more than one "
                f"rank ({examples}{more})",
            )
    return {
        "hosts": [hosts[key] for key in sorted(hosts)],
        "warnings": warnings,
    }
