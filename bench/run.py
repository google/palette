# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmark planner, sequential TCP runner, provenance manifest writer, and verifier."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from bench.hosts import (
    DEFAULT_READY_TIMEOUT_S,
    check_host_idle,
    host_snapshot,
    is_local_host,
    load_hosts_config,
    parse_cpuset,
    resolve_cpuset,
    run_tcp_pair,
    run_tcp_servers,
    server_numactl,
    stage_remote,
)
from bench.hosts import run as host_run
from bench.jobs import (
    PAL2_JOB_FILES,
    PAL2_META_FILE,
    PAL_JOB_FILES,
    PAL_META_FILE,
    load_job,
)
from bench.records import read_records_jsonl, validate_records, write_records_jsonl
from bench.systems import ADAPTERS, get_adapter, tiptoe
from bench.systems.amora import INPUT_FILES as AMORA_INPUT_FILES
from bench.systems.base import (
    CommandPair,
    PalSystemAdapter,
    check_bundle_rows,
    online_cpu,
)
from bench.systems.pacmann import INPUT_FILES as PACMANN_INPUT_FILES
from bench.systems.palette2 import CLIENT_LOG, CommandGroup
from experiments.artifact_accuracy import (
    default_amora_clusters,
    default_tiptoe_clusters,
)
from palette.config import IndexConfig
from palette.indexer import build_index
from palette.metrics import (
    DEFAULT_ALPHA,
    DEFAULT_RHO,
    InfeasibleGeometry,
    client_state_bytes,
    dictionary_bytes,
    plan_geometry,
)
from palette.prepare import load_inputs
from palette.storage import Index, sha256_file, write_json

_INDEX_CONFIG_FIELDS = frozenset(f.name for f in fields(IndexConfig))


def is_pal(system: str) -> bool:
    """Return whether system runs PALETTE jobs (client.pal + workload.bin); invariant: raises KeyError on unknown systems."""
    return isinstance(get_adapter(system), PalSystemAdapter)


def _missing_job_files(run_dir: Path, files: Sequence[str] = PAL_JOB_FILES) -> list[str]:
    return [name for name in files if not (Path(run_dir) / name).is_file()]


def git_revision(cwd: Path | None = None) -> str:
    """Return the current git HEAD commit SHA; invariant: returns a non-empty hex SHA or 'unknown'."""
    try:
        proc = host_run(["git", "rev-parse", "HEAD"], cwd=cwd, check=False, timeout=5.0)
        rev = proc.stdout.strip()
        return rev if proc.returncode == 0 and rev else "unknown"
    except OSError:
        return "unknown"


def build_plan_entry(
    system: str,
    config: Mapping[str, Any],
    *,
    documents: int = 100_000,
    dimension: int = 768,
    bytes_per_doc: int | None = None,
    alpha: float = DEFAULT_ALPHA,
    budget_bytes: int = 4 * 1024 * 1024,
    rho: float = DEFAULT_RHO,
    coloring: str = "localsearch",
    threads: int = 1,
    profile: str = "loopback",
    warmups: int = 1,
    repeats: int = 1,
    bundle_rows: int | None = None,
) -> dict[str, Any]:
    """Create one (system, config, geometry) plan dictionary; invariant: system is registered and geometry is valid."""
    get_adapter(system)
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    check_bundle_rows(bundle_rows)
    cfg = dict(config)
    cfg_br = cfg.get("bundle_rows", None)
    check_bundle_rows(cfg_br)
    resolved_bundle_rows = bundle_rows if bundle_rows is not None else cfg_br
    if resolved_bundle_rows is not None:
        if system != "pal-inspire":
            raise ValueError(f"bundle_rows is only supported for pal-inspire, got {system!r}")
        cfg["bundle_rows"] = resolved_bundle_rows
    else:
        cfg.pop("bundle_rows", None)
    dtype = str(cfg.get("dtype", "fp32"))
    bpd = int(dimension) // 8 if bytes_per_doc is None else int(bytes_per_doc)
    if is_pal(system):
        opq_dim = cfg.get("opq_dim")
        gp = plan_geometry(
            documents,
            dimension,
            budget_bytes,
            bpd,
            alpha=alpha,
            rho=rho,
            opq_dim=opq_dim,
            dtype=dtype,
            coloring=cfg.get("coloring", coloring),  # type: ignore[arg-type]
        )
        geom = {
            "documents": int(documents),
            "dimension": int(dimension),
            "bytes_per_doc": bpd,
            "alpha": float(alpha),
            "alpha_hat": gp.alpha_hat,
            "alpha_feasible": gp.alpha_feasible,
            "opq_dim": opq_dim,
            "dtype": dtype,
            "budget_bytes": int(budget_bytes),
            "k": gp.n_clusters,
            "h": gp.max_cluster_size,
            "n_probe": gp.n_probe,
            "coloring": gp.coloring,
            "num_colors": gp.num_colors,
            "dictionary_bytes": dictionary_bytes(dimension, bpd, opq_dim=opq_dim, dtype=dtype),
            "state_bytes": client_state_bytes(gp.n_clusters, dimension, bpd, opq_dim=opq_dim, dtype=dtype),
            "capacity": gp.n_clusters * gp.max_cluster_size,
            "rho": float(rho),
        }
        cfg.setdefault("n_clusters", gp.n_clusters)
        cfg.setdefault("max_cluster_size", gp.max_cluster_size)
        cfg.setdefault("m_subvectors", bpd)
        cfg.setdefault("n_probe", gp.n_probe)
        cfg.setdefault("coloring", gp.coloring)
        cfg.setdefault("num_colors", gp.num_colors)
        cfg.setdefault("n_bits", 8)
        cfg.setdefault("dtype", dtype)
    else:
        geom = {"documents": int(documents), "dimension": int(dimension), "budget_bytes": int(budget_bytes), "dtype": dtype}
        if system == "tiptoe":
            cfg.setdefault("n_clusters", default_tiptoe_clusters(documents))
            cfg.setdefault("hint_mb", tiptoe.DEFAULT_HINT_MB)
            geom["k"] = int(cfg["n_clusters"])
        elif system == "amora":
            cfg.setdefault("n_clusters", default_amora_clusters(documents, dimension))
            geom["k"] = int(cfg["n_clusters"])
    return {
        "system": system,
        "config": cfg,
        "geometry": geom,
        "threads": int(threads),
        "profile": profile,
        "warmups": int(warmups),
        "repeats": int(repeats),
    }


def generate_plan(
    systems: Sequence[str],
    *,
    budgets_bytes: Sequence[int] = (4 * 1024 * 1024,),
    bytes_per_doc_list: Sequence[int] | None = None,
    alphas: Sequence[float] = (DEFAULT_ALPHA,),
    threads_list: Sequence[int] = (1,),
    documents: int = 100_000,
    dimension: int = 768,
    rho: float = DEFAULT_RHO,
    dtype: str = "fp32",
    opq_dim: int | None = None,
    coloring: str = "localsearch",
    profile: str = "loopback",
    warmups: int = 1,
    repeats: int = 1,
    bundle_rows: int | None = None,
    harness_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build a list of (system, config, geometry) plan entries across systems, budgets, and thread counts; invariant: non-empty list.

    harness_config (e.g. ``n_clusters``, ``hint_mb``, ``artifact_dir``) is merged into tiptoe/pacmann/amora entry configs.
    """
    if not systems:
        raise ValueError("systems must not be empty")
    check_bundle_rows(bundle_rows)
    if bundle_rows is not None and "pal-inspire" not in systems:
        raise ValueError(f"bundle_rows is only supported for pal-inspire, got {list(systems)!r}")
    bpd_values = tuple(bytes_per_doc_list) if bytes_per_doc_list else (int(dimension) // 8,)
    alpha_values = tuple(alphas) if alphas else (DEFAULT_ALPHA,)
    entries: list[dict[str, Any]] = []
    for sys_name in systems:
        for budget in budgets_bytes:
            for bpd in bpd_values:
                for alpha in alpha_values:
                    for threads in threads_list:
                        cfg: dict[str, Any] = {"dtype": dtype, "opq_dim": opq_dim}
                        if not is_pal(sys_name):
                            cfg.update(harness_config or {})
                        try:
                            entries.append(
                                build_plan_entry(
                                    sys_name,
                                    cfg,
                                    documents=documents,
                                    dimension=dimension,
                                    bytes_per_doc=bpd,
                                    alpha=alpha,
                                    budget_bytes=budget,
                                    rho=rho,
                                    coloring=coloring,
                                    threads=threads,
                                    profile=profile,
                                    warmups=warmups,
                                    repeats=repeats,
                                    bundle_rows=bundle_rows if sys_name == "pal-inspire" else None,
                                )
                            )
                        except InfeasibleGeometry as exc:
                            print(
                                f"note: skipping infeasible point system={sys_name} budget={budget} "
                                f"bytes_per_doc={bpd} alpha={alpha:g}: {exc}",
                                file=sys.stderr,
                            )
    if not entries:
        raise InfeasibleGeometry("no feasible geometry points in plan")
    return entries


def write_plan(path: Path, plan: Sequence[Mapping[str, Any]]) -> None:
    """Serialize a benchmark plan list to JSON; invariant: round-trips with load_plan."""
    write_json(path, list(plan), sort_keys=True)


def load_plan(path: Path) -> list[dict[str, Any]]:
    """Load and validate a benchmark plan JSON file; invariant: every entry has system, config, and geometry."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("plan JSON must be a non-empty list of entries")
    for idx, entry in enumerate(data):
        if not isinstance(entry, dict) or not {"system", "config", "geometry"} <= set(entry):
            raise ValueError(f"plan entry {idx} is missing required keys ('system', 'config', 'geometry')")
        get_adapter(str(entry["system"]))
    return data


def prepare_plan(
    plan: Sequence[Mapping[str, Any]],
    run_dirs: Sequence[Path],
    vectors: np.ndarray,
    queries: np.ndarray,
    *,
    topk: int = 10,
    inputs_dir: Path | None = None,
) -> None:
    """Materialize each entry's adapter inputs in its run dir; invariant: PALETTE indexes are built from the entry's own config.

    vectors must be (documents, dimension) and queries (Q, dimension) as planned. Each distinct PALETTE IndexConfig is
    built once and released after its last entry, so only indexes still needed by later entries stay in memory.
    tiptoe/pacmann/amora fit from the ``palette prepare`` inputs_dir (cached) unless their config names an artifact_dir.
    """
    for entry in plan:
        want = (int(entry["geometry"]["documents"]), int(entry["geometry"]["dimension"]))
        if vectors.shape != want or queries.ndim != 2 or queries.shape[1] != want[1]:
            raise ValueError(
                f"vectors {vectors.shape} / queries {queries.shape} do not match plan (documents, dimension) = {want}"
            )
    configs = [
        IndexConfig(**{k: v for k, v in e["config"].items() if k in _INDEX_CONFIG_FIELDS})
        if is_pal(str(e["system"]))
        else None
        for e in plan
    ]
    pending = Counter(cfg for cfg in configs if cfg is not None)
    cache: dict[IndexConfig, Index] = {}
    for entry, run_dir, cfg in zip(plan, run_dirs, configs):
        inputs: dict[str, Any] = {"queries": queries, "topk": topk}
        if cfg is None:
            inputs["inputs_dir"] = None if inputs_dir is None else str(inputs_dir)
        else:
            if cfg not in cache:
                cache[cfg] = build_index(vectors, cfg)
            pending[cfg] -= 1
            inputs["index"] = cache[cfg] if pending[cfg] else cache.pop(cfg)
        get_adapter(str(entry["system"])).prepare(adapter_inputs(entry, inputs), Path(run_dir))


def _recorded_digests(run_dir: Path) -> dict[str, str]:
    """SHA-256 digests that export already recorded: ``amora_meta.json``, ``job.json``, and ``job2.json`` inputs."""
    run_dir = Path(run_dir)
    recorded: dict[str, str] = {}
    if (run_dir / "amora_meta.json").is_file():
        recorded.update(load_job(run_dir, "amora_meta.json").get("sha256", {}))
    for name in (PAL_META_FILE, PAL2_META_FILE):
        if not (run_dir / name).is_file():
            continue
        meta = load_job(run_dir, name)
        for entry in (meta, meta.get("hop1", {}), meta.get("hop2", {})):  # job2.json records each hop's workload
            for kind in ("client", "workload"):
                if f"{kind}_file" in entry and f"{kind}_sha256" in entry:
                    recorded[str(entry[f"{kind}_file"])] = str(entry[f"{kind}_sha256"])
    return recorded


def collect_input_digests(run_dir: Path) -> dict[str, str]:
    """Compute SHA-256 digests for all prepared input binaries and metadata files in run_dir; invariant: returns lowercase hex digests.

    Inputs whose digest export already recorded (the multi-GB PALETTE / PALETTE2 workloads and clients in
    ``job.json`` / ``job2.json``, Amora's symlinked index in ``amora_meta.json``) reuse it instead of re-hashing.
    """
    digests: dict[str, str] = {}
    recorded = _recorded_digests(run_dir)
    candidates = (
        *PAL_JOB_FILES, PAL_META_FILE,
        *PAL2_JOB_FILES, PAL2_META_FILE,
        "tiptoe.bin", "tiptoe_layout.npz", "tiptoe_meta.json",
        *PACMANN_INPUT_FILES, "pacmann_meta.json",
        *AMORA_INPUT_FILES, "amora_meta.json",
    )  # fmt: skip
    for candidate in candidates:
        fpath = Path(run_dir) / candidate
        if fpath.is_file():
            digests[candidate] = recorded.get(candidate) or sha256_file(fpath)
    return digests


def write_manifest(
    run_dir: Path,
    *,
    system: str,
    config: Mapping[str, Any],
    geometry: Mapping[str, Any],
    input_digests: Mapping[str, str],
    profile: str = "loopback",
    threads: int = 1,
    host_info: Mapping[str, Any] | None = None,
    revision: str | None = None,
    server_numactl: Sequence[str] = (),
) -> dict[str, Any]:
    """Write per-run manifest.json; invariant: records system, revision, host_snapshot, config, geometry, input_digests,
    and server_numactl when non-empty."""
    manifest = {
        "system": system,
        "revision": git_revision() if revision is None else revision,
        "host_snapshot": host_snapshot() if host_info is None else dict(host_info),
        "profile": profile,
        "threads": int(threads),
        "config": dict(config),
        "geometry": dict(geometry),
        "input_digests": dict(input_digests),
    }
    if server_numactl:
        manifest["server_numactl"] = list(server_numactl)
    write_json(Path(run_dir) / "manifest.json", manifest, sort_keys=True)
    return manifest


def _commands_on(
    host: str | None, run_dir: Path, local_pair: CommandPair, binary: str, profile: Mapping[str, Any]
) -> CommandPair:
    """Return local_pair with paths valid on host; invariant: a remote host gets run_dir's inputs and binary staged.

    Every argv path under run_dir or the binary's directory is rebased onto the staged remote copies.
    """
    if is_local_host(host):
        return local_pair
    if not profile.get("remote_root"):
        raise ValueError(f"profile must set remote_root to run on remote host {host!r}")
    remote_dir, remote_bin = stage_remote(str(host), str(profile["remote_root"]), run_dir, [binary])
    moves = ((str(run_dir), str(remote_dir)), (str(Path(binary).parent), str(remote_bin)))

    def rebase(arg: str) -> str:
        for old, new in moves:
            if arg == old or arg.startswith(f"{old}/"):
                return new + arg[len(old) :]
        return arg

    return replace(
        local_pair,
        server_argv=tuple(map(rebase, local_pair.server_argv)),
        client_argv=tuple(map(rebase, local_pair.client_argv)),
        server_log=Path(rebase(str(local_pair.server_log))),
        client_log=Path(rebase(str(local_pair.client_log))),
    )


def adapter_inputs(entry: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return prepare() inputs for entry; invariant: PALETTE adapters also get the entry's bundle_rows (recorded in
    job.json costs); non-PALETTE adapters get the entry's config, warmups and repeats."""
    if is_pal(str(entry["system"])):
        return {"bundle_rows": entry.get("config", {}).get("bundle_rows"), **inputs}
    extra = {"warmups": int(entry.get("warmups", 1)), "repeats": int(entry.get("repeats", 1))}
    return {**entry.get("config", {}), **extra, **inputs}


def execute_entry(
    entry: Mapping[str, Any],
    out_dir: Path,
    *,
    inputs: Mapping[str, Any] | None = None,
    dry_run: bool = False,
    check_idle: bool = False,
    hosts_config: Mapping[str, Any] | None = None,
    ready_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Execute one (system, config, geometry) plan entry; invariant: always writes manifest.json and writes records.jsonl when not dry_run.

    ready_timeout_s (server setup deadline) defaults to the profile's ``ready_timeout_s``, else DEFAULT_READY_TIMEOUT_S.
    """
    system = str(entry["system"])
    adapter = get_adapter(system)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if inputs is not None:
        adapter.prepare(adapter_inputs(entry, inputs), out_dir)
    missing = _missing_job_files(out_dir, adapter.job_files) if not dry_run else []
    if missing:
        raise ValueError(f"{out_dir} lacks {', '.join(missing)}; pass inputs (bench.run run --inputs DIR)")
    hcfg = load_hosts_config() if hosts_config is None else dict(hosts_config)
    profile = str(entry.get("profile", hcfg["default_profile"]))
    prof = hcfg["profiles"][profile]
    threads = int(entry.get("threads", 1))
    srv_cpu = resolve_cpuset(adapter.server_cpu_count(threads), role="server", profile=profile, config=hcfg)
    cli_cpu = resolve_cpuset(1, role="client", profile=profile, config=hcfg)
    if threads == 1 and not is_local_host(prof.get("server_host")):
        raise ValueError(f"profile {profile!r}: threads=1 entries need a local server host (NUMA node read from sysfs)")
    numa = server_numactl(threads=threads, online=online_cpu(parse_cpuset(srv_cpu)), require_binary=not dry_run)
    if check_idle and not dry_run:
        check_host_idle(prof.get("server_host"), max_busy_fraction=float(prof.get("idle_max_busy_fraction", 0.15)))
    pal_kwargs = {"bundle_rows": entry.get("config", {}).get("bundle_rows")} if adapter.accepts_bundle_rows else {}
    cmd_pair = adapter.commands(
        out_dir,
        threads=threads,
        cpus={"server": srv_cpu, "client": cli_cpu},
        bind_addr=str(prof.get("bind_addr", "127.0.0.1:50091")),
        warmups=int(entry.get("warmups", 1)),
        repeats=int(entry.get("repeats", 1)),
        **pal_kwargs,
    )
    ready_s = float(ready_timeout_s if ready_timeout_s is not None else prof.get("ready_timeout_s", DEFAULT_READY_TIMEOUT_S))
    if not dry_run and isinstance(cmd_pair, CommandGroup):
        if not (is_local_host(prof.get("server_host")) and is_local_host(prof.get("client_host"))):
            raise ValueError(f"profile {profile!r}: {system} runs its servers and client on the local host only")
        run_tcp_servers(
            [(s.argv, s.log, s.env) for s in cmd_pair.servers],
            cmd_pair.client_argv,
            client_log=cmd_pair.client_log,
            server_cpuset=srv_cpu,
            client_cpuset=cli_cpu,
            client_env=cmd_pair.client_env,
            server_numa=numa,
            ready_text=cmd_pair.ready_text,
            ready_timeout_s=ready_s,
        )
        records = adapter.parse_logs(cmd_pair.servers[0].log, cmd_pair.client_log, expected_threads=threads)
        write_records_jsonl(out_dir / "records.jsonl", records)
    elif not dry_run:
        srv_host, cli_host = prof.get("server_host"), prof.get("client_host")
        srv_pair = _commands_on(srv_host, out_dir, cmd_pair, cmd_pair.server_argv[0], prof)
        cli_pair = _commands_on(cli_host, out_dir, cmd_pair, cmd_pair.client_argv[0], prof)
        run_tcp_pair(
            srv_pair.server_argv,
            cli_pair.client_argv,
            server_log=cmd_pair.server_log,
            client_log=cmd_pair.client_log,
            server_host=srv_host,
            client_host=cli_host,
            server_remote_log=None if is_local_host(srv_host) else str(srv_pair.server_log),
            client_remote_log=None if is_local_host(cli_host) else str(cli_pair.client_log),
            server_cpuset=srv_cpu,
            client_cpuset=cli_cpu,
            server_env=cmd_pair.server_env,
            client_env=cmd_pair.client_env,
            server_numa=numa,
            ready_text=cmd_pair.ready_text,
            ready_timeout_s=ready_s,
        )
        records = adapter.parse_logs(cmd_pair.server_log, cmd_pair.client_log, expected_threads=threads)
        write_records_jsonl(out_dir / "records.jsonl", records)
    manifest = write_manifest(
        out_dir,
        system=system,
        config=entry["config"],
        geometry=entry["geometry"],
        input_digests=collect_input_digests(out_dir),
        profile=profile,
        threads=threads,
        server_numactl=numa,
    )
    return {"manifest": manifest, "commands": cmd_pair}


def run_plan(
    plan: Sequence[Mapping[str, Any]],
    out_root: Path,
    *,
    inputs_dir: Path | None = None,
    vectors: np.ndarray | None = None,
    queries: np.ndarray | None = None,
    topk: int = 10,
    dry_run: bool = False,
    check_idle: bool = False,
    ready_timeout_s: float | None = None,
) -> list[dict[str, Any]]:
    """Prepare and run all plan entries sequentially; invariant: preserves entry order.

    With a ``palette prepare`` inputs_dir (or raw vectors/queries, PALETTE only), every run dir is first prepared from
    its own plan config (see prepare_plan).
    """
    if not plan:
        raise ValueError("plan must not be empty")
    if (vectors is None) != (queries is None) or (inputs_dir is not None and vectors is not None):
        raise ValueError("pass either inputs_dir or vectors and queries together")
    if inputs_dir is not None:
        vectors, queries, *_ = load_inputs(inputs_dir)
    run_dirs = [Path(out_root) / f"{i:03d}_{e['system']}_t{e.get('threads', 1)}" for i, e in enumerate(plan)]
    if vectors is not None:
        prepare_plan(plan, run_dirs, vectors, queries, topk=topk, inputs_dir=inputs_dir)
    return [
        execute_entry(e, d, dry_run=dry_run, check_idle=check_idle, ready_timeout_s=ready_timeout_s)
        for e, d in zip(plan, run_dirs)
    ]


def verify_run(run_dir: Path, *, system: str | None = None, expected_threads: int | None = None) -> dict[str, Any]:
    """Verify a benchmark run directory's records; invariant: raises ValueError on schema, thread count, or PALETTE reference mismatch.

    PALETTE / PALETTE2 systems are always checked bit-exactly against the expectations and costs recorded in
    job.json / job2.json, which must be present.
    """
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    if system is None:
        if manifest is None:
            raise ValueError(f"system not specified and {manifest_path} not found")
        system = str(manifest["system"])
    if expected_threads is None and manifest is not None and "threads" in manifest:
        expected_threads = int(manifest["threads"])
    adapter = get_adapter(system)
    missing = _missing_job_files(run_dir, adapter.meta_files)
    if missing:
        raise ValueError(f"cannot verify {system} records in {run_dir}: missing {', '.join(missing)}")
    records_path = run_dir / "records.jsonl"
    if records_path.exists():
        records = read_records_jsonl(records_path)
    else:
        records = adapter.parse_logs(run_dir / adapter.server_log, run_dir / CLIENT_LOG, expected_threads=expected_threads)
        write_records_jsonl(records_path, records)
    validate_records(records, adapter.not_applicable)
    extra = adapter.verify_extra(run_dir, records, expected_threads)
    return {"system": system, "records": len(records), "valid_schema": True, **extra}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for 'plan', 'run', and 'verify' subcommands; invariant: returns 0 on success."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--system", action="append", choices=sorted(ADAPTERS), required=True)
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.add_argument("--documents", type=int, default=100_000)
    p_plan.add_argument("--dimension", type=int, default=768)
    p_plan.add_argument("--bytes-per-doc", type=int, action="append", default=[])
    p_plan.add_argument("--alpha", type=float, action="append", default=[],
                        help=f"candidate factor α, P = round(αK / sqrt(ρN)) (repeatable; default {DEFAULT_ALPHA:g})")
    p_plan.add_argument("--budget-bytes", type=int, action="append", default=[])
    p_plan.add_argument("--opq-dim", type=int, default=None)
    p_plan.add_argument("--rho", type=float, default=DEFAULT_RHO, help="capacity expansion ρ (H = ceil(ρN / K))")
    p_plan.add_argument("--threads", type=int, action="append", default=[])
    p_plan.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "int8"))
    p_plan.add_argument("--coloring", default="localsearch", choices=("off", "equitable", "localsearch"))
    p_plan.add_argument("--profile", default="loopback")
    p_plan.add_argument(
        "--bundle-rows",
        type=int,
        default=None,
        help="pal-inspire row bundle factor (default: compute-optimal 1; 0 = wire-optimal ChooseBundleFactor; N >= 2 bundles N rows)",
    )
    p_plan.add_argument("--tiptoe-clusters", type=int, default=None, help="Tiptoe/Amora K (default: Tiptoe about sqrt(N), Amora sqrt(N/D))")
    p_plan.add_argument("--tiptoe-hint-mb", type=int, default=None, help="Tiptoe -hint-mb (default: 500)")
    p_plan.add_argument("--amora-bv", type=int, default=None, help="Amora clusters per round Bv (default: 2)")
    p_plan.add_argument("--amora-bn", type=int, default=None, help="Amora subgroups per round Bn (default: 2)")
    p_plan.add_argument("--amora-iterations", "--amora-t", type=int, default=None, help="Amora rounds T (default: 5)")
    p_plan.add_argument("--harness-dimension", type=int, default=None,
                        help="tiptoe/pacmann projected dimension (default: min(192, D[, N]); pacmann rounds down to 8)")
    p_plan.add_argument("--artifact-dir", type=Path, default=None,
                        help="fitted tiptoe/pacmann/amora dir to export as is instead of fitting")

    p_run = sub.add_parser("run")
    p_run.add_argument("--plan", type=Path, required=True)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--system", choices=sorted(ADAPTERS), default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--check-idle", action="store_true")
    p_run.add_argument("--ready-timeout", type=float, default=None,
                       help=f"server setup deadline in seconds (default: profile ready_timeout_s, else {DEFAULT_READY_TIMEOUT_S:g})")
    p_run.add_argument("--inputs", type=Path, default=None, help="`palette prepare` folder (all systems)")
    p_run.add_argument("--vectors", type=Path, default=None, help="(documents, dimension) corpus .npy (PALETTE only)")
    p_run.add_argument("--queries", type=Path, default=None, help="(Q, dimension) query .npy (PALETTE only)")
    p_run.add_argument("--topk", type=int, default=10)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--run-dir", type=Path, required=True)
    p_ver.add_argument("--system", choices=sorted(ADAPTERS), default=None)

    args = parser.parse_args(argv)
    if args.subcommand == "plan":
        plan = generate_plan(
            args.system,
            budgets_bytes=tuple(args.budget_bytes or [4 * 1024 * 1024]),
            bytes_per_doc_list=tuple(args.bytes_per_doc) if args.bytes_per_doc else None,
            alphas=tuple(args.alpha or [DEFAULT_ALPHA]),
            threads_list=tuple(args.threads or [1]),
            documents=args.documents,
            dimension=args.dimension,
            rho=args.rho,
            dtype=args.dtype,
            opq_dim=args.opq_dim,
            coloring=args.coloring,
            profile=args.profile,
            bundle_rows=args.bundle_rows,
            harness_config={
                k: v
                for k, v in (
                    ("n_clusters", args.tiptoe_clusters),
                    ("hint_mb", args.tiptoe_hint_mb),
                    ("bv", args.amora_bv),
                    ("bn", args.amora_bn),
                    ("iterations", args.amora_iterations),
                    ("dimension", args.harness_dimension),
                    ("artifact_dir", None if args.artifact_dir is None else str(args.artifact_dir.resolve())),
                )
                if v is not None
            },
        )
        write_plan(args.out, plan)
    elif args.subcommand == "run":
        entries = load_plan(args.plan)
        if args.system is not None:
            entries = [e for e in entries if e["system"] == args.system]
        run_plan(
            entries,
            args.out,
            inputs_dir=args.inputs,
            vectors=None if args.vectors is None else np.load(args.vectors),
            queries=None if args.queries is None else np.load(args.queries),
            topk=args.topk,
            dry_run=args.dry_run,
            check_idle=args.check_idle,
            ready_timeout_s=args.ready_timeout,
        )
    elif args.subcommand == "verify":
        print(json.dumps(verify_run(args.run_dir, system=args.system), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
