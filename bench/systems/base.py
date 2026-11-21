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

"""Base protocol and shared helpers for PIR system adapters."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from bench.hosts import parse_cpuset
from bench.jobs import PAL_JOB_FILES, PAL_META_FILE, build_job, verify_records
from bench.records import Record, validate_records

DEFAULT_BIN_DIR = Path(__file__).resolve().parents[2] / "native" / "bin"
# Single-threaded (T=1) servers run offline setup on SETUP_CPUS CPUs and serve online on ONLINE_CPU (bench/hosts.json).
SETUP_CPUS, ONLINE_CPU = 32, 8

PAL_NOT_APPLICABLE: frozenset[str] = frozenset({
    "one_time_up_bytes",
    "one_time_down_bytes",
    "one_time_client_s",
    "one_time_server_s",
    "offline_per_query_ms",
    "offline_per_query_up_bytes",
    "offline_per_query_down_bytes",
    "refreshed_window_queries",
    "refreshed_down_bytes",
    "refreshed_client_s",
})


@dataclass(frozen=True)
class CommandPair:
    """Server and client argv and environment pairs for a TCP benchmark run."""

    server_argv: tuple[str, ...]
    client_argv: tuple[str, ...]
    server_log: Path
    client_log: Path
    ready_text: str = "listening"
    server_env: dict[str, str] = field(default_factory=dict)
    client_env: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class SystemAdapter(Protocol):
    """Protocol implemented by every benchmarked PIR vector search system.

    Declarative run/verify hooks (defaults fit the Go harness systems, which check their own inputs): ``job_files``
    must exist in a run dir before launch, ``meta_files`` before verification, ``server_log`` is the (first) server
    JSONL log, and ``accepts_bundle_rows`` adapters take the plan's ``bundle_rows`` in ``commands``.
    """

    name: str
    not_applicable: frozenset[str]
    job_files: tuple[str, ...] = ()
    meta_files: tuple[str, ...] = ()
    server_log: str = "server.jsonl"
    accepts_bundle_rows: bool = False

    def prepare(self, inputs: dict[str, Any], out: Path) -> dict[str, Any]:
        """Materialize system-specific server/client inputs under out; invariant: returns metadata dict with digests."""

    def server_cpu_count(self, threads: int) -> int:
        """Return how many server CPUs a run with ``threads`` needs; invariant: commands() accepts a cpuset this size."""

    def commands(
        self,
        out: Path,
        *,
        threads: int = 1,
        cpus: dict[str, str] | None = None,
        bind_addr: str = "127.0.0.1:50091",
        warmups: int = 1,
        repeats: int = 1,
        binary_dir: Path | None = None,
    ) -> CommandPair:
        """Build TCP server and client argv; invariant: transport is always TCP over bind_addr."""

    def parse_logs(self, server: Path, client: Path, *, expected_threads: int | None = None) -> list[Record]:
        """Parse server and client JSONL logs into canonical Records; invariant: validates against not_applicable.

        Adapters whose server reports ``online_threads`` reject a mismatch with expected_threads; others ignore it.
        """

    def verify_extra(self, run_dir: Path, records: Sequence[Record], expected_threads: int | None) -> dict[str, Any]:
        """Extra verify_run checks beyond the Record schema; invariant: returns the fields merged into its result."""
        return {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON objects from a JSONL log file; invariant: ignores non-JSON preamble lines."""
    rows: list[dict[str, Any]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("{") and line.endswith("}"):
            rows.append(json.loads(line))
    return rows


def record_kind(rec: dict[str, Any]) -> str | None:
    """Return a log record's kind: PALETTE binaries tag records with ``type``, the Go harnesses with ``kind``."""
    return rec.get("type", rec.get("kind"))


def setup_record(rows: list[dict[str, Any]], what: str) -> dict[str, Any]:
    """Return the first setup record in rows; invariant: raises ValueError naming what if absent."""
    rec = next((r for r in rows if record_kind(r) == "setup"), None)
    if rec is None:
        raise ValueError(f"missing setup record in {what}")
    return rec


def load_log_pair(
    server: Path, client: Path, system: str
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and validate matching setup and query JSONL records from server and client logs."""
    s_rows = read_jsonl(Path(server))
    c_rows = read_jsonl(Path(client))
    s_setup = setup_record(s_rows, f"{system} server log")
    c_setup = setup_record(c_rows, f"{system} client log")
    s_queries = [r for r in s_rows if record_kind(r) == "query"]
    c_queries = [r for r in c_rows if record_kind(r) == "query"]
    if len(s_queries) != len(c_queries) or not c_queries:
        raise ValueError(f"query count mismatch: server={len(s_queries)}, client={len(c_queries)}")
    return s_setup, c_setup, s_queries, c_queries


def harness_commands(
    name: str,
    out: Path,
    *,
    bind_addr: str,
    server_flags: list[str],
    client_flags: list[str],
    binary_dir: Path | None = None,
) -> CommandPair:
    """Build ``{name}-harness -mode server -listen`` / ``-mode client -connect`` commands logging to out.

    Invariant: both sides write their JSONL via ``-out`` and the server's ready record is ``"type":"ready"``.
    """
    out_dir = Path(out)
    binary = str((DEFAULT_BIN_DIR if binary_dir is None else Path(binary_dir)) / f"{name}-harness")
    server_log, client_log = out_dir / "server.jsonl", out_dir / "client.jsonl"
    return CommandPair(
        server_argv=(binary, "-mode", "server", "-listen", bind_addr, "-out", str(server_log), *server_flags),
        client_argv=(binary, "-mode", "client", "-connect", bind_addr, "-out", str(client_log), *client_flags),
        server_log=server_log,
        client_log=client_log,
        ready_text='"type":"ready"',
    )


def split_cpus(cpus: dict[str, str] | None) -> tuple[tuple[int, ...], int, int]:
    """Return ``(server CPUs, first server CPU, first client CPU)`` from resolved cpusets; invariant: -1 = inherit affinity."""
    srv = parse_cpuset(cpus["server"]) if cpus and cpus.get("server") else ()
    cli = parse_cpuset(cpus["client"])[0] if cpus and cpus.get("client") else -1
    return srv, srv[0] if srv else -1, cli


def online_cpu(srv: tuple[int, ...]) -> int:
    """The pinned online CPU among server CPUs srv: ONLINE_CPU when present, else the first; -1 = inherit affinity."""
    return ONLINE_CPU if ONLINE_CPU in srv else (srv[0] if srv else -1)


def setup_server_cpu_count(threads: int) -> int:
    """One pinned server CPU per online thread, or SETUP_CPUS for offline setup when single-threaded."""
    return SETUP_CPUS if int(threads) == 1 else int(threads)


def check_bundle_rows(bundle_rows: int | None) -> None:
    """Raise ValueError unless bundle_rows is None or an integer >= 0 (0 = ChooseBundleFactor)."""
    if bundle_rows is not None and (not isinstance(bundle_rows, int) or isinstance(bundle_rows, bool) or bundle_rows < 0):
        raise ValueError(f"bundle_rows must be an integer >= 0, got {bundle_rows!r}")


def pal_pinning_env(
    threads: int, cpus: dict[str, str] | None, *, prep_threads: int | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(server_env, client_env)`` pinning a ``pal-*`` server and its client.

    Invariant: at ``threads = 1`` the server serves on ``online_cpu`` with ``PIR_PREPROCESS_THREADS = prep_threads``
    (defaulting to ``max(SETUP_CPUS, len(server_cpus))``), else on ``PIR_THREAD_CPUS`` = the first ``threads`` server
    CPUs; the client gets ``PIR_ONLINE_CPU`` = its first CPU (none when unpinned). Raises ValueError if threads < 1 or
    the server cpuset has fewer than threads CPUs.
    """
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    srv_all, _, cli_cpu = split_cpus(cpus)
    if srv_all and len(srv_all) < threads:
        raise ValueError(f"server cpuset {cpus['server']!r} has {len(srv_all)} CPUs, fewer than threads={threads}")
    if threads == 1:
        eff_prep = max(SETUP_CPUS, len(srv_all)) if prep_threads is None else int(prep_threads)
        server_env = {"PIR_ONLINE_CPU": str(max(0, online_cpu(srv_all))), "PIR_PREPROCESS_THREADS": str(eff_prep)}
    else:
        srv_cpus = srv_all[:threads] if srv_all else tuple(range(threads))
        server_env = {"PIR_THREAD_CPUS": ",".join(str(c) for c in srv_cpus)}
    return server_env, ({"PIR_ONLINE_CPU": str(cli_cpu)} if cli_cpu >= 0 else {})


def check_online_threads(label: str, server_setup: dict[str, Any], expected_threads: int | None) -> None:
    """Raise ValueError when a server setup record's online_threads differs from expected_threads (when given)."""
    if expected_threads is not None and int(server_setup["online_threads"]) != int(expected_threads):
        raise ValueError(
            f"{label} server reported online_threads={server_setup['online_threads']} != requested threads={expected_threads}"
        )


def pal_record(name: str, c_rec: dict[str, Any], *, online_rounds: int, **fields: Any) -> Record:
    """Build a ``pal-*`` client query Record (reference route / rows / top-k fields read from c_rec) with fields.

    Invariant: raises ValueError unless the native client's correct / route_correct / topk_correct checks passed.
    """
    if not (c_rec["correct"] and c_rec["route_correct"] and c_rec["topk_correct"]):
        raise ValueError(f"{name} correctness check failed on query {c_rec['query_index']}")
    return Record(
        system=name,
        query_index=int(c_rec["query_index"]),
        is_warmup=bool(c_rec["warmup"]),
        online_e2e_ms=1000.0 * float(c_rec["client_e2e_seconds"]),
        online_rounds=online_rounds,
        offline_rounds=0,
        route=tuple(int(x) for x in c_rec["route"]),
        routed_rows=tuple(int(x) for x in c_rec["routed_rows"]),
        top_ids=tuple(int(x) for x in c_rec["top_ids"]),
        top_scores=tuple(float(x) for x in c_rec["top_scores"]),
        **fields,
    )


def ms(rec: dict[str, Any], *second_keys: str) -> float:
    """Sum the named ``*_seconds`` fields of a harness record, in milliseconds."""
    return 1000.0 * sum(float(rec[k]) for k in second_keys)


def harness_network_ms(client_rec: dict[str, Any], server_rec: dict[str, Any]) -> float:
    """Client send→receive minus server residence (first request byte to last response byte), floored at 0."""
    return max(0.0, float(client_rec["client_send_to_receive_ms"]) - float(server_rec["server_residence_ms"]))


def harness_query_pairs(
    server: Path, client: Path, system: str
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Load harness logs as ``(server setup, client setup, [(client query, server query), ...])``, matched by query_index."""
    s_setup, c_setup, s_queries, c_queries = load_log_pair(server, client, system)
    by_index = {int(r["query_index"]): r for r in s_queries}
    return s_setup, c_setup, [(c, by_index[int(c["query_index"])]) for c in c_queries]


class PalSystemAdapter(SystemAdapter):
    """``pal-inspire`` PALETTE job preparation, TCP command construction, and JSONL log parser (single-round ReInsPIRe).

    Invariant: server storage is the server setup record's ``server_storage_bytes``; all records are validated
    against ``not_applicable``.
    """

    name: str = "pal-inspire"
    not_applicable: frozenset[str] = PAL_NOT_APPLICABLE
    job_files = PAL_JOB_FILES
    meta_files = (PAL_META_FILE,)
    accepts_bundle_rows = True

    def prepare(self, inputs: dict[str, Any], out: Path) -> dict[str, Any]:
        """Materialize PALETTE workload.bin and client.pal in out; invariant: writes job.json with SHA-256 digests,
        reference expectations, and the costs at ``inputs['bundle_rows']`` (None = the binaries' default, 1)."""
        bundle_rows = inputs.get("bundle_rows")
        check_bundle_rows(bundle_rows)
        return build_job(
            inputs["index"],
            inputs["queries"],
            Path(out),
            topk=int(inputs.get("topk", 10)),
            dtype=inputs.get("dtype"),
            bundle_rows=bundle_rows,
        )

    def server_cpu_count(self, threads: int) -> int:
        """One pinned server CPU per online thread, or SETUP_CPUS for offline setup when single-threaded."""
        return setup_server_cpu_count(threads)

    def commands(
        self,
        out: Path,
        *,
        threads: int = 1,
        cpus: dict[str, str] | None = None,
        bind_addr: str = "127.0.0.1:50091",
        warmups: int = 1,
        repeats: int = 1,
        binary_dir: Path | None = None,
        prep_threads: int | None = None,
        bundle_rows: int | None = None,
    ) -> CommandPair:
        """Build TCP ``{name}-server`` and ``{name}-client`` commands; invariant: transport is TCP over bind_addr and PIR_THREAD_CPUS has threads CPUs."""
        check_bundle_rows(bundle_rows)
        server_env, client_env = pal_pinning_env(threads, cpus, prep_threads=prep_threads)
        out_dir = Path(out)
        bin_dir = DEFAULT_BIN_DIR if binary_dir is None else Path(binary_dir)
        workload = str(out_dir / "workload.bin")
        client_file = str(out_dir / "client.pal")
        server_log = out_dir / "server.jsonl"
        client_log = out_dir / "client.jsonl"
        bundle_flags = ("--bundle-rows", str(bundle_rows)) if bundle_rows is not None else ()
        server_argv = (
            str(bin_dir / f"{self.name}-server"), "--workload", workload, "--listen", bind_addr, "--log", str(server_log),
            *bundle_flags,
        )  # fmt: skip
        client_argv = (
            str(bin_dir / f"{self.name}-client"), "--workload", workload, "--client", client_file, "--connect", bind_addr,
            "--warmups", str(int(warmups)), "--repeats", str(int(repeats)), "--log", str(client_log), *bundle_flags,
        )  # fmt: skip
        return CommandPair(
            server_argv=server_argv,
            client_argv=client_argv,
            server_log=server_log,
            client_log=client_log,
            ready_text='"type":"ready"',
            server_env=server_env,
            client_env=client_env,
        )

    def verify_extra(self, run_dir: Path, records: Sequence[Record], expected_threads: int | None) -> dict[str, Any]:
        """Check the server log's online_threads (when present) and verify records bit-exactly against job.json."""
        log = Path(run_dir) / self.server_log
        if log.is_file():
            check_online_threads(self.name, setup_record(read_jsonl(log), str(log)), expected_threads)
        return verify_records(run_dir, records)

    def parse_logs(self, server: Path, client: Path, *, expected_threads: int | None = None) -> list[Record]:
        """Parse and merge PALETTE server and client JSONL logs into Records.

        Invariant: every field is read from the logs with no defaults: client state is the client's measured
        ``client_state_bytes`` (the stored bytes of the client.pal state arrays it holds), server storage the
        server's ``server_storage_bytes``, and setup is server ``offline_ms`` + client ``client_setup_ms``. Raises
        KeyError on a missing field and ValueError on a failed native correctness check or thread-count mismatch.
        """
        s_setup, c_setup, s_queries, c_queries = load_log_pair(server, client, self.name)
        check_online_threads(self.name, s_setup, expected_threads)
        setup_ms = float(s_setup["offline_ms"]) + float(c_setup["client_setup_ms"])
        records = [
            pal_record(
                self.name, c_rec, online_rounds=1, setup_ms=setup_ms,
                client_query_ms=1000.0 * (float(c_rec["client_lut_seconds"]) + float(c_rec["client_route_seconds"]))
                + float(c_rec["client_query_ms"]),
                server_ms=float(s_rec["server_ms"]),
                network_ms=max(0.0, float(c_rec["client_send_to_receive_ms"]) - float(s_rec["server_ms"])),
                client_post_ms=float(c_rec["client_decode_ms"]) + 1000.0 * float(c_rec["client_adc_seconds"]),
                up_bytes=int(c_rec["upload_bytes"]), down_bytes=int(c_rec["download_bytes"]),
                client_state_bytes=int(c_setup["client_state_bytes"]),
                server_storage_bytes=int(s_setup["server_storage_bytes"]),
            )
            for s_rec, c_rec in zip(s_queries, c_queries, strict=True)
        ]
        validate_records(records, self.not_applicable)
        return records
