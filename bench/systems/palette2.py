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

"""``pal2-inspire``: Palette^2 over two unmodified ``pal-inspire-server`` processes and one 2-RTT client.

Hop 1 and Hop 2 are ordinary PALETTE workloads served by two ``pal-inspire-server`` processes on adjacent ports
(``bind_addr`` and ``bind_addr + 1``); ``pal2-inspire-client`` runs ``RTT 1 -> bridge -> RTT 2`` per query.
RTT 1 and RTT 2 never overlap, so both servers share the single-server CPU placement of ``pal-inspire``: at
``threads = 1`` each serves on ``ONLINE_CPU`` under ``numactl --preferred`` (its node), at ``threads = T`` each
serves on the same ``T`` pinned ``PIR_THREAD_CPUS``. Each server gets ``PIR_ROW_U16 = (W_h + 1) // 2`` so the
unmodified ``ResolveRowU16`` knows the exact row width without a 1-hop ``client.pal``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.jobs import (
    PAL2_JOB_FILES,
    PAL2_META_FILE,
    PAL2_WORKLOADS,
    export_palette2_job,
    load_palette2_job,
    verify_palette2_records,
)
from bench.records import Record, validate_records
from bench.systems.base import (
    DEFAULT_BIN_DIR,
    PAL_NOT_APPLICABLE,
    SystemAdapter,
    check_bundle_rows,
    check_online_threads,
    pal_pinning_env,
    pal_record,
    read_jsonl,
    setup_record,
    setup_server_cpu_count,
)

SYSTEM = "pal2-inspire"
HOP_SERVER_LOGS = ("hop1_server.jsonl", "hop2_server.jsonl")
CLIENT_LOG = "client.jsonl"


@dataclass(frozen=True)
class ServerCommand:
    """One server argv with its JSONL log and environment."""

    argv: tuple[str, ...]
    log: Path
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CommandGroup:
    """Several TCP servers started in order (each waited ``ready``) and one client connecting to all of them."""

    servers: tuple[ServerCommand, ...]
    client_argv: tuple[str, ...]
    client_log: Path
    ready_text: str = '"type":"ready"'
    client_env: dict[str, str] = field(default_factory=dict)


def hop_addrs(bind_addr: str) -> tuple[str, str]:
    """Return the Hop-1 / Hop-2 listen addresses ``host:port`` and ``host:port + 1``."""
    host, port = bind_addr.rsplit(":", 1)
    return f"{host}:{int(port)}", f"{host}:{int(port) + 1}"


class Pal2SystemAdapter(SystemAdapter):
    """``pal2-inspire`` job preparation, 2-server TCP commands, and JSONL log parsing.

    Invariant: records have ``online_rounds = 2`` and sum both hops' bytes, server time, and server storage; the
    per-hop wire bytes and row widths in the logs must agree across client and servers.
    """

    name = SYSTEM
    not_applicable: frozenset[str] = PAL_NOT_APPLICABLE
    job_files = PAL2_JOB_FILES
    meta_files = (PAL2_META_FILE,)
    server_log = HOP_SERVER_LOGS[0]
    accepts_bundle_rows = True

    def prepare(self, inputs: dict[str, Any], out: Path) -> dict[str, Any]:
        """Export ``inputs['index']`` (a ``Palette2Index`` or its saved directory) for ``inputs['queries']``.

        Invariant: writes ``client2.pal``, ``hop{1,2}/workload.bin``, and ``job2.json`` with SHA-256 digests.
        """
        from palette2 import Palette2Index

        index = inputs["index"]
        if isinstance(index, (str, Path)):
            index = Palette2Index.load(index, mmap=False)
        bundle_rows = inputs.get("bundle_rows")
        return export_palette2_job(
            index,
            inputs["queries"],
            Path(out),
            topk=int(inputs.get("topk", 10)),
            bundle_rows=1 if bundle_rows is None else int(bundle_rows),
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
        prep_threads: int = 32,
        bundle_rows: int | None = None,
    ) -> CommandGroup:
        """Build both ``pal-inspire-server`` commands and the ``pal2-inspire-client`` command.

        Invariant: each server's env carries ``PIR_ROW_U16 = job2.json hop.pir_row_u16`` plus the ``pal-inspire``
        pinning (``PIR_ONLINE_CPU`` + ``PIR_PREPROCESS_THREADS`` at ``threads = 1``, else ``PIR_THREAD_CPUS``).
        """
        check_bundle_rows(bundle_rows)
        pin, client_env = pal_pinning_env(threads, cpus, prep_threads=prep_threads)
        out_dir = Path(out)
        meta = load_palette2_job(out_dir)
        bin_dir = DEFAULT_BIN_DIR if binary_dir is None else Path(binary_dir)
        bundle_flags = ("--bundle-rows", str(bundle_rows)) if bundle_rows is not None else ()
        addrs = hop_addrs(bind_addr)
        servers = tuple(
            ServerCommand(
                argv=(
                    str(bin_dir / "pal-inspire-server"), "--workload", str(out_dir / rel), "--listen", addr,
                    "--log", str(out_dir / log), *bundle_flags,
                ),
                log=out_dir / log,
                env={**pin, "PIR_ROW_U16": str(int(meta[f"hop{h}"]["pir_row_u16"]))},
            )
            for h, rel, addr, log in zip((1, 2), PAL2_WORKLOADS, addrs, HOP_SERVER_LOGS, strict=True)
        )
        client_argv = (
            str(bin_dir / "pal2-inspire-client"),
            "--client", str(out_dir / PAL2_JOB_FILES[0]),
            "--hop1-workload", str(out_dir / PAL2_WORKLOADS[0]), "--hop1-connect", addrs[0],
            "--hop2-workload", str(out_dir / PAL2_WORKLOADS[1]), "--hop2-connect", addrs[1],
            "--log", str(out_dir / CLIENT_LOG),
            "--warmups", str(int(warmups)), "--repeats", str(int(repeats)),
            *bundle_flags,
        )  # fmt: skip
        return CommandGroup(
            servers=servers,
            client_argv=client_argv,
            client_log=out_dir / CLIENT_LOG,
            client_env=client_env,
        )

    def verify_extra(self, run_dir: Path, records: Sequence[Record], expected_threads: int | None) -> dict[str, Any]:
        """Check both hop servers' online_threads (when logged) and verify records bit-exactly against job2.json."""
        logs = [Path(run_dir) / name for name in HOP_SERVER_LOGS]
        for h, log in enumerate(logs if logs[0].is_file() else [], start=1):
            check_online_threads(f"{SYSTEM} hop{h}", setup_record(read_jsonl(log), str(log)), expected_threads)
        return verify_palette2_records(run_dir, records)

    def parse_logs(self, server: Path, client: Path, *, expected_threads: int | None = None) -> list[Record]:
        """Merge both hop server logs and the client log into Records.

        ``server`` is the run's ``hop1_server.jsonl``; the Hop-2 log is its sibling ``hop2_server.jsonl`` and
        ``job2.json`` sits next to the client log. Invariant: per hop, the client's request/response bytes equal
        the server's, the client and server row width equal ``job2.json``'s ``pir_row_u16``, and server queries
        match client queries by ``repeat_index``.
        """
        run_dir = Path(client).parent
        meta = load_palette2_job(run_dir)
        s_logs = [Path(server), Path(server).with_name(HOP_SERVER_LOGS[1])]
        s_rows = [read_jsonl(p) for p in s_logs]
        c_rows = read_jsonl(Path(client))
        s_setups = [setup_record(rows, str(p)) for rows, p in zip(s_rows, s_logs, strict=True)]
        c_setup = setup_record(c_rows, str(client))
        for h, s_setup in enumerate(s_setups, start=1):
            check_online_threads(f"{SYSTEM} hop{h}", s_setup, expected_threads)
        c_queries = [r for r in c_rows if r.get("type") == "query"]
        s_queries = [{int(r["repeat_index"]): r for r in rows if r.get("type") == "query"} for rows in s_rows]
        if not c_queries or any(len(sq) != len(c_queries) for sq in s_queries):
            raise ValueError(f"query count mismatch: client={len(c_queries)}, servers={[len(sq) for sq in s_queries]}")
        for h, s_setup in enumerate(s_setups, start=1):
            want = int(meta[f"hop{h}"]["pir_row_u16"])
            if int(c_setup[f"hop{h}"]["row_u16"]) != want:
                raise ValueError(f"hop{h}: client row_u16 {c_setup[f'hop{h}']['row_u16']} != PIR_ROW_U16 {want}")
            if int(s_setup["d_row"]) != int(c_setup[f"hop{h}"]["d_row"]):
                raise ValueError(f"hop{h}: server d_row {s_setup['d_row']} != client d_row {c_setup[f'hop{h}']['d_row']}")
        setup_ms = sum(float(s["offline_ms"]) for s in s_setups) + float(c_setup["client_setup_ms"])
        storage = sum(int(s["server_storage_bytes"]) for s in s_setups)
        state = int(c_setup["client_state_bytes"])  # measured: stored bytes of the client2.pal state arrays held
        records: list[Record] = []
        for c_rec in c_queries:
            trial = int(c_rec["repeat_index"])
            hop_srv = [sq[trial] for sq in s_queries]
            if int(c_rec["online_rounds"]) != 2:
                raise ValueError(f"{SYSTEM} query {c_rec['query_index']}: online_rounds != 2")
            for h, s_rec in enumerate(hop_srv, start=1):
                for side in ("upload", "download"):
                    if int(c_rec[f"hop{h}_{side}_bytes"]) != int(s_rec[f"{side}_bytes"]):
                        raise ValueError(f"trial {trial}: hop{h} client/server {side} bytes differ")
            server_ms = [float(s["server_ms"]) for s in hop_srv]
            network_ms = sum(
                max(0.0, float(c_rec[f"hop{h}_send_to_receive_ms"]) - s_ms) for h, s_ms in enumerate(server_ms, start=1)
            )
            client_query_ms = float(c_rec["client_lut_ms"]) + float(c_rec["client_route_ms"]) + sum(
                float(c_rec[f"hop{h}_client_query_ms"]) for h in (1, 2)
            )
            client_post_ms = (
                sum(float(c_rec[f"hop{h}_decode_ms"]) + float(c_rec[f"hop{h}_adc_ms"]) for h in (1, 2))
                + float(c_rec["bridge_ms"])
                + float(c_rec["topk_ms"])
            )
            up = sum(int(c_rec[f"hop{h}_upload_bytes"]) for h in (1, 2))
            down = sum(int(c_rec[f"hop{h}_download_bytes"]) for h in (1, 2))
            if (up, down) != (int(c_rec["upload_bytes"]), int(c_rec["download_bytes"])):
                raise ValueError(f"trial {trial}: client total bytes differ from the per-hop sums")
            records.append(pal_record(
                SYSTEM, c_rec, online_rounds=2, setup_ms=setup_ms, client_query_ms=client_query_ms,
                server_ms=sum(server_ms), network_ms=network_ms, client_post_ms=client_post_ms, up_bytes=up,
                down_bytes=down, client_state_bytes=state, server_storage_bytes=storage,
            ))  # fmt: skip
        validate_records(records, self.not_applicable)
        return records
