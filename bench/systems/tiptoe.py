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

"""Upstream Tiptoe adapter: TIPTOE export of a (cached faithful) fit, tiptoe-harness TCP commands, and log parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from bench.records import Record, validate_records
from bench.systems import fitted
from bench.systems.base import (
    CommandPair,
    SystemAdapter,
    harness_commands,
    harness_network_ms,
    harness_query_pairs,
    ms,
    online_cpu,
    setup_server_cpu_count,
    split_cpus,
)
from palette.storage import sha256_file

MAGIC = b"TIPTOE\x00\x00"
LAYOUT_FILE = "tiptoe_layout.npz"  # Cluster offsets + members, mapping cluster-local result rows to corpus ids.
DEFAULT_HINT_MB = 500  # upstream text-search default

NOT_APPLICABLE: frozenset[str] = frozenset({
    "refreshed_window_queries",
    "refreshed_down_bytes",
    "refreshed_client_s",
})


def export_tiptoe(root: Path, out: Path, *, warmups: int = 1, repeats: int = 1) -> dict[str, Any]:
    """Write fitted dir root as ``out/tiptoe.bin``, the TIPTOE ``tiptoe-harness -input`` file.

    Layout (little-endian): ``b"TIPTOE\\x00\\x00"``, then:
    - u64 ``[d, K, Q, raw_dim]``, f64 divisor;
    - u64 ``offsets[K+1]``, u64 ``targets[Q]``;
    - i8 ``queries[Q*d]``;
    - f32 ``raw[Q*raw_dim]``, f32 ``centroids[K*raw_dim]``, f32 ``components[raw_dim*d]``;
    - i8 cluster-contiguous ``docs``.

    Queries follow ``fitted.query_order``. Routing is checked against ``results/tiptoe_top100.npy`` when present.
    """
    folder = Path(root) / "tiptoe"
    codes = np.load(folder / "documents.npy", mmap_mode="r")
    queries, offsets = np.load(folder / "queries.npy"), np.load(folder / "offsets.npy")
    members, centroids = np.load(folder / "members.npy"), np.load(folder / "centroids.npy")
    components, raw = np.load(folder / "components.npy"), fitted.raw_queries(root)
    divisor = float(fitted.read_config(root).get("tiptoe", {}).get("divisor", 1.0))
    if len(raw) != len(queries) or components.shape != (raw.shape[1], codes.shape[1]):
        raise ValueError("raw queries / PCA components do not match the fitted Tiptoe arrays")
    if np.any(np.diff(offsets) <= 0) or offsets[-1] != len(members):
        raise ValueError("invalid/nonconsecutive cluster layout")
    if not np.array_equal(queries, queries.astype(np.int8)):
        raise ValueError("non-integer query coefficients")
    targets = np.argmax(np.round(raw * 32) @ centroids.T, axis=1)  # Upstream routing: IP on round(32*q).
    rankings_path = Path(root) / "results" / "tiptoe_top100.npy"
    if rankings_path.is_file():
        for target, rank in zip(targets, np.load(rankings_path, mmap_mode="r"), strict=False):
            if not np.isin(rank[rank >= 0], members[offsets[target] : offsets[target + 1]]).all():
                raise ValueError("CPU routing disagrees with the saved accuracy run")
    order = fitted.query_order(len(queries), warmups, repeats)
    output = Path(out) / "tiptoe.bin"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        f.write(MAGIC)
        np.asarray([codes.shape[1], len(offsets) - 1, len(order), raw.shape[1]], dtype="<u8").tofile(f)
        np.asarray([divisor], dtype="<f8").tofile(f)
        np.asarray(offsets, dtype="<u8").tofile(f)
        np.asarray(targets[order], dtype="<u8").tofile(f)
        queries[order].astype(np.int8).tofile(f)
        for array in (raw[order], centroids, components):
            np.ascontiguousarray(array, dtype="<f4").tofile(f)
        for start in range(0, len(members), 65_536):
            block = np.asarray(codes[members[start : start + 65_536]])
            if not np.array_equal(block, block.astype(np.int8)) or np.any((block < -16) | (block > 15)):
                raise ValueError("invalid 5-bit document coefficients")
            block.astype(np.int8).tofile(f)
    np.savez(Path(out) / LAYOUT_FILE, offsets=offsets, members=members)
    return {
        "format": "TIPTOE",
        "artifact_file": output.name,
        "artifact_sha256": sha256_file(output),
        "clusters": len(offsets) - 1,
        "assignments": len(members),
        "documents": len(codes),
        "dimensions": int(codes.shape[1]),
        "raw_dimensions": int(raw.shape[1]),
        "queries": len(queries),
        "warmups": int(warmups),
        "repeats": int(repeats),
        "divisor": divisor,
    }


class TiptoeAdapter(SystemAdapter):
    """Adapter for the two-round Tiptoe (SimplePIR + LWE) baseline over TCP sockets."""

    name: str = "tiptoe"
    not_applicable: frozenset[str] = NOT_APPLICABLE

    def prepare(self, inputs: dict[str, Any], out: Path) -> dict[str, Any]:
        """Export ``tiptoe.bin`` and write ``tiptoe_meta.json`` under out.

        The source is ``inputs["artifact_dir"]`` when given, else the cached faithful fit of ``inputs["inputs_dir"]``
        with ``n_clusters`` and optional ``dimension`` (see ``fitted.prepare``).
        """
        return fitted.prepare(
            self.name,
            inputs,
            out,
            export_tiptoe,
            fit_params={"clusters": inputs.get("n_clusters"), "dimension": inputs.get("dimension")},
            hint_mb=int(inputs.get("hint_mb", DEFAULT_HINT_MB)),
        )

    def server_cpu_count(self, threads: int) -> int:
        """Preparation CPUs (the online CPU among them): ``threads``, or SETUP_CPUS when single-threaded."""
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
    ) -> CommandPair:
        """Build ``tiptoe-harness`` server/client commands over ``tiptoe.bin``.

        Online queries run single-threaded on ``online_cpu`` (ONLINE_CPU when in the server cpuset), and offline
        preparation (preprocessing, token server) runs on every server CPU, or the first prep_threads of them; the two
        phases never overlap. Invariant: warmups/repeats must match what prepare() exported.
        """
        meta = fitted.load_meta(self.name, out, warmups, repeats)
        srv, _, cli_cpu = split_cpus(cpus)
        if threads < 1 or (srv and len(srv) < threads):
            raise ValueError(f"tiptoe threads={threads} needs {threads} server CPUs, got {srv}")
        prep_n = len(srv) if prep_threads is None else min(prep_threads, len(srv))
        prep = ["-prep-cpus", ",".join(map(str, srv[:prep_n]))] if prep_n > 1 else []
        common = ["-input", str(Path(out) / "tiptoe.bin"), "-warmups", str(warmups), "-hint-mb", str(meta["hint_mb"])]
        return harness_commands(
            self.name,
            out,
            bind_addr=bind_addr,
            server_flags=[*common, "-online-cpu", str(online_cpu(srv)), "-prep-threads", str(max(1, prep_n)), *prep],
            client_flags=[*common, "-online-cpu", str(cli_cpu)],
            binary_dir=binary_dir,
        )

    def parse_logs(self, server: Path, client: Path, *, expected_threads: int | None = None) -> list[Record]:
        """Merge tiptoe-harness server/client JSONL into Records; invariant: validates Records against NOT_APPLICABLE.

        - Online round: client_query = route + project + query encryption + request encode.
        - server = request decode + GetEmbeddingsAnswer + response encode.
        - network = client send→receive − server residence.
        - client_post = response decode + reconstruct + score sort.
        - Per-query offline: the token (hint) round.
        - One-time: preprocessing + hint. Client state: hint + centroids + PCA components.
        - top_ids: the harness's cluster-local top rows, mapped to corpus ids through ``tiptoe_layout.npz`` next to
          the client log.

        expected_threads is ignored: online queries run on one pinned CPU.
        """
        s_setup, c_setup, pairs = harness_query_pairs(server, client, self.name)
        layout = np.load(Path(client).with_name(LAYOUT_FILE))
        offsets, members = layout["offsets"], layout["members"]
        warmups, total = int(c_setup["warmups"]), int(c_setup["queries"])
        one_time_server_s = float(s_setup["server_preprocess_seconds"]) + float(s_setup["hint_server_setup_seconds"])
        one_time_client_s = float(c_setup["client_setup_seconds"])
        routing_bytes = 4 * int(c_setup["raw_dimensions"]) * (int(c_setup["clusters"]) + int(c_setup["dimensions"]))
        client_state = int(c_setup["client_hint_bytes"]) + routing_bytes
        records = [
            Record(
                system=self.name,
                query_index=fitted.harness_query_index(int(c["query_index"]), warmups, total - warmups),
                is_warmup=bool(c["warmup"]),
                setup_ms=1000.0 * (one_time_server_s + one_time_client_s),
                client_query_ms=ms(
                    c, "client_route_seconds", "client_project_seconds", "client_query_seconds", "request_encode_seconds"
                ),
                server_ms=ms(s, "request_decode_seconds", "server_seconds", "response_encode_seconds"),
                network_ms=harness_network_ms(c, s),
                client_post_ms=ms(c, "response_decode_seconds", "client_reconstruct_seconds", "client_sort_seconds"),
                online_e2e_ms=ms(c, "client_e2e_seconds"),
                up_bytes=int(c["upload_bytes"]),
                down_bytes=int(c["download_bytes"]),
                online_rounds=1,
                offline_rounds=1,
                one_time_up_bytes=0,
                one_time_down_bytes=client_state,
                one_time_client_s=one_time_client_s,
                one_time_server_s=one_time_server_s,
                offline_per_query_ms=ms(c, "token_seconds"),
                offline_per_query_up_bytes=int(c["token_upload_bytes"]),
                offline_per_query_down_bytes=int(c["token_download_bytes"]),
                client_state_bytes=client_state,
                server_storage_bytes=int(s_setup["database_memory_bytes"]),
                route=(int(c["cluster"]),),
                top_ids=tuple(int(members[offsets[int(c["cluster"])] + int(row)]) for row in c["top100"]),
                top_scores=tuple(float(x) for x in c["top100_scores"]),
            )
            for c, s in pairs
        ]
        validate_records(records, self.not_applicable)
        return records
