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

"""Upstream Pacmann adapter: harness-input export of a (cached faithful) fit, pacmann-harness TCP commands, and log parsing."""

from __future__ import annotations

import re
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
    read_jsonl,
    record_kind,
    split_cpus,
)
from palette.storage import sha256_file

DEGREE = 32  # Compiled into pacmann-harness with parallel=3; d is the -d flag (d % 8 == 0), hops H the -steps flag.
DEFAULT_STEPS = 20  # pacmann-harness -steps default (upstream max hops H); Pacmann tunes H per corpus size.
_STEPS_LABEL = re.compile(r"pacmann_h(\d+)")
CLIENT_MAGIC = b"PACMANN\x00"
INPUT_FILES = ("pacmann_docs.npy", "pacmann_queries.npy", "pacmann_graph.npy", "pacmann_client.bin")

NOT_APPLICABLE: frozenset[str] = frozenset({
    "offline_per_query_ms",
    "offline_per_query_up_bytes",
    "offline_per_query_down_bytes",
})


def steps_label(steps: int) -> str:
    """Name of a Pacmann run at max hops H, ``pacmann_h<H>``; invariant: inverse of ``parse_steps``."""
    return f"pacmann_h{int(steps)}"


def parse_steps(label: str) -> int | None:
    """Return H for a ``steps_label`` name, else None."""
    match = _STEPS_LABEL.fullmatch(label)
    return None if match is None or int(match[1]) < 1 else int(match[1])


def export_pacmann(root: Path, out: Path, *, warmups: int = 1, repeats: int = 1) -> dict[str, Any]:
    """Write fitted dir root as ``pacmann-harness`` inputs under out.

    - ``pacmann_docs.npy``: a symlink to the resolved ``pacmann/documents_go.npy`` (float64 (N, d), d % 8 == 0;
      about 100 GB at SIFT100M, so it is never copied).
    - ``pacmann_queries.npy``: float64, queries in ``fitted.query_order``.
    - ``pacmann_graph.npy``: a symlink to the resolved ``pacmann_graph.npy`` (int32 (N, 32)).
    - ``pacmann_client.bin``: PACMANN = ``b"PACMANN\\x00"``, u64 ``[queries, raw_dim, d]``, then f32 raw queries,
      mean and components.
    """
    root, out = Path(root), Path(out)
    folder = root / "pacmann"
    docs = np.load(folder / "documents_go.npy", mmap_mode="r")
    queries = np.load(folder / "queries_go.npy")
    graph = np.load(root / "pacmann_graph.npy", mmap_mode="r")
    mean, components, raw = np.load(folder / "mean.npy"), np.load(folder / "components.npy"), fitted.raw_queries(root)
    d = docs.shape[1]
    if docs.dtype != np.float64 or d % 8 or graph.shape != (len(docs), DEGREE):
        raise ValueError(f"Pacmann needs float64 (N, d % 8 == 0) documents and an int32 (N, {DEGREE}) graph")
    if len(raw) != len(queries) or components.shape != (raw.shape[1], d) or queries.shape[1] != d:
        raise ValueError("Pacmann client inputs do not match the projected queries")
    order = fitted.query_order(len(queries), warmups, repeats)
    out.mkdir(parents=True, exist_ok=True)
    for src, name in ((folder / "documents_go.npy", "pacmann_docs.npy"), (root / "pacmann_graph.npy", "pacmann_graph.npy")):
        (out / name).unlink(missing_ok=True)
        (out / name).symlink_to(src.resolve())
    np.save(out / "pacmann_queries.npy", np.ascontiguousarray(queries[order], dtype=np.float64))
    with (out / "pacmann_client.bin").open("wb") as f:
        f.write(CLIENT_MAGIC)
        np.asarray([len(order), raw.shape[1], d], dtype="<u8").tofile(f)
        for array in (raw[order], mean, components):
            np.ascontiguousarray(array, dtype="<f4").tofile(f)
    return {
        "format": "pacmann-harness",
        "documents": len(docs),
        "dimensions": int(d),
        "queries": len(queries),
        "raw_dimensions": int(raw.shape[1]),
        "warmups": int(warmups),
        "repeats": int(repeats),
        "sha256": {name: sha256_file(out / name) for name in INPUT_FILES},
    }


class PacmannAdapter(SystemAdapter):
    """Adapter for the multi-round Pacmann (PianoPIR + graph ANN) baseline over TCP sockets."""

    name: str = "pacmann"
    not_applicable: frozenset[str] = NOT_APPLICABLE

    def prepare(self, inputs: dict[str, Any], out: Path) -> dict[str, Any]:
        """Export the harness inputs and ``pacmann_meta.json`` under out.

        The source is ``inputs["artifact_dir"]`` when given, else the cached faithful fit of ``inputs["inputs_dir"]``
        with optional ``dimension`` (see ``fitted.prepare``). Optional ``steps`` (max hops H) is recorded in the meta
        only when set; unset leaves the harness default DEFAULT_STEPS.
        """
        extra = {} if inputs.get("steps") is None else {"steps": int(inputs["steps"])}
        return fitted.prepare(
            self.name, inputs, out, export_pacmann, fit_params={"dimension": inputs.get("dimension")}, **extra
        )

    def server_cpu_count(self, threads: int) -> int:
        """The harness is single-threaded (GOMAXPROCS=1), whatever threads is."""
        return 1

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
        """Build ``pacmann-harness`` server/client commands over the exported inputs.

        Each side is pinned to its first CPU, and both get the meta's ``-steps`` when set. Invariant: warmups/repeats
        must match what prepare() exported.
        """
        out_dir = Path(out)
        meta = fitted.load_meta(self.name, out_dir, warmups, repeats)
        _, srv_cpu, cli_cpu = split_cpus(cpus)
        common = [
            "-n", str(meta["documents"]),
            "-d", str(meta["dimensions"]),
            "-input", str(out_dir / "pacmann_docs.npy"),
            "-graph", str(out_dir / "pacmann_graph.npy"),
            "-warmups", str(warmups),
            "-repeats", str(meta["queries"]),
            *(["-steps", str(int(meta["steps"]))] if meta.get("steps") is not None else []),
        ]  # fmt: skip
        client_only = [
            "-query", str(out_dir / "pacmann_queries.npy"),
            "-client", str(out_dir / "pacmann_client.bin"),
        ]  # fmt: skip
        return harness_commands(
            self.name,
            out,
            bind_addr=bind_addr,
            server_flags=[*common, "-online-cpu", str(srv_cpu)],
            client_flags=[*common, *client_only, "-online-cpu", str(cli_cpu)],
            binary_dir=binary_dir,
        )

    def parse_logs(self, server: Path, client: Path, *, expected_threads: int | None = None) -> list[Record]:
        """Merge pacmann-harness server/client JSONL into Records; invariant: validates Records against NOT_APPLICABLE.

        - client_query = query projection + PIR query generation.
        - server = PianoPIR answer time.
        - network = client send→receive − server residence.
        - client_post = PIR recovery + batching + graph traversal.
        - One-time: server setup + client preprocessing (the whole DB is streamed down).
        - Refresh: the client re-runs preprocessing every ``refresh_window_queries``, using the measured maintenance
          time.

        expected_threads is ignored: the harness runs with GOMAXPROCS(1).
        """
        s_setup, c_setup, pairs = harness_query_pairs(server, client, self.name)
        warmups, measured = int(c_setup["warmups"]), int(c_setup["repeats"])
        maintenance = [float(r["seconds"]) for r in read_jsonl(Path(client)) if record_kind(r) == "maintenance"]
        one_time_client_s = float(c_setup["pir_preprocessing_seconds"])
        one_time_server_s = float(s_setup["server_setup_seconds"])
        db_bytes = int(c_setup["database_bytes"])
        client_state = int(c_setup["client_pir_state_bytes"]) + int(c_setup["start_cache_bytes"])
        records = [
            Record(
                system=self.name,
                query_index=fitted.harness_query_index(int(c["query_index"]), warmups, measured),
                is_warmup=bool(c["warmup"]),
                setup_ms=1000.0 * (one_time_server_s + one_time_client_s),
                client_query_ms=ms(c, "client_project_seconds", "client_query_seconds"),
                server_ms=ms(s, "server_seconds"),
                network_ms=harness_network_ms(c, s),
                client_post_ms=ms(c, "client_recover_seconds", "client_batch_seconds", "client_traversal_seconds"),
                online_e2e_ms=ms(c, "client_e2e_seconds"),
                up_bytes=int(c["logical_upload_bytes"]),
                down_bytes=int(c["logical_download_bytes"]),
                online_rounds=int(c["online_rounds"]),
                offline_rounds=0,
                one_time_up_bytes=0,
                one_time_down_bytes=db_bytes,
                one_time_client_s=one_time_client_s,
                one_time_server_s=one_time_server_s,
                refreshed_window_queries=float(c_setup["refresh_window_queries"]),
                refreshed_down_bytes=db_bytes,
                refreshed_client_s=float(np.mean(maintenance)) if maintenance else one_time_client_s,
                client_state_bytes=client_state,
                server_storage_bytes=int(s_setup["database_bytes"]),
                top_ids=tuple(int(x) for x in c["top100"]),
            )
            for c, s in pairs
        ]
        validate_records(records, self.not_applicable)
        return records
