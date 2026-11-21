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

"""Upstream Amora adapter: harness-input export of a (cached faithful) fit, amora-harness TCP commands, and log parsing."""

from __future__ import annotations

import functools
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bench.records import Record, validate_records
from bench.systems import fitted
from bench.systems.base import (
    CommandPair,
    SystemAdapter,
    check_online_threads,
    harness_commands,
    harness_network_ms,
    harness_query_pairs,
    ms,
    online_cpu,
    setup_server_cpu_count,
    split_cpus,
)
from palette.storage import sha256_file

INPUT_FILES = ("amora.hnsw_q8", "amora_queries.npy")
# Search knobs (Bv clusters / Bn subgroups fetched per round, T rounds): upstream defaults and the 27-point sweep.
DEFAULT_POINT = (2, 2, 5)
BV_VALUES, BN_VALUES, T_VALUES = (2, 3, 4), (2, 3, 4), (2, 3, 5)
POINT_KEYS = ("bv", "bn", "iterations")  # amora-harness flags -bv / -bn / -iterations
# Client search knobs: results k and beam ef (amora-harness -k / -ef, both defaulting to 100); upstream's paper uses
# k=10, ef=50. Only recorded in the meta / passed to the client when set.
SEARCH_KEYS = ("k", "ef")
_POINT_LABEL = re.compile(r"amora_bv(\d+)_bn(\d+)_t(\d+)")

# SimplePIR hints never expire, so there is no refresh; the per-query secret pool (Hs, As) is offline per-query work.
NOT_APPLICABLE: frozenset[str] = frozenset({
    "refreshed_window_queries",
    "refreshed_down_bytes",
    "refreshed_client_s",
})


def point_label(bv: int, bn: int, iterations: int) -> str:
    """Name of one (Bv, Bn, T) search point, ``amora_bv<Bv>_bn<Bn>_t<T>``; invariant: inverse of ``parse_point``."""
    return f"amora_bv{int(bv)}_bn{int(bn)}_t{int(iterations)}"


def point_flags(point: Mapping[str, Any], keys: Sequence[str] = POINT_KEYS) -> list[str]:
    """``amora-harness`` ``-<key>`` flags (default ``-bv`` / ``-bn`` / ``-iterations``) for the keys of point that are
    set (not None)."""
    return [arg for key in keys if point.get(key) is not None for arg in (f"-{key}", str(int(point[key])))]


def parse_point(label: str) -> tuple[int, int, int] | None:
    """Return (Bv, Bn, T) for a ``point_label`` name, else None."""
    match = _POINT_LABEL.fullmatch(label)
    return None if match is None else (int(match[1]), int(match[2]), int(match[3]))


def grid_points(
    bv_values: Sequence[int] | None = None,
    bn_values: Sequence[int] | None = None,
    t_values: Sequence[int] | None = None,
    *,
    full: bool = False,
) -> list[tuple[int, int, int]]:
    """Return the (Bv, Bn, T) sweep ordered by (T, Bv, Bn).

    An axis left as None sweeps its grid values when full, else stays at its DEFAULT_POINT value. Invariant: empty
    unless full or some axis is given (callers then run only the default point).
    """
    if not full and bv_values is None and bn_values is None and t_values is None:
        return []
    axes = [
        values if values is not None else (grid if full else (default,))
        for values, grid, default in zip((bv_values, bn_values, t_values), (BV_VALUES, BN_VALUES, T_VALUES), DEFAULT_POINT)
    ]
    return [(bv, bn, t) for t, bv, bn in itertools.product(axes[2], axes[0], axes[1])]


@functools.lru_cache(maxsize=8)
def _sha256_once(path: str, size: int, mtime_ns: int) -> str:
    return sha256_file(path)


def _index_sha256(path: Path) -> str:
    """SHA-256 of the file behind path, hashed once per (real path, size, mtime) in this process."""
    real = Path(path).resolve()
    stat = real.stat()
    return _sha256_once(str(real), stat.st_size, stat.st_mtime_ns)


def export_amora(root: Path, out: Path, *, warmups: int = 1, repeats: int = 1) -> dict[str, Any]:
    """Write fitted dir root as ``amora-harness`` inputs under out.

    - ``amora.hnsw_q8``: a symlink to the resolved ``root/amora/index.hnsw_q8`` (quantized HNSW + clusters +
      subgroups; several GB at 3.2M, so it is never copied).
    - ``amora_queries.npy``: raw float32 queries in ``fitted.query_order``.
    """
    root, out = Path(root), Path(out)
    raw, config = fitted.raw_queries(root), fitted.read_config(root)
    if raw.ndim != 2 or raw.shape[1] != int(config["dimension"]):
        raise ValueError(f"raw queries {raw.shape} do not match the fitted Amora dimension {config['dimension']}")
    order = fitted.query_order(len(raw), warmups, repeats)
    out.mkdir(parents=True, exist_ok=True)
    (out / "amora.hnsw_q8").unlink(missing_ok=True)
    (out / "amora.hnsw_q8").symlink_to((root / "amora" / "index.hnsw_q8").resolve())
    np.save(out / "amora_queries.npy", np.ascontiguousarray(raw[order], dtype=np.float32))
    return {
        "format": "amora-harness",
        "documents": int(config["documents"]),
        "dimensions": int(raw.shape[1]),
        "clusters": int(config["clusters"]),
        "queries": len(raw),
        "warmups": int(warmups),
        "repeats": int(repeats),
        "sha256": {"amora.hnsw_q8": _index_sha256(out / "amora.hnsw_q8"),
                   "amora_queries.npy": sha256_file(out / "amora_queries.npy")},
    }  # fmt: skip


class AmoraAdapter(SystemAdapter):
    """Adapter for the multi-round Amora (SimplePIR over quantized HNSW clusters/subgroups) baseline over TCP sockets."""

    name: str = "amora"
    not_applicable: frozenset[str] = NOT_APPLICABLE

    def prepare(self, inputs: dict[str, Any], out: Path) -> dict[str, Any]:
        """Export the harness inputs and ``amora_meta.json`` under out.

        The source is ``inputs["artifact_dir"]`` when given, else the cached faithful fit of ``inputs["inputs_dir"]``
        with optional ``n_clusters`` (see ``fitted.prepare``). Optional ``bv`` / ``bn`` / ``iterations`` select the
        client's search point (None = the index's upstream defaults) and are recorded in the meta; optional ``k`` /
        ``ef`` (SEARCH_KEYS) are recorded only when set.
        """
        point = {key: None if inputs.get(key) is None else int(inputs[key]) for key in POINT_KEYS}
        point.update({key: int(inputs[key]) for key in SEARCH_KEYS if inputs.get(key) is not None})
        return fitted.prepare(
            self.name, inputs, out, export_amora, fit_params={"clusters": inputs.get("n_clusters")}, **point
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
    ) -> CommandPair:
        """Build ``amora-harness`` server/client commands over the exported inputs.

        The server runs setup on every CPU of its cpuset and serves on ``threads`` OpenMP threads (pinned to
        ONLINE_CPU, else its first CPU, when threads == 1); the client is pinned to its first CPU and gets the meta's
        ``-bv`` / ``-bn`` / ``-iterations`` and then ``-k`` / ``-ef`` when set. Invariant: warmups/repeats must match
        what prepare() exported.
        """
        out_dir = Path(out)
        meta = fitted.load_meta(self.name, out_dir, warmups, repeats)
        srv, _, cli_cpu = split_cpus(cpus)
        if threads < 1 or (srv and len(srv) < threads):
            raise ValueError(f"amora threads={threads} needs {threads} server CPUs, got {srv}")
        common = [
            "-index", str(out_dir / "amora.hnsw_q8"),
            "-warmups", str(warmups),
            "-repeats", str(meta["queries"]),
        ]  # fmt: skip
        client_flags = [
            *common, "-query", str(out_dir / "amora_queries.npy"), "-online-cpu", str(cli_cpu),
            *point_flags(meta), *point_flags(meta, SEARCH_KEYS),
        ]  # fmt: skip
        return harness_commands(
            self.name,
            out,
            bind_addr=bind_addr,
            server_flags=[*common, "-threads", str(threads), "-online-cpu", str(online_cpu(srv))],
            client_flags=client_flags,
            binary_dir=binary_dir,
        )

    def parse_logs(self, server: Path, client: Path, *, expected_threads: int | None = None) -> list[Record]:
        """Merge amora-harness server/client JSONL into Records; invariant: validates Records against NOT_APPLICABLE.

        - client_query = routing/pruning + PIR query generation + request encode, over all 1 + 2T online rounds.
        - server = request decode + SimplePIR answers + response encode.
        - network = client send→receive − server residence.
        - client_post = response decode + PIR decoding + quantized scoring + HNSW traversal + top-100.
        - Per-query offline: the client's secret pool (``Hint * s``, ``A * s``); no communication.
        - One-time: server setup (``DB * A`` hints) + client setup. Client state: Amora Eq. 7 (§6.1.2) minus the
          seed-expanded ``A_v`` / ``A_n``: hints ``H_v`` + ``H_n`` plus ``C * d`` uint8 centroids, with ``d`` the
          ``dimensions`` of the ``amora_meta.json`` beside client (required). The harness's ``client_metadata_bytes``
          (4-byte centroids, offsets, the 4N-byte result-id map) is replaced by those centroids.

        Raises ValueError when the server's ``online_threads`` differs from expected_threads (when given).
        """
        s_setup, c_setup, pairs = harness_query_pairs(server, client, self.name)
        check_online_threads(self.name, s_setup, expected_threads)
        warmups, measured = int(c_setup["warmups"]), int(c_setup["repeats"])
        one_time_server_s = float(s_setup["server_setup_seconds"])
        one_time_client_s = float(c_setup["client_setup_seconds"])
        meta = json.loads((Path(client).parent / f"{self.name}_meta.json").read_text(encoding="utf-8"))
        client_state = int(c_setup["client_hint_bytes"]) + int(s_setup["clusters"]) * int(meta["dimensions"])
        records = [
            Record(
                system=self.name,
                query_index=fitted.harness_query_index(int(c["query_index"]), warmups, measured),
                is_warmup=bool(c["warmup"]),
                setup_ms=1000.0 * (one_time_server_s + one_time_client_s),
                client_query_ms=ms(c, "client_query_seconds"),
                server_ms=ms(s, "request_decode_seconds", "server_seconds", "response_encode_seconds"),
                network_ms=harness_network_ms(c, s),
                client_post_ms=ms(c, "client_post_seconds"),
                online_e2e_ms=ms(c, "client_e2e_seconds"),
                up_bytes=int(c["upload_bytes"]),
                down_bytes=int(c["download_bytes"]),
                online_rounds=int(c["online_rounds"]),
                offline_rounds=0,
                one_time_up_bytes=0,
                one_time_down_bytes=client_state,
                one_time_client_s=one_time_client_s,
                one_time_server_s=one_time_server_s,
                offline_per_query_ms=ms(c, "offline_per_query_seconds"),
                offline_per_query_up_bytes=0,
                offline_per_query_down_bytes=0,
                client_state_bytes=client_state,
                server_storage_bytes=int(s_setup["database_bytes"]),
                top_ids=tuple(int(x) for x in c["top100"]),
                top_scores=tuple(float(x) for x in c.get("top100_scores", ())),
            )
            for c, s in pairs
        ]
        validate_records(records, self.not_applicable)
        return records
