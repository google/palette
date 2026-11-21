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

"""Fixtures for the smoke suite: capability-based skips, CPU/port selection for live TCP runs, tiny synthetic data.

Nothing here downloads anything. Every live run binds free loopback ports and pins CPUs chosen from this process's
affinity, so the suite does not depend on the CPU layout in bench/hosts.json.
"""

from __future__ import annotations

import copy
import functools
import json
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smoke import _env

for _p in (_env.REPO / "src", _env.REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def require(capability: str) -> None:
    """Skip the calling test, naming each missing piece and its fix, unless ``capability`` is available."""
    reason = _env.skip_reason(capability)
    if reason:
        pytest.skip(reason)


def require_threads(threads: int) -> None:
    """Single-threaded entries run under ``numactl --preferred``; skip them cleanly where it is missing."""
    if threads == 1:
        require("single-thread")


def free_loopback_addr() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{sock.getsockname()[1]}"


def _free_port_pair() -> int:
    """A free port p with p + 1 also free (pal2-inspire binds its Hop-2 server at bind port + 1)."""
    for _ in range(100):
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                second.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port
    raise RuntimeError("no free adjacent loopback port pair")


@pytest.fixture
def loopback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[int], dict[str, Any]]:
    """Return ``use(threads) -> hosts config``: a ``loopback`` profile on this machine's CPUs and free ports.

    ``use`` points bench at it (``BENCH_HOSTS_JSON`` and ``bench.run.load_hosts_config``, so the ``bench.run`` CLI
    picks it up too) and skips the test when the machine has too few CPUs for ``threads`` server threads plus one
    client CPU.
    """
    import bench.run as bench_run

    def use(threads: int) -> dict[str, Any]:
        require_threads(threads)
        cfg = _env.local_hosts_config(_free_port_pair())
        servers = cfg["profiles"]["loopback"]["server_cpuset"].split(",")
        if threads > 1 and len(servers) < threads:
            pytest.skip(f"needs {threads} server CPUs + 1 client CPU; this process may use {len(_env.affinity())}")
        path = tmp_path / "hosts.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        monkeypatch.setenv("BENCH_HOSTS_JSON", str(path))
        monkeypatch.setattr(bench_run, "load_hosts_config", lambda path=None: copy.deepcopy(cfg))
        return copy.deepcopy(cfg)

    return use


@pytest.fixture
def prepared_inputs(tmp_path: Path) -> Callable[..., Path]:
    """Return a writer for minimal ``palette prepare``-style folders (vectors, queries, qrels, ids, sealed manifest)."""
    from experiments.helpers import write_json
    from palette.storage import sha256_file

    def write(x: np.ndarray, q: np.ndarray, qrels: dict[str, dict[str, int]], docs: list[str], qids: list[str],
              name: str = "inputs") -> Path:
        inp = tmp_path / name
        inp.mkdir(parents=True)
        np.save(inp / "vectors.npy", x)
        np.save(inp / "query_vectors.npy", q)
        write_json(inp / "qrels.json", qrels)
        write_json(inp / "doc_ids.json", docs)
        write_json(inp / "query_ids.json", qids)
        write_json(inp / "manifest.json", {"sha256": {p.name: sha256_file(p) for p in sorted(inp.iterdir())}})
        return inp

    return write


def unit_rows(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


P2_DOCS, P2_DIM = 1200, 64  # Palette^2 corpus: 24 Gaussian clusters in 64 dimensions


def palette2_corpus(n_queries: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A clustered float32 corpus and queries near random documents."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(24, P2_DIM)).astype(np.float32) * 3
    x = centers[rng.integers(0, len(centers), P2_DOCS)] + rng.normal(size=(P2_DOCS, P2_DIM)).astype(np.float32)
    q = x[rng.choice(P2_DOCS, n_queries, replace=False)] + 0.3 * rng.normal(size=(n_queries, P2_DIM)).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(q, dtype=np.float32)


# K_1 = 24, H_1 = 100, K_2 = 150, H_2 = 16 over 1,200 documents.
P2_GEOMETRY = {"k1": 24, "h1": 100, "k2": 150, "h2": 16, "b2": 32, "p1": 6, "p2": 12, "opq_dim": P2_DIM}


@functools.lru_cache(maxsize=1)
def palette2_built() -> tuple[Any, np.ndarray, np.ndarray]:
    """``(Palette2Index, x, q)`` built once per session (inner-product metric); call after ``require``."""
    from palette2 import Palette2Config, Palette2Index

    x, q = palette2_corpus()
    return Palette2Index.build(x, Palette2Config(**P2_GEOMETRY, metric="ip")), x, q
