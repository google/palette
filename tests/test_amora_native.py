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

"""amora-harness native checks: (Bv, Bn, T) schedule flags on search/client and the server's DB*A hint cache."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bench.hosts import run_tcp_pair
from bench.systems.base import DEFAULT_BIN_DIR, read_jsonl
from tests.conftest import free_loopback_addr

HARNESS = DEFAULT_BIN_DIR / "amora-harness"
pytestmark = pytest.mark.skipif(not HARNESS.is_file(), reason="amora-harness not built (native/build.py --protocols amora)")
TARGETS = [200, 201, 202, 203]


def _harness(*args: str, threads: int = 2, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    return subprocess.run([str(HARNESS), *args], env=env, capture_output=True, text=True, check=check, timeout=120)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A single-threaded (deterministic) fit of 300 clustered unit vectors; queries perturb documents 200..203."""
    root = tmp_path_factory.mktemp("amora_native")
    rng = np.random.default_rng(7)
    x = rng.standard_normal((3, 32))[np.arange(300) % 3] + 0.5 * rng.standard_normal((300, 32))
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    q = (x[TARGETS] + 0.05 * rng.standard_normal((len(TARGETS), 32))).astype(np.float32)
    np.save(root / "x.npy", x)
    np.save(root / "q.npy", q)
    _harness("-mode", "fit", "-input", str(root / "x.npy"), "-index", str(root / "a.hnsw_q8"), "-clusters", "3",
             "-threads", "1", threads=1)
    return root / "a.hnsw_q8", root / "q.npy"


def _search(fitted: tuple[Path, Path], out: Path, *flags: str) -> np.ndarray:
    _harness("-mode", "search", "-index", str(fitted[0]), "-query", str(fitted[1]), "-out", str(out), *flags)
    ranks = np.load(out)
    assert ranks.shape == (len(TARGETS), 100) and ranks.dtype == np.int32 and ranks.max() < 300
    return ranks


def _tcp(fitted: tuple[Path, Path], out: Path, *client_flags: str, cache: str, threads: int = 2):
    """One loopback server/client run (1 warmup + 2 timed); returns (server records, client records)."""
    addr = free_loopback_addr()
    common = ["-index", str(fitted[0]), "-warmups", "1", "-repeats", "2"]
    srv_log, cli_log = out / "server.jsonl", out / "client.jsonl"
    run_tcp_pair(
        [str(HARNESS), "-mode", "server", "-listen", addr, "-out", str(srv_log), "-hint-cache", cache, *common],
        [str(HARNESS), "-mode", "client", "-connect", addr, "-out", str(cli_log), "-query", str(fitted[1]), *common, *client_flags],
        server_log=srv_log,
        client_log=cli_log,
        server_env={"OMP_NUM_THREADS": str(threads)},
        client_env={"OMP_NUM_THREADS": "2"},
        ready_text='"ready"',
        ready_timeout_s=60.0,
        client_timeout_s=120.0,
    )
    return read_jsonl(srv_log), read_jsonl(cli_log)


def test_search_schedule_flags(fitted: tuple[Path, Path], tmp_path: Path) -> None:
    default = _search(fitted, tmp_path / "default.npy")
    assert list(default[:, 0]) == TARGETS
    grid = _search(fitted, tmp_path / "grid.npy", "-bv", "3", "-bn", "4", "-t", "2")
    assert np.array_equal(grid, _search(fitted, tmp_path / "alias.npy", "-bv", "3", "-bn", "4", "-iterations", "2"))
    assert np.array_equal(default, _search(fitted, tmp_path / "explicit.npy", "-bv", "2", "-bn", "2", "-iterations", "5"))
    bad = _harness("-mode", "search", "-index", str(fitted[0]), "-query", str(fitted[1]), "-out", str(tmp_path / "x.npy"),
                   "-bv", "-1", check=False)
    assert bad.returncode == 2 and "positive" in bad.stderr


def test_client_schedule_sets_rounds_and_batch_shapes(fitted: tuple[Path, Path], tmp_path: Path) -> None:
    cache = str(tmp_path / "hints")
    srv, cli = _tcp(fitted, tmp_path / "default", cache=cache)
    assert (cli[0]["bv"], cli[0]["bn"], cli[0]["iterations"]) == (2, 2, 5)
    assert {r["online_rounds"] for r in cli[1:] + srv[2:]} == {11}
    srv3, cli3 = _tcp(fitted, tmp_path / "grid", "-bv", "3", "-bn", "4", "-iterations", "2", cache=cache)
    assert (cli3[0]["bv"], cli3[0]["bn"], cli3[0]["iterations"]) == (3, 4, 2)
    assert {r["online_rounds"] for r in cli3[1:] + srv3[2:]} == {1 + 2 * 2}
    assert [r["top100"][0] for r in cli3[2:]] == TARGETS[1:3]
    assert cli3[1]["upload_bytes"] < cli[1]["upload_bytes"]


def test_client_search_knobs_k_and_ef(fitted: tuple[Path, Path], tmp_path: Path) -> None:
    cache = str(tmp_path / "hints")
    _, cli = _tcp(fitted, tmp_path / "default", cache=cache)
    assert (cli[0]["k"], cli[0]["ef"]) == (100, 100)
    _, cli10 = _tcp(fitted, tmp_path / "paper", "-k", "10", "-ef", "50", cache=cache)
    assert (cli10[0]["k"], cli10[0]["ef"]) == (10, 50)
    assert all(len(r["top100"]) == 10 for r in cli10[1:]) and [r["top100"][0] for r in cli10[2:]] == TARGETS[1:3]
    assert [(r["online_rounds"], r["upload_bytes"], r["download_bytes"]) for r in cli10[1:]] == [
        (r["online_rounds"], r["upload_bytes"], r["download_bytes"]) for r in cli[1:]
    ]
    bad = _harness("-mode", "client", "-connect", "127.0.0.1:1", "-out", str(tmp_path / "bad.jsonl"), "-index",
                   str(fitted[0]), "-query", str(fitted[1]), "-k", "0", check=False)
    assert bad.returncode != 0 and "-k must be in [1, 100]" in bad.stderr


def test_server_hint_cache_hit_reports_measured_setup(fitted: tuple[Path, Path], tmp_path: Path) -> None:
    cache = tmp_path / "hints"
    off, _ = _tcp(fitted, tmp_path / "off", cache="none")
    assert off[0]["pir_hint_cache"] == "off" and not cache.exists()
    miss, _ = _tcp(fitted, tmp_path / "miss", cache=str(cache))
    hit, cli = _tcp(fitted, tmp_path / "hit", cache=str(cache))
    assert (miss[0]["pir_hint_cache"], hit[0]["pir_hint_cache"]) == ("miss", "hit")
    assert hit[0]["server_hint_seconds"] == pytest.approx(miss[0]["server_hint_seconds"], rel=1e-4)
    assert hit[0]["server_setup_seconds"] >= hit[0]["server_hint_seconds"] > 0
    assert [r["top100"][0] for r in cli[2:]] == TARGETS[1:3]
    other, _ = _tcp(fitted, tmp_path / "other", cache=str(cache), threads=3)
    assert other[0]["pir_hint_cache"] == "miss"
    (meta,) = cache.glob("*.meta")
    assert sorted(line.split()[1] for line in meta.read_text().splitlines() if line.startswith("seconds")) == ["2", "3"]
