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

"""pal-inspire client/server memory and verify invariants.

The clients map their workloads read-only (workload.h) and check every word of each decrypted routed row against the
logical rows it bundles (pir_hop.h Hop::Verify); the server frees its raw tables after offline preprocessing. The
live tests run the server and the client on two copies of the workload that differ in one byte, so only the client's
untimed decryption check can notice it, and check the measured client state against the client.pal layout.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from bench.hosts import run_tcp_pair, run_tcp_servers
from bench.jobs import PAL2_CLIENT_FILE, PAL2_WORKLOADS, build_job, export_palette2_job
from bench.systems.base import DEFAULT_BIN_DIR, SETUP_CPUS, pal_pinning_env, read_jsonl
from tests.conftest import free_loopback_addr, make_synthetic_index

ROOT = Path(__file__).resolve().parents[1]


def _overlay():
    spec = importlib.util.spec_from_file_location(
        "reinspire_overlay", ROOT / "native/e2e/reinspire/overlay.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_server_frees_raw_tables_after_offline_preprocessing() -> None:
    overlay = _overlay()
    harness = ROOT / "native/vendor/reinspire" / overlay.HARNESS
    if not harness.is_file():
        pytest.skip("vendored ReInsPIRe sources not fetched")
    server = overlay.apply_server_edits(harness.read_text())
    run = server[server.index("int Run(int argc, char** argv) {") :]
    offline = run.index("const double offline_ms = Ms(offline_begin);")
    free = run.index("std::vector<std::vector<uint16_t>>().swap(raw);")
    assert (
        offline
        < free
        < run.index("malloc_trim(0);")
        < run.index("palette_e2e::TcpListener listener(")
    )
    assert run.rfind("PreprocessCrossColorStripe(rlwe_params, rows, raw,") < offline
    assert (
        "raw"
        not in run[free + len("std::vector<std::vector<uint16_t>>().swap(raw);") :]
    )


def _job(tmp_path: Path, n_queries: int) -> Path:
    # 7 rows per color (odd): bundle_rows=2 leaves a zero-padded last physical row.
    idx_dir = tmp_path / "idx"
    make_synthetic_index(k=14, p=2, h=4, m_sub=8, d=16, seed=5, save_dir=idx_dir)
    queries = np.random.default_rng(11).standard_normal((n_queries, 16)).astype(np.float32)
    build_job(idx_dir, queries, tmp_path / "job", topk=3, dtype="fp32")
    return tmp_path / "job"


def _row_offset(workload: bytes, color: int, row: int) -> int:
    p, q, c = (int.from_bytes(workload[8 * i : 8 * i + 8], "little") for i in (1, 2, 3))
    rows = [int.from_bytes(workload[32 + 8 * i : 40 + 8 * i], "little") for i in range(p)]
    return 32 + 8 * (p + p * q) + (sum(rows[:color]) + row) * c * 4096


def _header(workload: bytes) -> tuple[list[int], list[int]]:
    """Return (rows per color, Q x P targets) of a PALETTE workload."""
    p, q = (int.from_bytes(workload[8 * i : 8 * i + 8], "little") for i in (1, 2))
    words = [int.from_bytes(workload[32 + 8 * i : 40 + 8 * i], "little") for i in range(p + p * q)]
    return words[:p], words[p:]


def _run_pal_pair(
    server_wl: Path,
    client_wl: Path,
    client_pal: Path,
    out: Path,
    bundle_rows: int,
    *,
    repeats: int = 1,
    server_env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    addr = free_loopback_addr()
    srv_log, cli_log = out / "server.jsonl", out / "client.jsonl"
    return run_tcp_pair(
        [
            str(DEFAULT_BIN_DIR / "pal-inspire-server"), "--workload", str(server_wl),
            "--listen", addr, "--log", str(srv_log), "--bundle-rows", str(bundle_rows),
        ],
        [
            str(DEFAULT_BIN_DIR / "pal-inspire-client"), "--workload", str(client_wl),
            "--client", str(client_pal), "--connect", addr, "--warmups", "0",
            "--repeats", str(repeats), "--log", str(cli_log), "--bundle-rows", str(bundle_rows),
        ],
        server_log=srv_log,
        client_log=cli_log,
        server_env=server_env,
        ready_text='"type":"ready"',
    )


@pytest.mark.parametrize(
    ("bundle_rows", "flip", "mismatch"),
    [(1, "target", True), (1, "sibling", False), (2, "sibling", True)],
)
def test_live_verify_covers_every_word_of_each_decrypted_row(
    tmp_path: Path, bundle_rows: int, flip: str, mismatch: bool
) -> None:
    """The client fails iff a decrypted routed word differs from its mmapped workload copy."""
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    job = _job(tmp_path, n_queries=1)
    data = bytearray((job / "workload.bin").read_bytes())
    rows, targets = _header(bytes(data))
    color = next(c for c in range(len(rows)) if targets[c] ^ 1 < rows[c])  # query 0; sibling exists
    row = targets[color] if flip == "target" else targets[color] ^ 1
    data[_row_offset(bytes(data), color, row)] ^= 0x01  # word 0 of the row (within the payload)
    mutated = tmp_path / "client_workload.bin"
    mutated.write_bytes(bytes(data))
    if mismatch:
        with pytest.raises(RuntimeError, match="Decryption mismatch"):
            _run_pal_pair(job / "workload.bin", mutated, job / "client.pal", tmp_path / "run", bundle_rows)
    else:
        _run_pal_pair(job / "workload.bin", mutated, job / "client.pal", tmp_path / "run", bundle_rows)
        queries = [r for r in read_jsonl(tmp_path / "run" / "client.jsonl") if r.get("type") == "query"]
        assert len(queries) == 1 and queries[0]["correct"] is True


def test_live_buffer_reuse_partial_bundle_and_measured_client_state(tmp_path: Path) -> None:
    """16 queries x 2 repeats at bundle_rows = 2 over 7-row colors reuse the decode buffers, route into the
    zero-padded last physical row, and verify; the logged client state is exactly client.pal's state section."""
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    n_queries = 16
    job = _job(tmp_path, n_queries=n_queries)
    rows, targets = _header((job / "workload.bin").read_bytes())
    p = len(rows)
    assert any(targets[i] == rows[i % p] - 1 and rows[i % p] % 2 for i in range(len(targets)))
    _run_pal_pair(job / "workload.bin", job / "workload.bin", job / "client.pal", tmp_path / "run", 2, repeats=2)
    records = read_jsonl(tmp_path / "run" / "client.jsonl")
    queries = [r for r in records if r.get("type") == "query"]
    assert len(queries) == 2 * n_queries and all(r["correct"] for r in queries)
    setup = next(r for r in records if r.get("type") == "setup")
    d, k = setup["D"], setup["K"]
    header, bench_inputs = 8 + 12 * 8, n_queries * d * 4 + n_queries * p * 4
    assert setup["client_state_bytes"] == (job / "client.pal").stat().st_size - header - bench_inputs
    assert setup["client_state_bytes"] == sum(setup["client_state"].values())
    assert setup["client_state"]["cell_color"] == 2 * k
    assert setup["client_state"]["centroid_codes"] == k * setup["MSUB"]


@pytest.mark.parametrize("bundle_rows", [1, 2])
def test_live_pal2_verify_covers_hop1_bundle_siblings(
    palette2_built: tuple, tmp_path: Path, bundle_rows: int
) -> None:
    """pal2-inspire-client checks whole decrypted physical rows too: a flipped byte in the Hop-1 sibling of a
    routed row fails at bundle_rows = 2 (same physical row) and passes at bundle_rows = 1 (never fetched)."""
    if not (DEFAULT_BIN_DIR / "pal2-inspire-client").is_file():
        pytest.skip("native binaries not built")
    index, _, q = palette2_built
    job = tmp_path / "job"
    meta = export_palette2_job(index, q[:1], job, topk=6, bundle_rows=bundle_rows)
    data = bytearray((job / PAL2_WORKLOADS[0]).read_bytes())
    rows, targets = _header(bytes(data))
    color = next(c for c in range(len(rows)) if targets[c] ^ 1 < rows[c])
    data[_row_offset(bytes(data), color, targets[color] ^ 1)] ^= 0x01
    mutated = tmp_path / "hop1_client.bin"
    mutated.write_bytes(bytes(data))

    addrs = [free_loopback_addr(), free_loopback_addr()]
    servers = [
        (
            [
                str(DEFAULT_BIN_DIR / "pal-inspire-server"), "--workload", str(job / rel),
                "--listen", addrs[h], "--log", str(tmp_path / f"hop{h + 1}.jsonl"),
                "--bundle-rows", str(bundle_rows),
            ],
            tmp_path / f"hop{h + 1}.jsonl",
            {"PIR_ROW_U16": str(int(meta[f"hop{h + 1}"]["pir_row_u16"]))},
        )
        for h, rel in enumerate(PAL2_WORKLOADS)
    ]
    client_argv = [
        str(DEFAULT_BIN_DIR / "pal2-inspire-client"), "--client", str(job / PAL2_CLIENT_FILE),
        "--hop1-workload", str(mutated), "--hop1-connect", addrs[0],
        "--hop2-workload", str(job / PAL2_WORKLOADS[1]), "--hop2-connect", addrs[1],
        "--log", str(tmp_path / "client.jsonl"), "--warmups", "0", "--repeats", "1",
        "--bundle-rows", str(bundle_rows),
    ]
    if bundle_rows == 2:
        with pytest.raises(RuntimeError, match="Decryption mismatch"):
            run_tcp_servers(servers, client_argv, client_log=tmp_path / "client.jsonl", ready_text='"type":"ready"')
    else:
        run_tcp_servers(servers, client_argv, client_log=tmp_path / "client.jsonl", ready_text='"type":"ready"')
        setup = next(r for r in read_jsonl(tmp_path / "client.jsonl") if r.get("type") == "setup")
        assert setup["client_state_bytes"] == index.client_state_bytes == sum(setup["client_state"].values())


def test_live_server_mmap_waves_stripes_high_prep_threads_and_headerless_row_u16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise T=1 with PIR_PREPROCESS_THREADS > 64, T=4 with stripes > 1 and stripes == 1, and headerless workload."""
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    monkeypatch.delenv("PIR_ROW_U16", raising=False)

    # Tall 1-color job (2,100 rows > 2,048 ring degree): exercises stripes > 1 at T=4 and >64 prep threads at T=1.
    idx_tall = make_synthetic_index(k=2100, p=1, h=4, m_sub=8, d=16, coloring="off", seed=19)
    tall_job = tmp_path / "tall_job"
    queries = np.random.default_rng(19).standard_normal((2, 16)).astype(np.float32)
    build_job(idx_tall, queries, tall_job, topk=3, dtype="fp32")

    # Isolated workload copy with no sibling client.pal and no PIR_ROW_U16 env var (exercises mmap Word scan fallback).
    isolated_wl = tmp_path / "isolated_wl" / "workload.bin"
    isolated_wl.parent.mkdir()
    isolated_wl.write_bytes((tall_job / "workload.bin").read_bytes())

    for tag, wl_path, bundle_rows, env in (
        ("t1_prep96_b1", isolated_wl, 1, {"PIR_ONLINE_CPU": "0", "PIR_PREPROCESS_THREADS": "96"}),
        ("t4_stripes_b1", tall_job / "workload.bin", 1, {"PIR_THREAD_CPUS": "0,1,2,3"}),
        ("t4_stripes_b2", tall_job / "workload.bin", 2, {"PIR_THREAD_CPUS": "0,1,2,3"}),
    ):
        run_dir = tmp_path / tag
        _run_pal_pair(wl_path, tall_job / "workload.bin", tall_job / "client.pal", run_dir, bundle_rows, server_env=env)
        s_setup = next(r for r in read_jsonl(run_dir / "server.jsonl") if r.get("type") == "setup")
        c_queries = [r for r in read_jsonl(run_dir / "client.jsonl") if r.get("type") == "query"]
        assert len(c_queries) == 2 and all(r["correct"] and r["route_correct"] and r["topk_correct"] for r in c_queries)
        if tag.startswith("t4_stripes_b1"):
            assert s_setup["online_threads"] == 4 and s_setup["stripes"] == 2

    assert SETUP_CPUS == 32
    assert pal_pinning_env(1, {"server": "8", "client": "60"}) == (
        {"PIR_ONLINE_CPU": "8", "PIR_PREPROCESS_THREADS": "32"},
        {"PIR_ONLINE_CPU": "60"},
    )
    assert pal_pinning_env(1, {"server": "0-63", "client": "64"}) == (
        {"PIR_ONLINE_CPU": "8", "PIR_PREPROCESS_THREADS": "64"},
        {"PIR_ONLINE_CPU": "64"},
    )
    assert pal_pinning_env(1, {"server": "0-63", "client": "64"}, prep_threads=48) == (
        {"PIR_ONLINE_CPU": "8", "PIR_PREPROCESS_THREADS": "48"},
        {"PIR_ONLINE_CPU": "64"},
    )
