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

"""Live loopback TCP runs of the PIR protocols, verified bit-exactly against the plaintext reference.

- pal-inspire: one ``pal-inspire-server`` + ``pal-inspire-client`` through ``bench.run``; the client's top-k must equal
  ``palette.search`` and the measured wire / storage / client-state bytes must equal the analytical model (0 B delta).
- the client really checks what it decrypts: one flipped byte in its copy of the routed row fails the run.
- pal2-inspire: two ``pal-inspire-server`` processes (Hop 1, Hop 2) + ``pal2-inspire-client``; routes, routed rows,
  top-k ids and float32 scores equal ``Palette2Index.reference_query`` bit for bit.

Live runs use two server threads: single-threaded servers run under ``numactl`` (the ``threads=1`` cases skip
without it).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smoke import _env
from smoke.conftest import free_loopback_addr, palette2_built, require


def _built_index(tmp_path: Path) -> tuple[Any, Path, np.ndarray]:
    from palette.config import IndexConfig
    from palette.indexer import build_index
    from palette.storage import save

    rng = np.random.default_rng(31)
    n, k, p, d = 3000, 24, 4, 16
    x = rng.standard_normal((n, d)).astype(np.float32)
    queries = rng.standard_normal((6, d)).astype(np.float32)
    cfg = IndexConfig(metric="ip", n_clusters=k, max_cluster_size=2 * n // k, n_probe=p, coloring="equitable",
                      num_colors=p, m_subvectors=8, n_bits=8, dtype="fp32", seed=0)
    idx = build_index(x, cfg)
    save(tmp_path / "idx", idx)
    return idx, tmp_path / "idx", queries


@pytest.mark.parametrize("threads", [2, 1])
def test_pal_inspire_loopback_is_bit_exact(tmp_path: Path, loopback: Callable[[int], dict], threads: int) -> None:
    require("pal-inspire")
    loopback(threads)
    import bench.run as bench_run
    from bench.records import read_records_jsonl
    from bench.systems.base import read_jsonl
    from palette.metrics import compute_index_costs
    from palette.search import search_one

    idx, idx_dir, queries = _built_index(tmp_path)
    topk, run_dir = 10, tmp_path / "run"
    entry = bench_run.build_plan_entry("pal-inspire", idx.config.to_dict(), threads=threads, warmups=0, repeats=1)
    bench_run.execute_entry(entry, run_dir, inputs={"index": idx_dir, "queries": queries, "topk": topk})

    verified = bench_run.verify_run(run_dir)
    assert verified["valid_schema"] is True and verified["verified_queries"] == len(queries)
    assert verified["wire_delta_bytes"] == verified["storage_delta_bytes"] == verified["client_state_delta_bytes"] == 0
    model = compute_index_costs(idx, bundle_rows=1, threads=1)
    job = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))["costs"]
    assert (job["upload_bytes"], job["download_bytes"], job["server_storage_bytes"]) == (
        model["reinspire"]["upload_bytes"], model["reinspire"]["download_bytes"],
        model["reinspire"]["server_storage_bytes"],
    )
    assert job["client_state_bytes"] == model["client_state_bytes"]
    setup = next(r for r in read_jsonl(run_dir / "server.jsonl") if r.get("type") == "setup")
    assert setup["online_threads"] == threads

    h = idx.h_eff
    records = read_records_jsonl(run_dir / "records.jsonl")
    assert len(records) == len(queries)
    for rec in records:
        assert (rec.up_bytes, rec.down_bytes) == (job["upload_bytes"], job["download_bytes"])
        ids = np.asarray(rec.top_ids, dtype=np.int64)
        docs = idx.cells[ids // h, ids % h]  # slot ids -> corpus positions (the client deduplicates by code bytes)
        offline = search_one(idx, queries[rec.query_index], top_k=topk)
        assert docs.tolist() == offline.positions.tolist() and len(np.unique(docs)) == topk
        np.testing.assert_allclose(rec.top_scores, offline.scores, rtol=1e-5, atol=1e-5)


def _workload_header(data: bytes) -> tuple[list[int], list[int], int]:
    """(rows per color, Q x P target rows, byte offset of the first table) of a PALETTE workload.bin."""
    p, q = (int.from_bytes(data[8 * i : 8 * i + 8], "little") for i in (1, 2))
    words = [int.from_bytes(data[32 + 8 * i : 40 + 8 * i], "little") for i in range(p + p * q)]
    return words[:p], words[p:], 32 + 8 * (p + p * q)


def test_pal_inspire_client_rejects_a_corrupted_row(tmp_path: Path) -> None:
    """Server and client read two workload copies differing in one byte of query 0's routed row: the client's
    untimed decryption check must fail the run (so the bit-exact verification above is not vacuous)."""
    require("pal-inspire")
    from bench.hosts import run_tcp_pair
    from bench.jobs import build_job

    _, idx_dir, queries = _built_index(tmp_path)
    job = tmp_path / "job"
    build_job(idx_dir, queries[:1], job, topk=3, dtype="fp32")
    data = bytearray((job / "workload.bin").read_bytes())
    rows, targets, tables = _workload_header(bytes(data))
    columns = int.from_bytes(data[24:32], "little")
    data[tables + targets[0] * columns * 4096] ^= 0x01  # word 0 of color 0's routed row
    mutated = tmp_path / "client_workload.bin"
    mutated.write_bytes(bytes(data))

    addr, bins = free_loopback_addr(), _env.BIN_DIR
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Decryption mismatch"):
        run_tcp_pair(
            [str(bins / "pal-inspire-server"), "--workload", str(job / "workload.bin"), "--listen", addr,
             "--log", str(run / "server.jsonl"), "--bundle-rows", "1"],
            [str(bins / "pal-inspire-client"), "--workload", str(mutated), "--client", str(job / "client.pal"),
             "--connect", addr, "--warmups", "0", "--repeats", "1", "--log", str(run / "client.jsonl"),
             "--bundle-rows", "1"],
            server_log=run / "server.jsonl", client_log=run / "client.jsonl", ready_text='"type":"ready"',
        )
    assert rows[0] > targets[0] >= 0


@pytest.mark.parametrize("threads", [2, 1])
def test_pal2_inspire_two_server_loopback_is_bit_exact(
    tmp_path: Path, loopback: Callable[[int], dict], threads: int
) -> None:
    require("pal2-inspire")
    loopback(threads)
    from bench.jobs import PAL2_JOB_FILES, verify_palette2_records
    from bench.records import read_records_jsonl
    from bench.run import execute_entry, verify_run
    from bench.systems.palette2 import HOP_SERVER_LOGS
    from palette2 import compute_palette2_costs

    index, _, q = palette2_built()
    entry = {"system": "pal2-inspire", "config": {"bundle_rows": 1}, "geometry": {}, "threads": threads,
             "warmups": 2, "repeats": 1}
    execute_entry(entry, tmp_path, inputs={"index": index, "queries": q, "topk": 6})

    verified = verify_run(tmp_path)
    assert verified["verified_queries"] == len(q) + 2
    assert verified["wire_delta_bytes"] == verified["storage_delta_bytes"] == 0
    costs = compute_palette2_costs(index, bundle_rows=1)
    records = read_records_jsonl(tmp_path / "records.jsonl")
    for rec in records:
        ref = index.reference_query(q[rec.query_index], 6)
        assert rec.online_rounds == 2 and rec.route == tuple(ref.route_1.tolist())
        assert rec.routed_rows == (*ref.targets_1.tolist(), *ref.rows_2.tolist())
        assert rec.top_ids == tuple(ref.top_ids.tolist())
        assert rec.top_ids == tuple(index.search(q[rec.query_index : rec.query_index + 1], 6)[0].positions.tolist())
        assert np.array_equal(np.asarray(rec.top_scores, dtype=np.float32), ref.top_scores)  # bit-exact float32
        assert (rec.up_bytes, rec.down_bytes) == (costs["upload_bytes"], costs["download_bytes"])
        assert rec.server_storage_bytes == costs["server_storage_bytes"]
        assert rec.client_state_bytes == index.client_state_bytes
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert set(PAL2_JOB_FILES) <= set(manifest["input_digests"])
    for name in HOP_SERVER_LOGS:
        setup = next(json.loads(line) for line in (tmp_path / name).read_text().splitlines() if '"setup"' in line)
        assert setup["online_threads"] == threads
    bad = replace(records[0], top_scores=(records[0].top_scores[0] + 1e-3, *records[0].top_scores[1:]))
    with pytest.raises(ValueError, match="bit-identical"):
        verify_palette2_records(tmp_path, [bad])
