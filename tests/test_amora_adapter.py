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

"""Amora integration: log parsing, harness-input export, fit identity, plan wiring, and the native end-to-end flow."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import bench.run as bench_run
from bench.aggregate import main as aggregate_main
from bench.records import read_records_jsonl
from bench.run import main as run_main
from bench.run import verify_run
from bench.systems import AmoraAdapter, get_adapter
from bench.systems import amora as amora_sys
from bench.systems.base import DEFAULT_BIN_DIR
from experiments import artifact_accuracy
from palette.storage import sha256_file

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "logs" / "amora"


def _flag(argv: tuple[str, ...], name: str) -> str:
    return argv[argv.index(name) + 1]


def _fake_fit(tmp_path: Path, n_queries: int = 4, dim: int = 6) -> Path:
    """A minimal fitted Amora dir: config.json, amora/index.hnsw_q8 and inputs/query_vectors.npy."""
    inputs, root = tmp_path / "inputs", tmp_path / "amora-fit"
    inputs.mkdir(parents=True)
    (root / "amora").mkdir(parents=True)
    np.save(inputs / "query_vectors.npy", np.arange(n_queries * dim, dtype=np.float32).reshape(n_queries, dim))
    (root / "amora" / "index.hnsw_q8").write_bytes(b"AMORA-INDEX")
    config = {"inputs": str(inputs), "clusters": 3, "documents": 50, "dimension": dim}
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return root


def test_parse_logs_maps_harness_fields() -> None:
    adapter = get_adapter("amora")
    assert isinstance(adapter, AmoraAdapter) and adapter.not_applicable == amora_sys.NOT_APPLICABLE
    records = adapter.parse_logs(FIXTURES / "server.jsonl", FIXTURES / "client.jsonl", expected_threads=1)
    assert [(r.query_index, r.is_warmup) for r in records] == [(0, True), (0, False), (1, False)]
    rec = records[1]
    assert rec.setup_ms == pytest.approx(1300.0) and rec.one_time_server_s == 1.25 and rec.one_time_client_s == 0.05
    assert rec.client_query_ms == pytest.approx(1.0) and rec.client_post_ms == pytest.approx(1.5)
    assert rec.server_ms == pytest.approx(0.1 + 5.0 + 0.05) and rec.network_ms == pytest.approx(7.0 - 5.5)
    assert rec.online_e2e_ms == pytest.approx(10.0) and rec.offline_per_query_ms == pytest.approx(2.0)
    assert (rec.online_rounds, rec.offline_rounds, rec.up_bytes, rec.down_bytes) == (11, 0, 45056, 22528)
    # Hints + C=2 (server.jsonl) x d=6 (amora_meta.json) uint8 centroids (Eq. 7 without A_v/A_n); client_metadata_bytes
    # (4096) is replaced.
    assert rec.client_state_bytes == rec.one_time_down_bytes == 655360 + 2 * 6 and rec.server_storage_bytes == 524288
    assert (rec.one_time_up_bytes, rec.offline_per_query_up_bytes, rec.offline_per_query_down_bytes) == (0, 0, 0)
    assert rec.top_ids[:3] == (1, 3, 5) and rec.top_scores[0] == 1.0
    assert all(getattr(rec, name) is None for name in amora_sys.NOT_APPLICABLE)
    with pytest.raises(ValueError, match="online_threads=1 != requested threads=8"):
        adapter.parse_logs(FIXTURES / "server.jsonl", FIXTURES / "client.jsonl", expected_threads=8)


def test_export_prepare_and_commands(tmp_path: Path) -> None:
    root, adapter = _fake_fit(tmp_path), AmoraAdapter()
    out = tmp_path / "run"
    meta = adapter.prepare({"artifact_dir": str(root), "warmups": 2}, out)
    index = root / "amora" / "index.hnsw_q8"
    assert (out / "amora.hnsw_q8").is_symlink() and (out / "amora.hnsw_q8").readlink() == index.resolve()
    queries = np.load(out / "amora_queries.npy")
    raw = np.load(tmp_path / "inputs" / "query_vectors.npy")
    assert queries.dtype == np.float32 and queries.flags.c_contiguous
    np.testing.assert_array_equal(queries, raw[[0, 1, 0, 1, 2, 3]])  # 2 warmups, then every query once.
    assert meta["format"] == "amora-harness" and (meta["documents"], meta["dimensions"], meta["queries"]) == (50, 6, 4)
    assert meta["sha256"]["amora.hnsw_q8"] == sha256_file(index) and meta["artifact_dir"] == str(root)
    assert (meta["bv"], meta["bn"], meta["iterations"]) == (None, None, None)
    assert json.loads((out / "amora_meta.json").read_text(encoding="utf-8")) == meta
    digests = bench_run.collect_input_digests(out)
    assert set(digests) == {*amora_sys.INPUT_FILES, "amora_meta.json"} and digests["amora.hnsw_q8"] == sha256_file(index)
    # The multi-GB index digest is taken from amora_meta.json, never re-read from the symlink.
    (out / "amora_meta.json").write_text(json.dumps({**meta, "sha256": {"amora.hnsw_q8": "recorded"}}))
    assert bench_run.collect_input_digests(out)["amora.hnsw_q8"] == "recorded"
    adapter.prepare({"artifact_dir": str(root), "warmups": 2}, out)  # Re-export replaces the symlink.

    pair = adapter.commands(out, cpus={"server": "1-4,8-11", "client": "60"}, warmups=2, bind_addr="127.0.0.1:51234")
    assert pair.server_argv[1:5] == ("-mode", "server", "-listen", "127.0.0.1:51234")
    assert pair.client_argv[1:5] == ("-mode", "client", "-connect", "127.0.0.1:51234")
    assert _flag(pair.server_argv, "-threads") == "1" and _flag(pair.server_argv, "-online-cpu") == "8"
    assert _flag(pair.server_argv, "-repeats") == "4" == _flag(pair.client_argv, "-repeats")
    assert _flag(pair.server_argv, "-warmups") == "2" == _flag(pair.client_argv, "-warmups")
    assert _flag(pair.client_argv, "-index") == str(out / "amora.hnsw_q8") == _flag(pair.server_argv, "-index")
    assert _flag(pair.client_argv, "-query").endswith("amora_queries.npy") and "-query" not in pair.server_argv
    assert _flag(pair.client_argv, "-online-cpu") == "60" and "-threads" not in pair.client_argv
    assert not {"-bv", "-bn", "-iterations"} & {*pair.client_argv, *pair.server_argv}  # Index defaults.
    point_dir = tmp_path / "point"
    point_meta = adapter.prepare({"artifact_dir": str(root), "bv": 4, "bn": "3", "iterations": 2}, point_dir)
    assert (point_meta["bv"], point_meta["bn"], point_meta["iterations"]) == (4, 3, 2)
    point_pair = adapter.commands(point_dir)
    assert point_pair.client_argv[-6:] == ("-bv", "4", "-bn", "3", "-iterations", "2")
    assert "-bv" not in point_pair.server_argv  # The server answers whatever batch the client sends.
    assert not {"k", "ef"} & set(point_meta) and not {"-k", "-ef"} & set(point_pair.client_argv)  # Harness defaults.
    knob_dir = tmp_path / "knobs"
    knob_meta = adapter.prepare({"artifact_dir": str(root), "bv": 2, "k": 10, "ef": "50"}, knob_dir)
    assert (knob_meta["k"], knob_meta["ef"]) == (10, 50)
    knob_pair = adapter.commands(knob_dir)
    assert knob_pair.client_argv[-6:] == ("-bv", "2", "-k", "10", "-ef", "50")
    assert not {"-k", "-ef"} & set(knob_pair.server_argv)
    multi = adapter.commands(out, threads=4, cpus={"server": "0-3", "client": "60"}, warmups=2)
    assert _flag(multi.server_argv, "-threads") == "4" and _flag(multi.server_argv, "-online-cpu") == "0"
    assert adapter.server_cpu_count(1) == 32 and adapter.server_cpu_count(8) == 8
    with pytest.raises(ValueError, match="needs 4 server CPUs"):
        adapter.commands(out, threads=4, cpus={"server": "0-1", "client": "60"}, warmups=2)
    with pytest.raises(ValueError, match="exported for warmups=2"):
        adapter.commands(out)
    (root / "config.json").write_text(json.dumps({**json.loads((root / "config.json").read_text()), "dimension": 5}))
    with pytest.raises(ValueError, match="fitted Amora dimension 5"):
        adapter.prepare({"artifact_dir": str(root)}, tmp_path / "bad")


def test_fit_identity_and_plan_defaults(
    prepared_inputs: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(3)
    x, q = rng.standard_normal((200, 32)).astype(np.float32), rng.standard_normal((2, 32)).astype(np.float32)
    inputs = prepared_inputs(x, q, {"q0": {"d0": 1}}, [f"d{i}" for i in range(200)], ["q0", "q1"])
    fake = tmp_path / "amora-harness"
    fake.write_bytes(b"binary")
    monkeypatch.setattr(artifact_accuracy, "AMORA_HARNESS", fake)
    identity = artifact_accuracy.fit_identity(inputs, "amora", dimension=192, gpu="yes")  # dimension/gpu ignored.
    assert identity["params"] == {"clusters": 2, "m": 16, "ef_construction": 200, "normalize": True}
    assert identity["device"] == "cpu" and identity["code_sha256"] == artifact_accuracy.sha256_file(fake)
    assert artifact_accuracy.fit_identity(inputs, "amora", clusters=5)["params"]["clusters"] == 5
    with pytest.raises(ValueError, match="clusters >= 1, got 0"):
        artifact_accuracy.fit_identity(inputs, "amora", clusters=0)
    assert artifact_accuracy.default_amora_clusters(3_213_835, 768) == 64  # int(sqrt(4184.68))
    assert artifact_accuracy.default_amora_clusters(200, 32) == 2 and artifact_accuracy.default_amora_clusters(10, 64) == 1
    entry = bench_run.build_plan_entry("amora", {}, documents=3_213_835, dimension=768, threads=8)
    assert entry["config"]["n_clusters"] == 64 == entry["geometry"]["k"] and entry["threads"] == 8
    plan_path = tmp_path / "plan.json"
    assert run_main(["plan", "--system", "amora", "--amora-bv", "4", "--amora-t", "3", "--out", str(plan_path)]) == 0
    config = bench_run.load_plan(plan_path)[0]["config"]
    assert (config["bv"], config["iterations"]) == (4, 3) and "bn" not in config


def test_point_labels_and_grid() -> None:
    assert amora_sys.point_label(4, 3, 2) == "amora_bv4_bn3_t2" and amora_sys.parse_point("amora_bv4_bn3_t2") == (4, 3, 2)
    assert amora_sys.parse_point("amora") is None and amora_sys.parse_point("amora_bv4_bn3") is None
    assert amora_sys.grid_points() == [] and len(amora_sys.grid_points(full=True)) == 27
    full = amora_sys.grid_points(full=True)
    assert full[:4] == [(2, 2, 2), (2, 3, 2), (2, 4, 2), (3, 2, 2)] and full[-1] == (4, 4, 5)  # (T, Bv, Bn) order.
    assert amora_sys.grid_points(t_values=[2, 3]) == [(2, 2, 2), (2, 2, 3)]  # Other axes stay at DEFAULT_POINT.
    assert amora_sys.grid_points(bv_values=[3], full=True) == [(3, bn, t) for t in (2, 3, 5) for bn in (2, 3, 4)]


def test_search_grid_labels_and_report_order(
    prepared_inputs: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(5)
    x, q = rng.standard_normal((20, 4)).astype(np.float32), rng.standard_normal((2, 4)).astype(np.float32)
    inputs = prepared_inputs(x, q, {"q0": {"d1": 1}, "q1": {"d2": 1}}, [f"d{i}" for i in range(20)], ["q0", "q1"])
    binary, root = tmp_path / "amora-harness", tmp_path / "fit"
    binary.write_bytes(b"binary")
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "inputs": str(inputs), "amora_binary": str(binary), "binary_sha256": sha256_file(binary),
    }))  # fmt: skip
    calls: list[tuple[str, ...]] = []

    def fake_run(binary: str, mode: str, max_cpus: int, *flags: str) -> None:
        calls.append(flags)
        ranks = np.tile(np.arange(100, dtype=np.int32) % 20, (2, 1))
        ranks[:, 20:] = -1
        np.save(flags[flags.index("-out") + 1], ranks)

    monkeypatch.setattr(artifact_accuracy, "_run_amora", fake_run)
    assert artifact_accuracy.amora_search(root)["method"] == "amora" and "-bv" not in calls[-1]
    point = artifact_accuracy.amora_search(root, bv=3, iterations=2)
    assert point["method"] == "amora_bv3_bn2_t2" and (point["bv"], point["iterations"]) == (3, 2)
    assert calls[-1][-4:] == ("-bv", "3", "-iterations", "2")
    assert artifact_accuracy.main(["search", "--method", "amora", "--root", str(root), "--amora-grid"]) == 0
    results = root / "results"
    assert len(list(results.glob("amora_bv*_summary.json"))) == 27 and len(calls) == 2 + 27
    assert json.loads((results / "amora_summary.json").read_text())["iterations"] == 5  # (2, 2, 5) is also `amora`.
    assert artifact_accuracy.main(["report", "--root", str(root)]) == 0
    methods = [r["method"] for r in json.loads((root / "report.json").read_text())["results"]]
    assert methods[:3] == ["amora", "amora_bv2_bn2_t2", "amora_bv2_bn3_t2"] and methods[-1] == "amora_bv4_bn4_t5"


@pytest.fixture
def amora_inputs(prepared_inputs: Callable[..., Path]) -> Path:
    """300 unit vectors (D=32) around 3 centers and 2 queries that are perturbed copies of documents 200 and 201.

    Clustered data gives Amora's centroid pruning signal; the targets avoid the first HNSW inserts, whose level-0
    neighbor lists span every partition.
    """
    if not artifact_accuracy.AMORA_HARNESS.is_file():
        pytest.skip("amora-harness not built (python native/build.py --protocols amora)")
    rng = np.random.default_rng(29)
    centers = rng.standard_normal((3, 32))
    x = (centers[np.arange(300) % 3] + 0.5 * rng.standard_normal((300, 32))).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = (x[200:202] + 0.05 * rng.standard_normal((2, 32))).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return prepared_inputs(x, q, {"q0": {"d200": 1}, "q1": {"d201": 1}}, [f"d{i}" for i in range(300)], ["q0", "q1"])


def test_native_fit_search_and_tcp_run_end_to_end(
    amora_inputs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One fit/search thread: multithreaded HNSW construction is nondeterministic, single-threaded is reproducible.
    monkeypatch.setattr(artifact_accuracy, "_resolve_execution_cpuset", lambda threads=16: str(min(os.sched_getaffinity(0))))
    assert artifact_accuracy.main(["prepare", "--inputs", str(amora_inputs), "--method", "amora"]) == 0
    root = artifact_accuracy.cached_fit(amora_inputs, "amora")
    assert root.name.startswith("amora-") and (root / "amora" / "index.hnsw_q8").is_file()
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    assert (cfg["documents"], cfg["dimension"], cfg["clusters"]) == (300, 32, 3)
    summary = artifact_accuracy.amora_search(root)
    ranks = np.load(root / "results" / "amora_ranks.npy")
    assert ranks.shape == (2, 100) and ranks.dtype == np.int32 and ranks.max() < 300
    assert list(ranks[:, 0]) == [200, 201] and summary["R@10"] == 1.0
    assert artifact_accuracy.main(["report", "--root", str(root)]) == 0

    bench_root = tmp_path / "bench"
    plan = ["plan", "--system", "amora", "--documents", "300", "--dimension", "32", "--out", str(bench_root / "plan.json")]
    assert run_main(plan) == 0
    assert run_main(["run", "--plan", str(bench_root / "plan.json"), "--inputs", str(amora_inputs), "--out", str(bench_root)]) == 0
    run_dir = bench_root / "000_amora_t1"
    assert verify_run(run_dir)["records"] == 3
    records = read_records_jsonl(run_dir / "records.jsonl")
    assert [(r.query_index, r.is_warmup) for r in records] == [(0, True), (0, False), (1, False)]
    assert [r.top_ids[0] for r in records if not r.is_warmup] == [200, 201]
    for rec in records:
        assert rec.online_rounds == 11 and rec.offline_rounds == 0 and rec.offline_per_query_ms > 0
        assert rec.client_state_bytes > 0 and rec.server_storage_bytes > 0 and rec.up_bytes > 0 and rec.down_bytes > 0
        assert all(0 <= i < 300 for i in rec.top_ids)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert {*amora_sys.INPUT_FILES, "amora_meta.json"} <= set(manifest["input_digests"])
    assert DEFAULT_BIN_DIR / "amora-harness" == artifact_accuracy.AMORA_HARNESS
    assert aggregate_main([str(run_dir), "--out", str(bench_root / "comparison"), "--wan", "20:100"]) == 0

    # A non-default (Bv, Bn, T) point: plaintext search and the TCP client both take it; 1 + 2T online rounds.
    point = artifact_accuracy.amora_search(root, bv=3, bn=3, iterations=2)
    point_ranks = np.load(root / "results" / "amora_bv3_bn3_t2_ranks.npy")
    assert point["method"] == "amora_bv3_bn3_t2" and point_ranks.shape == (2, 100) and point_ranks.max() < 300
    point_root = tmp_path / "bench_point"
    assert run_main([*plan[:-1], str(point_root / "plan.json"), "--amora-bv", "3", "--amora-bn", "3", "--amora-t", "2"]) == 0
    assert run_main(["run", "--plan", str(point_root / "plan.json"), "--inputs", str(amora_inputs), "--out", str(point_root)]) == 0
    point_records = read_records_jsonl(point_root / "000_amora_t1" / "records.jsonl")
    assert all(r.online_rounds == 5 and all(0 <= i < 300 for i in r.top_ids) for r in point_records)
    assert point_records[0].up_bytes < records[0].up_bytes  # Fewer rounds, less upload.
