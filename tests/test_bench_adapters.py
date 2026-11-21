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

"""Tests for bench.records, bench.systems adapters, bench.hosts, and bench.run."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import bench.run as bench_run
from bench.aggregate import main as aggregate_main
from bench.hosts import (
    _local_env,
    build_command,
    check_host_idle,
    format_cpuset,
    host_snapshot,
    is_local_host,
    load_hosts_config,
    parse_cpuset,
    probe_network,
    resolve_cpuset,
    run,
    run_tcp_pair,
    server_numactl,
)
from bench.jobs import build_job, load_client, load_workload
from bench.records import (
    Record,
    read_records_jsonl,
    validate_records,
    write_records_jsonl,
)
from bench.run import execute_entry, generate_plan, load_plan, run_plan, verify_run
from bench.run import main as run_main
from bench.systems import PalSystemAdapter, get_adapter
from bench.systems import tiptoe as tiptoe_sys
from bench.systems.base import DEFAULT_BIN_DIR, read_jsonl
from experiments import artifact_accuracy
from palette.config import IndexConfig
from palette.indexer import build_index
from palette.metrics import TILE_BYTES, choose_p, compute_index_costs, realized_alpha
from palette.storage import Index
from palette.storage import save as save_index
from tests.conftest import make_synthetic_index

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "logs"


def _make_tiny_index(tmp_path: Path) -> Path:
    out = tmp_path / "tiny_index"
    make_synthetic_index(k=4, p=2, h=8, m_sub=4, n_bits=8, d=8, seed=11, save_dir=out)
    return out


def _run_and_assert_pal_loopback(
    idx: Index,
    idx_dir: Path,
    queries: np.ndarray,
    run_dir: Path,
    *,
    bundle_rows: int | None = None,
    topk: int = 5,
    dtype: str | None = None,
    **plan_kwargs: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    modeled_br = 1 if bundle_rows is None else bundle_rows
    costs = compute_index_costs(idx, bundle_rows=modeled_br, threads=1)
    exp_cost, exp_work = costs["reinspire"], costs["server_work"]["counts"]
    entry = bench_run.build_plan_entry(
        "pal-inspire",
        idx.config.to_dict(),
        threads=1,
        warmups=0,
        repeats=1,
        bundle_rows=bundle_rows,
        **plan_kwargs,
    )
    assert ("bundle_rows" not in entry["config"]) if bundle_rows is None else (entry["config"]["bundle_rows"] == bundle_rows)
    inp: dict[str, Any] = {"index": idx_dir, "queries": queries, "topk": topk}
    if dtype is not None:
        inp["dtype"] = dtype
    execute_entry(entry, run_dir, inputs=inp)

    v_res = verify_run(run_dir)
    assert v_res["valid_schema"] is True and v_res["verified_queries"] == len(queries)
    assert v_res["wire_delta_bytes"] == v_res["storage_delta_bytes"] == v_res["client_state_delta_bytes"] == 0
    job = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))
    job_costs = job["costs"]
    records = read_records_jsonl(run_dir / "records.jsonl")
    assert len(records) == len(queries)
    for rec in records:
        assert (rec.up_bytes, rec.down_bytes) == (job_costs["upload_bytes"], job_costs["download_bytes"])
        assert rec.server_storage_bytes == job_costs["server_storage_bytes"]
        assert rec.client_state_bytes == job_costs["client_state_bytes"]
    s_setup = next(r for r in read_jsonl(run_dir / "server.jsonl") if r.get("type") == "setup")
    assert s_setup["server_storage_bytes"] == job_costs["server_storage_bytes"]
    assert job["bundle_rows"] == modeled_br and s_setup["bundle_rows"] >= 1
    if idx.colors is not None or idx.config.n_probe == 1:
        assert (job_costs["upload_bytes"], job_costs["download_bytes"]) == (
            exp_cost["upload_bytes"],
            exp_cost["download_bytes"],
        )
        assert job_costs["server_storage_bytes"] == exp_cost["server_storage_bytes"] == exp_work["server_storage_bytes"]
        assert s_setup["bundle_rows"] == exp_cost["bundle_rows"]
    if idx.colors is not None:
        assert job_costs["client_state_bytes"] == costs["client_state_bytes"]
    return costs, s_setup


@pytest.mark.parametrize("system_name", ["pal-inspire", "tiptoe", "pacmann", "amora"])
def test_adapter_parse_logs_against_fixtures(system_name: str, tmp_path: Path) -> None:
    adapter = get_adapter(system_name)
    assert adapter.name == system_name
    records = adapter.parse_logs(FIXTURES_DIR / system_name / "server.jsonl", FIXTURES_DIR / system_name / "client.jsonl")
    assert [r.is_warmup for r in records] == [True, False, False]

    validate_records(records, not_applicable=adapter.not_applicable)
    for rec in records:
        for field_name in adapter.not_applicable:
            assert getattr(rec, field_name) is None

    out_jsonl = tmp_path / f"{system_name}_records.jsonl"
    write_records_jsonl(out_jsonl, records)
    assert read_records_jsonl(out_jsonl) == records


def test_not_applicable_validation_rejects_populated_field() -> None:
    adapter = get_adapter("pal-inspire")
    records = adapter.parse_logs(FIXTURES_DIR / "pal-inspire" / "server.jsonl", FIXTURES_DIR / "pal-inspire" / "client.jsonl")
    bad = Record(**{**records[1].__dict__, "one_time_up_bytes": 1024})
    with pytest.raises(ValueError, match="not_applicable"):
        validate_records([bad], not_applicable=adapter.not_applicable)


def test_adapter_prepare_and_commands(tmp_path: Path) -> None:
    adapter = get_adapter("pal-inspire")
    assert isinstance(adapter, PalSystemAdapter)
    idx_dir = _make_tiny_index(tmp_path)
    queries = np.random.default_rng(5).standard_normal((2, 8)).astype(np.float32)
    out_dir = tmp_path / "prep_pal-inspire"
    meta = adapter.prepare({"index": idx_dir, "queries": queries, "topk": 3, "dtype": "fp16"}, out_dir)
    assert (out_dir / "client.pal").exists() and (out_dir / "workload.bin").exists() and meta["format"] == "PALETTE"

    cmd_pair = adapter.commands(out_dir, threads=4, cpus={"server": "0-3", "client": "4"}, bind_addr="127.0.0.1:51234")
    assert any("127.0.0.1:51234" in token for token in cmd_pair.server_argv)
    assert any("127.0.0.1:51234" in token for token in cmd_pair.client_argv)
    assert cmd_pair.server_env == {"PIR_THREAD_CPUS": "0,1,2,3"} and cmd_pair.client_env == {"PIR_ONLINE_CPU": "4"}
    with pytest.raises(ValueError, match="fewer than threads=4"):
        adapter.commands(out_dir, threads=4, cpus={"server": "0-1", "client": "4"})


def test_pal_parse_logs_takes_measured_client_state_and_logged_storage(tmp_path: Path) -> None:
    adapter = get_adapter("pal-inspire")
    s_raw = (FIXTURES_DIR / "pal-inspire" / "server.jsonl").read_text(encoding="utf-8")
    c_raw = (FIXTURES_DIR / "pal-inspire" / "client.jsonl").read_text(encoding="utf-8")
    (tmp_path / "server.jsonl").write_text(s_raw.replace('"rows":[32,32]', '"rows":[10,20]'), encoding="utf-8")
    (tmp_path / "client.jsonl").write_text(c_raw, encoding="utf-8")
    c_setup = next(r for r in read_jsonl(tmp_path / "client.jsonl") if r.get("type") == "setup")
    records = adapter.parse_logs(tmp_path / "server.jsonl", tmp_path / "client.jsonl")
    assert c_setup["client_state_bytes"] == sum(c_setup["client_state"].values())
    assert all(rec.client_state_bytes == c_setup["client_state_bytes"] for rec in records)
    s_setup = next(r for r in read_jsonl(tmp_path / "server.jsonl") if r.get("type") == "setup")
    assert s_setup["server_storage_bytes"] == 64 * int(s_setup["d_row"]) * 2  # [10, 20] -> 32 + 32 SIMD rows
    assert all(rec.server_storage_bytes == s_setup["server_storage_bytes"] for rec in records)
    (tmp_path / "client.jsonl").write_text(c_raw.replace('"client_state_bytes":418304,', ""), encoding="utf-8")
    with pytest.raises(KeyError, match="client_state_bytes"):
        adapter.parse_logs(tmp_path / "server.jsonl", tmp_path / "client.jsonl")


@pytest.fixture
def harness_inputs(prepared_inputs: Callable[..., Path]) -> Path:
    """A ``palette prepare``-style folder: 1024 unit vectors (D=64) and 2 perturbed queries."""
    pytest.importorskip("faiss")
    pytest.importorskip("sklearn")
    if not (artifact_accuracy.TIPTOE_SOURCE / "dim-reduce" / "train_pca.py").is_file():
        pytest.skip("pinned tiptoe source not fetched (python native/build.py --protocols tiptoe)")
    rng = np.random.default_rng(23)
    x = rng.standard_normal((1024, 64)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = (x[:2] + 0.05 * rng.standard_normal((2, 64))).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return prepared_inputs(x, q, {"q0": {"d0": 1}, "q1": {"d1": 1}}, [f"d{i}" for i in range(len(x))], ["q0", "q1"])


def _flag(argv: tuple[str, ...], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_cached_fit_reuses_verifies_and_keys_on_params(harness_inputs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = artifact_accuracy.cached_fit(harness_inputs, "tiptoe", clusters=8)
    assert root.parent == harness_inputs / "fits" and root.name.startswith("tiptoe-")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    assert cfg["tiptoe"]["dimension"] == 64 and cfg["clusters"] == 8 and "not byte-identical" in cfg["fidelity"]
    assert cfg["environment"]["faiss"] == "1.9.0" and cfg["environment"]["device"] in ("cpu", "gpu")
    layout = json.loads((root / "tiptoe" / "layout.json").read_text(encoding="utf-8"))
    assert layout["K"] == 8 and layout["assignments"] > 1024  # Boundary duplication adds ~20%.

    def no_refit(*args: Any, **kwargs: Any) -> Path:
        raise AssertionError("cache hit must not refit")

    monkeypatch.setattr(artifact_accuracy, "fit", no_refit)
    assert artifact_accuracy.cached_fit(harness_inputs, "tiptoe", clusters=8) == root
    monkeypatch.undo()
    other = artifact_accuracy.cached_fit(harness_inputs, "tiptoe", clusters=4)
    assert other != root and other.parent == root.parent
    np.save(root / "tiptoe" / "centroids.npy", np.zeros((8, 64), dtype=np.float32))
    with pytest.raises(ValueError, match="does not match its fit.json"):
        artifact_accuracy.cached_fit(harness_inputs, "tiptoe", clusters=8)
    with pytest.raises(ValueError, match="positive multiple of 8"):
        artifact_accuracy.cached_fit(harness_inputs, "pacmann", dimension=60)
    assert artifact_accuracy.default_tiptoe_clusters(3_213_835) == 1280
    assert artifact_accuracy.default_tiptoe_clusters(1024) == 32
    assert artifact_accuracy.main(["prepare", "--inputs", str(harness_inputs), "--method", "tiptoe", "--clusters", "4"]) == 0
    assert artifact_accuracy.fit_identity(harness_inputs, "tiptoe")["params"]["clusters"] == 32 == round(1024**0.5)
    assert artifact_accuracy.fit_identity(harness_inputs, "tiptoe")["params"]["divisor"] == 1
    manifest_path = harness_inputs / "manifest.json"
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_path.write_text(json.dumps({**orig_manifest, "metadata": {"normalize": False}}), encoding="utf-8")
    try:
        assert artifact_accuracy.fit_identity(harness_inputs, "tiptoe")["params"]["divisor"] == 10
    finally:
        manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="clusters >= 1, got 0"):
        artifact_accuracy.fit_identity(harness_inputs, "tiptoe", clusters=0)


def test_ready_timeout_comes_from_profile_or_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    idx_dir = _make_tiny_index(tmp_path)
    queries = np.random.default_rng(3).standard_normal((2, 8)).astype(np.float32)
    entry = bench_run.build_plan_entry(
        "pal-inspire", {}, documents=1000, dimension=64, bytes_per_doc=8, alpha=1.0, budget_bytes=512 * 1024
    )
    seen: list[float] = []

    class Stop(Exception):
        pass

    def fake_run_tcp_pair(*args: Any, **kwargs: Any) -> None:
        seen.append(kwargs["ready_timeout_s"])
        raise Stop

    monkeypatch.setattr(bench_run, "run_tcp_pair", fake_run_tcp_pair)
    inputs: dict[str, Any] | None = {"index": idx_dir, "queries": queries}
    for override, profile_value in ((None, None), (None, 7), (12.5, 7)):
        hcfg = load_hosts_config()
        hcfg["profiles"]["loopback"].pop("ready_timeout_s", None)
        if profile_value is not None:
            hcfg["profiles"]["loopback"]["ready_timeout_s"] = profile_value
        with pytest.raises(Stop):
            execute_entry(entry, tmp_path / "run", inputs=inputs, hosts_config=hcfg, ready_timeout_s=override)
        inputs = None  # Prepared once.
    assert seen == [bench_run.DEFAULT_READY_TIMEOUT_S, 7.0, 12.5] and bench_run.DEFAULT_READY_TIMEOUT_S == 3600.0


def test_tiptoe_export_artifact_dir_and_commands(harness_inputs: Path, tmp_path: Path) -> None:
    adapter = get_adapter("tiptoe")
    out = tmp_path / "tiptoe_run"
    meta = adapter.prepare({"inputs_dir": str(harness_inputs), "n_clusters": 8, "hint_mb": 1, "warmups": 1}, out)
    data = (out / "tiptoe.bin").read_bytes()
    assert data[:8] == tiptoe_sys.MAGIC == b"TIPTOE\x00\x00" and meta["format"] == "TIPTOE"
    assert tuple(np.frombuffer(data, dtype="<u8", count=4, offset=8)) == (64, 8, 3, 64)
    assert meta["assignments"] > 1024 and meta["hint_mb"] == 1
    again = tmp_path / "tiptoe_again"
    adapter.prepare({"artifact_dir": meta["artifact_dir"], "warmups": 1}, again)
    assert (again / "tiptoe.bin").read_bytes() == data
    with pytest.raises(ValueError, match="repeats must be 1"):
        adapter.prepare({"artifact_dir": meta["artifact_dir"], "repeats": 2}, tmp_path / "rep")
    with pytest.raises(ValueError, match="needs a prepared inputs dir"):
        adapter.prepare({"n_clusters": 8}, tmp_path / "none")
    bad_root = tmp_path / "bad_root"
    shutil.copytree(meta["artifact_dir"], bad_root)
    (bad_root / "results").mkdir()
    np.save(bad_root / "results" / "tiptoe_top100.npy", np.full((2, 100), 10_000, dtype=np.int32))
    with pytest.raises(ValueError, match="routing disagrees"):
        adapter.prepare({"artifact_dir": str(bad_root)}, tmp_path / "bad")

    pair = adapter.commands(out, threads=2, cpus={"server": "0-2", "client": "4"}, bind_addr="127.0.0.1:51234")
    assert pair.server_argv[1:5] == ("-mode", "server", "-listen", "127.0.0.1:51234")
    assert pair.client_argv[1:5] == ("-mode", "client", "-connect", "127.0.0.1:51234")
    assert _flag(pair.server_argv, "-online-cpu") == "0" and _flag(pair.server_argv, "-prep-cpus") == "0,1,2"
    assert _flag(pair.server_argv, "-prep-threads") == "3" and _flag(pair.client_argv, "-online-cpu") == "4"
    assert _flag(pair.client_argv, "-hint-mb") == "1" and pair.server_env == {} == pair.client_env
    t1 = adapter.commands(out, cpus={"server": "1-4,8-11,16-19,24-27,32-35,40-43,48-51,56-59", "client": "60"})
    assert _flag(t1.server_argv, "-online-cpu") == "8" and _flag(t1.server_argv, "-prep-threads") == "32"
    assert _flag(t1.server_argv, "-prep-cpus").split(",")[:5] == ["1", "2", "3", "4", "8"]
    single = adapter.commands(out, cpus={"server": "8", "client": "60"}, prep_threads=4)
    assert _flag(single.server_argv, "-prep-threads") == "1" and "-prep-cpus" not in single.server_argv
    assert adapter.server_cpu_count(1) == 32 and adapter.server_cpu_count(2) == 2
    with pytest.raises(ValueError, match="needs 2 server CPUs"):
        adapter.commands(out, threads=2, cpus={"server": "0", "client": "4"})
    with pytest.raises(ValueError, match="exported for warmups=1"):
        adapter.commands(out, warmups=2)


def test_pacmann_export_and_commands(harness_inputs: Path, tmp_path: Path) -> None:
    if not artifact_accuracy.PACMANN_ACCURACY.is_file():
        pytest.skip("pacmann-accuracy not built")
    adapter = get_adapter("pacmann")
    out = tmp_path / "pacmann_run"
    adapter.prepare({"inputs_dir": str(harness_inputs), "warmups": 1}, out)
    assert (out / "pacmann_docs.npy").is_symlink() and (out / "pacmann_graph.npy").is_symlink()
    docs, qs, graph = np.load(out / "pacmann_docs.npy"), np.load(out / "pacmann_queries.npy"), np.load(out / "pacmann_graph.npy")
    assert docs.dtype == qs.dtype == np.float64 and docs.shape == (1024, 64) and qs.shape == (3, 64)
    assert graph.dtype == np.int32 and graph.shape == (1024, 32) and graph.min() >= 0 and graph.max() < 1024
    client = (out / "pacmann_client.bin").read_bytes()
    assert client[:8] == b"PACMANN\x00" and tuple(np.frombuffer(client, "<u8", 3, 8)) == (3, 64, 64)
    np.testing.assert_array_equal(qs[0], qs[1])

    pair = adapter.commands(out, threads=4, cpus={"server": "7", "client": "4"}, bind_addr="127.0.0.1:51234")
    assert _flag(pair.server_argv, "-n") == "1024" and _flag(pair.server_argv, "-repeats") == "2"
    assert _flag(pair.server_argv, "-d") == "64" == _flag(pair.client_argv, "-d")
    assert _flag(pair.server_argv, "-online-cpu") == "7" and "-query" not in pair.server_argv
    assert _flag(pair.client_argv, "-query").endswith("pacmann_queries.npy")
    assert _flag(pair.client_argv, "-client").endswith("pacmann_client.bin")
    assert adapter.server_cpu_count(4) == 1


def test_pacmann_steps_meta_and_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import bench.systems.fitted as fitted_mod
    from bench.systems import pacmann as pacmann_sys

    assert pacmann_sys.steps_label(16) == "pacmann_h16" and pacmann_sys.parse_steps("pacmann_h16") == 16
    assert pacmann_sys.parse_steps("pacmann") is None and pacmann_sys.parse_steps("pacmann_h0") is None
    adapter = get_adapter("pacmann")
    meta = {"documents": 1024, "dimensions": 64, "queries": 2, "warmups": 1, "repeats": 1}
    out = tmp_path / "default"
    out.mkdir()
    (out / "pacmann_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    pair = adapter.commands(out, cpus={"server": "7", "client": "4"})
    assert "-steps" not in pair.server_argv and "-steps" not in pair.client_argv
    hops = tmp_path / "h16"
    hops.mkdir()
    (hops / "pacmann_meta.json").write_text(json.dumps({**meta, "steps": 16}), encoding="utf-8")
    pair = adapter.commands(hops, cpus={"server": "7", "client": "4"})
    assert _flag(pair.server_argv, "-steps") == "16" == _flag(pair.client_argv, "-steps")

    captured: dict[str, Any] = {}
    monkeypatch.setattr(fitted_mod, "prepare", lambda name, inputs, out_p, export, **kw: captured.update(kw) or {})
    adapter.prepare({"artifact_dir": "x"}, tmp_path / "p0")
    assert "steps" not in captured
    adapter.prepare({"artifact_dir": "x", "steps": "24"}, tmp_path / "p1")
    assert captured["steps"] == 24


def test_readme_flow_runs_tiptoe_and_pacmann_end_to_end(harness_inputs: Path, tmp_path: Path) -> None:
    binaries = [DEFAULT_BIN_DIR / f"{s}-harness" for s in ("tiptoe", "pacmann")] + [artifact_accuracy.PACMANN_ACCURACY]
    if not all(b.is_file() for b in binaries):
        pytest.skip("tiptoe/pacmann harnesses not built")
    root = tmp_path / "bench_root"
    plan = ["plan", "--system", "tiptoe", "--system", "pacmann", "--documents", "1024", "--dimension", "64"]
    assert run_main([*plan, "--tiptoe-clusters", "8", "--tiptoe-hint-mb", "1", "--out", str(root / "plan.json")]) == 0
    assert run_main(["run", "--plan", str(root / "plan.json"), "--inputs", str(harness_inputs), "--out", str(root)]) == 0
    runs = [root / "000_tiptoe_t1", root / "001_pacmann_t1"]
    for run_dir in runs:
        assert verify_run(run_dir)["records"] == 3
        records = read_records_jsonl(run_dir / "records.jsonl")
        assert [(r.query_index, r.is_warmup) for r in records] == [(0, True), (0, False), (1, False)]
        assert [r.top_ids[0] for r in records if not r.is_warmup] == [0, 1]
    assert aggregate_main([*map(str, runs), "--out", str(root / "comparison"), "--wan", "20:100"]) == 0
    with pytest.raises(ValueError, match="needs a prepared inputs dir"):
        run_plan(bench_run.load_plan(root / "plan.json")[:1], tmp_path / "raw", vectors=np.zeros((1024, 64)), queries=np.zeros((2, 64)))


def test_hosts_cpuset_execution_and_probe() -> None:
    cfg = load_hosts_config()
    assert "profiles" in cfg and "default_profile" in cfg
    assert parse_cpuset("0-3,6") == (0, 1, 2, 3, 6) and format_cpuset([3, 1, 2, 0, 6]) == "0-3,6"
    expected_thread_cpusets = {
        1: "8", 2: "8,40", 4: "8,24,40,56", 8: "1,8,16,24,32,40,48,56",
        16: "1-2,8-9,16-17,24-25,32-33,40-41,48-49,56-57",
        32: "1-4,8-11,16-19,24-27,32-35,40-43,48-51,56-59",
    }
    for t, want in expected_thread_cpusets.items():
        got = resolve_cpuset(t, role="server", profile="loopback", config=cfg)
        assert got == want and len(parse_cpuset(got)) == t and 0 not in parse_cpuset(got)
    assert resolve_cpuset(1, role="client", profile="loopback", config=cfg) == "60"
    assert set(parse_cpuset(expected_thread_cpusets[32])).isdisjoint(parse_cpuset(cfg["client_cpuset"]))
    assert is_local_host(None) and is_local_host("127.0.0.1") and is_local_host("localhost")
    assert not is_local_host("remote-bench.example.internal")

    remote_cmd = build_command(["echo", "ok"], host="10.0.0.2", cpuset="0-1", use_taskset=True)
    assert remote_cmd[0] == "ssh" and "taskset -c 0-1" in remote_cmd[-1]
    assert run([sys.executable, "-c", "print('hello-bench')"]).stdout.strip() == "hello-bench"
    assert host_snapshot()["logical_cpus"] >= 1
    assert check_host_idle(sample_seconds=0.05, max_busy_fraction=1.0, enforce=False)["idle"] is True
    net = probe_network(count=2, payload_bytes=4096)
    assert net["rtt_ms"] >= 0.0 and net["bw_mbps"] > 0.0


def test_xeon8276_8s_profile_and_single_thread_numactl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_hosts_config()
    prof = cfg["profiles"]["xeon8276_8s"]
    srv32 = parse_cpuset(resolve_cpuset(32, role="server", profile="xeon8276_8s", config=cfg))
    assert srv32 == parse_cpuset(prof["server_cpuset"]) and len(srv32) == 32 and 0 not in srv32 and 8 in srv32
    assert resolve_cpuset(1, role="server", profile="xeon8276_8s", config=cfg) == "8"
    assert set(srv32).isdisjoint(parse_cpuset(prof["client_cpuset"]))
    for t in (2, 4, 8, 16):
        got = parse_cpuset(resolve_cpuset(t, role="server", profile="xeon8276_8s", config=cfg))
        assert len(got) == t and set(got) <= set(srv32)
    for node, cpus in ((0, "0-55"), (1, "56-111"), (2, "")):
        (tmp_path / f"node{node}").mkdir()
        (tmp_path / f"node{node}" / "cpulist").write_text(cpus + "\n")
    monkeypatch.setattr("bench.hosts.shutil.which", lambda name: f"/usr/bin/{name}")
    assert server_numactl(threads=1, online=8, node_root=tmp_path) == ["numactl", "--preferred=0"]
    assert server_numactl(threads=1, online=57, node_root=tmp_path) == ["numactl", "--preferred=1"]
    assert server_numactl(threads=32, online=8, node_root=tmp_path) == []
    with pytest.raises(ValueError, match="no NUMA node"):
        server_numactl(threads=1, online=200, node_root=tmp_path)
    assert build_command(["srv"], cpuset="8", use_taskset=True, numa=["numactl", "--preferred=0"]) == [
        "taskset", "-c", "8", "numactl", "--preferred=0", "srv"
    ]


def test_execute_entry_single_thread_numactl_prefix_and_remote_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    node_root = tmp_path / "nodes"
    (node_root / "node0").mkdir(parents=True)
    (node_root / "node0/cpulist").write_text("8\n")
    monkeypatch.setattr("bench.run.server_numactl", lambda **kw: server_numactl(**kw, node_root=node_root))
    cfg = load_hosts_config()
    entry = {"system": "pal-inspire", "config": {}, "geometry": {}, "threads": 1, "profile": "loopback"}
    manifest = execute_entry(entry, tmp_path / "local", dry_run=True, hosts_config=cfg)["manifest"]
    assert manifest["server_numactl"][0] == "numactl" and manifest["server_numactl"][1].startswith("--preferred=")
    assert "server_numactl" not in execute_entry({**entry, "threads": 2}, tmp_path / "t2", dry_run=True, hosts_config=cfg)["manifest"]
    remote = {**cfg, "profiles": {**cfg["profiles"], "loopback": {**cfg["profiles"]["loopback"], "server_host": "fakehost"}}}
    with pytest.raises(ValueError, match="threads=1 entries need a local server host"):
        execute_entry(entry, tmp_path / "remote", dry_run=True, hosts_config=remote)


def test_run_cli_plan_dry_run_and_verify(tmp_path: Path) -> None:
    idx_dir = _make_tiny_index(tmp_path)
    queries = np.random.default_rng(19).standard_normal((2, 8)).astype(np.float32)

    plan_path = tmp_path / "plan.json"
    rc = run_main([
        "plan", "--system", "pal-inspire", "--documents", "1000", "--dimension", "64",
        "--bytes-per-doc", "8", "--alpha", "1", "--budget-bytes", str(512 * 1024),
        "--threads", "2", "--dtype", "fp16", "--out", str(plan_path),
    ])
    assert rc == 0
    entries = load_plan(plan_path)
    assert len(entries) == 1 and entries[0]["system"] == "pal-inspire"

    run_dir = tmp_path / "single_run"
    execute_entry(entries[0], run_dir, inputs={"index": idx_dir, "queries": queries}, dry_run=True)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["system"] == "pal-inspire" and {"client.pal", "workload.bin"} <= set(manifest["input_digests"])

    runs_dir = tmp_path / "runs"
    assert run_main(["run", "--plan", str(plan_path), "--out", str(runs_dir), "--dry-run"]) == 0
    assert (runs_dir / "000_pal-inspire_t2" / "manifest.json").exists()

    ver_dir = tmp_path / "ver_tiptoe"
    shutil.copytree(FIXTURES_DIR / "tiptoe", ver_dir)
    v_res = verify_run(ver_dir, system="tiptoe")
    assert v_res["valid_schema"] is True and v_res["records"] == 3


def test_run_plan_prepares_each_entry_from_its_plan_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((64, 8)).astype(np.float32)
    queries = rng.standard_normal((2, 8)).astype(np.float32)
    plan = generate_plan(["pal-inspire"], budgets_bytes=(8250, 8400), alphas=(1.0,), documents=64, dimension=8)
    assert len({e["config"]["n_clusters"] for e in plan}) == 2
    built: list[IndexConfig] = []
    real_build = bench_run.build_index
    monkeypatch.setattr(bench_run, "build_index", lambda v, cfg: built.append(cfg) or real_build(v, cfg))
    run_plan(plan, tmp_path / "runs", vectors=vectors, queries=queries, topk=3, dry_run=True)
    assert len(built) == 2
    for i, entry in enumerate(plan):
        run_dir = tmp_path / "runs" / f"{i:03d}_{entry['system']}_t1"
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        assert {"client.pal", "workload.bin"} <= set(manifest["input_digests"])
        client, cfg = load_client(run_dir / "client.pal"), entry["config"]
        assert (client.k, client.h, client.msub) == (cfg["n_clusters"], min(cfg["max_cluster_size"], 64), cfg["m_subvectors"])
        assert client.q == 2 and client.topk == 3

    with pytest.raises(ValueError, match="do not match plan"):
        run_plan(plan, tmp_path / "bad", vectors=vectors[:, :4], queries=queries[:, :4], dry_run=True)
    with pytest.raises(ValueError, match="lacks client.pal, workload.bin"):
        execute_entry(plan[0], tmp_path / "unprepared")


def test_plan_geometry_alpha_invariants_and_infeasible_skip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mib = 1 << 20
    entries = generate_plan(
        ["pal-inspire"], budgets_bytes=(256 * 1024, mib, 2 * mib, 16 * mib), documents=3_213_835, dimension=384
    )
    assert "skipping infeasible point" in capsys.readouterr().err
    assert [e["config"]["n_probe"] for e in entries] == [5, 13, 129]
    for entry in entries:
        cfg, geo = entry["config"], entry["geometry"]
        k, p = cfg["n_clusters"], cfg["n_probe"]
        assert cfg["m_subvectors"] == 48 and p == choose_p(3_213_835, k, 1.0)
        assert (geo["alpha"], geo["rho"], geo["alpha_feasible"]) == (1.0, 2.0, True)
        assert geo["alpha_hat"] == realized_alpha(3_213_835, p, cfg["max_cluster_size"])
        assert cfg["coloring"] == "localsearch" and cfg["num_colors"] == p
        IndexConfig(**{key: val for key, val in cfg.items() if key in bench_run._INDEX_CONFIG_FIELDS})

    plan_path = tmp_path / "multi_plan.json"
    rc = run_main([
        "plan", "--system", "pal-inspire", "--documents", "100000", "--dimension", "768",
        "--bytes-per-doc", "48", "--bytes-per-doc", "96", "--alpha", "1", "--alpha", "2",
        "--budget-bytes", str(mib), "--opq-dim", "384", "--rho", "1.5", "--dtype", "fp16", "--out", str(plan_path),
    ])
    assert rc == 0
    swept = load_plan(plan_path)
    assert len(swept) == 4 and {e["config"]["m_subvectors"] for e in swept} == {48, 96}
    assert {e["geometry"]["alpha"] for e in swept} == {1.0, 2.0}
    assert all(e["config"]["opq_dim"] == 384 and e["geometry"]["rho"] == 1.5 for e in swept)

    p1_entries = generate_plan(
        ["pal-inspire"], budgets_bytes=(850 * 1024,), bytes_per_doc_list=(96,),
        alphas=(0.5,), documents=100_000, dimension=768,
    )
    assert p1_entries[0]["config"]["n_probe"] == 1 and p1_entries[0]["geometry"]["alpha_feasible"] is False
    assert p1_entries[0]["config"]["coloring"] == "off" and p1_entries[0]["config"]["num_colors"] is None

    with pytest.raises(ValueError, match="no feasible geometry points in plan"):
        generate_plan(["pal-inspire"], budgets_bytes=(1024,), documents=100_000, dimension=768)


def test_verify_run_requires_pal_job_json(tmp_path: Path) -> None:
    for name in ("server.jsonl", "client.jsonl"):
        (tmp_path / name).write_text((FIXTURES_DIR / "pal-inspire" / name).read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="missing job.json"):
        verify_run(tmp_path, system="pal-inspire")


def test_pal_multithread_env_verification_and_native_scaling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PIR_ONLINE_CPU", "9")
    srv_merged = _local_env({"PIR_THREAD_CPUS": "0,1"})
    assert srv_merged is not None and srv_merged["PIR_THREAD_CPUS"] == "0,1" and "PIR_ONLINE_CPU" not in srv_merged

    monkeypatch.setenv("PIR_THREAD_CPUS", "0,1,2,3")
    cli_merged = _local_env({"PIR_ONLINE_CPU": "16"})
    assert cli_merged is not None and cli_merged["PIR_ONLINE_CPU"] == "16" and "PIR_THREAD_CPUS" not in cli_merged
    monkeypatch.delenv("PIR_THREAD_CPUS", raising=False)
    monkeypatch.delenv("PIR_ONLINE_CPU", raising=False)

    idx_dir = _make_tiny_index(tmp_path)
    mismatch_dir = tmp_path / "mismatch_run"
    build_job(idx_dir, np.random.default_rng(7).standard_normal((2, 8)).astype(np.float32), mismatch_dir, topk=2)
    for name in ("server.jsonl", "client.jsonl"):
        (mismatch_dir / name).write_text((FIXTURES_DIR / "pal-inspire" / name).read_text(encoding="utf-8"), encoding="utf-8")
    (mismatch_dir / "manifest.json").write_text(
        json.dumps({"system": "pal-inspire", "threads": 4, "profile": "loopback", "config": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="online_threads=1 != requested threads=4"):
        verify_run(mismatch_dir)

    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    rng = np.random.default_rng(0)
    plan = generate_plan(
        ["pal-inspire"], budgets_bytes=(64 * 1024,), bytes_per_doc_list=(4,), alphas=(4.0,),
        threads_list=(1, 2, 4), documents=128, dimension=16, warmups=1, repeats=1,
    )
    runs_out = tmp_path / "native_mt"
    run_plan(
        plan, runs_out,
        vectors=rng.standard_normal((128, 16)).astype(np.float32),
        queries=rng.standard_normal((2, 16)).astype(np.float32),
        topk=3,
    )
    for i, t in enumerate((1, 2, 4)):
        rdir = runs_out / f"{i:03d}_pal-inspire_t{t}"
        s_setup = next(r for r in read_jsonl(rdir / "server.jsonl") if r.get("type") == "setup")
        assert s_setup["online_threads"] == t
        assert s_setup["online_cpus"] == list(parse_cpuset(resolve_cpuset(t, role="server", profile="loopback")))
        v = verify_run(rdir)
        assert v["valid_schema"] is True and v["verified_queries"] == 2

    # Sub-tile cells (H * B < 4096 B) pack several colors' LWE responses into one ring ciphertext.
    for h_sub in (41, 20):
        idx_sub_dir = tmp_path / f"subtile_idx_h{h_sub}"
        idx_sub = make_synthetic_index(
            k=20, p=5, h=h_sub, m_sub=48, n_bits=8, d=48, dtype="int8", seed=h_sub, save_dir=idx_sub_dir
        )
        q_sub = rng.standard_normal((2, 48)).astype(np.float32)
        run_dir = tmp_path / f"subtile_inspire_h{h_sub}"
        costs_sub, s_setup = _run_and_assert_pal_loopback(idx_sub, idx_sub_dir, q_sub, run_dir, dtype="int8")
        rein_cost = costs_sub["reinspire"]
        assert s_setup["responses"] == rein_cost["response_ciphertexts"] < 5
        rein_q = next(r for r in read_jsonl(run_dir / "server.jsonl") if r.get("type") == "query")
        assert (rein_q["upload_bytes"], rein_q["download_bytes"]) == (rein_cost["upload_bytes"], rein_cost["download_bytes"])


# Fake TCP-pair server: argv = LOG MODE GO PIDFILE.
_FAKE_SERVER = r"""
import json, os, sys, time
log_path, mode, go, pidfile = sys.argv[1:5]
open(pidfile, "w").write(str(os.getpid()))
if mode == "crash":
    sys.stderr.write("panic: bad workload\n"); sys.exit(3)
if mode == "never_ready":
    time.sleep(60)
log = open(log_path, "w")
log.write(json.dumps({"type": "setup", "online_threads": 1, "pad": "x" * 64}) + "\n")
log.write(json.dumps({"type": "ready", "listen_addr": "127.0.0.1:1"}) + "\n"); log.flush()
print(json.dumps({"type": "ready"}), flush=True)
sys.stderr.write("warning: server chatter\n"); sys.stderr.flush()
while not os.path.exists(go):
    time.sleep(0.01)
log.write(json.dumps({"type": "query", "server_ms": 1.0}) + "\n"); log.flush()
if mode == "hang":
    time.sleep(60)
sys.exit(5 if mode == "fail_after" else 0)
"""


def _wait_no_process(marker: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        alive = []
        for proc in Path("/proc").iterdir():
            try:
                if proc.name.isdigit() and marker.encode() in (proc / "cmdline").read_bytes():
                    alive.append(proc.name)
            except OSError:
                continue
        if not alive:
            return
        assert time.monotonic() < deadline, f"processes still running with {marker!r}: {alive}"
        time.sleep(0.1)


@pytest.mark.parametrize(
    ("mode", "client_rc", "error"),
    [
        ("ok", 0, None),
        ("crash", 0, r"server exited with code 3 before ready(.|\n)*panic: bad workload"),
        ("never_ready", 0, "server not ready within 0.5s"),
        ("ok", 2, r"client exited with code 2(.|\n)*client chatter"),
        ("fail_after", 0, r"server exited with code 5(.|\n)*warning: server chatter"),
        ("hang", 0, "server still running 0.5s after the client exited"),
    ],
)
def test_run_tcp_pair_failures_raise_and_logs_stay_separate(
    tmp_path: Path, mode: str, client_rc: int, error: str | None
) -> None:
    server_log, client_log = tmp_path / "server.jsonl", tmp_path / "client.jsonl"
    go, pidfile = tmp_path / "go", tmp_path / "server.pid"
    server_log.write_text('{"type": "ready"}\n', encoding="utf-8")
    client_code = (
        f"import sys; open({str(client_log)!r}, 'w').write('{{\"type\": \"setup\"}}\\n'); "
        f"print('client chatter'); open({str(go)!r}, 'w'); sys.exit({client_rc})"
    )
    kwargs: dict[str, Any] = {
        "server_log": server_log, "client_log": client_log, "ready_text": '"type": "ready"',
        "ready_timeout_s": 0.5 if mode == "never_ready" else 30.0,
        "done_timeout_s": 0.5 if mode == "hang" else 30.0,
    }
    server_argv = [sys.executable, "-c", _FAKE_SERVER, str(server_log), mode, str(go), str(pidfile)]
    client_argv = [sys.executable, "-c", client_code]
    if error is None:
        res = run_tcp_pair(server_argv, client_argv, **kwargs)
        assert res["server_returncode"] == 0 and res["client_returncode"] == 0
        assert [r["type"] for r in read_jsonl(server_log)] == ["setup", "ready", "query"]
        assert "warning: server chatter" in Path(res["server_out"]).read_text(encoding="utf-8")
        assert Path(res["server_out"]).name == "server.out.log"
        assert "client chatter" in (tmp_path / "client.out.log").read_text(encoding="utf-8")
        assert [r["type"] for r in read_jsonl(client_log)] == ["setup"]
    else:
        with pytest.raises(RuntimeError, match=error):
            run_tcp_pair(server_argv, client_argv, **kwargs)
        if mode in ("crash", "never_ready"):
            assert not go.exists(), "client must not run before the server is ready"
    _wait_no_process(str(pidfile))


def _fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "fake_ssh_bin"
    bin_dir.mkdir()
    ssh = bin_dir / "ssh"
    ssh.write_text('#!/bin/sh\nwhile [ "$1" = "-o" ]; do shift 2; done\nshift\nexec sh -c "$*"\n', encoding="utf-8")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize(("mode", "client_rc", "error"), [("ok", 0, None), ("ok", 2, "client exited"), ("hang", 0, "still running")])
def test_run_tcp_pair_remote_mirrors_pulls_logs_and_kills_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, client_rc: int, error: str | None
) -> None:
    _fake_ssh(tmp_path, monkeypatch)
    remote, local = tmp_path / "remote", tmp_path / "local"
    remote.mkdir()
    r_srv, r_cli, go, pidfile = remote / "server.jsonl", remote / "client.jsonl", remote / "go", remote / "fake.pid"
    client_code = (
        f"import sys; open({str(r_cli)!r}, 'w').write('{{\"type\": \"setup\"}}\\n'); "
        f"print('client chatter'); open({str(go)!r}, 'w'); sys.exit({client_rc})"
    )
    kwargs: dict[str, Any] = {
        "server_log": local / "server.jsonl", "client_log": local / "client.jsonl",
        "server_host": "fakehost", "client_host": "fakehost",
        "server_remote_log": str(r_srv), "client_remote_log": str(r_cli),
        "ready_text": '"type": "ready"', "done_timeout_s": 0.5 if mode == "hang" else 30.0,
    }
    server_argv = [sys.executable, "-c", _FAKE_SERVER, str(r_srv), mode, str(go), str(pidfile)]
    client_argv = [sys.executable, "-c", client_code]
    if error is None:
        res = run_tcp_pair(server_argv, client_argv, **kwargs)
        assert res["server_returncode"] == 0
        assert (local / "server.jsonl").read_text(encoding="utf-8") == r_srv.read_text(encoding="utf-8")
        assert [r["type"] for r in read_jsonl(local / "server.jsonl")] == ["setup", "ready", "query"]
        assert [r["type"] for r in read_jsonl(local / "client.jsonl")] == ["setup"]
        assert "warning: server chatter" in (local / "server.out.log").read_text(encoding="utf-8")
        assert "client chatter" in (local / "client.out.log").read_text(encoding="utf-8")
    else:
        with pytest.raises(RuntimeError, match=error):
            run_tcp_pair(server_argv, client_argv, **kwargs)
    _wait_no_process(str(pidfile))
    assert not Path(f"{r_srv}.pid").exists()
    with pytest.raises(ValueError, match="server_remote_log is required"):
        run_tcp_pair(server_argv, client_argv, **{**kwargs, "server_remote_log": None})


def test_execute_entry_stages_and_runs_remote_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    _fake_ssh(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    plan = generate_plan(
        ["pal-inspire"], budgets_bytes=(64 * 1024,), bytes_per_doc_list=(4,),
        alphas=(4.0,), threads_list=(2,), documents=128, dimension=16,
    )
    run_dir = tmp_path / "runs" / "000_pal-inspire_t2"
    bench_run.prepare_plan(
        plan, [run_dir], rng.standard_normal((128, 16)).astype(np.float32), rng.standard_normal((2, 16)).astype(np.float32), topk=3
    )
    remote_root = tmp_path / "remote_root"
    hcfg = {
        "default_profile": "remote",
        "profiles": {
            "remote": {
                "server_host": "fakehost", "client_host": None, "bind_addr": "127.0.0.1:50197",
                "remote_root": str(remote_root), "server_cpuset": "0-1", "client_cpuset": "2",
            }
        },
    }
    with pytest.raises(ValueError, match="remote_root"):
        execute_entry({**plan[0], "profile": "remote"}, run_dir, hosts_config={
            **hcfg, "profiles": {"remote": {**hcfg["profiles"]["remote"], "remote_root": None}}
        })
    execute_entry({**plan[0], "profile": "remote"}, run_dir, hosts_config=hcfg)
    staged = remote_root / run_dir.name
    assert (staged / "workload.bin").is_file() and (remote_root / "bin" / "pal-inspire-server").is_file()
    assert not (remote_root / "bin" / "pal-inspire-client").exists()
    s_setup = next(r for r in read_jsonl(run_dir / "server.jsonl") if r.get("type") == "setup")
    assert s_setup["online_threads"] == 2
    assert (run_dir / "server.jsonl").read_text(encoding="utf-8") == (staged / "server.jsonl").read_text(encoding="utf-8")
    assert verify_run(run_dir)["verified_queries"] == 2


def test_run_tcp_pair_remote_client_timeout_kills_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_ssh(tmp_path, monkeypatch)
    remote, go = tmp_path / "remote", tmp_path / "remote" / "go"
    remote.mkdir()
    r_srv, r_cli, srv_pid, cli_pid = remote / "server.jsonl", remote / "client.jsonl", remote / "s.pid", remote / "c.pid"
    client_code = f"import os, time; open({str(cli_pid)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    with pytest.raises(RuntimeError, match="client timed out after 1.0s"):
        run_tcp_pair(
            [sys.executable, "-c", _FAKE_SERVER, str(r_srv), "ok", str(go), str(srv_pid)],
            [sys.executable, "-c", client_code],
            server_log=tmp_path / "local" / "server.jsonl", client_log=tmp_path / "local" / "client.jsonl",
            server_host="fakehost", client_host="fakehost",
            server_remote_log=str(r_srv), client_remote_log=str(r_cli),
            ready_text='"type": "ready"', client_timeout_s=1.0,
        )
    for marker in (str(srv_pid), str(cli_pid)):
        _wait_no_process(marker)
    assert not Path(f"{r_cli}.pid").exists() and not Path(f"{r_srv}.pid").exists()


def test_bundle_rows_commands_plan_and_dry_run(tmp_path: Path) -> None:
    from experiments import timing as exp_timing

    inspire = get_adapter("pal-inspire")
    assert isinstance(inspire, PalSystemAdapter)

    cmd_default = inspire.commands(tmp_path)
    assert "--bundle-rows" not in cmd_default.server_argv and "--bundle-rows" not in cmd_default.client_argv
    for br in (0, 1, 2):
        cmd_br = inspire.commands(tmp_path, bundle_rows=br)
        assert cmd_br.server_argv[-2:] == cmd_br.client_argv[-2:] == ("--bundle-rows", str(br))

    for bad_br in (-1, True, False, 1.5, "2"):
        with pytest.raises(ValueError, match="bundle_rows must be an integer >= 0"):
            inspire.commands(tmp_path, bundle_rows=bad_br)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bundle_rows must be an integer >= 0"):
            bench_run.build_plan_entry("pal-inspire", {}, bundle_rows=bad_br)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bundle_rows must be an integer >= 0"):
            bench_run.build_plan_entry("pal-inspire", {"bundle_rows": bad_br})

    for br in (0, 1, 2):
        for kw in ({"bundle_rows": br}, {}):
            with pytest.raises(ValueError, match="bundle_rows is only supported for pal-inspire"):
                bench_run.build_plan_entry("tiptoe", {"bundle_rows": br} if not kw else {}, **kw)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bundle_rows is only supported for pal-inspire"):
            generate_plan(["tiptoe"], bundle_rows=br)

    for sys_name in ("pal-inspire", "tiptoe", "pacmann", "amora"):
        for cfg_in in ({}, {"bundle_rows": None}):
            e = bench_run.build_plan_entry(sys_name, cfg_in, documents=1024, dimension=64, bytes_per_doc=8)
            assert "bundle_rows" not in e["config"]

    assert bench_run.build_plan_entry(
        "pal-inspire", {"bundle_rows": 2}, documents=1024, dimension=64, bytes_per_doc=8, bundle_rows=0
    )["config"]["bundle_rows"] == 0
    assert bench_run.build_plan_entry(
        "pal-inspire", {}, documents=1024, dimension=64, bytes_per_doc=8, bundle_rows=1
    )["config"]["bundle_rows"] == 1

    base_plan_args = [
        "plan", "--system", "pal-inspire", "--documents", "100000", "--dimension", "128",
        "--bytes-per-doc", "16", "--alpha", "0.0625", "--budget-bytes", str(512 * 1024),
    ]
    for cli_br in (None, 0, 2):
        plan_path = tmp_path / f"tall_plan_{cli_br}.json"
        extra = [] if cli_br is None else ["--bundle-rows", str(cli_br)]
        assert run_main([*base_plan_args, *extra, "--out", str(plan_path)]) == 0
        (e_inspire,) = load_plan(plan_path)
        res = execute_entry(e_inspire, tmp_path / f"dry_inspire_{cli_br}", dry_run=True)
        if cli_br is None:
            assert "bundle_rows" not in e_inspire["config"]
            assert "--bundle-rows" not in res["commands"].server_argv and "--bundle-rows" not in res["commands"].client_argv
        else:
            assert e_inspire["config"]["bundle_rows"] == cli_br and e_inspire["config"]["n_probe"] == 3
            assert res["commands"].server_argv[-2:] == res["commands"].client_argv[-2:] == ("--bundle-rows", str(cli_br))

    geo = exp_timing.plan_grid(documents=100_000, dimension=128, bytes_per_doc=(16,), budgets_mib=(0.5,), alphas=(0.0625,))[0]
    assert "bundle_rows" not in exp_timing._pal_entry(1, geo, geo.index_config().to_dict(), "loopback", 100_000, 128)["config"]
    for br in (0, 1, 2):
        assert exp_timing._pal_entry(1, geo, geo.index_config().to_dict(), "loopback", 100_000, 128, bundle_rows=br)["config"]["bundle_rows"] == br
    for bad_br in (-1, True):
        with pytest.raises(ValueError, match="bundle_rows must be an integer >= 0"):
            exp_timing.run_palette(
                tmp_path / "t_out_bad", [geo], inputs_dir=tmp_path, cache_dir=tmp_path, bundle_rows=bad_br, dry_run=True
            )


@pytest.mark.parametrize(("k", "p", "coloring"), [(2560, 1, "off"), (8192, 2, "equitable")])
def test_pal_tall_color_end_to_end_loopback(tmp_path: Path, k: int, p: int, coloring: str) -> None:
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    idx_dir = tmp_path / f"tall_idx_k{k}_p{p}"
    idx = make_synthetic_index(k=k, p=p, h=4, m_sub=8, d=16, coloring=coloring, seed=17 + k, save_dir=idx_dir)
    queries = np.random.default_rng(17 + k).standard_normal((2, 16)).astype(np.float32)

    for bundle_rows in (None, 0, 2):
        _, s_setup = _run_and_assert_pal_loopback(
            idx, idx_dir, queries, tmp_path / f"run_k{k}_p{p}_b{bundle_rows}", bundle_rows=bundle_rows, dtype="fp32"
        )
        assert (s_setup["bundle_rows"] > 1) if bundle_rows == 0 else (s_setup["bundle_rows"] == (1 if bundle_rows is None else bundle_rows))


@pytest.mark.parametrize(("dtype", "opq_dim"), [("fp32", None), ("fp16", 8), ("int8", 8), ("int8", None)])
def test_pal_live_client_state_is_measured_and_equals_model(tmp_path: Path, dtype: str, opq_dim: int | None) -> None:
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    x = np.random.default_rng(5).standard_normal((600, 16)).astype(np.float32)
    cfg = IndexConfig(
        metric="ip", n_clusters=12, max_cluster_size=80, n_probe=3, coloring="equitable",
        num_colors=3, m_subvectors=4, n_bits=8, opq_dim=opq_dim, dtype=dtype, seed=0,  # type: ignore[arg-type]
    )
    idx = build_index(x, cfg)
    idx_dir, run_dir = tmp_path / "idx", tmp_path / "run"
    save_index(idx_dir, idx)
    costs, _ = _run_and_assert_pal_loopback(
        idx, idx_dir, x[:2] + 0.1, run_dir, documents=600, dimension=16, bytes_per_doc=4
    )
    c_setup = next(r for r in read_jsonl(run_dir / "client.jsonl") if r.get("type") == "setup")
    want = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))["costs"]["client_state_bytes"]
    assert c_setup["client_state_bytes"] == sum(c_setup["client_state"].values()) == want == costs["client_state_bytes"]


def test_pal_uncolored_multi_probe_job_has_zero_byte_delta_loopback(tmp_path: Path) -> None:
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    idx_dir = tmp_path / "idx"
    idx = make_synthetic_index(k=30, p=3, h=4, m_sub=8, d=16, metric="l2", coloring="off", seed=23, save_dir=idx_dir)
    queries = np.random.default_rng(23).standard_normal((2, 16)).astype(np.float32)
    for bundle_rows in (None, 0, 2):
        run_dir = tmp_path / f"run_b{bundle_rows}"
        _run_and_assert_pal_loopback(idx, idx_dir, queries, run_dir, bundle_rows=bundle_rows, dtype="fp32")
        job = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))
        assert job["rows_per_color"] == [10, 10, 10] and job["bundle_rows"] == (1 if bundle_rows is None else bundle_rows)


@pytest.mark.parametrize(
    ("h", "m_sub", "expected_d_row_b1", "expected_resp_b1", "expected_d_row_b2", "expected_resp_b2"),
    [(48, 64, 1536, 3, 3072, 6), (65, 64, 2080, 5, 4160, 9)],
)
def test_pal_continuous_packing_end_to_end_loopback(
    tmp_path: Path, h: int, m_sub: int,
    expected_d_row_b1: int, expected_resp_b1: int, expected_d_row_b2: int, expected_resp_b2: int,
) -> None:
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    idx_dir = tmp_path / f"cont_idx_h{h}_m{m_sub}"
    idx = make_synthetic_index(k=128, p=4, h=h, m_sub=m_sub, d=m_sub, seed=100 + h, save_dir=idx_dir)
    queries = np.random.default_rng(100 + h).standard_normal((2, m_sub)).astype(np.float32)

    for bundle_rows, want_d_row, want_resp in ((None, expected_d_row_b1, expected_resp_b1), (2, expected_d_row_b2, expected_resp_b2)):
        costs, s_setup = _run_and_assert_pal_loopback(
            idx, idx_dir, queries, tmp_path / f"cont_run_h{h}_b{bundle_rows}", bundle_rows=bundle_rows, dtype="fp32"
        )
        assert costs["reinspire"]["response_ciphertexts"] == s_setup["responses"] == want_resp
        assert s_setup["d_row"] == want_d_row


def test_pal_unequal_rows_per_color_workload_metrics_and_loopback(tmp_path: Path) -> None:
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    rows = [37, 5, 70]
    rng = np.random.default_rng(2024)
    colors = np.repeat(np.arange(len(rows), dtype=np.int32), rows)
    rng.shuffle(colors)
    idx_dir = tmp_path / "unequal_idx"
    idx = make_synthetic_index(k=sum(rows), p=len(rows), h=6, m_sub=8, d=16, colors=colors, seed=2024, save_dir=idx_dir)
    queries = rng.standard_normal((2, 16)).astype(np.float32)

    job_dir = tmp_path / "unequal_job"
    build_job(idx_dir, queries, job_dir, topk=5, dtype="fp32")
    p_w, _, columns, w_rows, _, tables = load_workload(job_dir / "workload.bin")
    assert p_w == len(rows) and w_rows.tolist() == rows
    assert [len(t) for t in tables] == [m * columns * TILE_BYTES for m in rows]

    costs, s_setup = _run_and_assert_pal_loopback(idx, idx_dir, queries, tmp_path / "unequal_run", dtype="fp32")
    assert costs["geometry"]["rows_per_color"] == {str(c): m for c, m in enumerate(rows)}
    assert s_setup["rows"] == rows
    assert costs["reinspire"]["server_storage_bytes"] == sum(-(-m // 32) * 32 for m in rows) * int(s_setup["d_row"]) * 2


def test_pal_live_topk_is_distinct_and_equals_palette_search(tmp_path: Path) -> None:
    """Live 1-hop ``pal-inspire`` top-k (deduped by exact PQ code bytes) mapped to doc ids == ``palette.search``."""
    if not (DEFAULT_BIN_DIR / "pal-inspire-server").is_file():
        pytest.skip("native binaries not built")
    from palette.representations.pq import pq_adc_scores
    from palette.search import compute_lut, route_cells, search_one

    rng = np.random.default_rng(31)
    n, k, p, topk, m_sub, d = 3000, 24, 4, 10, 8, 16
    x = rng.standard_normal((n, d)).astype(np.float32)
    queries = rng.standard_normal((6, d)).astype(np.float32)
    cfg = IndexConfig(
        metric="ip", n_clusters=k, max_cluster_size=2 * n // k, n_probe=p,
        coloring="equitable", num_colors=p, m_subvectors=m_sub, n_bits=8, dtype="fp32", seed=0,
    )
    idx = build_index(x, cfg)
    h = idx.h_eff
    assert int(idx.n_members.sum()) == n < idx.cells.size and len(np.unique(idx.codes, axis=0)) == n
    idx_dir = tmp_path / "idx"
    save_index(idx_dir, idx)

    replicated_in_raw_topk = False
    for bundle_rows in (None, 0, 2):
        run_dir = tmp_path / f"run_b{bundle_rows}"
        _run_and_assert_pal_loopback(idx, idx_dir, queries, run_dir, bundle_rows=bundle_rows, topk=topk, dtype="fp32")
        for rec in read_records_jsonl(run_dir / "records.jsonl"):
            q = queries[rec.query_index]
            ids = np.asarray(rec.top_ids, dtype=np.int64)
            docs = idx.cells[ids // h, ids % h]
            assert len(docs) == topk and len(np.unique(docs)) == topk
            offline = search_one(idx, q, top_k=topk)
            assert docs.tolist() == offline.positions.tolist()
            np.testing.assert_allclose(rec.top_scores, offline.scores, rtol=1e-5, atol=1e-5)
            lut = compute_lut(idx, q)
            cells = np.sort(route_cells(idx, lut))
            slot_docs = idx.cells[cells].ravel()
            slot_pos = (cells[:, None].astype(np.int64) * h + np.arange(h)).ravel()
            raw = slot_docs[np.lexsort((slot_pos, -pq_adc_scores(lut, idx.codes[slot_docs])))[:topk]]
            uniq, cnt = np.unique(raw, return_counts=True)
            for doc in uniq[cnt > 1]:
                replicated_in_raw_topk = True
                assert docs.tolist().count(int(doc)) == 1
    assert replicated_in_raw_topk
