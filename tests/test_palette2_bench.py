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

"""pal2-inspire bench harness: job export, PIR_ROW_U16, bundle_rows, live 2-server loopback parity, cached sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bench.jobs import (
    PAL2_JOB_FILES,
    export_palette2_job,
    load_client2,
    load_workload,
    verify_palette2_records,
)
from bench.records import Record, read_records_jsonl
from bench.run import execute_entry, verify_run
from bench.systems import get_adapter
from bench.systems.base import DEFAULT_BIN_DIR
from bench.systems.palette2 import (
    CLIENT_LOG,
    HOP_SERVER_LOGS,
    CommandGroup,
    Pal2SystemAdapter,
)
from experiments.cache import StageCache, array_fingerprint
from experiments.palette2 import (
    DATASETS,
    TABLES_DIR,
    Point,
    cached_layout_fn,
    index_digest,
    plan_cells,
    plan_config,
    probe_fields,
    probe_grid,
    run_palette2_sweep,
    run_palette2_timing,
    server_ram_estimate,
    shared_dict_b2,
    tables_key,
)
from experiments.palette2 import (
    main as palette2_main,
)
from palette.metrics import (
    TILE_BYTES,
    InfeasibleGeometry,
    alpha_min,
    choose_p,
    tile_columns,
)
from palette2 import (
    Palette2Index,
    compute_palette2_costs,
    evaluate_palette2,
    palette2_dict_bytes,
)

Built = tuple[Palette2Index, np.ndarray, np.ndarray]
HAVE_BINARIES = all((DEFAULT_BIN_DIR / b).is_file() for b in ("pal-inspire-server", "pal2-inspire-client"))
needs_binaries = pytest.mark.skipif(not HAVE_BINARIES, reason="native pal-inspire-server / pal2-inspire-client not built")


def _budget_mib(d: int) -> float:
    """Budget that plans the shared test geometry (K_1 = 24) at ``opq_dim = d``."""
    return (palette2_dict_bytes(d, d, 32) + 34 * 24) / (1 << 20)


def test_export_palette2_job_layout(palette2_built: Built, tmp_path: Path) -> None:
    index, _, q = palette2_built
    cfg = index.config
    meta = export_palette2_job(index, q, tmp_path, topk=7)
    assert all((tmp_path / name).is_file() for name in (*PAL2_JOB_FILES, "job2.json"))
    client = load_client2(tmp_path / "client2.pal")
    assert (client.d, client.d_eff, client.k_1, client.p_1, client.h_1, client.p_2, client.h_2, client.topk) == (
        index.dim, cfg.opq_dim, cfg.k1, cfg.p1, cfg.h1, cfg.p2, cfg.h2, 7,
    )  # fmt: skip
    assert np.array_equal(client.rotation_int8, index.rotation_int8) and np.array_equal(client.code_u1, index.code_u1)
    for got, want in zip(client.books, (index.cb_cent, index.cb_res1, index.cb_res2), strict=True):
        assert np.array_equal(got.codebooks, want.codebooks) and np.array_equal(got.codebook_scales, want.codebook_scales)
    assert np.array_equal(client.cell_color_1, index.layout1.colors)
    traces = [index.reference_query(qv, 7) for qv in q]
    assert np.array_equal(client.expected_route_1, np.stack([t.route_1 for t in traces]))
    for h, width in zip((1, 2), cfg.row_bytes, strict=True):
        hop = meta[f"hop{h}"]
        assert hop["row_bytes"] == width and hop["pir_row_u16"] == math.ceil(width / 2)
        p, nq, columns, rows, targets, tables = load_workload(tmp_path / hop["workload_file"])
        assert (p, nq, columns) == (cfg.hop(h)[2], len(q), tile_columns(width)) and rows.tolist() == index.rows_per_color(h)
        assert np.array_equal(targets, np.stack([t.targets_1 if h == 1 else t.rows_2 for t in traces]))
        for c, (m, table, chunks) in enumerate(zip(rows, tables, index.color_tables(h, 1 << 30), strict=True)):
            want = np.concatenate(list(chunks))
            padded = np.frombuffer(table, dtype=np.uint8).reshape(int(m), columns * TILE_BYTES)
            assert np.array_equal(padded[:, :width], want) and not padded[:, width:].any()
            if h == 2:  # Hop-2 row tail: H_2 <u4 doc_ids = the cell's corpus positions
                tail = np.ascontiguousarray(padded[:, cfg.bc + cfg.h2 * cfg.b2 : width]).view("<u4")
                cells = index.cell_at(2, np.full(int(m), c), np.arange(int(m)))
                assert np.array_equal(tail, index.layout2.cells[cells])
    assert cfg.row_bytes == ((cfg.b1 + 4) * cfg.h1, cfg.bc + cfg.h2 * (cfg.b2 + 4))
    costs = compute_palette2_costs(index)
    for key in ("upload_bytes", "server_storage_bytes", "client_state_bytes"):
        assert meta["costs"][key] == costs[key]
    assert meta["expected"]["top_ids"] == [t.top_ids.tolist() for t in traces]


@pytest.mark.parametrize("bundle_rows", [1, 0, 2])
def test_bundle_rows_costs_and_server_env(palette2_built: Built, tmp_path: Path, bundle_rows: int) -> None:
    index, _, q = palette2_built
    meta = export_palette2_job(index, q, tmp_path, bundle_rows=bundle_rows)
    costs = compute_palette2_costs(index, bundle_rows=bundle_rows)
    assert meta["bundle_rows"] == bundle_rows
    for h in (1, 2):
        pir = costs[f"hop{h}"]["pir"]
        assert meta[f"hop{h}"]["bundle_rows"] == pir["bundle_rows"] == (2 if bundle_rows == 2 else 1)
        assert meta[f"hop{h}"]["download_bytes"] == pir["download_bytes"]
    assert meta["costs"]["total_communication_bytes"] == costs["total_communication_bytes"]
    adapter = get_adapter("pal2-inspire")
    assert isinstance(adapter, Pal2SystemAdapter)
    server_cpus = "1-4,8-11,16-19,24-27,32-35,40-43,48-51,56-59"
    one = adapter.commands(tmp_path, threads=1, cpus={"server": server_cpus, "client": "60-63"}, bundle_rows=bundle_rows)
    assert isinstance(one, CommandGroup) and len(one.servers) == 2
    for h, srv in enumerate(one.servers, start=1):
        assert srv.env == {"PIR_ONLINE_CPU": "8", "PIR_PREPROCESS_THREADS": "32",
                           "PIR_ROW_U16": str(meta[f"hop{h}"]["pir_row_u16"])}  # fmt: skip
        assert srv.argv[srv.argv.index("--listen") + 1] == f"127.0.0.1:{50090 + h}"
        assert srv.argv[-2:] == ("--bundle-rows", str(bundle_rows)) and srv.log.name == HOP_SERVER_LOGS[h - 1]
    assert one.client_env == {"PIR_ONLINE_CPU": "60"} and one.client_argv[-2:] == ("--bundle-rows", str(bundle_rows))
    assert one.client_argv[one.client_argv.index("--hop2-connect") + 1] == "127.0.0.1:50092"
    many = adapter.commands(tmp_path, threads=32, cpus={"server": server_cpus, "client": "60-63"})
    for srv in many.servers:
        assert set(srv.env) == {"PIR_THREAD_CPUS", "PIR_ROW_U16"} and len(srv.env["PIR_THREAD_CPUS"].split(",")) == 32
        assert "--bundle-rows" not in srv.argv


def test_probe_grid_point_and_ram_estimate() -> None:
    # sift100m Γ = 4 MiB: α_1 over ALPHA1_GRID {0.25 .. 64}; α_2 / α_1 ∈ {1 .. 1/32} minus ceil(K_2 / P_2) > 65535.
    n, k1, k2 = 100_000_000, 119_919, 1_562_500
    pairs = probe_grid(n, k1, k2)
    assert len(pairs) == 39 and pairs[:4] == [(0.25, 0.25), (0.5, 0.5), (0.5, 0.25), (1.0, 1.0)]
    assert pairs[-2:] == [(64.0, 4.0), (64.0, 2.0)]
    for a1, a2 in pairs:
        assert a1 >= alpha_min(n, k1) and a2 >= alpha_min(n, k2) and math.ceil(k2 / choose_p(n, k2, a2)) <= 0xFFFF
    assert probe_grid(n, k1, k2, alphas1=(0.01, 1)) == [(1.0, 1.0), (1.0, 0.5), (1.0, 0.25)]  # 0.01 < α_min; <=1/8 M_2>65535
    pt = Point.parse("1,96,8,2")
    assert pt == Point(1.0, 96, 8.0, 2.0) and pt.kappa is None and pt.name == "p2_1mib_b96_a8x2"
    assert Point.parse("0.5,96,0.5,0.125,4").name == "p2_0.5mib_b96_a0.5x0.125_k4"
    with pytest.raises(argparse.ArgumentTypeError, match="BUDGET_MIB"):
        Point.parse("1,96,32,40,196,1")
    job = {"hop1": {"rows_per_color": [3, 2], "columns": 2, "server_storage_bytes": 1000, "download_bytes": 200},
           "hop2": {"rows_per_color": [1], "columns": 1, "server_storage_bytes": 500, "download_bytes": 100}}  # fmt: skip
    from experiments.timing import DEFAULT_RAM_FRACTION, hop_server_ram_bytes

    assert DEFAULT_RAM_FRACTION == 0.90
    h1, h2 = hop_server_ram_bytes(1000, 200), hop_server_ram_bytes(500, 100)
    assert server_ram_estimate(job) == {"hop1_bytes": h1, "hop2_bytes": h2, "total_bytes": h1 + h2}


def test_presets_h2_rule_kappa_and_planning_at_scale() -> None:
    assert {name: ds.h2 for name, ds in DATASETS.items()} == {
        "msmarco_tasb": 32, "sift1m_k100": 32, "sift10m_k100": 64, "sift100m_k100": 128}  # fmt: skip
    assert all(ds.kappas == () and (ds.b1, ds.bc) == (16, 32) for ds in DATASETS.values())
    assert {name: ds.kmeans_train_size for name, ds in DATASETS.items()} == {
        "msmarco_tasb": None, "sift1m_k100": None, "sift10m_k100": None, "sift100m_k100": 10_000_000}  # fmt: skip
    assert all(ds.max_queries is None for ds in DATASETS.values())
    # H_2 rule: K_2 = ceil(2N / 64); K_1 reserves the B_2 = 128 dictionary (27,386, not 27,393 at B_2 = 64).
    cfg = plan_config(DATASETS["sift10m_k100"], 10_000_000, 128, 1.0, 64, 1.0, 0.5)
    assert (cfg.k1, cfg.h1, cfg.k2, cfg.h2, cfg.p1, cfg.p2) == (27_386, 731, 312_500, 64, 6, 35)
    fields = probe_fields(cfg, 10_000_000)
    assert fields["M_2"] == math.ceil(312_500 / 35) and fields["kappa_hat"] == 312_500 / 27_386
    assert fields["alpha_hat_2"] == pytest.approx(35 * 64 / math.sqrt(2e7))
    cfg = plan_config(DATASETS["sift1m_k100"], 1_000_000, 128, 1.0, 64, 1.0, 1.0, kappa=4)  # K_2 = round(4 K_1)
    assert (cfg.k1, cfg.h1, cfg.k2, cfg.h2, cfg.p1, cfg.p2) == (27_386, 74, 109_544, 19, 19, 77)
    with pytest.raises(InfeasibleGeometry, match="narrower"):
        plan_config(DATASETS["sift1m_k100"], 1_000_000, 128, 4.0, 64, 1.0, 1.0)  # H_1 = 17 <= H_2 = 32
    with pytest.raises(InfeasibleGeometry, match="rows per color"):
        plan_config(DATASETS["sift100m_k100"], 100_000_000, 128, 4.0, 64, 1.0, 0.125)  # ceil(K_2 / P_2) = 111,608


PRESET_SHAPES = {"msmarco_tasb": (3_213_835, 768), "sift1m_k100": (1_000_000, 128), "sift10m_k100": (10_000_000, 128),
                 "sift100m_k100": (100_000_000, 128)}  # fmt: skip


@pytest.mark.parametrize("name", sorted(PRESET_SHAPES))
def test_presets_share_hop1_cells_across_b2(name: str) -> None:
    """Every B_2 at one Γ plans the same (K_1, H_1) and Hop-1 cache keys, stays <= Γ, and keeps B_2 tables apart."""
    ds, (n, d) = DATASETS[name], PRESET_SHAPES[name]
    assert shared_dict_b2(ds, min(ds.b2_values)) == max(ds.b2_values) and shared_dict_b2(ds, 512) == 512
    slack = 4 * (max(ds.b2_values) - min(ds.b2_values)) + (ds.bc + 2) - 1  # codebook B_2 term + floor remainder
    feasible = 0
    for budget in ds.budgets_mib:
        try:
            cells = {b2: plan_cells(ds, n, d, budget, b2) for b2 in ds.b2_values}
        except InfeasibleGeometry:
            continue
        feasible += 1
        assert len({(k1, h1) for k1, h1, _, _ in cells.values()}) == 1
        cfgs = [plan_config(ds, n, d, budget, b2, 1.0, 1.0) for b2 in ds.b2_values]
        assert all(cells[c.b2] == (c.k1, c.h1, c.k2, c.h2) for c in cfgs)
        gamma = round(budget * (1 << 20))
        for c in cfgs:
            costs = compute_palette2_costs(c, dimension=d)
            assert costs["dict_bytes"] == palette2_dict_bytes(d, ds.opq_dim, c.b2)  # truthful per-cell dictionary
            assert 0 <= gamma - costs["client_state_bytes"] <= slack
        hop1 = {StageCache._cluster_layout_keys(n, "fp", c.hop_config(1), c.kmeans_train_size) for c in cfgs}
        assert len(hop1) == 1  # one Hop-1 K-means / layout / coloring per (Γ, P_1)
        assert len({tables_key(n, "fp", c) for c in cfgs}) == len(ds.b2_values)  # B_2 tables stay distinct
    assert feasible >= 3


@needs_binaries
@pytest.mark.parametrize(("bundle_rows", "threads"), [(1, 2), (0, 2), (2, 2), (1, 1)])
def test_live_two_server_loopback(
    palette2_built: Built, tmp_path: Path, loopback_port_pair: str, bundle_rows: int, threads: int
) -> None:
    """C++ ``pal2-inspire-client`` + 2x ``pal-inspire-server``: bit-exact with ``reference_query``, 0 B cost delta."""
    index, _, q = palette2_built
    entry = {"system": "pal2-inspire", "config": {"bundle_rows": bundle_rows}, "geometry": {}, "threads": threads,
             "warmups": 2, "repeats": 1}  # fmt: skip
    execute_entry(entry, tmp_path, inputs={"index": index, "queries": q, "topk": 6})
    result = verify_run(tmp_path)
    assert result["verified_queries"] == len(q) + 2 and result["wire_delta_bytes"] == result["storage_delta_bytes"] == 0
    costs = compute_palette2_costs(index, bundle_rows=bundle_rows)
    records = read_records_jsonl(tmp_path / "records.jsonl")
    duplicated = False
    for rec in records:
        trace = index.reference_query(q[rec.query_index], 6)
        assert rec.online_rounds == 2 and rec.route == tuple(trace.route_1.tolist())
        assert rec.top_ids == tuple(trace.top_ids.tolist())
        # top_ids are unique corpus positions, identical to the offline doc-deduplicated search ranking.
        assert len(set(rec.top_ids)) == len(rec.top_ids) and all(0 <= i < index.n_docs for i in rec.top_ids)
        offline = index.search(q[rec.query_index : rec.query_index + 1], 6)[0]
        assert rec.top_ids == tuple(offline.positions.tolist())
        hit = np.flatnonzero(trace.hit_mask)
        hit_docs = index.layout2.cells[index.cell_at(2, hit, trace.rows_2[hit])].ravel()
        duplicated |= len(np.unique(hit_docs)) < len(hit_docs)
        assert np.array_equal(np.asarray(rec.top_scores, dtype=np.float32), trace.top_scores)  # bit-exact float32
        assert rec.routed_rows == (*trace.targets_1.tolist(), *trace.rows_2.tolist())
        assert (rec.up_bytes, rec.down_bytes) == (costs["upload_bytes"], costs["download_bytes"])
        assert rec.server_storage_bytes == costs["server_storage_bytes"]
        assert rec.client_state_bytes == index.client_state_bytes
    assert duplicated  # some document sits in several hit Hop-2 cells, so online dedup is exercised
    for line in (tmp_path / CLIENT_LOG).read_text().splitlines():
        rec = json.loads(line)
        if rec.get("type") == "query":
            assert rec["hit_colors"] == int(index.reference_query(q[rec["query_index"]], 6).hit_mask.sum())
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert set(PAL2_JOB_FILES) <= set(manifest["input_digests"])
    for name in HOP_SERVER_LOGS:
        setup = next(json.loads(line) for line in (tmp_path / name).read_text().splitlines() if '"setup"' in line)
        assert setup["online_threads"] == threads
    bad = [replace(records[0], top_scores=(records[0].top_scores[0] + 1e-3, *records[0].top_scores[1:]))]
    with pytest.raises(ValueError, match="bit-identical"):
        verify_palette2_records(tmp_path, bad)
    with pytest.raises(ValueError, match="up_bytes"):
        verify_palette2_records(tmp_path, [replace(records[0], up_bytes=records[0].up_bytes + 1)])


def _qrels(x: np.ndarray, q: np.ndarray, k: int = 10) -> dict[str, dict[str, int]]:
    top = np.argsort(-(q @ x.T), axis=1)[:, :k]
    return {f"q{i}": {f"d{j}": 1 for j in row} for i, row in enumerate(top)}


def test_cached_payload_sweep_reuses_layouts_and_points(
    tmp_path: Path, palette2_corpus: Callable[..., tuple], palette2_config: Callable[..., object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    x, q = palette2_corpus(8)
    (n, d), qids = x.shape, [f"q{i}" for i in range(len(q))]
    qrels, docs = _qrels(x, q), [f"d{i}" for i in range(n)]
    ds = replace(DATASETS["msmarco_tasb"], name="tiny", opq_dim=d, budgets_mib=(_budget_mib(d),), b2_values=(32,),
                 h2=16, caches=(tmp_path / "write", tmp_path / "read"), train_size=None)  # fmt: skip
    # Pre-fit the Hop-2 layout into the read-only cache: the sweep must reuse it rather than refit it.
    hop2_cfg = palette2_config("ip", p2=12).hop_config(2)
    StageCache(tmp_path / "read").cluster_layout(x, array_fingerprint(x), hop2_cfg)
    read_before = sorted(p.name for p in (tmp_path / "read" / "layouts").iterdir())
    logs: list[str] = []
    probes = [(12.0, 4.0), (8.0, 3.25)]  # (α_1, α_2) -> (P_1, P_2) = (6, 12), (4, 10) at N = 1200
    out = run_palette2_sweep(x, q, qrels, ds, doc_ids=docs, query_ids=qids, alpha_pairs=probes,
                             output_dir=tmp_path / "out", log=logs.append)  # fmt: skip
    rows = [r for r in out["rows"] if r["status"] == "complete"]
    assert [(r["P_1"], r["P_2"]) for r in rows] == [(6, 12), (4, 10)] and sum("build" in line for line in logs) == 1
    assert [(r["alpha_1"], r["alpha_2"]) for r in rows] == probes
    assert (rows[0]["K_1"], rows[0]["H_1"], rows[0]["K_2"], rows[0]["H_2"]) == (24, 100, 150, 16)
    for r in rows:
        assert 0.0 <= r["RR@100"] <= 1.0 and r["online_bytes"] == r["upload_bytes"] + r["download_bytes"]
        assert r["client_state_bytes"] <= round(_budget_mib(d) * (1 << 20))
        assert r["kappa"] is None and r["rho"] == 2.0 and r["kappa_hat"] == 150 / 24
        assert r["alpha_hat_1"] == pytest.approx(r["P_1"] * 100 / math.sqrt(2400)) and 1 <= r["P_hit"] <= r["P_2"]
    new_read = sorted(p.name for p in (tmp_path / "read" / "layouts").iterdir() if p.name not in read_before)
    assert new_read == []  # the Hop-2 layout was read, not refit; with_probes recolors in memory
    assert (tmp_path / "out" / "palette2_payload.csv").is_file() and out["frontier"]
    logs.clear()
    again = run_palette2_sweep(x, q, qrels, ds, doc_ids=docs, query_ids=qids, alpha_pairs=probes, log=logs.append)
    assert not any("build" in line for line in logs) and again["rows"] == out["rows"]
    # Points gone but layouts, colors and fit_tables cached: the rebuild neither refits nor recolors anything.
    assert len(list((tmp_path / "write" / TABLES_DIR).iterdir())) == 1
    shutil.rmtree(tmp_path / "write" / "points")

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("cached stage recomputed")

    for target in ("palette2.fit_tables", "palette2.color_centroids", "palette.clustering.color_centroids",
                   "palette.clustering.kmeans_fit"):  # fmt: skip
        monkeypatch.setattr(target, forbidden)
    logs.clear()
    rebuilt = run_palette2_sweep(x, q, qrels, ds, doc_ids=docs, query_ids=qids, alpha_pairs=probes, log=logs.append)
    assert sum("build" in line for line in logs) == 1 and rebuilt["rows"] == out["rows"]
    monkeypatch.undo()
    fp = array_fingerprint(x)
    layout = cached_layout_fn(x, fp, [StageCache(tmp_path / "write"), StageCache(tmp_path / "read")])(x, hop2_cfg)
    assert np.array_equal(layout.cells, StageCache(tmp_path / "read").cluster_layout(x, fp, hop2_cfg).cells)


def test_sweep_releases_disk_caches_per_budget(
    tmp_path: Path, palette2_corpus: Callable[..., tuple], monkeypatch: pytest.MonkeyPatch
) -> None:
    x, q = palette2_corpus(4)
    (n, d), qids = x.shape, [f"q{i}" for i in range(len(q))]
    budgets = (_budget_mib(d), (palette2_dict_bytes(d, d, 32) + 34 * 30) / (1 << 20))  # K_1 = 24, 30
    ds = replace(DATASETS["msmarco_tasb"], name="tiny", opq_dim=d, budgets_mib=budgets, b2_values=(32,),
                 h2=16, caches=(tmp_path / "write", None), train_size=None)  # fmt: skip
    released: list[tuple[Path | None, int]] = []
    real = StageCache.release

    def spy(self: StageCache) -> None:
        released.append((self.cache_dir, len(self._mem)))
        real(self)

    monkeypatch.setattr(StageCache, "release", spy)
    out = run_palette2_sweep(x, q, _qrels(x, q), ds, doc_ids=[f"d{i}" for i in range(n)], query_ids=qids,
                             alpha_pairs=[(12.0, 4.0)], log=lambda s: None)  # fmt: skip
    assert [r["K_1"] for r in out["rows"]] == [24, 30]
    # Once per budget, only the disk-backed cache (the in-memory one has nowhere to reload from), never empty.
    assert [c for c, _ in released] == [tmp_path / "write"] * 2 and all(k > 0 for _, k in released)


def test_sweep_default_grid_infeasible_rule_and_kappa_rows(tmp_path: Path, palette2_corpus: Callable[..., tuple]) -> None:
    x, q = palette2_corpus(4)
    (n, d), qids = x.shape, [f"q{i}" for i in range(len(q))]
    ds = replace(DATASETS["msmarco_tasb"], name="tiny", opq_dim=d, budgets_mib=(_budget_mib(d),), b2_values=(32,),
                 h2=100, caches=(None,), train_size=None)  # fmt: skip
    kw = {"doc_ids": [f"d{i}" for i in range(n)], "query_ids": qids, "log": lambda s: None}
    rows = run_palette2_sweep(x, q, _qrels(x, q), ds, **kw)["rows"]  # H_2 = 100 >= H_1 = 100: no build
    assert [(r["status"], r["H_2"], r["kappa"]) for r in rows] == [("infeasible", 100, None)]
    assert "narrower" in rows[0]["reason"]
    # κ replaces the H_2 rule: K_2 = 2 K_1 = 48, H_2 = 50. Default grid α_1 ∈ {4, 8, 16, 32} (0.25..2 < α_min(K_1),
    # 64 gives P_1 > K_1) x α_2 / α_1 ∈ {1 .. 1/32} where α_2 >= α_min(K_2) = sqrt(2400) / 48 and P_2 <= K_2.
    rows = run_palette2_sweep(x, q, _qrels(x, q), ds, kappas=(2.0,), **kw)["rows"]
    assert all(r["status"] == "complete" and r["kappa"] == 2.0 for r in rows)
    assert {(r["K_2"], r["H_2"]) for r in rows} == {(48, 50)} and len(rows) == 14
    assert [(r["alpha_1"], r["alpha_2"]) for r in rows[:3]] == [(4.0, 4.0), (4.0, 2.0), (8.0, 8.0)]
    assert len({(r["P_1"], r["P_2"]) for r in rows}) == 14
    for flag in ("--b1", "--bc", "--max-queries", "--kmeans-train-size"):
        with pytest.raises(ValueError, match="must be a positive integer"):
            palette2_main(["sweep", "--dataset", "sift1m_k100", "--output", str(tmp_path / "bad"), flag, "0"])
    with pytest.raises(ValueError, match="alpha1"):
        probe_grid(n, 24, 48, alphas1=(0.0,))


@needs_binaries
def test_timing_runner_end_to_end(
    tmp_path: Path, loopback_port_pair: str, prepared_inputs: Callable[..., Path], palette2_corpus: Callable[..., tuple],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    x, q = palette2_corpus(25)
    n, d = x.shape
    inputs = prepared_inputs(x, q, _qrels(x, q), [f"d{i}" for i in range(n)], [f"q{i}" for i in range(25)])
    ds = replace(DATASETS["msmarco_tasb"], name="tiny", inputs=inputs, opq_dim=d, caches=(tmp_path / "cache",),
                 b2_values=(32,), train_size=None, h2=16)  # fmt: skip
    pt = Point(_budget_mib(d), 32, 12.0, 4.0)  # (P_1, P_2) = (6, 12)
    monkeypatch.setattr("palette.prepare.verify_hashes", lambda *a, **k: pytest.fail("timing must not hash inputs"))
    counts = run_palette2_timing(tmp_path / "tcp", [pt], ds, threads=(2,), check_idle=False, log=lambda s: None)
    assert counts["ran"] == 1
    run_dir = tmp_path / "tcp" / "palette2_tcp" / pt.name / "pal2-inspire_t2"
    verify = json.loads((run_dir / "verify.json").read_text())
    assert verify["verified_queries"] == 28 and verify["wire_delta_bytes"] == 0
    assert not (run_dir.parent / "client2.pal").exists() and (run_dir.parent / "job2.json").is_file()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["geometry"]["server_ram_estimate"]["total_bytes"] > 0
    assert (manifest["config"]["p1"], manifest["config"]["p2"], manifest["geometry"]["alpha_1"]) == (6, 12, 12.0)
    again = run_palette2_timing(tmp_path / "tcp", [pt], ds, threads=(2,), check_idle=False, log=lambda s: None)
    assert again["skipped"] == 1 and again["ran"] == 0
    assert all(isinstance(r, Record) for r in read_records_jsonl(run_dir / "records.jsonl"))

    # When server_ram_estimate exceeds ram_fraction * MemAvailable, record status="oom" without starting servers.
    import experiments.palette2 as exp_p2
    from experiments.helpers import write_table

    pt_oom = Point(_budget_mib(d), 32, 8.0, 4.0)
    monkeypatch.setattr(exp_p2, "mem_available_bytes", lambda: 1024)
    monkeypatch.setattr("bench.run.execute_entry", lambda *a, **k: pytest.fail("oom point must not start servers"))
    oom_counts = run_palette2_timing(tmp_path / "tcp", [pt_oom], ds, threads=(2,), check_idle=False, log=lambda s: None)
    assert oom_counts["skipped"] == 1 and oom_counts["oom"] == 1 and oom_counts["ran"] == 0
    oom_dir = tmp_path / "tcp" / "palette2_tcp" / pt_oom.name / "pal2-inspire_t2"
    oom_manifest = json.loads((oom_dir / "manifest.json").read_text())
    assert oom_manifest["status"] == "oom" and oom_manifest["ram_fraction"] == 0.90
    assert oom_manifest["server_ram_estimate"]["total_bytes"] > 1024 and not (oom_dir / "records.jsonl").exists()
    assert (oom_dir / "job2.json").is_file() and not (oom_dir.parent / "client2.pal").exists()
    # Re-running skips the recorded oom run without rebuilding.
    assert run_palette2_timing(tmp_path / "tcp", [pt_oom], ds, threads=(2,), check_idle=False, log=lambda s: None) == {
        "skipped": 1, "cleared": 0, "ran": 0, "planned": 0,
    }  # fmt: skip
    exported = exp_p2.export_runs(tmp_path / "tcp", tmp_path / "exported")
    assert len(exported) == 2
    sweep_csv = tmp_path / "sweep.csv"
    write_table(sweep_csv, [
        {"status": "complete", "budget_mib": pt.budget_mib, "B_2": 32, "alpha_1": 12.0, "alpha_2": 4.0, "kappa": "",
         "online_bytes": 1000, "client_state_bytes": 500, "server_storage_bytes": 2000, "RR@100": 0.5},
        {"status": "complete", "budget_mib": pt_oom.budget_mib, "B_2": 32, "alpha_1": 8.0, "alpha_2": 4.0, "kappa": "",
         "online_bytes": 2000, "client_state_bytes": 500, "server_storage_bytes": 3000, "RR@100": 0.8},
    ])  # fmt: skip
    pts = exp_p2.palette2_points(tmp_path / "exported", sweep_csv, ("RR@100",))
    by_label = {p["label"]: p for p in pts}
    assert by_label[pt_oom.name]["status"] == "oom" and by_label[pt_oom.name]["online_e2e_ms"] is None
    assert by_label[pt_oom.name]["server_ram_estimate_bytes"] == oom_manifest["server_ram_estimate"]["total_bytes"]
    frontiers = exp_p2.compare_frontiers(pts, "RR@100")
    assert all(f["label"] == pt.name for f in frontiers)


def test_index_digest_memoryview_matches_tobytes_and_ignores_probes(palette2_built: Built) -> None:
    index, _, _ = palette2_built
    ref = hashlib.sha256()
    for name, arr in sorted(index.arrays().items()):
        if name.endswith("_colors") or name == "ptrs1":
            continue
        ref.update(name.encode())
        ref.update(np.ascontiguousarray(arr).tobytes())
    assert index_digest(index) == ref.hexdigest()[:16]
    assert index_digest(index.with_probes(3, 7)) == index_digest(index)


def test_sweep_metric_parity_and_precolor_before_build(
    tmp_path: Path, palette2_corpus: Callable[..., tuple], monkeypatch: pytest.MonkeyPatch
) -> None:
    import experiments.palette2 as exp_p2
    import palette.clustering as pal_clust

    x, q = palette2_corpus(10)
    (n, d), qids = x.shape, [f"q{i}" for i in range(len(q))]
    docs = [f"d{i}" for i in range(n)]
    qrels = _qrels(x, q, k=10)
    b_mib = (palette2_dict_bytes(d, d, 32) + 34 * 24) / (1 << 20)
    ds = replace(
        DATASETS["sift1m_k100"], name="tiny_l2", opq_dim=d, budgets_mib=(b_mib,), b2_values=(16, 32),
        h2=16, caches=(tmp_path / "cache",), train_size=None,
    )
    events: list[str] = []
    real_color = pal_clust.color_centroids
    real_build = exp_p2.build_index
    real_release = StageCache.release

    def spy_color(*args: object, **kwargs: object) -> np.ndarray:
        events.append("color")
        return real_color(*args, **kwargs)  # type: ignore[arg-type]

    def spy_build(*args: object, **kwargs: object) -> Palette2Index:
        events.append("build_start")
        idx = real_build(*args, **kwargs)  # type: ignore[arg-type]
        events.append("build_done")
        return idx

    def spy_release(self: StageCache) -> None:
        events.append("release")
        real_release(self)

    monkeypatch.setattr(pal_clust, "color_centroids", spy_color)
    monkeypatch.setattr(exp_p2, "build_index", spy_build)
    monkeypatch.setattr(StageCache, "release", spy_release)
    probes = [(12.0, 4.0), (12.0, 2.0), (8.0, 4.0)]
    out = run_palette2_sweep(x, q, qrels, ds, doc_ids=docs, query_ids=qids, alpha_pairs=probes, log=lambda s: None)
    rows = [r for r in out["rows"] if r["status"] == "complete"]
    assert len(rows) == 6
    assert events.count("build_start") == 2 and events.count("release") == 2
    # Every coloring for each cell completed before build_index started; zero colorings ran while an index lived.
    pos = 0
    colors_per_cell = []
    for _ in range(2):
        b_start = events.index("build_start", pos)
        rel_idx = events.index("release", b_start)
        assert all(e == "color" for e in events[pos:b_start])
        assert "color" not in events[b_start:rel_idx]
        colors_per_cell.append(b_start - pos)
        pos = rel_idx + 1
    # B_2 = 16 and 32 share (K_1, H_1) and (K_2, H_2), so the second cell reuses every StageCache coloring.
    assert colors_per_cell[0] > 0 and colors_per_cell[1] == 0

    # Verify exact metric and P_hit parity against evaluate_palette2.
    monkeypatch.undo()
    stage = [StageCache(tmp_path / "cache")]
    fp = array_fingerprint(x)
    for r in rows[:3]:
        cfg = plan_config(ds, n, d, r["budget_mib"], r["B_2"], r["alpha_1"], r["alpha_2"])
        idx = real_build(x, fp, stage, cfg)
        ref = evaluate_palette2(idx, q, qrels, query_ids=qids, doc_ids=docs, top_k=ds.top_k)
        assert r["P_hit"] == pytest.approx(ref["P_hit"], abs=0.0)
        for m, val in ref["metrics"].items():
            assert r[m] == pytest.approx(val, abs=1e-15)


def test_run_palette2_sh_env_and_scratch_resolution(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "experiments" / "scripts" / "run_palette2.sh"
    assert os.access(script, os.X_OK)
    fake_py = tmp_path / "fake_python.sh"
    fake_py.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    fake_py.chmod(0o755)

    scratch = tmp_path / "scratch"
    (scratch / "sift1m_k100" / "inputs").mkdir(parents=True)
    (scratch / "sift1m" / "cache").mkdir(parents=True)
    (scratch / "msmarco_document_tasb" / "inputs").mkdir(parents=True)
    (scratch / "phase1_msmarco_tasb" / "cache").mkdir(parents=True)

    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "DATA_ROOT": str(scratch),
        "PYTHON": str(fake_py),
    }
    res = subprocess.run(
        [str(script)],
        env={**env, "DATASET": "sift1m_k100", "STAGE": "sweep"},
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln for ln in res.stdout.splitlines() if not ln.startswith("[run_palette2]")]
    assert "--inputs" in lines and lines[lines.index("--inputs") + 1] == str(scratch / "sift1m_k100" / "inputs")
    assert lines.count("--output") == 1
    assert lines[lines.index("--output") + 1] == str(repo_root / "artifacts" / "sift1m_k100" / "palette2" / "offline")
    cache_vals = [lines[i + 1] for i, tok in enumerate(lines) if tok == "--cache-dir"]
    assert cache_vals == [str(scratch / "sift1m_k100" / "cache"), str(scratch / "sift1m" / "cache")]

    res_ms = subprocess.run(
        [str(script), "msmarco_tasb", "timing", "--point", "1,48,1,1", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines_ms = [ln for ln in res_ms.stdout.splitlines() if not ln.startswith("[run_palette2]")]
    assert lines_ms[lines_ms.index("--inputs") + 1] == str(scratch / "msmarco_document_tasb" / "inputs")
    ms_caches = [lines_ms[i + 1] for i, tok in enumerate(lines_ms) if tok == "--cache-dir"]
    assert ms_caches == [str(scratch / "msmarco_tasb" / "cache"), str(scratch / "phase1_msmarco_tasb" / "cache")]

    # OUTPUT_DIR redirects the sweep output and the compare stage's --sweep-csv; compare --output stays put.
    sweep_dir = tmp_path / "runs" / "sift1m_k100" / "offline" / "palette2"
    for stage, flag, expected in (("sweep", "--output", sweep_dir),
                                  ("compare", "--sweep-csv", sweep_dir / "palette2_payload.csv")):  # fmt: skip
        res_out = subprocess.run(
            [str(script)],
            env={**env, "DATASET": "sift1m_k100", "STAGE": stage, "OUTPUT_DIR": str(sweep_dir)},
            capture_output=True,
            text=True,
            check=True,
        )
        out_lines = [ln for ln in res_out.stdout.splitlines() if not ln.startswith("[run_palette2]")]
        assert out_lines[out_lines.index(flag) + 1] == str(expected)
        if stage == "compare":
            assert out_lines[out_lines.index("--output") + 1] == str(
                repo_root / "artifacts" / "sift1m_k100" / "palette2" / "compare"
            )
