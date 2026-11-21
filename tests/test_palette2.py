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

"""Palette^2: byte formulas, row layouts, bundling costs, oblivious bridge, exact scoring, persistence, CLI.

The live C++ ``pal2-inspire-client`` parity runs are in ``test_palette2_bench.py``.
"""

from __future__ import annotations

import ctypes
import functools
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from palette.cli import main
from palette.clustering import ClusterLayout, build_clusters
from palette.config import IndexConfig
from palette.metrics.bytes import InfeasibleGeometry, compute_reinspire_costs
from palette2 import (
    TABLE_ARRAYS,
    Palette2Index,
    Palette2SearchSession,
    compute_palette2_costs,
    evaluate_palette2,
    palette2_cells,
    palette2_dict_bytes,
    plan_palette2_geometry,
    reconstruct_exact,
)
from palette2._search import load_palette2_search_ext

Built = tuple[Palette2Index, np.ndarray, np.ndarray]


def test_dict_bytes_and_planner() -> None:
    d, d_eff, b2 = 768, 384, 192
    expected = (d_eff * d + 4 * d_eff) + sum(256 * d_eff + 4 * (d_eff + b) for b in (32, 16, b2))
    assert palette2_dict_bytes(d, d_eff, b2) == expected
    n, budget = 3_125_000, 1 << 20  # sqrt(rho N) = 2500
    plan = functools.partial(plan_palette2_geometry, n, d, budget, b2, opq_dim=d_eff)
    # H_2 rule: K_2 = choose_h(N, H_2); P_h = max(1, floor(alpha_h K_h / sqrt(rho N) + 1/2)).
    cfg = plan(1.0, 2.0, h2=32)
    assert (cfg.k1, cfg.h1, cfg.k2, cfg.h2) == ((budget - expected) // 34, 471, 195_313, 32) == (13_283, 471, 195_313, 32)
    assert cfg.h1 == math.ceil(2 * n / cfg.k1) and cfg.k2 == math.ceil(2 * n / 32)
    assert (cfg.p1, cfg.p2) == (5, 156)  # x = 5.31 and 156.25
    assert (cfg.bc, cfg.b1) == (32, 16) and cfg.n_sub == 192 and cfg.row_bytes == (20 * cfg.h1, 32 + 32 * (b2 + 4))
    assert palette2_cells(n, d, budget, b2, h2=32, opq_dim=d_eff) == (cfg.k1, cfg.h1, cfg.k2, cfg.h2)
    assert plan(1.0, 2.0, h2=32, rho=4.0).h1 == math.ceil(4 * n / cfg.k1)  # one rho for both hops
    # kappa override: K_2 = floor(kappa K_1 + 1/2) rounds 19,924.5 half-up (Python round() gives 19,924).
    kcfg = plan(1.0, 2.0, kappa=1.5)
    assert (kcfg.k1, kcfg.k2, kcfg.h2) == (cfg.k1, 19_925, math.ceil(2 * n / 19_925))
    assert kcfg.p2 == math.floor(2.0 * 19_925 / 2500 + 0.5)
    custom = plan(1.0, 2.0, h2=32, b1=8, bc=16)
    assert (custom.b1, custom.bc) == (8, 16)
    assert custom.k1 == (budget - palette2_dict_bytes(d, d_eff, b2, bc=16, b1=8)) // 18
    # dict_b2 reserves the larger B_2's dictionary in K_1 (every smaller B_2 shares it, staying <= Γ); a smaller
    # dict_b2 than B_2 never under-reserves.
    shared = plan_palette2_geometry(n, d, budget, 48, 1.0, 2.0, h2=32, opq_dim=d_eff, dict_b2=b2)
    assert (shared.k1, shared.h1, shared.k2) == (cfg.k1, cfg.h1, cfg.k2) and shared.b2 == 48
    assert compute_palette2_costs(shared, dimension=d)["client_state_bytes"] == budget - 4 * (b2 - 48) - (
        (budget - expected) % 34
    )
    own = palette2_cells(n, d, budget, 48, h2=32, opq_dim=d_eff)
    assert own[0] == (budget - palette2_dict_bytes(d, d_eff, 48)) // 34 > cfg.k1
    assert palette2_cells(n, d, budget, b2, h2=32, opq_dim=d_eff, dict_b2=48) == (cfg.k1, cfg.h1, cfg.k2, cfg.h2)
    # Infeasible geometries raise InfeasibleGeometry (recorded as infeasible sweep rows).
    with pytest.raises(InfeasibleGeometry, match="S_dict"):
        plan_palette2_geometry(n, d, expected + 33, b2, 1.0, 1.0, h2=32, opq_dim=d_eff)  # K_1 < 1
    with pytest.raises(InfeasibleGeometry, match="H_2 = 471 >= H_1 = 471"):
        plan(1.0, 1.0, h2=471)
    with pytest.raises(InfeasibleGeometry, match="exceeds N"):
        plan(1.0, 1.0, kappa=300.0)  # kappa K_1 > N
    with pytest.raises(InfeasibleGeometry, match="P="):
        plan(1e4, 1.0, h2=32)  # P_1 > K_1
    with pytest.raises(InfeasibleGeometry, match="65535"):
        plan(1.0, 65_536 * 2500 / n, h2=1)  # P_2 = 65,536 <= K_2 = N, but > 65,535 (uint16 Hop-2 colors)
    with pytest.raises(InfeasibleGeometry, match="rows per color"):
        plan(1.0, 0.01, h2=1)  # P_2 = 13: ceil(K_2 / P_2) = 240,385 > 65,535 (uint16 row_2)
    for bad in ({}, {"h2": 32, "kappa": 2.0}):
        with pytest.raises(ValueError, match="exactly one"):
            plan(1.0, 1.0, **bad)
    with pytest.raises(ValueError, match="kappa"):
        plan(1.0, 1.0, kappa=0.0)
    with pytest.raises(ValueError, match="alpha"):
        plan(0.0, 1.0, h2=32)


@pytest.mark.parametrize(
    "kw",
    [{"h2": 100}, {"opq_dim": 48}, {"p1": 25}, {"p2": 70_000, "k2": 80_000}, {"k2": 70_000, "p2": 1}, {"n_bits": 4}],
)
def test_config_rejects_invalid(palette2_config: Callable[..., object], kw: dict) -> None:
    with pytest.raises(ValueError):
        palette2_config("ip", **kw)


def test_rows_pointers_and_header(palette2_built: Built) -> None:
    index, _, _ = palette2_built
    cfg = index.config
    w1, w2 = cfg.row_bytes
    assert (w1, w2) == ((cfg.b1 + 4) * cfg.h1, cfg.bc + cfg.h2 * (cfg.b2 + 4))
    l1, l2 = index.layout1, index.layout2
    for hop, width, colors in ((1, w1, l1.colors), (2, w2, l2.colors)):
        chunked = [list(chunks) for chunks in index.color_tables(hop, 3)]  # 3-row chunks, concatenated per color
        assert all(len(part) <= 3 for chunks in chunked for part in chunks)
        tables = [np.concatenate(chunks) for chunks in chunked]
        assert [t.shape for t in tables] == [(r, width) for r in index.rows_per_color(hop)]
        assert sum(index.rows_per_color(hop)) == cfg.hop(hop)[0]
        for color, table in enumerate(tables):
            for row, cell in enumerate(np.flatnonzero(colors == color)):  # ascending cell id == row order
                if hop == 1:
                    codes = table[row, : cfg.h1 * cfg.b1].reshape(cfg.h1, cfg.b1)
                    ptrs = table[row, cfg.h1 * cfg.b1 :].view("<u2").reshape(cfg.h1, 2)
                    assert np.array_equal(codes, index.res_codes1[cell]) and np.array_equal(ptrs, index.ptrs1[cell])
                    for slot, (c2, r2) in enumerate(ptrs):  # primary_only: the doc is a member of the target cell
                        target = index.cell_at(2, c2, r2)
                        assert l1.cells[cell, slot] in l2.cells[target, : l2.n_members[target]]
                else:
                    tail = cfg.bc + cfg.h2 * cfg.b2
                    assert np.array_equal(table[row, : cfg.bc], index.code_u2[cell])
                    assert np.array_equal(table[row, cfg.bc : tail].reshape(cfg.h2, cfg.b2), index.res_codes2[cell])
                    assert np.array_equal(table[row, tail:].view("<u4"), l2.cells[cell])  # uint32 doc_ids
    assert index.client_state_bytes == palette2_dict_bytes(index.dim, cfg.opq_dim, cfg.b2) + 34 * cfg.k1


def test_costs_use_row_bytes_guard(palette2_built: Built) -> None:
    index, _, _ = palette2_built
    cfg = index.config
    costs = compute_palette2_costs(index)
    for hop, width in zip((1, 2), cfg.row_bytes, strict=True):
        pir = costs[f"hop{hop}"]["pir"]
        want = compute_reinspire_costs(index.rows_per_color(hop), width, docs_per_row=None, payload_bits_per_doc=None)
        assert pir["row_payload_bytes"] == width and pir["download_bytes"] == want["download_bytes"]
    assert costs["hop2"]["pir"]["row_payload_bytes"] == cfg.bc + cfg.h2 * (cfg.b2 + 4)  # header once, not x H_2
    for key in ("upload_bytes", "download_bytes", "total_communication_bytes", "server_storage_bytes"):
        assert costs[key] == costs["hop1"]["pir"][key] + costs["hop2"]["pir"][key]
    assert costs["client_state_bytes"] == index.client_state_bytes and costs["online_rounds"] == 2
    planned = compute_palette2_costs(cfg, dimension=index.dim)
    assert planned["total_communication_bytes"] == costs["total_communication_bytes"]


@pytest.mark.parametrize("bundle_rows", [1, 0, 2, 3])
def test_bundle_rows_costs(palette2_built: Built, bundle_rows: int) -> None:
    index, _, _ = palette2_built
    costs = compute_palette2_costs(index, bundle_rows=bundle_rows)
    for hop, width in zip((1, 2), index.config.row_bytes, strict=True):
        pir = costs[f"hop{hop}"]["pir"]
        assert pir["bundle_rows"] == (1 if bundle_rows in (0, 1) else bundle_rows)  # small tables: auto -> 1
        assert pir["physical_rows_per_query"] == [-(-m // pir["bundle_rows"]) for m in index.rows_per_color(hop)]
        assert pir["row_payload_bytes"] == width  # bundling never changes the logical row (pointers are b-free)


def _slot_scores(index: Palette2Index, q: np.ndarray, hop: int, cells: np.ndarray) -> np.ndarray:
    q_rot, lut_cent, _ = index._prepare(q[None, :])
    return index._score_rows(hop, q_rot[0], lut_cent[0], np.asarray(cells))


def test_algebraic_scores_match_reconstruction(palette2_built: Built) -> None:
    index, _, queries = palette2_built
    c = index._cache
    for hop in (1, 2):
        code_u = index.code_u1 if hop == 1 else index.code_u2
        res = index.res_codes1 if hop == 1 else index.res_codes2
        cells = np.arange(5)
        x_hat = reconstruct_exact(code_u[cells], c["books_cent"])[:, None, :] + reconstruct_exact(
            res[cells], c[f"books_res{hop}"]
        )
        for q in queries[:2]:
            q_rot = (index.rotation.astype(np.float64) @ q.astype(np.float64))[None, None, :]
            want = (x_hat * q_rot).sum(-1)
            if index.config.metric == "l2":
                want = want - 0.5 * (x_hat.astype(np.float64) ** 2).sum(-1)
            got = _slot_scores(index, q, hop, cells)
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-3 * np.abs(want).max())


def test_reference_bridge_dummy_rows_and_dedup(palette2_built: Built) -> None:
    index, _, queries = palette2_built
    narrow = index.with_probes(1, index.config.k2 // 2)  # one Hop-1 row cannot reach every Hop-2 color
    duplicates = 0
    for idx in (index, narrow):
        cfg = idx.config
        for q in queries:
            tr = idx.reference_query(q, top_k=10_000)
            base1 = idx._prepare(q[None, :])[2]
            # route: per color argmax (smallest id on ties), ordered by (-score, id)
            for color, cell in enumerate(idx.cell_at(1, np.arange(cfg.p1), tr.targets_1)):
                members = np.flatnonzero(idx.layout1.colors == color)
                assert cell == members[np.argmax(base1[0][members])]
            assert sorted(tr.route_1.tolist(), key=lambda k: (-base1[0][k], k)) == tr.route_1.tolist()
            # bridge: best Hop-1 slot score per color_2, ties -> smaller row_2; unhit -> row 0 masked
            winners = idx.cell_at(1, np.arange(cfg.p1), tr.targets_1)
            scores = _slot_scores(idx, q, 1, winners).ravel()
            best: dict[int, tuple[float, int]] = {}
            for (c2, r2), s in zip(idx.ptrs1[winners].reshape(-1, 2).tolist(), scores.tolist(), strict=True):
                if c2 not in best or (-s, r2) < (-best[c2][0], best[c2][1]):
                    best[c2] = (s, r2)
            assert len(tr.rows_2) == cfg.p2  # RTT 2 always sends P_2 queries
            assert tr.hit_mask.tolist() == [c in best for c in range(cfg.p2)]
            assert [tr.rows_2[c] for c in range(cfg.p2)] == [best[c][1] if c in best else 0 for c in range(cfg.p2)]
            # online dedup over hit rows only: unique doc_ids, max slot score, ordered by (-score, doc_id)
            hit_colors = np.flatnonzero(tr.hit_mask)
            cells2 = idx.cell_at(2, hit_colors, tr.rows_2[hit_colors])
            slot_docs = idx.layout2.cells[cells2].ravel().tolist()
            top: dict[int, float] = {}
            for doc, s in zip(slot_docs, _slot_scores(idx, q, 2, cells2).ravel().tolist(), strict=True):
                top[doc] = max(top.get(doc, -math.inf), s)
            want = sorted(top, key=lambda doc: (-top[doc], doc))
            assert tr.top_ids.tolist() == want and tr.top_scores.tolist() == [top[doc] for doc in want]
            duplicates += len(slot_docs) - len(top)
    assert not tr.hit_mask.all()  # the narrow index produced dummy rows
    assert duplicates > 0  # padded copies put some docs in several hit Hop-2 cells


def test_search_matches_reference_and_recall(palette2_built: Built) -> None:
    index, x, queries = palette2_built
    for top_k in (None, 0, 1, 5, 10, 100, 10_000):
        refs = [index.reference_query(q, top_k=top_k) for q in queries]
        for bs in (1, 3, 256):
            results = index.search(queries, top_k=top_k, batch_size=bs)
            assert len(results) == len(queries)
            for res, tr in zip(results, refs, strict=True):
                assert np.array_equal(res.positions, tr.top_ids)
                assert np.array_equal(res.scores, tr.top_scores)
                assert res.n_hit == int(tr.hit_mask.sum()) and 1 <= res.n_hit <= index.config.p2
    assert index.search(queries[:0], top_k=10) == []
    results = index.search(queries, top_k=10)
    exact = x @ queries.T if index.config.metric == "ip" else x @ queries.T - 0.5 * (x * x).sum(1, keepdims=True)
    hits = [int(np.argmax(exact[:, i])) in res.positions for i, res in enumerate(results)]
    assert np.mean(hits) >= 0.8


def test_search_session_hoisting_and_exact_ties_zero_ulp(palette2_built: Built) -> None:
    index, _, queries = palette2_built
    v_6_12 = index
    v_6_8 = index.with_probes(6, 8)
    v_6_4 = index.with_probes(6, 4)
    v_3_9 = index.with_probes(3, 9)
    v_3_5 = index.with_probes(3, 5)
    session = Palette2SearchSession(index, queries, chunk_size=3)
    assert v_6_12.layout1.colors is not None and v_3_9.layout1.colors is not None
    session.prepare_routes([(6, v_6_12.layout1.colors), (3, v_3_9.layout1.colors)])
    for group in ([v_6_12, v_6_8, v_6_4], [v_3_9, v_3_5]):
        for top_k in (None, 7, 100):
            batch_out = session.search_group(group, top_k=top_k)
            for idx, got in zip(group, batch_out, strict=True):
                for q, res in zip(queries, got, strict=True):
                    tr = idx.reference_query(q, top_k=top_k)
                    assert np.array_equal(res.positions, tr.top_ids)
                    assert np.array_equal(res.scores, tr.top_scores)
                    assert res.n_hit == int(tr.hit_mask.sum())
    with pytest.raises(ValueError, match="share the same Hop-1"):
        session.search_group([v_6_12, v_3_9], top_k=10)

    # Force exact float32 ties across Hop-1 routing, Bridge row selection, and Hop-2 doc deduplication.
    tied = Palette2Index(
        index.config,
        index.rotation_int8,
        index.rotation_scales,
        index.cb_cent,
        index.cb_res1,
        index.cb_res2,
        index.layout1,
        index.layout2,
        np.zeros_like(index.code_u1),
        np.zeros_like(index.code_u2),
        np.zeros_like(index.res_codes1),
        np.zeros_like(index.res_codes2),
        index.ptrs1,
    )
    for top_k in (None, 5, 50):
        for q, res in zip(queries, tied.search(queries, top_k=top_k), strict=True):
            tr = tied.reference_query(q, top_k=top_k)
            assert np.array_equal(res.positions, tr.top_ids)
            assert np.array_equal(res.scores, tr.top_scores)
            assert res.n_hit == int(tr.hit_mask.sum())

    bad_colors1 = np.zeros(index.config.k1, dtype=np.int32)
    with pytest.raises(ValueError, match="colors must cover"):
        index.with_probes(2, index.config.p2, colors=(bad_colors1, index.layout2.colors))


def test_evaluate_reports_p_hit(palette2_built: Built) -> None:
    index, x, queries = palette2_built
    qids = [f"q{i}" for i in range(len(queries))]
    qrels = {qid: {str(int(np.argmax(x @ q))): 1} for qid, q in zip(qids, queries, strict=True)}
    report = evaluate_palette2(index, queries, qrels, query_ids=qids, top_k=10)
    n_hit = [int(index.reference_query(q).hit_mask.sum()) for q in queries]
    assert [row["n_hit"] for row in report["per_query"]] == n_hit
    assert report["P_hit"] == pytest.approx(np.mean(n_hit))
    narrow = evaluate_palette2(index.with_probes(1, index.config.k2 // 2), queries, qrels, query_ids=qids, top_k=10)
    assert narrow["P_hit"] < index.config.k2 // 2  # one Hop-1 row cannot hit every Hop-2 color


def test_save_load_roundtrip(palette2_built: Built, tmp_path: Path) -> None:
    index, _, queries = palette2_built
    index.save(tmp_path / "idx")
    loaded = Palette2Index.load(tmp_path / "idx")
    assert loaded.config == index.config
    for name, arr in index.arrays().items():
        assert np.array_equal(loaded.arrays()[name], arr), name
    a, b = index.reference_query(queries[0]), loaded.reference_query(queries[0])
    assert np.array_equal(a.top_ids, b.top_ids) and np.array_equal(a.top_scores, b.top_scores)
    np.save(tmp_path / "idx" / "ptrs1.npy", np.zeros((2, 2), dtype=np.uint16))
    with pytest.raises(ValueError):
        Palette2Index.load(tmp_path / "idx")


def test_with_probes_and_layout_fn_match_fresh_build(
    palette2_corpus: Callable[..., tuple], palette2_config: Callable[..., object]
) -> None:
    x, q = palette2_corpus(seed=1)
    cfg = palette2_config("ip")
    calls: list[tuple[int, int, int]] = []

    def layout_fn(vectors: np.ndarray, hop_cfg: IndexConfig) -> ClusterLayout:
        calls.append((hop_cfg.n_clusters, hop_cfg.max_cluster_size, hop_cfg.resolved_num_colors))
        return build_clusters(vectors, hop_cfg)

    base = Palette2Index.build(x, cfg, layout_fn=layout_fn)
    assert calls == [(cfg.k1, cfg.h1, cfg.p1), (cfg.k2, cfg.h2, cfg.p2)]
    fresh = Palette2Index.build(x, palette2_config("ip", p1=3, p2=7))
    moved = base.with_probes(3, 7)
    for name, arr in fresh.arrays().items():
        assert np.array_equal(moved.arrays()[name], arr), name
    assert np.array_equal(moved.reference_query(q[0]).top_ids, fresh.reference_query(q[0]).top_ids)


def test_tables_cache_and_supplied_probe_colors_are_bit_identical(
    palette2_built: Built, palette2_corpus: Callable[..., tuple]
) -> None:
    index, x, q = palette2_built
    store: dict[str, dict[str, np.ndarray]] = {}
    fits: list[int] = []

    def tables_cache(fit: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        if "t" not in store:
            fits.append(1)
            store["t"] = {name: np.array(arr, copy=True) for name, arr in fit().items()}
        return store["t"]

    for _ in range(2):
        cached = Palette2Index.build(x, index.config, tables_cache=tables_cache)
        assert set(store["t"]) == set(TABLE_ARRAYS) and len(fits) == 1
        for name, arr in index.arrays().items():
            got = cached.arrays()[name]
            assert got.dtype == arr.dtype and np.array_equal(got, arr), name
    recolored = index.with_probes(3, 7)
    supplied = index.with_probes(3, 7, colors=(recolored.layout1.colors, recolored.layout2.colors))
    for name, arr in recolored.arrays().items():
        assert np.array_equal(supplied.arrays()[name], arr), name
    assert np.array_equal(supplied.reference_query(q[0]).top_scores, recolored.reference_query(q[0]).top_scores)
    with pytest.raises(ValueError, match="tables must hold"):
        Palette2Index.build(x, index.config, tables_cache=lambda fit: {"rotation_int8": store["t"]["rotation_int8"]})


def test_cli_build2_eval2(
    palette2_corpus: Callable[..., tuple], prepared_inputs: Callable[..., Path], tmp_path: Path
) -> None:
    x, q = palette2_corpus(seed=2)
    n, d = x.shape
    docs = [f"d{i}" for i in range(n)]
    qrels = {f"q{i}": {docs[int(np.argmax(x @ q[i]))]: 1} for i in range(len(q))}
    inputs = prepared_inputs(x, q, qrels, docs, [f"q{i}" for i in range(len(q))])
    out = tmp_path / "p2"
    budget = palette2_dict_bytes(d, d, 32) + 34 * 24
    build = ["build2", "--inputs_dir", str(inputs), "--b2", "32", "--opq_dim", str(d)]
    planned = [*build, "--budget_bytes", str(budget), "--alpha1", "12", "--alpha2", "4"]  # sqrt(rho N) = 48.99
    assert main([*planned, "--output_dir", str(out), "--h2", "16"]) == 0
    index = Palette2Index.load(out)
    geometry = (index.config.k1, index.config.h1, index.config.k2, index.config.h2, index.config.p1, index.config.p2)
    assert geometry == (24, 100, 150, 16, 6, 12)  # P_1 = round(5.88), P_2 = round(12.25)
    assert main([*planned, "--output_dir", str(tmp_path / "kappa"), "--kappa", "6.25"]) == 0  # K_2 = 150 -> H_2 = 16
    assert Palette2Index.load(tmp_path / "kappa").config == index.config
    explicit = ["--k1", "24", "--h1", "100", "--k2", "150", "--p1", "6", "--p2", "12", "--h2", "16"]
    assert main([*build, *explicit, "--output_dir", str(tmp_path / "explicit")]) == 0
    assert Palette2Index.load(tmp_path / "explicit").config == index.config
    with pytest.raises(SystemExit):
        main([*planned, "--output_dir", str(tmp_path / "both"), "--h2", "16", "--kappa", "6.25"])  # mutually exclusive
    with pytest.raises(SystemExit):
        main([*planned, "--output_dir", str(tmp_path / "neither")])  # one of --h2 / --kappa is required
    assert main([*planned[:-2], "--output_dir", str(tmp_path / "no_alpha2"), "--h2", "16"]) == 1
    assert main([*planned, *explicit[:2], "--h2", "16", "--output_dir", str(tmp_path / "mixed")]) == 1
    assert main([*build, *explicit[:-2], "--kappa", "6.25", "--output_dir", str(tmp_path / "explicit_kappa")]) == 1
    assert (out / "qrels.json").is_file() and (out / "inputs_manifest.json").is_file()
    ev = tmp_path / "ev"
    assert main(["eval2", "--index_dir", str(out), "--output_dir", str(ev), "--metrics", "R@10", "RR@10"]) == 0
    summary = json.loads((ev / "summary.json").read_text())
    assert summary["metrics"]["R@10"] >= 0.8 and summary["costs"]["client_state_bytes"] <= budget
    assert 0 < summary["P_hit"] <= index.config.p2
    assert len((ev / "per_query.jsonl").read_text().splitlines()) == len(q)
    assert main([*build, "--h2", "16", "--alpha1", "12", "--alpha2", "4", "--output_dir", str(tmp_path / "bad")]) == 1


def test_load_palette2_search_ext(tmp_path: Path) -> None:
    lib = load_palette2_search_ext()
    assert isinstance(lib, ctypes.CDLL) and load_palette2_search_ext() is lib
    custom = load_palette2_search_ext(cache_dir=tmp_path)
    assert isinstance(custom, ctypes.CDLL) and any(tmp_path.glob("palette2_search_*.so"))
