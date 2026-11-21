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

"""Tests for src/palette/metrics/{retrieval,reach,bytes}.py and routing/payload experiments."""

from __future__ import annotations

import json
import math
import os
import subprocess
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import experiments.cache as exp_cache
import experiments.helpers as exp_helpers
import experiments.payload as exp_payload
import experiments.routing as exp_routing
import palette.clustering as pal_clustering
import palette.prepare as pal_prepare
from experiments.cache import array_fingerprint
from experiments.helpers import corpus_array, dense_baseline, prepare_eval_arrays
from experiments.payload import (
    DEFAULT_HEADLINE_METRIC,
    evaluate_payload_point,
    pareto_frontier,
    run_payload_experiment,
)
from experiments.payload import (
    main as payload_main,
)
from experiments.representation import (
    evaluate_representation,
    run_representation_experiment,
)
from experiments.routing import (
    _mean_unique_candidates,
    evaluate_routing_point,
    run_routing_sweep,
)
from experiments.routing import (
    main as routing_main,
)
from palette.config import IndexConfig
from palette.evaluation import evaluate_index
from palette.indexer import build_index
from palette.metrics import (
    GoldCells,
    client_state_bytes,
    compute_index_costs,
    compute_reinspire_costs,
    compute_retrieval_metrics,
    flatten_pir_costs,
    judged_qrels,
    mean_reach,
    measures_for,
    query_reaches,
    ranked_run,
    validate_eval_inputs,
)
from palette.metrics.bytes import (
    ALPHA_GRID,
    DEFAULT_ALPHA,
    MAX_COLORS,
    REINSPIRE_KEY_BITS,
    REINSPIRE_RESPONSE_BODY_BITS,
    GeometryPlan,
    InfeasibleGeometry,
    alpha_grid,
    alpha_min,
    choose_h,
    choose_k,
    choose_p,
    dictionary_bytes,
    plan_geometry,
    realized_alpha,
    reinspire_from_geometry,
)
from palette.metrics.reach import PreparedReach
from palette.metrics.retrieval import (
    DEFAULT_METRICS,
    evaluate_search_positions,
    positions_to_run,
    prepare_retrieval_eval,
)
from palette.metrics.server_work import (
    REINSPIRE_PACKING_KEY_SAMPLES,
    REINSPIRE_SELECTOR_BITS,
    REINSPIRE_TALL_SELECTOR_BITS,
    RING_DEGREE,
    SOURCE_REVISIONS,
    compute_pir_server_work,
    server_work_from_geometry,
)
from palette.prepare import load_inputs
from palette.representations import PQRepresentation
from palette.search import PreparedSearch, route_scores
from tests.conftest import CallCounter, make_eval_problem, make_synthetic_index


def test_retrieval_metrics_and_helpers() -> None:
    qrels = {"q1": {"d1": 2, "d2": 1, "d3": 0}, "q2": {"d4": 1}, "q3": {}}
    runs = {
        "q1": [{"doc_id": "d0", "rank": 1}, {"doc_id": "d2", "rank": 2}, {"doc_id": "d1", "rank": 3}],
        "q2": [{"doc_id": "d9", "rank": 1}],
    }
    agg, per_q = compute_retrieval_metrics(qrels, runs, ["RR", "RR@10", "R@2", "R@10", "nDCG@10"])
    assert pytest.approx(per_q["q1"]["RR"]) == 0.5 and pytest.approx(per_q["q1"]["R@2"]) == 0.5
    assert pytest.approx(per_q["q1"]["R@10"]) == 1.0 and per_q["q2"]["RR"] == 0.0 and per_q["q3"]["RR"] == 0.0
    assert pytest.approx(agg["RR"]) == 0.5 / 3.0

    _, per_q_thresh2 = compute_retrieval_metrics(qrels, runs, ["RR"], relevance_threshold=2)
    assert pytest.approx(per_q_thresh2["q1"]["RR"]) == 1.0 / 3.0

    with pytest.raises(ValueError, match="duplicate"):
        ranked_run([{"doc_id": "d1", "rank": 1}, {"doc_id": "d1", "rank": 2}])
    with pytest.raises(ValueError, match="unknown retrieval metric"):
        measures_for(["BAD@10"])


def test_rank_graded_qrels_give_k_recall_and_1nn_rr() -> None:
    rng = np.random.default_rng(0)
    truth = {f"q{i}": rng.permutation(30)[:10].tolist() for i in range(5)}
    ranked = {qid: rng.permutation(30).tolist() for qid in truth}
    qrels = {qid: {str(d): 10 - r for r, d in enumerate(gt)} for qid, gt in truth.items()}
    runs = {qid: [{"doc_id": str(d), "rank": r} for r, d in enumerate(ids, 1)] for qid, ids in ranked.items()}
    _, per_q = compute_retrieval_metrics(qrels, runs, ["R@1", "R@5", "R@10", "R@20", "P@5", "RR", "RR@3"])
    for qid, gt in truth.items():
        top, row = ranked[qid], per_q[qid]
        for k in (1, 5, 10, 20):
            assert row[f"R@{k}"] == pytest.approx(len(set(top[:k]) & set(gt[:k])) / min(k, 10))
        assert row["P@5"] == row["R@5"]
        assert row["RR"] == pytest.approx(1 / (top.index(gt[0]) + 1))
        assert row["RR@3"] == (row["RR"] if top.index(gt[0]) < 3 else 0.0)


def test_graded_beir_qrels_keep_plain_threshold() -> None:
    qrels = {"q1": {"d1": 2, "d2": 1}, "q2": {"d3": 2, "d4": 1}, "q3": {"d5": 1}}
    runs = {qid: [{"doc_id": d, "rank": r} for r, d in enumerate(sorted(j, reverse=True), 1)] for qid, j in qrels.items()}
    _, per_q = compute_retrieval_metrics(qrels, runs, ["RR", "R@1"])
    assert per_q["q1"] == {"RR": 1.0, "R@1": 0.5} and per_q["q3"] == {"RR": 1.0, "R@1": 1.0}


def test_reach_over_members_and_padding() -> None:
    cells = np.array([[0, 1, 4, 5], [2, 3, 0, 1]], dtype=np.int32)
    n_members = np.array([2, 2], dtype=np.int32)

    assert query_reaches(cells, [[0], [0]], [{0, 4}, set()], n_members, include_padding=True) == [1.0]
    assert query_reaches(cells, [[0], [0]], [{0, 4}, set()], n_members, include_padding=False) == [0.5]
    assert query_reaches(cells, [[0]], [set()], n_members) == []
    assert mean_reach(cells, [[0], [1]], [{0, 4}, {2, 5}], n_members, include_padding=True) == 0.75

    qrels, doc_ids = {"q1": {"doc0": 1, "doc4": 1}, "q2": {"doc9": 0}}, [f"doc{i}" for i in range(6)]
    gold_padded = GoldCells(cells, qrels, doc_ids=doc_ids, n_members=n_members, include_padding=True)
    gold_members = GoldCells(cells, qrels, doc_ids=doc_ids, n_members=n_members, include_padding=False)
    assert gold_padded.for_query("q1", [0]) == 1.0 and gold_members.for_query("q1", [0]) == 0.5
    assert gold_padded.for_query("q2", [0]) is None


@pytest.mark.parametrize(
    ("dtype", "coloring", "n_probe", "n_bits", "opq_dim"),
    [("fp16", "equitable", 2, 8, 8), ("fp32", "off", 4, 4, None), ("int8", "equitable", 2, 8, 8)],
)
def test_pir_byte_models_and_index_costs(
    dtype: str, coloring: str, n_probe: int, n_bits: int, opq_dim: int | None
) -> None:
    v_rein = compute_reinspire_costs(
        corpus_documents=100_000, rows_per_query=[250, 250, 250, 250], docs_per_row=128, payload_bits_per_doc=256
    )
    assert v_rein["total_communication_bytes"] == v_rein["upload_bytes"] + v_rein["download_bytes"]

    x = np.random.default_rng(42).standard_normal((80, 16)).astype(np.float32)
    cfg = IndexConfig(
        n_clusters=8, max_cluster_size=16, n_probe=n_probe, coloring=coloring,  # type: ignore[arg-type]
        m_subvectors=4, n_bits=n_bits, opq_dim=opq_dim, dtype=dtype, seed=0,  # type: ignore[arg-type]
    )
    index = build_index(x, cfg)
    costs = compute_index_costs(index)
    colored = coloring != "off"
    assert costs["dtype"] == dtype and costs["reinspire"]["status"] == "modeled"
    assert costs["client_color_bytes"] == (2 * index.n_cells if colored else 0)
    assert costs["client_state_bytes"] == client_state_bytes(
        index.n_cells, index.dim, cfg.m_subvectors, n_bits=n_bits, opq_dim=opq_dim,
        dtype=dtype, colored=colored, n_train=len(x),
    )
    assert "reinspire_total_communication_bytes" in flatten_pir_costs(costs)


def test_reinspire_costs_and_server_work_accept_unequal_color_rows() -> None:
    """Unequal per-color heights R_i are costed per color, never padded to a common height."""
    ceil_div = lambda a, b: -(-a // b)
    round_up_32 = lambda m: ceil_div(m, 32) * 32

    key_bundle = 4 * ceil_div(RING_DEGREE * REINSPIRE_KEY_BITS, 8)
    h, bits = 20, 48 * 8
    row_bytes = h * bits // 8
    row_u16 = ceil_div(row_bytes, 2)

    for rows, sel_bits in (
        ([37, 5, 120, 1], REINSPIRE_SELECTOR_BITS),
        ([1, 120, 5, 37], REINSPIRE_SELECTOR_BITS),
        ([37, 5, 9_000, 1], REINSPIRE_TALL_SELECTOR_BITS),
        ([32_768, 32_769], REINSPIRE_TALL_SELECTOR_BITS),
    ):
        p = len(rows)
        mask_bits = 25 if max(rows) <= 32768 else 26
        reply = ceil_div(RING_DEGREE * mask_bits, 8) + ceil_div(RING_DEGREE * REINSPIRE_RESPONSE_BODY_BITS, 8)
        kw = {"corpus_documents": 100_000, "rows_per_query": rows, "docs_per_row": h, "payload_bits_per_doc": bits}
        costs, work = compute_reinspire_costs(**kw), compute_pir_server_work(**kw)

        assert costs["rows_per_query"] == work["rows_per_query"] == costs["physical_rows_per_query"] == rows
        assert costs["P"] == work["P"] == p
        assert costs["selector_bits"] == work["selector_bits"] == sel_bits
        assert costs["centered_db"] is work["centered_db"] is True

        per_color_sel = [ceil_div(m * sel_bits, 8) for m in rows]
        assert costs["selector_bytes_per_query"] == per_color_sel
        assert (costs["key_bundle_upload_bytes"], costs["selector_upload_bytes"]) == (key_bundle, sum(per_color_sel))
        assert costs["upload_bytes"] == key_bundle + sum(per_color_sel)

        n_resp = ceil_div(p * row_u16, RING_DEGREE)
        assert costs["response_ciphertexts"] == work["counts"]["response_ciphertexts"] == n_resp
        assert costs["download_bytes"] == n_resp * reply
        assert costs["total_communication_bytes"] == costs["upload_bytes"] + costs["download_bytes"]

        simd_rows = sum(round_up_32(m) for m in rows)
        assert simd_rows < p * round_up_32(max(rows))
        assert costs["server_storage_bytes"] == work["server_storage_bytes"] == work["counts"]["server_storage_bytes"] == simd_rows * row_u16 * 2
        assert work["counts"]["database_scalar_macs"] == simd_rows * row_u16
        assert work["counts"]["packing_scalar_macs"] == 2 * RING_DEGREE**2 * n_resp

        samples = sum(g["num_samples"] for g in costs["reinspire_selector_groups"])
        assert work["counts"]["client_selector_encryptions"] == samples
        assert work["counts"]["client_rlwe_samples"] == costs["grouped_rlwe_samples"] == samples + REINSPIRE_PACKING_KEY_SAMPLES
        assert [s["rows"] for g in costs["reinspire_selector_groups"] for s in g["slices"]] == rows

        packing = work["packing"]
        assert packing == costs["packing"]
        assert packing["logical_table_rows"] == packing["encoded_table_rows"] == sum(rows)
        assert (packing["extra_table_rows"], packing["reinspire_extra_simd_rows"]) == (0, simd_rows - sum(rows))

        pos_costs, pos_work = compute_reinspire_costs(rows, row_bytes), compute_pir_server_work(rows, row_bytes)
        for key in ("upload_bytes", "download_bytes", "server_storage_bytes"):
            assert pos_costs[key] == costs[key], key
        assert pos_work["server_storage_bytes"] == work["server_storage_bytes"]
        assert pos_work["database_scalar_macs"] == work["counts"]["database_scalar_macs"]

    rows = [37, 5, 120, 1]
    phys = [ceil_div(m, 2) for m in rows]
    b2, b2_work = compute_reinspire_costs(rows, row_bytes, bundle_rows=2), compute_pir_server_work(rows, row_bytes, bundle_rows=2)
    assert b2["physical_rows_per_query"] == phys
    assert b2["selector_bytes_per_query"] == [ceil_div(m * REINSPIRE_SELECTOR_BITS, 8) for m in phys]
    assert b2["server_storage_bytes"] == b2_work["server_storage_bytes"] == sum(round_up_32(m) for m in phys) * 2 * row_u16 * 2
    assert b2["response_ciphertexts"] == ceil_div(len(rows) * 2 * row_u16, RING_DEGREE)


def test_routing_and_payload_experiments() -> None:
    prob = make_eval_problem(64, 16, 8, seed=9)
    scores, colors = np.array([0.1, 0.9, 0.8, 0.2], dtype=np.float32), np.array([0, 0, 1, 1], dtype=np.int32)
    np.testing.assert_array_equal(route_scores(scores, 2, colors=None), [1, 2])
    np.testing.assert_array_equal(route_scores(scores, 2, colors=colors), [1, 2])

    routing_res = run_routing_sweep(
        prob.x, prob.q, prob.rel_pos, n_probes=(1, 2), colorings=("off", "equitable"), n_clusters=8, max_cluster_size=16
    )
    assert len(routing_res["rows"]) == 4

    payload_res = run_payload_experiment(
        prob.x, prob.q, prob.qrels,
        points=[
            {"n_clusters": 8, "max_cluster_size": 16, "n_probe": 1, "m_subvectors": 4},
            {"n_clusters": 8, "max_cluster_size": 16, "n_probe": 2, "m_subvectors": 8},
        ],
    )
    assert len(payload_res["rows"]) == 2 and len(pareto_frontier(payload_res["rows"])) >= 1
    for row in payload_res["rows"]:
        row_u16 = -(-row["H_eff"] * row["B"] // 2)
        assert row["ciphertext_count"] == -(-row["P"] * row_u16 // 2048)
        assert row["ciphertexts_per_color"] == -(-row_u16 // 2048)

    direct_routing = evaluate_routing_point(
        prob.x, prob.q, prob.rel_pos, n_clusters=8, max_cluster_size=16, n_probe=2, coloring="equitable"
    )
    row3 = routing_res["rows"][3]
    assert {key: row3[key] for key in direct_routing} == direct_routing
    assert (row3["alpha"], row3["rho"], row3["alpha_feasible"]) == (1.0, 2.0, False)
    assert row3["alpha_hat"] == pytest.approx(2 * 16 / (2 * 64) ** 0.5)

    direct_payload = evaluate_payload_point(
        prob.x, prob.q, prob.qrels, n_clusters=8, max_cluster_size=16, n_probe=2, m_subvectors=8
    )
    direct_payload["dense_MRR100"] = payload_res["rows"][1]["dense_MRR100"]
    assert payload_res["rows"][1] == direct_payload


def test_costs_use_h_eff_when_corpus_is_smaller_than_max_cluster_size() -> None:
    prob = make_eval_problem(64, 16, 6, seed=0)
    cfg = lambda h: IndexConfig(n_clusters=4, max_cluster_size=h, n_probe=2, m_subvectors=4, train_size=64)

    exact, oversized = build_index(prob.x, cfg(64)), build_index(prob.x, cfg(5000))
    assert oversized.h_eff == 64
    oversized_costs = compute_index_costs(oversized)
    assert oversized_costs == compute_index_costs(exact)
    assert oversized_costs["geometry"]["H"] == 64 and oversized_costs["padded_slots"] == oversized.n_cells * 64

    point = {"n_clusters": 4, "n_probe": 2, "m_subvectors": 4, "train_size": 64}
    exact_row = evaluate_payload_point(prob.x, prob.q, prob.qrels, max_cluster_size=64, **point)
    oversized_row = evaluate_payload_point(prob.x, prob.q, prob.qrels, max_cluster_size=5000, **point)
    assert (oversized_row["H"], oversized_row["H_eff"]) == (5000, 64)
    for key in ("payload_bytes", "ciphertexts_per_color", "ciphertext_count"):
        assert oversized_row[key] == exact_row[key]
    assert oversized_row["payload_bytes"] == 2 * 64 * 4


def test_budget_sweeps_only_label_capacity_failures_infeasible() -> None:
    prob = make_eval_problem(64, 16, 4, seed=1)

    with pytest.raises(ValueError, match="divisible by pq_m=5"):
        run_routing_sweep(prob.x, prob.q, prob.rel_pos, n_probes=(1,), colorings=("off",), budgets_mib=(1.0,), m_subvectors=5, train_size=64)
    with pytest.raises(ValueError, match="same length"):
        run_routing_sweep(prob.x, prob.q, prob.rel_pos[:-1], n_probes=(1,), colorings=("off",), budgets_mib=(1.0,), train_size=64)
    with pytest.raises(ValueError, match="dtype must be one of"):
        run_payload_experiment(prob.x, prob.q, prob.qrels, budgets_mib=(1.0,), bytes_per_doc=(4,), alphas=(1.0,), dtype="fp64", train_size=64)  # type: ignore[arg-type]
    for bad_alpha in (0, -1.0, True, float("inf")):
        with pytest.raises(ValueError, match="alphas values must be a positive finite number"):
            run_payload_experiment(prob.x, prob.q, prob.qrels, budgets_mib=(1.0,), bytes_per_doc=(4,), alphas=(bad_alpha,), train_size=64)

    routing = run_routing_sweep(prob.x, prob.q, prob.rel_pos, n_probes=(1,), colorings=("off",), budgets_mib=(1e-6,), train_size=64)
    payload = run_payload_experiment(prob.x, prob.q, prob.qrels, budgets_mib=(1e-6,), bytes_per_doc=(4,), alphas=(1.0, 2.0), train_size=64)
    auto = run_payload_experiment(prob.x, prob.q, prob.qrels, budgets_mib=(1e-6,), bytes_per_doc=(4,), train_size=64)
    assert [r["alpha"] for r in payload["rows"]] == [1.0, 2.0] and [r["alpha"] for r in auto["rows"]] == [None]
    for row in (*routing["rows"], *payload["rows"], *auto["rows"]):
        assert row["status"] == "infeasible" and row["feasible"] is False and "cannot fit" in row["reason"]


def test_routing_and_payload_stage_cache_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prob = make_eval_problem(64, 16, 6, seed=17)
    spy = CallCounter(monkeypatch)
    spy.wrap(exp_cache, "fit_pq", "routing_fit_pq")
    spy.wrap(exp_routing, "pq_lut", "routing_pq_lut")

    routing_out = tmp_path / "routing_out"
    res1 = run_routing_sweep(
        prob.x, prob.q, prob.rel_pos, n_probes=(1, 2), colorings=("off",),
        alpha=math.sqrt(0.5), m_subvectors=4, output_dir=routing_out,
    )
    assert (spy["routing_fit_pq"], spy["routing_pq_lut"]) == (1, 1)
    assert (routing_out / "routing.json").is_file() and (routing_out / "routing.csv").is_file()
    assert (routing_out / "cache" / "points").is_dir()

    spy.wrap(pal_clustering, "kmeans_fit")
    res2 = run_routing_sweep(
        prob.x, prob.q, prob.rel_pos, n_probes=(1, 2), colorings=("off",),
        alpha=math.sqrt(0.5), m_subvectors=4, output_dir=routing_out,
    )
    assert res2 == res1 and (spy["kmeans_fit"], spy["routing_fit_pq"]) == (0, 1)

    res3 = run_routing_sweep(
        prob.x, prob.q, prob.rel_pos, n_probes=(1, 2), colorings=("off", "equitable"),
        alpha=math.sqrt(0.5), m_subvectors=4, output_dir=routing_out,
    )
    assert len(res3["rows"]) == 4
    assert (spy["kmeans_fit"], spy["routing_fit_pq"], spy["routing_pq_lut"]) == (0, 1, 2)
    assert not (routing_out / "cache" / "arrays").exists()

    spy.wrap(exp_cache, "fit_pq", "payload_fit_pq")
    payload_out = tmp_path / "payload_out"
    pt1 = {"n_clusters": 8, "max_cluster_size": 16, "n_probe": 1, "m_subvectors": 4, "coloring": "off"}
    pt2 = {"n_clusters": 8, "max_cluster_size": 16, "n_probe": 2, "m_subvectors": 4, "coloring": "equitable"}
    p_res1 = run_payload_experiment(prob.x, prob.q, prob.qrels, points=[pt1], output_dir=payload_out)
    assert (spy["kmeans_fit"], spy["payload_fit_pq"]) == (1, 1)

    p_res2 = run_payload_experiment(prob.x, prob.q, prob.qrels, points=[pt1, pt2], output_dir=payload_out)
    assert p_res2["rows"][0] == p_res1["rows"][0]
    assert (spy["kmeans_fit"], spy["payload_fit_pq"]) == (1, 1)


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "int8"])
@pytest.mark.parametrize("coloring", ["off", "equitable"])
def test_evaluate_index_agrees_with_payload_and_routing_and_byte_models(dtype: str, coloring: str) -> None:
    prob = make_eval_problem(80, 16, 8, seed=51)
    cfg = IndexConfig(
        metric="ip", n_clusters=8, max_cluster_size=16, n_probe=2,
        coloring=coloring, num_colors=2 if coloring != "off" else None,  # type: ignore[arg-type]
        m_subvectors=4, n_bits=8, opq_dim=8, dtype=dtype, train_size=len(prob.x), seed=0,  # type: ignore[arg-type]
    )
    index = build_index(prob.x, cfg)
    eval_rep = evaluate_index(index, prob.q, prob.qrels, query_ids=prob.qids, doc_ids=prob.docs, top_k=100)
    costs = compute_index_costs(index, n_probe=2)
    common: dict[str, Any] = {
        "n_clusters": 8, "max_cluster_size": 16, "n_probe": 2, "m_subvectors": 4,
        "coloring": coloring, "opq_dim": 8, "dtype": dtype, "metric": "ip", "train_size": len(prob.x), "seed": 0,
    }
    payload_pt = evaluate_payload_point(
        prob.x, prob.q, prob.qrels, n_bits=8, doc_ids=prob.docs, query_ids=prob.qids, top_k=100, **common
    )
    routing_pt = evaluate_routing_point(prob.x, prob.q, prob.rel_pos, **common)
    reach_key = "reach_colored@2" if coloring != "off" else "reach@2"
    assert eval_rep["metrics"]["RR@100"] == pytest.approx(payload_pt["RR@100"])
    assert eval_rep["metrics"]["R@10"] == pytest.approx(payload_pt["R@10"])
    assert eval_rep["metrics"][reach_key] == pytest.approx(payload_pt["reach"])
    assert payload_pt["reach"] == pytest.approx(routing_pt["reach"])
    assert (
        costs["client_state_bytes"] == payload_pt["client_state_bytes"] == routing_pt["routing_state_bytes"]
        == client_state_bytes(8, 16, 4, n_bits=8, opq_dim=8, dtype=dtype, colored=coloring != "off", n_train=len(prob.x))
    )
    assert payload_pt["reinspire_total_bytes"] == costs["reinspire"]["total_communication_bytes"]


def test_stage_cache_reuse_matches_fresh_uncached_execution(tmp_path: Path) -> None:
    prob = make_eval_problem(64, 16, 6, seed=63)
    cache_dir = tmp_path / "shared_cache"
    r_kw: dict[str, Any] = {"n_clusters": 8, "max_cluster_size": 16, "m_subvectors": 4, "opq_dim": 8, "dtype": "int8"}

    run_routing_sweep(prob.x, prob.q, prob.rel_pos, n_probes=(1,), colorings=("off",), cache_dir=cache_dir, **r_kw)
    assert run_routing_sweep(prob.x, prob.q, prob.rel_pos, n_probes=(2,), colorings=("equitable",), cache_dir=cache_dir, **r_kw) == (
        run_routing_sweep(prob.x, prob.q, prob.rel_pos, n_probes=(2,), colorings=("equitable",), cache_dir=None, **r_kw)
    )

    pt_base: dict[str, Any] = {"n_clusters": 8, "max_cluster_size": 16, "m_subvectors": 4, "opq_dim": 8, "dtype": "int8"}
    run_payload_experiment(prob.x, prob.q, prob.qrels, points=[{**pt_base, "n_probe": 1, "coloring": "off"}], cache_dir=cache_dir)
    pt_eq = [{**pt_base, "n_probe": 2, "coloring": "equitable"}]
    assert run_payload_experiment(prob.x, prob.q, prob.qrels, points=pt_eq, cache_dir=cache_dir) == (
        run_payload_experiment(prob.x, prob.q, prob.qrels, points=pt_eq, cache_dir=None)
    )

    rep_kw: dict[str, Any] = {"representations": ("opq", "pca_tiptoe"), "opq_dim": 16, "dtype": "int8"}
    run_representation_experiment(prob.x, prob.q, prob.qrels, budgets=(8,), cache_dir=cache_dir, **rep_kw)
    assert run_representation_experiment(prob.x, prob.q, prob.qrels, budgets=(16,), cache_dir=cache_dir, **rep_kw) == (
        run_representation_experiment(prob.x, prob.q, prob.qrels, budgets=(16,), cache_dir=None, **rep_kw)
    )


def test_routing_and_payload_cli_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared_inputs: Callable[..., Path]
) -> None:
    k_fp32 = choose_k(1000, 16, None, 1024, colored=True)
    assert k_fp32 == 1024 // (4 * 16 + 2) and client_state_bytes(k_fp32, 16, None, colored=True) <= 1024
    k_pq = choose_k(1000, 16, 4, 32_768, opq_dim=8, dtype="int8", colored=True, n_train=64)
    assert 1 <= k_pq <= 1000 and client_state_bytes(k_pq, 16, 4, opq_dim=8, dtype="int8", colored=True, n_train=64) <= 32_768
    assert dictionary_bytes(16, 4, opq_dim=8, dtype="int8", n_train=64) > 0
    with pytest.raises(InfeasibleGeometry):
        choose_k(1000, 16, None, 32, colored=True)

    assert (choose_h(1000, 16, rho=2.0), choose_h(1000, 16), choose_h(1000, 17, rho=2.0)) == (125, 125, 118)
    assert (choose_h(1000, 16, rho=1.0), choose_h(1000, 1000, rho=1.0), choose_h(10, 1, rho=2.0)) == (63, 1, 10)
    for bad_args, bad_kw in (((0, 16), {}), ((1000, 0), {}), ((1000, 16), {"rho": 0.5})):
        with pytest.raises(ValueError):
            choose_h(*bad_args, **bad_kw)

    prob = make_eval_problem(64, 16, 6, seed=77, doc_prefix="d", qid_prefix="q")
    inp_dir = prepared_inputs(prob.x, prob.q, prob.qrels, prob.docs, prob.qids)

    routing_out = tmp_path / "routing_cli"
    rc_routing = routing_main([
        "--inputs", str(inp_dir), "--output", str(routing_out), "--n-probes", "1", "2",
        "--colorings", "off", "equitable", "--budgets-mib", "0.0001", "0.05", "--rho", "2.0",
        "--m-subvectors", "4", "--opq-dim", "8", "--dtype", "int8", "--metric", "l2",
        "--train-size", "32", "--top-k", "10", "--batch-size", "16", "--query-batch-size", "2", "--seeds", "0",
    ])
    assert rc_routing == 0
    cli_routing = json.loads((routing_out / "routing.json").read_text(encoding="utf-8"))
    direct_routing = run_routing_sweep(
        prob.x, prob.q, prob.rel_pos, n_probes=(1, 2), colorings=("off", "equitable"),
        budgets_mib=(0.0001, 0.05), rho=2.0, m_subvectors=4, opq_dim=8, dtype="int8",
        metric="l2", train_size=32, top_k=10, batch_size=16, query_batch_size=2, seeds=(0,),
    )
    assert cli_routing == direct_routing
    assert any(r["status"] == "infeasible" and not r["feasible"] for r in cli_routing["rows"])
    assert any(r["status"] == "complete" and r["feasible"] for r in cli_routing["rows"])

    routing_fp32 = run_routing_sweep(
        prob.x, prob.q, prob.rel_pos, colorings=("off", "equitable"),
        budgets_mib=(0.00001, 0.0004, 0.01), alpha=math.sqrt(0.5), m_subvectors=None,
    )
    infeasible_fp32 = [r for r in routing_fp32["rows"] if r["status"] == "infeasible"]
    complete_fp32 = [r for r in routing_fp32["rows"] if r["status"] == "complete"]
    assert len(infeasible_fp32) == 2 and all("cannot fit" in r["reason"] and r["alpha_feasible"] is None for r in infeasible_fp32)
    assert [(r["n_clusters"], r["n_probe"], r["alpha_feasible"]) for r in complete_fp32] == [
        (6, 1, False), (6, 1, False), (64, 4, True), (64, 4, True)
    ]
    for r in complete_fp32:
        assert r["routing_state_bytes"] <= r["budget_bytes"]
        assert r["n_probe"] == choose_p(64, r["n_clusters"], math.sqrt(0.5))
        assert r["max_cluster_size"] == choose_h(64, r["n_clusters"])
        assert r["alpha_hat"] == pytest.approx(r["n_probe"] * r["max_cluster_size"] / math.sqrt(128))
        assert (r["alpha"], r["rho"]) == (math.sqrt(0.5), 2.0)

    with pytest.raises(ValueError, match="divide effective dimension"):
        run_payload_experiment(prob.x, prob.q, prob.qrels, bytes_per_doc=(5,))

    spy = CallCounter(monkeypatch)
    spy.wrap(exp_cache, "fit_pq")
    payload_out = tmp_path / "payload_cli"
    rc_payload = payload_main([
        "--inputs", str(inp_dir), "--output", str(payload_out), "--budgets-mib", "0.0001", "0.05", "0.1",
        "--bytes-per-doc", "4", "8", "--alphas", "0.125", "0.25", "4", "--rho", "2.0",
        "--opq-dim", "8", "--dtype", "int8", "--metric", "l2", "--top-k", "10",
        "--train-size", "32", "--batch-size", "16", "--query-batch-size", "2", "--seed", "0",
    ])
    assert rc_payload == 0 and spy["fit_pq"] == 2
    assert (payload_out / "payload.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    cli_payload = json.loads((payload_out / "payload.json").read_text(encoding="utf-8"))
    infeasible_rows = [r for r in cli_payload["rows"] if r["status"] == "infeasible"]
    complete_rows = [r for r in cli_payload["rows"] if r["status"] == "complete"]
    assert len(infeasible_rows) == 10 and sum("cannot fit" in r["reason"] for r in infeasible_rows) == 6
    assert sum(r["reason"].startswith("alpha=0.125 < sqrt(rho*N)/K") for r in infeasible_rows) == 4
    assert len(complete_rows) == 8
    for r in complete_rows:
        assert r["feasible"] is True and r["client_state_bytes"] <= r["budget_bytes"]
        assert (r["rho"], r["K"], r["P"]) == (2.0, 64, choose_p(64, 64, r["alpha"]))
        assert r["alpha_hat"] == pytest.approx(r["P"] * r["H"] / math.sqrt(128))
        assert (r["P"], r["coloring"]) == ((1, "off") if r["alpha"] == 0.25 else (23, "localsearch"))
    assert all(r["status"] == "complete" for r in cli_payload["frontier"])

    direct_payload = run_payload_experiment(
        prob.x, prob.q, prob.qrels, budgets_mib=(0.0001, 0.05, 0.1), bytes_per_doc=(4, 8),
        alphas=(0.125, 0.25, 4.0), rho=2.0, opq_dim=8, dtype="int8", doc_ids=prob.docs,
        query_ids=prob.qids, top_k=10, metric="l2", train_size=32, batch_size=16, query_batch_size=2, seed=0,
    )
    assert cli_payload == direct_payload


def test_choose_p() -> None:
    n = 5000
    assert (choose_p(n, 250, 1.0), choose_p(n, 350, 1.0), choose_p(n, 249, 1.0)) == (3, 4, 2)
    assert (choose_p(n, 200, 2.0, rho=2.0), choose_p(n, 400, 1.0, rho=8.0), choose_p(n, 100, 0.25)) == (4, 2, 1)
    assert alpha_min(n, 100) == pytest.approx(1.0) and alpha_min(n, 400) == pytest.approx(0.25)
    assert realized_alpha(n, 3, 40) == pytest.approx(1.2) and realized_alpha(n, 3, 40, rho=8.0) == pytest.approx(0.6)
    assert choose_p(n, 100, 100.0) == 100
    with pytest.raises(InfeasibleGeometry, match="P=101"):
        choose_p(n, 100, 101.0)
    big, k = 10**8, 2 * MAX_COLORS
    assert choose_p(big, k, MAX_COLORS * 14142.1356 / k) == MAX_COLORS
    with pytest.raises(InfeasibleGeometry, match="65536"):
        choose_p(big, k, (MAX_COLORS + 1) * 14142.1356 / k)
    for bad_alpha in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            choose_p(n, 100, bad_alpha)
    with pytest.raises(ValueError, match="rho"):
        choose_p(n, 100, 1.0, rho=0.5)


def test_plan_geometry_alpha() -> None:
    n, msmarco = 3_213_835, {"opq_dim": 384, "dtype": "int8", "n_train": 1_000_000}
    gp = plan_geometry(n, 768, 1 << 19, 96, alpha=2.0, **msmarco)  # type: ignore[arg-type]
    assert (gp.n_clusters, gp.max_cluster_size, gp.n_probe) == (1302, 4937, 1)
    assert gp.coloring == "off" and gp.num_colors is None and gp.alpha == 2.0 and gp.alpha_feasible
    assert gp.alpha_hat == pytest.approx(1.947, abs=5e-4) and gp.max_cluster_size == choose_h(n, gp.n_clusters)
    assert [plan_geometry(n, 768, 8 << 20, 96, alpha=a, **msmarco).n_probe for a in ALPHA_GRID] == [
        8, 16, 32, 64, 129, 257, 515, 1029, 2059
    ]  # fmt: skip  # type: ignore[arg-type]

    for alpha in (0.5, 1.0, 3.0):
        for rho in (1.0, 2.0, 4.0):
            plan = plan_geometry(100_000, 16, 1 << 20, 4, alpha=alpha, rho=rho)
            k, h = plan.n_clusters, plan.max_cluster_size
            assert isinstance(plan, GeometryPlan) and h == choose_h(100_000, k, rho=rho)
            assert plan.n_probe == choose_p(100_000, k, alpha, rho=rho)
            assert plan.alpha_hat == realized_alpha(100_000, plan.n_probe, h, rho=rho)
            assert plan.alpha_feasible == (alpha >= alpha_min(100_000, k, rho=rho))
            assert (plan.coloring == "off") == (plan.n_probe == 1)
            assert plan.num_colors == (None if plan.n_probe == 1 else plan.n_probe)

    tiny = plan_geometry(64, 16, 32_768, 4, alpha=0.01)
    assert tiny.n_probe == 1 and tiny.coloring == "off" and not tiny.alpha_feasible
    assert tiny.alpha_hat == pytest.approx(tiny.max_cluster_size / (2 * 64) ** 0.5)
    assert plan_geometry(64, 16, 32_768, 4) == plan_geometry(64, 16, 32_768, 4, alpha=DEFAULT_ALPHA)
    multi = plan_geometry(64, 16, 32_768, 4, alpha=4.0)
    assert multi.n_probe > 1 and multi.coloring == "localsearch" and multi.alpha_feasible
    assert plan_geometry(64, 16, 32_768, 4, alpha=4.0, coloring="equitable").coloring == "equitable"

    with pytest.raises(InfeasibleGeometry):
        plan_geometry(1000, 16, 8, 4)
    with pytest.raises(InfeasibleGeometry, match="P="):
        plan_geometry(64, 16, 32_768, 4, alpha=1e6)
    for bad_alpha in (0.0, -2.0):
        with pytest.raises(ValueError, match="alpha"):
            plan_geometry(64, 16, 32_768, 4, alpha=bad_alpha)
    with pytest.raises(TypeError):
        plan_geometry(64, 16, 32_768, 4, 2048)  # type: ignore[misc]
    with pytest.raises(ValueError, match="coloring"):
        plan_geometry(64, 16, 32_768, 4, coloring="bogus")  # type: ignore[arg-type]


def test_alpha_grid() -> None:
    assert ALPHA_GRID == (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
    n, msmarco = 3_213_835, {"opq_dim": 384, "dtype": "int8", "n_train": 1_000_000}
    k = choose_k(n, 768, 192, 1 << 19, **msmarco)  # type: ignore[arg-type]
    assert alpha_grid(n, k) == (4.0, 8.0, 16.0, 32.0, 64.0)
    wide_k = choose_k(n, 768, 96, 8 << 20, **msmarco)  # type: ignore[arg-type]
    assert alpha_grid(n, wide_k) == ALPHA_GRID

    assert alpha_grid(5000, 200) == (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
    assert alpha_grid(5000, 200, rho=8.0) == (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
    for kk in (1302, 7000, wide_k):
        grid = alpha_grid(n, kk)
        probes = [choose_p(n, kk, a) for a in grid]
        assert len(set(probes)) == len(probes) and all(a >= alpha_min(n, kk) for a in grid)
    assert alpha_grid(64, 16) == (1.0, 2.0, 4.0, 8.0)  # P <= K filters 16..64
    assert alpha_grid(5000, 2 * MAX_COLORS) == ALPHA_GRID[:-1]  # P <= MAX_COLORS filters 64
    assert alpha_grid(5000, 10) == (16.0, 32.0, 64.0)
    assert alpha_grid(5000, 1) == ()
    with pytest.raises(ValueError, match="rho"):
        alpha_grid(5000, 10, rho=0.5)


def test_payload_headline_metric_pareto_frontier(tmp_path: Path, prepared_inputs: Callable[..., Path]) -> None:
    assert DEFAULT_HEADLINE_METRIC == "RR@100"
    x = np.random.default_rng(0).normal(0.0, 1e-3, size=(280, 16)).astype(np.float32)
    x[:140, 0], x[:140, 1], x[0, 1] = 20.0, -0.5, 1.5
    x[140:, 0], x[140:, 1], x[140:143, 1], x[143, 1] = -20.0, -0.5, 5.0, 3.0

    q = np.zeros((2, 16), dtype=np.float32)
    q[0, :2], q[1, :2] = (0.05, 1.0), (0.05, 0.8)
    docs, qids, qrels = [f"d{i}" for i in range(len(x))], ["q0", "q1"], {"q0": {"d0": 1}, "q1": {"d143": 1}}
    pts = [
        {"n_clusters": 2, "max_cluster_size": 140, "n_probe": p, "m_subvectors": 16, "coloring": "off"}
        for p in (1, 2)
    ]

    res_default = run_payload_experiment(x, q, qrels, points=pts, doc_ids=docs, query_ids=qids, top_k=10, train_size=len(x), seed=0)
    res_r10 = run_payload_experiment(
        x, q, qrels, points=pts, headline_metric="R@10", doc_ids=docs, query_ids=qids, top_k=10, train_size=len(x), seed=0
    )
    assert [(r["P"], r["ciphertext_count"], r["RR@100"], r["R@10"]) for r in res_r10["rows"]] == [
        (1, 1, pytest.approx(0.50), pytest.approx(0.50)),
        (2, 2, pytest.approx(0.225), pytest.approx(1.00)),
    ]
    assert [r["P"] for r in res_default["frontier"]] == [1] and [r["P"] for r in res_r10["frontier"]] == [1, 2]
    assert res_r10["frontier"] == pareto_frontier(res_r10["rows"], x_key="ciphertext_count", y_key="R@10")

    inp_dir = prepared_inputs(x, q, qrels, docs, qids)
    cli_out = tmp_path / "payload_r10_cli"
    rc = payload_main([
        "--inputs", str(inp_dir), "--output", str(cli_out), "--budgets-mib", f"{16_425 / (1 << 20):.8f}",
        "--bytes-per-doc", "16", "--alphas", "9", "17", "--rho", "1.0",
        "--headline-metric", "R@10", "--top-k", "10", "--train-size", "280", "--seed", "0",
    ])
    assert rc == 0
    cli_json = json.loads((cli_out / "payload.json").read_text(encoding="utf-8"))
    assert [r["P"] for r in cli_json["rows"]] == [1, 2] and [r["P"] for r in cli_json["frontier"]] == [1, 2]
    assert cli_json["frontier"] == pareto_frontier(cli_json["rows"], x_key="ciphertext_count", y_key="R@10")


def test_routing_alpha_planning() -> None:
    prob = make_eval_problem(200, 16, 4, seed=5)
    common: dict[str, Any] = {"colorings": ("off",), "m_subvectors": 4, "opq_dim": 8, "dtype": "int8", "train_size": 64}
    probe = run_routing_sweep(prob.x, prob.q, prob.rel_pos, n_probes=(1, 3, 20), **common)
    assert [(r["n_clusters"], r["n_probe"]) for r in probe["rows"]] == [(20, 1), (60, 3), (200, 20)]
    for r in probe["rows"]:
        assert r["max_cluster_size"] == choose_h(200, r["n_clusters"]) and (r["alpha"], r["rho"]) == (1.0, 2.0)
    assert [r["alpha_feasible"] for r in probe["rows"]] == [True, True, False]

    half = run_routing_sweep(prob.x, prob.q, prob.rel_pos, n_probes=(2,), alpha=0.5, rho=4.0, **common)["rows"][0]
    assert half["n_clusters"] == 2 * round(math.sqrt(800) / 0.5)
    assert half["max_cluster_size"] == choose_h(200, half["n_clusters"], rho=4.0)

    budgets = (7e-4, 1e-3, 2e-3)
    budget = run_routing_sweep(prob.x, prob.q, prob.rel_pos, budgets_mib=budgets, alpha=2.0, **common)
    for mib, r in zip(budgets, budget["rows"], strict=True):
        plan = plan_geometry(200, 16, round(mib * (1 << 20)), 4, alpha=2.0, opq_dim=8, dtype="int8", n_train=64)
        assert (r["n_clusters"], r["max_cluster_size"], r["n_probe"]) == (plan.n_clusters, plan.max_cluster_size, plan.n_probe)
        assert r["alpha_feasible"] is plan.alpha_feasible and r["alpha_hat"] == pytest.approx(plan.alpha_hat)
    assert choose_k(200, 16, 4, round(7e-4 * (1 << 20)), opq_dim=8, dtype="int8", n_train=64) == 2
    assert [(r["n_probe"], r["alpha_feasible"], r["status"]) for r in budget["rows"]] == [
        (1, False, "complete"), (5, True, "complete"), (20, True, "complete")
    ]


def test_readonly_and_mmap_corpus_zero_copy_zero_warnings_and_cache_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prepared_inputs: Callable[..., Path]
) -> None:
    """Read-only and mmap corpus arrays stay zero-copy, emit zero warnings, and share cache keys with writable arrays."""
    prob = make_eval_problem(64, 16, 6, seed=77, doc_prefix="d", qid_prefix="q")
    inp_dir = prepared_inputs(prob.x, prob.q, prob.qrels, prob.docs, prob.qids)

    v_mmap, q_mmap, _, _, _ = load_inputs(inp_dir)
    assert not v_mmap.flags.writeable and not q_mmap.flags.writeable

    x_eval, q_eval, docs_eval, qids_eval = prepare_eval_arrays(v_mmap, q_mmap, prob.docs, prob.qids)
    assert x_eval is v_mmap and not x_eval.flags.writeable and x_eval.flags.c_contiguous
    assert q_eval.flags.writeable and q_eval.flags.c_contiguous
    assert docs_eval is prob.docs and qids_eval is prob.qids
    assert array_fingerprint(x_eval) == array_fingerprint(prob.x)

    x_ro = prob.x.copy()
    x_ro.setflags(write=False)
    assert not x_ro.flags.writeable and array_fingerprint(x_ro) == array_fingerprint(prob.x)

    x_f64, x_strided = corpus_array(prob.x.astype(np.float64)), corpus_array(prob.x[:, ::2])
    assert x_f64.dtype == np.float32 and x_f64.flags.writeable and x_f64.flags.c_contiguous
    assert x_strided.dtype == np.float32 and x_strided.flags.writeable and x_strided.flags.c_contiguous

    def _cache_relpaths(root: Path) -> set[str]:
        cache_root = root / "cache"
        return {p.relative_to(cache_root).as_posix() for p in cache_root.rglob("*") if p.is_file()}

    rot_dir, pay_dir = tmp_path / "mmap_rot", tmp_path / "mmap_pay"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # 1. Read-only vs writable parity & cache-key equality across int8 OPQ + localsearch.
        pay_kw: dict[str, Any] = {
            "doc_ids": prob.docs, "query_ids": prob.qids, "budgets_mib": (0.01,), "bytes_per_doc": (4,),
            "alphas": (1.0, 2.0), "opq_dim": 8, "dtype": "int8", "train_size": 32, "batch_size": 16,
        }
        pay_ro = run_payload_experiment(x_ro, prob.q, prob.qrels, output_dir=tmp_path / "pay_ro", **pay_kw)
        pay_rw = run_payload_experiment(prob.x, prob.q, prob.qrels, output_dir=tmp_path / "pay_rw", **pay_kw)
        rot_kw: dict[str, Any] = {
            "n_probes": (1, 2), "colorings": ("off", "equitable", "localsearch"), "alpha": math.sqrt(0.5),
            "m_subvectors": 4, "opq_dim": 8, "dtype": "int8", "train_size": 32, "batch_size": 16,
        }
        rot_ro = run_routing_sweep(x_ro, prob.q, prob.rel_pos, output_dir=tmp_path / "rot_ro", **rot_kw)
        rot_rw = run_routing_sweep(prob.x, prob.q, prob.rel_pos, output_dir=tmp_path / "rot_rw", **rot_kw)
        assert pay_ro == pay_rw and rot_ro == rot_rw
        assert _cache_relpaths(tmp_path / "pay_ro") == _cache_relpaths(tmp_path / "pay_rw")
        assert _cache_relpaths(tmp_path / "rot_ro") == _cache_relpaths(tmp_path / "rot_rw")

        # 2. Warm mmap caches, then verify zero full-corpus torch_array copies on cached resume/expansion.
        run_routing_sweep(
            v_mmap, q_mmap, prob.rel_pos, n_probes=(1, 2), colorings=("off",),
            alpha=math.sqrt(0.5), m_subvectors=4, train_size=16, batch_size=16, output_dir=rot_dir,
        )
        run_payload_experiment(
            v_mmap, q_mmap, prob.qrels, doc_ids=prob.docs, query_ids=prob.qids, budgets_mib=(0.01,),
            bytes_per_doc=(4,), alphas=(1.0,), train_size=16, batch_size=16, kmeans_train_size=16, output_dir=pay_dir,
        )

        mods = [
            __import__(m, fromlist=["torch_array"])
            for m in (
                "palette.math", "palette.clustering", "palette.representations.pq",
                "experiments.helpers", "experiments.routing", "experiments.payload",
            )
        ]
        spy = CallCounter(monkeypatch)
        spy.wrap(
            mods[0], "torch_array", "corpus_copies", also=mods[1:],
            pred=lambda res, arr, **_: getattr(arr, "shape", None) == prob.x.shape and res is not arr,
        )

        run_routing_sweep(
            v_mmap, q_mmap, prob.rel_pos, n_probes=(1, 2), colorings=("equitable",),
            alpha=math.sqrt(0.5), m_subvectors=4, train_size=16, batch_size=16, output_dir=rot_dir,
        )
        run_payload_experiment(
            v_mmap, q_mmap, prob.qrels, doc_ids=prob.docs, query_ids=prob.qids, budgets_mib=(0.01,),
            bytes_per_doc=(8,), alphas=(1.0, 2.0), train_size=16, batch_size=16, kmeans_train_size=16, output_dir=pay_dir,
        )
        assert spy["corpus_copies"] == 0


def test_judged_qrels_and_validate_eval_inputs() -> None:
    qrels = {"a": {"d1": 1}, "b": {"d2": 0, "d3": 2}, "c": {"d4": 1}}
    judged = judged_qrels(qrels, ["b", "a", "z"])
    assert judged == {"b": {"d2": 0, "d3": 2}, "a": {"d1": 1}, "z": {}} and list(judged) == ["b", "a", "z"]
    judged["a"]["d9"] = 1
    assert "d9" not in qrels["a"]

    x, q = np.zeros((4, 3), dtype=np.float32), np.zeros((2, 3), dtype=np.float32)
    validate_eval_inputs(x, q)
    validate_eval_inputs(x, q, ["0", "1", "2", "3"], ["q0", "q1"])
    for args, match in (
        ((x, np.zeros((2, 4), dtype=np.float32)), "width"),
        ((x, q[0]), "2D"),
        ((x[:0], q), "2D"),
        ((x, q, ["0", "1", "2"]), "doc_ids has 3 entries"),
        ((x, q, ["0", "0", "2", "3"]), "doc_ids must be unique"),
        ((x, q, None, ["q0", "q0"]), "query_ids must be unique"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_eval_inputs(*args)


def test_query_subset_metrics_ignore_unevaluated_qrels() -> None:
    rng = np.random.default_rng(91)
    x = rng.standard_normal((64, 16)).astype(np.float32)
    docs = [str(i) for i in range(len(x))]
    qrels_all = {str(i): {str(i): 1} for i in range(10)}
    q_sub, qids_sub = x[:5].copy(), [str(i) for i in range(5)]
    qrels_sub = {qid: qrels_all[qid] for qid in qids_sub}

    dense_super, _ = dense_baseline(q_sub, x, qrels_all, docs, qids_sub, top_k=10)
    dense_exact, _ = dense_baseline(q_sub, x, qrels_sub, docs, qids_sub, top_k=10)
    assert dense_super == dense_exact and dense_super["RR@10"] == pytest.approx(1.0)

    rep = PQRepresentation(m_subvectors=8, n_bits=8, train_size=len(x), seed=0).fit(x)
    rep_kw: dict[str, Any] = {"doc_ids": docs, "query_ids": qids_sub, "top_k": 10, "fit": False}
    rep_super = evaluate_representation(rep, x, q_sub, qrels_all, **rep_kw)
    rep_exact = evaluate_representation(rep, x, q_sub, qrels_sub, **rep_kw)
    assert rep_super["metrics"] == rep_exact["metrics"] and set(rep_super["per_query"]) == set(qids_sub)

    point = {"n_clusters": 4, "max_cluster_size": 32, "n_probe": 2, "m_subvectors": 4, "coloring": "off"}
    run_kw: dict[str, Any] = {"doc_ids": docs, "query_ids": qids_sub, "top_k": 10, "train_size": len(x)}
    assert evaluate_payload_point(x, q_sub, qrels_all, **point, **run_kw) == evaluate_payload_point(x, q_sub, qrels_sub, **point, **run_kw)
    assert run_payload_experiment(x, q_sub, qrels_all, points=[point], **run_kw) == run_payload_experiment(x, q_sub, qrels_sub, points=[point], **run_kw)
    assert run_representation_experiment(x, q_sub, qrels_all, budgets=(8,), representations=("pq",), **run_kw) == (
        run_representation_experiment(x, q_sub, qrels_sub, budgets=(8,), representations=("pq",), **run_kw)
    )

    for args in (
        (x, rng.standard_normal((3, 8)).astype(np.float32)),
        (x, x[0]),
        (x, q_sub, ["0"] * len(x), qids_sub),
        (x, q_sub, docs, ["0"] * len(q_sub)),
    ):
        with pytest.raises(ValueError):
            prepare_eval_arrays(*args)
    with pytest.raises(ValueError, match="width"):
        run_routing_sweep(x, rng.standard_normal((3, 8)).astype(np.float32), [{0}] * 3)


def test_gen4_tall_byte_models_bundle_rows_and_from_geometry() -> None:
    assert SOURCE_REVISIONS["reinspire"] == "22931f18c9789210c07dc389d83d13dbb152db7f"
    assert set(SOURCE_REVISIONS) == {"reinspire", "tiptoe", "pacmann"}

    base_geom = {
        "K": 2048, "P": 1, "H": 1, "colored": False, "rows_per_color": None,
        "corpus_documents": 2048, "payload_bits_excluding_ids": 32768,
    }
    for bad_br in (-1, True, False, 1.5, "2"):
        with pytest.raises(ValueError, match="bundle_rows"):
            compute_reinspire_costs([2048], 4096, bundle_rows=bad_br)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bundle_rows"):
            reinspire_from_geometry(base_geom, bundle_rows=bad_br)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bundle_rows"):
            server_work_from_geometry(base_geom, bundle_rows=bad_br)  # type: ignore[arg-type]

    tall_geom = {
        "K": 32_000, "P": 8, "H": 20, "colored": True,
        "rows_per_color": {str(i): 4000 for i in range(8)},
        "corpus_documents": 640_000, "payload_bits_excluding_ids": 48 * 8,
    }
    rein_def, rein_r1 = reinspire_from_geometry(tall_geom), reinspire_from_geometry(tall_geom, bundle_rows=1)
    assert rein_def == rein_r1 and rein_def["bundle_rows"] == 1
    assert server_work_from_geometry(tall_geom, threads=32)["bundle_rows"] == 1

    for br, want_br in ((0, 3), (2, 2)):
        r = reinspire_from_geometry(tall_geom, bundle_rows=br)
        sw = server_work_from_geometry(tall_geom, bundle_rows=br, threads=32)
        assert (r["status"], r["bundle_rows"], sw["status"], sw["bundle_rows"]) == ("modeled", want_br, "counted", want_br)
    assert reinspire_from_geometry(tall_geom, bundle_rows=0)["total_communication_bytes"] < rein_r1["total_communication_bytes"]

    tall_index = make_synthetic_index(k=8192, p=1, h=48, m_sub=64, d=64, coloring="off", seed=123)
    idx_costs_def, idx_costs_auto = compute_index_costs(tall_index), compute_index_costs(tall_index, bundle_rows=0)
    v_def, v_auto = idx_costs_def["reinspire"], idx_costs_auto["reinspire"]
    assert v_def["bundle_rows"] == idx_costs_def["server_work"]["bundle_rows"] == 1
    assert v_def["server_storage_bytes"] == 8192 * (48 * 64)
    assert (v_auto["bundle_rows"], v_auto["server_storage_bytes"]) == (2, 4096 * (2 * 48 * 64))
    assert v_auto["total_communication_bytes"] < v_def["total_communication_bytes"]


def test_payload_precomputed_inputs_match_and_hoist_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prepared_inputs: Callable[..., Path]
) -> None:
    prob = make_eval_problem(64, 16, 6, seed=104, doc_prefix="doc_", qid_prefix="q_")
    qrels = {
        prob.qids[i]: {prob.docs[i]: 2, prob.docs[(i + 10) % len(prob.x)]: 0, "outside_corpus": 1}
        for i in range(len(prob.q))
    }
    qrels["unused_query"] = {prob.docs[0]: 1}

    prepared = exp_helpers.prepare_eval_arrays(prob.x, prob.q, prob.docs, prob.qids)
    judged = judged_qrels(qrels, prob.qids)
    rel_pos = exp_helpers.relevant_positions_from_qrels(judged, prob.docs, prob.qids)
    assert rel_pos == [[i] for i in range(len(prob.q))]
    assert exp_helpers.relevant_positions_from_qrels({prob.qids[0]: {prob.docs[0]: 0}}, prob.docs, prob.qids) == [[] for _ in prob.qids]

    for coloring, dtype in (("off", "fp32"), ("equitable", "int8")):
        kw: dict[str, Any] = {
            "n_clusters": 8, "max_cluster_size": 16, "n_probe": 2, "m_subvectors": 4, "coloring": coloring,
            "dtype": dtype, "doc_ids": prob.docs, "query_ids": prob.qids, "top_k": 10, "train_size": len(prob.x), "seed": 3,
        }
        assert evaluate_payload_point(
            prob.x, prob.q, qrels, **kw, prepared=prepared, rel_positions=rel_pos, judged=judged
        ) == evaluate_payload_point(prob.x, prob.q, qrels, **kw)

    spy = CallCounter(monkeypatch)
    spy.wrap(exp_payload, "prepare_eval_arrays", "prep")
    spy.wrap(exp_payload, "relevant_positions_from_qrels", "rel")
    spy.wrap(exp_payload, "judged_qrels", "judged")

    grid_res = run_payload_experiment(
        prob.x, prob.q, qrels, doc_ids=prob.docs, query_ids=prob.qids,
        budgets_mib=(0.01, 0.02), bytes_per_doc=(4, 8), alphas=(1.0, 2.0), top_k=10, train_size=len(prob.x),
    )
    assert sum(r["status"] == "complete" for r in grid_res["rows"]) == 8
    assert (spy["prep"], spy["rel"], spy["judged"]) == (1, 1, 1)

    spy.wrap(pal_prepare, "validate_eval_inputs", "val", also=[exp_helpers])
    inp_dir = prepared_inputs(prob.x, prob.q, qrels, prob.docs, prob.qids)
    rc = exp_payload.main([
        "--inputs", str(inp_dir), "--output", str(tmp_path / "cli_payload"),
        "--budgets-mib", "0.01", "--bytes-per-doc", "4", "--alphas", "1.0", "2.0", "--top-k", "10",
    ])
    assert rc == 0 and (spy["val"], spy["prep"]) == (1, 1)


def test_stage_cache_releases_between_cells_only_when_disk_backed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prob = make_eval_problem(64, 16, 6, seed=208)
    instances: list[exp_cache.StageCache] = []
    release_counts: list[int] = []

    class _TrackedStageCache(exp_cache.StageCache):
        def __init__(self, cache_dir: str | Path | None = None) -> None:
            super().__init__(cache_dir)
            self.idx = len(instances)
            instances.append(self)
            release_counts.append(0)

        def release(self) -> None:
            release_counts[self.idx] += 1
            super().release()

    monkeypatch.setattr(exp_payload, "StageCache", _TrackedStageCache)
    monkeypatch.setattr(exp_routing, "StageCache", _TrackedStageCache)

    pts = [
        {"n_clusters": 8, "max_cluster_size": 16, "n_probe": 1, "m_subvectors": 4, "coloring": "off"},
        {"n_clusters": 8, "max_cluster_size": 16, "n_probe": 2, "m_subvectors": 4, "coloring": "equitable"},
        {"n_clusters": 4, "max_cluster_size": 24, "n_probe": 2, "m_subvectors": 8, "coloring": "equitable"},
    ]
    cases: tuple[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any], bool, int], ...] = (
        (run_payload_experiment, (prob.x, prob.q, prob.qrels), {"budgets_mib": (0.01, 0.02), "bytes_per_doc": (4, 8), "alphas": (1.0, 2.0), "train_size": 64, "output_dir": tmp_path / "pay_disk"}, True, 4),
        (run_payload_experiment, (prob.x, prob.q, prob.qrels), {"points": pts, "train_size": 64, "output_dir": tmp_path / "pay_points_disk"}, True, 2),
        (run_payload_experiment, (prob.x, prob.q, prob.qrels), {"budgets_mib": (0.01,), "bytes_per_doc": (4, 8), "alphas": (1.0,), "train_size": 64}, False, 0),
        (run_routing_sweep, (prob.x, prob.q, prob.rel_pos), {"n_probes": (1, 2), "colorings": ("off", "equitable"), "alpha": math.sqrt(0.5), "m_subvectors": 4, "train_size": 64, "output_dir": tmp_path / "rot_disk"}, True, 2),
        (run_routing_sweep, (prob.x, prob.q, prob.rel_pos), {"n_probes": (1, 2), "colorings": ("off", "equitable"), "alpha": math.sqrt(0.5), "m_subvectors": 4, "train_size": 64}, False, 0),
    )
    for fn, args, kw, disk_backed, want_releases in cases:
        fn(*args, **kw)
        assert (instances[-1].cache_dir is not None) is disk_backed
        assert release_counts[-1] == want_releases
        assert (instances[-1]._mem == {}) if disk_backed else (len(instances[-1]._mem) > 0)


def test_prepared_retrieval_eval_parity_across_qrel_regimes() -> None:
    rng = np.random.default_rng(4242)
    n_docs = 500
    docs = [f"doc_{i}" for i in range(n_docs)]
    qids = [f"q_{i}" for i in range(40)]
    all_metrics = [
        *DEFAULT_METRICS, "RR@1", "RR@5", "R@1", "R@5",
        "P@1", "P@5", "P@10", "nDCG@1", "nDCG@5", "nDCG@10", "nDCG@100",
    ]
    positions_list = [
        np.empty(0, dtype=np.int32)
        if qi % 9 == 0
        else rng.choice(n_docs, size=4 if qi % 5 == 0 else 100, replace=False).astype(np.int32)
        for qi in range(len(qids))
    ]

    def _check_parity(
        qrels: dict[str, dict[str, int]], doc_id_seq: list[str] | None, *, threshold: int = 1, exact_default: bool = False
    ) -> None:
        runs = {
            qid: positions_to_run(pos, np.linspace(1.0, 0.01, num=len(pos), dtype=np.float32), doc_id_seq)
            for qid, pos in zip(qids, positions_list, strict=True)
        }
        want_agg, want_pq = compute_retrieval_metrics(
            judged_qrels(qrels, qids), runs, all_metrics, relevance_threshold=threshold
        )
        prep = prepare_retrieval_eval(qrels, doc_id_seq, qids, all_metrics, relevance_threshold=threshold)
        got_agg, got_pq = evaluate_search_positions(prep, positions_list)
        got_agg_fast, got_pq_empty = evaluate_search_positions(prep, positions_list, include_per_query=False)
        assert got_pq_empty == {} and got_agg_fast == got_agg
        got_map_agg, _ = prep.evaluate(dict(zip(qids[:30], positions_list[:30], strict=True)))
        assert set(got_map_agg) == set(all_metrics)

        for name in all_metrics:
            assert want_agg[name] is not None and got_agg[name] is not None
            tol = 0.0 if (exact_default and name in DEFAULT_METRICS) else 1e-15
            assert abs(float(got_agg[name]) - float(want_agg[name])) <= tol
            for qid in qids:
                assert abs(got_pq[qid][name] - want_pq[qid][name]) <= tol

    binary_qrels: dict[str, dict[str, int]] = {"extra_unlisted_q": {docs[0]: 1}}
    for qi, qid in enumerate(qids):
        if qi % 7 == 0:
            binary_qrels[qid] = {}
        elif qi % 11 == 0:
            binary_qrels[qid] = {docs[0]: 0}
        else:
            picks = rng.choice(60, size=5, replace=False)
            binary_qrels[qid] = {**{docs[int(p)]: 1 for p in picks}, f"oob_doc_{qi}": 1}
    assert bool((prepare_retrieval_eval(binary_qrels, docs, qids).all_rel_pos <= -2).any())
    _check_parity(binary_qrels, docs, threshold=1, exact_default=True)

    graded_qrels = {
        qid: {**{docs[int(p)]: int(rng.choice([-1, 0, 1, 2, 3])) for p in rng.choice(n_docs, size=8, replace=False)}, f"oob_hi_{qi}": 3}
        for qi, qid in enumerate(qids)
        if qi % 8 != 0
    }
    for thresh in (1, 2, 3):
        _check_parity(graded_qrels, docs, threshold=thresh)

    sift_qrels = {
        qid: {docs[int(d)]: 100 - r for r, d in enumerate(rng.choice(n_docs, size=100, replace=False))}
        for qid in qids[:20]
    }
    _check_parity(sift_qrels, docs, threshold=1, exact_default=True)

    none_doc_qrels = {qid: {str(int(rng.integers(0, n_docs))): 2, "00": 1, "non_numeric_oob": 3} for qid in qids}
    _check_parity(none_doc_qrels, None, threshold=1)

    mat_pos = np.stack([rng.choice(n_docs, size=25, replace=False).astype(np.int32) for _ in qids])
    prep_2d = prepare_retrieval_eval(graded_qrels, docs, qids, DEFAULT_METRICS)
    agg_2d, _ = evaluate_search_positions(prep_2d, mat_pos, include_per_query=False)
    runs_2d = {qid: positions_to_run(mat_pos[i], np.arange(25, 0, -1, dtype=np.float32), docs) for i, qid in enumerate(qids)}
    want_2d, _ = compute_retrieval_metrics(judged_qrels(graded_qrels, qids), runs_2d, DEFAULT_METRICS)
    for name in DEFAULT_METRICS:
        assert agg_2d[name] == want_2d[name]

    empty_agg, empty_pq = evaluate_search_positions(prepare_retrieval_eval({}, docs, [], DEFAULT_METRICS), [])
    assert empty_agg == dict.fromkeys(DEFAULT_METRICS, None) and empty_pq == {}


def test_prepared_reach_csr_parity_and_batched_unique_candidates() -> None:
    rng = np.random.default_rng(909)
    n_cells, h_eff, n_docs, n_q = 60, 8, 200, 145
    cells = rng.integers(0, n_docs, size=(n_cells, h_eff), dtype=np.int32)
    n_members = rng.integers(1, h_eff + 1, size=n_cells, dtype=np.int32)

    rel_seq: list[set[int]] = []
    for qi in range(n_q):
        if qi % 11 == 0:
            rel_seq.append(set())
        elif qi % 13 == 0:
            rel_seq.append({-3, n_docs + 50})
        else:
            picks = set(rng.choice(n_docs, size=4, replace=False).tolist())
            if qi % 7 == 0:
                picks |= {-1, n_docs + 99}
            rel_seq.append(picks)

    sel_2d = rng.integers(0, n_cells, size=(n_q, 6), dtype=np.int32)
    sel_ragged = [[] if qi % 17 == 0 else [*sel_2d[qi, : (qi % 6) + 1].tolist(), -2, n_cells + 5] for qi in range(n_q)]

    def _ref_reaches(sel_rows: Any, *, include_padding: bool) -> list[float]:
        out: list[float] = []
        for sel, rel in zip(sel_rows, rel_seq, strict=True):
            if not rel:
                continue
            covered = {
                int(p)
                for cid in (int(c) for c in sel if 0 <= int(c) < n_cells)
                for p in cells[cid, : (h_eff if include_padding else int(n_members[cid]))]
            }
            out.append(sum(p in covered for p in rel) / float(len(rel)))
        return out

    for inc_pad in (True, False):
        prep = PreparedReach(cells, rel_seq, n_members, include_padding=inc_pad)
        assert prep.n_judged_queries == sum(bool(r) for r in rel_seq)
        assert len(prep.q_target_indptr) == prep.n_judged_queries + 1
        assert len(prep.target_cell_indptr) == int(prep.q_target_indptr[-1]) + 1
        assert prep.target_cells_int32.dtype == np.int32

        for sel_in in (sel_2d, sel_ragged):
            want = _ref_reaches(sel_in, include_padding=inc_pad)
            assert prep.query_reaches(sel_in) == query_reaches(cells, sel_in, rel_seq, n_members, include_padding=inc_pad) == want
            want_mean = sum(want) / len(want)
            assert prep.mean_reach(sel_in) == mean_reach(cells, sel_in, rel_seq, n_members, include_padding=inc_pad) == want_mean

    qids = [f"q{i}" for i in range(20)]
    rel_map = {qids[i]: rel_seq[i] for i in range(20)}
    sel_map = {qids[i]: sel_2d[i] for i in range(0, 20, 2)}
    assert PreparedReach(cells, rel_map, n_members).query_reaches(sel_map) == query_reaches(cells, sel_map, rel_map, n_members)

    for p_width in (1, 6):
        sub_sel = sel_2d[:, :p_width]
        assert _mean_unique_candidates(cells, sub_sel) == float(np.mean([len(set(cells[s].ravel().tolist())) for s in sub_sel]))


def test_payload_cell_hoists_centroid_codes_prepared_search_and_reach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prob = make_eval_problem(64, 16, 8, seed=515, doc_prefix="d_", qid_prefix="q_")
    qrels = {prob.qids[i]: {prob.docs[i]: 1, prob.docs[(i + 5) % len(prob.x)]: 2} for i in range(len(prob.q))}

    spy = CallCounter(monkeypatch)
    spy.wrap(exp_payload, "pq_encode", also=(exp_cache,))
    spy.wrap(PreparedSearch, "from_arrays")
    spy.wrap(exp_payload, "PreparedReach")

    out_dir = tmp_path / "hoist_check"
    res = run_payload_experiment(
        prob.x, prob.q, qrels, doc_ids=prob.docs, query_ids=prob.qids,
        budgets_mib=(0.01,), bytes_per_doc=(4,), alphas=(1.0, 2.0, 4.0),
        top_k=10, train_size=len(prob.x), output_dir=out_dir,
    )
    complete = [r for r in res["rows"] if r["status"] == "complete"]
    assert len(complete) == 3
    assert (spy["pq_encode"], spy["from_arrays"], spy["PreparedReach"]) == (2, 1, 1)

    point_files = sorted((out_dir / "cache" / "points").glob("point_*.json"))
    assert len(point_files) == 4
    for row in complete:
        standalone = evaluate_payload_point(
            prob.x, prob.q, qrels,
            n_clusters=int(row["K"]), max_cluster_size=int(row["H"]), n_probe=int(row["P"]),
            m_subvectors=int(row["m_subvectors"]), n_bits=int(row["n_bits"]), coloring=row["coloring"],
            dtype=row["dtype"], opq_dim=row["opq_dim"], doc_ids=prob.docs, query_ids=prob.qids,
            top_k=10, train_size=len(prob.x),
        )
        for k, v in standalone.items():
            assert row[k] == v
    for pf in point_files:
        loaded = json.loads(pf.read_text(encoding="utf-8"))
        assert isinstance(loaded, dict) and loaded


def test_payload_scripts_cli_wiring(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fake_py = tmp_path / "fake_py.sh"
    fake_py.write_text(
        '#!/usr/bin/env bash\nif [[ "${1:-}" == "-c" ]]; then exit 0; fi\nprintf "%s\\n" "$@"\n',
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "DATA_ROOT": str(tmp_path / "data"),
        "PYTHON": str(fake_py),
    }

    def run_script(*cmd: str) -> list[str]:
        res = subprocess.run(list(cmd), env=env, capture_output=True, text=True, check=True)
        return [ln for ln in res.stdout.splitlines() if not ln.startswith("[")]

    def flag_slice(toks: list[str], flag: str) -> list[str]:
        start = toks.index(flag) + 1
        end = next((i for i in range(start, len(toks)) if toks[i].startswith("--")), len(toks))
        return toks[start:end]

    base_flags = {
        "--inputs",
        "--output",
        "--cache-dir",
        "--metric",
        "--opq-dim",
        "--dtype",
        "--budgets-mib",
        "--bytes-per-doc",
        "--rho",
        "--top-k",
        "--train-size",
        "--batch-size",
        "--query-batch-size",
        "--seed",
    }

    ms_toks = run_script(str(repo_root / "experiments" / "scripts" / "run_payload.sh"))
    assert {t for t in ms_toks if t.startswith("--")} == base_flags
    assert flag_slice(ms_toks, "--budgets-mib") == ["0.5", "1", "2", "4", "8", "16", "32"]
    assert flag_slice(ms_toks, "--bytes-per-doc") == ["48", "96", "192"]

    sift_sh = str(repo_root / "experiments" / "scripts" / "run_sift_payload.sh")
    expected_sift = (
        ("sift1m_k100", ["0.25", "0.5", "1", "2", "4", "8", "16", "32"], "1000000", False),
        ("sift10m_k100", ["1", "2", "4", "8", "16", "32", "64"], "10000000", False),
        ("sift100m_k100", ["16", "32", "64", "128"], "10000000", True),
    )
    for ds, budgets, train_size, has_kmeans_cap in expected_sift:
        toks = run_script(sift_sh, ds)
        expected_flags = base_flags | {"--headline-metric"} | ({"--kmeans-train-size"} if has_kmeans_cap else set())
        assert {t for t in toks if t.startswith("--")} == expected_flags
        assert flag_slice(toks, "--budgets-mib") == budgets
        assert flag_slice(toks, "--bytes-per-doc") == ["64", "128"]
        assert toks[toks.index("--headline-metric") + 1] == "R@10"
        assert toks[toks.index("--train-size") + 1] == train_size


