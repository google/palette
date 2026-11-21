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

"""Unit tests for the Palette ADC search, indexer, evaluation, embedder, and CLI."""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import palette.indexer as pal_indexer
from experiments.representation import evaluate_representation
from palette.cli import main
from palette.clustering import ClusterLayout
from palette.config import IndexConfig
from palette.embedder import (
    Document,
    clear_embedder_cache,
    doc_text,
    embed_documents,
    embed_queries,
    embed_query,
)
from palette.evaluation import evaluate_index
from palette.indexer import build_index
from palette.metrics.bytes import compute_index_costs
from palette.metrics.reach import mean_reach
from palette.metrics.retrieval import compute_retrieval_metrics, positions_to_run
from palette.representations.pq import (
    PQRepresentation,
    pq_adc_scores,
    pq_encode,
    pq_reconstruct,
)
from palette.search import (
    PreparedSearch,
    _route_luts_device,
    compute_lut,
    resolve_query_vector,
    route_cells,
    route_scores,
    run_search,
    score_routed_cells,
    search,
    search_one,
    top_k_indices,
)
from palette.storage import Index, load
from tests.conftest import CallCounter, write_vecs


def _synthetic_search_index(*, coloring: str = "off", dtype: str = "fp32") -> Index:
    cfg = IndexConfig(
        metric="ip", n_clusters=3, max_cluster_size=3, n_probe=2,
        coloring=coloring, num_colors=2 if coloring != "off" else None,  # type: ignore[arg-type]
        m_subvectors=2, n_bits=8, dtype=dtype,  # type: ignore[arg-type]
    )
    f_dtype = np.float16 if dtype == "fp16" else np.float32
    return Index(
        config=cfg,
        cells=np.asarray([[1, 0, 3], [2, 0, 3], [3, 1, 2]], dtype=np.int32),
        n_members=np.asarray([2, 1, 1], dtype=np.int32),
        centroids=np.zeros((3, 2), dtype=np.float32),
        centroid_codes=np.asarray([[2, 2], [1, 2], [0, 0]], dtype=np.uint8),
        codes=np.asarray([[2, 2], [2, 2], [1, 2], [0, 1]], dtype=np.uint8),
        codebooks=np.asarray([[[0.0], [1.0], [5.0]], [[0.0], [1.0], [5.0]]], dtype=f_dtype),
        colors=np.asarray([0, 0, 1], dtype=np.int32) if coloring != "off" else None,
    )


def test_deduplication_and_corpus_order_tie_breaking() -> None:
    res = search_one(_synthetic_search_index(), np.asarray([1.0, 1.0], dtype=np.float32), top_k=4)
    np.testing.assert_array_equal(res.cells, [0, 1])
    np.testing.assert_array_equal(res.positions, [0, 1, 2, 3])
    np.testing.assert_allclose(res.scores, [10.0, 10.0, 6.0, 1.0])


def test_colored_routing_picks_one_winner_per_color() -> None:
    index = _synthetic_search_index(coloring="equitable")
    lut = compute_lut(index, np.asarray([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(route_cells(index, lut), [0, 2])
    with pytest.raises(ValueError, match="one winner per color"):
        route_cells(index, lut, n_probe=3)


def test_batched_route_scores_and_route_cells_match_1d_with_ties() -> None:
    scores_2d = np.asarray(
        [[0.5, 0.9, 0.9, 0.2, 0.8, 0.8], [0.7, 0.7, 0.7, 0.7, 0.1, 0.9], [0.3, 0.4, 0.1, 0.9, 0.9, 0.2]],
        dtype=np.float32,
    )
    colors = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int32)
    for col in (None, colors):
        batched = route_scores(scores_2d, 3, colors=col)
        per_q = np.stack([route_scores(scores_2d[i], 3, colors=col) for i in range(len(scores_2d))])
        assert batched.dtype == np.int32
        np.testing.assert_array_equal(batched, per_q)

    queries = np.asarray([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    for coloring in ("off", "equitable"):
        idx = _synthetic_search_index(coloring=coloring)
        luts_3d = compute_lut(idx, queries)
        batched_cells = route_cells(idx, luts_3d)
        per_q_cells = np.stack([route_cells(idx, luts_3d[i]) for i in range(len(queries))])
        assert batched_cells.dtype == np.int32
        np.testing.assert_array_equal(batched_cells, per_q_cells)


def test_route_scores_colored_matches_per_color_argmax_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shared ``group_by_color`` / ``first_max_per_group`` routing == the per-color argmax loop it replaced."""

    def loop_reference(mat: np.ndarray, n_probe: int, colors: np.ndarray) -> np.ndarray:
        order = np.argsort(colors, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(colors[order])) + 1)
        win = np.stack([members[np.argmax(mat[:, members], axis=1)] for members in groups], axis=1)
        sc = np.take_along_axis(mat, win, axis=1)
        return np.take_along_axis(win, np.lexsort((win, -sc), axis=1)[:, :n_probe], axis=1)

    rng = np.random.default_rng(9)
    scores = rng.integers(0, 4, size=(37, 50)).astype(np.float32)  # many exact ties
    colors = rng.choice(np.array([3, 7, 8, 20, 41]), size=50)  # sparse labels
    want = loop_reference(scores, 4, colors)
    np.testing.assert_array_equal(route_scores(scores, 4, colors=colors), want)
    search_module = importlib.import_module("palette.search")
    monkeypatch.setattr(search_module, "ROUTE_BLOCK_ELEMENTS", 120)  # 2 queries per block
    np.testing.assert_array_equal(route_scores(scores, 4, colors=colors), want)
    np.testing.assert_array_equal(route_scores(scores[5], 4, colors=colors), want[5])


@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("opq_dim", [None, 8])
def test_build_index_and_batch_search_end_to_end(
    tmp_path: Path, dtype: str, metric: str, opq_dim: int | None
) -> None:
    embeddings = np.random.default_rng(123).normal(size=(48, 8)).astype(np.float32)
    queries = embeddings[:4].copy()
    cfg = IndexConfig(
        metric=metric, n_clusters=4, max_cluster_size=16, n_probe=2, coloring="equitable",  # type: ignore[arg-type]
        num_colors=2, m_subvectors=4, n_bits=4, train_size=48, opq_dim=opq_dim,
        dtype=dtype, seed=7,  # type: ignore[arg-type]
    )
    out_dir = tmp_path / "idx"
    index = build_index(embeddings, cfg, output_dir=out_dir)

    assert index.codebooks.dtype == (np.float16 if dtype == "fp16" else np.float32)
    if opq_dim is not None:
        assert index.projection is not None and index.projection.dtype == index.codebooks.dtype

    batch_results = search(index, queries, top_k=5)
    assert isinstance(batch_results, list) and len(batch_results) == 4
    for i, item in enumerate(batch_results):
        single = search_one(index, queries[i], top_k=5)
        assert item.scores.dtype == np.float32
        np.testing.assert_array_equal(item.positions, single.positions)
        np.testing.assert_allclose(item.scores, single.scores, rtol=1e-5, atol=1e-6)
        assert len(np.unique(item.positions)) == len(item.positions)

    payload = run_search(out_dir, query_vector=queries[0], top_k=3, output_file=tmp_path / "out.json")
    assert len(payload["retrieved_docs"]) == 3 and (tmp_path / "out.json").is_file()


def test_score_routed_cells_and_search_validation() -> None:
    index = _synthetic_search_index()
    lut = compute_lut(index, np.asarray([1.0, 1.0], dtype=np.float32))
    pos, scores = score_routed_cells(index, lut, np.empty(0, dtype=np.int32), top_k=3)
    assert len(pos) == 0 and len(scores) == 0

    with pytest.raises(ValueError, match="top_k"):
        score_routed_cells(index, lut, np.asarray([0], dtype=np.int32), top_k=0)
    with pytest.raises(ValueError, match="length"):
        search_one(index, np.zeros(5, dtype=np.float32))

    vec, text = resolve_query_vector(Path("."), index, query_vector=np.asarray([1.0, 2.0], dtype=np.float32))
    assert text == "" and vec.shape == (2,)
    for bad_q in (
        np.zeros(5, dtype=np.float32),
        np.zeros((1, 2), dtype=np.float32),
        np.asarray([1.0, np.nan], dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="finite 1D float32 vector"):
            resolve_query_vector(Path("."), index, query_vector=bad_q)


def test_evaluate_index_metrics_reach_and_bytes() -> None:
    embeddings = np.random.default_rng(99).normal(size=(32, 8)).astype(np.float32)
    cfg = IndexConfig(
        metric="l2", n_clusters=4, max_cluster_size=10, n_probe=2, coloring="equitable",
        num_colors=2, m_subvectors=4, n_bits=4, train_size=32, seed=3,
    )
    index = build_index(embeddings, cfg)
    report = evaluate_index(
        index, embeddings[:3].copy(), {"q0": {"b0": 1}, "q1": {"b1": 1}, "q2": {"b2": 1}},
        query_ids=["q0", "q1", "q2"], doc_ids=[f"b{i}" for i in range(32)],
        metrics=("R@1", "R@5", "nDCG@5"), top_k=5,
    )
    assert report["counts"]["evaluated_queries"] == 3
    assert "nDCG@5" in report["metrics"] and "reach_colored@2" in report["metrics"]
    assert report["logical_costs"]["padded_slots"] == 40
    assert report["server_work"]["status"] == "counted"
    assert report["reinspire_costs"]["total_communication_bytes"] > 0


def test_embedder_helpers_with_stub_model(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubSentenceTransformer:
        def __init__(self, model_name: str, device: str | None = None) -> None:
            self.model_name = model_name
            self.device = device

        def encode(
            self, texts: list[str] | str, *, batch_size: int = 32,
            show_progress_bar: bool = False, convert_to_numpy: bool = True, normalize_embeddings: bool = True,
        ) -> np.ndarray:
            del batch_size, show_progress_bar, convert_to_numpy
            items = [texts] if isinstance(texts, str) else list(texts)
            vecs = np.asarray([[float(len(t)), 1.0] for t in items], dtype=np.float32)
            return vecs / np.linalg.norm(vecs, axis=1, keepdims=True) if normalize_embeddings else vecs

    monkeypatch.setattr("palette.embedder.SentenceTransformer", _StubSentenceTransformer)
    clear_embedder_cache()

    assert doc_text(Document("d1", "body", "title")) == "title. body"
    assert doc_text(Document("d2", "body", None)) == "body"

    doc_vecs = embed_documents([Document("d1", "hello", "world"), Document("d2", "short")], "stub-model", batch_size=2, normalize=True)
    assert doc_vecs.shape == (2, 2) and doc_vecs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(doc_vecs, axis=1), 1.0, atol=1e-6)

    q_vecs = embed_queries(["query one", "q2"], "stub-model", batch_size=2, normalize=False)
    assert q_vecs.shape == (2, 2)
    np.testing.assert_allclose(embed_query("query one", "stub-model", normalize=False), q_vecs[0])
    clear_embedder_cache()


def test_cli_subcommands_end_to_end(tmp_path: Path) -> None:
    sift_dir = tmp_path / "sift"
    sift_dir.mkdir()
    base = np.random.default_rng(55).normal(size=(24, 4)).astype(np.float32)
    write_vecs(sift_dir / "sift_base.fvecs", base)
    write_vecs(sift_dir / "sift_query.fvecs", base[:3].copy())
    write_vecs(sift_dir / "sift_groundtruth.ivecs", np.zeros((3, 4), dtype=np.int32))

    idx_dir = tmp_path / "cli_idx"
    rc = main([
        "index", "--dataset_name", "sift", "--dataset_root", str(tmp_path),
        "--subset_size", "24", "--num_queries", "3", "--ground_truth_k", "4",
        "--output_dir", str(idx_dir), "--metric", "l2", "--n_clusters", "3",
        "--max_cluster_size", "10", "--n_probe", "2", "--coloring", "off",
        "--m_subvectors", "2", "--n_bits", "4",
    ])
    assert rc == 0 and (idx_dir / "manifest.json").is_file()

    embed_dir = tmp_path / "cli_embed"
    assert main(["embed", "--index_dir", str(idx_dir), "--output_dir", str(embed_dir), "--query_id", "q0"]) == 0
    assert (embed_dir / "adc_lut.npy").is_file()

    with pytest.raises(ValueError, match="native-vector indexes require query_id"):
        resolve_query_vector(idx_dir, load(idx_dir), query_text="free text")
    assert main(["search", "--index_dir", str(idx_dir), "--query_text", "free text"]) == 1

    search_out = tmp_path / "search_out.json"
    rc = main(["search", "--index_dir", str(idx_dir), "--query_id", "q0", "--top_k", "4", "--output_file", str(search_out)])
    assert rc == 0 and search_out.is_file()
    assert len(json.loads(search_out.read_text(encoding="utf-8"))["retrieved_docs"]) == 4

    eval_dir = tmp_path / "cli_eval"
    rc = main(["evaluate", "--index_dir", str(idx_dir), "--output_dir", str(eval_dir), "--metrics", "R@1", "nDCG@4", "--top_k", "4", "--save_run"])
    assert rc == 0
    for fname in ("summary.json", "summary.csv", "per_query.jsonl", "run.jsonl"):
        assert (eval_dir / fname).is_file()


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize(("opq_dim", "dtype"), [(None, "fp32"), (16, "fp32"), (None, "int8")])
@pytest.mark.parametrize("coloring", ["off", "equitable"])
def test_search_matches_float64_decoded_reference(
    metric: str, opq_dim: int | None, dtype: str, coloring: str
) -> None:
    rng = np.random.default_rng(12345)
    n_docs, dim, top_k = 256, 16, 10
    x = rng.standard_normal((n_docs, dim)).astype(np.float32)
    q = rng.standard_normal((12, dim)).astype(np.float32)
    docs = [f"d{i}" for i in range(n_docs)]
    qids = [f"q{i}" for i in range(len(q))]
    rel_pos = [{(i * 7) % n_docs, (i * 13 + 3) % n_docs} for i in range(len(q))]
    qrels = {qids[i]: {docs[p]: 1 for p in rel_pos[i]} for i in range(len(q))}

    cfg = IndexConfig(
        metric=metric, n_clusters=8, max_cluster_size=48, n_probe=2,  # type: ignore[arg-type]
        coloring=coloring, num_colors=2 if coloring != "off" else None,  # type: ignore[arg-type]
        m_subvectors=4, n_bits=4, opq_dim=opq_dim, dtype=dtype, train_size=n_docs, seed=7,  # type: ignore[arg-type]
    )
    index = build_index(x, cfg)
    results = search(index, q, top_k=top_k)
    assert isinstance(results, list)

    c_hat = pq_reconstruct(index.centroid_codes, index.codebooks, projection=index.projection, original_dim=dim).astype(np.float64)
    x_hat = pq_reconstruct(index.codes, index.codebooks, projection=index.projection, original_dim=dim).astype(np.float64)
    q64 = q.astype(np.float64)

    def _score_f64(q_vec: np.ndarray, mat: np.ndarray) -> np.ndarray:
        return mat @ q_vec if metric == "ip" else -0.5 * np.sum((mat - q_vec[None, :]) ** 2, axis=1)

    ref_cells_all: list[np.ndarray] = []
    ref_runs: dict[str, list[dict[str, object]]] = {}
    for qi, q_vec in enumerate(q64):
        c_scores = _score_f64(q_vec, c_hat)
        if coloring == "off":
            routed = sorted(range(index.n_cells), key=lambda c: (-float(c_scores[c]), c))[: cfg.n_probe]
        else:
            assert index.colors is not None
            routed = [
                min((c for c in range(index.n_cells) if int(index.colors[c]) == color), key=lambda c: (-float(c_scores[c]), c))
                for color in range(cfg.n_probe)
            ]
            routed.sort(key=lambda c: (-float(c_scores[c]), c))
        ref_cells = np.asarray(routed, dtype=np.int32)
        ref_cells_all.append(ref_cells)
        np.testing.assert_array_equal(results[qi].cells, ref_cells)

        cand_pos = sorted({int(p) for c in routed for p in index.cells[c]})
        d_scores = _score_f64(q_vec, x_hat[cand_pos])
        ranked = [cand_pos[i] for i in sorted(range(len(cand_pos)), key=lambda i: (-float(d_scores[i]), cand_pos[i]))[:top_k]]
        np.testing.assert_array_equal(results[qi].positions, ranked)
        ref_runs[qids[qi]] = [{"doc_id": docs[p], "rank": rank} for rank, p in enumerate(ranked, start=1)]

    ref_reach = sum(
        len(rel_pos[qi] & {int(p) for c in ref_cells_all[qi] for p in index.cells[c]}) / len(rel_pos[qi])
        for qi in range(len(q))
    ) / len(q)
    assert mean_reach(index.cells, [r.cells for r in results], rel_pos, index.n_members) == pytest.approx(ref_reach)

    got_runs = {qids[qi]: results[qi].to_run(docs) for qi in range(len(q))}
    got_agg, _ = compute_retrieval_metrics(qrels, got_runs, [f"RR@{top_k}"])
    ref_agg, _ = compute_retrieval_metrics(qrels, ref_runs, [f"RR@{top_k}"])
    assert got_agg[f"RR@{top_k}"] == pytest.approx(ref_agg[f"RR@{top_k}"])


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("dtype", ["fp32", "fp16", "int8"])
@pytest.mark.parametrize("opq_dim", [None, 16])
def test_single_cluster_routed_mrr_equals_exhaustive_mrr(
    metric: str, dtype: str, opq_dim: int | None
) -> None:
    rng = np.random.default_rng(54321)
    n_docs, dim, top_k = 256, 16, 20
    x = rng.standard_normal((n_docs, dim)).astype(np.float32)
    # Inject exact duplicates to exercise deduplication and ascending-position tie-breaking.
    x[50] = x[3]
    x[150] = x[3]
    x[200] = x[11]
    q = np.vstack([x[3], x[11], rng.standard_normal((10, dim)).astype(np.float32)])
    docs = [f"d{i}" for i in range(n_docs)]
    qids = [f"q{i}" for i in range(len(q))]
    qrels = {
        qids[0]: {"d3": 1, "d150": 1},
        qids[1]: {"d11": 1, "d200": 1},
        **{qids[i]: {docs[(i * 19) % n_docs]: 1} for i in range(2, len(q))},
    }

    # max_cluster_size > n_docs checks that h_eff = min(H, N) includes every corpus document once when K=1.
    cfg = IndexConfig(
        metric=metric, n_clusters=1, max_cluster_size=n_docs + 32, n_probe=1, coloring="off",  # type: ignore[arg-type]
        m_subvectors=4, n_bits=4, opq_dim=opq_dim, dtype=dtype, train_size=n_docs, seed=11,  # type: ignore[arg-type]
    )
    index = build_index(x, cfg)
    assert index.n_cells == 1 and index.h_eff == n_docs and set(index.cells[0].tolist()) == set(range(n_docs))

    routed_results = search(index, q, top_k=top_k)
    assert isinstance(routed_results, list)
    routed_runs = {qids[qi]: routed_results[qi].to_run(docs) for qi in range(len(q))}
    idx_top_pos = np.stack([r.positions for r in routed_results], axis=0)
    tie_ranks = [int(np.flatnonzero(idx_top_pos[0] == pos)[0]) for pos in (3, 50, 150) if pos in idx_top_pos[0]]
    assert tie_ranks == sorted(tie_ranks)

    # Exhaustive float64 decoded reference over all N corpus documents (reconstructed per document for 0-BLAS-drift).
    x_hat = np.vstack([
        pq_reconstruct(index.codes[p : p + 1], index.codebooks, projection=index.projection, original_dim=dim)
        for p in range(n_docs)
    ]).astype(np.float64)
    q64 = q.astype(np.float64)
    exhaustive_runs: dict[str, list[dict[str, object]]] = {}
    for qi, q_vec in enumerate(q64):
        scores = (
            np.array([float(np.dot(x_hat[p], q_vec)) for p in range(n_docs)])
            if metric == "ip"
            else -0.5 * np.sum((x_hat - q_vec[None, :]) ** 2, axis=1)
        )
        order = sorted(range(n_docs), key=lambda p: (-float(scores[p]), p))[:top_k]
        if (opq_dim, dtype) in {(None, "fp32"), (16, "fp32"), (None, "int8")}:
            np.testing.assert_array_equal(routed_results[qi].positions, order)
        exhaustive_runs[qids[qi]] = positions_to_run(order, [float(scores[p]) for p in order], docs)

    rep = PQRepresentation(
        m_subvectors=4, n_bits=4, metric=metric, opq_dim=opq_dim,  # type: ignore[arg-type]
        dtype=dtype, train_size=n_docs, seed=11,  # type: ignore[arg-type]
    ).fit(x)
    assert rep.codebooks is not None
    np.testing.assert_array_equal(index.codebooks, rep.codebooks)
    np.testing.assert_array_equal(index.codes, pq_encode(x, rep.codebooks, projection=rep.projection, n_bits=4))
    assert compute_index_costs(index)["client_inner_bytes"] == int(rep.client_state_bytes)

    eval_metrics = ("RR", "RR@10", "RR@20", "R@10", "R@20", "nDCG@10")
    rep_eval = evaluate_representation(
        rep, x, q, qrels, doc_ids=docs, query_ids=qids, top_k=top_k, metrics=eval_metrics, fit=False
    )
    np.testing.assert_array_equal(idx_top_pos, rep_eval["top_positions"])
    idx_eval = evaluate_index(index, q, qrels, query_ids=qids, doc_ids=docs, top_k=top_k, metrics=eval_metrics)

    routed_agg, _ = compute_retrieval_metrics(qrels, routed_runs, [f"RR@{top_k}"])
    exhaustive_agg, _ = compute_retrieval_metrics(qrels, exhaustive_runs, [f"RR@{top_k}", "RR"])
    assert routed_agg[f"RR@{top_k}"] == pytest.approx(exhaustive_agg[f"RR@{top_k}"])
    assert idx_eval["metrics"]["RR"] == pytest.approx(exhaustive_agg["RR"])
    for m_name in ("RR@10", "R@10", "nDCG@10"):
        assert idx_eval["metrics"][m_name] == pytest.approx(rep_eval["metrics"][m_name])


def test_batched_search_bit_exact_with_single_query_on_ties_and_duplicates() -> None:
    tie_row = np.array([1.0, 3.0, 2.0, 3.0, 3.0, 2.0], dtype=np.float32)
    np.testing.assert_array_equal(top_k_indices(tie_row, 4), [1, 3, 4, 2])
    np.testing.assert_array_equal(top_k_indices(tie_row, None), [1, 3, 4, 2, 5, 0])

    rng = np.random.default_rng(314)
    x = rng.standard_normal((24, 16)).astype(np.float32)
    x[7] = x[1]
    x[15] = x[1]
    x[19] = x[4]
    q = rng.standard_normal((15, 16)).astype(np.float32)

    cfg = IndexConfig(
        metric="ip", n_clusters=6, max_cluster_size=10, n_probe=3, coloring="equitable",
        num_colors=3, m_subvectors=4, n_bits=8, train_size=len(x), seed=0,
    )
    index = build_index(x, cfg)

    luts = compute_lut(index, q)
    all_cells = route_cells(index, luts)
    for top_k in (1, 5, 12, 50, None):
        ref_routed = [score_routed_cells(index, luts[i], all_cells[i], top_k=top_k) for i in range(len(q))]
        singles = [search_one(index, q[i], top_k=top_k) for i in range(len(q))]
        batched_full = search(index, q, top_k=top_k, batch_size=64)
        assert isinstance(batched_full, list) and len(batched_full) == len(q)
        for i, b_res in enumerate(batched_full):
            r_pos, r_sc = ref_routed[i]
            np.testing.assert_array_equal(b_res.positions, r_pos)
            np.testing.assert_array_equal(b_res.scores, r_sc)
            np.testing.assert_array_equal(b_res.cells, singles[i].cells)
            np.testing.assert_array_equal(b_res.positions, singles[i].positions)
            np.testing.assert_allclose(b_res.scores, singles[i].scores, rtol=1e-6, atol=1e-6)
            assert len(np.unique(b_res.positions)) == len(b_res.positions)
        batched_1 = search(index, q, top_k=top_k, batch_size=1)
        assert isinstance(batched_1, list)
        for s_res, b1_res in zip(singles, batched_1, strict=True):
            np.testing.assert_array_equal(b1_res.cells, s_res.cells)
            np.testing.assert_array_equal(b1_res.positions, s_res.positions)
            np.testing.assert_array_equal(b1_res.scores, s_res.scores)


def test_build_index_cached_layout_and_pq_skips_inputs_scan_and_reuses_centroid_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = np.random.default_rng(77).standard_normal((48, 8)).astype(np.float32)
    cfg = IndexConfig(
        metric="ip", n_clusters=6, max_cluster_size=12, n_probe=2, coloring="equitable",
        num_colors=2, m_subvectors=4, n_bits=8, train_size=len(x), seed=5,
    )
    ref = build_index(x, cfg)
    layout = ClusterLayout(cells=ref.cells, n_members=ref.n_members, centroids=ref.centroids, colors=ref.colors)
    pq_bundle = (ref.codebooks, ref.projection, ref.codes, ref.int8_tables)

    # Non-contiguous float64 matrix containing NaNs: skipped when both layout and pq are provided,
    # rejected whenever either layout or pq must touch embeddings.
    x_unscanned = np.full((48, 16), np.nan, dtype=np.float64)[:, ::2]
    spy = CallCounter(monkeypatch)
    spy.wrap(pal_indexer, "pq_encode")

    reused = build_index(x_unscanned, cfg, layout=layout, pq=pq_bundle, centroid_codes=ref.centroid_codes)
    assert spy["pq_encode"] == 0
    np.testing.assert_array_equal(reused.centroid_codes, ref.centroid_codes)
    np.testing.assert_array_equal(reused.codes, ref.codes)

    reencoded = build_index(x_unscanned, cfg, layout=layout, pq=pq_bundle)
    assert spy["pq_encode"] == 1
    np.testing.assert_array_equal(reencoded.centroid_codes, ref.centroid_codes)

    for bad_inputs in (
        np.empty((0, 8), dtype=np.float32),
        np.zeros((8,), dtype=np.float32),
        np.empty((48, 0), dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="2D float32"):
            build_index(bad_inputs, cfg, layout=layout, pq=pq_bundle)
    for lay, pq_arg in ((None, pq_bundle), (layout, None)):
        with pytest.raises(ValueError, match="2D float32"):
            build_index(x_unscanned, cfg, layout=lay, pq=pq_arg)
    for bad_cc in (ref.centroid_codes.astype(np.uint16), ref.centroid_codes[:-1]):
        with pytest.raises(ValueError, match="centroid_codes"):
            build_index(x, cfg, layout=layout, pq=pq_bundle, centroid_codes=bad_cc)


def test_route_luts_device_and_prepared_search_zero_ulp_ties_and_subbatching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_module = importlib.import_module("palette.search")
    rng = np.random.default_rng(2026)

    b_queries, m_sub, k_sub, k_cells = 29, 4, 8, 53
    luts = rng.integers(-2, 3, size=(b_queries, m_sub, k_sub)).astype(np.float32)
    luts[0, :, :] = 0.0  # all-zero 53-way tie across every cell
    luts[1, 0, 0] = -np.inf  # -inf scores mixed with finite ties
    centroid_codes = rng.integers(0, k_sub, size=(k_cells, m_sub), dtype=np.uint8)
    centroid_codes[10:20] = centroid_codes[3]

    lut_t, cc_t = torch.from_numpy(luts), torch.from_numpy(centroid_codes)
    ref_scores = pq_adc_scores(luts, centroid_codes)
    balanced_colors = (np.arange(k_cells, dtype=np.int32) * 7) % 6
    sparse_colors = np.array([3, 11, 25, 40, 99], dtype=np.int32)[rng.integers(0, 5, size=k_cells)]

    for max_bytes in (512 << 20, 96):
        monkeypatch.setattr(search_module, "_ROUTE_SCORES_MAX_BYTES", max_bytes)
        monkeypatch.setattr(search_module, "_ROUTE_GROUPS_MAX_BYTES", max_bytes)
        for n_probe in (1, 2, 5, 13, k_cells, k_cells + 5):
            got = _route_luts_device(lut_t, cc_t, n_probe)
            assert got.dtype == np.int32
            np.testing.assert_array_equal(got, route_scores(ref_scores, n_probe, colors=None))

        for colors in (balanced_colors, sparse_colors):
            for n_probe in (1, 3, len(np.unique(colors))):
                got = _route_luts_device(lut_t, cc_t, n_probe, colors=colors)
                assert got.dtype == np.int32
                np.testing.assert_array_equal(got, route_scores(ref_scores, n_probe, colors=colors))

    bad_luts = luts.copy()
    bad_luts[2, 1, 0] = np.nan
    for col in (None, balanced_colors):
        with pytest.raises(ValueError, match="NaN routing score"):
            _route_luts_device(torch.from_numpy(bad_luts), cc_t, 4, colors=col)
    bad_scores = ref_scores.copy()
    bad_scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN routing score"):
        route_scores(bad_scores, 4, colors=None)

    # PreparedSearch buffer sharing across with_colors() and bit-exact search() parity.
    x = rng.standard_normal((40, 16)).astype(np.float32)
    x[12] = x[2]
    q = rng.standard_normal((11, 16)).astype(np.float32)
    base_cfg = IndexConfig(
        metric="ip", n_clusters=6, max_cluster_size=10, n_probe=3, coloring="off",
        m_subvectors=4, n_bits=8, train_size=len(x), seed=4,
    )
    idx_off = build_index(x, base_cfg)
    ctx_off = PreparedSearch.from_index(idx_off)
    res_prep_off = search(idx_off, q, top_k=8, batch_size=4, prepared=ctx_off)
    res_raw_off = search(idx_off, q, top_k=8, batch_size=4)
    assert isinstance(res_prep_off, list) and isinstance(res_raw_off, list)
    for a, b in zip(res_prep_off, res_raw_off, strict=True):
        np.testing.assert_array_equal(a.cells, b.cells)
        np.testing.assert_array_equal(a.positions, b.positions)
        np.testing.assert_array_equal(a.scores, b.scores)

    new_colors = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
    idx_col = replace(idx_off, config=replace(base_cfg, coloring="equitable", num_colors=3), colors=new_colors)
    ctx_col = ctx_off.with_colors(new_colors)
    assert ctx_col.cells_t.data_ptr() == ctx_off.cells_t.data_ptr()
    assert ctx_col.codes_t.data_ptr() == ctx_off.codes_t.data_ptr()
    assert ctx_col.centroid_codes_t.data_ptr() == ctx_off.centroid_codes_t.data_ptr()
    assert ctx_col.group_cids_t is not None and ctx_col.pad_mask_t is not None

    # Passing ctx_off directly to search(idx_col, ...) auto-updates colors via with_colors.
    res_prep_col = search(idx_col, q, top_k=8, batch_size=3, prepared=ctx_off)
    singles_col = [search_one(idx_col, q[i], top_k=8) for i in range(len(q))]
    assert isinstance(res_prep_col, list)
    for a, s in zip(res_prep_col, singles_col, strict=True):
        np.testing.assert_array_equal(a.cells, s.cells)
        np.testing.assert_array_equal(a.positions, s.positions)
        np.testing.assert_allclose(a.scores, s.scores, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="prepared search context"):
        search(idx_col, q, top_k=5, prepared=PreparedSearch.from_index(_synthetic_search_index()))
