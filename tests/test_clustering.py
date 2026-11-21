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

"""Unit tests for hard-capacity IVF clustering, nearest padding, and balanced centroid coloring."""

from __future__ import annotations

import getpass
import os
import random
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from palette._localsearch import (
    DEFAULT_CSR_MMAP_MIN_ELEMS,
    build_rank_weight_csr,
    ensure_localsearch_so,
    localsearch_swap,
    resolve_scratch_dir,
    reverse_ranks,
)
from palette.clustering import (
    _centroid_knn,
    _clear_color_caches,
    _degree_capped_graph,
    _greedy_rebalance_colors,
    _knn_ranks,
    _rank_weight_rows,
    _verify_class_balance,
    _verify_equitable_coloring,
    build_clusters,
    color_centroids,
    equitable_colors,
    hard_assign,
    localsearch_colors,
    pad_cells,
    recompute_centroids,
)
from palette.config import COLOR_KNN_MULT, MAX_COLOR_KNN, IndexConfig, Metric
from palette.indexer import build_index
from palette.math import (
    BATCH_SIZE,
    SCORE_BLOCK_BYTES,
    _score_blocks,
    kmeans_fit,
    metric_scores,
    scaled_batch,
    topk,
    topk_corpus,
)
from palette.search import search


def _mutual_neighbor_edges(
    centroids: np.ndarray,
    num_colors: int,
    *,
    metric: str,
) -> set[tuple[int, int]]:
    color_count = min(max(num_colors, 1), len(centroids))
    radius = min(color_count - 1, len(centroids) - 1)
    scores = centroids @ centroids.T
    if metric == "l2":
        scores -= 0.5 * np.sum(centroids * centroids, axis=1)[None, :]
    ranked = np.argsort(-scores, axis=1, kind="stable")
    directed = [
        {int(value) for value in row[row != node][:radius]}
        for node, row in enumerate(ranked)
    ]
    return {
        (node, neighbor)
        for node in range(len(centroids))
        for neighbor in directed[node]
        if node < neighbor and node in directed[neighbor]
    }


def _assert_equitable(colors: np.ndarray, edges: Iterable[tuple[int, int]], num_colors: int) -> None:
    assert colors.dtype == np.int32
    assert colors.min() >= 0 and colors.max() < num_colors
    assert all(colors[left] != colors[right] for left, right in edges)
    sizes = np.bincount(colors, minlength=num_colors)
    assert sizes.max() - sizes.min() <= 1


def _reference_rank_weight_matrix(
    centroids: np.ndarray,
    num_colors: int,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    knn_mult: int = COLOR_KNN_MULT,
    max_knn: int = MAX_COLOR_KNN,
) -> sp.csr_matrix:
    """Reference symmetric CSR rank-weight matrix via ``scipy.sparse``."""
    n_cells = len(centroids)
    idx, rev = _knn_ranks(
        centroids, num_colors, metric=metric, batch_size=batch_size, knn_mult=knn_mult, max_knn=max_knn
    )
    w = idx.shape[1]
    if w == 0:
        return sp.csr_matrix((n_cells, n_cells), dtype=np.float32)
    r_uv = np.arange(1, w + 1, dtype=np.float32)[None, :]
    r_vu = rev.astype(np.float32) + 1.0
    weights = (1.0 / (r_uv * r_vu)).astype(np.float32)
    rows = np.repeat(np.arange(n_cells, dtype=np.int32), w)
    m = sp.csr_matrix((weights.ravel(), (rows, idx.ravel())), shape=(n_cells, n_cells), dtype=np.float32)
    m = ((m + m.T) * 0.5).tocsr()
    m.eliminate_zeros()
    m.sort_indices()
    return m


def test_hard_assign_enforces_capacity_without_duplicates() -> None:
    embeddings = np.asarray(
        [[10.0, 0.0], [9.0, 1.0], [8.0, 2.0], [7.0, 3.0]],
        dtype=np.float32,
    )
    centroids = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)

    members = hard_assign(embeddings, centroids, max_cluster_size=2, metric="ip", batch_size=8)

    assert len(members) == 3
    assert all(len(cell) <= 2 for cell in members)
    all_docs = np.concatenate(members)
    assert sorted(all_docs.tolist()) == [0, 1, 2, 3]


def test_hard_assign_moves_least_loss_overflow_to_underfull_cell() -> None:
    # 3 vectors all closest to centroid 0, with doc 2 closest to centroid 1 among the 3.
    embeddings = np.asarray([[0.0], [0.1], [0.9]], dtype=np.float32)
    centroids = np.asarray([[0.0], [2.0]], dtype=np.float32)

    members = hard_assign(embeddings, centroids, max_cluster_size=2, metric="l2", batch_size=4)

    np.testing.assert_array_equal(members[0], [0, 1])
    np.testing.assert_array_equal(members[1], [2])


def test_hard_assign_fails_when_capacity_infeasible() -> None:
    embeddings = np.ones((5, 2), dtype=np.float32)
    centroids = np.eye(2, dtype=np.float32)

    with pytest.raises(ValueError, match="infeasible"):
        hard_assign(embeddings, centroids, max_cluster_size=2, metric="ip")


def test_recompute_centroids_matches_member_means() -> None:
    embeddings = np.asarray(
        [[1.0, 3.0], [3.0, 5.0], [10.0, 20.0]],
        dtype=np.float32,
    )
    members = [np.asarray([0, 1], dtype=np.int32), np.asarray([2], dtype=np.int32)]

    centroids = recompute_centroids(embeddings, members)
    np.testing.assert_allclose(centroids[0], [2.0, 4.0])
    np.testing.assert_allclose(centroids[1], [10.0, 20.0])


def test_pad_cells_always_pads_to_min_h_and_n_with_nearest_non_members() -> None:
    embeddings = np.arange(-2.0, 4.0, dtype=np.float32)[:, None]
    members = [np.asarray([0, 1], dtype=np.int32), np.asarray([4, 5], dtype=np.int32)]
    centroids = recompute_centroids(embeddings, members)

    cells, n_members = pad_cells(
        embeddings,
        centroids,
        members,
        max_cluster_size=4,
        metric="l2",
        batch_size=3,
    )

    assert cells.dtype == np.int32
    assert n_members.dtype == np.int32
    assert cells.shape == (2, 4)
    np.testing.assert_array_equal(n_members, [2, 2])
    np.testing.assert_array_equal(cells[0], [0, 1, 2, 3])
    np.testing.assert_array_equal(cells[1], [4, 5, 3, 2])
    assert all(len(np.unique(row)) == 4 for row in cells)


def test_pad_cells_caps_width_at_corpus_size_when_h_exceeds_n() -> None:
    embeddings = np.arange(3, dtype=np.float32)[:, None]
    members = [np.asarray([0, 1], dtype=np.int32), np.asarray([2], dtype=np.int32)]
    centroids = recompute_centroids(embeddings, members)

    cells, n_members = pad_cells(
        embeddings,
        centroids,
        members,
        max_cluster_size=10,
        metric="l2",
    )

    assert cells.shape == (2, 3)
    np.testing.assert_array_equal(n_members, [2, 1])
    np.testing.assert_array_equal(cells[0], [0, 1, 2])
    np.testing.assert_array_equal(cells[1], [2, 1, 0])


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_equitable_coloring_is_balanced_deterministic_and_proper(metric: str) -> None:
    rng = np.random.default_rng(19)
    centroids = rng.normal(size=(23, 6)).astype(np.float32)

    first = equitable_colors(centroids, 4, metric=metric, batch_size=5)  # type: ignore[arg-type]
    second = equitable_colors(centroids, 4, metric=metric, batch_size=5)  # type: ignore[arg-type]

    np.testing.assert_array_equal(first, second)
    assert set(first.tolist()) == {0, 1, 2, 3}
    graph = _degree_capped_graph(centroids, 4, metric=metric, batch_size=5)  # type: ignore[arg-type]
    assert max(len(nb) for nb in graph) <= 3
    _verify_equitable_coloring(graph, first, 4)
    _assert_equitable(first, _mutual_neighbor_edges(centroids, 4, metric=metric), 4)


def test_equitable_coloring_mutual_edge_regression() -> None:
    centroids = np.asarray(
        [
            [0.18905339, -0.5227485, -0.41306356],
            [-2.4414673, 1.7997074, 1.1441659],
            [-0.32542282, 0.7738066, 0.28121066],
            [-0.5538228, 0.97756743, -0.31055656],
            [-0.3288239, -0.79214674, 0.45495808],
        ],
        dtype=np.float32,
    )
    colors = equitable_colors(centroids, 2, metric="l2", batch_size=8)
    edges = _mutual_neighbor_edges(centroids, 2, metric="l2")
    assert (0, 4) in edges
    _assert_equitable(colors, edges, 2)


def _stress_bounded_degree_graph(n: int, p: int, rng: random.Random, family: str) -> list[list[int]]:
    adj = [set() for _ in range(n)]
    if family == "cliques":
        nodes = list(range(n))
        rng.shuffle(nodes)
        i = 0
        while i < n:
            sz = rng.choice([max(1, p - 1), p])
            grp = nodes[i : i + sz]
            i += sz
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    adj[grp[a]].add(grp[b])
                    adj[grp[b]].add(grp[a])
            if len(grp) == p:
                for a in range(0, len(grp) - 1, 2):
                    adj[grp[a]].discard(grp[a + 1])
                    adj[grp[a + 1]].discard(grp[a])
        for u in range(n):
            while len(adj[u]) > p - 1:
                v = adj[u].pop()
                adj[v].discard(u)
    elif family == "bipartite":
        nodes = list(range(n))
        rng.shuffle(nodes)
        i = 0
        while i < n:
            m = rng.randint(max(1, (p - 1) // 2), max(1, p - 1))
            left, right = nodes[i : i + m], nodes[i + m : i + 2 * m]
            i += 2 * m
            for u in left:
                for v in right:
                    adj[u].add(v)
                    adj[v].add(u)
    density = 0.3 if family == "cliques" else (0.0 if family == "bipartite" else rng.uniform(0.3, 1.5))
    target, tries = int(density * n * (p - 1) / 2), 0
    while target > 0 and tries < 20 * n * p:
        tries += 1
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v and v not in adj[u] and len(adj[u]) < p - 1 and len(adj[v]) < p - 1:
            adj[u].add(v)
            adj[v].add(u)
            target -= 1
    return [sorted(nb) for nb in adj]


def test_greedy_rebalance_colors_stress_invariants() -> None:
    families = ("random", "cliques", "bipartite")
    for seed in range(240):
        rng = random.Random(seed)
        num_colors = rng.choice([2, 3, 4, 5, 6, 8, 12])
        node_count = rng.randint(1, 8 * num_colors)
        graph = _stress_bounded_degree_graph(node_count, num_colors, rng, families[seed % len(families)])
        edges = [(u, v) for u, nb in enumerate(graph) for v in nb]
        colors = _greedy_rebalance_colors(graph, num_colors)
        assert colors.shape == (node_count,), seed
        _assert_equitable(colors, edges, num_colors)


def test_greedy_rebalance_colors_perf_sanity() -> None:
    rng = random.Random(7)
    num_colors, node_count = 32, 1024
    graph = _stress_bounded_degree_graph(node_count, num_colors, rng, "cliques")
    t0 = time.perf_counter()
    colors = _greedy_rebalance_colors(graph, num_colors)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    _verify_equitable_coloring(graph, colors, num_colors)


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_equitable_coloring_real_ish_centroid_case_and_verifier(metric: str) -> None:
    rng = np.random.default_rng(7)
    centers = rng.normal(size=(16, 24)).astype(np.float32)
    centroids = (centers[rng.integers(len(centers), size=320)] + 0.25 * rng.normal(size=(320, 24))).astype(np.float32)
    if metric == "ip":
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    num_colors = 24
    graph = _degree_capped_graph(centroids, num_colors, metric=metric, batch_size=64)  # type: ignore[arg-type]
    assert max(len(nb) for nb in graph) <= num_colors - 1
    colors = equitable_colors(centroids, num_colors, metric=metric, batch_size=64)  # type: ignore[arg-type]
    _verify_equitable_coloring(graph, colors, num_colors)
    _assert_equitable(colors, _mutual_neighbor_edges(centroids, num_colors, metric=metric), num_colors)

    adj = [[1], [0], []]
    _verify_equitable_coloring(adj, np.asarray([0, 1, 0], dtype=np.int32), 2)
    with pytest.raises(RuntimeError, match="not proper"):
        _verify_equitable_coloring(adj, np.asarray([0, 0, 1], dtype=np.int32), 2)
    with pytest.raises(RuntimeError, match="differ by more than 1"):
        _verify_equitable_coloring([[], [], []], np.asarray([0, 0, 0], dtype=np.int32), 2)
    with pytest.raises(RuntimeError, match="out of range"):
        _verify_equitable_coloring([[], []], np.asarray([0, 2], dtype=np.int32), 2)


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_localsearch_colors_balance_determinism_and_objective_improvement(metric: str) -> None:
    rng = np.random.default_rng(31)
    centers = rng.normal(size=(12, 16)).astype(np.float32)
    centroids = (centers[rng.integers(len(centers), size=195)] + 0.2 * rng.normal(size=(195, 16))).astype(np.float32)
    num_colors = 12
    seed = 5

    c1 = localsearch_colors(centroids, num_colors, metric=metric, batch_size=32, seed=seed)  # type: ignore[arg-type]
    c2 = localsearch_colors(centroids, num_colors, metric=metric, batch_size=128, seed=seed)  # type: ignore[arg-type]
    np.testing.assert_array_equal(c1, c2)
    assert c1.dtype == np.int32 and c1.shape == (len(centroids),)
    assert set(c1.tolist()) == set(range(num_colors))
    _verify_class_balance(c1, len(centroids), num_colors)
    sizes = np.bincount(c1, minlength=num_colors)
    assert set(sizes.tolist()) <= {len(centroids) // num_colors, -(-len(centroids) // num_colors)}

    # Objective strictly improves over the seeded random equitable start.
    m = _reference_rank_weight_matrix(centroids, num_colors, metric=metric, batch_size=64)  # type: ignore[arg-type]
    init_colors = (np.random.default_rng(seed).permutation(len(centroids)) % num_colors).astype(np.int32)
    np.testing.assert_array_equal(np.bincount(init_colors, minlength=num_colors), sizes)

    def same_color_cost(col: np.ndarray) -> float:
        coo = m.tocoo()
        mask = col[coo.row] == col[coo.col]
        return float(coo.data[mask].sum() * 0.5)

    assert same_color_cost(c1) < same_color_cost(init_colors)


def test_scaled_batch_and_inplace_score_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    assert SCORE_BLOCK_BYTES == 8 << 30
    assert scaled_batch(65_536, 167_000) == SCORE_BLOCK_BYTES // (4 * 167_000) == 12_859
    assert scaled_batch(65_536, 335_000) == SCORE_BLOCK_BYTES // (4 * 335_000) == 6_410
    assert scaled_batch(65_536, 8_000_000_000) == 1
    with pytest.raises(ValueError, match="positive"):
        scaled_batch(0, 16)

    q = torch.ones((10, 4), dtype=torch.float32)
    v = torch.ones((6, 4), dtype=torch.float32)
    hn = 0.5 * (v * v).sum(dim=1)
    blocks = list(_score_blocks(q, v, hn, batch_size=65_536, budget_bytes=4 * 6 * 3))
    assert [(s, e) for s, e, _ in blocks] == [(0, 3), (3, 6), (6, 9), (9, 10)]

    # Verify in-place half_norms subtraction (no out-of-place tensor copy) and streaming over read-only inputs.
    sub_calls = 0
    orig_sub_ = torch.Tensor.sub_

    def counting_sub_(self: torch.Tensor, other: object) -> torch.Tensor:
        nonlocal sub_calls
        sub_calls += 1
        return orig_sub_(self, other)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.Tensor, "sub_", counting_sub_)
    ro = np.arange(80, dtype=np.float32).reshape(20, 4)
    ro.flags.writeable = False
    kmeans_fit(ro, 5, n_init=1, max_iter=2, batch_size=7, seed=0)
    assert sub_calls == 6  # 2 iterations x ceil(20 / 7) blocks
    topk(ro[:6], ro, 3, metric="l2", batch_size=4)
    metric_scores(ro[:6], ro, metric="l2", batch_size=4)
    assert sub_calls == 10


def test_color_centroids_modes_and_validation() -> None:
    centroids = np.arange(24, dtype=np.float32).reshape(8, 3)
    assert color_centroids(centroids, "off", None) is None
    for mode in ("equitable", "localsearch"):
        colors = color_centroids(centroids, mode, 3, metric="ip", seed=2)  # type: ignore[arg-type]
        assert colors is not None and colors.dtype == np.int32
        assert set(colors.tolist()) == {0, 1, 2}
        _verify_class_balance(colors, len(centroids), 3)
    with pytest.raises(ValueError, match="unsupported coloring"):
        color_centroids(centroids, "random", 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_colors must be >= 1"):
        color_centroids(centroids, "localsearch", 0)


@pytest.mark.parametrize("coloring", ["off", "equitable", "localsearch"])
def test_end_to_end_build_index_and_search_all_coloring_modes(coloring: str) -> None:
    rng = np.random.default_rng(101)
    embeddings = rng.normal(size=(48, 8)).astype(np.float32)
    queries = embeddings[:4].copy()
    cfg = IndexConfig(
        metric="ip",
        n_clusters=8,
        max_cluster_size=12,
        n_probe=3,
        coloring=coloring,  # type: ignore[arg-type]
        num_colors=None if coloring == "off" else 3,
        m_subvectors=4,
        n_bits=4,
        train_size=48,
        seed=11,
    )
    index = build_index(embeddings, cfg)
    if coloring == "off":
        assert index.colors is None
    else:
        assert index.colors is not None
        assert set(index.colors.tolist()) == {0, 1, 2}
        _verify_class_balance(index.colors, 8, 3)
    results = search(index, queries, top_k=5)
    assert isinstance(results, list) and len(results) == 4
    for res in results:
        assert len(res.cells) == 3
        assert len(res.positions) == 5
        if coloring != "off":
            assert index.colors is not None
            assert len(set(index.colors[res.cells].tolist())) == 3


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_build_clusters_pipeline_invariants(metric: str) -> None:
    embeddings = np.asarray(
        [
            [-10.0, 0.0],
            [-9.5, 0.1],
            [-9.0, -0.1],
            [-8.5, 0.0],
            [0.0, -1.0],
            [0.1, -0.5],
            [-0.1, 0.5],
            [0.0, 1.0],
            [8.5, 0.0],
            [9.0, -0.1],
            [9.5, 0.1],
            [10.0, 0.0],
        ],
        dtype=np.float32,
    )
    cfg = IndexConfig(
        metric=metric,  # type: ignore[arg-type]
        n_clusters=3,
        max_cluster_size=6,
        n_probe=2,
        coloring="equitable",
        num_colors=2,
        seed=3,
    )
    layout = build_clusters(embeddings, cfg, batch_size=8)

    assert layout.cells.shape == (3, 6)
    assert layout.cells.dtype == np.int32
    assert layout.n_members.shape == (3,)
    assert int(layout.n_members.sum()) == len(embeddings)
    assert layout.colors is not None and layout.colors.shape == (3,)

    # Every document has exactly one member assignment before padding.
    assigned = np.concatenate([layout.cells[k, : layout.n_members[k]] for k in range(3)])
    assert sorted(assigned.tolist()) == list(range(len(embeddings)))

    # Centroids equal the mean of the true members (excluding padding).
    for k in range(3):
        members = layout.cells[k, : layout.n_members[k]]
        np.testing.assert_allclose(layout.centroids[k], embeddings[members].mean(axis=0), atol=1e-6)
        assert len(np.unique(layout.cells[k])) == 6

    # Infeasible K * H < N raises ValueError.
    bad_cfg = IndexConfig(n_clusters=3, max_cluster_size=3)
    with pytest.raises(ValueError, match="infeasible"):
        build_clusters(embeddings, bad_cfg)


def test_cluster_layout_subsamples_kmeans_only_below_n(tmp_path, monkeypatch) -> None:
    import palette.clustering as pal_clustering
    from experiments.cache import StageCache

    x = np.random.default_rng(0).normal(size=(64, 4)).astype(np.float32)
    fit, fit_rows = pal_clustering.kmeans_fit, []
    monkeypatch.setattr(pal_clustering, "kmeans_fit", lambda v, *a, **kw: fit_rows.append(len(v)) or fit(v, *a, **kw))
    cache = StageCache(tmp_path)
    cfg = IndexConfig(n_clusters=4, max_cluster_size=32, train_size=16)  # K-means must ignore config.train_size
    for kmeans_train_size in (None, 64, 100, 32):
        cache.cluster_layout(x, "fp", cfg, kmeans_train_size=kmeans_train_size)
    assert fit_rows == [64, 32]
    assert (tmp_path / "centroids" / f"{cache._slug('centroids', ('kmeans_centroids', 'fp', 4, 0))}.npy").is_file()
    assert len(list((tmp_path / "centroids").iterdir())) == 2
    assert len(list((tmp_path / "layouts").iterdir())) == 2  # one base layout per distinct n_train
    assert len(list((tmp_path / "colors").iterdir())) == 2  # colored layouts persist only their colors


def _reference_localsearch_colors(
    centroids: np.ndarray,
    num_colors: int,
    *,
    metric: Metric = "ip",
    batch_size: int = 64,
    seed: int = 0,
    knn_mult: int = COLOR_KNN_MULT,
    max_knn: int = MAX_COLOR_KNN,
) -> tuple[np.ndarray, int]:
    """Pure-Python reference mirroring the original 6-pass swap loop bit-for-bit."""
    n_cells = len(centroids)
    if n_cells < 1 or num_colors < 1:
        raise ValueError("centroids and num_colors must be positive")
    n_colors = min(int(num_colors), n_cells)
    if n_colors == 1:
        return np.zeros(n_cells, dtype=np.int32), 0
    indptr, indices, data = _rank_weight_rows(
        centroids, n_colors, metric=metric, batch_size=batch_size, knn_mult=knn_mult, max_knn=max_knn
    )
    colors = (np.random.default_rng(seed).permutation(n_cells) % n_colors).astype(np.int64)
    w_color = np.zeros((n_cells, n_colors), dtype=np.float32)
    for s in range(0, n_cells, 16_384):
        e = min(s + 16_384, n_cells)
        lo, hi = int(indptr[s]), int(indptr[e])
        rows = np.repeat(np.arange(e - s, dtype=np.int64), np.diff(indptr[s : e + 1]))
        np.add.at(w_color[s:e].reshape(-1), rows * n_colors + colors[indices[lo:hi]], data[lo:hi])
    members = [np.flatnonzero(colors == c) for c in range(n_colors)]
    where = np.empty(n_cells, dtype=np.int64)
    for c in range(n_colors):
        where[members[c]] = np.arange(len(members[c]))
    rng = np.random.default_rng(seed)
    passes_run = 0
    for _ in range(6):
        passes_run += 1
        made = 0
        for u in rng.permutation(n_cells):
            a = int(colors[u])
            row = w_color[u]
            b = int(np.argmin(row))
            gain_u = float(row[a] - row[b])
            if b == a or gain_u <= 0.0:
                continue
            mb = members[b]
            dv = w_color[mb, a] - w_color[mb, b]
            j = int(np.argmin(dv))
            v = int(mb[j])
            lo, hi = int(indptr[u]), int(indptr[u + 1])
            h = lo + int(np.searchsorted(indices[lo:hi], v))
            wuv = float(data[h]) if h < hi and int(indices[h]) == v else 0.0
            if -gain_u + float(dv[j]) - 2.0 * wuv >= -1e-7:
                continue
            for node, src, dst in ((u, a, b), (v, b, a)):
                nl, nh = int(indptr[node]), int(indptr[node + 1])
                w_color[indices[nl:nh], src] -= data[nl:nh]
                w_color[indices[nl:nh], dst] += data[nl:nh]
                colors[node] = dst
            members[a][where[u]], members[b][where[v]] = v, u
            where[u], where[v] = where[v], where[u]
            made += 1
        if made < max(1, n_cells // 1000):
            break
    result = colors.astype(np.int32)
    _verify_class_balance(result, n_cells, n_colors)
    return result, passes_run


def test_localsearch_colors_bit_exact_parity_with_python_reference() -> None:
    cases: list[tuple[int, int, Metric, int, int, int, str]] = [
        # P = 1 and P > K clamping
        (1, 1, "ip", 0, 4, 2560, "gaussian"),
        (17, 1, "l2", 3, 4, 2560, "gaussian"),
        (5, 16, "ip", 2, 4, 2560, "gaussian"),
        # P in {2, 7, 16, 64}, K divisible and non-divisible by P, ip and l2, dense & sparse overlap
        (16, 2, "ip", 0, 4, 2560, "clustered"),
        (19, 2, "l2", 7, 1, 2, "sparse_far"),
        (28, 7, "ip", 1, 4, 2560, "clustered"),
        (33, 7, "l2", 4, 1, 8, "quantized_ties"),
        (64, 16, "ip", 9, 8, 2560, "clustered"),
        (75, 16, "l2", 11, 2, 24, "quantized_ties"),
        (128, 64, "ip", 5, 4, 2560, "clustered"),
        (195, 64, "l2", 13, 1, 32, "sparse_far"),
        # K > 1000 where min_swaps = K // 1000 >= 1
        (1024, 16, "ip", 6, 4, 128, "clustered"),
        (1031, 7, "l2", 8, 1, 8, "sparse_far"),
    ]
    saw_early_stop = False
    saw_full_passes = False

    for n_cells, num_colors, metric, seed, knn_mult, max_knn, kind in cases:
        rng = np.random.default_rng(100 + n_cells + num_colors + seed)
        if kind == "clustered":
            centers = rng.normal(size=(max(2, min(num_colors, 12)), 12)).astype(np.float32)
            centroids = (
                centers[rng.integers(len(centers), size=n_cells)]
                + 0.15 * rng.normal(size=(n_cells, 12))
            ).astype(np.float32)
        elif kind == "quantized_ties":
            centroids = rng.integers(-1, 2, size=(n_cells, 6)).astype(np.float32)
        elif kind == "sparse_far":
            # Widely separated clusters induce rapid convergence before pass 6.
            n_groups = max(2, min(num_colors, n_cells))
            centers = (np.eye(n_groups, max(n_groups, 8), dtype=np.float32) * 50.0)
            centroids = (
                centers[np.arange(n_cells) % n_groups]
                + 1e-3 * rng.normal(size=(n_cells, max(n_groups, 8)))
            ).astype(np.float32)
        else:
            centroids = rng.normal(size=(n_cells, 8)).astype(np.float32)

        expected, passes_run = _reference_localsearch_colors(
            centroids,
            num_colors,
            metric=metric,
            batch_size=64,
            seed=seed,
            knn_mult=knn_mult,
            max_knn=max_knn,
        )
        got = localsearch_colors(
            centroids,
            num_colors,
            metric=metric,
            batch_size=64,
            seed=seed,
            knn_mult=knn_mult,
            max_knn=max_knn,
        )
        assert got.dtype == np.int32
        assert np.array_equal(got, expected), (
            f"parity mismatch for K={n_cells}, P={num_colors}, metric={metric}, seed={seed}, kind={kind}"
        )
        if 0 < passes_run < 6:
            saw_early_stop = True
        if passes_run == 6:
            saw_full_passes = True

    assert saw_early_stop, "expected at least one test case to trigger early-stop (< 6 passes)"
    assert saw_full_passes, "expected at least one test case to execute all 6 passes"


def test_localsearch_swap_dtypes_isolated_rows_and_validation() -> None:
    rng = np.random.default_rng(77)
    centroids = rng.normal(size=(45, 8)).astype(np.float32)
    n_cells, n_colors = len(centroids), 7
    indptr, indices32, data = _rank_weight_rows(centroids, n_colors, metric="ip", batch_size=32)
    init_colors = (np.random.default_rng(3).permutation(n_cells) % n_colors).astype(np.int32)
    perm_rng = np.random.default_rng(3)
    perms = np.stack([perm_rng.permutation(n_cells) for _ in range(6)])

    out_i32 = localsearch_swap(indptr, indices32, data, init_colors, perms, n_colors)
    out_i64 = localsearch_swap(indptr, indices32.astype(np.int64), data, init_colors, perms, n_colors)
    strided_idx = np.repeat(indices32, 2)[::2]
    assert not strided_idx.flags.c_contiguous
    out_strided = localsearch_swap(indptr, strided_idx, data, init_colors, perms, n_colors)
    assert np.array_equal(out_i32, out_i64)
    assert np.array_equal(out_i32, out_strided)

    # Empty CSR graph (nnz == 0): zero swaps made, initial colors preserved identically.
    empty_indptr = np.zeros(n_cells + 1, dtype=np.int64)
    empty_idx = np.empty(0, dtype=np.int32)
    empty_data = np.empty(0, dtype=np.float32)
    out_empty = localsearch_swap(empty_indptr, empty_idx, empty_data, init_colors, perms, n_colors)
    assert np.array_equal(out_empty, init_colors)

    with pytest.raises(ValueError, match="n_colors"):
        localsearch_swap(empty_indptr, empty_idx, empty_data, init_colors, perms, 1)
    with pytest.raises(ValueError, match="indptr"):
        localsearch_swap(empty_indptr[:-1], empty_idx, empty_data, init_colors, perms, n_colors)
    bad_colors = np.zeros(n_cells, dtype=np.int32)  # color 1..6 empty
    with pytest.raises(ValueError, match="invalid"):
        localsearch_swap(empty_indptr, empty_idx, empty_data, bad_colors, perms, n_colors)


def test_localsearch_auto_build_cache_and_multiprocess_flock(tmp_path: Path) -> None:
    default_so = ensure_localsearch_so()
    expected_dir = Path(tempfile.gettempdir()) / f"{getpass.getuser()}-palette-ext"
    assert default_so.parent == expected_dir
    assert default_so.is_file()
    assert default_so.name.startswith("localsearch_") and default_so.suffix == ".so"
    assert len(default_so.stem.removeprefix("localsearch_")) == 16

    cold_dir = tmp_path / "ext_race"
    repo_root = Path(__file__).resolve().parents[1]
    worker_code = (
        "import json, sys; from pathlib import Path; import numpy as np; "
        "from palette._localsearch import ensure_localsearch_so, localsearch_swap; "
        "d = Path(sys.argv[1]); "
        "so = ensure_localsearch_so(cache_dir=d); "
        "indptr = np.array([0, 1, 2, 3, 4], dtype=np.int64); "
        "indices = np.array([1, 0, 3, 2], dtype=np.int32); "
        "data = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32); "
        "init = np.array([0, 0, 1, 1], dtype=np.int32); "
        "perms = np.array([[0, 1, 2, 3]], dtype=np.int64); "
        "out = localsearch_swap(indptr, indices, data, init, perms, 2, cache_dir=d); "
        "print(json.dumps({'so': str(so), 'colors': out.tolist()}))"
    )
    env = {**os.environ, "PYTHONPATH": f"{repo_root / 'src'}{os.pathsep}{repo_root}"}
    procs = []
    outputs = []
    # Fresh workers import the embedding stack as well as compiling the extension.
    # Bound the whole batch without treating shared-runner startup as a benchmark.
    deadline = time.monotonic() + 120
    try:
        for _ in range(6):
            procs.append(subprocess.Popen(
                [sys.executable, "-P", "-c", worker_code, str(cold_dir)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            ))
        for proc in procs:
            stdout, stderr = proc.communicate(timeout=max(0, deadline - time.monotonic()))
            assert proc.returncode == 0, stderr
            outputs.append(stdout.strip())
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
        for proc in procs:
            proc.communicate(timeout=10)

    assert len(set(outputs)) == 1
    remaining_tmp = list(cold_dir.glob("*.tmp"))
    assert remaining_tmp == []
    built_sos = list(cold_dir.glob("localsearch_*.so"))
    assert len(built_sos) == 1


def _exact_lexsort_topk(queries: np.ndarray, vectors: np.ndarray, k: int, *, metric: Metric) -> tuple[np.ndarray, np.ndarray]:
    """Reference top-k ordered strictly by ``(-score, position)``."""
    full = metric_scores(queries, vectors, metric=metric)
    width = min(k, len(vectors))
    if len(queries) == 0 or width == 0:
        return np.empty((len(queries), width), dtype=np.float32), np.empty((len(queries), width), dtype=np.int64)
    pos_grid = np.broadcast_to(np.arange(len(vectors), dtype=np.int64), full.shape)
    order = np.lexsort((pos_grid, -full), axis=1)[:, :width]
    return np.take_along_axis(full, order, axis=1), order


def test_topk_corpus_agreement_ties_and_readonly_memmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import palette.math as pal_math

    rng = np.random.default_rng(2026)
    for metric in ("ip", "l2"):
        queries = rng.normal(size=(25, 12)).astype(np.float32)
        vectors = rng.normal(size=(67, 12)).astype(np.float32)
        for k in (1, 15, 67, 100):
            s_ref, p_ref = topk(queries, vectors, k, metric=metric, batch_size=13)
            s_got, p_got = topk_corpus(
                queries, vectors, k, metric=metric, query_batch_size=7, vector_batch_size=11
            )
            assert s_got.dtype == np.float32 and p_got.dtype == np.int64
            assert s_got.shape == s_ref.shape and p_got.shape == p_ref.shape
            np.testing.assert_array_equal(p_got, p_ref)
            np.testing.assert_allclose(s_got, s_ref, rtol=1e-6, atol=1e-6)

        # Empty query / empty corpus edge cases
        s_eq, p_eq = topk_corpus(queries[:0], vectors, 5, metric=metric)
        assert s_eq.shape == (0, 5) and p_eq.shape == (0, 5)
        s_ev, p_ev = topk_corpus(queries, vectors[:0], 5, metric=metric)
        assert s_ev.shape == (len(queries), 0) and p_ev.shape == (len(queries), 0)

    # Exact deterministic tie-breaking (-score, position) across query and vector block boundaries
    all_zero_q = np.zeros((9, 6), dtype=np.float32)
    all_zero_v = np.zeros((31, 6), dtype=np.float32)
    for metric in ("ip", "l2"):
        s_z, p_z = topk_corpus(all_zero_q, all_zero_v, 10, metric=metric, query_batch_size=4, vector_batch_size=7)
        np.testing.assert_array_equal(s_z, np.zeros((9, 10), dtype=np.float32))
        np.testing.assert_array_equal(p_z, np.broadcast_to(np.arange(10, dtype=np.int64), (9, 10)))

    # Quantized vectors with multi-block ties, negative scores, and -0.0 / +0.0 ties
    q_tied = rng.integers(-2, 3, size=(17, 6)).astype(np.float32)
    q_tied[0] = np.array([-0.0, 0.0, -1.0, 1.0, 0.0, -0.0], dtype=np.float32)
    v_tied = rng.integers(-2, 3, size=(43, 6)).astype(np.float32)
    # Duplicate rows across multiple blocks of size 9 so ties span block boundaries
    for dup_pos in (0, 4, 9, 17, 18, 27, 42):
        v_tied[dup_pos] = v_tied[4]
    for metric in ("ip", "l2"):
        for k in (1, 3, 5, 12, 43):
            s_exp, p_exp = _exact_lexsort_topk(q_tied, v_tied, k, metric=metric)
            s_got, p_got = topk_corpus(
                q_tied, v_tied, k, metric=metric, query_batch_size=5, vector_batch_size=9
            )
            np.testing.assert_array_equal(p_got, p_exp)
            np.testing.assert_array_equal(s_got, s_exp)

    # Validation errors
    with pytest.raises(ValueError, match="positive"):
        topk_corpus(queries, vectors, 0, metric="ip")
    with pytest.raises(ValueError, match="positive"):
        topk_corpus(queries, vectors, 4, metric="ip", query_batch_size=0)
    with pytest.raises(ValueError, match="compatible 2D"):
        topk_corpus(queries[:, :3], vectors, 4, metric="ip")
    with pytest.raises(ValueError, match="metric"):
        topk_corpus(queries, vectors, 4, metric="cos")  # type: ignore[arg-type]

    # Zero-copy read-only np.memmap verification across topk_corpus, hard_assign (with empty-cell repair), and pad_cells
    npy_path = tmp_path / "corpus.npy"
    raw = rng.normal(size=(96, 8)).astype(np.float32)
    np.save(npy_path, raw)
    mm = np.load(npy_path, mmap_mode="r")
    assert isinstance(mm, np.memmap) and not mm.flags.writeable

    copied_rows: list[int] = []
    orig_torch_array = pal_math.torch_array

    def spy_torch_array(values: np.ndarray, *, dtype: np.dtype | type = np.float32) -> np.ndarray:
        copied_rows.append(int(np.asarray(values).shape[0]))
        return orig_torch_array(values, dtype=dtype)

    monkeypatch.setattr(pal_math, "torch_array", spy_torch_array)
    s_mm, p_mm = topk_corpus(queries[:6, :8], mm, 14, metric="l2", query_batch_size=4, vector_batch_size=16)
    assert max(copied_rows) <= 16  # Never copies the 96-row read-only memmap in full!
    s_ram, p_ram = _exact_lexsort_topk(queries[:6, :8], raw, 14, metric="l2")
    np.testing.assert_array_equal(p_mm, p_ram)
    np.testing.assert_allclose(s_mm, s_ram, rtol=1e-6, atol=1e-6)

    # Trigger empty-cell repair in hard_assign (far centroids that win 0 initial nearest assignments)
    copied_rows.clear()
    init_c = np.vstack([raw[:6], np.full((6, 8), 100.0, dtype=np.float32) + np.arange(6, dtype=np.float32)[:, None]])
    members_mm = hard_assign(mm, init_c, max_cluster_size=20, metric="l2", batch_size=16)
    assert max(copied_rows) <= 16  # Empty-cell repair streamed in slices of 16, never copying 96-row memmap!
    members_ram = hard_assign(raw.copy(), init_c, max_cluster_size=20, metric="l2", batch_size=65_536)
    for m_got, m_exp in zip(members_mm, members_ram, strict=True):
        np.testing.assert_array_equal(m_got, m_exp)

    recomputed = recompute_centroids(mm, members_mm)
    copied_rows.clear()
    cells_mm, n_mem_mm = pad_cells(mm, recomputed, members_mm, max_cluster_size=24, metric="l2", batch_size=16)
    assert max(copied_rows) <= 16
    cells_ram, n_mem_ram = pad_cells(raw.copy(), recomputed, members_ram, max_cluster_size=24, metric="l2", batch_size=65_536)
    np.testing.assert_array_equal(n_mem_mm, n_mem_ram)
    np.testing.assert_array_equal(cells_mm, cells_ram)

    # Verify pad_cells duplicate detection works for both sorted and unsorted member lists
    unsorted_valid = [np.array([3, 1], dtype=np.int32), np.array([2, 0], dtype=np.int32)]
    cells_u, _ = pad_cells(raw[:6], recomputed[:2], unsorted_valid, max_cluster_size=4, metric="ip")
    np.testing.assert_array_equal(cells_u[0, :2], [3, 1])
    with pytest.raises(ValueError, match="duplicate"):
        pad_cells(raw[:6], recomputed[:2], [np.array([3, 1, 3], dtype=np.int32), np.array([0], dtype=np.int32)], 4)


def test_hard_assign_empty_cell_repair_cascading_eligibility_and_ties() -> None:
    # 6 docs initially all nearest to centroid 0 except doc 5 nearest to centroid 1 (count=1 -> ineligible);
    # centroids 2, 3, 4 are empty and must sequentially steal eligible donors from centroid 0 without emptying it.
    embeddings = np.array(
        [[0.0, 0.0], [0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [10.0, 0.0]],
        dtype=np.float32,
    )
    centroids = np.array(
        [[0.0, 0.0], [10.0, 0.0], [50.0, 0.0], [60.0, 0.0], [70.0, 0.0]],
        dtype=np.float32,
    )
    m_small_batch = hard_assign(embeddings, centroids, max_cluster_size=6, metric="l2", batch_size=2)
    m_full_batch = hard_assign(embeddings, centroids, max_cluster_size=6, metric="l2", batch_size=64)
    assert all(len(cell) >= 1 for cell in m_small_batch)
    assert sorted(np.concatenate(m_small_batch).tolist()) == [0, 1, 2, 3, 4, 5]
    for got, exp in zip(m_small_batch, m_full_batch, strict=True):
        np.testing.assert_array_equal(got, exp)


def test_reverse_ranks_openmp_bit_exact_and_large_w_int32() -> None:
    # Empty W=0 and K=0 cases
    assert reverse_ranks(np.empty((5, 0), dtype=np.int32)).shape == (5, 0)
    assert reverse_ranks(np.empty((0, 4), dtype=np.int32)).shape == (0, 4)

    # Multi-threaded OpenMP path (K * W = 600 * 128 = 76,800 >= 32,768) vs exact reference
    rng = np.random.default_rng(909)
    centroids = rng.normal(size=(600, 10)).astype(np.float32)
    idx = _centroid_knn(centroids, 128, metric="l2")
    rev = reverse_ranks(idx)
    assert rev.dtype == np.int16 and rev.shape == (600, 128)

    # Reference via Python dicts per row
    pos_maps = [{int(nbr): r for r, nbr in enumerate(idx[u])} for u in range(len(idx))]
    ref_rev = np.array(
        [[pos_maps[int(idx[u, p])].get(u, 128) for p in range(128)] for u in range(len(idx))],
        dtype=np.int16,
    )
    assert np.array_equal(rev, ref_rev)

    # Large W > 32767 (int16 overflow threshold): must promote cleanly to int32 with sentinel W=32768
    w_big = 32_768
    idx_big = np.ones((3, w_big), dtype=np.int32)
    idx_big[0, :] = 1
    idx_big[1, :] = 2
    idx_big[1, 32_767] = 0  # 0 appears in 1's list at rank 32767
    idx_big[2, :] = 0  # 1 is absent from 2's list -> sentinel 32768 (> int16 max!)
    rev_big = reverse_ranks(idx_big)
    assert rev_big.dtype == np.int32 and rev_big.shape == (3, w_big)
    assert np.all(rev_big[0] == 32_767)
    assert np.all(rev_big[1, :-1] == 32_768)
    assert rev_big[1, -1] == 0  # node 1 sits at rank 0 of idx_big[0]

    with pytest.raises(ValueError, match="invalid"):
        reverse_ranks(np.array([[-1, 1], [0, 1]], dtype=np.int32))


def test_zero_ulp_csr_weights_all_rank_pairs_1_to_2561() -> None:
    # Construct an exact bipartite graph of size K = 2 * 2561 = 5122 with W = 2561 using orthogonal
    # modular shifts (gcd(2, 2561) == 1), exercising EVERY (r1, r2) pair in {1..2561} x {1..2561} (6,558,721 pairs!).
    m_mod = 2561
    k_mut = 2 * m_mod
    a = np.arange(m_mod, dtype=np.int32)[:, None]
    p = np.arange(m_mod, dtype=np.int32)[None, :]
    top_half = m_mod + ((a + p) % m_mod)
    bottom_half = (p - a) % m_mod  # in row (m_mod + b) at col p2, neighbor is (p2 - b) % m_mod
    idx_mut = np.vstack([top_half, bottom_half]).astype(np.int32)

    indptr, indices, data = build_rank_weight_csr(idx_mut)
    rev_mut = reverse_ranks(idx_mut)
    r_uv = np.arange(1, m_mod + 1, dtype=np.float32)[None, :]
    r_vu = rev_mut.astype(np.float32) + 1.0
    weights = (1.0 / (r_uv * r_vu)).astype(np.float32)
    ref = sp.csr_matrix(
        (weights.ravel(), (np.repeat(np.arange(k_mut, dtype=np.int32), m_mod), idx_mut.ravel())),
        shape=(k_mut, k_mut),
        dtype=np.float32,
    )
    ref = ((ref + ref.T) * 0.5).tocsr()
    ref.eliminate_zeros()
    ref.sort_indices()
    assert np.array_equal(indptr, ref.indptr.astype(np.int64))
    assert np.array_equal(indices, ref.indices)
    assert np.array_equal(data, ref.data)

    # Also test all unilateral ranks r1 in 1..2560 against W = 2560 (r2 = 2561, halved weight in both rows)
    w_uni = 2560
    k_uni = w_uni + 2
    idx_uni = np.empty((k_uni, w_uni), dtype=np.int32)
    # Row 0 points to 1..2560; rows 1..2560 point to {1..2561} \ {self} so 0 is absent from all of 1..2560!
    idx_uni[0] = np.arange(1, w_uni + 1, dtype=np.int32)
    pool = np.arange(1, k_uni, dtype=np.int32)
    for u in range(1, k_uni):
        idx_uni[u] = pool[pool != u]
    ip_u, ind_u, dat_u = build_rank_weight_csr(idx_uni)
    rev_u = reverse_ranks(idx_uni)
    w_mat = (1.0 / (np.arange(1, w_uni + 1, dtype=np.float32)[None, :] * (rev_u.astype(np.float32) + 1.0))).astype(
        np.float32
    )
    ref_u = sp.csr_matrix(
        (w_mat.ravel(), (np.repeat(np.arange(k_uni, dtype=np.int32), w_uni), idx_uni.ravel())),
        shape=(k_uni, k_uni),
        dtype=np.float32,
    )
    ref_u = ((ref_u + ref_u.T) * 0.5).tocsr()
    ref_u.eliminate_zeros()
    ref_u.sort_indices()
    assert np.array_equal(ip_u, ref_u.indptr.astype(np.int64))
    assert np.array_equal(ind_u, ref_u.indices)
    assert np.array_equal(dat_u, ref_u.data)


def test_localsearch_p_gt_max_knn_and_memoization_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import palette.clustering as pal_clustering

    _clear_color_caches()
    rng = np.random.default_rng(5150)
    centroids = rng.normal(size=(260, 12)).astype(np.float32)

    # 1. P > max_knn (w = P - 1 > max_knn) and P == K across both metrics vs scipy _rank_weight_matrix
    for metric in ("ip", "l2"):
        for num_colors, max_knn in ((45, 16), (120, 32), (260, 16)):
            ip_got, idx_got, dat_got = _rank_weight_rows(
                centroids, num_colors, metric=metric, batch_size=64, knn_mult=4, max_knn=max_knn
            )
            m_ref = _reference_rank_weight_matrix(
                centroids, num_colors, metric=metric, batch_size=64, knn_mult=4, max_knn=max_knn
            )
            assert np.array_equal(ip_got, m_ref.indptr.astype(np.int64))
            assert np.array_equal(idx_got, m_ref.indices)
            assert np.array_equal(dat_got, m_ref.data)

            # Compare localsearch_colors against localsearch_swap fed directly from scipy _rank_weight_matrix
            init_colors = (np.random.default_rng(7).permutation(len(centroids)) % num_colors).astype(np.int32)
            perm_rng = np.random.default_rng(7)
            perms = np.stack([perm_rng.permutation(len(centroids)) for _ in range(6)])
            expected_colors = localsearch_swap(
                m_ref.indptr.astype(np.int64), m_ref.indices, m_ref.data, init_colors, perms, num_colors
            )
            got_colors = localsearch_colors(
                centroids, num_colors, metric=metric, batch_size=64, seed=7, knn_mult=4, max_knn=max_knn
            )
            assert np.array_equal(got_colors, expected_colors)

    # 2. Verify single-cell k-NN & CSR memoization hits and cross-metric / content-change invalidation
    _clear_color_caches()
    knn_calls: list[int] = []
    csr_calls: list[tuple[int, int]] = []
    orig_knn = pal_clustering._centroid_knn_with_ties
    orig_csr = pal_clustering.build_rank_weight_csr

    def spy_knn(c: np.ndarray, width: int, **kw):  # type: ignore[no-untyped-def]
        knn_calls.append(int(width))
        return orig_knn(c, width, **kw)

    def spy_csr(idx: np.ndarray, **kw):  # type: ignore[no-untyped-def]
        csr_calls.append(idx.shape)
        return orig_csr(idx, **kw)

    monkeypatch.setattr(pal_clustering, "_centroid_knn_with_ties", spy_knn)
    monkeypatch.setattr(pal_clustering, "build_rank_weight_csr", spy_csr)

    # P=20 with max_knn=64 -> w=64 (1st k-NN call + 1st CSR build)
    c_p20 = localsearch_colors(centroids, 20, metric="l2", seed=3, knn_mult=4, max_knn=64)
    assert knn_calls == [64] and csr_calls == [(260, 64)]

    # P=32 with max_knn=64 -> w=64 (equal w -> hits BOTH _KNN_CACHE and _CSR_CACHE!)
    c_p32 = localsearch_colors(centroids, 32, metric="l2", seed=3, knn_mult=4, max_knn=64)
    assert knn_calls == [64] and csr_calls == [(260, 64)]

    # P=8 with max_knn=64 -> w=32 < 64 (slices cached idx[:, :32] -> 0 new k-NN calls, 1 new CSR build!)
    c_p8 = localsearch_colors(centroids, 8, metric="l2", seed=3, knn_mult=4, max_knn=64)
    assert knn_calls == [64] and csr_calls == [(260, 64), (260, 32)]

    # P=90 with max_knn=64 -> w=89 > 64 (recomputes k-NN up to 89 + 1 new CSR build)
    c_p90 = localsearch_colors(centroids, 90, metric="l2", seed=3, knn_mult=4, max_knn=64)
    assert knn_calls == [64, 89] and csr_calls == [(260, 64), (260, 32), (260, 89)]

    # Switching metric="ip" on identical centroids must NOT reuse "l2" cache
    c_ip32 = localsearch_colors(centroids, 32, metric="ip", seed=3, knn_mult=4, max_knn=64)
    assert knn_calls == [64, 89, 64]

    # Mutating centroids content in-place (same object id!) must invalidate via SHA-256 content digest
    centroids_mut = centroids.copy()
    _ = localsearch_colors(centroids_mut, 32, metric="ip", seed=3, knn_mult=4, max_knn=64)
    prev_knn_len = len(knn_calls)
    centroids_mut[0, 0] += 1.0  # identical id(centroids_mut), changed content!
    c_mut = localsearch_colors(centroids_mut, 32, metric="ip", seed=3, knn_mult=4, max_knn=64)
    assert len(knn_calls) == prev_knn_len + 1

    # Verify every memoized output is 0-ULP bit-exact against cold uncached computation
    for p_val, metric_val, got_col, arr in (
        (20, "l2", c_p20, centroids),
        (32, "l2", c_p32, centroids),
        (8, "l2", c_p8, centroids),
        (90, "l2", c_p90, centroids),
        (32, "ip", c_ip32, centroids),
        (32, "ip", c_mut, centroids_mut),
    ):
        _clear_color_caches()
        m_cold = _reference_rank_weight_matrix(arr, p_val, metric=metric_val, knn_mult=4, max_knn=64)  # type: ignore[arg-type]
        init_c = (np.random.default_rng(3).permutation(len(arr)) % p_val).astype(np.int32)
        p_rng = np.random.default_rng(3)
        p_mat = np.stack([p_rng.permutation(len(arr)) for _ in range(6)])
        cold_col = localsearch_swap(m_cold.indptr.astype(np.int64), m_cold.indices, m_cold.data, init_c, p_mat, p_val)
        assert np.array_equal(got_col, cold_col)

    # Verify CSR_CACHE_MAX_NNZ guard: oversized CSR is not retained, while _KNN_CACHE still hits
    _clear_color_caches()
    knn_calls.clear()
    csr_calls.clear()
    monkeypatch.setattr(pal_clustering, "CSR_CACHE_MAX_NNZ", 100)
    c1 = localsearch_colors(centroids, 20, metric="l2", seed=5, knn_mult=4, max_knn=64)
    c2 = localsearch_colors(centroids, 24, metric="l2", seed=5, knn_mult=4, max_knn=64)
    assert len(knn_calls) == 1  # k-NN still hit!
    assert len(csr_calls) == 2  # CSR rebuilt rather than retaining > CSR_CACHE_MAX_NNZ
    assert not np.array_equal(c1, c2)


def test_reverse_ranks_tiled_parity_int16_int32_and_validation() -> None:
    rng = np.random.default_rng(2027)
    centroids = rng.normal(size=(600, 10)).astype(np.float32)
    idx = _centroid_knn(centroids, 128, metric="l2")
    ref = reverse_ranks(idx)
    row_bytes = 128 * (4 + 2)  # int32 + int16 = 768 B/row

    for tile_bytes in (1, row_bytes, row_bytes + 1, row_bytes * 7 + 100, row_bytes * 64, row_bytes * 599, row_bytes * 600):
        got = reverse_ranks(idx, max_tile_bytes=tile_bytes)
        assert got.dtype == np.int16 and got.shape == ref.shape
        assert np.array_equal(got, ref), f"tiled reverse_ranks mismatch at max_tile_bytes={tile_bytes}"

    # Wide W = 32768 (int32 reverse ranks) split across 3 tiles with snake scan on odd tile 1
    w_big = 32_768
    idx_big = np.ones((5, w_big), dtype=np.int32)
    idx_big[0, :] = 3
    idx_big[0, 17] = 4
    idx_big[1, :] = 4
    idx_big[2, :] = 0
    idx_big[2, 32_767] = 3
    idx_big[3, :] = 2
    idx_big[3, 500] = 0
    idx_big[4, :] = 1
    ref_big = reverse_ranks(idx_big)
    got_big = reverse_ranks(idx_big, max_tile_bytes=w_big * 8 * 2)  # 2 rows/tile -> [0,2), [2,4), [4,5)
    assert got_big.dtype == np.int32
    assert np.array_equal(got_big, ref_big)

    with pytest.raises(ValueError, match="positive"):
        reverse_ranks(idx, max_tile_bytes=0)
    bad = idx.copy()
    bad[450, 7] = 600  # out-of-range neighbor in a later tile
    with pytest.raises(ValueError, match="invalid"):
        reverse_ranks(bad, max_tile_bytes=row_bytes * 64)


def test_build_rank_weight_csr_mmap_streamed_chunks_zero_ulp_parity(tmp_path: Path) -> None:
    import palette._cpp_ext as cpp_ext

    scratch = tmp_path / "scratch"
    rng = np.random.default_rng(4242)
    # K * W = 350 * 96 = 33,600 >= 32,768 exercises multi-threaded OpenMP across tiles and chunks
    centroids = rng.integers(-2, 3, size=(350, 8)).astype(np.float32)
    idx = _centroid_knn(centroids, 96, metric="l2", batch_size=41)
    ref_ip, ref_indices, ref_data = build_rank_weight_csr(idx)

    for chunk_nnz in (1, 101, 1_500, 100_000):
        ip, ind_mm, dat_mm = build_rank_weight_csr(
            idx,
            scratch_dir=scratch,
            mmap_min_elems=0,
            max_tile_bytes=96 * 6 * 19,  # 19 rows/tile -> 19 tiles with alternating snake scans
            max_chunk_nnz=chunk_nnz,
        )
        assert isinstance(ind_mm, np.memmap) and not ind_mm.flags.writeable
        assert isinstance(dat_mm, np.memmap) and not dat_mm.flags.writeable
        # Unlinked TemporaryFile leaves zero visible directory entries even while mapped!
        assert list(scratch.iterdir()) == []
        # Verify zero-copy C-contiguous buffer view for localsearch_swap
        assert np.shares_memory(cpp_ext.as_c(np.asarray(ind_mm), np.int32), ind_mm)
        assert np.shares_memory(cpp_ext.as_c(np.asarray(dat_mm), np.float32), dat_mm)
        assert np.array_equal(ip, ref_ip)
        assert np.array_equal(ind_mm, ref_indices)
        assert np.array_equal(dat_mm, ref_data)
        del ind_mm, dat_mm
        assert list(scratch.iterdir()) == []

    # Pure unilateral hub-and-spoke graph where node 0 points to 1..64 and 1..139 never point to 0
    w_uni, k_uni = 64, 140
    idx_uni = np.empty((k_uni, w_uni), dtype=np.int32)
    idx_uni[0] = np.arange(1, w_uni + 1, dtype=np.int32)
    pool = np.arange(1, k_uni, dtype=np.int32)
    for u in range(1, k_uni):
        idx_uni[u] = pool[pool != u][:w_uni]
    ref_u = build_rank_weight_csr(idx_uni)
    got_u = build_rank_weight_csr(
        idx_uni, scratch_dir=scratch, mmap_min_elems=0, max_tile_bytes=w_uni * 6 * 11, max_chunk_nnz=200
    )
    for g, r in zip(got_u, ref_u, strict=True):
        assert np.array_equal(g, r)

    with pytest.raises(ValueError, match="positive"):
        build_rank_weight_csr(idx, max_tile_bytes=0)
    with pytest.raises(ValueError, match="positive"):
        build_rank_weight_csr(idx, max_chunk_nnz=0)
    dup_idx = idx.copy()
    dup_idx[10, 5] = dup_idx[10, 0]
    with pytest.raises(ValueError, match="invalid"):
        build_rank_weight_csr(dup_idx, scratch_dir=scratch, mmap_min_elems=0, max_chunk_nnz=500)


def test_localsearch_colors_large_graph_path_parity_and_cache_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import palette._localsearch as pal_ls
    import palette.clustering as pal_clustering
    from experiments.cache import StageCache
    from experiments.payload import run_payload_experiment

    assert DEFAULT_CSR_MMAP_MIN_ELEMS == 1_500_000_000
    assert pal_clustering.KNN_CACHE_MAX_ELEMS == 500_000_000

    scratch = tmp_path / "mmap_scratch"
    cases: list[tuple[int, int, Metric, int, int, int, str]] = [
        (96, 12, "ip", 0, 4, 2560, "clustered"),
        (115, 16, "l2", 3, 2, 24, "quantized_ties"),
        (180, 45, "ip", 11, 4, 16, "p_gt_max_knn"),
        (210, 19, "l2", 7, 3, 40, "clustered"),
    ]
    for n_cells, num_colors, metric, seed, knn_mult, max_knn, kind in cases:
        rng = np.random.default_rng(500 + n_cells + seed)
        if kind == "quantized_ties":
            centroids = rng.integers(-1, 2, size=(n_cells, 6)).astype(np.float32)
        else:
            centers = rng.normal(size=(8, 10)).astype(np.float32)
            centroids = (
                centers[rng.integers(len(centers), size=n_cells)]
                + 0.2 * rng.normal(size=(n_cells, 10))
            ).astype(np.float32)

        ref_py, _ = _reference_localsearch_colors(
            centroids, num_colors, metric=metric, batch_size=23, seed=seed, knn_mult=knn_mult, max_knn=max_knn
        )
        ref_ram = localsearch_colors(
            centroids, num_colors, metric=metric, batch_size=23, seed=seed, knn_mult=knn_mult, max_knn=max_knn
        )
        # Run immediately after ref_ram (without manual cache clear) to verify mmap_min_elems=0 bypasses RAM caches
        got_mmap = localsearch_colors(
            centroids,
            num_colors,
            metric=metric,
            batch_size=17,
            seed=seed,
            knn_mult=knn_mult,
            max_knn=max_knn,
            scratch_dir=scratch,
            mmap_min_elems=0,
            max_tile_bytes=1_024,
            max_chunk_nnz=350,
        )
        assert np.array_equal(got_mmap, ref_py)
        assert np.array_equal(got_mmap, ref_ram)
        assert list(scratch.iterdir()) == []
        # Neither _KNN_CACHE nor _CSR_CACHE may hold an np.memmap
        if pal_clustering._KNN_CACHE is not None:
            assert not isinstance(pal_clustering._KNN_CACHE[2], np.memmap)
        assert pal_clustering._CSR_CACHE is None

    # Verify stale narrower _KNN_CACHE is dropped BEFORE computing a wider k-NN that exceeds KNN_CACHE_MAX_ELEMS
    _clear_color_caches()
    c_med = np.random.default_rng(91).normal(size=(260, 8)).astype(np.float32)
    monkeypatch.setattr(pal_clustering, "KNN_CACHE_MAX_ELEMS", 10_000)
    _ = localsearch_colors(c_med, 8, metric="l2", seed=1, knn_mult=4, max_knn=64)  # w=32 -> 8,320 <= 10,000 (cached)
    assert pal_clustering._KNN_CACHE is not None and pal_clustering._KNN_CACHE[1] == 32
    _ = localsearch_colors(c_med, 60, metric="l2", seed=1, knn_mult=4, max_knn=64)  # w=64 -> 16,640 > 10,000
    assert pal_clustering._KNN_CACHE is None  # stale w=32 cache was dropped!

    # Verify resolve_scratch_dir precedence: explicit > PALETTE_MMAP_DIR > non-tmpfs /var/tmp fallback > TMPDIR
    explicit = tmp_path / "explicit"
    monkeypatch.setenv("PALETTE_MMAP_DIR", str(tmp_path / "from_env"))
    assert resolve_scratch_dir(explicit) == explicit
    assert resolve_scratch_dir(None) == tmp_path / "from_env"
    monkeypatch.delenv("PALETTE_MMAP_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "custom_tmpdir"))
    assert resolve_scratch_dir(None) == Path(tempfile.gettempdir())
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(pal_ls, "_is_tmpfs", lambda p: Path(p) != Path("/var/tmp"))
    if Path("/var/tmp").is_dir():
        assert resolve_scratch_dir(None) == Path("/var/tmp")

    # Verify StageCache.cluster_layout threads cache_dir as scratch_dir and StageCache.release() clears color caches
    _clear_color_caches()
    seen_scratch: list[Path | None] = []
    orig_localsearch = pal_clustering.localsearch_colors

    def spy_ls(*args, **kwargs):  # type: ignore[no-untyped-def]
        sd = kwargs.get("scratch_dir")
        seen_scratch.append(None if sd is None else Path(sd))
        return orig_localsearch(*args, **kwargs)

    monkeypatch.setattr(pal_clustering, "localsearch_colors", spy_ls)
    monkeypatch.setattr(pal_clustering, "KNN_CACHE_MAX_ELEMS", 500_000_000)
    cache_dir = tmp_path / "stage_cache"
    sc = StageCache(cache_dir)
    x_tiny = np.random.default_rng(12).normal(size=(48, 4)).astype(np.float32)
    cfg = IndexConfig(n_clusters=12, max_cluster_size=8, n_probe=3, coloring="localsearch", num_colors=3)
    _ = sc.cluster_layout(x_tiny, "fp_tiny", cfg)
    assert seen_scratch == [cache_dir]
    assert pal_clustering._KNN_CACHE is not None and pal_clustering._CSR_CACHE is not None
    sc.release()
    assert pal_clustering._KNN_CACHE is None and pal_clustering._CSR_CACHE is None

    # Verify run_payload_experiment clears color caches even for in-memory runs (cache_dir=None)
    q_tiny = x_tiny[:4].copy()
    docs_tiny = [f"d{i}" for i in range(len(x_tiny))]
    qids_tiny = [f"q{i}" for i in range(len(q_tiny))]
    qrels_tiny = {qid: {docs_tiny[i]: 1} for i, qid in enumerate(qids_tiny)}
    _ = run_payload_experiment(
        x_tiny,
        q_tiny,
        qrels_tiny,
        points=[{"n_clusters": 12, "max_cluster_size": 8, "n_probe": 3, "m_subvectors": 2}],
        doc_ids=docs_tiny,
        query_ids=qids_tiny,
        top_k=4,
    )
    assert pal_clustering._KNN_CACHE is None and pal_clustering._CSR_CACHE is None



