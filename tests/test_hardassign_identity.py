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

"""Bit-identity of the optimized hard_assign / pad_cells / topk_corpus against verbatim 3231a6f reference copies."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from palette import clustering
from palette.clustering import (
    ClusterLayout,
    build_clusters,
    hard_assign,
    pad_cells,
    recompute_centroids,
)
from palette.config import IndexConfig
from palette.math import (
    BATCH_SIZE,
    CORPUS_QUERY_BATCH_SIZE,
    CORPUS_SCORE_BLOCK_BYTES,
    HARD_ASSIGN_BLOCK_BYTES,
    _merge_topk_block,
    _pack_score_pos,
    kmeans_fit,
    scaled_batch,
    to_tensor,
    topk,
    topk_corpus,
    torch_device,
)

# ---------------------------------------------------------------------------------------------------------------
# Verbatim 3231a6f reference implementations (only renamed).
# ---------------------------------------------------------------------------------------------------------------


def ref_topk_corpus(queries, vectors, k, *, metric, query_batch_size=CORPUS_QUERY_BATCH_SIZE, vector_batch_size=BATCH_SIZE):
    q, x = np.asarray(queries), np.asarray(vectors)
    n_queries, n_vectors = len(q), len(x)
    width = min(k, n_vectors)
    output_scores = np.empty((n_queries, width), dtype=np.float32)
    output_positions = np.empty((n_queries, width), dtype=np.int64)
    q_step = scaled_batch(query_batch_size, max(min(vector_batch_size, n_vectors), 2 * width), budget_bytes=CORPUS_SCORE_BLOCK_BYTES)
    device = torch_device()
    with torch.inference_mode():
        for q_start in range(0, n_queries, q_step):
            q_stop = min(q_start + q_step, n_queries)
            q_tile_t = to_tensor(q[q_start:q_stop], device=device)
            best_scores = best_pos = None
            for v_start in range(0, n_vectors, vector_batch_size):
                v_stop = min(v_start + vector_batch_size, n_vectors)
                v_t = to_tensor(x[v_start:v_stop], device=device)
                scores = q_tile_t @ v_t.T
                if metric == "l2":
                    scores.sub_(0.5 * (v_t * v_t).sum(dim=1))
                del v_t
                best_scores, best_pos = _merge_topk_block(best_scores, best_pos, scores, v_start, width)
                del scores
            _, order = torch.sort(_pack_score_pos(best_scores, best_pos), dim=1, descending=True)
            output_scores[q_start:q_stop] = best_scores.gather(1, order).cpu().numpy()
            output_positions[q_start:q_stop] = best_pos.gather(1, order).cpu().numpy()
    return output_scores, output_positions


def ref_hard_assign(embeddings, centroids, max_cluster_size, *, metric="ip", batch_size=BATCH_SIZE):
    x = embeddings
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    n_docs, n_cells = len(x), len(c)
    _, nearest = topk(x, c, 1, metric=metric, batch_size=scaled_batch(batch_size, n_cells, budget_bytes=HARD_ASSIGN_BLOCK_BYTES))
    labels = nearest[:, 0].astype(np.int32, copy=True)
    counts = np.bincount(labels, minlength=n_cells).astype(np.int64)
    while bool(np.any(counts > max_cluster_size)):
        overflow, underfull = np.flatnonzero(counts > max_cluster_size), np.flatnonzero(counts < max_cluster_size)
        docs = np.flatnonzero(np.isin(labels, overflow))
        cand_scores, local_cands = topk(x[docs], c[underfull], min(8, len(underfull)), metric=metric,
                                        batch_size=scaled_batch(batch_size, len(underfull), budget_bytes=HARD_ASSIGN_BLOCK_BYTES))
        cands = underfull[local_cands]
        losses = clustering._row_pair_scores(x, c, docs, labels[docs], metric=metric) - cand_scores[:, 0]
        needed, moved = int(np.maximum(counts - max_cluster_size, 0).sum()), 0
        for rec in np.argsort(losses, kind="stable"):
            doc = int(docs[rec])
            src = int(labels[doc])
            if counts[src] <= max_cluster_size:
                continue
            target = next((int(cid) for cid in cands[rec] if counts[int(cid)] < max_cluster_size), -1)
            if target >= 0:
                labels[doc] = target
                counts[src] -= 1
                counts[target] += 1
                moved += 1
                if moved == needed:
                    break
        if moved == 0:
            raise RuntimeError("hard assignment repair made no progress")
    empty = np.flatnonzero(counts == 0)
    if len(empty) and n_docs >= n_cells:
        init_order = np.argsort(labels, kind="stable").astype(np.int32)
        init_offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
        eligible = counts[labels] > 1
        device = torch_device()
        v_step, e_step = max(1, batch_size), 128
        with torch.inference_mode():
            for e_start in range(0, len(empty), e_step):
                e_batch = empty[e_start : e_start + e_step]
                k_keep = 2 * len(e_batch)
                q_t = to_tensor(c[e_batch], device=device)
                best_scores = best_donors = None
                for v_start in range(0, n_docs, v_step):
                    v_stop = min(v_start + v_step, n_docs)
                    elig_slice = eligible[v_start:v_stop]
                    n_elig = int(np.count_nonzero(elig_slice))
                    if n_elig == 0:
                        continue
                    v_t = to_tensor(x[v_start:v_stop], device=device)
                    scores = q_t @ v_t.T
                    if metric == "l2":
                        scores.sub_(0.5 * (v_t * v_t).sum(dim=1))
                    del v_t
                    scores.masked_fill_(~torch.from_numpy(elig_slice).to(device=device), -torch.inf)
                    best_scores, best_donors = _merge_topk_block(best_scores, best_donors, scores, v_start, k_keep, max_block_k=n_elig)
                    del scores
                _, order_top = torch.sort(_pack_score_pos(best_scores, best_donors), dim=1, descending=True)
                donors_cpu = best_donors.gather(1, order_top).cpu().numpy()
                for idx_in_tile, target in enumerate(e_batch.tolist()):
                    row_donors = donors_cpu[idx_in_tile]
                    donor = int(row_donors[eligible[row_donors]][0])
                    src = int(labels[donor])
                    counts[src] -= 1
                    labels[donor] = target
                    counts[target] += 1
                    eligible[donor] = False
                    if counts[src] == 1:
                        eligible[init_order[int(init_offsets[src]) : int(init_offsets[src + 1])]] = False
    order = np.argsort(labels, kind="stable").astype(np.int32)
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    return [order[int(offsets[k]) : int(offsets[k + 1])].copy() for k in range(n_cells)]


def ref_pad_cells(embeddings, centroids, members, max_cluster_size, *, metric="ip", batch_size=BATCH_SIZE):
    x, c = embeddings, np.ascontiguousarray(centroids, dtype=np.float32)
    n_docs, n_cells = len(x), len(c)
    h_eff = min(max_cluster_size, n_docs)
    n_members = np.asarray([len(cell) for cell in members], dtype=np.int32)
    cells = np.empty((n_cells, h_eff), dtype=np.int32)
    if np.all(n_members == h_eff):
        for k, cell in enumerate(members):
            cells[k] = np.asarray(cell, dtype=np.int32)
        return cells, n_members
    _, nearest = ref_topk_corpus(c, x, h_eff, metric=metric, vector_batch_size=batch_size)
    seen = np.zeros(n_docs, dtype=bool)
    for k, cell in enumerate(members):
        row = np.asarray(cell, dtype=np.int32)
        m = len(row)
        cells[k, :m] = row
        if m < h_eff:
            seen[row] = True
            cand = nearest[k]
            cells[k, m:] = cand[~seen[cand]][: h_eff - m]
            seen[row] = False
    return cells, n_members


# ---------------------------------------------------------------------------------------------------------------
# Adversarial data: under-trained K-means (10 points per centroid), far-away centroids (empty cells), duplicates (ties).
# ---------------------------------------------------------------------------------------------------------------


def _regime(n=6000, d=16, k=120, n_far=40, n_dup=600, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(12, d)).astype(np.float32) * 4
    x = (centers[rng.integers(0, 12, size=n)] + rng.normal(size=(n, d)).astype(np.float32)).astype(np.float32)
    x[rng.choice(n, n_dup, replace=False)] = x[rng.choice(n, n_dup, replace=False)]  # exact duplicate rows -> ties
    sample = x[rng.choice(n, 10 * k, replace=False)]
    _, init = kmeans_fit(sample, k, seed=seed, n_init=1, max_iter=5)
    init = init.copy()
    init[rng.choice(k, n_far, replace=False)] = rng.normal(size=(n_far, d)).astype(np.float32) * 40  # empty cells
    h = -(-2 * n // k)
    return np.ascontiguousarray(x), np.ascontiguousarray(init, dtype=np.float32), h


def _same_members(a, b):
    return len(a) == len(b) and all(np.array_equal(u, v) for u, v in zip(a, b, strict=True))


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hard_assign_and_pad_cells_bit_identical(metric, seed):
    x, init, h = _regime(seed=seed)
    ref = ref_hard_assign(x, init, h, metric=metric, batch_size=700)
    got = hard_assign(x, init, h, metric=metric, batch_size=700)
    assert _same_members(ref, got)
    assert sum(len(m) == 0 for m in got) == 0  # empty cells were repaired
    cent = recompute_centroids(x, got, fallback_centroids=init)
    r_cells, r_n = ref_pad_cells(x, cent, ref, h, metric=metric, batch_size=700)
    g_cells, g_n = pad_cells(x, cent, got, h, metric=metric, batch_size=700)
    assert np.array_equal(r_cells, g_cells) and np.array_equal(r_n, g_n)


def test_empty_repair_fallback_path_is_identical(monkeypatch):
    """1-donor lists from the initial eligibility run dry at once, so tiles are re-searched; still identical."""
    x, init, h = _regime(n=9000, k=400, n_far=300, seed=3)
    calls = []
    orig = clustering._donor_lists
    monkeypatch.setattr(clustering, "EMPTY_EXTRA_DONORS", -(10**9))
    monkeypatch.setattr(clustering, "_donor_lists", lambda *a, **k: calls.append(len(a[2])) or orig(*a, **k))
    for metric in ("ip", "l2"):
        calls.clear()
        assert _same_members(ref_hard_assign(x, init, h, metric=metric, batch_size=1000),
                             hard_assign(x, init, h, metric=metric, batch_size=1000))  # fmt: skip
        assert len(calls) > 1, "fallback re-search was not exercised"


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("resident", [None, 1, 10_000, 1 << 30])
def test_topk_corpus_multi_tile_bit_identical(metric, resident):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(5000, 12)).astype(np.float32)
    x[100:400] = x[0]  # heavy ties
    q = rng.normal(size=(333, 12)).astype(np.float32)
    ref = ref_topk_corpus(q, x, 37, metric=metric, query_batch_size=40, vector_batch_size=611)
    got = topk_corpus(q, x, 37, metric=metric, query_batch_size=40, vector_batch_size=611, resident_bytes=resident)
    assert np.array_equal(ref[0].view(np.uint32), got[0].view(np.uint32)) and np.array_equal(ref[1], got[1])


def test_build_clusters_layout_bit_identical(monkeypatch):
    x, init, h = _regime(n=8000, k=160, seed=5)
    cfg = IndexConfig(n_clusters=160, max_cluster_size=h, n_probe=8, coloring="off", metric="l2", seed=0)
    got = build_clusters(x, cfg, initial_centroids=init, batch_size=900)
    monkeypatch.setattr(clustering, "hard_assign", ref_hard_assign)
    monkeypatch.setattr(clustering, "pad_cells", ref_pad_cells)
    ref = build_clusters(x, cfg, initial_centroids=init, batch_size=900)
    assert isinstance(got, ClusterLayout)
    for name in ("cells", "n_members", "centroids"):
        a, b = getattr(ref, name), getattr(got, name)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name
