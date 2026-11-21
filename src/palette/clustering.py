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

"""Hard-capacity IVF clustering, centroid recomputation, nearest padding, and balanced centroid coloring."""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from bisect import insort
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain, pairwise
from pathlib import Path

import numpy as np
import torch

from palette._hardassign import capacity_moves
from palette._localsearch import (
    DEFAULT_CSR_CHUNK_MAX_NNZ,
    DEFAULT_CSR_MMAP_MIN_ELEMS,
    DEFAULT_REVERSE_RANK_TILE_BYTES,
    build_rank_weight_csr,
    localsearch_swap,
    resolve_scratch_dir,
    reverse_ranks,
)
from palette.config import COLOR_KNN_MULT, MAX_COLOR_KNN, Coloring, IndexConfig, Metric
from palette.math import (
    BATCH_SIZE,
    HARD_ASSIGN_BLOCK_BYTES,
    _score_blocks,
    kmeans_fit,
    scaled_batch,
    stream_topk_tiles,
    to_tensor,
    topk,
    topk_corpus,
    torch_device,
)


@dataclass(frozen=True, slots=True)
class ClusterLayout:
    """Dense Palette cluster layout produced before PQ/OPQ encoding.

    Invariant: ``cells`` is ``(K, H_eff)`` int32 with ``H_eff = min(H, N)``,
    ``n_members`` is ``(K,)`` int32 with ``sum(n_members) == N``, ``centroids`` is
    ``(K, D)`` float32 equal to the mean of each cell's ``n_members`` rows, and
    ``colors`` is ``(K,)`` int32 or ``None``.
    """

    cells: np.ndarray
    n_members: np.ndarray
    centroids: np.ndarray
    colors: np.ndarray | None = None


def _row_pair_scores(
    embeddings: np.ndarray, centroids: np.ndarray, docs: np.ndarray, cells: np.ndarray, *, metric: Metric
) -> np.ndarray:
    docs_x = np.asarray(embeddings[docs], dtype=np.float32)
    centers = centroids[cells]
    values = np.einsum("ij,ij->i", docs_x, centers, dtype=np.float32)
    if metric == "l2":
        values -= 0.5 * np.einsum("ij,ij->i", centers, centers, dtype=np.float32)
    return values.astype(np.float32, copy=False)


def _check_capacity(n_cells: int, max_cluster_size: int, n_docs: int) -> None:
    if n_cells * max_cluster_size < n_docs:
        raise ValueError(f"infeasible index capacity: K * H = {n_cells * max_cluster_size} < N = {n_docs}")


EMPTY_TILE = 128  # empty cells per donor search (fixes the (tile, corpus block) score-product shapes)
EMPTY_EXTRA_DONORS = 256  # donors kept per empty cell beyond 2 * EMPTY_TILE before a tile must be re-searched
PAD_RESIDENT_BYTES = 4 << 30  # device bytes of centroid tiles' top-H state kept per pad_cells corpus pass


def _donor_lists(
    x: np.ndarray, c: np.ndarray, tiles: Sequence[np.ndarray], eligible: np.ndarray, widths: Sequence[int], *,
    metric: Metric, batch_size: int,
) -> list[np.ndarray]:  # fmt: skip
    """Per tile of empty cells, the top-``widths[t]`` ``eligible`` donor documents in ``(-score, position)`` order."""
    ranked = stream_topk_tiles([c[t] for t in tiles], x, widths, metric=metric, vector_batch_size=batch_size,
                               eligible=eligible)  # fmt: skip
    return [positions for _, positions in ranked]


def hard_assign(
    embeddings: np.ndarray, centroids: np.ndarray, max_cluster_size: int, *, metric: Metric = "ip", batch_size: int = BATCH_SIZE
) -> list[np.ndarray]:
    """Assign each vector to one cell of capacity ``max_cluster_size`` without duplicates.

    Invariant: every document in ``0 .. N - 1`` appears in exactly one cell, every cell
    has ``len(cell) <= max_cluster_size``, and raises ``ValueError`` if ``K * H < N``. Documents start at their
    nearest centroid; each round moves the excess of overflowing cells, cheapest first, into each document's best
    underfull candidates; then every empty cell takes its best donor from a cell that keeps at least one member.
    """
    x = embeddings if isinstance(embeddings, np.ndarray) else np.asarray(embeddings)
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    if x.ndim != 2 or c.ndim != 2 or x.shape[1] != c.shape[1]:
        raise ValueError("embeddings and centroids must be compatible 2D matrices")
    n_docs, n_cells = len(x), len(c)
    if n_docs < 1 or n_cells < 1 or max_cluster_size < 1:
        raise ValueError("embeddings, centroids, and max_cluster_size must be positive")
    _check_capacity(n_cells, max_cluster_size, n_docs)

    _, nearest = topk(x, c, 1, metric=metric, batch_size=scaled_batch(batch_size, n_cells, budget_bytes=HARD_ASSIGN_BLOCK_BYTES))
    labels = nearest[:, 0].astype(np.int32, copy=True)
    counts = np.bincount(labels, minlength=n_cells).astype(np.int64)

    while bool(np.any(counts > max_cluster_size)):
        overflow, underfull = np.flatnonzero(counts > max_cluster_size), np.flatnonzero(counts < max_cluster_size)
        docs = np.flatnonzero(np.isin(labels, overflow))
        cand_scores, local_cands = topk(
            x[docs],
            c[underfull],
            min(8, len(underfull)),
            metric=metric,
            batch_size=scaled_batch(batch_size, len(underfull), budget_bytes=HARD_ASSIGN_BLOCK_BYTES),
        )
        cands = underfull[local_cands]
        losses = _row_pair_scores(x, c, docs, labels[docs], metric=metric) - cand_scores[:, 0]
        needed = int(np.maximum(counts - max_cluster_size, 0).sum())
        # Visit docs by ascending loss: move each from a still-overflowing source to its first candidate with room.
        moved = capacity_moves(np.argsort(losses, kind="stable"), docs, cands, labels, counts, max_cluster_size, needed)
        if moved == 0:
            raise RuntimeError("hard assignment repair made no progress")

    empty = np.flatnonzero(counts == 0)
    if len(empty) and n_docs >= n_cells:
        init_order = np.argsort(labels, kind="stable").astype(np.int32)
        init_offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
        eligible = counts[labels] > 1
        step = max(1, batch_size)
        tiles = [empty[s : s + EMPTY_TILE] for s in range(0, len(empty), EMPTY_TILE)]
        # Each empty cell, in order, takes the best donor by (-score, position) still eligible when it is served:
        # the head of any best-first list ranked over a superset of the eligible donors. One corpus pass ranks every
        # tile from the initial eligibility; a tile whose list runs dry is re-ranked from the current eligibility.
        widths = [max(1, 2 * len(t) + EMPTY_EXTRA_DONORS) for t in tiles]
        lists = _donor_lists(x, c, tiles, eligible, widths, metric=metric, batch_size=step)
        for tile, ranked in zip(tiles, lists, strict=True):
            for idx_in_tile, target in enumerate(tile.tolist()):
                live = ranked[idx_in_tile][eligible[ranked[idx_in_tile]]]
                if not len(live):
                    ranked = _donor_lists(x, c, [tile], eligible, [2 * len(tile)], metric=metric, batch_size=step)[0]
                    live = ranked[idx_in_tile][eligible[ranked[idx_in_tile]]]
                donor = int(live[0])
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


def recompute_centroids(
    embeddings: np.ndarray, members: Sequence[np.ndarray], *, fallback_centroids: np.ndarray | None = None
) -> np.ndarray:
    """Recompute exact float32 centroids as the mean of each cell's assigned members.

    Invariant: ``centroids[k]`` equals ``embeddings[members[k]].mean(axis=0)`` for every
    non-empty cell ``k`` (falling back to ``fallback_centroids[k]`` only if ``members[k]`` is empty).
    """
    x = embeddings if isinstance(embeddings, np.ndarray) else np.asarray(embeddings)
    if x.ndim != 2:
        raise ValueError("embeddings must be a 2D array")
    centroids = np.empty((len(members), x.shape[1]), dtype=np.float32)
    for cell_id, cell in enumerate(members):
        if len(cell):
            centroids[cell_id] = np.asarray(x[cell], dtype=np.float32).mean(axis=0, dtype=np.float64).astype(np.float32)
        elif fallback_centroids is not None:
            centroids[cell_id] = fallback_centroids[cell_id]
        else:
            raise ValueError(f"cell {cell_id} is empty and no fallback_centroids provided")
    return centroids


def pad_cells(
    embeddings: np.ndarray, centroids: np.ndarray, members: Sequence[np.ndarray], max_cluster_size: int, *, metric: Metric = "ip", batch_size: int = BATCH_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Pad every cell to ``H_eff = min(max_cluster_size, N)`` with metric-nearest non-members.

    Invariant: returns ``(cells, n_members)`` where ``cells`` has shape ``(K, H_eff)`` int32,
    ``cells[k, :n_members[k]]`` equals ``members[k]``, ``cells[k, n_members[k]:]`` are the
    highest-scoring non-member documents for ``centroids[k]``, and every row of ``cells``
    contains ``H_eff`` distinct document positions.
    """
    x = embeddings if isinstance(embeddings, np.ndarray) else np.asarray(embeddings)
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    if x.ndim != 2 or c.ndim != 2 or x.shape[1] != c.shape[1]:
        raise ValueError("embeddings and centroids must be compatible 2D matrices")
    n_docs, n_cells = len(x), len(c)
    if max_cluster_size < 1 or len(members) != n_cells:
        raise ValueError("invalid max_cluster_size or member cell count")
    h_eff = min(max_cluster_size, n_docs)
    n_members = np.asarray([len(cell) for cell in members], dtype=np.int32)
    if len(n_members) and int(n_members.max()) > h_eff:
        raise ValueError("cell member count exceeds H_eff")

    cells = np.empty((n_cells, h_eff), dtype=np.int32)
    if np.all(n_members == h_eff):
        for k, cell in enumerate(members):
            cells[k] = np.asarray(cell, dtype=np.int32)
        return cells, n_members

    _, nearest = topk_corpus(c, x, h_eff, metric=metric, vector_batch_size=batch_size, resident_bytes=PAD_RESIDENT_BYTES)
    seen = np.zeros(n_docs, dtype=bool)
    for k, cell in enumerate(members):
        row = np.asarray(cell, dtype=np.int32)
        if row.size > 1 and not bool(np.all(row[1:] > row[:-1])) and len(np.unique(row)) != len(row):
            raise ValueError(f"cell {k} contains duplicate member positions")
        m = len(row)
        cells[k, :m] = row
        if m < h_eff:
            seen[row] = True
            cand = nearest[k]
            cells[k, m:] = cand[~seen[cand]][: h_eff - m]
            seen[row] = False
    return cells, n_members


def _verify_class_balance(colors: np.ndarray, n: int, num_colors: int) -> None:
    """Verify label bounds and ``<= 1`` class-size spread."""
    if len(colors) != n:
        raise RuntimeError("coloring length does not match graph size")
    if not n:
        return
    if int(colors.min()) < 0 or int(colors.max()) >= num_colors:
        raise RuntimeError("color labels out of range [0, num_colors)")
    sizes = np.bincount(colors, minlength=num_colors)
    if int(sizes.max()) - int(sizes.min()) > 1:
        raise RuntimeError("color class sizes differ by more than 1")


def _verify_equitable_coloring(adjacency: Sequence[Sequence[int]], colors: np.ndarray, num_colors: int) -> None:
    """Verify properness, label bounds, and ``<= 1`` class-size spread in O(V + E)."""
    n = len(adjacency)
    _verify_class_balance(colors, n, num_colors)
    if not n:
        return
    degs = np.fromiter((len(nb) for nb in adjacency), dtype=np.int32, count=n)
    total_edges = int(degs.sum())
    if total_edges:
        u = np.repeat(np.arange(n, dtype=np.int32), degs)
        v = np.fromiter(chain.from_iterable(adjacency), dtype=np.int32, count=total_edges)
        if bool(np.any(colors[u] == colors[v])):
            raise RuntimeError("coloring is not proper: adjacent nodes share a color")


CSR_CACHE_MAX_NNZ = 300_000_000
KNN_CACHE_MAX_ELEMS = 500_000_000
_CentroidsDigest = tuple[tuple[int, ...], str, bytes]
_KnnCacheKey = tuple[_CentroidsDigest, Metric, int, int]
_CsrCacheKey = tuple[_CentroidsDigest, Metric, int]
_CACHE_LOCK = threading.Lock()
_KNN_CACHE: tuple[_KnnCacheKey, int, np.ndarray, bool] | None = None
_CSR_CACHE: tuple[_CsrCacheKey, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None


def _centroids_digest(centroids: np.ndarray) -> _CentroidsDigest:
    """Return a strong content digest ``(shape, dtype, sha256)`` without copying contiguous ``centroids``."""
    c = centroids if isinstance(centroids, np.ndarray) and centroids.flags.c_contiguous else np.ascontiguousarray(centroids)
    return (c.shape, str(c.dtype), hashlib.sha256(memoryview(c)).digest())


def _resolve_knn_width(
    n_cells: int, num_colors: int, *, knn_mult: int = COLOR_KNN_MULT, max_knn: int = MAX_COLOR_KNN
) -> int:
    if n_cells <= 1:
        return 0
    return min(n_cells - 1, max(1, num_colors - 1, min(int(knn_mult) * num_colors, int(max_knn))))


def _clear_color_caches() -> None:
    """Drop single-cell k-NN and CSR memoization caches."""
    global _KNN_CACHE, _CSR_CACHE
    with _CACHE_LOCK:
        _KNN_CACHE = None
        _CSR_CACHE = None


def _write_fd_all(fd: int, arr: np.ndarray) -> None:
    view = memoryview(np.ascontiguousarray(arr)).cast("B")
    pos = 0
    total = len(view)
    step = 1 << 26  # 64 MiB
    while pos < total:
        end = min(pos + step, total)
        written = os.write(fd, view[pos:end])
        if written <= 0:
            raise OSError("short write while streaming centroid k-NN temporary file")
        pos += written


@torch.no_grad()
def _centroid_knn_with_ties(
    centroids: np.ndarray,
    width: int,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    scratch_dir: str | Path | None = None,
    mmap_min_elems: int = DEFAULT_CSR_MMAP_MIN_ELEMS,
) -> tuple[np.ndarray, bool]:
    """Return ``(idx, has_ties)`` for ``(K, min(width, K - 1))`` int32 nearest-centroid indices (self excluded)."""
    device = torch_device()
    c_t = to_tensor(centroids, device=device)
    n_cells = len(c_t)
    w = min(max(int(width), 0), max(0, n_cells - 1))
    if w == 0:
        return np.empty((n_cells, 0), dtype=np.int32), False
    half_norms = 0.5 * (c_t * c_t).sum(dim=1) if metric == "l2" else None
    has_ties = False
    if n_cells * w <= int(mmap_min_elems):
        out = np.empty((n_cells, w), dtype=np.int32)
        for start, end, scores in _score_blocks(c_t, c_t, half_norms, batch_size):
            rows = torch.arange(end - start, device=device)
            scores[rows, rows + start] = -torch.inf
            top = torch.topk(scores, w, dim=1, largest=True, sorted=True)
            if not has_ties and w > 1 and bool((top.values[:, 1:] == top.values[:, :-1]).any().item()):
                has_ties = True
            out[start:end] = top.indices.to(torch.int32).cpu().numpy()
        return out, has_ties

    target_dir = resolve_scratch_dir(scratch_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=target_dir) as out_f:
        fd = out_f.fileno()
        for start, end, scores in _score_blocks(c_t, c_t, half_norms, batch_size):
            rows = torch.arange(end - start, device=device)
            scores[rows, rows + start] = -torch.inf
            top = torch.topk(scores, w, dim=1, largest=True, sorted=True)
            if not has_ties and w > 1 and bool((top.values[:, 1:] == top.values[:, :-1]).any().item()):
                has_ties = True
            block = top.indices.to(torch.int32).cpu().numpy()
            _write_fd_all(fd, block)
            del top, block
        mm = np.memmap(out_f, dtype=np.int32, mode="r", shape=(n_cells, w))
    return mm, has_ties


def _centroid_knn(
    centroids: np.ndarray,
    width: int,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    scratch_dir: str | Path | None = None,
    mmap_min_elems: int = DEFAULT_CSR_MMAP_MIN_ELEMS,
) -> np.ndarray:
    """Return ``(K, min(width, K - 1))`` int32 nearest-centroid indices (self excluded)."""
    return _centroid_knn_with_ties(
        centroids, width, metric=metric, batch_size=batch_size, scratch_dir=scratch_dir, mmap_min_elems=mmap_min_elems
    )[0]


def _cached_centroid_knn(
    centroids: np.ndarray,
    w: int,
    *,
    metric: Metric,
    batch_size: int,
    knn_mult: int,
    max_knn: int,
    digest: _CentroidsDigest | None = None,
    scratch_dir: str | Path | None = None,
    mmap_min_elems: int = DEFAULT_CSR_MMAP_MIN_ELEMS,
) -> np.ndarray:
    """Memoize the last cell's ``(centroids_digest, metric, knn_mult, max_knn) -> (w_computed, idx)``."""
    global _KNN_CACHE, _CSR_CACHE
    n_cells = len(centroids)
    if w <= 0:
        return np.empty((n_cells, 0), dtype=np.int32)
    dig = _centroids_digest(centroids) if digest is None else digest
    key: _KnnCacheKey = (dig, metric, int(knn_mult), int(max_knn))
    allow_cache = n_cells * w <= int(mmap_min_elems)
    with _CACHE_LOCK:
        if _KNN_CACHE is not None:
            cached_key, w_computed, cached_idx, has_ties = _KNN_CACHE
            if cached_key == key and allow_cache:
                if w == w_computed:
                    return cached_idx
                if w < w_computed and not has_ties:
                    return np.ascontiguousarray(cached_idx[:, :w])
                _KNN_CACHE = None
            else:
                if cached_key[0] != dig:
                    _CSR_CACHE = None
                if cached_key != key or (cached_key == key and w > w_computed):
                    _KNN_CACHE = None

    idx_new, has_ties = _centroid_knn_with_ties(
        centroids, w, metric=metric, batch_size=batch_size, scratch_dir=scratch_dir, mmap_min_elems=mmap_min_elems
    )
    if not isinstance(idx_new, np.memmap) and idx_new.size <= KNN_CACHE_MAX_ELEMS:
        idx_new.flags.writeable = False
        with _CACHE_LOCK:
            if _KNN_CACHE is None or _KNN_CACHE[0] != key or w >= _KNN_CACHE[1]:
                _KNN_CACHE = (key, w, idx_new, has_ties)
    return idx_new


def _knn_ranks(
    centroids: np.ndarray,
    num_colors: int,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    knn_mult: int = COLOR_KNN_MULT,
    max_knn: int = MAX_COLOR_KNN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(idx, rev)`` for the ``min(K - 1, max(1, P - 1, min(knn_mult * P, max_knn)))``-NN lists."""
    w = _resolve_knn_width(len(centroids), num_colors, knn_mult=knn_mult, max_knn=max_knn)
    idx = _centroid_knn(centroids, w, metric=metric, batch_size=batch_size)
    return idx, reverse_ranks(idx)


def _degree_capped_graph(
    centroids: np.ndarray,
    num_colors: int,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    knn_mult: int = COLOR_KNN_MULT,
    max_knn: int = MAX_COLOR_KNN,
) -> list[list[int]]:
    """Build degree-capped conflict graph: Pass 1 mutual top-``(P - 1)``, Pass 2 one-way top-``(P - 1)`` then mutual top-``4P``."""
    n_cells, radius = len(centroids), min(num_colors - 1, len(centroids) - 1)
    idx, rev = _knn_ranks(
        centroids, num_colors, metric=metric, batch_size=batch_size, knn_mult=knn_mult, max_knn=max_knn
    )
    w = idx.shape[1]
    p1_mask = rev[:, :radius] < radius
    deg = p1_mask.sum(axis=1, dtype=np.int32)
    p1_u, p1_c = np.nonzero(p1_mask)
    adj = [nb.tolist() for nb in np.split(idx[p1_u, p1_c], np.cumsum(deg)[:-1])]
    keep = ((rev < w) & (np.arange(n_cells)[:, None] < idx)) | ((rev == w) & (np.arange(w)[None, :] < radius))
    keep[:, :radius] &= ~p1_mask
    keep[deg >= radius] = False
    rows, cols = np.nonzero(keep)
    v_arr = idx[rows, cols]
    valid = deg[v_arr] < radius
    rows, cols, v_arr = rows[valid], cols[valid], v_arr[valid]
    r_vu = rev[rows, cols].astype(np.int64)
    min_r, max_r = np.minimum(cols, r_vu), np.maximum(cols, r_vu)
    if (w + 1) * (w + 1) * n_cells <= (1 << 62) // max(1, n_cells):
        order = np.argsort(((min_r * (w + 1) + max_r) * n_cells + rows) * n_cells + v_arr)
    else:
        order = np.lexsort((v_arr, rows, max_r, min_r))
    for u, v in zip(rows[order].tolist(), v_arr[order].tolist(), strict=True):
        if len(adj[u]) < radius and len(adj[v]) < radius:
            adj[u].append(v)
            adj[v].append(u)
    return [sorted(nb) for nb in adj]


def _greedy_rebalance_colors(adjacency: Sequence[Sequence[int]], num_colors: int) -> np.ndarray:
    """Color a bounded-degree graph properly with balanced color classes via greedy + augmenting paths."""
    n, p = len(adjacency), int(num_colors)
    if n < 1:
        return np.empty(0, dtype=np.int32)
    nbrs = [np.asarray(a, dtype=np.intp) for a in adjacency]
    if p < 1 or max(map(len, nbrs)) >= p:
        raise ValueError("num_colors must be positive and exceed the graph's maximum degree")
    colors, sizes = np.full(n, -1, dtype=np.int32), np.zeros(p, dtype=np.int64)
    nbc = np.zeros((n, p), dtype=np.int16 if p < 32_768 else np.int32)
    for u in sorted(range(n), key=lambda v: -len(nbrs[v])):
        c = int(np.where(nbc[u] == 0, sizes, n + 1).argmin())
        colors[u], sizes[c] = c, sizes[c] + 1
        nbc[nbrs[u], c] += 1
    members = [np.flatnonzero(colors == c).tolist() for c in range(p)]

    def move(u: int, b: int) -> None:
        a = int(colors[u])
        colors[u], sizes[a], sizes[b] = b, sizes[a] - 1, sizes[b] + 1
        members[a].remove(u)
        insort(members[b], u)
        nbc[nbrs[u], a] -= 1
        nbc[nbrs[u], b] += 1

    def trace(parent: list[int], node: int) -> list[int]:
        path = [node]
        while parent[path[-1]] >= 0:
            path.append(parent[path[-1]])
        return path

    def shift(path: list[int]) -> None:
        for a, b in pairwise(path):
            move(members[a][int(np.flatnonzero(nbc[members[a], b] == 0)[0])], b)

    while int(sizes.max() - sizes.min()) > 1:
        lo = int(sizes.argmin())
        reach, parent, seen, donor = [lo], [-1] * p, {lo}, -1
        for cur in reach:
            for nxt in np.flatnonzero(np.bincount(colors[nbc[:, cur] == 0], minlength=p)).tolist():
                if nxt not in seen:
                    seen.add(nxt)
                    parent[nxt] = cur
                    reach.append(nxt)
                    if sizes[nxt] >= sizes[lo] + 2:
                        donor = nxt
                        break
            if donor >= 0:
                break
        if donor >= 0:
            shift(trace(parent, donor))
            continue
        swapped = False
        for v in np.flatnonzero((sizes >= sizes[lo] + 2)[colors]).tolist():
            for a in (a for a in reach if nbc[v, a] == 1):
                u = int(nbrs[v][colors[nbrs[v]] == a][0])
                for c in (c for c in reach if c != a and nbc[u, c] == 0):
                    path = trace(parent, c)
                    if a not in path:
                        move(u, c)
                        shift(path)
                        move(v, a)
                        swapped = True
                        break
                if swapped:
                    break
            if swapped:
                break
        if not swapped:
            raise RuntimeError("equitable rebalancing blocked")
    _verify_equitable_coloring(adjacency, colors, p)
    return colors


def equitable_colors(
    centroids: np.ndarray,
    num_colors: int,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    knn_mult: int = COLOR_KNN_MULT,
    max_knn: int = MAX_COLOR_KNN,
) -> np.ndarray:
    """Equitably color the degree-capped ``(P - 1)`` nearest-centroid conflict graph.

    Invariant: returns a ``(K,)`` int32 array of colors in ``[0, min(num_colors, K))``
    whose class sizes differ by at most 1 and where no adjacent centroids share a color.
    """
    count = len(centroids)
    if count < 1 or num_colors < 1:
        raise ValueError("centroids and num_colors must be positive")
    n_colors = min(int(num_colors), count)
    if n_colors == 1:
        return np.zeros(count, dtype=np.int32)
    graph = _degree_capped_graph(
        centroids, n_colors, metric=metric, batch_size=batch_size, knn_mult=knn_mult, max_knn=max_knn
    )
    return _greedy_rebalance_colors(graph, n_colors)


def _rank_weight_rows(
    centroids: np.ndarray,
    num_colors: int,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    knn_mult: int = COLOR_KNN_MULT,
    max_knn: int = MAX_COLOR_KNN,
    scratch_dir: str | Path | None = None,
    mmap_min_elems: int = DEFAULT_CSR_MMAP_MIN_ELEMS,
    max_tile_bytes: int = DEFAULT_REVERSE_RANK_TILE_BYTES,
    max_chunk_nnz: int = DEFAULT_CSR_CHUNK_MAX_NNZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric reciprocal-rank CSR ``(indptr, indices, data)`` over ``W``-NN centroid lists via OpenMP C++.

    Invariant: int64 ``indptr``, ascending per-row int32 ``indices``, and float32 ``data`` where mutual
    edges store ``1 / (r_uv * r_vu)`` and unilateral edges store ``(1 / (r_uv * (W + 1))) * 0.5`` in both rows.
    """
    global _CSR_CACHE
    n_cells = len(centroids)
    w = _resolve_knn_width(n_cells, num_colors, knn_mult=knn_mult, max_knn=max_knn)
    if w == 0:
        return np.zeros(n_cells + 1, dtype=np.int64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    digest = _centroids_digest(centroids)
    csr_key: _CsrCacheKey = (digest, metric, w)
    allow_cache = n_cells * w <= int(mmap_min_elems)
    with _CACHE_LOCK:
        if _CSR_CACHE is not None:
            if allow_cache and _CSR_CACHE[0] == csr_key:
                return _CSR_CACHE[1]
            _CSR_CACHE = None

    idx = _cached_centroid_knn(
        centroids,
        w,
        metric=metric,
        batch_size=batch_size,
        knn_mult=knn_mult,
        max_knn=max_knn,
        digest=digest,
        scratch_dir=scratch_dir,
        mmap_min_elems=mmap_min_elems,
    )
    indptr, indices, data = build_rank_weight_csr(
        idx,
        scratch_dir=scratch_dir,
        mmap_min_elems=mmap_min_elems,
        max_tile_bytes=max_tile_bytes,
        max_chunk_nnz=max_chunk_nnz,
    )
    del idx

    if (
        not isinstance(indices, np.memmap)
        and not isinstance(data, np.memmap)
        and int(indptr[-1]) <= CSR_CACHE_MAX_NNZ
    ):
        indptr.flags.writeable = False
        indices.flags.writeable = False
        data.flags.writeable = False
        with _CACHE_LOCK:
            _CSR_CACHE = (csr_key, (indptr, indices, data))
    return indptr, indices, data


def localsearch_colors(
    centroids: np.ndarray,
    num_colors: int,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
    knn_mult: int = COLOR_KNN_MULT,
    max_knn: int = MAX_COLOR_KNN,
    scratch_dir: str | Path | None = None,
    mmap_min_elems: int = DEFAULT_CSR_MMAP_MIN_ELEMS,
    max_tile_bytes: int = DEFAULT_REVERSE_RANK_TILE_BYTES,
    max_chunk_nnz: int = DEFAULT_CSR_CHUNK_MAX_NNZ,
) -> np.ndarray:
    """Partition centroids into balanced color classes via reciprocal-rank pairwise swap local search.

    Invariant: returns a deterministic ``(K,)`` int32 array of colors in ``[0, min(num_colors, K))``
    whose class sizes differ by at most 1, minimizing same-color reciprocal-rank weight.
    """
    n_cells = len(centroids)
    if n_cells < 1 or num_colors < 1:
        raise ValueError("centroids and num_colors must be positive")
    n_colors = min(int(num_colors), n_cells)
    if n_colors == 1:
        return np.zeros(n_cells, dtype=np.int32)
    indptr, indices, data = _rank_weight_rows(
        centroids,
        n_colors,
        metric=metric,
        batch_size=batch_size,
        knn_mult=knn_mult,
        max_knn=max_knn,
        scratch_dir=scratch_dir,
        mmap_min_elems=mmap_min_elems,
        max_tile_bytes=max_tile_bytes,
        max_chunk_nnz=max_chunk_nnz,
    )
    try:
        init_colors = (np.random.default_rng(seed).permutation(n_cells) % n_colors).astype(np.int32)
        rng = np.random.default_rng(seed)
        perms = np.empty((6, n_cells), dtype=np.int64)
        for pass_idx in range(6):
            perms[pass_idx] = rng.permutation(n_cells)
        result = localsearch_swap(indptr, indices, data, init_colors, perms, n_colors)
    finally:
        del indptr, indices, data
    _verify_class_balance(result, n_cells, n_colors)
    return result


def color_centroids(
    centroids: np.ndarray,
    coloring: Coloring,
    num_colors: int | None,
    *,
    metric: Metric = "ip",
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
    knn_mult: int = COLOR_KNN_MULT,
    max_knn: int = MAX_COLOR_KNN,
    scratch_dir: str | Path | None = None,
) -> np.ndarray | None:
    """Return ``None`` when ``coloring == 'off'`` or balanced centroid colors when enabled.

    Invariant: returns ``None`` for ``'off'`` and a balanced ``(K,)`` int32 color array for
    ``'equitable'`` or ``'localsearch'``.
    """
    if coloring == "off":
        return None
    if coloring not in ("equitable", "localsearch"):
        raise ValueError(f"unsupported coloring policy: {coloring!r}")
    if num_colors is None or num_colors < 1:
        raise ValueError("num_colors must be >= 1 when coloring is enabled")
    if coloring == "equitable":
        return equitable_colors(
            centroids, num_colors, metric=metric, batch_size=batch_size, knn_mult=knn_mult, max_knn=max_knn
        )
    return localsearch_colors(
        centroids,
        num_colors,
        metric=metric,
        batch_size=batch_size,
        seed=seed,
        knn_mult=knn_mult,
        max_knn=max_knn,
        scratch_dir=scratch_dir,
    )


def build_clusters(
    embeddings: np.ndarray,
    config: IndexConfig,
    *,
    batch_size: int = BATCH_SIZE,
    base_layout: ClusterLayout | None = None,
    initial_centroids: np.ndarray | None = None,
    scratch_dir: str | Path | None = None,
) -> ClusterLayout:
    """Run K-means, hard capacity assignment, centroid recomputation, nearest padding, and coloring.

    Invariant: fails with ``ValueError`` if ``min(config.n_clusters, N) * config.max_cluster_size < N``;
    otherwise returns a ``ClusterLayout`` with dense ``(K, min(H, N))`` int32 ``cells``.
    """
    if base_layout is not None:
        colors = color_centroids(
            base_layout.centroids,
            config.coloring,
            config.resolved_num_colors,
            metric=config.metric,
            batch_size=batch_size,
            seed=config.seed,
            scratch_dir=scratch_dir,
        )
        return ClusterLayout(
            cells=base_layout.cells,
            n_members=base_layout.n_members,
            centroids=base_layout.centroids,
            colors=colors,
        )
    values = (
        embeddings
        if isinstance(embeddings, np.ndarray) and embeddings.dtype == np.float32 and embeddings.flags.c_contiguous
        else np.ascontiguousarray(embeddings, dtype=np.float32)
    )
    step = max(1, batch_size)
    if (
        values.ndim != 2
        or not len(values)
        or not all(bool(np.isfinite(values[s : s + step]).all()) for s in range(0, len(values), step))
    ):
        raise ValueError("embeddings must be a non-empty finite 2D float32 array")
    n_docs, n_cells = len(values), min(config.n_clusters, len(values))
    _check_capacity(n_cells, config.max_cluster_size, n_docs)  # fail before K-means, not inside hard_assign
    if initial_centroids is None:
        _, initial_centroids = kmeans_fit(values, n_cells, batch_size=batch_size, seed=config.seed)
    members = hard_assign(values, initial_centroids, config.max_cluster_size, metric=config.metric, batch_size=batch_size)
    centroids = recompute_centroids(values, members, fallback_centroids=initial_centroids)
    cells, n_members = pad_cells(values, centroids, members, config.max_cluster_size, metric=config.metric, batch_size=batch_size)
    colors = color_centroids(
        centroids,
        config.coloring,
        config.resolved_num_colors,
        metric=config.metric,
        batch_size=batch_size,
        seed=config.seed,
        scratch_dir=scratch_dir,
    )
    return ClusterLayout(cells=cells, n_members=n_members, centroids=centroids, colors=colors)
