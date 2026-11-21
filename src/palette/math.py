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

"""Torch-backed numerical primitives with a strictly numpy-in, numpy-out boundary."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch

from palette.config import Metric

BATCH_SIZE = 65_536
QUERY_BATCH_SIZE = 512
CORPUS_QUERY_BATCH_SIZE = 8_192
SCORE_BLOCK_BYTES = 8 << 30
CORPUS_SCORE_BLOCK_BYTES = 2 << 30
HARD_ASSIGN_BLOCK_BYTES = 1 << 30


def scaled_batch(batch_size: int, width: int, *, budget_bytes: int = SCORE_BLOCK_BYTES) -> int:
    """Cap ``batch_size`` so a float32 ``(batch, width)`` score block fits in ``budget_bytes``."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    max_rows = max(1, budget_bytes // (4 * max(1, width)))
    return max(1, min(batch_size, max_rows))


def torch_array(values: np.ndarray, *, dtype: np.dtype | type = np.float32) -> np.ndarray:
    """Return a writable contiguous numpy array suitable for ``torch.from_numpy``.

    Invariant: returned array is C-contiguous, writeable, and has the requested ``dtype``.
    """
    array = np.ascontiguousarray(values, dtype=dtype)
    return array if array.flags.writeable else array.copy()


def torch_device() -> torch.device:
    """Return CUDA device when available and CPU otherwise.

    Invariant: returns ``torch.device('cuda')`` iff ``torch.cuda.is_available()``, else ``'cpu'``.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(
    values: np.ndarray, *, device: torch.device | None = None, dtype: np.dtype | type = np.float32
) -> torch.Tensor:
    """Convert ``values`` (or a numpy slice) to a contiguous ``device`` tensor."""
    target = torch_device() if device is None else device
    return torch.from_numpy(torch_array(values, dtype=dtype)).to(target)


def _score_blocks(
    queries: np.ndarray | torch.Tensor,
    vectors_t: torch.Tensor,
    half_norms: torch.Tensor | None,
    batch_size: int,
    *,
    budget_bytes: int = SCORE_BLOCK_BYTES,
) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Yield ``(start, stop, scores)`` for byte-budgeted blocks of ``queries`` against ``vectors_t``."""
    step = scaled_batch(batch_size, len(vectors_t), budget_bytes=budget_bytes)
    device = vectors_t.device
    for start in range(0, len(queries), step):
        stop = min(start + step, len(queries))
        block = queries[start:stop] if isinstance(queries, torch.Tensor) else to_tensor(queries[start:stop], device=device)
        scores = block @ vectors_t.T
        if half_norms is not None:
            scores.sub_(half_norms)
        yield start, stop, scores


def _prepare_pair_inputs(
    queries: np.ndarray, vectors: np.ndarray, metric: Metric
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor | None]:
    q = np.asarray(queries)
    x = np.asarray(vectors)
    if q.ndim != 2 or x.ndim != 2 or q.shape[1] != x.shape[1]:
        raise ValueError("queries and vectors must be compatible 2D matrices")
    if metric not in ("ip", "l2"):
        raise ValueError("metric must be 'ip' or 'l2'")
    vectors_t = to_tensor(x)
    half_norms = 0.5 * torch.cat([(b * b).sum(dim=1) for b in vectors_t.split(BATCH_SIZE)]) if metric == "l2" else None
    return q, vectors_t, half_norms


def metric_scores(
    queries: np.ndarray,
    vectors: np.ndarray,
    *,
    metric: Metric,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Return descending IP or squared-L2-equivalent float32 scores for every pair.

    Invariant: ``output[i, j]`` equals ``queries[i] @ vectors[j]`` for ``metric='ip'``
    and ``queries[i] @ vectors[j] - 0.5 * ||vectors[j]||^2`` for ``metric='l2'``.
    """
    q, vectors_t, half_norms = _prepare_pair_inputs(queries, vectors, metric)
    output = np.empty((len(q), len(vectors_t)), dtype=np.float32)
    with torch.inference_mode():
        for start, stop, scores in _score_blocks(q, vectors_t, half_norms, batch_size):
            output[start:stop] = scores.cpu().numpy()
    return output


def topk(
    queries: np.ndarray,
    vectors: np.ndarray,
    k: int,
    *,
    metric: Metric,
    batch_size: int = BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return descending top-``k`` metric scores and int64 vector positions.

    Invariant: returns ``(scores, positions)`` of shape ``(len(queries), min(k, len(vectors)))``
    ordered by descending metric score per query row.
    """
    if k < 1:
        raise ValueError("k must be positive")
    q, vectors_t, half_norms = _prepare_pair_inputs(queries, vectors, metric)
    width = min(k, len(vectors_t))
    output_scores = np.empty((len(q), width), dtype=np.float32)
    output_positions = np.empty((len(q), width), dtype=np.int64)
    with torch.inference_mode():
        for start, stop, scores in _score_blocks(q, vectors_t, half_norms, batch_size):
            selected, order = torch.topk(scores, width, dim=1)
            output_scores[start:stop] = selected.cpu().numpy()
            output_positions[start:stop] = order.cpu().numpy()
    return output_scores, output_positions


def _pack_score_pos(scores: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Pack non-NaN float32 ``scores`` and int64 ``pos`` (``0 <= pos < 2**32``) into a monotonic int64 key."""
    bits = (scores + 0.0).view(torch.int32)
    ord_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    inv_pos = (0xFFFFFFFF - pos) & 0xFFFFFFFF
    return (ord_i32.to(torch.int64) << 32) | inv_pos


def _merge_topk_block(
    best_scores: torch.Tensor | None,
    best_pos: torch.Tensor | None,
    scores: torch.Tensor,
    v_start: int,
    width: int,
    *,
    max_block_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-``min(width, b_len, max_block_k)`` columns of ``scores`` and merge into ``(best_scores, best_pos)``."""
    n_rows, b_len = scores.shape
    device = scores.device
    blk_k = min(width, b_len) if max_block_k is None else min(width, b_len, max_block_k)
    if blk_k == b_len:
        blk_scores = scores
        blk_local = torch.arange(b_len, device=device, dtype=torch.int64).expand(n_rows, b_len)
    else:
        blk_scores, blk_local = torch.topk(scores, blk_k, dim=1, largest=True, sorted=False)
        tau = blk_scores.min(dim=1, keepdim=True).values
        tied = torch.nonzero(torch.count_nonzero(scores >= tau, dim=1) > blk_k, as_tuple=False).flatten()
        if len(tied):
            col_pos = torch.arange(b_len, device=device, dtype=torch.int64).unsqueeze(0)
            for t_start in range(0, len(tied), 256):
                rows_sub = tied[t_start : t_start + 256]
                sub_scores = scores[rows_sub]
                _, sub_local = torch.topk(
                    _pack_score_pos(sub_scores, col_pos), blk_k, dim=1, largest=True, sorted=False
                )
                blk_local[rows_sub] = sub_local
                blk_scores[rows_sub] = sub_scores.gather(1, sub_local)

    blk_pos = blk_local + v_start
    if best_scores is None or best_pos is None:
        return blk_scores, blk_pos
    cat_scores = torch.cat((best_scores, blk_scores), dim=1)
    cat_pos = torch.cat((best_pos, blk_pos), dim=1)
    new_k = min(width, cat_scores.shape[1])
    if new_k == cat_scores.shape[1]:
        return cat_scores, cat_pos
    _, pick = torch.topk(_pack_score_pos(cat_scores, cat_pos), new_k, dim=1, largest=True, sorted=False)
    return cat_scores.gather(1, pick), cat_pos.gather(1, pick)


def stream_topk_tiles(
    tiles: Sequence[np.ndarray],
    vectors: np.ndarray,
    widths: Sequence[int],
    *,
    metric: Metric,
    vector_batch_size: int = BATCH_SIZE,
    eligible: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stream ``vectors`` once and return each query tile's top-``widths[t]`` ``(scores, positions)``.

    Invariant: per tile, rows are ordered strictly by ``(-score, position)`` and hold the exact top of the
    (``eligible``, when given) vectors. Every tile runs its own ``tile @ block.T`` product over the same contiguous
    ``vector_batch_size`` blocks and merges in block order, so a tile's result does not depend on which other tiles
    share the pass. With ``eligible``, blocks without eligible rows are skipped and the rest are masked to ``-inf``.
    """
    x = vectors
    n_vectors = len(x)
    if n_vectors > 0xFFFFFFFF:
        raise ValueError("stream_topk_tiles supports at most 2**32 - 1 corpus vectors")
    device = torch_device()
    out: list[tuple[np.ndarray, np.ndarray]] = []
    with torch.inference_mode():
        q_tiles = [to_tensor(t, device=device) for t in tiles]
        best: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None)] * len(tiles)
        for v_start in range(0, n_vectors, vector_batch_size):
            v_stop = min(v_start + vector_batch_size, n_vectors)
            n_elig = None
            if eligible is not None:
                n_elig = int(np.count_nonzero(eligible[v_start:v_stop]))
                if n_elig == 0:
                    continue
            v_t = to_tensor(x[v_start:v_stop], device=device)
            half = 0.5 * (v_t * v_t).sum(dim=1) if metric == "l2" else None
            mask = None if eligible is None else ~torch.from_numpy(eligible[v_start:v_stop]).to(device=device)
            for i, q_t in enumerate(q_tiles):
                scores = q_t @ v_t.T
                if half is not None:
                    scores.sub_(half)
                if mask is not None:
                    scores.masked_fill_(mask, -torch.inf)
                best[i] = _merge_topk_block(best[i][0], best[i][1], scores, v_start, widths[i], max_block_k=n_elig)
                del scores
            del v_t, half, mask
        for best_scores, best_pos in best:
            if best_scores is None or best_pos is None:
                raise ValueError("no eligible vectors to rank")
            _, order = torch.sort(_pack_score_pos(best_scores, best_pos), dim=1, descending=True)
            out.append((best_scores.gather(1, order).cpu().numpy(), best_pos.gather(1, order).cpu().numpy()))
    return out


def topk_corpus(
    queries: np.ndarray,
    vectors: np.ndarray,
    k: int,
    *,
    metric: Metric,
    query_batch_size: int = CORPUS_QUERY_BATCH_SIZE,
    vector_batch_size: int = BATCH_SIZE,
    resident_bytes: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream ``vectors`` in contiguous blocks to return descending top-``k`` metric scores and int64 positions.

    Invariant: returns ``(scores, positions)`` of shape ``(len(queries), min(k, len(vectors)))``
    ordered strictly by ``(-score, position)`` per query row without copying read-only ``vectors``.
    Queries run in tiles of ``scaled_batch(query_batch_size, ...)`` rows; ``resident_bytes`` (default: one tile per
    pass) keeps as many tiles' top-``k`` state on the device as fit, so ``vectors`` is streamed once per group of
    tiles instead of once per tile. The output does not depend on ``resident_bytes``.
    """
    if k < 1:
        raise ValueError("k must be positive")
    if query_batch_size < 1 or vector_batch_size < 1:
        raise ValueError("batch_size must be positive")
    q = queries if isinstance(queries, np.ndarray) else np.asarray(queries)
    x = vectors if isinstance(vectors, np.ndarray) else np.asarray(vectors)
    if q.ndim != 2 or x.ndim != 2 or q.shape[1] != x.shape[1]:
        raise ValueError("queries and vectors must be compatible 2D matrices")
    if metric not in ("ip", "l2"):
        raise ValueError("metric must be 'ip' or 'l2'")

    n_queries, n_vectors = len(q), len(x)
    width = min(k, n_vectors)
    output_scores = np.empty((n_queries, width), dtype=np.float32)
    output_positions = np.empty((n_queries, width), dtype=np.int64)
    if n_queries == 0 or width == 0:
        return output_scores, output_positions
    if n_vectors > 0xFFFFFFFF:
        raise ValueError("topk_corpus supports at most 2**32 - 1 corpus vectors")

    q_step = scaled_batch(
        query_batch_size,
        max(min(vector_batch_size, n_vectors), 2 * width),
        budget_bytes=CORPUS_SCORE_BLOCK_BYTES,
    )
    starts = list(range(0, n_queries, q_step))
    # Resident state per tile: fp32 queries plus the (fp32 score, int64 position) top-``width``, doubled while merging.
    per_tile = q_step * (q.shape[1] * 4 + 2 * width * 12)
    group = 1 if resident_bytes is None else max(1, int(resident_bytes) // per_tile)
    for g in range(0, len(starts), group):
        spans = [(s, min(s + q_step, n_queries)) for s in starts[g : g + group]]
        results = stream_topk_tiles(
            [q[a:b] for a, b in spans], x, [width] * len(spans), metric=metric, vector_batch_size=vector_batch_size
        )
        for (a, b), (scores, positions) in zip(spans, results, strict=True):
            output_scores[a:b], output_positions[a:b] = scores, positions
    return output_scores, output_positions


def _repair_empty_labels(
    labels: torch.Tensor,
    errors: torch.Tensor,
    n_clusters: int,
) -> torch.Tensor:
    """Move the highest-error eligible row into each empty cluster."""
    counts = torch.bincount(labels, minlength=n_clusters)
    empty = torch.nonzero(counts == 0, as_tuple=False).flatten()
    if not len(empty):
        return counts

    farthest = torch.argsort(errors, descending=True)
    cursor = 0
    for target in empty.tolist():
        while counts[labels[farthest[cursor]]] <= 1:
            cursor += 1
        position = farthest[cursor]
        source = int(labels[position].item())
        labels[position] = target
        counts[source] -= 1
        counts[target] = 1
        cursor += 1
    return counts


def kmeans_fit(
    vectors: np.ndarray,
    n_clusters: int,
    *,
    n_init: int = 3,
    max_iter: int = 25,
    tol: float = 1e-6,
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit seeded L2 Lloyd K-means and return ``(labels, centroids)``.

    Invariant: every returned cluster in ``0 .. min(n_clusters, len(vectors)) - 1``
    is non-empty, ``labels`` has shape ``(N,)`` int32, and ``centroids`` has shape
    ``(K, D)`` float32 matching the mean of its assigned vectors.
    """
    x = np.asarray(vectors)
    if x.ndim != 2 or not len(x):
        raise ValueError("cannot fit k-means on an empty matrix")
    if n_clusters < 1:
        raise ValueError("n_clusters must be positive")
    if n_init < 1 or max_iter < 1 or batch_size < 1:
        raise ValueError("n_init, max_iter, and batch_size must be positive")
    if tol < 0:
        raise ValueError("tol must be nonnegative")
    n_clusters = min(n_clusters, len(x))
    if n_clusters == len(x):
        return np.arange(len(x), dtype=np.int32), np.array(x, dtype=np.float32, copy=True)
    device = torch_device()
    x_t = to_tensor(x, device=device)
    best_objective = np.inf
    best_labels: np.ndarray | None = None
    best_centroids: np.ndarray | None = None

    with torch.inference_mode():
        squared_norms = torch.cat([(b * b).sum(dim=1) for b in x_t.split(batch_size)])
        errors = torch.empty(len(x), dtype=torch.float32, device=device)

        for run in range(n_init):
            generator = torch.Generator(device=device).manual_seed(seed + run)
            initial = torch.randperm(len(x), generator=generator, device=device)[:n_clusters]
            centroids = x_t[initial].clone()
            previous_labels: torch.Tensor | None = None

            for _ in range(max_iter):
                half_norms = 0.5 * (centroids * centroids).sum(dim=1)
                labels = torch.empty(len(x), dtype=torch.long, device=device)
                for start, stop, scores_block in _score_blocks(x_t, centroids, half_norms, batch_size):
                    scores, labels[start:stop] = scores_block.max(dim=1)
                    errors[start:stop] = (squared_norms[start:stop] - 2 * scores).clamp_min_(0)

                counts = _repair_empty_labels(labels, errors, n_clusters)
                sums = torch.zeros((n_clusters, x.shape[1]), dtype=torch.float32, device=device)
                sums.index_add_(0, labels, x_t)
                updated = sums / counts.unsqueeze(1)

                stable = previous_labels is not None and bool(torch.equal(labels, previous_labels))
                shift = (updated - centroids).square().sum()
                scale = centroids.square().sum().clamp_min(torch.finfo(torch.float32).eps)
                centroids = updated
                previous_labels = labels
                if stable or float(shift / scale) <= tol:
                    break

            objective = torch.zeros((), dtype=torch.float64, device=device)
            for start in range(0, len(x), batch_size):
                stop = min(start + batch_size, len(x))
                residuals = x_t[start:stop] - centroids[labels[start:stop]]
                objective += residuals.square().sum(dim=1).double().sum()
            objective_value = float(objective)
            if objective_value < best_objective:
                best_objective = objective_value
                best_labels = labels.cpu().numpy().astype(np.int32)
                best_centroids = centroids.cpu().numpy().astype(np.float32)

    assert best_labels is not None and best_centroids is not None
    return best_labels, best_centroids


def _fix_component_signs(components: np.ndarray) -> np.ndarray:
    dominant = np.argmax(np.abs(components), axis=0)
    signs = np.sign(components[dominant, np.arange(components.shape[1])])
    signs[signs == 0] = 1
    return components * signs


def fit_pca(
    matrix: np.ndarray,
    n_components: int,
    *,
    batch_size: int = BATCH_SIZE,
    return_eigenvalues: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Fit sign-deterministic PCA from a streamed float64 mean and covariance.

    Invariant: returns ``(d, n_components)`` float32 orthonormal columns ordered by
    descending covariance eigenvalue, plus float64 ``eigenvalues`` when requested.
    """
    x = np.asarray(matrix)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("PCA requires at least two rows")
    if not 1 <= n_components <= min(len(x) - 1, x.shape[1]):
        raise ValueError("invalid PCA component count")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    device = torch_device()
    with torch.inference_mode():
        mean = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            block = to_tensor(x[start:stop], device=device, dtype=np.float64)
            mean += block.sum(dim=0)
        mean /= len(x)

        covariance = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64, device=device)
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            block = to_tensor(x[start:stop], device=device, dtype=np.float64)
            block -= mean
            covariance += block.T @ block
        covariance /= len(x) - 1
        covariance = 0.5 * (covariance + covariance.T)
        values, vectors = torch.linalg.eigh(covariance)
        components = vectors[:, -n_components:].flip(1).cpu().numpy()
        eigenvalues = values[-n_components:].flip(0).clamp_min(0).cpu().numpy()
    components = _fix_component_signs(components).astype(np.float32)
    return (components, eigenvalues) if return_eigenvalues else components
