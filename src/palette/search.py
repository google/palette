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

"""Palette ADC search pipeline: LUT -> centroid routing -> cell scoring -> dedup -> top-k."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from palette.embedder import embed_query
from palette.grouping import first_max_per_group, group_by_color
from palette.math import QUERY_BATCH_SIZE, torch_array, torch_device
from palette.metrics.retrieval import positions_to_run
from palette.representations.pq import _validate_codes_for_shape, pq_adc_scores, pq_lut
from palette.storage import Index, load, load_doc_ids, load_query_sidecars, write_json

ROUTE_BLOCK_ELEMENTS = 1 << 18  # (query, cell) scores per per-color argmax block in route_scores (cache-sized)
_ROUTE_SCORES_MAX_BYTES = 512 << 20  # max (sub_batch, K) float32 centroid-score bytes on device
_ROUTE_GROUPS_MAX_BYTES = 256 << 20  # max (sub_batch, P, max_c) float32 per-color score bytes on device


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Single-query search result with deduplicated corpus positions and fp32 scores.

    Invariant: ``positions`` and ``scores`` have equal length ``<= top_k``,
    ``positions`` are unique corpus indices in ``[0, N)`` ordered by
    ``(-scores, positions)``, and ``cells`` are the ``P`` probed cell indices.
    """

    positions: np.ndarray
    scores: np.ndarray
    cells: np.ndarray

    def to_run(self, doc_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Format this result as ranked run dicts ``{'doc_id', 'position', 'score', 'rank'}``.

        Invariant: ``rank`` is 1-based and ``doc_id`` is ``str(doc_ids[pos])`` (or ``str(pos)``).
        """
        return positions_to_run(self.positions, self.scores, doc_ids)


def compute_lut(index: Index, queries: np.ndarray) -> np.ndarray:
    """Build float32 ADC lookup table(s) for 1D or 2D ``queries``.

    Invariant: upconverts ``index.codebooks`` and ``index.projection`` to float32
    and returns float32 LUT of shape ``(M, K_sub)`` or ``(Q, M, K_sub)``.
    """
    return pq_lut(
        queries,
        index.codebooks,
        metric=index.config.metric,
        projection=index.projection,
    )


def route_scores(
    scores: np.ndarray, n_probe: int, colors: np.ndarray | None = None
) -> np.ndarray:
    """Select ``n_probe`` cell IDs from 1D ``(K,)`` or 2D ``(Q, K)`` routing ``scores``.

    Invariant: returns ``(P,)`` or ``(Q, P)`` ``int32`` cell indices ordered by
    ``(-score, cell_id)``—top ``min(n_probe, K)`` globally when ``colors is None``, or
    one winner per color class when ``colors`` is provided (raises ValueError on NaN scores).
    """
    if n_probe < 1:
        raise ValueError("n_probe must be >= 1")
    arr = np.asarray(scores, dtype=np.float32)
    single = arr.ndim == 1
    mat = arr[None, :] if single else arr
    if mat.ndim != 2 or len(mat) < 1 or mat.shape[1] < 1:
        raise ValueError("scores must be a non-empty 1D or 2D array")
    if colors is None:
        if np.isnan(mat).any():
            raise ValueError("NaN routing score")
        width = min(int(n_probe), mat.shape[1])
        routed = np.argsort(-mat, axis=1, kind="stable")[:, :width].astype(
            np.int32, copy=False
        )
        return routed[0] if single else routed

    labels, dense = np.unique(np.asarray(colors), return_inverse=True)  # color labels need not be 0 .. P-1
    order, offsets, _ = group_by_color(dense.ravel(), len(labels))
    step = max(1, ROUTE_BLOCK_ELEMENTS // mat.shape[1])
    win_cids = np.concatenate(
        [first_max_per_group(mat[a : a + step], order, offsets) for a in range(0, len(mat), step)]
    ).astype(np.int32)
    win_scores = np.take_along_axis(mat, win_cids, axis=1)
    rank = np.lexsort((win_cids, -win_scores), axis=1)[:, : int(n_probe)]
    routed = np.take_along_axis(win_cids, rank, axis=1).astype(np.int32, copy=False)
    return routed[0] if single else routed


def _resolve_n_probe(index: Index, n_probe: int | None) -> int:
    if index.colors is not None:
        probe = index.p_eff
        if n_probe is not None and int(n_probe) != probe:
            raise ValueError(
                f"colored indexes probe one winner per color; n_probe must be {probe}"
            )
    else:
        probe = index.config.n_probe if n_probe is None else int(n_probe)
    if probe < 1:
        raise ValueError("n_probe must be >= 1")
    return probe


def _build_color_group_tensors(
    colors: np.ndarray, device: torch.device
) -> tuple[int, torch.Tensor | None, torch.Tensor | None]:
    """Build sorted ``(P, max_c)`` int64 cell-ID and bool pad-mask tensors for balanced color groups."""
    labels, dense = np.unique(np.asarray(colors), return_inverse=True)
    p = len(labels)
    order, offsets, _ = group_by_color(dense.ravel(), p)
    max_c = int(np.diff(offsets).max())
    if p * max_c > max(4 * len(order), 1 << 20):
        return p, None, None
    group_cids = np.zeros((p, max_c), dtype=np.int64)
    pad_mask = np.ones((p, max_c), dtype=bool)
    sorted_colors = dense.ravel()[order]
    col_pos = np.arange(len(order), dtype=np.int64) - offsets[sorted_colors]
    group_cids[sorted_colors, col_pos] = order
    pad_mask[sorted_colors, col_pos] = False
    return (
        p,
        torch.from_numpy(group_cids).to(device),
        torch.from_numpy(pad_mask).to(device),
    )


def _stage_codes(codes: np.ndarray, device: torch.device) -> torch.Tensor:
    dtype = np.uint8 if codes.dtype == np.uint8 else np.int32
    return torch.from_numpy(torch_array(codes, dtype=dtype)).to(device)


@dataclass(frozen=True, slots=True)
class PreparedSearch:
    """Pre-staged device tensors for repeated batched ``search`` over a fixed cell geometry and PQ table.

    Invariant: ``cells_t`` is ``(K, H_eff)`` int64, ``codes_t`` is ``(N, M)`` uint8/int32, and
    ``centroid_codes_t`` is ``(K, M)`` uint8/int32 on ``device``; ``group_cids_t`` ``(P, max_c)`` int64
    and ``pad_mask_t`` ``(P, max_c)`` bool hold ascending per-color cell IDs when colored.
    """

    device: torch.device
    n_cells: int
    h_eff: int
    n_docs: int
    m_subvectors: int
    n_codewords: int
    cells_t: torch.Tensor
    codes_t: torch.Tensor
    centroid_codes_t: torch.Tensor
    colors: np.ndarray | None = None
    group_cids_t: torch.Tensor | None = None
    pad_mask_t: torch.Tensor | None = None

    @classmethod
    def from_arrays(
        cls,
        *,
        cells: np.ndarray,
        codes: np.ndarray,
        centroid_codes: np.ndarray,
        n_codewords: int,
        colors: np.ndarray | None = None,
        device: torch.device | None = None,
    ) -> PreparedSearch:
        """Stage ``cells``, ``codes``, ``centroid_codes``, and optional ``colors`` on ``device``."""
        dev = torch_device() if device is None else device
        n_cells, h_eff = (int(v) for v in cells.shape)
        n_docs, m_sub = (int(v) for v in codes.shape)
        validated_cc = _validate_codes_for_shape(centroid_codes, m_sub, int(n_codewords))
        if len(validated_cc) != n_cells:
            raise ValueError("centroid_codes row count must equal n_cells")
        cells_t = torch.from_numpy(torch_array(cells, dtype=np.int64)).to(dev)
        codes_t = _stage_codes(codes, dev)
        centroid_codes_t = _stage_codes(validated_cc, dev)
        _, group_cids_t, pad_mask_t = (
            _build_color_group_tensors(colors, dev)
            if colors is not None
            else (0, None, None)
        )
        return cls(
            device=dev,
            n_cells=n_cells,
            h_eff=h_eff,
            n_docs=n_docs,
            m_subvectors=m_sub,
            n_codewords=int(n_codewords),
            cells_t=cells_t,
            codes_t=codes_t,
            centroid_codes_t=centroid_codes_t,
            colors=colors,
            group_cids_t=group_cids_t,
            pad_mask_t=pad_mask_t,
        )

    @classmethod
    def from_index(
        cls, index: Index, *, device: torch.device | None = None
    ) -> PreparedSearch:
        """Stage ``index``'s cell table, corpus codes, centroid codes, and colors on ``device``."""
        return cls.from_arrays(
            cells=index.cells,
            codes=index.codes,
            centroid_codes=index.centroid_codes,
            n_codewords=int(index.codebooks.shape[1]),
            colors=index.colors,
            device=device,
        )

    def with_colors(self, colors: np.ndarray | None) -> PreparedSearch:
        """Return a ``PreparedSearch`` sharing ``cells_t``/``codes_t``/``centroid_codes_t`` with updated ``colors``."""
        if colors is self.colors:
            return self
        _, group_cids_t, pad_mask_t = (
            _build_color_group_tensors(colors, self.device)
            if colors is not None
            else (0, None, None)
        )
        return replace(
            self,
            colors=colors,
            group_cids_t=group_cids_t,
            pad_mask_t=pad_mask_t,
        )


def _route_luts_device(
    lut_t: torch.Tensor,
    centroid_codes_t: torch.Tensor,
    n_probe: int,
    *,
    group_cids_t: torch.Tensor | None = None,
    pad_mask_t: torch.Tensor | None = None,
    colors: np.ndarray | None = None,
) -> np.ndarray:
    """Compute centroid ADC scores on ``lut_t.device`` and select ``n_probe`` cells with exact tie-breaking.

    Invariant: 0-ULP bit-exact to ``route_scores(pq_adc_scores(lut, centroid_codes), n_probe, colors)``
    while keeping ``(b, K)`` float32 scores ``<= 512 MiB`` and ``(b, P, max_c)`` ``<= 256 MiB`` on device.
    """
    if n_probe < 1:
        raise ValueError("n_probe must be >= 1")
    if lut_t.ndim != 3 or len(lut_t) < 1 or not all(lut_t.shape[1:]):
        raise ValueError("lut_t must have shape (B, M, K_sub) with B >= 1")
    k_cells = int(centroid_codes_t.shape[0])
    if k_cells < 1 or centroid_codes_t.ndim != 2 or centroid_codes_t.shape != (k_cells, lut_t.shape[1]):
        raise ValueError("centroid_codes_t must have shape (K, M) matching lut_t")
    device = lut_t.device
    m_sub = int(lut_t.shape[1])

    if group_cids_t is not None:
        if pad_mask_t is None:
            raise ValueError("pad_mask_t is required when group_cids_t is provided")
        p_groups = int(group_cids_t.shape[0])
    elif colors is not None:
        p_groups, group_cids_t, pad_mask_t = _build_color_group_tensors(colors, device)
    else:
        p_groups = 0

    colored = group_cids_t is not None or colors is not None
    out_width = min(int(n_probe), p_groups if colored else k_cells)
    out = np.empty((len(lut_t), out_width), dtype=np.int32)

    q_step = max(1, _ROUTE_SCORES_MAX_BYTES // max(1, 4 * k_cells))
    if group_cids_t is not None:
        q_step = min(
            q_step,
            max(1, _ROUTE_GROUPS_MAX_BYTES // max(1, 4 * int(group_cids_t.numel()))),
        )

    with torch.inference_mode():
        for a in range(0, len(lut_t), q_step):
            lut_sub = lut_t[a : a + q_step]
            b = len(lut_sub)
            scores_t = torch.zeros((b, k_cells), dtype=torch.float32, device=device)
            for s in range(m_sub):
                scores_t += lut_sub[:, s, :][:, centroid_codes_t[:, s].long()]
            if bool(torch.isnan(scores_t).any().item()):
                raise ValueError("NaN routing score")

            if group_cids_t is not None and pad_mask_t is not None:
                g_scores = scores_t[:, group_cids_t]
                g_scores.masked_fill_(pad_mask_t.unsqueeze(0), -torch.inf)
                max_sc = g_scores.max(dim=2, keepdim=True).values
                valid_tie = (g_scores == max_sc) & (~pad_mask_t.unsqueeze(0))
                tied_cids = torch.where(valid_tie, group_cids_t.unsqueeze(0), k_cells)
                win_cids_np = tied_cids.min(dim=2).values.cpu().numpy()
                win_scores_np = max_sc.squeeze(2).cpu().numpy()
                rank = np.lexsort((win_cids_np, -win_scores_np), axis=1)[:, :out_width]
                out[a : a + b] = np.take_along_axis(win_cids_np, rank, axis=1).astype(
                    np.int32, copy=False
                )
            elif colors is not None:
                out[a : a + b] = route_scores(scores_t.cpu().numpy(), int(n_probe), colors)
            elif out_width == k_cells:
                order = torch.argsort(-scores_t, dim=1, stable=True)
                out[a : a + b] = order.cpu().numpy().astype(np.int32, copy=False)
            else:
                topk_vals, topk_idx = torch.topk(
                    scores_t, out_width, dim=1, largest=True, sorted=True
                )
                thresh = topk_vals[:, -1:]
                boundary_ties = (scores_t >= thresh).sum(dim=1) > out_width
                if bool(boundary_ties.any().item()):
                    for r in torch.nonzero(boundary_ties, as_tuple=False).reshape(-1).tolist():
                        cands = torch.from_numpy(top_k_indices(scores_t[r].cpu().numpy(), out_width)).to(device)
                        topk_idx[r] = cands
                        topk_vals[r] = scores_t[r, cands]
                win_cids_np = topk_idx.cpu().numpy()
                win_scores_np = topk_vals.cpu().numpy()
                rank = np.lexsort((win_cids_np, -win_scores_np), axis=1)
                out[a : a + b] = np.take_along_axis(win_cids_np, rank, axis=1).astype(
                    np.int32, copy=False
                )
    return out


def route_cells(index: Index, lut: np.ndarray, *, n_probe: int | None = None) -> np.ndarray:
    """Select top-``P`` cells globally or best cell per color from a 2D or 3D query ``lut``.

    Invariant: accumulates centroid ADC scores in float32 and returns ``(P,)`` or ``(Q, P)``
    int32 cell indices ordered by ``(-centroid_score, cell_id)``.
    """
    probe = _resolve_n_probe(index, n_probe)
    tables = torch_array(lut, dtype=np.float32)
    if tables.ndim == 2 or (tables.ndim == 3 and len(tables) <= 1):
        scores = pq_adc_scores(tables, index.centroid_codes)
        return route_scores(scores, probe, index.colors)
    if tables.ndim != 3 or not all(tables.shape[1:]):
        raise ValueError("lut must have shape (Q, M, K) or (M, K)")
    encoded_cc = _validate_codes_for_shape(
        index.centroid_codes, tables.shape[1], tables.shape[2]
    )
    device = torch_device()
    centroid_codes_t = _stage_codes(encoded_cc, device)
    lut_t = torch.from_numpy(tables).to(device)
    return _route_luts_device(lut_t, centroid_codes_t, probe, colors=index.colors)


def top_k_indices(scores: np.ndarray, top_k: int | None = None) -> np.ndarray:
    """Return 1D indices of the top ``top_k`` entries of ``scores`` ordered by ``(-score, index)``.

    Invariant: exact ``(-score, index)`` tie-breaking; returns all indices when ``top_k is None`` or ``>= len(scores)``.
    """
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    k = n if top_k is None else min(int(top_k), n)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= n:
        return np.argsort(-scores, kind="stable").astype(np.int64, copy=False)
    part = np.argpartition(-scores, k - 1)
    thresh = float(scores[part[k - 1]])
    if float(scores[part[k:]].max()) < thresh:
        cands = part[:k]
    else:
        above = np.flatnonzero(scores > thresh)
        tied = np.flatnonzero(scores == thresh)[: k - len(above)]
        cands = np.concatenate((above, tied))
    return cands[np.lexsort((cands, -scores[cands]))].astype(np.int64, copy=False)


def score_routed_cells(
    index: Index,
    lut: np.ndarray,
    cells: np.ndarray,
    *,
    top_k: int | None = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Score all ``P * H_eff`` slots of ``cells`` in fp32, deduplicate, and return top-``k``.

    Invariant: deduplicates repeated corpus positions by maximum score and returns
    ``(positions, scores)`` ordered by descending float32 score and ascending position.
    """
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1 or None")
    if not len(cells):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    dedup_pos = np.unique(np.asarray(index.cells[cells], dtype=np.int32))
    dedup_scores = pq_adc_scores(lut, index.codes[dedup_pos])
    rank_order = top_k_indices(dedup_scores, top_k)
    return (
        dedup_pos[rank_order].astype(np.int32, copy=False),
        dedup_scores[rank_order].astype(np.float32, copy=False),
    )


def search_one(
    index: Index,
    query: np.ndarray,
    *,
    top_k: int | None = 10,
    n_probe: int | None = None,
) -> SearchResult:
    """Execute the full fp32 search pipeline for one 1D query vector ``query``.

    Invariant: computes LUT -> centroid scores -> top-``P`` cells -> ``P * H_eff`` row
    scores -> deduplication -> top-``k``, with float32 accumulation at every stage.
    """
    q = np.asarray(query, dtype=np.float32)
    if q.ndim != 1 or q.shape[0] != index.dim or not np.isfinite(q).all():
        raise ValueError(f"query must be a finite 1D float32 vector of length {index.dim}")
    lut = compute_lut(index, q)
    cells = route_cells(index, lut, n_probe=n_probe)
    positions, scores = score_routed_cells(index, lut, cells, top_k=top_k)
    return SearchResult(positions=positions, scores=scores, cells=cells)


def search(
    index: Index,
    queries: np.ndarray,
    *,
    top_k: int | None = 10,
    n_probe: int | None = None,
    batch_size: int = QUERY_BATCH_SIZE,
    prepared: PreparedSearch | None = None,
) -> SearchResult | list[SearchResult]:
    """Search one 1D query vector or a 2D batch of query vectors against ``index``.

    Invariant: returns a ``SearchResult`` for a 1D input and ``list[SearchResult]``
    of length ``len(queries)`` for a 2D input.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1 or None")
    q = np.asarray(queries, dtype=np.float32)
    if q.ndim == 1:
        return search_one(index, q, top_k=top_k, n_probe=n_probe)
    if q.ndim != 2 or q.shape[1] != index.dim or not np.isfinite(q).all():
        raise ValueError(f"queries must be a finite (Q, {index.dim}) float32 matrix")
    if not len(q):
        return []
    probe = _resolve_n_probe(index, n_probe)
    if prepared is None:
        ctx = PreparedSearch.from_index(index)
    else:
        if (
            prepared.n_cells != index.n_cells
            or prepared.h_eff != index.h_eff
            or prepared.n_docs != index.n_docs
            or prepared.m_subvectors != int(index.codes.shape[1])
            or prepared.n_codewords != int(index.codebooks.shape[1])
        ):
            raise ValueError("prepared search context does not match index geometry or codebooks")
        ctx = prepared.with_colors(index.colors)
    device = ctx.device
    cells_t = ctx.cells_t
    codes_t = ctx.codes_t
    results: list[SearchResult] = []
    with torch.inference_mode():
        for start in range(0, len(q), batch_size):
            q_batch = q[start : start + batch_size]
            luts = compute_lut(index, q_batch)
            luts_batch_t = torch.from_numpy(torch_array(luts, dtype=np.float32)).to(
                device
            )
            all_cells = _route_luts_device(
                luts_batch_t,
                ctx.centroid_codes_t,
                probe,
                group_cids_t=ctx.group_cids_t,
                pad_mask_t=ctx.pad_mask_t,
                colors=ctx.colors,
            )
            cand_slots = max(1, int(all_cells.shape[1]) * index.h_eff)
            sub_batch = max(1, min(len(q_batch), (64 << 20) // (24 * cand_slots)))
            for b_start in range(0, len(q_batch), sub_batch):
                cells_sub = all_cells[b_start : b_start + sub_batch]
                lut_t = luts_batch_t[b_start : b_start + sub_batch]
                cells_idx = torch.from_numpy(
                    torch_array(cells_sub, dtype=np.int64)
                ).to(device)
                pos = cells_t[cells_idx].reshape(len(cells_sub), -1)
                pos, _ = torch.sort(pos, dim=1)
                dup = torch.zeros_like(pos, dtype=torch.bool)
                if pos.shape[1] > 1:
                    dup[:, 1:] = pos[:, 1:] == pos[:, :-1]
                sc = torch.zeros(pos.shape, dtype=torch.float32, device=device)
                for s in range(lut_t.shape[1]):
                    sc += torch.gather(lut_t[:, s, :], 1, codes_t[:, s][pos].long())
                sc.masked_fill_(dup, -torch.inf)
                neg_sc, order = torch.sort(-sc, dim=1, stable=True)
                k_cap = (
                    pos.shape[1]
                    if top_k is None
                    else min(int(top_k), pos.shape[1])
                )
                order = order[:, :k_cap]
                top_pos_np = torch.gather(pos, 1, order).cpu().numpy()
                top_sc_np = (-neg_sc[:, :k_cap]).cpu().numpy()
                n_unique_np = (~dup).sum(dim=1).cpu().numpy()
                for i in range(len(cells_sub)):
                    vk = min(k_cap, int(n_unique_np[i]))
                    results.append(
                        SearchResult(
                            positions=top_pos_np[i, :vk].astype(np.int32, copy=False),
                            scores=top_sc_np[i, :vk].astype(np.float32, copy=False),
                            cells=cells_sub[i],
                        )
                    )
    return results


def resolve_query_vector(
    index_dir: str | Path,
    index: Index,
    *,
    query_text: str | None = None,
    query_id: str | None = None,
    query_vector: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Resolve one query into its 1D float32 vector and display text for ``index_dir``.

    Invariant: requires exactly one of ``query_text``, ``query_id``, or ``query_vector``
    and returns ``(vector, resolved_text)`` with ``vector`` as a finite 1D float32 of length ``index.dim``.
    """
    if sum(x is not None for x in (query_text, query_id, query_vector)) != 1:
        raise ValueError("specify exactly one of query_text, query_id, or query_vector")
    path = Path(index_dir)
    resolved_text = query_text or query_id or ""
    if query_vector is not None:
        vec = np.asarray(query_vector, dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != index.dim or not np.isfinite(vec).all():
            raise ValueError(f"query must be a finite 1D float32 vector of length {index.dim}")
        return vec, resolved_text
    qids, qvecs, queries_map = load_query_sidecars(path)
    if query_id is not None:
        if queries_map is not None and query_id in queries_map:
            resolved_text = queries_map[query_id]
        if qvecs is not None:
            if query_id not in qids:
                raise ValueError(f"query_id {query_id!r} not found in query_ids.json")
            return np.array(qvecs[qids.index(query_id)], dtype=np.float32, copy=True), resolved_text
        if queries_map is None:
            raise FileNotFoundError(path / "queries.json")
        if query_id not in queries_map:
            raise ValueError(f"query_id {query_id!r} not found in queries.json")
    elif queries_map is None and (
        qvecs is not None
        or (path / "ground_truth.npy").exists()
        or index.config.encoder == "native"
    ):
        raise ValueError("native-vector indexes require query_id")
    vec = embed_query(resolved_text, index.config.encoder, normalize=index.config.normalize)
    return vec, resolved_text


def run_search(
    index_dir: str | Path,
    *,
    query_text: str | None = None,
    query_id: str | None = None,
    query_vector: np.ndarray | None = None,
    n_probe: int | None = None,
    top_k: int | None = 10,
    output_file: str | Path | None = None,
) -> dict[str, Any]:
    """Search a saved Palette index directory and return a JSON-serializable result dict.

    Invariant: resolves ``query_vector``, ``query_id``, or ``query_text``, runs
    ``search_one``, and maps corpus positions to ``doc_ids.json`` when present.
    """
    path = Path(index_dir)
    index = load(path)
    vec, resolved_text = resolve_query_vector(
        path, index, query_text=query_text, query_id=query_id, query_vector=query_vector
    )
    res = search_one(index, vec, top_k=top_k, n_probe=n_probe)
    doc_ids = load_doc_ids(path, index.n_docs)
    payload = {
        "query_text": resolved_text,
        "query_id": query_id,
        "n_probe": len(res.cells),
        "closest_clusters": res.cells.tolist(),
        "retrieved_docs": res.to_run(doc_ids),
    }
    if output_file is not None:
        write_json(output_file, payload)
    return payload
