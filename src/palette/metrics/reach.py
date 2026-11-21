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

"""Trivial reach calculation over Palette ``[members | padding]`` cell layout."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np

from palette.metrics.retrieval import positive_doc_ids


def _build_wanted_cell_csr(
    cells: np.ndarray,
    sorted_wanted_pos: np.ndarray,
    n_members: np.ndarray | None = None,
    *,
    include_padding: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR ``(w_indptr, cell_ids_int32)`` mapping each ``sorted_wanted_pos[i]`` to its sorted cell IDs."""
    cells_arr = np.asarray(cells, dtype=np.int32)
    n_wanted = len(sorted_wanted_pos)
    if n_wanted == 0 or cells_arr.size == 0:
        return np.zeros(n_wanted + 1, dtype=np.int64), np.empty(0, dtype=np.int32)
    if cells_arr.ndim != 2:
        raise ValueError(f"cells must be a 2D array, got shape {cells_arr.shape}")

    max_wanted = int(sorted_wanted_pos[-1])
    wanted_mask = np.zeros(max_wanted + 1, dtype=bool)
    wanted_mask[sorted_wanted_pos] = True

    n_mem = (
        np.asarray(n_members, dtype=np.int32)
        if not include_padding and n_members is not None
        else None
    )
    n_rows, width = cells_arr.shape
    col_arange = np.arange(width, dtype=np.int32)[None, :] if n_mem is not None else None
    chunk_rows = max(1, (16 << 20) // max(1, width))

    pair_chunks: list[np.ndarray] = []
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        sub = cells_arr[r0:r1]
        sub_min = int(sub.min())
        sub_max = int(sub.max())
        if sub_max < 0 or sub_min > max_wanted:
            continue
        if sub_min >= 0 and sub_max <= max_wanted:
            mask = wanted_mask[sub]
        else:
            in_range = (sub >= 0) & (sub <= max_wanted)
            safe_sub = np.where(in_range, sub, 0)
            mask = in_range & wanted_mask[safe_sub]
        if n_mem is not None and col_arange is not None:
            if not mask.flags.owndata:
                mask = mask.copy()
            mask &= col_arange < n_mem[r0:r1, None]
        hit_r, hit_c = np.nonzero(mask)
        if len(hit_r) == 0:
            continue
        pos = sub[hit_r, hit_c].astype(np.int64)
        w_idx = np.searchsorted(sorted_wanted_pos, pos)
        cids = hit_r.astype(np.int64) + r0
        pair_chunks.append((w_idx << 32) | cids)

    if not pair_chunks:
        return np.zeros(n_wanted + 1, dtype=np.int64), np.empty(0, dtype=np.int32)

    all_pairs = pair_chunks[0] if len(pair_chunks) == 1 else np.concatenate(pair_chunks)
    uniq_pairs = np.unique(all_pairs)
    u_w_idx = (uniq_pairs >> 32).astype(np.int64)
    u_cids = (uniq_pairs & 0xFFFFFFFF).astype(np.int32)
    counts = np.bincount(u_w_idx, minlength=n_wanted)
    w_indptr = np.empty(n_wanted + 1, dtype=np.int64)
    w_indptr[0] = 0
    np.cumsum(counts, out=w_indptr[1:])
    return w_indptr, u_cids


class PreparedReach:
    """Pre-indexed flat CSR reach evaluator for repeated routing/payload points on one ``cells`` table.

    Invariant: ``q_target_indptr``, ``target_cell_indptr``, and ``target_cells_int32`` encode all
    judged queries' target cell memberships once so ``query_reaches`` and ``mean_reach`` match the
    unprepared functions bit-for-bit in ``O(Q * P + total_target_memberships)`` time.
    """

    def __init__(
        self,
        cells: np.ndarray,
        relevant_by_query: Mapping[str, set[int] | Sequence[int]]
        | Sequence[set[int] | Sequence[int]],
        n_members: np.ndarray | None = None,
        *,
        include_padding: bool = True,
    ) -> None:
        cells_arr = np.asarray(cells, dtype=np.int32)
        if cells_arr.ndim != 2:
            raise ValueError(f"cells must be a 2D array, got shape {cells_arr.shape}")
        self.n_cells: int = int(cells_arr.shape[0])
        if isinstance(relevant_by_query, Mapping):
            self._query_keys: tuple[str, ...] | None = tuple(relevant_by_query.keys())
            rel_seq: Sequence[set[int] | Sequence[int]] = tuple(
                relevant_by_query.values()
            )
        else:
            self._query_keys = None
            rel_seq = relevant_by_query
        self._total_queries: int = len(rel_seq)

        judged_indices: list[int] = []
        judged_keys: list[str] = []
        target_chunks: list[np.ndarray] = []
        q_target_counts: list[int] = []
        for idx, rel in enumerate(rel_seq):
            pos_sorted = sorted({int(p) for p in rel})
            if not pos_sorted:
                continue
            judged_indices.append(idx)
            if self._query_keys is not None:
                judged_keys.append(self._query_keys[idx])
            arr = np.asarray(pos_sorted, dtype=np.int64)
            target_chunks.append(arr)
            q_target_counts.append(len(arr))

        self.n_judged_queries: int = len(judged_indices)
        self._judged_indices: np.ndarray = np.asarray(judged_indices, dtype=np.int64)
        self._judged_keys: tuple[str, ...] = tuple(judged_keys)

        self.q_target_indptr: np.ndarray = np.zeros(
            self.n_judged_queries + 1, dtype=np.int64
        )
        if self.n_judged_queries == 0:
            self._q_target_counts = np.empty(0, dtype=np.float64)
            self._query_of_target = np.empty(0, dtype=np.int64)
            self.target_cell_indptr = np.zeros(1, dtype=np.int64)
            self.target_cells_int32 = np.empty(0, dtype=np.int32)
            self._probed_bits = np.zeros(self.n_cells + 1, dtype=np.uint64)
            return

        q_counts_i64 = np.asarray(q_target_counts, dtype=np.int64)
        np.cumsum(q_counts_i64, out=self.q_target_indptr[1:])
        self._q_target_counts = q_counts_i64.astype(np.float64)
        self._query_of_target = np.repeat(
            np.arange(self.n_judged_queries, dtype=np.int64), q_counts_i64
        )

        all_targets = (
            target_chunks[0]
            if len(target_chunks) == 1
            else np.concatenate(target_chunks)
        )
        nonneg = all_targets >= 0
        sorted_wanted = (
            np.unique(all_targets[nonneg])
            if bool(nonneg.any())
            else np.empty(0, dtype=np.int64)
        )
        w_indptr, u_cids = _build_wanted_cell_csr(
            cells_arr, sorted_wanted, n_members, include_padding=include_padding
        )

        if len(sorted_wanted) == 0:
            target_lengths = np.zeros(len(all_targets), dtype=np.int64)
            t_w_idx = np.zeros(len(all_targets), dtype=np.int64)
        else:
            t_w_idx = np.searchsorted(
                sorted_wanted, np.where(nonneg, all_targets, 0)
            )
            target_lengths = np.where(
                nonneg, w_indptr[t_w_idx + 1] - w_indptr[t_w_idx], 0
            )

        self.target_cell_indptr = np.empty(len(all_targets) + 1, dtype=np.int64)
        self.target_cell_indptr[0] = 0
        np.cumsum(target_lengths, out=self.target_cell_indptr[1:])
        total_m = int(self.target_cell_indptr[-1])
        if total_m == 0:
            self.target_cells_int32 = np.empty(0, dtype=np.int32)
        else:
            nz_t = np.flatnonzero(target_lengths > 0)
            starts = w_indptr[t_w_idx[nz_t]]
            out_offsets = self.target_cell_indptr[nz_t]
            seg = np.repeat(
                np.arange(len(nz_t), dtype=np.int64), target_lengths[nz_t]
            )
            gather_idx = starts[seg] + (
                np.arange(total_m, dtype=np.int64) - out_offsets[seg]
            )
            self.target_cells_int32 = u_cids[gather_idx]
        self._probed_bits = np.zeros(self.n_cells + 1, dtype=np.uint64)

    def query_reaches(
        self,
        selected_by_query: Mapping[str, Sequence[int] | np.ndarray]
        | Sequence[Sequence[int] | np.ndarray]
        | np.ndarray,
    ) -> list[float]:
        """Return per-query reach values for all judged queries in ``relevant_by_query`` order."""
        if isinstance(selected_by_query, Mapping):
            if self._query_keys is None:
                raise ValueError(
                    "selected_by_query cannot be a Mapping when relevant_by_query is a Sequence"
                )
            sel_judged: Any = [
                selected_by_query.get(q, ()) for q in self._judged_keys
            ]
        else:
            if len(selected_by_query) != self._total_queries:
                raise ValueError(
                    f"selected_by_query has {len(selected_by_query)} entries for {self._total_queries} queries"
                )
            if self.n_judged_queries == 0:
                return []
            if (
                isinstance(selected_by_query, np.ndarray)
                and selected_by_query.ndim == 2
            ):
                sel_judged = selected_by_query[self._judged_indices]
            else:
                sel_judged = [
                    selected_by_query[int(i)] for i in self._judged_indices
                ]

        n_j = self.n_judged_queries
        if n_j == 0:
            return []
        n_cells = self.n_cells
        if n_cells == 0 or len(self.target_cells_int32) == 0:
            return [0.0] * n_j

        sel_mat: np.ndarray | None = None
        sel_list: list[np.ndarray] | None = None
        if isinstance(sel_judged, np.ndarray) and sel_judged.ndim == 2:
            sel_mat = np.asarray(sel_judged, dtype=np.int64)
        else:
            arrs = [np.asarray(s, dtype=np.int64).ravel() for s in sel_judged]
            w0 = len(arrs[0])
            if all(len(a) == w0 for a in arrs):
                sel_mat = (
                    np.empty((n_j, 0), dtype=np.int64)
                    if w0 == 0
                    else np.stack(arrs, axis=0)
                )
            else:
                sel_list = arrs

        if sel_mat is not None and sel_mat.shape[1] == 0:
            return [0.0] * n_j

        out = np.empty(n_j, dtype=np.float64)
        probed_bits = self._probed_bits
        q_indptr = self.q_target_indptr
        tc_indptr = self.target_cell_indptr
        tc_cells = self.target_cells_int32
        q_of_t = self._query_of_target
        q_counts = self._q_target_counts
        bit_shifts = np.arange(64, dtype=np.uint64)

        for b0 in range(0, n_j, 64):
            b1 = min(n_j, b0 + 64)
            t0 = int(q_indptr[b0])
            t1 = int(q_indptr[b1])
            c0 = int(tc_indptr[t0])
            c1 = int(tc_indptr[t1])
            if c0 == c1:
                out[b0:b1] = 0.0
                continue

            safe_cids: np.ndarray | None = None
            dirty_list: list[np.ndarray] = []
            try:
                if sel_mat is not None:
                    sub_sel = sel_mat[b0:b1]
                    in_bounds = (sub_sel >= 0) & (sub_sel < n_cells)
                    safe_cids = np.where(in_bounds, sub_sel, n_cells)
                    np.bitwise_or.at(
                        probed_bits, safe_cids, (np.uint64(1) << bit_shifts[: b1 - b0])[:, None]
                    )
                    probed_bits[n_cells] = 0
                else:
                    assert sel_list is not None
                    for off, j in enumerate(range(b0, b1)):
                        s = sel_list[j]
                        if len(s) == 0:
                            continue
                        valid_s = s[(s >= 0) & (s < n_cells)]
                        if len(valid_s):
                            probed_bits[valid_s] |= np.uint64(1) << np.uint64(off)
                            dirty_list.append(valid_s)

                rel_indptr = tc_indptr[t0 : t1 + 1] - c0
                nonempty = rel_indptr[:-1] < rel_indptr[1:]
                batch_cells = tc_cells[c0:c1]
                if bool(nonempty.all()):
                    target_masks = np.bitwise_or.reduceat(
                        probed_bits[batch_cells], rel_indptr[:-1]
                    )
                else:
                    target_masks = np.zeros(t1 - t0, dtype=np.uint64)
                    target_masks[nonempty] = np.bitwise_or.reduceat(
                        probed_bits[batch_cells], rel_indptr[:-1][nonempty]
                    )

                q_bits = np.uint64(1) << (q_of_t[t0:t1] - b0).astype(np.uint64)
                hits = (target_masks & q_bits) != 0
                q_rel_starts = q_indptr[b0:b1] - t0
                hit_counts = np.add.reduceat(hits, q_rel_starts)
                out[b0:b1] = hit_counts / q_counts[b0:b1]
            finally:
                if safe_cids is not None:
                    probed_bits[safe_cids] = 0
                else:
                    for s in dirty_list:
                        probed_bits[s] = 0

        return out.tolist()

    def mean_reach(
        self,
        selected_by_query: Mapping[str, Sequence[int] | np.ndarray]
        | Sequence[Sequence[int] | np.ndarray]
        | np.ndarray,
    ) -> float | None:
        """Return macro-average reach over judged queries, or ``None`` if none are judged."""
        values = self.query_reaches(selected_by_query)
        return sum(values) / float(len(values)) if values else None


def query_reaches(
    cells: np.ndarray,
    selected_by_query: Mapping[str, Sequence[int] | np.ndarray]
    | Sequence[Sequence[int] | np.ndarray],
    relevant_by_query: Mapping[str, set[int] | Sequence[int]]
    | Sequence[set[int] | Sequence[int]],
    n_members: np.ndarray | None = None,
    *,
    include_padding: bool = True,
) -> list[float]:
    """Return per-query reach values for all queries with at least one relevant document.

    Invariant: pre-indexes ``cells`` once and returns the exact non-``None`` values of ``query_reach``.
    """
    return PreparedReach(
        cells, relevant_by_query, n_members, include_padding=include_padding
    ).query_reaches(selected_by_query)


def mean_reach(
    cells: np.ndarray,
    selected_by_query: Mapping[str, Sequence[int] | np.ndarray]
    | Sequence[Sequence[int] | np.ndarray],
    relevant_by_query: Mapping[str, set[int] | Sequence[int]]
    | Sequence[set[int] | Sequence[int]],
    n_members: np.ndarray | None = None,
    *,
    include_padding: bool = True,
) -> float | None:
    """Return macro-average reach over queries with at least one relevant document.

    Invariant: excludes queries with zero relevant documents; returns ``None`` if none are judged.
    """
    return PreparedReach(
        cells, relevant_by_query, n_members, include_padding=include_padding
    ).mean_reach(selected_by_query)


class GoldCells(PreparedReach):
    """``PreparedReach`` over string-ID ``qrels`` positives resolved against ``doc_ids``.

    Invariant: ``for_query(qid, selected_cells)`` matches ``query_reach`` over ``cells``; positives absent
    from ``doc_ids`` get unique negative sentinels, so they count in ``len(positives[qid])`` but never reach.
    """

    def __init__(
        self,
        index_or_cells: Any,
        qrels: Mapping[str, Mapping[str, int] | set[str] | set[int] | Sequence[int]],
        threshold: int = 1,
        *,
        doc_ids: Sequence[str] | None = None,
        n_members: np.ndarray | None = None,
        include_padding: bool = True,
    ) -> None:
        # Local import: palette.prepare imports palette.metrics.
        from palette.prepare import PrefixRangeDocIds, resolve_doc_positions

        cells = np.asarray(getattr(index_or_cells, "cells", index_or_cells), dtype=np.int32)
        if n_members is None and hasattr(index_or_cells, "n_members"):
            n_members = np.asarray(index_or_cells.n_members, dtype=np.int32)
        if doc_ids is None:
            doc_ids = getattr(index_or_cells, "doc_ids", None)
        if doc_ids is None:
            doc_ids = PrefixRangeDocIds("", int(cells.max()) + 1 if cells.size else 0)
        self.positives: dict[str, set[str]] = {qid: positive_doc_ids(j, threshold) for qid, j in qrels.items()}
        wanted = set().union(*self.positives.values())
        pos = resolve_doc_positions(wanted, doc_ids)
        pos.update({ds: -2 - i for i, ds in enumerate(sorted(wanted - pos.keys()))})
        super().__init__(
            cells,
            {qid: [pos[d] for d in docs] for qid, docs in self.positives.items()},
            n_members,
            include_padding=include_padding,
        )
        self._judged_row = {qid: j for j, qid in enumerate(self._judged_keys)}

    def for_query(self, qid: str, selected_cells: Sequence[int] | np.ndarray) -> float | None:
        """Return reach for query ``qid`` given ``selected_cells``, or ``None`` if unjudged.

        Invariant: returns a float in ``[0.0, 1.0]`` when ``qid`` has positive judgments, else ``None``.
        """
        j = self._judged_row.get(qid)
        if j is None:
            return None
        bounds = self.target_cell_indptr[self.q_target_indptr[j] : self.q_target_indptr[j + 1] + 1]
        hit = np.isin(self.target_cells_int32[bounds[0] : bounds[-1]], np.asarray(selected_cells, dtype=np.int64))
        rel = bounds - bounds[0]
        return sum(bool(hit[s:e].any()) for s, e in pairwise(rel)) / float(len(rel) - 1)
