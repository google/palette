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

"""Rank-authoritative IR retrieval metrics (RR, R@k, MRR, Recall@k, nDCG@k, P@k)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import ir_measures
import numpy as np
from ir_measures import NDCG, RR, P, R

DEFAULT_METRICS = ["RR", "RR@10", "RR@50", "RR@100", "R@10", "R@50", "R@100"]


def judged_qrels(
    qrels: Mapping[str, Mapping[str, int]], query_ids: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Restrict ``qrels`` to the evaluated ``query_ids`` (unjudged evaluated queries map to ``{}``).

    Invariant: keys are exactly ``query_ids``, so ``compute_retrieval_metrics`` averages over evaluated queries only.
    """
    return {qid: dict(qrels.get(qid, {})) for qid in query_ids}


def validate_eval_inputs(
    vectors: Any,
    queries: Any,
    doc_ids: Sequence[str] | None = None,
    query_ids: Sequence[str] | None = None,
) -> None:
    """Validate corpus/query matrix shapes and optional ID lists without copying array data.

    Invariant: raises ``ValueError`` unless both matrices are non-empty 2D with equal width and
    any given ``doc_ids``/``query_ids`` are unique and length-matched to their matrix.
    """
    from palette.prepare import PrefixRangeDocIds  # Local: import cycle.

    x_shape, q_shape = np.shape(vectors), np.shape(queries)
    if len(x_shape) != 2 or len(q_shape) != 2 or 0 in x_shape or 0 in q_shape:
        raise ValueError(
            f"vectors and queries must be non-empty 2D matrices, got {x_shape} and {q_shape}"
        )
    if x_shape[1] != q_shape[1]:
        raise ValueError(f"vectors width {x_shape[1]} != queries width {q_shape[1]}")
    for name, ids, n_rows in (
        ("doc_ids", doc_ids, x_shape[0]),
        ("query_ids", query_ids, q_shape[0]),
    ):
        if ids is None:
            continue
        if len(ids) != n_rows:
            raise ValueError(f"{name} has {len(ids)} entries for {n_rows} rows")
        if not isinstance(ids, PrefixRangeDocIds) and len(set(ids)) != len(ids):
            raise ValueError(f"{name} must be unique")


def knn_depth(qrels: Mapping[str, Mapping[str, int]]) -> int:
    """Return ``K`` when every judged query grades exactly ``K`` docs ``K, K-1, ..., 1`` (exact top-``K`` truth), else 1.

    Invariant: binary qrels give 1, so thresholds derived from it reduce to the plain relevance threshold.
    """
    depths = {
        len(grades) if sorted(grades) == list(range(1, len(grades) + 1)) else 0
        for grades in ([g for g in j.values() if g > 0] for j in qrels.values() if j)
    }
    return depths.pop() if len(depths) == 1 and 0 not in depths else 1


def _parse_metric_specs(
    names: Sequence[str], threshold: int = 1, *, depth: int = 1
) -> list[tuple[str, str, int | None, int]]:
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Integral)
        or threshold < 1
    ):
        raise ValueError("relevance_threshold must be a positive integer")
    if not names or len(set(names)) != len(names):
        raise ValueError("metrics must be nonempty and unique")
    specs: list[tuple[str, str, int | None, int]] = []
    for name in names:
        if name == "RR":
            specs.append((name, "RR", None, max(int(threshold), depth)))
            continue
        match = re.fullmatch(r"(nDCG|R|P|RR)@([1-9][0-9]*)", name)
        if match is None:
            raise ValueError(f"unknown retrieval metric: {name!r}")
        family, cutoff_s = match.groups()
        cutoff = int(cutoff_s)
        rel = max(int(threshold), depth if family == "RR" else depth + 1 - cutoff)
        specs.append((name, family, cutoff, rel))
    return specs


def measures_for(names: Sequence[str], threshold: int = 1, *, depth: int = 1) -> list:
    """Parse metric names into ``ir_measures`` objects with relevance cutoff ``threshold``.

    With rank-graded top-``depth`` truth (see ``knn_depth``), ``R@k``/``P@k`` count the exact top-``k``
    (k-Recall@k) and ``RR`` counts the exact 1-NN; ``depth=1`` leaves every cutoff at ``threshold``.

    Invariant: raises ``ValueError`` for non-positive ``threshold``, duplicate/empty ``names``, or unknown names.
    """
    return [
        RR(rel=rel) if cutoff is None else (NDCG if family == "nDCG" else {"R": R, "P": P, "RR": RR}[family](rel=rel)) @ cutoff
        for _, family, cutoff, rel in _parse_metric_specs(names, threshold, depth=depth)
    ]


@dataclass(frozen=True, slots=True)
class PreparedRetrievalEval:
    """Pre-encoded integer qrels CSR and ideal gains for zero-dict retrieval metric evaluation.

    Invariant: ``q_indptr`` ``(Q + 1,)`` slices ``all_rel_pos`` and ``all_rel_grade`` per query in
    ``query_ids`` order, with out-of-corpus positive docs assigned unique negative sentinels ``<= -2``
    so ``R@k`` denominators and ``IDCG@k`` match ``compute_retrieval_metrics`` exactly.
    """

    query_ids: tuple[str, ...]
    metrics: tuple[str, ...]
    specs: tuple[tuple[str, str, int | None, int], ...]
    q_indptr: np.ndarray
    all_rel_pos: np.ndarray
    all_rel_grade: np.ndarray
    lookup_keys: np.ndarray
    lookup_grades: np.ndarray
    pos_stride: int
    rel_counts: dict[int, np.ndarray]
    idcg: dict[int, np.ndarray]
    discounts: np.ndarray

    def evaluate(
        self,
        positions_by_query: Mapping[str, Sequence[int] | np.ndarray]
        | Sequence[Sequence[int] | np.ndarray]
        | np.ndarray,
        *,
        include_per_query: bool = True,
    ) -> tuple[dict[str, float | None], dict[str, dict[str, float]]]:
        """Evaluate ``positions_by_query`` against this pre-encoded qrels table."""
        return evaluate_search_positions(
            self, positions_by_query, include_per_query=include_per_query
        )


def prepare_retrieval_eval(
    qrels: Mapping[str, Mapping[str, int]],
    doc_ids: Sequence[str] | None,
    query_ids: Sequence[str],
    metrics: Sequence[str] | None = DEFAULT_METRICS,
    relevance_threshold: int = 1,
) -> PreparedRetrievalEval:
    """Pre-encode ``judged_qrels(qrels, query_ids)`` into integer CSR arrays for repeated sweep points.

    Invariant: builds ``pos_by_doc`` only for positive doc IDs appearing in ``judged`` (``O(|wanted|)``
    dict memory) while preserving out-of-corpus positive judgments via negative sentinels ``<= -2``.
    """
    names = list(DEFAULT_METRICS if metrics is None else metrics)
    qids = [q if type(q) is str else str(q) for q in query_ids]
    if len(set(qids)) != len(qids):
        raise ValueError("query_ids must be unique")
    judged = {
        qid: dict(judgments)
        for qid in qids
        if (judgments := qrels.get(qid))
    }
    depth = knn_depth(judged)
    specs = _parse_metric_specs(names, relevance_threshold, depth=depth)

    wanted = {
        d if type(d) is str else str(d)
        for j in judged.values()
        for d, g in j.items()
        if int(g) > 0
    }
    pos_by_doc: dict[str, int] = {}
    if wanted:
        # Local import: palette.prepare imports this module.
        from palette.prepare import PrefixRangeDocIds, resolve_doc_positions

        # Without doc_ids, canonical decimal IDs "0" .. str(2**40) name their own positions.
        pos_by_doc = resolve_doc_positions(wanted, PrefixRangeDocIds("", (1 << 40) + 1) if doc_ids is None else doc_ids)
        pos_by_doc.update({ds: -2 - i for i, ds in enumerate(sorted(wanted - pos_by_doc.keys()))})

    n_q = len(qids)
    q_indptr = np.zeros(n_q + 1, dtype=np.int64)
    rel_pos_list: list[int] = []
    rel_grade_list: list[int] = []
    in_qi_list: list[int] = []
    in_pos_list: list[int] = []
    in_grade_list: list[int] = []
    max_in_pos = -1

    for qi, qid in enumerate(qids):
        j = judged.get(qid)
        if j:
            pairs = sorted(
                (pos_by_doc[d if type(d) is str else str(d)], int(g))
                for d, g in j.items()
                if int(g) > 0
            )
            for p, g in pairs:
                rel_pos_list.append(p)
                rel_grade_list.append(g)
                if p >= 0:
                    in_qi_list.append(qi)
                    in_pos_list.append(p)
                    in_grade_list.append(g)
                    max_in_pos = max(max_in_pos, p)
        q_indptr[qi + 1] = len(rel_pos_list)

    all_rel_pos = np.asarray(rel_pos_list, dtype=np.int64)
    all_rel_grade = np.asarray(rel_grade_list, dtype=np.int64)
    pos_stride = max(1, max_in_pos + 2)
    if in_pos_list:
        lookup_keys = (
            np.asarray(in_qi_list, dtype=np.int64) * pos_stride
            + np.asarray(in_pos_list, dtype=np.int64)
        )
        lookup_grades = np.asarray(in_grade_list, dtype=np.int64)
    else:
        lookup_keys = np.empty(0, dtype=np.int64)
        lookup_grades = np.empty(0, dtype=np.int64)

    rel_counts: dict[int, np.ndarray] = {}
    for _, fam, _, rel in specs:
        if fam == "R" and rel not in rel_counts:
            if len(all_rel_grade) == 0 or n_q == 0:
                rel_counts[rel] = np.zeros(n_q, dtype=np.float64)
            else:
                csum = np.empty(len(all_rel_grade) + 1, dtype=np.int64)
                csum[0] = 0
                np.cumsum(all_rel_grade >= rel, out=csum[1:])
                rel_counts[rel] = (
                    csum[q_indptr[1:]] - csum[q_indptr[:-1]]
                ).astype(np.float64)

    ndcg_cutoffs = sorted(
        {cutoff for _, fam, cutoff, _ in specs if fam == "nDCG" and cutoff is not None}
    )
    max_ndcg_k = ndcg_cutoffs[-1] if ndcg_cutoffs else 0
    discounts = (
        1.0 / np.log(np.arange(2, max_ndcg_k + 2, dtype=np.float64))
        if max_ndcg_k > 0
        else np.empty(0, dtype=np.float64)
    )
    idcg: dict[int, np.ndarray] = {
        cutoff: np.zeros(n_q, dtype=np.float64) for cutoff in ndcg_cutoffs
    }
    if ndcg_cutoffs and len(all_rel_grade) > 0:
        for qi in range(n_q):
            start, end = int(q_indptr[qi]), int(q_indptr[qi + 1])
            if start == end:
                continue
            g_desc = np.sort(all_rel_grade[start:end])[::-1][:max_ndcg_k].astype(
                np.float64
            )
            prefix_dcg = np.cumsum(g_desc * discounts[: len(g_desc)])
            for cutoff in ndcg_cutoffs:
                idcg[cutoff][qi] = float(
                    prefix_dcg[min(len(prefix_dcg), cutoff) - 1]
                )

    return PreparedRetrievalEval(
        query_ids=tuple(qids),
        metrics=tuple(names),
        specs=tuple(specs),
        q_indptr=q_indptr,
        all_rel_pos=all_rel_pos,
        all_rel_grade=all_rel_grade,
        lookup_keys=lookup_keys,
        lookup_grades=lookup_grades,
        pos_stride=pos_stride,
        rel_counts=rel_counts,
        idcg=idcg,
        discounts=discounts,
    )


def evaluate_search_positions(
    prepared_eval: PreparedRetrievalEval,
    positions_by_query: Mapping[str, Sequence[int] | np.ndarray]
    | Sequence[Sequence[int] | np.ndarray]
    | np.ndarray,
    *,
    include_per_query: bool = True,
) -> tuple[dict[str, float | None], dict[str, dict[str, float]]]:
    """Compute macro-mean (and optional per-query) retrieval metrics directly from corpus position arrays.

    Invariant: for deduplicated 0-based corpus position sequences, matches ``compute_retrieval_metrics``
    over ``positions_to_run`` to ``<= 1e-15`` (exact ``0.0`` on ``RR``/``R@k``/``P@k``) without dict building.
    """
    qids = prepared_eval.query_ids
    n_q = len(qids)
    if isinstance(positions_by_query, Mapping):
        rows: Any = [positions_by_query.get(qid, ()) for qid in qids]
    else:
        if len(positions_by_query) != n_q:
            raise ValueError(
                f"positions_by_query has {len(positions_by_query)} entries for {n_q} queries"
            )
        rows = positions_by_query

    if n_q == 0:
        return {name: None for name in prepared_eval.metrics}, {}

    has_unbounded = any(cutoff is None for _, _, cutoff, _ in prepared_eval.specs)
    max_cutoff = (
        None
        if has_unbounded
        else max(
            (cutoff for _, _, cutoff, _ in prepared_eval.specs if cutoff is not None),
            default=0,
        )
    )

    if isinstance(rows, np.ndarray) and rows.ndim == 2:
        pos_mat = np.asarray(
            rows if max_cutoff is None else rows[:, :max_cutoff], dtype=np.int64
        )
    else:
        arrs = [np.asarray(r, dtype=np.int64) for r in rows]
        for a in arrs:
            if a.ndim != 1:
                raise ValueError("each query position sequence must be 1D")
        if max_cutoff is not None:
            arrs = [a[:max_cutoff] for a in arrs]
        lengths = [len(a) for a in arrs]
        max_w = max(lengths, default=0)
        if max_w == 0:
            pos_mat = np.empty((n_q, 0), dtype=np.int64)
        elif min(lengths) == max_w:
            pos_mat = np.stack(arrs, axis=0)
        else:
            pos_mat = np.full((n_q, max_w), -1, dtype=np.int64)
            for qi, a in enumerate(arrs):
                if len(a):
                    pos_mat[qi, : len(a)] = a

    max_w = int(pos_mat.shape[1])
    lookup_keys = prepared_eval.lookup_keys
    if max_w == 0 or len(lookup_keys) == 0:
        grades = np.zeros((n_q, max_w), dtype=np.int64)
    else:
        stride = prepared_eval.pos_stride
        valid = (pos_mat >= 0) & (pos_mat < stride)
        q_offsets = np.arange(n_q, dtype=np.int64)[:, None] * stride
        keys = np.where(valid, q_offsets + pos_mat, -1)
        idx = np.searchsorted(lookup_keys, keys)
        in_bounds = valid & (idx < len(lookup_keys))
        safe_idx = np.where(in_bounds, idx, 0)
        matched = in_bounds & (lookup_keys[safe_idx] == keys)
        grades = np.where(matched, prepared_eval.lookup_grades[safe_idx], 0)

    metric_cols: list[list[float]] = []
    aggregate: dict[str, float | None] = {}
    for name, family, cutoff, rel in prepared_eval.specs:
        w = max_w if cutoff is None else min(cutoff, max_w)
        sub = grades[:, :w]
        vals = np.zeros(n_q, dtype=np.float64)
        if w > 0:
            if family == "RR":
                hits = sub >= rel
                vals = np.where(hits.any(axis=1), 1.0 / (hits.argmax(axis=1) + 1.0), 0.0)
            elif family == "R":
                denom = prepared_eval.rel_counts[rel]
                nz = denom > 0.0
                vals[nz] = (sub >= rel).sum(axis=1, dtype=np.int64)[nz] / denom[nz]
            elif family == "P":
                assert cutoff is not None
                vals = (sub >= rel).sum(axis=1, dtype=np.int64) / float(cutoff)
            else:
                assert cutoff is not None
                idcg_vec = prepared_eval.idcg[cutoff]
                nz = idcg_vec > 0.0
                vals[nz] = (sub.astype(np.float64) @ prepared_eval.discounts[:w])[nz] / idcg_vec[nz]
        vals_list = vals.tolist()
        aggregate[name] = sum(vals_list) / n_q
        if include_per_query:
            metric_cols.append(vals_list)

    if not include_per_query:
        return aggregate, {}
    names = prepared_eval.metrics
    per_query = {
        qid: {names[m_i]: metric_cols[m_i][qi] for m_i in range(len(names))}
        for qi, qid in enumerate(qids)
    }
    return aggregate, per_query


def ranked_run(rows: Sequence[Mapping]) -> dict[str, float]:
    """Convert ranked result dicts ``{'doc_id': ..., 'rank': ...}`` into synthetic scores.

    Invariant: synthetic score ``-float(rank)`` preserves explicit rank order even on score ties.
    """
    run: dict[str, float] = {}
    ranks: set[int] = set()
    for row in rows:
        rank, doc_id = row["rank"], str(row["doc_id"])
        if isinstance(rank, bool) or not isinstance(rank, Integral) or rank < 1:
            raise ValueError("ranks must be positive integers")
        rank_int = int(rank)
        if rank_int in ranks or doc_id in run:
            raise ValueError("duplicate rank or document in query run")
        ranks.add(rank_int)
        run[doc_id] = -float(rank_int)
    return run


def compute_retrieval_metrics(
    qrels: Mapping[str, Mapping[str, int]],
    runs: Mapping[str, Sequence[Mapping]],
    metrics: Sequence[str] | None = None,
    *,
    relevance_threshold: int = 1,
) -> tuple[dict[str, float | None], dict[str, dict[str, float]]]:
    """Compute macro-mean and per-query retrieval metrics across all ``qrels`` queries.

    Invariant: every query in ``qrels`` is in the denominator; missing/empty runs score ``0.0``.
    """
    names = list(DEFAULT_METRICS if metrics is None else metrics)
    judged = {qid: dict(judgments) for qid, judgments in qrels.items() if judgments}
    measures = measures_for(names, relevance_threshold, depth=knn_depth(judged))
    run = {qid: ranked_run(rows) for qid, rows in runs.items()}
    per_query = {qid: dict.fromkeys(names, 0.0) for qid in qrels}
    if judged:
        aliases = dict(zip(measures, names, strict=True))
        for result in ir_measures.iter_calc(
            measures, judged, {qid: run.get(qid, {}) for qid in judged}
        ):
            per_query[result.query_id][aliases[result.measure]] = float(result.value)
    aggregate = {
        name: sum(row[name] for row in per_query.values()) / len(per_query)
        if per_query
        else None
        for name in names
    }
    return aggregate, per_query


def positive_doc_ids(
    relevant: set[str | int] | Mapping[str | int, int] | Sequence[str | int],
    threshold: int = 1,
) -> set[str]:
    """Extract positive document ID strings from a qrel mapping or sequence of IDs.

    Invariant: retains entries with grade ``>= threshold`` when ``relevant`` is a mapping,
    or all entries as ``str`` when ``relevant`` is a set/sequence.
    """
    return (
        {str(d) for d, g in relevant.items() if g >= threshold}
        if isinstance(relevant, Mapping)
        else {str(d) for d in relevant}
    )


def positions_to_run(
    positions: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    doc_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Format 0-based corpus ``positions`` and ``scores`` as 1-based ranked run dicts.

    Invariant: returns ``[{'doc_id', 'position', 'score', 'rank'}, ...]`` with 1-based ``rank``.
    """
    return [
        {
            "doc_id": str(int(pos)) if doc_ids is None else str(doc_ids[int(pos)]),
            "position": int(pos),
            "score": float(score),
            "rank": rank,
        }
        for rank, (pos, score) in enumerate(
            zip(positions, scores, strict=True), start=1
        )
    ]
