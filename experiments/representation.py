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

"""Exhaustive representation experiment comparing PQ/OPQ and Tiptoe 5-bit PCA at matched byte budgets."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.cache import (
    StageCache,
    array_fingerprint,
    eval_fingerprint,
    resolve_cache_dir,
)
from experiments.helpers import (
    add_common_cli_args,
    cached_dense_baseline,
    maybe_run_plot_only,
    merge_experiment_outputs,
    prepare_eval_arrays,
    write_experiment_output,
)
from experiments.plots import plot_representation_grid
from palette.config import DType, Metric
from palette.math import BATCH_SIZE, QUERY_BATCH_SIZE
from palette.metrics.retrieval import (
    DEFAULT_METRICS,
    compute_retrieval_metrics,
    judged_qrels,
    positions_to_run,
)
from palette.prepare import load_inputs
from palette.representations import (
    PCATiptoeRepresentation,
    PQRepresentation,
    Representation,
)
from palette.search import top_k_indices

DEFAULT_BYTE_BUDGETS = (32, 48, 64, 96, 192)
REPRESENTATIONS = ("pq", "opq", "pca_tiptoe")


def build_representation(
    name: str,
    byte_budget: int,
    *,
    dim: int,
    metric: Metric = "ip",
    opq_dim: int | None = None,
    dtype: DType = "fp32",
    normalize: bool = True,
    train_size: int | None = 1_000_000,
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
) -> Representation:
    """Instantiate a ``Representation`` sized to ``byte_budget`` bytes per document row.

    Invariant: returns a ``Representation`` with ``int(rep.bytes_per_row) <= byte_budget``.
    """
    if byte_budget < 1 or dim < 1:
        raise ValueError("byte_budget and dim must be positive integers")
    if name == "pq":
        if byte_budget > dim or dim % byte_budget != 0:
            raise ValueError(f"PQ byte_budget={byte_budget} must divide dim={dim}")
        return PQRepresentation(
            m_subvectors=byte_budget,
            n_bits=8,
            metric=metric,
            opq_dim=None,
            dtype=dtype,
            train_size=train_size,
            batch_size=batch_size,
            seed=seed,
        )
    if name == "opq":
        target_dim = dim if opq_dim is None else opq_dim
        if byte_budget > target_dim or target_dim % byte_budget != 0:
            raise ValueError(
                f"OPQ byte_budget={byte_budget} must divide opq_dim={target_dim}"
            )
        return PQRepresentation(
            m_subvectors=byte_budget,
            n_bits=8,
            metric=metric,
            opq_dim=target_dim,
            dtype=dtype,
            train_size=train_size,
            batch_size=batch_size,
            seed=seed,
        )
    if name in ("pca_tiptoe", "pca"):
        if metric != "ip":
            raise ValueError("PCATiptoeRepresentation supports only metric='ip'")
        return PCATiptoeRepresentation.from_byte_budget(
            byte_budget,
            max_dim=dim,
            dtype=dtype,
            normalize=normalize,
            train_size=train_size,
            batch_size=batch_size,
            seed=seed,
        )
    raise ValueError(
        f"unknown representation {name!r}; expected one of {REPRESENTATIONS}"
    )


def _rank_from_scores(
    scores: np.ndarray, doc_ids: Sequence[str], query_ids: Sequence[str], top_k: int
) -> tuple[dict[str, list[dict[str, Any]]], np.ndarray]:
    k = min(top_k, len(doc_ids))
    runs: dict[str, list[dict[str, Any]]] = {}
    top_pos = np.empty((len(query_ids), k), dtype=np.int64)
    for qi, qid in enumerate(query_ids):
        row = scores[qi]
        order = top_k_indices(row, k)
        top_pos[qi] = order
        runs[qid] = positions_to_run(order, row[order], doc_ids)
    return runs, top_pos


def evaluate_representation(
    repr_obj: Representation,
    vectors: np.ndarray,
    queries: np.ndarray,
    qrels: Mapping[str, Mapping[str, int]],
    *,
    doc_ids: Sequence[str] | None = None,
    query_ids: Sequence[str] | None = None,
    top_k: int = 100,
    metrics: Sequence[str] | None = None,
    fit: bool = True,
    encoded: np.ndarray | None = None,
    query_batch_size: int = QUERY_BATCH_SIZE,
) -> dict[str, Any]:
    """Fit (if ``fit=True``), encode, exhaustively score in query batches, and evaluate ``repr_obj``.

    Invariant: uses only public ``Representation`` protocol methods and ``compute_retrieval_metrics``.
    """
    if query_batch_size < 1:
        raise ValueError("query_batch_size must be positive")
    x, q, docs, qids = prepare_eval_arrays(vectors, queries, doc_ids, query_ids)
    if fit:
        repr_obj.fit(x)
    encoded_rows = repr_obj.encode(x) if encoded is None else encoded
    k = min(top_k, len(docs))
    runs: dict[str, list[dict[str, Any]]] = {}
    top_pos = np.empty((len(qids), k), dtype=np.int64)
    for start in range(0, len(q), query_batch_size):
        q_batch = q[start : start + query_batch_size]
        batch_scores = repr_obj.score(repr_obj.query(q_batch), encoded_rows)
        batch_scores = batch_scores[None, :] if batch_scores.ndim == 1 else batch_scores
        batch_qids = qids[start : start + len(q_batch)]
        batch_runs, batch_pos = _rank_from_scores(batch_scores, docs, batch_qids, top_k)
        runs.update(batch_runs)
        top_pos[start : start + len(q_batch)] = batch_pos
    names = list(DEFAULT_METRICS if metrics is None else metrics)
    aggregate, per_query = compute_retrieval_metrics(
        judged_qrels(qrels, qids), runs, names
    )
    return {
        "bytes_per_row": int(repr_obj.bytes_per_row),
        "client_state_bytes": int(repr_obj.client_state_bytes),
        "encoded_shape": list(encoded_rows.shape),
        "metrics": aggregate,
        "per_query": per_query,
        "top_positions": top_pos,
    }


def run_representation_experiment(
    vectors: np.ndarray,
    queries: np.ndarray,
    qrels: Mapping[str, Mapping[str, int]],
    *,
    budgets: Sequence[int] = DEFAULT_BYTE_BUDGETS,
    representations: Sequence[str] = ("pq", "pca_tiptoe"),
    metric: Metric = "ip",
    opq_dim: int | None = None,
    dtype: DType = "fp32",
    normalize: bool = True,
    doc_ids: Sequence[str] | None = None,
    query_ids: Sequence[str] | None = None,
    top_k: int = 100,
    train_size: int | None = 1_000_000,
    batch_size: int = BATCH_SIZE,
    query_batch_size: int = QUERY_BATCH_SIZE,
    seed: int = 0,
    include_dense: bool = True,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run exhaustive representation comparison across ``representations`` and ``budgets``.

    Invariant: evaluates every ``(representation, budget)`` pair on identical corpus/query vectors.
    """
    x, q, docs, qids = prepare_eval_arrays(vectors, queries, doc_ids, query_ids)
    qrels = judged_qrels(qrels, qids)
    dim = int(x.shape[1])
    cache = StageCache(resolve_cache_dir(output_dir, cache_dir))
    x_fp, q_fp = array_fingerprint(x), array_fingerprint(q)
    eval_fp = eval_fingerprint(qrels, docs, qids)
    eff_train = int(train_size or len(x))

    include_dense = bool(include_dense or ("dense" in representations))
    rows: list[dict[str, Any]] = []
    dense_top: np.ndarray | None = None
    if include_dense:
        dense_agg, dense_top = cached_dense_baseline(
            cache, q, x, qrels, docs, qids, fingerprints=(x_fp, q_fp, eval_fp), top_k=top_k, metric=metric,
            query_batch_size=query_batch_size, with_top=True,
        )  # fmt: skip
        rows.append(
            {
                "representation": "dense",
                "requested_budget_bytes": 4 * dim,
                "bytes_per_row": 4 * dim,
                "bits_per_dim": 32.0,
                "client_state_bytes": 0,
                "dtype": "fp32",
                "dense_top_k_overlap": 1.0,
                **dense_agg,
            }
        )

    def _get_pca_components() -> np.ndarray:
        def _build_pca() -> np.ndarray:
            components = (
                PCATiptoeRepresentation(
                    dim, train_size=train_size, batch_size=batch_size, seed=seed
                )
                .fit(x)
                .components
            )
            assert components is not None
            return components

        return cache.array(
            ("pca_components", x_fp, eff_train, seed),
            _build_pca,
        )

    for rep_name in (name for name in representations if name != "dense"):
        for budget in budgets:
            budget_int = int(budget)
            point_key = (
                "rep_point",
                x_fp,
                q_fp,
                eval_fp,
                rep_name,
                budget_int,
                metric,
                opq_dim,
                dtype,
                normalize,
                top_k,
                eff_train,
                seed,
                include_dense,
            )

            def _eval_rep_point(
                rep_name: str = rep_name,
                budget_int: int = budget_int,
            ) -> dict[str, Any]:
                rep = build_representation(
                    rep_name,
                    budget_int,
                    dim=dim,
                    metric=metric,
                    opq_dim=opq_dim,
                    dtype=dtype,
                    normalize=normalize,
                    train_size=train_size,
                    batch_size=batch_size,
                    seed=seed,
                )
                if isinstance(rep, PCATiptoeRepresentation):
                    rep.fit(x, components=_get_pca_components())
                    result = evaluate_representation(
                        rep,
                        x,
                        q,
                        qrels,
                        doc_ids=docs,
                        query_ids=qids,
                        top_k=top_k,
                        fit=False,
                        query_batch_size=query_batch_size,
                    )
                elif isinstance(rep, PQRepresentation):

                    def _build_rep_pq(
                        r: PQRepresentation = rep,
                    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, Any]:
                        r.fit(x)
                        assert r.codebooks is not None
                        return r.codebooks, r.projection, r.encode(x), r.int8_tables

                    codebooks, projection, encoded_codes, int8_tables = cache.fit_pq_cached(
                        x, x_fp, rep.m_subvectors, rep.n_bits, opq_dim=rep.opq_dim, dtype=rep.dtype,
                        train_size=eff_train, seed=rep.seed, build_fn=_build_rep_pq,
                    )  # fmt: skip
                    rep.raw_dim = dim
                    rep.codebooks = codebooks
                    rep.projection = projection
                    rep.int8_tables = int8_tables
                    result = evaluate_representation(
                        rep,
                        x,
                        q,
                        qrels,
                        doc_ids=docs,
                        query_ids=qids,
                        top_k=top_k,
                        fit=False,
                        encoded=encoded_codes,
                        query_batch_size=query_batch_size,
                    )
                else:
                    result = evaluate_representation(
                        rep,
                        x,
                        q,
                        qrels,
                        doc_ids=docs,
                        query_ids=qids,
                        top_k=top_k,
                        query_batch_size=query_batch_size,
                    )
                overlap = None
                if dense_top is not None:
                    k_eff = dense_top.shape[1]
                    overlap = float(
                        np.mean(
                            [
                                len(
                                    np.intersect1d(
                                        result["top_positions"][i], dense_top[i]
                                    )
                                )
                                / float(k_eff)
                                for i in range(len(qids))
                            ]
                        )
                    )
                return {
                    "representation": rep_name,
                    "requested_budget_bytes": budget_int,
                    "bytes_per_row": result["bytes_per_row"],
                    "bits_per_dim": 8.0 * result["bytes_per_row"] / float(dim),
                    "client_state_bytes": result["client_state_bytes"],
                    "dtype": dtype,
                    "dense_top_k_overlap": overlap,
                    **result["metrics"],
                }

            rows.append(cache.point(point_key, _eval_rep_point))

    summary = {
        "experiment": "exhaustive_representation",
        "documents": len(x),
        "queries": len(q),
        "dimension": dim,
        "metric": metric,
        "budgets": [int(b) for b in budgets],
        "representations": list(representations),
        "rows": rows,
    }
    write_experiment_output(output_dir, "representation", summary, rows)
    if output_dir is not None:
        plot_representation_grid(rows, Path(output_dir) / "representation.png")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the exhaustive representation experiment on prepared inputs.

    Invariant: writes ``representation.json``, ``representation.csv``, and ``representation.png`` under ``--output``.
    """
    if maybe_run_plot_only(argv, {"--plot-out": "representation.png"}, plot_representation_grid):
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_cli_args(parser)
    parser.add_argument(
        "--budgets", nargs="+", type=int, default=list(DEFAULT_BYTE_BUDGETS)
    )
    parser.add_argument(
        "--representations",
        nargs="+",
        choices=(*REPRESENTATIONS, "dense"),
        default=["pq", "pca_tiptoe"],
    )
    parser.add_argument(
        "--normalize", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--include-dense", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--dtypes", nargs="+", choices=("fp32", "fp16", "int8"), default=None,
        help="sweep each dtype (overrides --dtype) into --output/<dtype>/, merged into --output/representation.*; "
        "dense rows come from the first dtype only",
    )
    parser.add_argument("--plot-dir", type=Path, default=None, help="merged --dtypes plot dir (default: --output)")
    args = parser.parse_args(argv)
    if args.dtypes and args.output is None:
        parser.error("--dtypes requires --output")

    vectors, queries, qrels, doc_ids, query_ids = load_inputs(args.inputs)

    def _run(dtype: DType, representations: Sequence[str], include_dense: bool, output: Path | None) -> None:
        run_representation_experiment(
            vectors, queries, qrels, budgets=args.budgets, representations=representations, metric=args.metric,
            opq_dim=args.opq_dim, dtype=dtype, normalize=args.normalize, doc_ids=doc_ids, query_ids=query_ids,
            top_k=args.top_k, train_size=args.train_size, batch_size=args.batch_size,
            query_batch_size=args.query_batch_size, seed=args.seed, include_dense=include_dense, output_dir=output,
            cache_dir=args.cache_dir,
        )  # fmt: skip

    if not args.dtypes:
        _run(args.dtype, args.representations, args.include_dense, args.output)
        return 0
    no_dense = [rep for rep in args.representations if rep != "dense"]
    parts = [args.output / dtype for dtype in args.dtypes]
    for i, (dtype, part) in enumerate(zip(args.dtypes, parts)):
        _run(dtype, no_dense if i else args.representations, args.include_dense and not i, part)
    rows = merge_experiment_outputs(args.output, "representation", parts, "representation", dtypes=list(args.dtypes))
    plot_representation_grid(rows, (args.plot_dir or args.output) / "representation.png")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
