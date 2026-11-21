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

"""Payload experiment: MRR vs retrieved ciphertexts frontier under client-state budgets."""

from __future__ import annotations

import argparse
import gc
import math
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
    budget_row,
    cached_dense_baseline,
    corpus_array,
    index_config,
    maybe_run_plot_only,
    pareto_frontier,
    prepare_eval_arrays,
    relevant_positions_from_qrels,
    write_experiment_output,
)
from experiments.plots import plot_payload_grid
from palette.clustering import ClusterLayout, _clear_color_caches
from palette.config import Coloring, DType, Metric
from palette.indexer import build_index
from palette.math import BATCH_SIZE, QUERY_BATCH_SIZE, torch_array
from palette.metrics.bytes import (
    DEFAULT_ALPHA,
    DEFAULT_RHO,
    GeometryPlan,
    InfeasibleGeometry,
    alpha_grid,
    alpha_min,
    compute_index_costs,
    flatten_pir_costs,
    plan_geometry,
)
from palette.metrics.reach import PreparedReach, mean_reach
from palette.metrics.retrieval import (
    DEFAULT_METRICS,
    PreparedRetrievalEval,
    evaluate_search_positions,
    judged_qrels,
    prepare_retrieval_eval,
)
from palette.metrics.server_work import (
    RING_DEGREE,
    positive_float,
    reinspire_orig_row_u16,
)
from palette.pack import row_bytes
from palette.prepare import load_inputs
from palette.representations.pq import Int8Tables, pq_encode
from palette.search import PreparedSearch, search

DEFAULT_BUDGETS_MIB = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_BYTES_PER_DOC = (48, 96)
DEFAULT_HEADLINE_METRIC = "RR@100"


def evaluate_payload_point(
    vectors: np.ndarray,
    queries: np.ndarray,
    qrels: Mapping[str, Mapping[str, int]],
    *,
    n_clusters: int,
    max_cluster_size: int,
    n_probe: int,
    m_subvectors: int,
    n_bits: int = 8,
    coloring: Coloring = "localsearch",
    opq_dim: int | None = None,
    dtype: DType = "fp32",
    metric: Metric = "ip",
    doc_ids: Sequence[str] | None = None,
    query_ids: Sequence[str] | None = None,
    top_k: int = 100,
    train_size: int | None = 1_000_000,
    batch_size: int = BATCH_SIZE,
    query_batch_size: int = QUERY_BATCH_SIZE,
    seed: int = 0,
    layout: ClusterLayout | None = None,
    pq: tuple[np.ndarray, np.ndarray | None, np.ndarray, Int8Tables | None]
    | None = None,
    prepared: tuple[np.ndarray, np.ndarray, list[str], list[str]] | None = None,
    rel_positions: Sequence[set[int] | Sequence[int]] | None = None,
    judged: Mapping[str, Mapping[str, int]] | None = None,
    centroid_codes: np.ndarray | None = None,
    prepared_search: PreparedSearch | None = None,
    prepared_eval: PreparedRetrievalEval | None = None,
    prepared_reach: PreparedReach | None = None,
) -> dict[str, Any]:
    """Build a Palette ``Index`` and measure retrieval accuracy vs retrieved ciphertexts.

    Invariant: returns ``ciphertext_count``, ``payload_bytes``, ``client_state_bytes``, ``reach``, and ``MRR100``.
    Optional ``prepared``, ``rel_positions``, ``judged``, ``centroid_codes``, ``prepared_search``,
    ``prepared_eval``, and ``prepared_reach`` reuse sweep/cell-hoisted state without rebuilding ID maps or
    re-uploading GPU cell/code tables on every ``alpha`` point.
    """
    x, q, docs, qids = (
        prepared
        if prepared is not None
        else prepare_eval_arrays(vectors, queries, doc_ids, query_ids)
    )

    cfg = index_config(
        metric=metric,
        n_clusters=n_clusters,
        max_cluster_size=max_cluster_size,
        n_probe=n_probe,
        coloring=coloring,
        m_subvectors=m_subvectors,
        n_bits=n_bits,
        train_size=train_size or len(x),
        opq_dim=opq_dim,
        dtype=dtype,
        seed=seed,
    )
    index = build_index(
        x,
        cfg,
        compute_batch_size=batch_size,
        layout=layout,
        pq=pq,
        centroid_codes=centroid_codes,
    )
    costs = compute_index_costs(index, n_probe=n_probe)
    results = search(
        index,
        q,
        top_k=top_k,
        n_probe=n_probe,
        batch_size=query_batch_size,
        prepared=prepared_search,
    )
    assert isinstance(results, list)
    selected_by_q = [res.cells for res in results]
    positions_by_q = [res.positions for res in results]

    if prepared_reach is not None:
        reach_val = float(prepared_reach.mean_reach(selected_by_q) or 0.0)
    else:
        rel_pos = (
            rel_positions
            if rel_positions is not None
            else relevant_positions_from_qrels(qrels, docs, qids)
        )
        reach_val = float(
            mean_reach(index.cells, selected_by_q, rel_pos, index.n_members) or 0.0
        )
    eval_ctx = (
        prepared_eval
        if prepared_eval is not None
        else prepare_retrieval_eval(
            judged if judged is not None else judged_qrels(qrels, qids),
            docs,
            qids,
            DEFAULT_METRICS,
        )
    )
    aggregate, _ = evaluate_search_positions(
        eval_ctx, positions_by_q, include_per_query=False
    )
    b_bytes = row_bytes(1, m_subvectors, n_bits)
    n_queries = int(costs["n_queries"])
    payload_bytes = n_queries * index.h_eff * b_bytes
    pir = flatten_pir_costs(costs)
    return {
        "K": index.n_cells,
        "P": n_queries,
        "H": cfg.max_cluster_size,
        "H_eff": index.h_eff,
        "B": b_bytes,
        "m_subvectors": m_subvectors,
        "n_bits": n_bits,
        "coloring": coloring,
        "dtype": dtype,
        "opq_dim": opq_dim,
        "payload_bytes": payload_bytes,
        "payload_KiB": payload_bytes / 1024.0,
        # ReInsPIRe packs the P routed rows' LWE outputs continuously into degree-2048 RLWE responses.
        "ciphertexts_per_color": math.ceil(
            reinspire_orig_row_u16(row_bytes(index.h_eff, m_subvectors, n_bits)) / RING_DEGREE
        ),
        "ciphertext_count": pir["reinspire_response_ciphertexts"],
        "client_state_bytes": costs["client_state_bytes"],
        "reach": reach_val,
        "MRR100": aggregate["RR@100"],
        **aggregate,
        "reinspire_total_bytes": pir.get("reinspire_total_communication_bytes"),
    }


_EMPTY_PAYLOAD_METRICS = (
    "payload_bytes",
    "payload_KiB",
    "ciphertexts_per_color",
    "ciphertext_count",
    "client_state_bytes",
    "reach",
    "MRR100",
    *DEFAULT_METRICS,
    "reinspire_total_bytes",
)


def run_payload_experiment(
    vectors: np.ndarray,
    queries: np.ndarray,
    qrels: Mapping[str, Mapping[str, int]],
    *,
    points: Sequence[Mapping[str, Any]] | None = None,
    budgets_mib: Sequence[float] = DEFAULT_BUDGETS_MIB,
    bytes_per_doc: Sequence[int] = DEFAULT_BYTES_PER_DOC,
    alphas: Sequence[float] | None = None,
    rho: float = DEFAULT_RHO,
    headline_metric: str = DEFAULT_HEADLINE_METRIC,
    opq_dim: int | None = None,
    dtype: DType = "fp32",
    doc_ids: Sequence[str] | None = None,
    query_ids: Sequence[str] | None = None,
    top_k: int = 100,
    metric: Metric = "ip",
    train_size: int | None = 1_000_000,
    batch_size: int = BATCH_SIZE,
    query_batch_size: int = QUERY_BATCH_SIZE,
    seed: int = 0,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    kmeans_train_size: int | None = None,
    prepared: tuple[np.ndarray, np.ndarray, list[str], list[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate a payload ``(Γ, B, α)`` grid or explicit ``points`` and compute the MRR vs ciphertext frontier.

    Invariant: evaluates every grid/point configuration, records infeasible budgets cleanly, and attaches ``dense_MRR100`` and ``frontier``.
    ``alphas=None`` sweeps each ``(Γ, B)`` cell's feasible ``alpha_grid`` (``ALPHA_GRID = {0.25, ..., 64}``); explicit
    ``alphas`` are swept as given, recording ``α < sqrt(ρN)/K`` as infeasible rows. Disk-backed StageCaches drop their
    in-memory entries after each ``(Γ, B)`` cell so host RAM holds at most one cell's layout and PQ table.
    """
    prepared_inputs = (
        prepared
        if prepared is not None
        else prepare_eval_arrays(vectors, queries, doc_ids, query_ids)
    )
    x, q, docs, qids = prepared_inputs
    judged = judged_qrels(qrels, qids)
    dim = int(x.shape[1])
    if points is None:
        target_dim = dim if opq_dim is None else int(opq_dim)
        for b_val in bytes_per_doc:
            b_int = int(b_val)
            if b_int < 1 or target_dim < 1 or target_dim % b_int != 0:
                raise ValueError(
                    f"bytes_per_doc={b_int} must be positive and divide effective dimension {target_dim}"
                )
        if alphas is not None:
            alphas = [positive_float("alphas values", a) for a in alphas]

    rel_positions = relevant_positions_from_qrels(judged, docs, qids)
    prepared_eval = prepare_retrieval_eval(judged, docs, qids, DEFAULT_METRICS)
    cache = StageCache(resolve_cache_dir(output_dir, cache_dir))
    x_fp, q_fp = array_fingerprint(x), array_fingerprint(q)
    eval_fp = eval_fingerprint(judged, docs, qids)
    cell_state: dict[str, Any] = {}

    dense_agg, _ = cached_dense_baseline(cache, q, x, judged, docs, qids, fingerprints=(x_fp, q_fp, eval_fp),
                                         top_k=top_k, metric=metric, query_batch_size=query_batch_size)  # fmt: skip

    def _eval_cached_point(
        *,
        n_clusters: int,
        max_cluster_size: int,
        n_probe: int,
        m_subvectors: int,
        n_bits: int = 8,
        coloring: Coloring = "localsearch",
        pt_opq_dim: int | None = opq_dim,
        pt_dtype: DType = dtype,
        pt_train_size: int | None = train_size,
        pt_batch_size: int = batch_size,
        pt_query_batch_size: int = query_batch_size,
        pt_seed: int = seed,
    ) -> dict[str, Any]:
        eff_train = int(pt_train_size or len(x))
        point_key = (
            "payload_point",
            x_fp,
            q_fp,
            eval_fp,
            n_clusters,
            max_cluster_size,
            n_probe,
            m_subvectors,
            n_bits,
            coloring,
            pt_opq_dim,
            pt_dtype,
            metric,
            top_k,
            eff_train,
            pt_seed,
            *(() if kmeans_train_size is None or kmeans_train_size >= len(x) else (("kmeans_train", kmeans_train_size),)),
        )

        def _eval_point() -> dict[str, Any]:
            layout = cache.cluster_layout(
                x,
                x_fp,
                index_config(
                    metric=metric,
                    n_clusters=n_clusters,
                    max_cluster_size=max_cluster_size,
                    n_probe=n_probe,
                    coloring=coloring,
                    m_subvectors=m_subvectors,
                    n_bits=n_bits,
                    train_size=eff_train,
                    opq_dim=pt_opq_dim,
                    dtype=pt_dtype,
                    seed=pt_seed,
                ),
                batch_size=pt_batch_size,
                kmeans_train_size=kmeans_train_size,
            )

            codebooks, projection, codes, int8_tables = cache.fit_pq_cached(
                x, x_fp, m_subvectors, n_bits, opq_dim=pt_opq_dim, dtype=pt_dtype, train_size=eff_train,
                seed=pt_seed, batch_size=pt_batch_size,
            )  # fmt: skip
            assert codes is not None
            cell_key = (
                n_clusters,
                max_cluster_size,
                m_subvectors,
                n_bits,
                pt_opq_dim,
                pt_dtype,
                eff_train,
                pt_seed,
            )
            if cell_state.get("key") != cell_key:
                cell_state.clear()
                centroid_codes = pq_encode(
                    layout.centroids,
                    codebooks,
                    projection=projection,
                    n_bits=n_bits,
                    batch_size=pt_batch_size,
                )
                prepared_reach = PreparedReach(
                    layout.cells, rel_positions, layout.n_members
                )
                prepared_search = PreparedSearch.from_arrays(
                    cells=layout.cells,
                    codes=codes,
                    centroid_codes=centroid_codes,
                    n_codewords=int(codebooks.shape[1]),
                    colors=layout.colors,
                )
                cell_state.update(
                    key=cell_key,
                    centroid_codes=centroid_codes,
                    prepared_reach=prepared_reach,
                    prepared_search=prepared_search,
                )
            else:
                centroid_codes = cell_state["centroid_codes"]
                prepared_reach = cell_state["prepared_reach"]
                prepared_search = cell_state["prepared_search"].with_colors(
                    layout.colors
                )
                cell_state["prepared_search"] = prepared_search
            return evaluate_payload_point(
                x,
                q,
                judged,
                n_clusters=n_clusters,
                max_cluster_size=max_cluster_size,
                n_probe=n_probe,
                m_subvectors=m_subvectors,
                n_bits=n_bits,
                coloring=coloring,
                opq_dim=pt_opq_dim,
                dtype=pt_dtype,
                metric=metric,
                doc_ids=docs,
                query_ids=qids,
                top_k=top_k,
                train_size=eff_train,
                batch_size=pt_batch_size,
                query_batch_size=pt_query_batch_size,
                seed=pt_seed,
                layout=layout,
                pq=(codebooks, projection, codes, int8_tables),
                prepared=prepared_inputs,
                centroid_codes=centroid_codes,
                prepared_search=prepared_search,
                prepared_eval=prepared_eval,
                prepared_reach=prepared_reach,
            )

        return dict(cache.point(point_key, _eval_point))

    def _release_cell_cache() -> None:
        had_cell_state = bool(cell_state)
        cell_state.clear()
        _clear_color_caches()
        cache.release_if_disk()  # an in-memory cache has nowhere to reload from
        if had_cell_state and cache.cache_dir is None:
            gc.collect()

    rows: list[dict[str, Any]] = []
    try:
        if points is not None:
            def _spec_cell(s: Mapping[str, Any]) -> tuple[Any, ...]:
                return (
                    int(s["n_clusters"]),
                    int(s["max_cluster_size"]),
                    int(s["m_subvectors"]),
                    int(s.get("n_bits", 8)),
                    s.get("opq_dim", opq_dim),
                    s.get("dtype", dtype),
                    int(s.get("train_size", train_size) or len(x)),
                    int(s.get("seed", seed)),
                )

            for i, spec in enumerate(points):
                row = _eval_cached_point(
                    n_clusters=int(spec["n_clusters"]),
                    max_cluster_size=int(spec["max_cluster_size"]),
                    n_probe=int(spec["n_probe"]),
                    m_subvectors=int(spec["m_subvectors"]),
                    n_bits=int(spec.get("n_bits", 8)),
                    coloring=spec.get("coloring", "localsearch"),
                    pt_opq_dim=spec.get("opq_dim", opq_dim),
                    pt_dtype=spec.get("dtype", dtype),
                    pt_train_size=spec.get("train_size", train_size),
                    pt_batch_size=int(spec.get("batch_size", batch_size)),
                    pt_query_batch_size=int(spec.get("query_batch_size", query_batch_size)),
                    pt_seed=int(spec.get("seed", seed)),
                )
                row["dense_MRR100"] = dense_agg["RR@100"]
                rows.append(row)
                if i + 1 == len(points) or _spec_cell(points[i + 1]) != _spec_cell(spec):
                    _release_cell_cache()
        else:
            eff_train = int(train_size or len(x))
            n_docs = len(x)

            def _plan(budget_bytes: int, b_int: int, alpha: float) -> GeometryPlan:
                return plan_geometry(
                    n_docs,
                    dim,
                    budget_bytes,
                    b_int,
                    alpha=alpha,
                    rho=rho,
                    opq_dim=opq_dim,
                    dtype=dtype,
                    n_train=eff_train,
                )

            def _infeasible(
                budget_f: float, budget_bytes: int, b_int: int, alpha: float | None, reason: str
            ) -> dict[str, Any]:
                return budget_row(
                    budget_f,
                    budget_bytes,
                    {
                        "B": b_int,
                        "alpha": alpha,
                        "alpha_hat": None,
                        "rho": rho,
                        **dict.fromkeys(("K", "P", "H", "H_eff"), None),
                        "m_subvectors": b_int,
                        "n_bits": 8,
                        "coloring": None,
                        "dtype": dtype,
                        "opq_dim": opq_dim,
                        **dict.fromkeys(_EMPTY_PAYLOAD_METRICS, None),
                        "dense_MRR100": dense_agg["RR@100"],
                    },
                    reason=reason,
                )

            def _evaluate(
                budget_f: float, budget_bytes: int, b_int: int, plan: GeometryPlan
            ) -> dict[str, Any]:
                base_row = _eval_cached_point(
                    n_clusters=plan.n_clusters,
                    max_cluster_size=plan.max_cluster_size,
                    n_probe=plan.n_probe,
                    m_subvectors=b_int,
                    coloring=plan.coloring,
                )
                assert int(base_row["client_state_bytes"]) <= budget_bytes
                return budget_row(
                    budget_f,
                    budget_bytes,
                    {
                        "B": b_int,
                        "alpha": plan.alpha,
                        "alpha_hat": plan.alpha_hat,
                        "rho": rho,
                        **base_row,
                        "dense_MRR100": dense_agg["RR@100"],
                    },
                )

            for budget_mib in budgets_mib:
                budget_f = float(budget_mib)
                budget_bytes = round(budget_f * (1 << 20))
                for b_val in bytes_per_doc:
                    b_int = int(b_val)
                    try:
                        k = _plan(budget_bytes, b_int, DEFAULT_ALPHA).n_clusters
                    except InfeasibleGeometry as exc:
                        for a in (None,) if alphas is None else alphas:
                            rows.append(
                                _infeasible(budget_f, budget_bytes, b_int, None if a is None else float(a), str(exc))
                            )
                        _release_cell_cache()
                        continue
                    grid = (
                        alpha_grid(n_docs, k, rho=rho)
                        if alphas is None
                        else [float(a) for a in alphas]
                    )
                    cell: list[dict[str, Any]] = []
                    for alpha in grid:
                        try:
                            plan = _plan(budget_bytes, b_int, alpha)
                        except InfeasibleGeometry as exc:
                            cell.append(_infeasible(budget_f, budget_bytes, b_int, alpha, str(exc)))
                            continue
                        if not plan.alpha_feasible:
                            cell.append(
                                _infeasible(
                                    budget_f,
                                    budget_bytes,
                                    b_int,
                                    alpha,
                                    f"alpha={alpha:g} < sqrt(rho*N)/K={alpha_min(n_docs, k, rho=rho):.4g}",
                                )
                            )
                            continue
                        cell.append(_evaluate(budget_f, budget_bytes, b_int, plan))
                    rows.extend(cell)
                    _release_cell_cache()
    finally:
        cell_state.clear()
        _clear_color_caches()

    frontier = pareto_frontier(rows, x_key="ciphertext_count", y_key=headline_metric)
    result = {
        "experiment": "payload_accuracy",
        "documents": len(x),
        "queries": len(q),
        "dense_metrics": dense_agg,
        "rows": rows,
        "frontier": frontier,
    }
    if kmeans_train_size is not None:
        result["kmeans_train_size"] = kmeans_train_size
    write_experiment_output(output_dir, "payload", result, rows)
    if output_dir is not None:
        plot_payload_grid(result, Path(output_dir) / "payload.png")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for evaluating payload frontier points from prepared inputs.

    Invariant: writes ``payload.json``, ``payload.csv``, and ``payload.png`` under ``--output``.
    """
    if maybe_run_plot_only(argv, {"--plot-out": "payload.png"}, plot_payload_grid):
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_cli_args(parser)
    parser.add_argument(
        "--budgets-mib", nargs="+", type=float, default=list(DEFAULT_BUDGETS_MIB)
    )
    parser.add_argument(
        "--bytes-per-doc", nargs="+", type=int, default=list(DEFAULT_BYTES_PER_DOC)
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=None,
        help="candidate factors α (default: each cell's feasible alpha_grid)",
    )
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO, help="capacity expansion ρ (default: %(default)s)")
    parser.add_argument(
        "--headline-metric",
        default=DEFAULT_HEADLINE_METRIC,
        help="metric maximized on the Pareto frontier (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kmeans-train-size", type=int, default=None, help="K-means training rows (default: all)")
    args = parser.parse_args(argv)

    vectors, queries, qrels, doc_ids, query_ids = load_inputs(args.inputs)
    prepared = (
        corpus_array(vectors),
        torch_array(queries, dtype=np.float32),
        doc_ids,
        query_ids,
    )
    run_payload_experiment(
        vectors,
        queries,
        qrels,
        budgets_mib=args.budgets_mib,
        bytes_per_doc=args.bytes_per_doc,
        alphas=args.alphas,
        rho=args.rho,
        headline_metric=args.headline_metric,
        opq_dim=args.opq_dim,
        dtype=args.dtype,
        doc_ids=doc_ids,
        query_ids=query_ids,
        top_k=args.top_k,
        metric=args.metric,
        train_size=args.train_size,
        batch_size=args.batch_size,
        query_batch_size=args.query_batch_size,
        seed=args.seed,
        output_dir=args.output,
        cache_dir=args.cache_dir,
        kmeans_train_size=args.kmeans_train_size,
        prepared=prepared,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
