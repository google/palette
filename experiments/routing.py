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

"""Routing sweep over n_probe x coloring ('off', 'equitable', 'localsearch') and centroid compression."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from experiments.cache import StageCache, array_fingerprint, resolve_cache_dir
from experiments.helpers import (
    add_common_cli_args,
    budget_row,
    corpus_array,
    index_config,
    maybe_run_plot_only,
    merge_experiment_outputs,
    opt_int,
    relevant_positions_from_qrels,
    write_experiment_output,
)
from experiments.plots import plot_routing_diagnostics, plot_routing_reach
from palette.clustering import ClusterLayout, build_clusters
from palette.config import Coloring, DType, Metric
from palette.math import BATCH_SIZE, QUERY_BATCH_SIZE, metric_scores, torch_array
from palette.metrics.bytes import (
    DEFAULT_ALPHA,
    DEFAULT_RHO,
    InfeasibleGeometry,
    alpha_min,
    choose_h,
    choose_k,
    choose_p,
    client_state_bytes,
    realized_alpha,
)
from palette.metrics.reach import PreparedReach, query_reaches
from palette.metrics.retrieval import validate_eval_inputs
from palette.metrics.server_work import positive_float
from palette.prepare import load_inputs
from palette.representations.pq import (
    fit_pq,
    pq_adc_scores,
    pq_encode,
    pq_lut,
)
from palette.search import route_scores

DEFAULT_PROBES = (1, 2, 4, 8, 16, 32)
COLORING_MODES: tuple[Coloring, ...] = ("off", "equitable", "localsearch")
_ROUTING_METRICS = (
    "reach",
    "any_gold",
    "unique_candidates",
    "candidate_slots",
    "routing_state_bytes",
)


def _centroid_compression(m_subvectors: int | None) -> str:
    return "fp32" if m_subvectors is None else f"pq{m_subvectors}"


def _compute_centroid_scores(
    x: np.ndarray,
    q: np.ndarray,
    centroids: np.ndarray,
    *,
    metric: Metric,
    m_subvectors: int | None,
    opq_dim: int | None,
    dtype: DType,
    train_size: int | None = 1_000_000,
    batch_size: int = BATCH_SIZE,
    query_batch_size: int = QUERY_BATCH_SIZE,
    seed: int = 0,
    pq: tuple[np.ndarray, np.ndarray | None] | None = None,
    lut: np.ndarray | None = None,
) -> np.ndarray:
    if m_subvectors is None:
        return metric_scores(q, centroids, metric=metric, batch_size=query_batch_size)
    codebooks, projection = (
        pq
        if pq is not None
        else fit_pq(
            x,
            m_subvectors,
            8,
            opq_dim=opq_dim,
            train_size=train_size,
            dtype=dtype,
            batch_size=batch_size,
            seed=seed,
        )
    )
    centroid_codes = pq_encode(
        centroids,
        codebooks,
        projection=projection,
        n_bits=8,
        batch_size=batch_size,
    )
    table = (
        lut
        if lut is not None
        else pq_lut(
            q, codebooks, metric=metric, projection=projection, batch_size=batch_size
        )
    )
    scores = pq_adc_scores(table, centroid_codes, batch_size=query_batch_size)
    return scores[None, :] if scores.ndim == 1 else scores


def _mean_unique_candidates(cells: np.ndarray, selected_by_q: np.ndarray) -> float:
    sel_2d = np.atleast_2d(selected_by_q)
    n_q = len(sel_2d)
    if n_q == 0:
        return 0.0
    width = int(sel_2d.shape[1]) * int(cells.shape[1])
    if width <= 1:
        return float(width)
    counts = np.empty(n_q, dtype=np.int64)
    q_chunk = max(1, (16 << 20) // max(1, 4 * width))
    for a in range(0, n_q, q_chunk):
        sub = cells[sel_2d[a : a + q_chunk]].reshape(-1, width)
        if not sub.flags.writeable:
            sub = sub.copy()
        sub.sort(axis=1)
        counts[a : a + len(sub)] = 1 + np.count_nonzero(
            sub[:, 1:] != sub[:, :-1], axis=1
        )
    return float(counts.mean())


def evaluate_routing_point(
    vectors: np.ndarray,
    queries: np.ndarray,
    relevant_positions: Sequence[set[int] | Sequence[int]],
    *,
    n_clusters: int,
    max_cluster_size: int,
    n_probe: int,
    coloring: Coloring = "localsearch",
    m_subvectors: int | None = None,
    opq_dim: int | None = None,
    dtype: DType = "fp32",
    metric: Metric = "ip",
    train_size: int | None = 1_000_000,
    batch_size: int = BATCH_SIZE,
    query_batch_size: int = QUERY_BATCH_SIZE,
    seed: int = 0,
    layout: ClusterLayout | None = None,
    base_layout: ClusterLayout | None = None,
    precomputed_scores: np.ndarray | None = None,
    pq: tuple[np.ndarray, np.ndarray | None] | None = None,
    lut: np.ndarray | None = None,
    prepared_reach: PreparedReach | None = None,
) -> dict[str, Any]:
    """Build cluster layout and evaluate routing reach for one ``(n_probe, coloring)`` configuration.

    Invariant: returns ``reach``, ``unique_candidates``, ``any_gold``, and ``routing_state_bytes``.
    """
    validate_eval_inputs(vectors, queries)
    x, q = (
        corpus_array(vectors),
        torch_array(queries, dtype=np.float32),
    )
    if len(q) != len(relevant_positions):
        raise ValueError("queries and relevant_positions must have the same length")
    if layout is None:
        if coloring == "off" and base_layout is not None and base_layout.colors is None:
            layout = base_layout
        else:
            cfg = index_config(
                metric=metric,
                n_clusters=n_clusters,
                max_cluster_size=max_cluster_size,
                n_probe=n_probe,
                coloring=coloring,
                m_subvectors=m_subvectors or min(32, x.shape[1]),
                opq_dim=opq_dim,
                dtype=dtype,
                train_size=train_size or len(x),
                seed=seed,
            )
            layout = build_clusters(
                x, cfg, batch_size=batch_size, base_layout=base_layout
            )
    all_scores = (
        precomputed_scores
        if precomputed_scores is not None
        else _compute_centroid_scores(
            x,
            q,
            layout.centroids,
            metric=metric,
            m_subvectors=m_subvectors,
            opq_dim=opq_dim,
            dtype=dtype,
            train_size=train_size,
            batch_size=batch_size,
            query_batch_size=query_batch_size,
            seed=seed,
            pq=pq,
            lut=lut,
        )
    )

    selected_by_q = route_scores(all_scores, n_probe, layout.colors)
    reaches = (
        prepared_reach.query_reaches(selected_by_q)
        if prepared_reach is not None
        else query_reaches(
            layout.cells, selected_by_q, relevant_positions, layout.n_members
        )
    )
    unique_cands_mean = _mean_unique_candidates(layout.cells, selected_by_q)
    reach_val = float(np.mean(reaches)) if reaches else 0.0
    k_cells, h_eff = (int(v) for v in layout.cells.shape)
    return {
        "n_clusters": k_cells,
        "max_cluster_size": int(max_cluster_size),
        "H_eff": h_eff,
        "n_probe": int(n_probe),
        "coloring": coloring,
        "centroid_compression": _centroid_compression(m_subvectors),
        "seed": int(seed),
        "reach": reach_val,
        "any_gold": float(np.mean([r > 0.0 for r in reaches])) if reaches else 0.0,
        "unique_candidates": unique_cands_mean,
        "candidate_slots": int(n_probe) * h_eff,
        "routing_state_bytes": client_state_bytes(
            k_cells,
            int(x.shape[1]),
            m_subvectors,
            opq_dim=opq_dim,
            dtype=dtype,
            colored=coloring != "off",
            n_train=train_size or len(x),
        ),
    }


def run_routing_sweep(
    vectors: np.ndarray,
    queries: np.ndarray,
    relevant_positions: Sequence[set[int] | Sequence[int]],
    *,
    n_probes: Sequence[int] = DEFAULT_PROBES,
    colorings: Sequence[Coloring] = COLORING_MODES,
    budgets_mib: Sequence[float] | None = None,
    alpha: float = DEFAULT_ALPHA,
    rho: float = DEFAULT_RHO,
    n_clusters: int | None = None,
    max_cluster_size: int | None = None,
    m_subvectors: int | None = None,
    opq_dim: int | None = None,
    dtype: DType = "fp32",
    metric: Metric = "ip",
    train_size: int | None = 1_000_000,
    top_k: int = 100,
    batch_size: int = BATCH_SIZE,
    query_batch_size: int = QUERY_BATCH_SIZE,
    seeds: Sequence[int] = (0,),
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Sweep ``n_probe x coloring`` across ``seeds`` (or ``budgets_mib x coloring`` at fixed candidate budget).

    Invariant: plans with the 1-hop helpers at candidate factor ``α`` (``S = P H ≈ α sqrt(ρ N)``) and ``H =
    choose_h(N, K, ρ)``. Evaluates ``len(n_probes) * len(colorings) * len(seeds)`` points with ``K = min(N, P
    floor(sqrt(ρ N) / α + 1/2))`` when ``budgets_mib is None``, or ``len(budgets_mib) * len(colorings) * len(seeds)``
    points with ``K = choose_k(Γ)`` and ``P = choose_p(N, K, α, ρ)`` otherwise (``n_clusters`` / ``max_cluster_size``
    override K / H). Every row records ``alpha``, ``rho``, the realized ``alpha_hat = P H / sqrt(ρ N)`` and
    ``alpha_feasible`` (budget mode: ``α >= sqrt(ρ N) / K``; probe mode: ``choose_p(N, K, α, ρ) == P``); clamped
    ``P = 1`` budget points are kept and flagged, not dropped. Disk-backed StageCaches drop their in-memory entries
    after each geometry/budget cell so host RAM holds at most one cell's layout and centroid score matrix.
    """
    alpha = positive_float("alpha", alpha)
    if top_k < 1:
        raise ValueError("top_k must be positive")
    validate_eval_inputs(vectors, queries)
    x, q = (
        corpus_array(vectors),
        torch_array(queries, dtype=np.float32),
    )
    if len(q) != len(relevant_positions):
        raise ValueError("queries and relevant_positions must have the same length")
    n_docs = len(x)
    choose_h(n_docs, 1, rho=rho)
    eff_train = int(train_size or n_docs)
    # Probe mode: K / P = sqrt(ρN) / α cells per probe (2535 at α = 1), so S = P H ≈ α sqrt(ρN).
    cells_per_probe = max(1, math.floor(math.sqrt(rho * n_docs) / alpha + 0.5))
    cache = StageCache(resolve_cache_dir(output_dir, cache_dir))
    x_fp, q_fp = array_fingerprint(x), array_fingerprint(q)
    rel_fp = [[int(v) for v in sorted(rel)] for rel in relevant_positions]
    luts_by_seed: dict[int, np.ndarray] = {}
    scores_by_layout: dict[tuple[int, int, int], np.ndarray] = {}
    reach_by_layout: dict[tuple[int, int, int], PreparedReach] = {}

    def _eval_point(
        k_val: int, h_val: int, p_int: int, coloring: Coloring, seed_int: int
    ) -> dict[str, Any]:
        layout = cache.cluster_layout(
            x,
            x_fp,
            index_config(
                metric=metric,
                n_clusters=k_val,
                max_cluster_size=h_val,
                n_probe=p_int,
                coloring=coloring,
                m_subvectors=m_subvectors or min(32, x.shape[1]),
                opq_dim=opq_dim,
                dtype=dtype,
                train_size=eff_train,
                seed=seed_int,
            ),
            batch_size=batch_size,
        )

        pq_pair: tuple[np.ndarray, np.ndarray | None] | None = None
        lut_arr: np.ndarray | None = None
        if m_subvectors is not None:

            codebooks, projection, _, _ = cache.fit_pq_cached(
                x, x_fp, m_subvectors, 8, opq_dim=opq_dim, dtype=dtype, train_size=eff_train, seed=seed_int,
                batch_size=batch_size, encode_corpus=False, kind_tag="centroid_pq",
            )  # fmt: skip
            pq_pair = (codebooks, projection)
            if seed_int not in luts_by_seed:
                luts_by_seed[seed_int] = pq_lut(
                    q,
                    codebooks,
                    metric=metric,
                    projection=projection,
                    batch_size=batch_size,
                )
            lut_arr = luts_by_seed[seed_int]

        s_key = (k_val, h_val, seed_int)
        if s_key not in scores_by_layout:
            scores_by_layout[s_key] = _compute_centroid_scores(
                x,
                q,
                layout.centroids,
                metric=metric,
                m_subvectors=m_subvectors,
                opq_dim=opq_dim,
                dtype=dtype,
                train_size=eff_train,
                batch_size=batch_size,
                query_batch_size=query_batch_size,
                seed=seed_int,
                pq=pq_pair,
                lut=lut_arr,
            )
        if s_key not in reach_by_layout:
            reach_by_layout[s_key] = PreparedReach(
                layout.cells, relevant_positions, layout.n_members
            )
        return evaluate_routing_point(
            x,
            q,
            relevant_positions,
            n_clusters=k_val,
            max_cluster_size=h_val,
            n_probe=p_int,
            coloring=coloring,
            m_subvectors=m_subvectors,
            opq_dim=opq_dim,
            dtype=dtype,
            metric=metric,
            train_size=eff_train,
            batch_size=batch_size,
            query_batch_size=query_batch_size,
            seed=seed_int,
            layout=layout,
            precomputed_scores=scores_by_layout[s_key],
            pq=pq_pair,
            lut=lut_arr,
            prepared_reach=reach_by_layout[s_key],
        )

    budget_list: Sequence[float | None] = (
        (None,) if budgets_mib is None else [float(b) for b in budgets_mib]
    )
    probe_list: Sequence[int | None] = (
        [int(p) for p in n_probes] if budgets_mib is None else (None,)
    )
    rows: list[dict[str, Any]] = []
    try:
        for budget_mib in budget_list:
            budget_bytes = (
                None if budget_mib is None else round(float(budget_mib) * (1 << 20))
            )
            for p_opt in probe_list:
                for coloring in colorings:
                    for seed in seeds:
                        seed_int = int(seed)
                        if budget_bytes is None:
                            assert p_opt is not None
                            p_int = int(p_opt)
                            k_val = (
                                int(n_clusters)
                                if n_clusters is not None
                                else min(n_docs, p_int * cells_per_probe)
                            )
                        else:
                            k_err: int | None = None
                            try:
                                k_val = (
                                    int(n_clusters)
                                    if n_clusters is not None
                                    else choose_k(
                                        n_docs,
                                        int(x.shape[1]),
                                        m_subvectors,
                                        budget_bytes,
                                        opq_dim=opq_dim,
                                        dtype=dtype,
                                        colored=True,
                                        n_train=eff_train,
                                    )
                                )
                                k_err = k_val
                                p_int = choose_p(n_docs, k_val, alpha, rho=rho)
                            except InfeasibleGeometry as exc:
                                rows.append(
                                    budget_row(
                                        budget_mib,  # type: ignore[arg-type]
                                        budget_bytes,
                                        {
                                            "n_clusters": k_err,
                                            "max_cluster_size": None,
                                            "H_eff": None,
                                            "n_probe": None,
                                            "coloring": coloring,
                                            "centroid_compression": _centroid_compression(
                                                m_subvectors
                                            ),
                                            "seed": seed_int,
                                            "alpha": alpha,
                                            "alpha_hat": None,
                                            "alpha_feasible": None,
                                            "rho": rho,
                                            **dict.fromkeys(_ROUTING_METRICS, None),
                                        },
                                        reason=str(exc),
                                    )
                                )
                                continue
                        h_val = (
                            int(max_cluster_size)
                            if max_cluster_size is not None
                            else choose_h(n_docs, k_val, rho=rho)
                        )

                        point_key = (
                            "routing_point",
                            x_fp,
                            q_fp,
                            rel_fp,
                            k_val,
                            h_val,
                            p_int,
                            coloring,
                            m_subvectors,
                            opq_dim,
                            dtype,
                            metric,
                            eff_train,
                            seed_int,
                        )

                        pt_row = {
                            **cache.point(
                                point_key,
                                partial(_eval_point, k_val, h_val, p_int, coloring, seed_int),
                            ),
                            "alpha": alpha,
                            "alpha_hat": realized_alpha(n_docs, p_int, h_val, rho=rho),
                            # Budget mode: D3 feasibility. Probe mode (P given): whether the 1-hop planner reproduces P from
                            # (K, α), which ignores the rounding of K = P round(sqrt(ρN) / α) at P = 1.
                            "alpha_feasible": (
                                alpha >= alpha_min(n_docs, k_val, rho=rho)
                                if budget_bytes is not None
                                else choose_p(n_docs, k_val, alpha, rho=rho) == p_int
                            ),
                            "rho": rho,
                        }
                        rows.append(
                            pt_row
                            if budget_bytes is None
                            else budget_row(budget_mib, budget_bytes, pt_row)  # type: ignore[arg-type]
                        )
                scores_by_layout.clear()
                reach_by_layout.clear()
                cache.release_if_disk()  # an in-memory cache has nowhere to reload from
    finally:
        scores_by_layout.clear()
        reach_by_layout.clear()
        luts_by_seed.clear()
    summary: dict[str, Any] = {
        "experiment": "routing_sweep",
        "documents": n_docs,
        "queries": len(queries),
        "n_probes": [int(p) for p in n_probes],
        "colorings": list(colorings),
        "seeds": [int(s) for s in seeds],
        "alpha": alpha,
        "rho": rho,
        "rows": rows,
    }
    if budgets_mib is not None:
        summary["budgets_mib"] = [float(b) for b in budgets_mib]
    write_experiment_output(output_dir, "routing", summary, rows)
    if output_dir is not None:
        out_d = Path(output_dir)
        geom_f = out_d / "geometry.csv"
        budget_f = out_d / "budget.csv"
        if geom_f.is_file() and budget_f.is_file():
            plot_routing_reach(out_d, out_path=out_d / "reach.png")
            plot_routing_diagnostics(geom_f, out_d / "routing_diagnostics.png")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running a routing sweep over prepared inputs.

    Invariant: writes ``routing.json`` and ``routing.csv`` under ``--output``.
    """
    def _plot(p: Path, out_reach: Path, out_diag: Path) -> None:
        plot_routing_reach(p, out_path=out_reach)
        plot_routing_diagnostics(p / "geometry.csv" if p.is_dir() and (p / "geometry.csv").exists() else p, out_diag)

    outputs = {"--reach-out": "reach.png", "--diag-out": "routing_diagnostics.png"}
    if maybe_run_plot_only(argv, outputs, _plot):
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_cli_args(parser)
    parser.add_argument("--n-probes", nargs="+", type=int, default=list(DEFAULT_PROBES))
    parser.add_argument(
        "--colorings", nargs="+", choices=COLORING_MODES, default=list(COLORING_MODES)
    )
    parser.add_argument("--budgets-mib", nargs="+", type=float, default=None)
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="candidate factor α: S = P H ≈ α sqrt(ρN) (default: %(default)s)",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=DEFAULT_RHO,
        help="capacity expansion ρ (default: %(default)s)",
    )
    parser.add_argument("--n-clusters", type=opt_int, default=None)
    parser.add_argument("--max-cluster-size", type=opt_int, default=None)
    parser.add_argument("--m-subvectors", type=opt_int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--mode", choices=("geometry", "budget", "both"), default=None,
        help="sweep each --m-subvectors-list B into --output/<sweep>/B_<B>/ and merge into --output/<sweep>.*; "
        "the geometry sweep ignores --budgets-mib",
    )
    parser.add_argument("--m-subvectors-list", nargs="+", default=None, metavar="B",
                        help="centroid PQ subvectors per --mode run ('none' = fp32 centroids)")  # fmt: skip
    args = parser.parse_args(argv)
    if args.mode is not None and (args.output is None or not args.m_subvectors_list):
        parser.error("--mode requires --output and --m-subvectors-list")
    b_vals = list(args.m_subvectors_list or ())  # raw tokens name the B_<B> dirs and centroid_m_subvectors
    m_vals = [opt_int(b) for b in b_vals]  # validated before the corpus loads

    vectors, queries, qrels, doc_ids, query_ids = load_inputs(args.inputs)
    relevant_positions = relevant_positions_from_qrels(qrels, doc_ids, query_ids)
    del qrels, doc_ids, query_ids

    def _run(budgets_mib: Sequence[float] | None, m_subvectors: int | None, output: Path | None) -> None:
        run_routing_sweep(
            vectors, queries, relevant_positions, n_probes=args.n_probes, colorings=args.colorings,
            budgets_mib=budgets_mib, alpha=args.alpha, rho=args.rho, n_clusters=args.n_clusters,
            max_cluster_size=args.max_cluster_size, m_subvectors=m_subvectors, opq_dim=args.opq_dim, dtype=args.dtype,
            metric=args.metric, train_size=args.train_size, top_k=args.top_k, batch_size=args.batch_size,
            query_batch_size=args.query_batch_size, seeds=args.seeds, output_dir=output, cache_dir=args.cache_dir,
        )  # fmt: skip

    if args.mode is None:
        _run(args.budgets_mib, args.m_subvectors, args.output)
        return 0
    out = args.output
    for sweep in ("geometry", "budget") if args.mode == "both" else (args.mode,):
        parts = [out / sweep / f"B_{b}" for b in b_vals]
        for b, m_subvectors, part in zip(b_vals, m_vals, parts):
            print(f"[routing] {sweep} sweep B_{b}")
            _run(args.budgets_mib if sweep == "budget" else None, m_subvectors, part)
        merge_experiment_outputs(out, sweep, parts, "routing", centroid_m_subvectors=b_vals)
    if (out / "geometry.csv").is_file() and (out / "budget.csv").is_file():
        plot_routing_reach(out, out_path=out / "reach.png")
        plot_routing_diagnostics(out / "geometry.csv", out / "routing_diagnostics.png")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
