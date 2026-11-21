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

"""Palette^2 experiments: cached payload sweep, live 2-server loopback TCP timing, and Pareto comparison.

Subcommands:

- ``sweep``: evaluate ``(Γ, B_2) x (α_1, α_2)`` offline. Hop 2 follows the preset's ``H_2`` rule (``Dataset.h2``,
  ``--h2`` overrides it) or, when given, each ``κ = K_2 / K_1`` override instead. ``B_c = 32``, ``B_1 = 16``
  (``--bc`` / ``--b1``), ``ρ = 2`` and ``primary_only`` are fixed; Hop 2 may use its own duplication ``ρ_2``
  (``--rho2``, default ``ρ``: ``K_2 = choose_h(N, H_2, ρ_2)``); ``P_1 = choose_p(N, K_1, α_1, ρ)``,
  ``P_2 = choose_p(N, K_2, α_2, ρ_2)``. ``K_1`` reserves the largest preset ``B_2``'s
  dictionary (``shared_dict_b2``), so all ``B_2`` at one ``Γ`` share one Hop-1 layout (client state ``<= Γ``).
  ``α_1`` ranges over ``ALPHA1_GRID = {0.25, ..., 64}`` (or ``--alpha1``) and ``α_2 = r α_1`` for ``r`` in
  ``ALPHA2_RATIOS = {1, 1/2, 1/4, 1/8, 1/16, 1/32}`` (or ``--alpha2-ratios``) where feasible (``probe_grid``).
  Each hop is costed
  at its own ReInsPIRe row bundling (``--hop1-bundle-rows`` / ``--hop2-bundle-rows``); a bundled point reuses the
  metrics of its cached unbundled point (bundling never changes the search) and only re-costs it.
  Each hop's ``ClusterLayout`` comes from
  ``StageCache.cluster_layout`` (so a matching ``(K, H, P, metric, seed[, kmeans n_train])`` layout or ``K``-means fit
  of an earlier sweep is reused); one ``Palette2Index`` is built per ``(Γ, B_2, H_2 rule | κ)`` and recolored per
  ``(P_1, P_2)`` with ``with_probes``. Points are cached as StageCache ``points``.
- ``timing``: build chosen points, export each to a ``pal2-inspire`` job, and run it over loopback TCP at
  ``T ∈ {1, 32}`` (host idle checked before every run) with ``bench.run.execute_entry`` + ``verify_run`` (bit-exact
  parity with ``Palette2Index.reference_query``, 0 B wire / storage delta vs ``compute_palette2_costs``).
- ``compare``: Pareto frontiers (accuracy vs online bytes / latency) of Palette^2 against the tracked 1-hop
  ``pal-inspire`` runs and the Tiptoe / Pacmann / Amora baselines under ``artifacts/<ds>/``.
- ``export``: copy complete timing runs (``manifest.json``, ``records.jsonl``, ``verify.json``, ``job2.json``) into
  a tracked tree such as ``artifacts/<ds>/palette2/tcp_bench`` (never touching the 1-hop ``comparison.csv``).

Layout under ``timing --out``::

    palette2_tcp/<p2_{Γ}mib_b{B_2}_a{α_1}x{α_2}[_k{κ}]>/job2.json
    palette2_tcp/<geom>/pal2-inspire_t<T>/{manifest.json,records.jsonl,verify.json,*.jsonl,*.out.log}
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from bench.jobs import (
    PAL2_CLIENT_FILE,
    PAL2_META_FILE,
    PAL2_WORKLOADS,
    PAL_META_FILE,
    export_palette2_job,
)
from bench.records import read_records_jsonl
from bench.run import verify_run
from experiments.cache import StageCache, array_fingerprint, eval_fingerprint
from experiments.helpers import (
    DATASETS,
    Dataset,
    pareto_frontier,
    prepare_eval_arrays,
    read_table,
    write_experiment_output,
    write_table,
)
from experiments.timing import (
    DEFAULT_RAM_FRACTION,
    PALETTE_DIR,
    TOPK,
    WARMUPS,
    Corpus,
    PointSystem,
    export_complete_runs,
    find_complete_runs,
    hop_server_ram_bytes,
    mem_available_bytes,
    run_complete,
    run_oom,
    run_points,
)
from palette.clustering import ClusterLayout
from palette.config import IndexConfig
from palette.metrics.bytes import (
    ALPHA_GRID,
    DEFAULT_RHO,
    InfeasibleGeometry,
    alpha_min,
    choose_p,
    realized_alpha,
)
from palette.metrics.retrieval import (
    DEFAULT_METRICS,
    PreparedRetrievalEval,
    evaluate_search_positions,
    judged_qrels,
    prepare_retrieval_eval,
)
from palette.metrics.server_work import (
    positive_float,
    positive_int,
    reinspire_key_bundle_bytes,
    validate_bundle_rows,
)
from palette.prepare import load_inputs
from palette2 import (
    MAX_U16,
    LayoutFn,
    Palette2Config,
    Palette2Index,
    Palette2SearchSession,
    compute_palette2_costs,
    palette2_cells,
    plan_palette2_geometry,
)

SYSTEM = "pal2-inspire"
TIMING_DIR = "palette2_tcp"
TABLES_DIR = "palette2_tables"  # StageCache subdir of the fit_tables entries (R, codebooks, codes)
ALPHA1_GRID = ALPHA_GRID  # default Hop-1 α_1 grid where feasible (shared with 1-hop Palette)
ALPHA2_RATIOS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)  # default sweep: α_2 / α_1 ∈ {1, ..., 1/32} where feasible
DEFAULT_THREADS = (1, 32)


# ---------------------------------------------------------------------------------------------------------------
# Index construction from the StageCache
# ---------------------------------------------------------------------------------------------------------------


def cached_layout_fn(
    x: np.ndarray, x_fp: str, caches: Sequence[StageCache], *, kmeans_train_size: int | None = None
) -> LayoutFn:
    """Return a ``Palette2Index.build`` ``layout_fn`` backed by StageCache ``cluster_layout``.

    Invariant: uses the first cache already holding this config's colors, base layout, or K-means fit
    (``StageCache.has_cluster_layout``), else builds into ``caches[0]``.
    """

    def layout(vectors: np.ndarray, cfg: IndexConfig) -> ClusterLayout:
        held = (c for c in caches if c.has_cluster_layout(len(x), x_fp, cfg, kmeans_train_size=kmeans_train_size))
        return next(held, caches[0]).cluster_layout(vectors, x_fp, cfg, kmeans_train_size=kmeans_train_size)

    return layout


def index_digest(index: Palette2Index) -> str:
    """SHA-256 (16 hex) of the client tables and both hops' codes: identifies a rebuilt index across runs."""
    h = hashlib.sha256()
    for name, arr in sorted(index.arrays().items()):
        if name.endswith("_colors") or name == "ptrs1":
            continue  # probe-dependent
        h.update(name.encode())
        h.update(memoryview(np.ascontiguousarray(arr)))
    return h.hexdigest()[:16]


def probe_grid(
    n: int,
    k1: int,
    k2: int,
    *,
    rho: float = DEFAULT_RHO,
    rho2: float | None = None,
    alphas1: Sequence[float] | None = None,
    ratios: Sequence[float] = ALPHA2_RATIOS,
) -> list[tuple[float, float]]:
    """``(α_1, α_2)`` pairs: ``α_1`` over ``ALPHA1_GRID`` (or the feasible ``alphas1``), ``α_2 = r α_1``.

    Invariant: every pair is feasible, i.e. ``α_h >= alpha_min(N, K_h)``, ``P_h = choose_p(...) <= 65535`` and
    ``ceil(K_2 / P_2) <= 65535`` (Hop 2 at ``ρ_2 = rho2``, default ``ρ``), so ``plan_palette2_geometry`` never
    raises on its probes; pairs are ordered by ``α_1``, then by ``ratios`` as given.
    """
    rho_2 = rho if rho2 is None else rho2

    def feasible(alpha: float, k: int, hop2: bool) -> bool:
        r = rho_2 if hop2 else rho
        if alpha < alpha_min(n, k, rho=r):
            return False
        try:
            p = choose_p(n, k, alpha, rho=r)
        except InfeasibleGeometry:
            return False
        return p <= MAX_U16 and (not hop2 or -(-k // p) <= MAX_U16)

    firsts = ALPHA1_GRID if alphas1 is None else sorted({positive_float("alpha1", a) for a in alphas1})
    factors = [positive_float("alpha2 ratio", r) for r in ratios]
    return [
        (a1, a1 * r)
        for a1 in firsts
        if feasible(a1, k1, False)
        for r in factors
        if feasible(a1 * r, k2, True)
    ]


def shared_dict_b2(ds: Dataset, b2: int) -> int:
    """``B_2`` whose dictionary ``K_1`` reserves: the largest of the preset grid and ``b2``.

    Invariant: every ``B_2`` of ``ds.b2_values`` at one ``Γ`` gets the same ``(K_1, H_1)`` (one Hop-1 K-means /
    layout / coloring per ``Γ``) and the client state stays ``<= Γ``; sweep and timing plan identical geometries.
    """
    return max(b2, *ds.b2_values)


def plan_cells(ds: Dataset, n: int, d: int, budget_mib: float, b2: int, *, kappa: float | None = None,
               rho: float = DEFAULT_RHO, rho2: float | None = None) -> tuple[int, int, int, int]:  # fmt: skip
    """``palette2_cells`` ``(K_1, H_1, K_2, H_2)`` for a preset: its ``H_2`` rule, or ``κ`` when given.

    Invariant: ``K_1`` reserves ``shared_dict_b2(ds, b2)``'s dictionary, so it does not depend on ``b2``; Hop 2
    duplicates at ``ρ_2 = rho2`` (default ``ρ``).
    """
    return palette2_cells(
        n, d, round(budget_mib * (1 << 20)), b2, h2=ds.h2 if kappa is None else None, kappa=kappa, rho=rho,
        rho2=rho2, b1=ds.b1, bc=ds.bc, opq_dim=ds.opq_dim, dict_b2=shared_dict_b2(ds, b2),
    )  # fmt: skip


def plan_config(ds: Dataset, n: int, d: int, budget_mib: float, b2: int, alpha1: float, alpha2: float, *,
                kappa: float | None = None, rho: float = DEFAULT_RHO, rho2: float | None = None,
                seed: int = 0) -> Palette2Config:  # fmt: skip
    """``plan_palette2_geometry`` for a preset (raises ``InfeasibleGeometry`` / ``ValueError``).

    Invariant: Hop 2 follows the preset's ``H_2`` rule unless ``kappa`` is given (then ``K_2 = round(κ K_1)``),
    at ``ρ_2 = rho2`` (default ``ρ``); ``K_1`` reserves ``shared_dict_b2(ds, b2)``'s dictionary (same cells as
    ``plan_cells``).
    """
    return plan_palette2_geometry(
        n, d, round(budget_mib * (1 << 20)), b2, alpha1, alpha2, h2=ds.h2 if kappa is None else None, kappa=kappa,
        rho=rho, rho2=rho2, b1=ds.b1, bc=ds.bc, opq_dim=ds.opq_dim, dict_b2=shared_dict_b2(ds, b2),
        metric=ds.metric, train_size=ds.train_size, kmeans_train_size=ds.kmeans_train_size, seed=seed,
    )  # fmt: skip


def tables_key(n: int, x_fp: str, cfg: Palette2Config) -> tuple:
    """StageCache key of ``palette2.fit_tables``: every input it depends on, never ``(p1, p2)``.

    Invariant: both hops enter through their ``StageCache.cluster_layout`` base-layout keys (``K, H, metric, seed``
    and the K-means ``n_train`` tag), so the entry is shared across the probe grid and timing reruns.
    """
    bases = [StageCache._cluster_layout_keys(n, x_fp, cfg.hop_config(h), cfg.kmeans_train_size)[3] for h in (1, 2)]
    return ("palette2_tables", x_fp, cfg.opq_dim, cfg.bc, cfg.b1, cfg.b2, cfg.n_bits, cfg.dtype, cfg.train_size,
            cfg.seed, *bases)  # fmt: skip


def build_index(x: np.ndarray, x_fp: str, caches: Sequence[StageCache], cfg: Palette2Config) -> Palette2Index:
    """Build a ``Palette2Index`` for ``cfg`` with both hop layouts and ``R`` / codebooks / codes from the StageCache.

    Invariant: ``fit_tables`` output is read from the first cache holding ``tables_key`` (``TABLES_DIR/*.npz``),
    else fitted and written to ``caches[0]``; the index is bit-identical either way. The tables (``~K_2 H_2 B_2``
    bytes of codes) are not kept in the StageCache's memory, so a sweep holds only the current build's.
    """
    key = tables_key(len(x), x_fp, cfg)
    cache = next((c for c in caches if c.has_arrays(key, subdir=TABLES_DIR)), caches[0])
    return Palette2Index.build(
        x,
        cfg,
        layout_fn=cached_layout_fn(x, x_fp, caches, kmeans_train_size=cfg.kmeans_train_size),
        tables_cache=lambda fit: cache.arrays(key, fit, subdir=TABLES_DIR, memo=False),  # held by the index only
    )


def _same_base_layout(a: ClusterLayout, b: ClusterLayout) -> bool:
    return a.cells is b.cells or (np.array_equal(a.cells, b.cells) and np.array_equal(a.centroids, b.centroids))


def probe_colors(index: Palette2Index, layout_fn: LayoutFn, x: np.ndarray, p1: int, p2: int) -> tuple | None:
    """Both hops' colors at ``(p1, p2)`` from ``layout_fn`` (StageCache-memoized per ``(hop, P)``) for ``with_probes``.

    Invariant: returns ``None`` (``with_probes`` recolors) unless each layout is the index's own base layout.
    """
    cfg = replace(index.config, p1=p1, p2=p2)
    out = []
    for h, ref in ((1, index.layout1), (2, index.layout2)):
        lay = layout_fn(x, cfg.hop_config(h))
        if not _same_base_layout(lay, ref):
            return None
        out.append(lay.colors)
    return tuple(out)


def cost_fields(costs: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten ``compute_palette2_costs`` into CSV columns (totals plus per-hop wire, storage, and ciphertexts)."""
    out = {k: int(costs[k]) for k in ("client_state_bytes", "dict_bytes", "upload_bytes", "download_bytes",
                                       "total_communication_bytes", "server_storage_bytes")}  # fmt: skip
    for h in (1, 2):
        pir = costs[f"hop{h}"]["pir"]
        for key in ("upload_bytes", "download_bytes", "server_storage_bytes", "response_ciphertexts", "bundle_rows"):
            out[f"hop{h}_{key}"] = int(pir[key])
    return out


def probe_fields(cfg: Palette2Config, n: int, rho: float = DEFAULT_RHO, rho2: float | None = None) -> dict[str, Any]:
    """Derived geometry columns: ``K_h, H_h, P_h``, rows per color ``M_h``, realized ``α̂_h`` and ``κ̂ = K_2 / K_1``.

    Invariant: ``α̂_1`` is normalized by ``ρ`` and ``α̂_2`` by ``ρ_2 = rho2`` (default ``ρ``), as ``choose_p`` plans.
    """
    return {
        "K_1": cfg.k1, "H_1": cfg.h1, "K_2": cfg.k2, "H_2": cfg.h2, "P_1": cfg.p1, "P_2": cfg.p2,
        "M_1": math.ceil(cfg.k1 / cfg.p1), "M_2": math.ceil(cfg.k2 / cfg.p2),
        "alpha_hat_1": realized_alpha(n, cfg.p1, cfg.h1, rho=rho),
        "alpha_hat_2": realized_alpha(n, cfg.p2, cfg.h2, rho=rho if rho2 is None else rho2),
        "kappa_hat": cfg.k2 / cfg.k1,
    }  # fmt: skip


def point_key(x_fp: str, q_fp: str, e_fp: str, cfg: Palette2Config, top_k: int, bundle_rows: tuple[int, int]) -> tuple:
    """StageCache key of one sweep point at per-hop bundling ``(b_1, b_2)``.

    Invariant: a uniform ``b_1 == b_2 == b`` keeps the ``palette2_point_v2`` key ``(..., top_k, b)``, so points of
    earlier sweeps (which bundled both hops alike) stay valid; a mixed pair ends the key in ``[b_1, b_2]``.
    """
    b1, b2 = (int(b) for b in bundle_rows)
    return ("palette2_point_v2", x_fp, q_fp, e_fp, cfg.to_dict(), top_k, b1 if b1 == b2 else (b1, b2))


def _stored_only() -> dict[str, Any]:
    raise KeyError("StageCache point vanished after has_point")


def layout_costs(
    cfg: Palette2Config, layout_fn: LayoutFn, x: np.ndarray, bundle_rows: tuple[int, int]
) -> dict[str, Any]:
    """``cost_fields`` of ``cfg`` from its StageCache colorings alone (no index build or search).

    Invariant: equals ``cost_fields(compute_palette2_costs(index.with_probes(P_1, P_2), bundle_rows=...))`` of the
    index the sweep builds, since its real per-color heights are the color counts of ``layout_fn``'s colorings.
    """
    rows = {}
    for h in (1, 2):
        colors = layout_fn(x, cfg.hop_config(h)).colors
        assert colors is not None
        rows[h] = np.bincount(np.asarray(colors, dtype=np.int64), minlength=cfg.hop(h)[2]).tolist()
    costs = compute_palette2_costs(cfg, dimension=x.shape[1], rows_per_color=rows, bundle_rows=bundle_rows)
    return cost_fields(costs)


# ---------------------------------------------------------------------------------------------------------------
# Offline sweep
# ---------------------------------------------------------------------------------------------------------------


def run_palette2_sweep(
    vectors: np.ndarray,
    queries: np.ndarray,
    qrels: Mapping[str, Mapping[str, int]],
    ds: Dataset,
    *,
    doc_ids: Sequence[str] | None = None,
    query_ids: Sequence[str] | None = None,
    budgets_mib: Sequence[float] | None = None,
    b2_values: Sequence[int] | None = None,
    kappas: Sequence[float] | None = None,
    alphas1: Sequence[float] | None = None,
    alpha_pairs: Sequence[tuple[float, float]] | None = None,
    alpha2_ratios: Sequence[float] = ALPHA2_RATIOS,
    rho: float = DEFAULT_RHO,
    rho2: float | None = None,
    caches: Sequence[Path | None] | None = None,
    bundle_rows: tuple[int, int] = (1, 1),
    seed: int = 0,
    output_dir: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Evaluate every ``(Γ, B_2, H_2 rule | κ, α_1, α_2)`` point; invariant: one index build per ``(Γ, B_2, rule)``.

    Hop 2 follows ``ds.h2`` unless ``kappas`` (default ``ds.kappas``) is non-empty, which replaces the rule with one
    build per ``κ``, and duplicates at ``ρ_2 = rho2`` (default ``ρ``). ``alpha_pairs`` (explicit ``(α_1, α_2)``)
    overrides ``probe_grid`` (``alphas1`` narrows its ``α_1``, ``alpha2_ratios`` sets ``α_2 / α_1``). Infeasible
    budgets, ``H_2 >= H_1``, and probe limits are recorded as ``status = infeasible`` rows. ``bundle_rows`` is the
    per-hop ReInsPIRe bundling ``(b_1, b_2)``; a point bundled
    other than ``(1, 1)`` whose unbundled point is cached takes that point's metrics and is re-costed from the cached
    colorings (``layout_costs``), with no build.
    Every row ends with ``rho_2``; complete rows also with ``online_bytes_shared_keys``, ``online_bytes`` less one
    ReInsPIRe key bundle (both hops sharing one key bundle). Returns ``{"rows", "frontier"}``. Disk-backed
    StageCaches drop their in-memory layouts / colors / points after each ``(Γ, B_2, rule)`` build (on-disk entries
    stay and reload on demand), so the sweep holds one cell's layouts.
    """
    bundle = (validate_bundle_rows(bundle_rows[0]), validate_bundle_rows(bundle_rows[1]))
    rho_2 = rho if rho2 is None else positive_float("rho2", rho2)
    shared_key_bytes = reinspire_key_bundle_bytes()
    x, q, docs, qids = prepare_eval_arrays(vectors, queries, doc_ids, query_ids)
    n, d = x.shape
    stage = [StageCache(c) for c in (caches if caches is not None else ds.caches)]
    if not stage:
        raise ValueError("need at least one StageCache dir (None = in memory)")
    qrels = judged_qrels(dict(qrels), qids)
    x_fp, q_fp, e_fp = array_fingerprint(x), array_fingerprint(q), eval_fingerprint(qrels, docs, qids)
    prepared_eval: PreparedRetrievalEval | None = None
    rules: list[float | None] = [float(k) for k in (ds.kappas if kappas is None else kappas)] or [None]
    rows: list[dict[str, Any]] = []
    built: dict[str, Any] = {}  # the current (Γ, B_2, rule)'s index, session, layout_fn, and probe-invariant digest
    for budget in budgets_mib or ds.budgets_mib:
        for b2 in b2_values or ds.b2_values:
            for kappa in rules:
                base = {"dataset": ds.name, "budget_mib": float(budget), "B_2": int(b2), "kappa": kappa, "rho": rho}
                try:
                    k1, _, k2, h2 = plan_cells(ds, n, d, budget, b2, kappa=kappa, rho=rho, rho2=rho2)
                except InfeasibleGeometry as exc:
                    rows.append({**base, "H_2": ds.h2 if kappa is None else None, "status": "infeasible",
                                 "reason": str(exc), "rho_2": rho_2})  # fmt: skip
                    log(f"[palette2 sweep] {base}: infeasible ({exc})")
                    continue
                base["H_2"] = h2
                pairs = list(alpha_pairs) if alpha_pairs is not None else probe_grid(
                    n, k1, k2, rho=rho, rho2=rho2, alphas1=alphas1, ratios=alpha2_ratios)  # fmt: skip
                entries: list[tuple[Any, ...]] = []
                for a1, a2 in pairs:
                    alphas = {"alpha_1": float(a1), "alpha_2": float(a2)}
                    try:
                        cfg = plan_config(ds, n, d, budget, b2, a1, a2, kappa=kappa, rho=rho, rho2=rho2, seed=seed)
                    except InfeasibleGeometry as exc:
                        entries.append(("infeasible", {**base, **alphas, "status": "infeasible", "reason": str(exc),
                                                       "rho_2": rho_2}))  # fmt: skip
                        continue
                    key = point_key(x_fp, q_fp, e_fp, cfg, ds.top_k, bundle)
                    entries.append(("ok", float(a1), float(a2), cfg, key))

                for pos, item in enumerate(entries):
                    if item[0] == "infeasible":
                        rows.append(item[1])
                        continue
                    _, a1, a2, cfg, key = item
                    alphas = {"alpha_1": a1, "alpha_2": a2}

                    def evaluate(
                        pos: int = pos, cfg: Palette2Config = cfg, entries: Sequence[tuple[Any, ...]] = entries
                    ) -> dict[str, Any]:
                        nonlocal prepared_eval
                        if bundle != (1, 1):  # bundling only re-costs: reuse a cached unbundled point's metrics
                            unbundled = point_key(x_fp, q_fp, e_fp, cfg, ds.top_k, (1, 1))
                            held = next((c for c in stage if c.has_point(unbundled)), None)
                            if held is not None:
                                layout_fn = built.get("layout_fn") or cached_layout_fn(
                                    x, x_fp, stage, kmeans_train_size=cfg.kmeans_train_size)  # fmt: skip
                                return {**held.point(unbundled, _stored_only), "costs": layout_costs(cfg, layout_fn, x, bundle)}
                        if prepared_eval is None:
                            prepared_eval = prepare_retrieval_eval(qrels, docs, qids, DEFAULT_METRICS)
                        if not built:
                            layout_fn = cached_layout_fn(x, x_fp, stage, kmeans_train_size=cfg.kmeans_train_size)
                            rem_cfgs = [e[3] for e in entries[pos:] if e[0] == "ok"]
                            # Fit & StageCache-persist all Hop-1 and Hop-2 colorings BEFORE allocating Palette2Index
                            # so _rank_weight_rows never overlaps in RSS with the 23.8 GiB res_codes2 table.
                            seen_p1: set[int] = set()
                            seen_p2: set[int] = set()
                            for p_cfg in rem_cfgs:
                                if p_cfg.p1 not in seen_p1:
                                    seen_p1.add(p_cfg.p1)
                                    layout_fn(x, p_cfg.hop_config(1))
                                if p_cfg.p2 not in seen_p2:
                                    seen_p2.add(p_cfg.p2)
                                    layout_fn(x, p_cfg.hop_config(2))
                            gc.collect()
                            log(f"[palette2 sweep] build K_1={cfg.k1} H_1={cfg.h1} K_2={cfg.k2} H_2={cfg.h2} B_2={cfg.b2}")
                            index = build_index(x, x_fp, stage, cfg)
                            session = Palette2SearchSession(index, q)
                            hop1_routes: list[tuple[int, np.ndarray]] = []
                            routed_p1: set[int] = set()
                            for p_cfg in rem_cfgs:
                                if p_cfg.p1 in routed_p1:
                                    continue
                                routed_p1.add(p_cfg.p1)
                                if p_cfg.p1 == index.config.p1 and index.layout1.colors is not None:
                                    hop1_routes.append((p_cfg.p1, index.layout1.colors))
                                else:
                                    lay1 = layout_fn(x, p_cfg.hop_config(1))
                                    if _same_base_layout(lay1, index.layout1) and lay1.colors is not None:
                                        hop1_routes.append((p_cfg.p1, lay1.colors))
                            session.prepare_routes(hop1_routes)
                            built.update(
                                index=index,
                                digest=index_digest(index),
                                layout_fn=layout_fn,
                                session=session,
                                group_p1=None,
                                group_points={},
                            )
                        index = built["index"]
                        group_points: dict[tuple[int, int], dict[str, Any]] = built["group_points"]
                        if built["group_p1"] != cfg.p1:
                            group_points.clear()
                            built["group_p1"] = cfg.p1
                        if (cfg.p1, cfg.p2) not in group_points:
                            batch_cfgs: list[Palette2Config] = []
                            seen_pairs: set[tuple[int, int]] = set()
                            for next_item in entries[pos:]:
                                if next_item[0] != "ok":
                                    continue
                                c_j: Palette2Config = next_item[3]
                                if c_j.p1 != cfg.p1:
                                    break
                                if (c_j.p1, c_j.p2) not in seen_pairs:
                                    seen_pairs.add((c_j.p1, c_j.p2))
                                    batch_cfgs.append(c_j)
                            variant_indices = [
                                index.with_probes(
                                    c_j.p1, c_j.p2, colors=probe_colors(index, built["layout_fn"], x, c_j.p1, c_j.p2)
                                )
                                for c_j in batch_cfgs
                            ]
                            batch_arrays = built["session"].search_group_arrays(variant_indices, top_k=ds.top_k)
                            for c_j, idx_j, (pos_mat, _, _, n_hits) in zip(
                                batch_cfgs, variant_indices, batch_arrays, strict=True
                            ):
                                metrics, _ = evaluate_search_positions(prepared_eval, pos_mat, include_per_query=False)
                                p_hit = float(np.mean(n_hits, dtype=np.float64)) if len(n_hits) else 0.0
                                costs = cost_fields(compute_palette2_costs(idx_j, bundle_rows=bundle))
                                group_points[(c_j.p1, c_j.p2)] = {
                                    "metrics": metrics,
                                    "costs": costs,
                                    "P_hit": p_hit,
                                    "index_digest": built["digest"],
                                }
                            del variant_indices, batch_arrays
                        return group_points[(cfg.p1, cfg.p2)]

                    point = stage[0].point(key, evaluate)
                    comm = int(point["costs"]["total_communication_bytes"])
                    rows.append({
                        **base, **alphas, "status": "complete", **probe_fields(cfg, n, rho, rho2),
                        "W_1": cfg.row_bytes[0], "W_2": cfg.row_bytes[1],
                        "bundle_rows": bundle[0] if bundle[0] == bundle[1] else f"{bundle[0]}/{bundle[1]}",
                        **point["costs"], "online_bytes": comm,
                        **point["metrics"], "P_hit": point["P_hit"], "index_digest": point["index_digest"],
                        "rho_2": rho_2,
                        "online_bytes_shared_keys": comm - shared_key_bytes,
                    })  # fmt: skip
                    log(f"[palette2 sweep] {base} α=({a1:g},{a2:g}) P=({cfg.p1},{cfg.p2}): {ds.headline}="
                        f"{point['metrics'].get(ds.headline)} wire={point['costs']['total_communication_bytes']}")
                built.clear()
                for cache in stage:
                    cache.release_if_disk()
                gc.collect()
    frontier = pareto_frontier(rows, x_key="online_bytes", y_key=ds.headline)
    summary = {"experiment": "palette2_payload", "dataset": ds.name, "documents": n, "queries": len(q),
               "headline": ds.headline, "rows": rows, "frontier": frontier}  # fmt: skip
    write_experiment_output(output_dir, "palette2_payload", summary, rows)
    return summary


# ---------------------------------------------------------------------------------------------------------------
# Live loopback TCP timing
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Point:
    """One timed Palette^2 configuration; ``kappa = None`` uses the preset's ``H_2`` rule."""

    budget_mib: float
    b2: int
    alpha1: float
    alpha2: float
    kappa: float | None = None

    @property
    def name(self) -> str:
        tail = "" if self.kappa is None else f"_k{self.kappa:g}"
        return f"p2_{self.budget_mib:g}mib_b{self.b2}_a{self.alpha1:g}x{self.alpha2:g}{tail}"

    @classmethod
    def parse(cls, token: str) -> Point:
        """Parse ``BUDGET_MIB,B2,ALPHA1,ALPHA2[,KAPPA]``."""
        parts = token.split(",")
        if len(parts) not in (4, 5):
            raise argparse.ArgumentTypeError(f"point must be BUDGET_MIB,B2,ALPHA1,ALPHA2[,KAPPA], got {token!r}")
        kappa = float(parts[4]) if len(parts) == 5 else None
        return cls(float(parts[0]), int(parts[1]), float(parts[2]), float(parts[3]), kappa)


def server_ram_estimate(job: Mapping[str, Any]) -> dict[str, int]:
    """Resident bytes of both ``pal2-inspire`` servers (each: fitted per-hop base + condensed DB + packing hints).

    Invariant: both servers stay resident for the whole run (RTT 1 and RTT 2 alternate per query).
    """
    est = {}
    for h in (1, 2):
        hop = job[f"hop{h}"]
        est[f"hop{h}_bytes"] = hop_server_ram_bytes(hop["server_storage_bytes"], hop.get("download_bytes", 0))
    est["total_bytes"] = est["hop1_bytes"] + est["hop2_bytes"]
    return est


JOB_LINKS = (PAL2_CLIENT_FILE, *(Path(w).parent.name for w in PAL2_WORKLOADS))  # client2.pal, hop1/, hop2/


def run_palette2_timing(
    out_root: Path,
    points: Sequence[Point],
    ds: Dataset,
    *,
    caches: Sequence[Path] | None = None,
    threads: Sequence[int] = DEFAULT_THREADS,
    profile: str = "loopback",
    bundle_rows: int | None = None,
    rho: float = DEFAULT_RHO,
    rho2: float | None = None,
    seed: int = 0,
    check_idle: bool = True,
    ram_fraction: float = DEFAULT_RAM_FRACTION,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run every incomplete ``(point, threads)`` over loopback TCP and verify it; returns run counts.

    Invariant: the ``experiments.timing.run_points`` loop of 1-hop ``run_palette``: each point's job is exported once
    (``WARMUPS`` warmup + the first ``TIMED_QUERIES`` queries; ``vectors.npy`` is memory-mapped, never hashed), the
    corpus and StageCaches are released before its runs, each run is checked by ``bench.run.verify_run`` (written
    to ``verify.json``), and its binaries are removed after. When a point's two resident servers would exceed
    ``ram_fraction`` of ``MemAvailable`` (measured after the release), records ``manifest.json`` with
    ``status = 'oom'`` instead of starting the servers. Hop 2 duplicates at ``ρ_2 = rho2`` (default
    ``ρ``), as in ``run_palette2_sweep``.
    """
    br = 1 if bundle_rows is None else int(bundle_rows)

    def prepare(pt: Point, geom_dir: Path, corpus: Corpus) -> Callable[[int], dict[str, Any]]:
        vectors, queries, x_fp, stage = corpus.load()
        n, d = vectors.shape
        cfg = plan_config(ds, n, d, pt.budget_mib, pt.b2, pt.alpha1, pt.alpha2, kappa=pt.kappa, rho=rho, rho2=rho2,
                          seed=seed)  # fmt: skip
        index = build_index(vectors, x_fp, stage, cfg)
        digest = index_digest(index)
        job = export_palette2_job(index, np.ascontiguousarray(queries, dtype=np.float32), geom_dir, topk=TOPK,
                                  bundle_rows=br)  # fmt: skip
        del index, vectors, queries, stage
        ram = server_ram_estimate(job)
        geometry: dict[str, Any] = {}

        def entry(t: int) -> dict[str, Any]:
            if not geometry:  # first run: the runner has released the corpus and caches
                avail = mem_available_bytes()
                geometry.update(documents=n, dimension=d, dataset=ds.name, budget_mib=pt.budget_mib, palette2=cfg.to_dict(),
                                alpha_1=pt.alpha1, alpha_2=pt.alpha2, kappa=pt.kappa, rho=rho,
                                rho_2=rho if rho2 is None else rho2,
                                **{k: v for k, v in probe_fields(cfg, n, rho, rho2).items()
                                   if k.startswith(("alpha", "kappa"))},
                                index_digest=digest, server_ram_estimate=ram, mem_available_bytes=avail)  # fmt: skip
            avail = int(geometry["mem_available_bytes"])
            out: dict[str, Any] = {
                "system": SYSTEM, "config": {**cfg.to_dict(), **({"bundle_rows": br} if bundle_rows is not None else {})},
                "geometry": geometry, "threads": t, "profile": profile, "warmups": WARMUPS, "repeats": 1,
            }  # fmt: skip
            if ram["total_bytes"] > ram_fraction * avail:
                out.update(status="oom", server_ram_estimate=ram, mem_available_bytes=avail, ram_fraction=ram_fraction)
            return out

        return entry

    spec = PointSystem(SYSTEM, TIMING_DIR, prepare, links=JOB_LINKS, scratch=JOB_LINKS, copies=(PAL2_META_FILE,),
                       verify=verify_run)  # fmt: skip
    corpus = Corpus(ds.inputs, list(caches or ds.caches))
    return run_points(out_root, points, spec, corpus, threads=threads, dry_run=dry_run, check_idle=check_idle,
                      log=log)  # fmt: skip


def completed_runs(out_root: Path) -> list[Path]:
    """Every complete (or recorded ``oom``) ``pal2-inspire`` run dir under ``out_root/palette2_tcp`` (sorted)."""
    return find_complete_runs(out_root, (f"{TIMING_DIR}/*/{SYSTEM}_t*",))


def export_runs(out_root: Path, dest: Path) -> list[Path]:
    """Copy each complete run's ``manifest.json``, ``records.jsonl``, ``verify.json`` and ``job2.json`` to dest."""
    names = ("manifest.json", "records.jsonl", "verify.json", PAL2_META_FILE)
    return export_complete_runs(out_root, dest, (f"{TIMING_DIR}/*/{SYSTEM}_t*",), names)


# ---------------------------------------------------------------------------------------------------------------
# Pareto comparison against the tracked 1-hop and baseline artifacts
# ---------------------------------------------------------------------------------------------------------------


def _timed_medians(run_dir: Path, fallback: Mapping[str, Any] | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    if run_oom(run_dir):
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        ram = manifest.get("server_ram_estimate") or manifest.get("geometry", {}).get("server_ram_estimate") or {}
        fb = fallback or {}
        online_b = fb.get("online_bytes") or fb.get("reinspire_total_bytes")
        storage_b = fb.get("server_storage_bytes") or fb.get("reinspire_server_bytes")
        state_b = fb.get("client_state_bytes")
        for name in (PAL_META_FILE, PAL2_META_FILE):
            if (run_dir / name).is_file():
                try:
                    costs = json.loads((run_dir / name).read_text(encoding="utf-8")).get("costs", {})
                    up, down = costs.get("upload_bytes"), costs.get("download_bytes")
                    if up is not None and down is not None:
                        online_b = int(up) + int(down)
                    storage_b = costs.get("server_storage_bytes", storage_b)
                    state_b = costs.get("client_state_bytes", state_b)
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
                break
        return {
            "status": "oom",
            "online_bytes": None if online_b is None else float(online_b),
            "online_e2e_ms": None,
            "online_rounds": 2 if manifest.get("system") == SYSTEM else 1,
            "client_state_bytes": None if state_b is None else int(state_b),
            "server_storage_bytes": None if storage_b is None else int(storage_b),
            "server_ram_estimate_bytes": ram.get("total_bytes"),
        }
    recs = [r for r in read_records_jsonl(run_dir / "records.jsonl") if not r.is_warmup]
    return {
        "online_bytes": statistics.median(r.total_online_bytes for r in recs),
        "online_e2e_ms": statistics.median(r.total_online_ms for r in recs),
        "online_rounds": recs[0].online_rounds,
        "client_state_bytes": recs[0].client_state_bytes,
        "server_storage_bytes": recs[0].server_storage_bytes,
    }


def one_hop_points(art: Path, metrics: Sequence[str]) -> list[dict[str, Any]]:
    """Tracked 1-hop ``pal-inspire`` runs (``timing.PALETTE_DIR``) joined to the offline payload sweep on ``(B, K, P, H)``.

    Invariant: reads every ``offline/payload/**/payload.csv`` (the grid plus its ``pair_*`` refinements).
    """
    acc = {
        (int(r["B"]), int(r["K"]), int(r["P"]), int(r["H"])): r
        for path in sorted((art / "offline" / "payload").rglob("payload.csv"))
        for r in read_table(path)
        if r.get("status") == "complete"
    }
    out = []
    for run_dir in sorted((art / "tcp_bench" / PALETTE_DIR).glob("*/pal-inspire_t*")):
        if not (run_complete(run_dir, "pal-inspire") or run_oom(run_dir)):
            continue
        cfg = json.loads((run_dir / "manifest.json").read_text())["config"]
        key = (int(cfg["m_subvectors"]), int(cfg["n_clusters"]), int(cfg["n_probe"]), int(cfg["max_cluster_size"]))
        if key not in acc:
            continue
        med = _timed_medians(run_dir, acc[key])
        threads = int(run_dir.name.rsplit("_t", 1)[1])
        out.append({"system": "pal-inspire", "label": run_dir.parent.name, "threads": threads,
                    **med, **{m: float(acc[key][m]) for m in metrics}})  # fmt: skip
    return out


def baseline_points(art: Path, metrics: Sequence[str]) -> list[dict[str, Any]]:
    """Tracked Tiptoe / Pacmann / Amora runs joined to their offline accuracy reports by run label."""
    reports: dict[str, dict[str, str]] = {}
    for method in ("tiptoe", "pacmann", "amora"):
        path = art / "offline" / "baselines" / method / "report.csv"
        if path.is_file():
            reports |= {r["method"]: r for r in read_table(path)}
    out = []
    for run_dir in sorted((art / "tcp_bench" / "baselines" / "tcp_bench").glob("*_t*")):
        label, threads = run_dir.name.rsplit("_t", 1)
        cfg = json.loads((run_dir / "manifest.json").read_text()).get("config", {})
        names = [label, label.split("_", 1)[0]]
        if "k" in cfg and "ef" in cfg:
            names.insert(0, f"{label}_k{cfg['k']}_ef{cfg['ef']}")
        rep = next((reports[n] for n in names if n in reports), None)
        if rep is None:
            continue
        out.append({"system": label.split("_", 1)[0], "label": label, "threads": int(threads), **_timed_medians(run_dir),
                    **{m: float(rep[m]) for m in metrics if rep.get(m)}})  # fmt: skip
    return out


def palette2_points(out_root: Path, sweep_csv: Path, metrics: Sequence[str]) -> list[dict[str, Any]]:
    """Timed Palette^2 runs joined to the offline sweep on ``(Γ, B_2, α_1, α_2, κ)``."""
    acc = {
        Point(float(r["budget_mib"]), int(r["B_2"]), float(r["alpha_1"]), float(r["alpha_2"]),
              float(r["kappa"]) if r.get("kappa") not in (None, "") else None).name: r
        for r in read_table(sweep_csv)
        if r.get("status") == "complete"
    }
    out = []
    for run_dir in completed_runs(out_root):
        rep = acc.get(run_dir.parent.name)
        if rep is None:
            continue
        med = _timed_medians(run_dir, rep)
        threads = int(run_dir.name.rsplit("_t", 1)[1])
        out.append({"system": SYSTEM, "label": run_dir.parent.name, "threads": threads, **med,
                    **{m: float(rep[m]) for m in metrics}})  # fmt: skip
    return out


def compare_frontiers(points: Sequence[Mapping[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Per ``(system, threads)``, the Pareto frontiers of ``metric`` vs online bytes and vs online latency."""
    groups: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for p in points:
        if p.get(metric) is not None:
            groups.setdefault((str(p["system"]), int(p["threads"])), []).append(p)
    out = []
    for (system, threads), pts in sorted(groups.items()):
        for x_key in ("online_bytes", "online_e2e_ms"):
            for row in pareto_frontier(pts, x_key=x_key, y_key=metric):
                out.append({"frontier": x_key, "system": system, "threads": threads, **row})
    return out


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------


def _load_eval_inputs(ds: Dataset, max_queries: int | None) -> tuple[np.ndarray, np.ndarray, dict, Sequence[str], list[str]]:
    if max_queries is not None:
        positive_int("max_queries", max_queries)
    vectors, queries, qrels, docs, qids = load_inputs(ds.inputs)
    n_q = len(queries) if max_queries is None else min(len(queries), max_queries)
    return vectors, np.ascontiguousarray(queries[:n_q], dtype=np.float32), qrels, docs, qids[:n_q]


def _ratio(token: str) -> float:
    """Parse an ``α_2 / α_1`` ratio given as a decimal or a fraction (``0.25``, ``1/4``)."""
    try:
        return float(Fraction(token))
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError(f"ratio must be a number or a fraction like 1/4, got {token!r}") from exc


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``sweep``, ``timing``, ``compare``, and ``export``; invariant: returns 0 on success."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dataset", choices=sorted(DATASETS), required=True)
        p.add_argument("--inputs", type=Path, default=None, help="`palette prepare` folder (default: preset)")
        p.add_argument("--cache-dir", type=Path, action="append", default=None,
                       help="StageCache dir; repeat to add read caches (first is written; default: preset)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--kmeans-train-size", type=int, default=None, help="K-means sample rows (default: all N)")
        p.add_argument("--rho", type=float, default=DEFAULT_RHO, help="capacity expansion ρ (H = ceil(ρN / K))")
        p.add_argument("--rho2", type=float, default=None,
                       help="Hop-2 duplication ρ_2 (K_2 = ceil(ρ_2 N / H_2), P_2 at ρ_2; default: --rho)")
        p.add_argument("--h2", type=int, default=None,
                       help="Hop-2 cell width H_2 replacing the preset's H_2 rule (still needs H_2 < H_1)")
        p.add_argument("--b1", type=int, default=None, help="Hop-1 residual code bytes B_1 (default: preset, 16)")
        p.add_argument("--bc", type=int, default=None, help="centroid code bytes B_c (default: preset, 32)")

    p_sw = sub.add_parser("sweep")
    common(p_sw)
    p_sw.add_argument("--output", type=Path, required=True)
    p_sw.add_argument("--budgets-mib", type=float, nargs="+", default=None)
    p_sw.add_argument("--b2", type=int, nargs="+", default=None)
    p_sw.add_argument("--kappa", type=float, nargs="+", default=None,
                      help="K_2 = round(κ K_1) overrides, one build each, replacing the preset H_2 rule")
    p_sw.add_argument("--alpha1", type=float, nargs="+", default=None,
                      help="Hop-1 α_1 grid (default: ALPHA1_GRID = 0.25..64); infeasible values are skipped")
    p_sw.add_argument(
        "--alpha2-ratios",
        type=_ratio,
        nargs="+",
        default=list(ALPHA2_RATIOS),
        help="α_2 / α_1 ratios, e.g. 1/16 1/8 1/4 1/2 1 2 (default: 1 1/2 1/4 1/8 1/16 1/32); infeasible pairs skipped",
    )
    p_sw.add_argument("--max-queries", type=int, default=None, help="evaluate the first N queries (default: preset)")
    p_sw.add_argument("--hop1-bundle-rows", type=int, default=1,
                      help="Hop-1 ReInsPIRe row bundling: 1 unbundled, 0 ChooseBundleFactor, >= 2 explicit")
    p_sw.add_argument("--hop2-bundle-rows", type=int, default=1,
                      help="Hop-2 ReInsPIRe row bundling (re-costs cached unbundled points without a search)")

    p_tm = sub.add_parser("timing")
    common(p_tm)
    p_tm.add_argument("--out", type=Path, required=True)
    p_tm.add_argument("--point", type=Point.parse, action="append", required=True, help="BUDGET_MIB,B2,ALPHA1,ALPHA2[,KAPPA]")
    p_tm.add_argument("--threads", type=int, nargs="+", default=list(DEFAULT_THREADS))
    p_tm.add_argument("--profile", default="loopback")
    p_tm.add_argument("--bundle-rows", type=int, default=None)
    p_tm.add_argument("--no-check-idle", action="store_true")
    p_tm.add_argument("--dry-run", action="store_true")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    p_cmp.add_argument("--artifacts", type=Path, required=True, help="tracked artifacts/<ds> dir (read only)")
    p_cmp.add_argument("--timing-out", type=Path, required=True)
    p_cmp.add_argument("--sweep-csv", type=Path, required=True)
    p_cmp.add_argument("--output", type=Path, required=True)

    p_ex = sub.add_parser("export")
    p_ex.add_argument("--out", type=Path, required=True)
    p_ex.add_argument("--dest", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "export":
        print(f"exported {len(export_runs(args.out, args.dest))} runs to {args.dest}")
        return 0
    ds = DATASETS[args.dataset]
    if args.cmd == "compare":
        metrics = sorted({ds.headline, "R@10", "R@100", "RR@100"})
        pts = [*palette2_points(args.timing_out, args.sweep_csv, metrics),
               *one_hop_points(args.artifacts, metrics),
               *baseline_points(args.artifacts, metrics)]  # fmt: skip
        args.output.mkdir(parents=True, exist_ok=True)
        write_table(args.output / "points.csv", pts)
        write_table(args.output / "frontiers.csv", compare_frontiers(pts, ds.headline))
        print(f"wrote {len(pts)} points to {args.output}")
        return 0
    if args.h2 is not None and getattr(args, "kappa", None):
        raise ValueError("--h2 sets the H_2 rule, which --kappa replaces: pass at most one")
    ds = replace(
        ds,
        h2=args.h2 if args.h2 is not None else ds.h2,
        inputs=args.inputs if args.inputs is not None else ds.inputs,
        caches=tuple(args.cache_dir) if args.cache_dir is not None else ds.caches,
        kmeans_train_size=args.kmeans_train_size if args.kmeans_train_size is not None else ds.kmeans_train_size,
        b1=args.b1 if args.b1 is not None else ds.b1,
        bc=args.bc if args.bc is not None else ds.bc,
    )
    if args.cmd == "sweep":
        ds = replace(ds, max_queries=args.max_queries if args.max_queries is not None else ds.max_queries)
        x, q, qrels, docs, qids = _load_eval_inputs(ds, ds.max_queries)
        run_palette2_sweep(x, q, qrels, ds, doc_ids=docs, query_ids=qids, budgets_mib=args.budgets_mib,
                           b2_values=args.b2, kappas=args.kappa, alphas1=args.alpha1, alpha2_ratios=args.alpha2_ratios,
                           rho=args.rho, rho2=args.rho2, bundle_rows=(args.hop1_bundle_rows, args.hop2_bundle_rows),
                           seed=args.seed, output_dir=args.output)  # fmt: skip
    elif args.cmd == "timing":
        counts = run_palette2_timing(args.out, args.point, ds, threads=args.threads, profile=args.profile,
                                     bundle_rows=args.bundle_rows, rho=args.rho, rho2=args.rho2, seed=args.seed,
                                     check_idle=not args.no_check_idle,
                                     dry_run=args.dry_run)  # fmt: skip
        print(json.dumps(counts, sort_keys=True), file=sys.stderr)
    return 0


__all__ = [
    "ALPHA1_GRID",
    "ALPHA2_RATIOS",
    "DATASETS",
    "Dataset",
    "Point",
    "cached_layout_fn",
    "compare_frontiers",
    "layout_costs",
    "plan_cells",
    "plan_config",
    "point_key",
    "probe_fields",
    "probe_grid",
    "run_palette2_sweep",
    "run_palette2_timing",
    "server_ram_estimate",
    "shared_dict_b2",
]


if __name__ == "__main__":
    raise SystemExit(main())
