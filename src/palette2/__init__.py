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

"""Palette^2: a coverage hop over ``K_1`` coarse cells, then a precision hop over ``K_2`` narrow cells.

Both hops are ordinary 1-row-per-color Palette tables. One shared ``int8`` rotation ``R`` feeds three ``int8``
PQ codebooks: ``CB_cent`` (``B_c`` subvectors, Hop-1 and Hop-2 centroids), ``CB_res1`` (``B_1``, Hop-1
residuals) and ``CB_res2`` (``B_2``, Hop-2 residuals). Only Hop-2 rows carry ``doc_id``s:

- Hop-1 row (``W_1 = (B_1 + 4) H_1``): ``[res codes: H_1 x B_1 u8 | ptrs: H_1 x (<u2 color_2, <u2 row_2)]``, each
  pointer naming the slot document's primary Hop-2 cell.
- Hop-2 row (``W_2 = B_c + H_2 (B_2 + 4)``): ``[code_u2: B_c u8 | res codes: H_2 x B_2 u8 | doc_ids: H_2 x <u4]``,
  so the client deduplicates its hits online and returns corpus positions.

Row ``r`` of color ``c`` is the ``r``-th cell of color ``c`` in ascending cell id. Every slot is real
(``pad_cells`` fills every cell and ``H_h <= N``), so rows carry no sentinel or slot mask.

The online query path (``q_rot``, LUTs, ADC sums, routing, bridge, top-k) uses the sequential float32 primitives
``rotate_exact`` / ``half_norms`` / ``lut_exact`` / ``adc_exact``, which the 1-hop reference client
``bench.jobs.reference_lut`` / ``reference_route`` / ``reference_topk`` shares, so the native ``pal-inspire-client``
and ``pal2-inspire-client`` match them bit for bit.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from palette.clustering import ClusterLayout, build_clusters, color_centroids
from palette.config import Coloring, IndexConfig, Metric
from palette.grouping import color_row_chunks, first_max_per_group, group_by_color
from palette.math import BATCH_SIZE, fit_pca, kmeans_fit
from palette.metrics.bytes import (
    DEFAULT_RHO,
    InfeasibleGeometry,
    choose_h,
    choose_p,
    compute_reinspire_costs,
)
from palette.metrics.retrieval import (
    DEFAULT_METRICS,
    compute_retrieval_metrics,
    judged_qrels,
    positions_to_run,
)
from palette.metrics.server_work import (
    balanced_rows,
    compute_pir_server_work,
    positive_float,
    positive_int,
)
from palette.representations.base import sample_rows
from palette.representations.pq import (
    Int8Tables,
    dequantize_projection_int8,
    eigenvalue_allocation,
    fit_pq,
    pq_client_bytes,
    pq_encode,
    pq_encode_prepared,
    prepare_pq_encoder,
    quantize_projection_int8,
)
from palette.storage import sha256_file, write_json
from palette2._search import route_hop1_multi, search_from_hop1

N_CODEWORDS = 256  # n_bits = 8
MAX_U16 = 65_535
MAX_U32 = 2**32 - 1
LayoutFn = Callable[[np.ndarray, IndexConfig], ClusterLayout]


# ---------------------------------------------------------------------------------------------------------------
# Configuration, byte accounting, and geometry planning
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Palette2Config:
    """Every parameter that defines a Palette^2 index.

    Invariant: ``h2 < h1``, ``1 <= p_h <= k_h``, ``p1, p2 <= 65535``, ``ceil(k2 / p2) <= 65535`` (``uint16``
    pointers), and ``opq_dim`` is a multiple of ``lcm(bc, b1, b2)``; ``n_bits = 8`` and ``dtype = 'int8'``;
    ``N <= 2**32 - 1`` (``uint32`` Hop-2 ``doc_id``s) is checked at build.
    """

    k1: int
    h1: int
    k2: int
    h2: int
    b2: int
    p1: int
    p2: int
    opq_dim: int
    metric: Metric = "ip"
    bc: int = 32
    b1: int = 16
    n_bits: int = 8
    dtype: str = "int8"
    coloring: Coloring = "localsearch"
    train_size: int | None = 1_000_000
    kmeans_train_size: int | None = None
    seed: int = 0
    encoder: str = "msmarco-distilbert-base-tas-b"
    normalize: bool = False

    def __post_init__(self) -> None:
        ints = ("k1", "h1", "k2", "h2", "b2", "p1", "p2", "opq_dim", "bc", "b1")
        for name in ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int")
        if self.metric not in ("ip", "l2"):
            raise ValueError("metric must be 'ip' or 'l2'")
        if self.n_bits != 8 or self.dtype != "int8":
            raise ValueError("Palette^2 requires n_bits=8 and dtype='int8'")
        if self.coloring not in ("localsearch", "equitable"):
            raise ValueError("coloring must be 'localsearch' or 'equitable'")
        if self.h2 >= self.h1:
            raise ValueError("Hop-2 cells must be narrower than Hop-1 cells (h2 < h1)")
        if self.p1 > self.k1 or self.p2 > self.k2 or max(self.p1, self.p2) > MAX_U16:
            raise ValueError("need 1 <= p_h <= k_h and p_h <= 65535")
        if -(-self.k2 // self.p2) > MAX_U16:
            raise ValueError("Hop-2 rows per color ceil(k2 / p2) must fit uint16")
        if self.opq_dim % self.n_sub:
            raise ValueError(f"opq_dim must be a multiple of lcm(bc, b1, b2) = {self.n_sub}")
        for name in ("train_size", "kmeans_train_size"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be >= 1 or None")

    @property
    def n_sub(self) -> int:
        """Subvector count ``lcm(bc, b1, b2)`` over which the shared rotation balances variance."""
        return math.lcm(self.bc, self.b1, self.b2)

    @property
    def row_bytes(self) -> tuple[int, int]:
        """Server row widths ``(W_1, W_2) = ((b1 + 4) h1, bc + h2 (b2 + 4))``."""
        return (self.b1 + 4) * self.h1, self.bc + self.h2 * (self.b2 + 4)

    def hop(self, hop: int) -> tuple[int, int, int, int]:
        """Return ``(K, H, P, B_res)`` of ``hop`` in ``{1, 2}``."""
        if hop == 1:
            return self.k1, self.h1, self.p1, self.b1
        if hop == 2:
            return self.k2, self.h2, self.p2, self.b2
        raise ValueError("hop must be 1 or 2")

    def hop_config(self, hop: int) -> IndexConfig:
        """Return the standard 1-hop ``IndexConfig`` whose ``ClusterLayout`` is this hop's table."""
        k, h, p, _ = self.hop(hop)
        return IndexConfig(
            encoder=self.encoder,
            normalize=self.normalize,
            metric=self.metric,
            n_clusters=k,
            max_cluster_size=h,
            n_probe=p,
            coloring=self.coloring,
            num_colors=p,
            seed=self.seed,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Palette2Config:
        """Validate and construct a ``Palette2Config`` from a mapping."""
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown Palette2Config fields: {sorted(unknown)}")
        return cls(**values)


def palette2_dict_bytes(
    dimension: int,
    opq_dim: int,
    b2: int,
    *,
    bc: int = 32,
    b1: int = 16,
    n_codewords: int = N_CODEWORDS,
) -> int:
    """Return ``S_dict``: the ``int8`` rotation ``R`` plus the three ``int8`` codebooks (``pq_client_bytes`` rules).

    Invariant: ``R`` costs ``opq_dim * dimension + 4 * opq_dim`` and each codebook of ``B`` subvectors costs
    ``n_codewords * opq_dim + 4 * (opq_dim + B)``.
    """
    rotation = opq_dim * dimension + 4 * opq_dim
    books = sum(pq_client_bytes(b, n_codewords, opq_dim, dtype="int8") for b in (bc, b1, b2))
    return int(rotation + books)


def palette2_cells(
    documents: int,
    dimension: int,
    budget_bytes: int,
    b2: int,
    *,
    h2: int | None = None,
    kappa: float | None = None,
    rho: float = DEFAULT_RHO,
    rho2: float | None = None,
    b1: int = 16,
    bc: int = 32,
    opq_dim: int | None = None,
    dict_b2: int | None = None,
) -> tuple[int, int, int, int]:
    """Plan the cells ``(K_1, H_1, K_2, H_2)`` from the client budget ``Γ``, ``B_2`` and one Hop-2 rule.

    Invariant: ``K_1 = min(N, floor((Γ - S_dict(B_2')) / (B_c + 2)))`` with ``B_2' = max(B_2, dict_b2)``
    (``dict_b2`` defaults to ``B_2``), so the client state ``S_dict(B_2) + (B_c + 2) K_1`` never exceeds ``Γ`` and
    every ``B_2 <= dict_b2`` at one ``Γ`` gets the same ``(K_1, H_1)``; ``H_1 = choose_h(N, K_1, ρ)``. Hop 2 takes
    exactly one of the ``H_2`` rule, ``K_2 = choose_h(N, H_2, ρ_2)`` (cells and rows swapped, as in 1-hop Palette),
    or the ``κ`` override, ``K_2 = floor(κ K_1 + 1/2)`` and ``H_2 = choose_h(N, K_2, ρ_2)``. ``ρ_2`` (``rho2``,
    default ``ρ``) is Hop 2's own duplication ``K_2 H_2 ~= ρ_2 N``. Raises ``InfeasibleGeometry`` if ``K_1 < 1``,
    ``κ K_1 > N``, ``K_2 < 1`` or ``H_2 >= H_1``.
    """
    if (h2 is None) == (kappa is None):
        raise ValueError("pass exactly one of h2 (H_2 rule) or kappa (K_2 = round(kappa * K_1))")
    rho_2 = rho if rho2 is None else rho2
    d_eff = dimension if opq_dim is None else opq_dim
    reserve_b2 = b2 if dict_b2 is None else max(b2, positive_int("dict_b2", dict_b2))
    s_dict = palette2_dict_bytes(dimension, d_eff, reserve_b2, bc=bc, b1=b1)
    k1 = min(documents, (budget_bytes - s_dict) // (bc + 2))
    if k1 < 1:
        raise InfeasibleGeometry(f"budget {budget_bytes} B cannot fit S_dict ({s_dict} B) + one Hop-1 cell")
    h1 = choose_h(documents, k1, rho=rho)
    if kappa is None:
        k2 = choose_h(documents, h2, rho=rho_2)  # type: ignore[arg-type]  # h2 is set: exactly one of h2 / kappa
    else:
        kappa = positive_float("kappa", kappa)
        if kappa * k1 > documents:
            raise InfeasibleGeometry(f"kappa * K_1 = {kappa:g} * {k1} exceeds N = {documents}")
        k2 = math.floor(kappa * k1 + 0.5)
        if k2 < 1:
            raise InfeasibleGeometry(f"kappa = {kappa:g} gives K_2 = 0 at K_1 = {k1}")
        h2 = choose_h(documents, k2, rho=rho_2)
    if h2 >= h1:
        raise InfeasibleGeometry(f"Hop-2 cells must be narrower than Hop-1 cells, got H_2 = {h2} >= H_1 = {h1}")
    return k1, h1, k2, h2


def plan_palette2_geometry(
    documents: int,
    dimension: int,
    budget_bytes: int,
    b2: int,
    alpha1: float,
    alpha2: float,
    *,
    h2: int | None = None,
    kappa: float | None = None,
    rho: float = DEFAULT_RHO,
    rho2: float | None = None,
    b1: int = 16,
    bc: int = 32,
    opq_dim: int | None = None,
    dict_b2: int | None = None,
    **config_kwargs: Any,
) -> Palette2Config:
    """Plan a ``Palette2Config`` from ``(Γ, B_2, α_1, α_2)`` and exactly one of ``h2`` / ``kappa``.

    Invariant: the cells are ``palette2_cells`` (``dict_b2`` reserves that ``B_2``'s dictionary in ``K_1``) and
    ``P_1 = choose_p(N, K_1, α_1, ρ)``, ``P_2 = choose_p(N, K_2, α_2, ρ_2)`` (``ρ_2 = rho2``, default ``ρ``).
    Raises ``InfeasibleGeometry`` on any ``palette2_cells`` failure, ``P_h > min(K_h, 65535)`` or
    ``ceil(K_2 / P_2) > 65535`` (uint16 ``row_2`` pointers).
    """
    k1, h1, k2, h2 = palette2_cells(
        documents, dimension, budget_bytes, b2, h2=h2, kappa=kappa, rho=rho, rho2=rho2, b1=b1, bc=bc,
        opq_dim=opq_dim, dict_b2=dict_b2,
    )  # fmt: skip
    rho_2 = rho if rho2 is None else rho2
    p1, p2 = (choose_p(documents, k, a, rho=r) for k, a, r in ((k1, alpha1, rho), (k2, alpha2, rho_2)))
    if max(p1, p2) > MAX_U16:
        raise InfeasibleGeometry(f"P_1 = {p1} / P_2 = {p2} exceed {MAX_U16}")
    if -(-k2 // p2) > MAX_U16:
        raise InfeasibleGeometry(f"Hop-2 rows per color ceil(K_2 / P_2) = {-(-k2 // p2)} exceed {MAX_U16}")
    d_eff = dimension if opq_dim is None else opq_dim
    return Palette2Config(
        k1=k1, h1=h1, k2=k2, h2=h2, b2=b2, p1=p1, p2=p2, opq_dim=d_eff, bc=bc, b1=b1, **config_kwargs
    )


# ---------------------------------------------------------------------------------------------------------------
# Exact float32 query arithmetic (shared by search, reference_query, and the native client contract)
# ---------------------------------------------------------------------------------------------------------------


def rotate_exact(queries: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Return ``q_rot = q R^T`` accumulated sequentially over input dims ``j = 0 .. d-1`` in float32."""
    q = np.asarray(queries, dtype=np.float32)
    acc = np.zeros(q.shape[:-1] + (rotation.shape[0],), dtype=np.float32)
    for j in range(rotation.shape[1]):
        acc += q[..., j : j + 1] * rotation[:, j]
    return acc


def half_norms(books: np.ndarray) -> np.ndarray:
    """Return ``0.5f * sum_j book[s, k, j]^2`` (sequential float32 over ``j``) of ``(B, 256, dsub)`` codebooks."""
    norm = np.zeros(books.shape[:2], dtype=np.float32)
    for j in range(books.shape[2]):
        norm += books[:, :, j] * books[:, :, j]
    return np.float32(0.5) * norm


def lut_exact(vectors: np.ndarray, books: np.ndarray, halves: np.ndarray | None) -> np.ndarray:
    """Build ``(..., B, 256)`` ADC LUTs of ``(..., d_eff)`` vectors, summing ``dsub`` products in float32.

    Invariant: IP when ``halves is None``; otherwise L2 as ``acc - halves`` (``halves = half_norms(books)``).
    """
    n_sub, n_cw, dsub = books.shape
    v = np.asarray(vectors, dtype=np.float32).reshape(*np.shape(vectors)[:-1], n_sub, dsub)
    acc = np.zeros(v.shape[:-1] + (n_cw,), dtype=np.float32)
    for j in range(dsub):
        acc += v[..., j : j + 1] * books[:, :, j]
    return acc if halves is None else acc - halves


def adc_exact(lut: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Sum ``lut[s, codes[..., s]]`` sequentially over ``s`` in float32.

    Invariant: a 2D ``(B, 256)`` lut scores ``codes`` of any leading shape; a 3D ``(R, B, 256)`` lut scores
    ``(R, ..., B)`` codes row by row.
    """
    acc = np.zeros(codes.shape[:-1], dtype=np.float32)
    if lut.ndim == 2:
        for s in range(codes.shape[-1]):
            acc += lut[s][codes[..., s]]
        return acc
    rows = np.arange(len(lut)).reshape((-1,) + (1,) * (codes.ndim - 2))
    for s in range(codes.shape[-1]):
        acc += lut[rows, s, codes[..., s]]
    return acc


def reconstruct_exact(codes: np.ndarray, books: np.ndarray) -> np.ndarray:
    """Concatenate ``books[s, codes[..., s], :]`` over ``s`` into ``(..., d_eff)`` float32 vectors."""
    n_sub, _, dsub = books.shape
    out = books[np.arange(n_sub), codes]  # (..., B, dsub)
    return np.ascontiguousarray(out.reshape(*codes.shape[:-1], n_sub * dsub), dtype=np.float32)


# ---------------------------------------------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Palette2Trace:
    """Bit-exact per-query protocol trace of the reference client.

    Invariant: ``route_1`` are the ``P_1`` Hop-1 winners by ``(-score, cell id)``; ``targets_1[c]`` and
    ``rows_2[c]`` are the fetched row per color; ``hit_mask[c]`` is ``False`` for dummy ``row_2 = 0`` rows;
    ``top_ids`` are unique corpus positions (Hop-2 ``doc_id``s of hit rows), each with the max float32 score of
    its slots, ordered by ``(-score, doc_id)``.
    """

    route_1: np.ndarray
    targets_1: np.ndarray
    rows_2: np.ndarray
    hit_mask: np.ndarray
    top_ids: np.ndarray
    top_scores: np.ndarray


@dataclass(frozen=True, slots=True)
class Palette2Result:
    """Deduplicated ranking of one query.

    Invariant: equals ``reference_query``'s ``(top_ids, top_scores)``: unique corpus ``positions`` ordered by
    ``(-score, position)``; ``n_hit = hit_mask.sum()`` is the number of the ``P_2`` fetched Hop-2 rows that are
    real (not dummy ``row_2 = 0``) rows.
    """

    positions: np.ndarray
    scores: np.ndarray
    n_hit: int


def _primary_cells(layout: ClusterLayout, n_docs: int) -> np.ndarray:
    """Return ``(N,)`` int32/int64 primary cell of every document (``cells[k, :n_members[k]]``)."""
    k, h = layout.cells.shape
    idx_dtype = np.int32 if k <= np.iinfo(np.int32).max else np.int64
    members = np.arange(h)[None, :] < layout.n_members[:, None]
    primary = np.full(n_docs, -1, dtype=idx_dtype)
    primary[layout.cells[members]] = np.repeat(np.arange(k, dtype=idx_dtype), layout.n_members)
    if (primary < 0).any():
        raise ValueError("every document needs exactly one primary cell")
    return primary


def _pad_tables(tables: Int8Tables) -> Int8Tables:
    """Zero-pad int8 codebooks to 256 codewords (the shipped width; accounting always charges 256)."""
    pad = N_CODEWORDS - tables.codebooks.shape[1]
    if not pad:
        return tables
    books = np.pad(tables.codebooks, ((0, 0), (0, pad), (0, 0)))
    return Int8Tables(np.ascontiguousarray(books), tables.codebook_means, tables.codebook_scales)


def default_layout_fn(kmeans_train_size: int | None = None, *, batch_size: int = BATCH_SIZE) -> LayoutFn:
    """Return the uncached layout builder matching ``StageCache.cluster_layout``.

    Invariant: K-means fits ``sample_rows(x, clamp(kmeans_train_size or N, K, N), seed)``, then
    ``build_clusters`` assigns, pads, and colors on all of ``x``.
    """

    def build(x: np.ndarray, cfg: IndexConfig) -> ClusterLayout:
        n_cells = min(cfg.n_clusters, len(x))
        n_train = min(max(kmeans_train_size or len(x), n_cells), len(x))
        init = None
        if n_train < len(x):
            sample = np.ascontiguousarray(sample_rows(x, n_train, cfg.seed), dtype=np.float32)
            init = kmeans_fit(sample, n_cells, batch_size=batch_size, seed=cfg.seed)[1]
        return build_clusters(x, cfg, batch_size=batch_size, initial_centroids=init)

    return build


ARRAYS = (
    "rotation_int8", "rotation_scales",
    *(f"{cb}_{part}" for cb in ("cb_cent", "cb_res1", "cb_res2") for part in ("codebooks", "means", "scales")),
    *(f"hop{h}_{part}" for h in (1, 2) for part in ("cells", "n_members", "centroids", "colors")),
    "code_u1", "code_u2", "res_codes1", "res_codes2", "ptrs1",
)  # fmt: skip
# The probe-independent arrays ``fit_tables`` returns: everything except both hops' layouts and ``ptrs1``.
TABLE_ARRAYS = tuple(name for name in ARRAYS if not name.startswith("hop") and name != "ptrs1")
TablesCache = Callable[[Callable[[], dict[str, np.ndarray]]], Mapping[str, np.ndarray]]


def fit_tables(
    x: np.ndarray, config: Palette2Config, layouts: Sequence[ClusterLayout], *, batch_size: int = BATCH_SIZE
) -> dict[str, np.ndarray]:
    """Fit ``R`` and the three codebooks on ``x`` and encode both hops' centroids and slots (``TABLE_ARRAYS``).

    Invariant: depends only on ``x``, ``(opq_dim, bc, b1, b2, train_size, seed)`` and both layouts' ``cells`` /
    ``n_members`` / ``centroids``, never on their colors or ``(p1, p2)``.
    """
    cfg, vectors = config, np.asarray(x)
    n_docs = len(vectors)
    train = np.ascontiguousarray(sample_rows(vectors, cfg.train_size, cfg.seed), dtype=np.float32)
    components, eigenvalues = fit_pca(train, cfg.opq_dim, batch_size=batch_size, return_eigenvalues=True)
    del train
    order = eigenvalue_allocation(eigenvalues, cfg.n_sub)
    rot_q, rot_s = quantize_projection_int8(np.ascontiguousarray(components[:, order].T, dtype=np.float32))
    del components, eigenvalues, order
    rot = dequantize_projection_int8(rot_q, rot_s)

    def fit_book(values: np.ndarray, n_sub: int) -> tuple[Int8Tables, np.ndarray]:
        res = fit_pq(values, n_sub, 8, train_size=cfg.train_size, dtype="int8", batch_size=batch_size,
                     seed=cfg.seed, return_int8=True)  # fmt: skip
        tables = _pad_tables(res[2])
        return tables, tables.dequantize()[0]

    u_rot = [layout.centroids @ rot.T for layout in layouts]
    cb_cent, books_cent = fit_book(np.concatenate(u_rot), cfg.bc)
    code_u = [pq_encode(u, books_cent, n_bits=8, batch_size=batch_size) for u in u_rot]
    del u_rot
    u_hat = [reconstruct_exact(codes, books_cent) for codes in code_u]

    sample_idx = np.arange(n_docs)
    if cfg.train_size is not None and cfg.train_size < n_docs:
        sample_idx = np.sort(np.random.default_rng(cfg.seed).choice(n_docs, cfg.train_size, replace=False))
    z_train = vectors[sample_idx] @ rot.T
    res_tables, res_codes = [], []
    for h, layout, uh in zip((1, 2), layouts, u_hat, strict=True):
        primary = _primary_cells(layout, n_docs)
        resid_train = z_train - uh[primary[sample_idx]]
        del primary
        if h == 2:
            del z_train, sample_idx
        tables, books = fit_book(resid_train, cfg.hop(h)[3])
        del resid_train
        encoder = prepare_pq_encoder(books)
        k, hh = layout.cells.shape
        n_sub = books.shape[0]
        codes = np.empty((k, hh, n_sub), dtype=np.uint8)
        step = max(1, batch_size // hh)
        for c0 in range(0, k, step):
            cells = layout.cells[c0 : c0 + step]
            resid = (vectors[cells.ravel()] @ rot.T).reshape(*cells.shape, -1) - uh[c0 : c0 + step, None, :]
            resid_flat = resid.reshape(-1, resid.shape[-1])
            if len(resid_flat) <= batch_size:
                flat = pq_encode_prepared(resid_flat, encoder, out_dtype=np.dtype(np.uint8))
            else:
                flat = np.empty((len(resid_flat), n_sub), dtype=np.uint8)
                for r0 in range(0, len(resid_flat), batch_size):
                    flat[r0 : r0 + batch_size] = pq_encode_prepared(
                        resid_flat[r0 : r0 + batch_size], encoder, out_dtype=np.dtype(np.uint8)
                    )
            codes[c0 : c0 + step] = flat.reshape(len(cells), hh, n_sub)
        del encoder
        res_tables.append(tables)
        res_codes.append(codes)

    out = {"rotation_int8": rot_q, "rotation_scales": rot_s}
    for name, tables in zip(("cb_cent", "cb_res1", "cb_res2"), (cb_cent, *res_tables), strict=True):
        out |= {f"{name}_codebooks": tables.codebooks, f"{name}_means": tables.codebook_means,
                f"{name}_scales": tables.codebook_scales}  # fmt: skip
    return out | {"code_u1": code_u[0].astype(np.uint8), "code_u2": code_u[1].astype(np.uint8),
                  "res_codes1": res_codes[0], "res_codes2": res_codes[1]}  # fmt: skip


@dataclass(frozen=True, eq=False)
class Palette2Index:
    """A built Palette^2 index: client state and both hop tables.

    Invariant: ``rotation_int8`` is ``(d_eff, d)``; ``cb_*`` hold 256-codeword ``int8`` codebooks; ``layout_h``
    are colored ``ClusterLayout``s with ``(K_h, H_h)`` cells; ``code_u{1,2}`` are ``(K_h, B_c)`` uint8,
    ``res_codes{1,2}`` ``(K_h, H_h, B_h)`` uint8, and ``ptrs1`` ``(K_1, H_1, 2)`` uint16 primary Hop-2
    ``(color_2, row_2)`` of each Hop-1 slot.
    """

    config: Palette2Config
    rotation_int8: np.ndarray
    rotation_scales: np.ndarray
    cb_cent: Int8Tables
    cb_res1: Int8Tables
    cb_res2: Int8Tables
    layout1: ClusterLayout
    layout2: ClusterLayout
    code_u1: np.ndarray
    code_u2: np.ndarray
    res_codes1: np.ndarray
    res_codes2: np.ndarray
    ptrs1: np.ndarray

    def __post_init__(self) -> None:
        self.validate()
        self._init_cache()

    def _init_cache(
        self,
        *,
        primary_slots: np.ndarray | None = None,
        groups: tuple[
            tuple[np.ndarray, np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray, np.ndarray],
        ]
        | None = None,
    ) -> None:
        cfg = self.config
        books = {name: getattr(self, name).dequantize()[0] for name in ("cb_cent", "cb_res1", "cb_res2")}
        rot = dequantize_projection_int8(self.rotation_int8, self.rotation_scales)
        cache: dict[str, Any] = {
            "rotation": rot,
            **{f"books_{k[3:]}": v for k, v in books.items()},
            "books_res1_T": np.ascontiguousarray(books["cb_res1"].transpose(0, 2, 1), dtype=np.float32),
            "books_res2_T": np.ascontiguousarray(books["cb_res2"].transpose(0, 2, 1), dtype=np.float32),
        }
        for name in ("cent", "res1", "res2"):
            cache[f"halves_{name}"] = half_norms(cache[f"books_{name}"]) if cfg.metric == "l2" else None
        if groups is None:
            assert self.layout1.colors is not None and self.layout2.colors is not None
            cache["groups1"] = group_by_color(self.layout1.colors, cfg.p1)
            cache["groups2"] = group_by_color(self.layout2.colors, cfg.p2)
        else:
            cache["groups1"], cache["groups2"] = groups
        if primary_slots is None:
            primary_slots = _primary_cells(self.layout2, self.n_docs)[self.layout1.cells]
        cache["primary_slots"] = primary_slots
        object.__setattr__(self, "_cache", cache)

    # -- construction -------------------------------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        x: np.ndarray,
        config: Palette2Config,
        *,
        layout_fn: LayoutFn | None = None,
        batch_size: int = BATCH_SIZE,
        tables_cache: TablesCache | None = None,
    ) -> Palette2Index:
        """Fit ``R``, cluster both hops on raw ``x``, fit the three codebooks, and encode every slot.

        Invariant: ``layout_fn(x, config.hop_config(h))`` must return a colored layout of that config
        (default: ``default_layout_fn(config.kmeans_train_size)``); everything except colors and ``ptrs1`` is
        independent of ``(p1, p2)``. ``tables_cache(fit)``, if given, returns ``fit()``'s ``fit_tables`` arrays (or a
        memoized copy of them, e.g. a StageCache entry keyed on the inputs ``fit_tables`` depends on).
        """
        cfg = config
        vectors = np.asarray(x)
        n_docs, dim = vectors.shape if vectors.ndim == 2 else (0, 0)
        if not n_docs or vectors.dtype != np.float32:
            raise ValueError("x must be a non-empty 2D float32 matrix")
        if max(cfg.k1, cfg.h1, cfg.k2) > n_docs or cfg.opq_dim > dim or n_docs > MAX_U32:
            raise ValueError("need k1, h1, k2 <= N <= 2**32 - 1 and opq_dim <= d")
        build_layout = layout_fn or default_layout_fn(cfg.kmeans_train_size, batch_size=batch_size)
        layouts = [build_layout(vectors, cfg.hop_config(h)) for h in (1, 2)]
        for h, layout in zip((1, 2), layouts, strict=True):
            k, hh, p, _ = cfg.hop(h)
            if layout.cells.shape != (k, hh) or layout.colors is None or int(layout.colors.max()) >= p:
                raise ValueError(f"layout_fn returned a Hop-{h} layout that does not match its config")

        def fit() -> dict[str, np.ndarray]:
            return fit_tables(vectors, cfg, layouts, batch_size=batch_size)

        t = fit() if tables_cache is None else tables_cache(fit)
        if set(t) != set(TABLE_ARRAYS):
            raise ValueError(f"tables must hold exactly {TABLE_ARRAYS}")
        books = {cb: Int8Tables(t[f"{cb}_codebooks"], t[f"{cb}_means"], t[f"{cb}_scales"])
                 for cb in ("cb_cent", "cb_res1", "cb_res2")}  # fmt: skip
        primary_slots = _primary_cells(layouts[1], n_docs)[layouts[0].cells]
        assert layouts[0].colors is not None and layouts[1].colors is not None
        groups1 = group_by_color(layouts[0].colors, cfg.p1)
        groups2 = group_by_color(layouts[1].colors, cfg.p2)
        ptrs1 = _hop1_pointers(layouts[0], layouts[1], cfg.p2, n_docs, primary_slots=primary_slots, groups2=groups2)
        inst = cls.__new__(cls)
        fields_map = {
            "config": cfg,
            "rotation_int8": t["rotation_int8"],
            "rotation_scales": t["rotation_scales"],
            **books,
            "layout1": layouts[0],
            "layout2": layouts[1],
            **{name: t[name] for name in ("code_u1", "code_u2", "res_codes1", "res_codes2")},
            "ptrs1": ptrs1,
        }
        for fname, fval in fields_map.items():
            object.__setattr__(inst, fname, fval)
        inst.validate()
        inst._init_cache(primary_slots=primary_slots, groups=(groups1, groups2))
        return inst

    def with_probes(
        self, p1: int, p2: int, *, colors: tuple[np.ndarray, np.ndarray] | None = None
    ) -> Palette2Index:
        """Recolor both stored layouts for ``(p1, p2)`` and rebuild ``ptrs1``; reuses ``R``, codebooks, and codes.

        Invariant: colors equal ``build_clusters(..., base_layout=layout)`` under the new hop configs. ``colors``
        (Hop-1, Hop-2), e.g. memoized per ``(hop, P)`` by the caller, must be exactly those colors; they skip the
        recoloring.
        """
        cfg = replace(self.config, p1=p1, p2=p2)
        layouts = []
        for h, layout in ((1, self.layout1), (2, self.layout2)):
            hop_cfg = cfg.hop_config(h)
            if colors is None:
                hop_colors = color_centroids(
                    layout.centroids, hop_cfg.coloring, hop_cfg.resolved_num_colors, metric=cfg.metric, seed=cfg.seed
                )
            else:
                hop_colors = colors[h - 1]
            layouts.append(replace(layout, colors=hop_colors))
        _validate_hop_layouts(cfg, layouts[0], layouts[1])
        assert layouts[0].colors is not None and layouts[1].colors is not None
        primary_slots = self._cache["primary_slots"]
        groups1 = group_by_color(layouts[0].colors, p1)
        groups2 = group_by_color(layouts[1].colors, p2)
        ptrs = _hop1_pointers(layouts[0], layouts[1], p2, self.n_docs, primary_slots=primary_slots, groups2=groups2)

        inst = type(self).__new__(type(self))
        for f in fields(self):
            object.__setattr__(inst, f.name, getattr(self, f.name))
        object.__setattr__(inst, "config", cfg)
        object.__setattr__(inst, "layout1", layouts[0])
        object.__setattr__(inst, "layout2", layouts[1])
        object.__setattr__(inst, "ptrs1", ptrs)
        cache = dict(self._cache)
        cache["groups1"] = groups1
        cache["groups2"] = groups2
        object.__setattr__(inst, "_cache", cache)
        return inst

    def validate(self) -> None:
        """Check array shapes, dtypes, color balance, and pointer ranges.

        Invariant: raises ``ValueError`` on any inconsistency.
        """
        cfg = self.config
        d_eff = cfg.opq_dim
        expect = {
            "rotation_scales": ((d_eff,), np.float32),
            "code_u1": ((cfg.k1, cfg.bc), np.uint8),
            "code_u2": ((cfg.k2, cfg.bc), np.uint8),
            "res_codes1": ((cfg.k1, cfg.h1, cfg.b1), np.uint8),
            "res_codes2": ((cfg.k2, cfg.h2, cfg.b2), np.uint8),
            "ptrs1": ((cfg.k1, cfg.h1, 2), np.uint16),
        }
        for name, (shape, dtype) in expect.items():
            arr = getattr(self, name)
            if arr.shape != shape or arr.dtype != dtype:
                raise ValueError(f"{name} must be {np.dtype(dtype)} {shape}, got {arr.dtype} {arr.shape}")
        if self.rotation_int8.dtype != np.int8 or self.rotation_int8.shape[0] != d_eff:
            raise ValueError("rotation_int8 must be int8 (opq_dim, d)")
        for name, n_sub in (("cb_cent", cfg.bc), ("cb_res1", cfg.b1), ("cb_res2", cfg.b2)):
            if getattr(self, name).codebooks.shape != (n_sub, N_CODEWORDS, d_eff // n_sub):
                raise ValueError(f"{name} must be int8 ({n_sub}, 256, {d_eff // n_sub})")
        _validate_hop_layouts(cfg, self.layout1, self.layout2)
        rows2 = np.bincount(self.layout2.colors, minlength=cfg.p2)
        for start in range(0, cfg.k1, 65_536):
            sub = self.ptrs1[start : start + 65_536]
            c2, r2 = sub[..., 0], sub[..., 1]
            if int(c2.max()) >= cfg.p2 or (r2 >= rows2[c2]).any():
                raise ValueError("ptrs1 must point at existing Hop-2 rows")

    # -- geometry -----------------------------------------------------------------------------------------------

    @property
    def n_docs(self) -> int:
        """Corpus size ``N``."""
        return int(self.layout1.n_members.sum())

    @property
    def dim(self) -> int:
        """Raw query dimension ``d``."""
        return int(self.rotation_int8.shape[1])

    @property
    def rotation(self) -> np.ndarray:
        """Dequantized float32 ``(d_eff, d)`` rotation ``R``."""
        return self._cache["rotation"]

    def rows_per_color(self, hop: int) -> list[int]:
        """Real table height of every color of ``hop``."""
        return np.diff(self._cache[f"groups{hop}"][1]).astype(int).tolist()

    def cell_at(self, hop: int, color: np.ndarray, row: np.ndarray) -> np.ndarray:
        """Return the cell id stored at ``(color, row)`` of ``hop``."""
        order, offsets, _ = self._cache[f"groups{hop}"]
        return order[offsets[np.asarray(color, dtype=np.int64)] + np.asarray(row, dtype=np.int64)]

    @property
    def dict_bytes(self) -> int:
        """``S_dict`` of the stored ``R`` and codebooks."""
        cfg = self.config
        return palette2_dict_bytes(self.dim, cfg.opq_dim, cfg.b2, bc=cfg.bc, b1=cfg.b1)

    @property
    def client_state_bytes(self) -> int:
        """``Γ = S_dict + K_1 (B_c + 2)``: no Hop-2 client state and no ``doc_id``s."""
        return self.dict_bytes + self.config.k1 * (self.config.bc + 2)

    def row_table(self, hop: int, cells: np.ndarray) -> np.ndarray:
        """Return the ``(len(cells), W_h)`` uint8 server rows of ``cells``."""
        cfg = self.config
        cells = np.asarray(cells, dtype=np.int64)
        if hop == 1:
            ptrs = np.ascontiguousarray(self.ptrs1[cells], dtype="<u2").view(np.uint8)
            parts = [self.res_codes1[cells].reshape(len(cells), -1), ptrs.reshape(len(cells), -1)]
        else:
            doc_ids = np.ascontiguousarray(self.layout2.cells[cells], dtype="<u4").view(np.uint8)
            parts = [self.code_u2[cells], self.res_codes2[cells].reshape(len(cells), -1), doc_ids]
        table = np.concatenate(parts, axis=1)
        assert table.shape[1] == cfg.row_bytes[hop - 1]
        return table

    def color_tables(self, hop: int, chunk_rows: int) -> Iterator[Iterator[np.ndarray]]:
        """Yield, per color ``c`` of ``hop``, an iterator over its ``(rows_per_color(hop)[c], W_h)`` uint8 table in
        row chunks of at most ``chunk_rows`` rows (consume one color's chunks before the next)."""
        order, offsets, _ = self._cache[f"groups{hop}"]
        return color_row_chunks(order, offsets, chunk_rows, functools.partial(self.row_table, hop))

    # -- query --------------------------------------------------------------------------------------------------

    def _prepare(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(q_rot, LUT_cent, base1)`` for a ``(Q, d)`` batch."""
        c = self._cache
        q_rot = rotate_exact(queries, c["rotation"])
        lut_cent = lut_exact(q_rot, c["books_cent"], c["halves_cent"])
        base1 = np.stack([adc_exact(lut, self.code_u1) for lut in lut_cent]) if len(lut_cent) else np.empty(0)
        return q_rot, lut_cent, base1

    def _score_rows(self, hop: int, q_rot: np.ndarray, lut_cent: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Return ``(len(cells), H_h)`` slot scores ``base[c] + ADC(res_lut, res_code)`` of fetched rows."""
        c = self._cache
        code_u = self.code_u1 if hop == 1 else self.code_u2
        res_codes = (self.res_codes1 if hop == 1 else self.res_codes2)[cells]
        books, halves = c[f"books_res{hop}"], c[f"halves_res{hop}"]
        base = adc_exact(lut_cent, code_u[cells])
        if halves is None:
            res = adc_exact(lut_exact(q_rot, books, None), res_codes)
        else:
            res = np.empty(res_codes.shape[:2], dtype=np.float32)
            step = max(1, (1 << 22) // (books.shape[0] * N_CODEWORDS))
            for a in range(0, len(cells), step):
                shifted = q_rot - reconstruct_exact(code_u[cells[a : a + step]], c["books_cent"])
                res[a : a + step] = adc_exact(lut_exact(shifted, books, halves), res_codes[a : a + step])
        return base[:, None] + res

    def _query(self, q_rot: np.ndarray, lut_cent: np.ndarray, base1: np.ndarray) -> Palette2Trace:
        """Run both hops for one query and return its full deduplicated ranking."""
        cfg = self.config
        order1, offsets1, row1 = self._cache["groups1"]
        winners = first_max_per_group(base1, order1, offsets1)  # per color, ascending color
        route_1 = winners[np.lexsort((winners, -base1[winners]))]
        scores1 = self._score_rows(1, q_rot, lut_cent, winners).ravel()
        ptrs = self.ptrs1[winners].reshape(-1, 2).astype(np.int64)
        by = np.lexsort((ptrs[:, 1], -scores1, ptrs[:, 0]))  # color_2, then score desc, then row_2 asc
        first = by[np.r_[True, ptrs[by[1:], 0] != ptrs[by[:-1], 0]]]
        rows_2 = np.zeros(cfg.p2, dtype=np.int64)
        hit = np.zeros(cfg.p2, dtype=bool)
        rows_2[ptrs[first, 0]] = ptrs[first, 1]
        hit[ptrs[first, 0]] = True

        hit_colors = np.flatnonzero(hit)
        cells2 = self.cell_at(2, hit_colors, rows_2[hit_colors])
        scores2 = self._score_rows(2, q_rot, lut_cent, cells2).ravel()
        docs = self.layout2.cells[cells2].ravel().astype(np.int64)  # the rows' uint32 doc_ids
        rank = np.lexsort((docs, -scores2))  # (-score, doc_id): a doc's first slot carries its max score
        _, first = np.unique(docs[rank], return_index=True)
        keep = rank[np.sort(first)]
        return Palette2Trace(
            route_1=route_1.astype(np.int64),
            targets_1=row1[winners].astype(np.int64),
            rows_2=rows_2,
            hit_mask=hit,
            top_ids=docs[keep],
            top_scores=scores2[keep],
        )

    def reference_query(self, query: np.ndarray, top_k: int = 100) -> Palette2Trace:
        """Run the bit-exact 2-RTT reference client on one ``(d,)`` query, keeping the top-``top_k`` documents."""
        q_rot, lut_cent, base1 = self._prepare(np.asarray(query, dtype=np.float32)[None, :])
        trace = self._query(q_rot[0], lut_cent[0], base1[0])
        return replace(trace, top_ids=trace.top_ids[:top_k], top_scores=trace.top_scores[:top_k])

    def search(self, queries: np.ndarray, top_k: int | None = 100, *, batch_size: int = 256) -> list[Palette2Result]:
        """Search a ``(Q, d)`` batch; each result equals ``reference_query(q, top_k)`` bit for bit."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self.dim or not np.isfinite(q).all():
            raise ValueError(f"queries must be a finite (Q, {self.dim}) float32 matrix")
        if len(q) == 0:
            return []
        if top_k is None:
            step = max(1, min(batch_size, (1 << 24) // max(1, self.config.p2 * self.config.h2)))
            out: list[Palette2Result] = []
            for start in range(0, len(q), step):
                session = Palette2SearchSession(self, q[start : start + step], chunk_size=step)
                out.extend(session.search(self, top_k=None))
            return out
        return Palette2SearchSession(self, q, chunk_size=batch_size).search(self, top_k=top_k)

    # -- persistence --------------------------------------------------------------------------------------------

    def arrays(self) -> dict[str, np.ndarray]:
        """Return every stored array by file stem."""
        out = {"rotation_int8": self.rotation_int8, "rotation_scales": self.rotation_scales}
        for name in ("cb_cent", "cb_res1", "cb_res2"):
            tables = getattr(self, name)
            out |= {f"{name}_codebooks": tables.codebooks, f"{name}_means": tables.codebook_means,
                    f"{name}_scales": tables.codebook_scales}  # fmt: skip
        for h, layout in ((1, self.layout1), (2, self.layout2)):
            out |= {f"hop{h}_cells": layout.cells, f"hop{h}_n_members": layout.n_members,
                    f"hop{h}_centroids": layout.centroids, f"hop{h}_colors": layout.colors}  # fmt: skip
        return out | {name: getattr(self, name) for name in ("code_u1", "code_u2", "res_codes1", "res_codes2", "ptrs1")}

    def save(self, directory: str | Path) -> None:
        """Write ``config.json``, one ``.npy`` per array, and ``manifest.json`` (shape, dtype, SHA-256)."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for name, arr in self.arrays().items():
            np.save(path / f"{name}.npy", np.ascontiguousarray(arr), allow_pickle=False)
            manifest[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype),
                              "sha256": sha256_file(path / f"{name}.npy")}  # fmt: skip
        write_json(path / "config.json", self.config.to_dict(), sort_keys=True)
        write_json(path / "manifest.json", {"format": "palette2", "arrays": manifest}, sort_keys=True)

    @classmethod
    def load(cls, directory: str | Path, *, mmap: bool = True) -> Palette2Index:
        """Load a saved index, checking every array against ``manifest.json``."""
        path = Path(directory)
        cfg = Palette2Config.from_dict(json.loads((path / "config.json").read_text(encoding="utf-8")))
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))["arrays"]
        if set(manifest) != set(ARRAYS):
            raise ValueError("manifest.json does not list the Palette^2 arrays")
        a = {}
        for name, meta in manifest.items():
            arr = np.load(path / f"{name}.npy", mmap_mode="r" if mmap else None, allow_pickle=False)
            if list(arr.shape) != meta["shape"] or str(arr.dtype) != meta["dtype"]:
                raise ValueError(f"{name}.npy does not match manifest.json")
            a[name] = arr
        tables = {
            cb: Int8Tables(a[f"{cb}_codebooks"], a[f"{cb}_means"], a[f"{cb}_scales"])
            for cb in ("cb_cent", "cb_res1", "cb_res2")
        }
        layouts = [
            ClusterLayout(a[f"hop{h}_cells"], a[f"hop{h}_n_members"], a[f"hop{h}_centroids"], a[f"hop{h}_colors"])
            for h in (1, 2)
        ]
        return cls(cfg, a["rotation_int8"], a["rotation_scales"], **tables, layout1=layouts[0], layout2=layouts[1],
                   **{name: a[name] for name in ("code_u1", "code_u2", "res_codes1", "res_codes2", "ptrs1")})  # fmt: skip


def _validate_hop_layouts(cfg: Palette2Config, layout1: ClusterLayout, layout2: ClusterLayout) -> None:
    for h, layout in ((1, layout1), (2, layout2)):
        k, hh, p, _ = cfg.hop(h)
        colors = layout.colors
        if (
            layout.cells.shape != (k, hh)
            or colors is None
            or colors.shape != (k,)
            or not np.issubdtype(colors.dtype, np.integer)
            or (len(colors) and int(colors.min()) < 0)
        ):
            raise ValueError(f"Hop-{h} layout must have ({k}, {hh}) cells and (K,) colors")
        sizes = np.bincount(colors, minlength=p)
        if len(sizes) != p or sizes.min() < 1:
            raise ValueError(f"Hop-{h} colors must cover 0 .. {p - 1}")
        if h == 2 and int(sizes.max()) > MAX_U16 + 1:
            raise ValueError("Hop-2 rows per color ceil(k2 / p2) must fit uint16")


def _hop1_pointers(
    layout1: ClusterLayout,
    layout2: ClusterLayout,
    p2: int,
    n_docs: int,
    *,
    primary_slots: np.ndarray | None = None,
    groups2: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Return ``(K_1, H_1, 2)`` uint16 ``(color_2, row_2)`` of each Hop-1 slot document's primary Hop-2 cell."""
    colors2 = layout2.colors
    assert colors2 is not None
    slots = _primary_cells(layout2, n_docs)[layout1.cells] if primary_slots is None else primary_slots
    row2 = group_by_color(np.asarray(colors2, dtype=np.int64), p2)[2] if groups2 is None else groups2[2]
    colors2_u16 = np.asarray(colors2, dtype=np.uint16)
    row2_u16 = np.asarray(row2, dtype=np.uint16)
    ptrs = np.empty((*slots.shape, 2), dtype=np.uint16)
    ptrs[..., 0] = colors2_u16[slots]
    ptrs[..., 1] = row2_u16[slots]
    return ptrs


def _colors_key(p1: int, colors1: np.ndarray) -> tuple[int, bytes]:
    c_i32 = colors1 if colors1.dtype == np.int32 and colors1.flags.c_contiguous else np.ascontiguousarray(colors1, dtype=np.int32)
    return int(p1), hashlib.sha1(memoryview(c_i32)).digest()


class Palette2SearchSession:
    """Query-prepared OpenMP C++ search session across probe configurations of one Palette^2 build.

    Invariant: ``search`` / ``search_group`` / ``search_group_arrays`` produce results bit-identical
    (0 ULP on ``positions``, ``scores``, and ``n_hit``) to ``[index.reference_query(q, top_k) for q in queries]``
    while computing ``(q_rot, lut_cent, base1)`` once per build and Hop-1 residual slot scores once per ``P_1``.
    """

    def __init__(self, base_index: Palette2Index, queries: np.ndarray, *, chunk_size: int = 256) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != base_index.dim or not np.isfinite(q).all():
            raise ValueError(f"queries must be a finite (Q, {base_index.dim}) float32 matrix")
        self.base_index = base_index
        self.n_queries = len(q)
        cfg = base_index.config
        c = base_index._cache
        self.q_rot = np.empty((self.n_queries, cfg.opq_dim), dtype=np.float32)
        self.lut_cent = np.empty((self.n_queries, cfg.bc, N_CODEWORDS), dtype=np.float32)
        for start in range(0, self.n_queries, chunk_size):
            end = min(self.n_queries, start + chunk_size)
            qr = rotate_exact(q[start:end], c["rotation"])
            self.q_rot[start:end] = qr
            self.lut_cent[start:end] = lut_exact(qr, c["books_cent"], c["halves_cent"])
        self._routes: dict[tuple[int, bytes], tuple[np.ndarray, np.ndarray]] = {}

    def _check_compatible(self, index: Palette2Index) -> None:
        b = self.base_index
        if (
            index.rotation_int8 is not b.rotation_int8
            or index.code_u1 is not b.code_u1
            or index.code_u2 is not b.code_u2
            or index.res_codes1 is not b.res_codes1
            or index.res_codes2 is not b.res_codes2
            or index.layout1.cells is not b.layout1.cells
            or index.layout2.cells is not b.layout2.cells
        ):
            raise ValueError("index does not share base_index tables and layouts")

    def prepare_routes(self, hop1_colorings: Sequence[tuple[int, np.ndarray]]) -> None:
        """Compute Hop-1 ``(winners, base1_win)`` for all given ``(p1, colors1)`` pairs in one ``base1`` pass."""
        pending_keys: list[tuple[int, bytes]] = []
        pending_routes: list[tuple[int, np.ndarray]] = []
        seen: set[tuple[int, bytes]] = set()
        for p1, colors1 in hop1_colorings:
            key = _colors_key(p1, colors1)
            if key not in self._routes and key not in seen:
                seen.add(key)
                pending_keys.append(key)
                pending_routes.append((int(p1), colors1))
        if not pending_routes:
            return
        computed = route_hop1_multi(self.lut_cent, self.base_index.code_u1, pending_routes)
        for key, pair in zip(pending_keys, computed, strict=True):
            self._routes[key] = pair

    def search_group_arrays(
        self, indices: Sequence[Palette2Index], top_k: int | None = 100
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Search one or more ``Palette2Index`` variants sharing Hop-1 coloring, returning dense arrays per variant.

        Returns ``[(positions, scores, lengths, n_hits), ...]`` where ``positions`` is ``(Q, max_out)`` int64
        padded with ``-1`` past ``lengths[q]``.
        """
        if not indices:
            return []
        first = indices[0]
        self._check_compatible(first)
        assert first.layout1.colors is not None
        rkey = _colors_key(first.config.p1, first.layout1.colors)
        for idx in indices[1:]:
            self._check_compatible(idx)
            assert idx.layout1.colors is not None
            if _colors_key(idx.config.p1, idx.layout1.colors) != rkey:
                raise ValueError("all indices in search_group_arrays must share the same Hop-1 (p1, colors)")
        if rkey not in self._routes:
            self.prepare_routes([(first.config.p1, first.layout1.colors)])
        winners, base1_win = self._routes[rkey]
        c = self.base_index._cache
        variants = []
        for idx in indices:
            order2, offsets2, _ = idx._cache["groups2"]
            variants.append((idx.config.p2, top_k, idx.ptrs1, order2, offsets2))
        return search_from_hop1(
            metric=first.config.metric,
            q_rot=self.q_rot,
            lut_cent=self.lut_cent,
            books_cent=c["books_cent"],
            books_res1_t=c["books_res1_T"],
            halves_res1=c["halves_res1"],
            books_res2_t=c["books_res2_T"],
            halves_res2=c["halves_res2"],
            code_u1=self.base_index.code_u1,
            res_codes1=self.base_index.res_codes1,
            code_u2=self.base_index.code_u2,
            res_codes2=self.base_index.res_codes2,
            cells2_docs=self.base_index.layout2.cells,
            winners=winners,
            base1_win=base1_win,
            variants=variants,
        )

    def search_group(
        self, indices: Sequence[Palette2Index], top_k: int | None = 100
    ) -> list[list[Palette2Result]]:
        """Return ``list[Palette2Result]`` for each ``index`` in ``indices``."""
        out: list[list[Palette2Result]] = []
        for pos, sc, lengths, n_hits in self.search_group_arrays(indices, top_k=top_k):
            out.append(
                [
                    Palette2Result(pos[qi, : int(lengths[qi])], sc[qi, : int(lengths[qi])], int(n_hits[qi]))
                    for qi in range(self.n_queries)
                ]
            )
        return out

    def search(self, index: Palette2Index, top_k: int | None = 100) -> list[Palette2Result]:
        """Return ``list[Palette2Result]`` for ``index``."""
        return self.search_group([index], top_k=top_k)[0]


# ---------------------------------------------------------------------------------------------------------------
# Cost accounting
# ---------------------------------------------------------------------------------------------------------------


def compute_palette2_costs(
    index: Palette2Index | Palette2Config,
    *,
    dimension: int | None = None,
    bundle_rows: int | Sequence[int] = 1,
    rows_per_color: Mapping[int, Sequence[int]] | None = None,
    threads: int = 1,
) -> dict[str, Any]:
    """Return per-hop ReInsPIRe wire/storage/server-work costs plus their 2-RTT totals and client state ``Γ``.

    Invariant: each hop is costed as ``compute_reinspire_costs(rows_h, W_h, bundle_rows=b_h)``, so the ``B_c``
    header of ``W_2`` is counted once per row; ``bundle_rows`` is one ``b`` for both hops or a ``(b_1, b_2)`` pair
    (``1`` unbundled, ``0`` ``ChooseBundleFactor``, ``>= 2`` explicit). Each hop sends its own key bundle.
    A ``Palette2Config`` needs ``dimension`` and takes ``rows_per_color`` (``{1: rows_1, 2: rows_2}``, e.g. the
    color counts of the cached colorings), else assumes balanced colors (``floor``/``ceil(K / P)`` rows).
    """
    if isinstance(bundle_rows, Sequence):
        if len(bundle_rows) != 2:
            raise ValueError("bundle_rows must be one int or a (hop-1, hop-2) pair")
        hop_bundle = {1: bundle_rows[0], 2: bundle_rows[1]}
    else:
        hop_bundle = {1: bundle_rows, 2: bundle_rows}
    if isinstance(index, Palette2Index):
        if rows_per_color is not None:
            raise ValueError("rows_per_color is only for a Palette2Config (an index has its own colorings)")
        cfg, dim = index.config, index.dim
        rows = {h: index.rows_per_color(h) for h in (1, 2)}
    else:
        if dimension is None:
            raise ValueError("dimension is required when costing a Palette2Config")
        cfg, dim = index, dimension
        if rows_per_color is None:
            rows = {h: balanced_rows(cfg.hop(h)[0], cfg.hop(h)[2]) for h in (1, 2)}
        else:
            rows = {h: [int(m) for m in rows_per_color[h]] for h in (1, 2)}
            for h in (1, 2):
                k, _, p, _ = cfg.hop(h)
                if len(rows[h]) != p or sum(rows[h]) != k:
                    raise ValueError(f"rows_per_color[{h}] must hold P_{h} = {p} heights summing to K_{h} = {k}")
    dict_bytes = palette2_dict_bytes(dim, cfg.opq_dim, cfg.b2, bc=cfg.bc, b1=cfg.b1)
    hops: dict[str, dict[str, Any]] = {}
    for h, width in zip((1, 2), cfg.row_bytes, strict=True):
        pir = compute_reinspire_costs(rows[h], width, bundle_rows=hop_bundle[h])
        work = compute_pir_server_work(rows[h], width, threads=threads, bundle_rows=hop_bundle[h])
        k, hh, p, b = cfg.hop(h)
        hops[f"hop{h}"] = {"K": k, "H": hh, "P": p, "B": b, "row_bytes": width, "rows_per_color": rows[h],
                           "pir": pir, "server_work": work}  # fmt: skip
    total = {
        key: sum(int(hops[f"hop{h}"]["pir"][key]) for h in (1, 2))
        for key in ("upload_bytes", "download_bytes", "total_communication_bytes", "server_storage_bytes")
    }
    return {
        "protocol": "reinspire",
        "online_rounds": 2,
        "dict_bytes": dict_bytes,
        "hop1_index_bytes": cfg.k1 * (cfg.bc + 2),
        "client_state_bytes": dict_bytes + cfg.k1 * (cfg.bc + 2),
        **total,
        **hops,
    }


def evaluate_palette2(
    index: Palette2Index,
    queries: np.ndarray,
    qrels: dict[str, dict[str, int]],
    *,
    query_ids: Sequence[str] | None = None,
    doc_ids: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    top_k: int | None = 100,
    bundle_rows: int = 1,
) -> dict[str, Any]:
    """Evaluate retrieval metrics of the online-deduplicated ``search`` rankings plus ``compute_palette2_costs``.

    Invariant: every query in ``query_ids`` is in the metric denominator (``compute_retrieval_metrics``);
    ``P_hit`` is the mean over queries of ``n_hit`` (real Hop-2 rows among the ``P_2`` fetched), also per query.
    """
    names = list(DEFAULT_METRICS if metrics is None else metrics)
    qids = list(query_ids) if query_ids is not None else [f"q{i}" for i in range(len(queries))]
    if len(qids) != len(queries) or len(set(qids)) != len(qids):
        raise ValueError("query_ids must be unique and match len(queries)")
    results = dict(zip(qids, index.search(queries, top_k), strict=True))
    runs = {qid: positions_to_run(res.positions, res.scores, doc_ids) for qid, res in results.items()}
    judged = judged_qrels(qrels, qids)
    aggregate, per_query = compute_retrieval_metrics(judged, runs, names)
    return {
        "metrics": aggregate,
        "P_hit": float(np.mean([res.n_hit for res in results.values()])) if results else 0.0,
        "costs": compute_palette2_costs(index, bundle_rows=bundle_rows),
        "per_query": [
            {"query_id": qid, **per_query[qid], "n_retrieved": len(runs[qid]), "n_hit": results[qid].n_hit}
            for qid in qids
        ],
        "runs": runs,
    }


__all__ = [
    "TABLE_ARRAYS",
    "Palette2Config",
    "Palette2Index",
    "Palette2Result",
    "Palette2SearchSession",
    "Palette2Trace",
    "adc_exact",
    "compute_palette2_costs",
    "default_layout_fn",
    "evaluate_palette2",
    "fit_tables",
    "lut_exact",
    "palette2_cells",
    "palette2_dict_bytes",
    "plan_palette2_geometry",
    "reconstruct_exact",
    "rotate_exact",
]
