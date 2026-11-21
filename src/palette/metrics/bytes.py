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

"""ReInsPIRe t=1 wire-byte models and Palette index cost accounting."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from palette.config import VALID_COLORINGS, Coloring, DType
from palette.metrics.server_work import (
    RING_DEGREE,
    SOURCE_REVISIONS,
    TILE_BYTES,
    from_geometry,
    packing_counts,
    positive_float,
    positive_int,
    reinspire_response_layout,
    reinspire_selector_plan,
    resolve_reinspire_bundle,
    resolve_request_layout,
    server_work_from_geometry,
    validate_bundle_rows,
)
from palette.reinspire_profile import PROFILE_ID, response_bytes
from palette.representations.pq import pq_client_bytes

if TYPE_CHECKING:
    from palette.storage import Index

DTYPE_ITEMSIZE = {"fp32": 4, "fp16": 2, "int8": 1}
DEFAULT_RHO = 2.0  # capacity expansion rho: K * H ~= rho * N
DEFAULT_ALPHA = 1.0  # candidate factor alpha: S = P * H ~= alpha * sqrt(rho * N)
ALPHA_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)  # Fixed per-cell alpha grid (``alpha_grid``)
MAX_COLORS = 65_536  # 1-hop color labels are uint16, so ids 0 .. 65535


class InfeasibleGeometry(ValueError):
    """Raised when a planned geometry cannot be built (budget too small, or probe/color limits exceeded)."""


REINSPIRE_KEY_BITS = 52
REINSPIRE_RESPONSE_BODY_BITS = 18


_SHARED_ASSUMPTIONS = {
    "keys_reused_across_requests": False,
    "key_scope": "one fresh key bundle shared across all selector slots per request",
    "selector_masks": "distinct predetermined CRS mask per slot; fixed across requests",
    "packing": "tight fields within rows; zero-pad to whole plaintext polynomials",
    "client_budget": "PIR keys are separate from retrieval index state",
}


def request_assumptions() -> dict:
    """Return baseline per-request PIR modeling assumptions.

    Invariant: ``keys_reused_across_requests`` is ``False`` (one fresh key bundle per request).
    """
    return _SHARED_ASSUMPTIONS | {
        "batched_request_adapter": "external protocol sources with native/ workload adapter",
        "selector_reuse": "same selector across tiles of the SAME selected row",
        "excluded": "transport framing, server statistics, server setup/database upload",
    }


def communication(key_bundle: int, selectors: int, download: int) -> dict:
    """Build upload, download, and total communication byte dictionary.

    Invariant: ``total_communication_bytes == upload_bytes + download_bytes``.
    """
    return {
        "key_bundle_upload_bytes": key_bundle,
        "selector_upload_bytes": selectors,
        "upload_bytes": key_bundle + selectors,
        "download_bytes": download,
        "total_communication_bytes": key_bundle + selectors + download,
    }


def _polynomial_bytes(coefficients: int, bits: int) -> int:
    return (coefficients * bits + 7) // 8


def compute_reinspire_costs(
    rows: Sequence[int] | None = None,
    row_bytes: int | None = None,
    *,
    corpus_documents: int | None = None,
    rows_per_query: Sequence[int] | None = None,
    docs_per_row: int | None = None,
    payload_bits_per_doc: int | None = None,
    bundle_rows: int = 1,
) -> dict:
    """Cost one retrieval under ReInsPIRe t=1 at ring degree 2048 (with optional/auto row bundling).

    Accepts ``(rows, row_bytes)`` or the four request-layout keywords (see ``resolve_request_layout``).
    """
    br = validate_bundle_rows(bundle_rows)
    layout = resolve_request_layout(
        rows,
        row_bytes,
        corpus_documents=corpus_documents,
        rows_per_query=rows_per_query,
        docs_per_row=docs_per_row,
        payload_bits_per_doc=payload_bits_per_doc,
    )
    real_rows = layout["rows_per_query"]
    rein_bundle = resolve_reinspire_bundle(
        real_rows,
        layout["row_payload_bytes"],
        bundle_rows=br,
        degree=RING_DEGREE,
    )
    bundle = rein_bundle["bundle_rows"]
    phys_rows = rein_bundle["physical_rows"]
    phys_c = rein_bundle["physical_columns"]
    sel_bits = rein_bundle["selector_bits"]
    centered_db = rein_bundle["centered_db"]
    selector_sizes = rein_bundle["selector_bytes_per_query"]
    key_bundle = rein_bundle["key_bundle_upload_bytes"]
    reply = response_bytes(max(phys_rows))
    row_bits = layout["H"] * layout["payload_bits_per_doc"]
    sel_plan = reinspire_selector_plan(
        phys_rows, RING_DEGREE, selector_bits=sel_bits
    )
    phys_row_bytes = (
        rein_bundle["bundled_row_u16"] * 2
        if bundle > 1
        else layout["row_payload_bytes"]
    )
    resp_layout = reinspire_response_layout(
        layout["P"], phys_row_bytes, RING_DEGREE
    )
    response_ciphertexts = rein_bundle["response_ciphertexts"]
    comm = communication(
        key_bundle, sum(selector_sizes), response_ciphertexts * reply
    )
    return {
        **comm,
        "bundle_rows": bundle,
        "selector_bits": sel_bits,
        "centered_db": centered_db,
        "selector_groups": sel_plan["selector_groups"],
        "grouped_rlwe_samples": sel_plan["grouped_rlwe_samples"],
        "ungrouped_rlwe_samples": sel_plan["ungrouped_rlwe_samples"],
        "max_colors_per_group": sel_plan["max_colors_per_group"],
        "plaintext_modulus": 65536,
        "plaintext_bytes_per_polynomial": TILE_BYTES,
        "row_padding_bits": phys_c * TILE_BYTES * 8 - bundle * row_bits,
        "response_columns": phys_c,
        "response_ciphertexts": response_ciphertexts,
        "response_ciphertext_bytes": reply,
        "response_bytes_per_query": phys_c * reply,
        "server_storage_bytes": rein_bundle["server_storage_bytes"],
        "status": "modeled",
        "accounting": "headerless packed polynomial coefficients; per request; one fresh key bundle",
        "implementation": "reference ReInsPIRe C++",
        "source_revision": SOURCE_REVISIONS["reinspire"],
        **layout,
        "physical_rows_per_query": phys_rows,
        "packing": packing_counts(
            real_rows,
            layout["H"],
            layout["payload_bits_per_doc"],
            RING_DEGREE,
            bundle_rows=br,
        ),
        "response_layout": resp_layout,
        "ring_degree": RING_DEGREE,
        "ciphertext_bits": 52,
        "response_mask_bits": rein_bundle["response_mask_bits"],
        "response_body_bits": REINSPIRE_RESPONSE_BODY_BITS,
        "interpolation_degree": 1,
        "packing_gadget_bits": 17,
        "protocol_profile": PROFILE_ID,
        "packing_gadget_digits": 2,
        "selector_bytes_per_query": selector_sizes,
        "reinspire_selector_groups": sel_plan["groups"],
        "assumptions": request_assumptions()
        | {
            "p65536_scope": "fixed t=1 profile",
            "row_padding": "real-height selector tables; online database contracts round_up(R, 32) rows",
            "response_packing": "cross-color LWE concatenation before Inspire ring packing",
        },
    }


def reinspire_from_geometry(
    geometry: Mapping, *, bundle_rows: int = 1
) -> dict:
    """Compute ReInsPIRe t=1 communication costs from an index geometry mapping.

    Invariant: delegates to ``from_geometry(geometry, ...)``.
    """
    br = validate_bundle_rows(bundle_rows)
    return from_geometry(
        geometry, lambda **kw: compute_reinspire_costs(**kw, bundle_rows=br)
    )


def flatten_pir_costs(costs: Mapping) -> dict:
    """Project ``costs["reinspire"]`` scalars and ``costs["server_work"]`` counts into ``reinspire_*`` CSV columns.

    Invariant: emits only scalar values suitable for ``csv.DictWriter``.
    """
    model, work = costs.get("reinspire", {}), costs.get("server_work", {})
    flat = {
        f"reinspire_{k}": v for k, v in model.items() if not isinstance(v, (dict, list))
    }
    flat["server_work_status"] = work.get("status")
    flat.update({f"reinspire_{unit}": n for unit, n in work.get("counts", {}).items()})
    return flat


def _validate_geometry(
    dimension: int,
    pq_m: int,
    n_bits: int,
    opq_dim: int | None,
    dtype: str,
) -> int:
    if dtype not in DTYPE_ITEMSIZE:
        raise ValueError(f"dtype must be one of {tuple(DTYPE_ITEMSIZE)}, got {dtype!r}")
    if dimension <= 0 or pq_m <= 0 or not 1 <= n_bits <= 16:
        raise ValueError("dimension and pq_m must be positive and n_bits in [1, 16]")
    width = dimension if opq_dim is None else int(opq_dim)
    if width <= 0 or width % pq_m != 0:
        raise ValueError(
            f"effective width {width} must be positive and divisible by pq_m={pq_m}"
        )
    return width


def _effective_codewords(
    n_bits: int, n_codewords: int | None, n_train: int | None
) -> int:
    if n_codewords is not None:
        return int(n_codewords)
    return min(1 << n_bits, int(n_train)) if n_train is not None else (1 << n_bits)


def dictionary_bytes(
    dimension: int,
    pq_m: int,
    *,
    n_bits: int = 8,
    opq_dim: int | None = None,
    dtype: str = "fp32",
    n_codewords: int | None = None,
    n_train: int | None = None,
) -> int:
    """Return client dictionary bytes; invariant: equals codebook bytes plus optional OPQ projection bytes in dtype."""
    width = _validate_geometry(dimension, pq_m, n_bits, opq_dim, dtype)
    return pq_client_bytes(
        pq_m,
        _effective_codewords(n_bits, n_codewords, n_train),
        width,
        raw_dim=dimension if opq_dim is not None else None,
        dtype=dtype,  # type: ignore[arg-type]
    )


def choose_k(
    documents: int,
    dimension: int,
    pq_m: int | None,
    budget_bytes: int,
    *,
    n_bits: int = 8,
    opq_dim: int | None = None,
    dtype: str = "fp32",
    colored: bool = True,
    n_codewords: int | None = None,
    n_train: int | None = None,
) -> int:
    """Pick the largest cluster count K; invariant: 1 <= K <= N and client_state_bytes(K) <= budget_bytes."""
    if documents < 1 or dimension < 1:
        raise ValueError(
            f"documents and dimension must be >= 1, got {documents}, {dimension}"
        )
    if pq_m is None:
        side = 0
        per_centroid = 4 * int(dimension) + (2 if colored else 0)
    else:
        side = dictionary_bytes(
            dimension,
            pq_m,
            n_bits=n_bits,
            opq_dim=opq_dim,
            dtype=dtype,
            n_codewords=n_codewords,
            n_train=n_train,
        )
        per_centroid = math.ceil(int(pq_m) * int(n_bits) / 8) + (2 if colored else 0)
    k = min(int(documents), (int(budget_bytes) - side) // per_centroid)
    if k < 1:
        raise InfeasibleGeometry(
            f"budget {budget_bytes} B cannot fit dictionary ({side} B) + 1 centroid ({per_centroid} B)"
        )
    return k


def _check_counts(documents: int, k: int, rho: float) -> None:
    positive_int("documents", documents)
    positive_int("k", k)
    if positive_float("rho", rho) < 1.0:
        raise ValueError(f"rho must be >= 1.0, got {rho}")


def choose_h(documents: int, k: int, *, rho: float = DEFAULT_RHO) -> int:
    """Pick the cell capacity ``H = min(N, max(1, ceil(rho * N / K)))`` shared by Palette and Palette^2.

    Invariant: ``K * H >= N`` (for ``rho >= 1``) and ``1 <= H <= N``.
    """
    _check_counts(documents, k, rho)
    return min(int(documents), max(1, math.ceil(rho * documents / k)))


def alpha_min(documents: int, k: int, *, rho: float = DEFAULT_RHO) -> float:
    """Return the feasibility floor ``alpha_min = sqrt(rho * N) / K``: ``alpha >= alpha_min`` iff ``P >= 1`` unclamped."""
    _check_counts(documents, k, rho)
    return math.sqrt(rho * documents) / k


def choose_p(documents: int, k: int, alpha: float, *, rho: float = DEFAULT_RHO) -> int:
    """Pick the probe (color) count ``P = max(1, floor(alpha * K / sqrt(rho * N) + 1/2))`` (half-up rounding).

    Invariant: ``1 <= P <= min(K, 65536)``; raises ``InfeasibleGeometry`` above that (1-hop color labels are uint16)
    and ``ValueError`` for ``alpha <= 0``. ``alpha < alpha_min`` clamps to ``P = 1``.
    """
    _check_counts(documents, k, rho)
    x = positive_float("alpha", alpha) * k / math.sqrt(rho * documents)
    p = max(1, math.floor(x + 0.5))
    if p > min(k, MAX_COLORS):
        raise InfeasibleGeometry(f"alpha={alpha:g} gives P={p} > min(K={k}, {MAX_COLORS})")
    return p


def realized_alpha(documents: int, p: int, h: int, *, rho: float = DEFAULT_RHO) -> float:
    """Return the realized candidate factor ``alpha_hat = P * H / sqrt(rho * N)``."""
    _check_counts(documents, 1, rho)
    return p * h / math.sqrt(rho * documents)


def alpha_grid(documents: int, k: int, *, rho: float = DEFAULT_RHO) -> tuple[float, ...]:
    """Return ``ALPHA_GRID`` filtered to feasible candidate factors for ``(N, K, rho)``.

    Invariant: keeps ``a in ALPHA_GRID`` satisfying ``a >= alpha_min(documents, k, rho=rho)`` and
    ``choose_p(documents, k, a, rho=rho) <= min(k, 65536)``, so ``choose_p`` never raises on the grid and
    distinct ``alpha`` give distinct ``P``.
    """
    floor = alpha_min(documents, k, rho=rho)
    return tuple(a for a in ALPHA_GRID if a >= floor and _p_fits(documents, k, a, rho=rho))


def _p_fits(documents: int, k: int, alpha: float, *, rho: float) -> bool:
    try:
        choose_p(documents, k, alpha, rho=rho)
    except InfeasibleGeometry:
        return False
    return True


@dataclass(frozen=True)
class GeometryPlan:
    """Planned index geometry for one ``(budget, bytes_per_doc, alpha)`` point at capacity expansion ``rho``.

    Invariant: ``n_probe == choose_p(N, n_clusters, alpha, rho)``, ``alpha_hat == realized_alpha(N, n_probe,
    max_cluster_size, rho)``, ``alpha_feasible == (alpha >= alpha_min(N, n_clusters, rho))`` and
    ``coloring == 'off'`` iff ``n_probe == 1``.
    """

    n_clusters: int
    max_cluster_size: int
    n_probe: int
    coloring: Coloring
    alpha: float
    alpha_hat: float
    alpha_feasible: bool

    @property
    def num_colors(self) -> int | None:
        """``IndexConfig.num_colors`` for this plan: ``n_probe`` when colored, else ``None``."""
        return None if self.coloring == "off" else self.n_probe


def plan_geometry(
    documents: int,
    dimension: int,
    budget_bytes: int,
    bytes_per_doc: int,
    *,
    alpha: float = DEFAULT_ALPHA,
    rho: float = DEFAULT_RHO,
    opq_dim: int | None = None,
    dtype: str = "fp32",
    n_train: int | None = None,
    coloring: Coloring = "localsearch",
) -> GeometryPlan:
    """Plan K, H, P for 8-bit PQ codes of ``bytes_per_doc`` bytes under a colored client state budget.

    Invariant: ``K = choose_k``, ``H = choose_h(N, K, rho)`` and ``P = choose_p(N, K, alpha, rho)`` (both raise
    ``InfeasibleGeometry``); ``alpha < alpha_min`` clamps to ``P = 1`` and records ``alpha_feasible = False``.
    """
    alpha = positive_float("alpha", alpha)
    if coloring not in VALID_COLORINGS:
        raise ValueError("coloring must be 'off', 'equitable', or 'localsearch'")
    k = choose_k(
        documents,
        dimension,
        bytes_per_doc,
        budget_bytes,
        n_bits=8,
        opq_dim=opq_dim,
        dtype=dtype,
        colored=True,
        n_train=n_train,
    )
    h = choose_h(documents, k, rho=rho)
    p = choose_p(documents, k, alpha, rho=rho)
    return GeometryPlan(
        k,
        h,
        p,
        "off" if p == 1 else coloring,
        alpha=alpha,
        alpha_hat=realized_alpha(documents, p, h, rho=rho),
        alpha_feasible=alpha >= alpha_min(documents, k, rho=rho),
    )


def _client_state_components(
    k: int,
    dimension: int,
    m_subvectors: int | None,
    *,
    n_bits: int = 8,
    opq_dim: int | None = None,
    dtype: DType = "fp32",
    colored: bool = True,
    n_codewords: int | None = None,
    n_train: int | None = None,
) -> tuple[int, int, int]:
    if k < 1 or dimension < 1:
        raise ValueError("k and dimension must be >= 1")
    color_bytes = 2 * int(k) if colored else 0
    if m_subvectors is None:
        router_bytes = 4 * int(k) * int(dimension)
        inner_bytes = 0
    else:
        if m_subvectors < 1 or not 1 <= n_bits <= 16:
            raise ValueError("m_subvectors must be >= 1 and n_bits in [1, 16]")
        width = int(dimension) if opq_dim is None else int(opq_dim)
        inner_bytes = pq_client_bytes(
            int(m_subvectors),
            _effective_codewords(n_bits, n_codewords, n_train),
            width,
            raw_dim=int(dimension) if opq_dim is not None else None,
            dtype=dtype,
        )
        router_bytes = math.ceil(int(k) * int(m_subvectors) * int(n_bits) / 8)
    return int(router_bytes), int(inner_bytes), int(color_bytes)


def client_state_bytes(
    k: int,
    dimension: int,
    m_subvectors: int | None,
    *,
    n_bits: int = 8,
    opq_dim: int | None = None,
    dtype: DType = "fp32",
    colored: bool = True,
    n_codewords: int | None = None,
    n_train: int | None = None,
) -> int:
    """Compute canonical client index state bytes (router + inner dictionary + 2-byte uint16 color labels).

    Invariant: ``color_bytes == 2 * k`` when ``colored`` else ``0``; returns ``router_bytes + inner_bytes + color_bytes``.
    """
    router_bytes, inner_bytes, color_bytes = _client_state_components(
        k,
        dimension,
        m_subvectors,
        n_bits=n_bits,
        opq_dim=opq_dim,
        dtype=dtype,
        colored=colored,
        n_codewords=n_codewords,
        n_train=n_train,
    )
    return router_bytes + inner_bytes + color_bytes


def compute_index_costs(
    index: Index,
    n_probe: int | None = None,
    *,
    bundle_rows: int = 1,
    threads: int = 1,
) -> dict:
    """Compute logical client/wire costs, PIR byte models, and server work for a Palette ``Index``.

    Invariant: ``client_state_bytes == client_router_bytes + client_inner_bytes + client_color_bytes``;
    geometry ``H`` is the stored cell width ``index.h_eff = min(max_cluster_size, N)``.
    """
    br = validate_bundle_rows(bundle_rows)
    t = positive_int("threads", threads)
    cfg = index.config
    k, h = index.n_cells, index.h_eff
    requested = cfg.n_probe if n_probe is None else n_probe
    if requested < 1:
        raise ValueError("n_probe must be positive")
    counts = None
    if index.colors is not None:
        p = index.p_eff
        if n_probe is not None and n_probe != p:
            raise ValueError(f"colored indexes require n_probe={p}")
        labels, populations = np.unique(index.colors, return_counts=True)
        counts = {
            str(int(lbl)): int(cnt)
            for lbl, cnt in zip(labels, populations, strict=True)
        }
    else:
        p = index.p_eff if n_probe is None else min(n_probe, k)
    selectors, passes, slots = (
        (k if counts is not None else p * k),
        (1 if counts is not None else p),
        k * h,
    )
    books = index.codebooks
    router, inner, color_bytes = _client_state_components(
        k,
        index.dim,
        cfg.m_subvectors,
        n_bits=cfg.n_bits,
        opq_dim=cfg.opq_dim,
        dtype=cfg.dtype,
        colored=counts is not None,
        n_codewords=int(books.shape[1]),
    )
    code_bits = cfg.m_subvectors * cfg.n_bits
    upload, download = math.ceil(selectors / 8), math.ceil(p * h * code_bits / 8)
    geometry = {
        "K": k,
        "P": p,
        "H": h,
        "colored": counts is not None,
        "rows_per_color": counts,
        "stored_assignments": int(index.n_members.sum()),
        "corpus_documents": index.n_docs,
        "inner_width": cfg.m_subvectors,
        "pq_code_bits": code_bits,
        "pq_code_bytes": code_bits / 8,
        "payload_bits_excluding_ids": code_bits,
        "payload_bytes_excluding_ids": code_bits / 8,
    }
    costs = {
        "accounting": "logical; not ciphertext sizes, measured wire bytes, or latency",
        "protocol": "codes_down",
        "dtype": cfg.dtype,
        "client_router_bytes": router,
        "client_inner_bytes": inner,
        "client_color_bytes": color_bytes,
        "client_outer_bytes": router + color_bytes,
        "client_state_bytes": router + inner + color_bytes,
        "upload_bytes": upload,
        "download_bytes": download,
        "total_communication_bytes": upload + download,
        "n_queries": p,
        "selector_cells": selectors,
        "server_scan_passes": passes,
        "server_work_ops": passes * slots,
        "server_work_unit": "record touch",
        "padded_slots": slots,
        "geometry": geometry,
        "assumptions": {
            "bit_packing": "tight across fields; configured PQ bit widths",
            "document_ids_included": False,
            "pca_score_field_bits": None,
        },
    }
    costs["reinspire"] = reinspire_from_geometry(geometry, bundle_rows=br)
    costs["server_work"] = server_work_from_geometry(
        geometry, threads=t, bundle_rows=br
    )
    return costs
