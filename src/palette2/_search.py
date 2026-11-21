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

"""Process-safe on-demand compilation and ctypes binding for ``_search.cc``."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from palette._cpp_ext import (
    F32_P,
    FP_EXACT_OPENMP_FLAGS,
    I32_P,
    I64_P,
    U8_P,
    VOID_P,
    CppExtension,
    as_c,
    check_status,
)

COMPILE_FLAGS = FP_EXACT_OPENMP_FLAGS
_I64 = ctypes.c_int64


class Palette2VariantSpec(ctypes.Structure):
    """One Hop-2 variant (mirrors ``Palette2VariantSpec`` in ``_search.cc``); ``top_k < 0`` keeps all."""

    _fields_ = [(name, _I64) for name in ("p2", "top_k", "max_out")] + [
        (name, VOID_P)
        for name in ("ptrs1", "order2", "offsets2", "out_positions", "out_scores", "out_lengths", "out_n_hits")
    ]


_SEARCH_SCALARS = ("n_queries", "metric_l2", "cells2_width", "d_eff", "b_c", "b1", "b2", "k1", "h1", "p1", "k2", "h2")
_SEARCH_ARRAYS = (
    "q_rot", "lut_cent", "books_cent", "books_res1_t", "halves_res1", "books_res2_t", "halves_res2",
    "code_u1", "res_codes1", "code_u2", "res_codes2", "cells2_docs", "winners", "base1_win",
)


class Palette2SearchArgs(ctypes.Structure):
    """Shared Hop-1 inputs (mirrors ``Palette2SearchArgs`` in ``_search.cc``)."""

    _fields_ = (
        [(name, _I64) for name in (*_SEARCH_SCALARS, "n_variants")]
        + [(name, VOID_P) for name in _SEARCH_ARRAYS]
        + [("variants", ctypes.POINTER(Palette2VariantSpec))]
    )


_EXT = CppExtension(
    "palette2_search",
    Path(__file__).with_name("_search.cc"),
    COMPILE_FLAGS,
    {
        "palette2_route_hop1_multi": [_I64] * 4 + [F32_P, U8_P, I32_P, I32_P, I64_P, I32_P, F32_P],
        "palette2_search_from_hop1": [ctypes.POINTER(Palette2SearchArgs)],
    },
)
ensure_palette2_search_so = _EXT.ensure_so
load_palette2_search_ext = _EXT.load


def route_hop1_multi(
    lut_cent: np.ndarray,
    code_u1: np.ndarray,
    routes: Sequence[tuple[int, np.ndarray]],
    *,
    cache_dir: Path | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Compute Hop-1 per-color ``(winners, base1_win)`` for multiple colorings in one ``base1`` pass.

    Invariant: for every ``(p1, colors1)`` in ``routes``, ``winners[:, c]`` and ``base1_win[:, c]``
    match ``first_max_per_group(adc_exact(lut_cent[q], code_u1), ...)`` to 0 ULP.
    """
    if not routes:
        return []
    lut_c = as_c(lut_cent, np.float32)
    cu1_c = as_c(code_u1, np.uint8)
    n_queries, b_c, n_cw = lut_c.shape
    k1, b_c_u1 = cu1_c.shape
    if n_cw != 256 or b_c_u1 != b_c:
        raise ValueError("lut_cent must be (Q, B_c, 256) matching code_u1 (K_1, B_c)")

    n_routes = len(routes)
    p1_arr = np.asarray([int(p1) for p1, _ in routes], dtype=np.int32)
    colors_stack = np.empty((n_routes, k1), dtype=np.int32)
    for r, (_, col) in enumerate(routes):
        col_arr = np.asarray(col, dtype=np.int32)
        if col_arr.shape != (k1,):
            raise ValueError(f"colors1[{r}] must have shape ({k1},), got {col_arr.shape}")
        colors_stack[r] = col_arr

    offsets = np.zeros(n_routes + 1, dtype=np.int64)
    np.cumsum(p1_arr, out=offsets[1:])
    total_p1 = int(offsets[-1])

    winners_all = np.empty((n_queries, total_p1), dtype=np.int32)
    base1_all = np.empty((n_queries, total_p1), dtype=np.float32)
    if n_queries > 0:
        lib = load_palette2_search_ext(cache_dir=cache_dir)
        rc = lib.palette2_route_hop1_multi(
            n_queries,
            k1,
            b_c,
            n_routes,
            lut_c.ctypes.data_as(F32_P),
            cu1_c.ctypes.data_as(U8_P),
            p1_arr.ctypes.data_as(I32_P),
            colors_stack.ctypes.data_as(I32_P),
            offsets.ctypes.data_as(I64_P),
            winners_all.ctypes.data_as(I32_P),
            base1_all.ctypes.data_as(F32_P),
        )
        check_status(rc, "palette2_route_hop1_multi")

    return [
        (
            np.ascontiguousarray(winners_all[:, int(offsets[r]) : int(offsets[r + 1])]),
            np.ascontiguousarray(base1_all[:, int(offsets[r]) : int(offsets[r + 1])]),
        )
        for r in range(n_routes)
    ]


def search_from_hop1(
    *,
    metric: str,
    q_rot: np.ndarray,
    lut_cent: np.ndarray,
    books_cent: np.ndarray | None,
    books_res1_t: np.ndarray,
    halves_res1: np.ndarray | None,
    books_res2_t: np.ndarray,
    halves_res2: np.ndarray | None,
    code_u1: np.ndarray | None,
    res_codes1: np.ndarray,
    code_u2: np.ndarray,
    res_codes2: np.ndarray,
    cells2_docs: np.ndarray,
    winners: np.ndarray,
    base1_win: np.ndarray,
    variants: Sequence[tuple[int, int | None, np.ndarray, np.ndarray, np.ndarray]],
    cache_dir: Path | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Run Hop-1 residual scoring once, then Bridge + Hop-2 scoring + dedup top-k per variant.

    ``variants`` items are ``(p2, top_k, ptrs1, order2, offsets2)``.
    Returns ``[(positions, scores, lengths, n_hits), ...]`` per variant.
    """
    if not variants:
        return []
    l2 = metric == "l2"
    cells2_dtype = np.int32 if isinstance(cells2_docs, np.ndarray) and cells2_docs.dtype == np.int32 else np.int64
    f32, u8 = np.float32, np.uint8
    specs: list[tuple[str, np.ndarray | None, type]] = [
        ("q_rot", q_rot, f32), ("lut_cent", lut_cent, f32), ("books_res1_t", books_res1_t, f32),
        ("books_res2_t", books_res2_t, f32), ("res_codes1", res_codes1, u8), ("code_u2", code_u2, u8),
        ("res_codes2", res_codes2, u8), ("cells2_docs", cells2_docs, cells2_dtype),
        ("winners", winners, np.int32), ("base1_win", base1_win, f32),
    ]
    if l2:  # Missing L2-only inputs stay NULL and are rejected by the kernel.
        specs += [("books_cent", books_cent, f32), ("halves_res1", halves_res1, f32),
                  ("halves_res2", halves_res2, f32), ("code_u1", code_u1, u8)]
    arrays = {name: as_c(arr, dt) for name, arr, dt in specs if arr is not None}
    n_queries, d_eff = arrays["q_rot"].shape
    k1, h1, b1 = arrays["res_codes1"].shape
    k2, h2, b2 = arrays["res_codes2"].shape

    variant_specs = (Palette2VariantSpec * len(variants))()
    keep_alive: list[object] = []
    outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for spec, (p2, top_k, ptrs1, order2, offsets2) in zip(variant_specs, variants, strict=True):
        p2_i = int(p2)
        top_k_i = -1 if top_k is None else max(0, int(top_k))
        max_out = p2_i * h2 if top_k_i < 0 else min(top_k_i, p2_i * h2)
        inputs = (as_c(ptrs1, np.uint16), as_c(order2, np.int64), as_c(offsets2, np.int64))
        out_pos = np.empty((n_queries, max_out), dtype=np.int64)
        out_sc = np.empty((n_queries, max_out), dtype=np.float32)
        out_len = np.empty(n_queries, dtype=np.int32)
        out_hit = np.empty(n_queries, dtype=np.int32)
        spec.p2, spec.top_k, spec.max_out = p2_i, top_k_i, max_out
        spec.ptrs1, spec.order2, spec.offsets2 = (arr.ctypes.data for arr in inputs)
        if max_out > 0:
            spec.out_positions, spec.out_scores = out_pos.ctypes.data, out_sc.ctypes.data
        spec.out_lengths, spec.out_n_hits = out_len.ctypes.data, out_hit.ctypes.data
        keep_alive.append(inputs)
        outputs.append((out_pos, out_sc, out_len, out_hit))

    if n_queries > 0:
        args = Palette2SearchArgs(
            n_queries=n_queries, metric_l2=int(l2), cells2_width=arrays["cells2_docs"].itemsize, d_eff=d_eff,
            b_c=arrays["lut_cent"].shape[1], b1=b1, b2=b2, k1=k1, h1=h1, p1=arrays["winners"].shape[1],
            k2=k2, h2=h2, n_variants=len(variants),
            variants=ctypes.cast(variant_specs, ctypes.POINTER(Palette2VariantSpec)),
            **{name: arr.ctypes.data for name, arr in arrays.items()},
        )
        rc = load_palette2_search_ext(cache_dir=cache_dir).palette2_search_from_hop1(ctypes.byref(args))
        check_status(rc, "palette2_search_from_hop1")
    return outputs


__all__ = [
    "COMPILE_FLAGS",
    "ensure_palette2_search_so",
    "load_palette2_search_ext",
    "route_hop1_multi",
    "search_from_hop1",
]
