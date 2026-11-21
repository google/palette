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

"""Source-derived online server work counts for ReInsPIRe t=1."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real

from palette.reinspire_profile import PROFILE_ID, mask_bits
from palette.reinspire_profile import selector_bits as profile_selector_bits

RING_DEGREE = 2048
TILE_BYTES = 2 * RING_DEGREE  # one plaintext polynomial of 16-bit coefficients

SOURCE_REVISIONS = {
    "reinspire": "fe0be7e39855c7fe1501f87a597dcab04da5b6ef",
    "tiptoe": "ba7cae43ab8686328897aabd3b7f861622d8ac8a",
    "pacmann": "5dc056d75ceaeeedba8cbbd6b0b1c0a00a78b674",
}

REINSPIRE_PACKING_KEY_SAMPLES = 4
REINSPIRE_SELECTOR_BITS = 40
REINSPIRE_TALL_SELECTOR_BITS = 42


def positive_int(name: str, value: int) -> int:
    """Validate and return ``value`` as a positive ``int``.

    Invariant: raises ``ValueError`` for booleans, non-integrals, or values ``< 1``.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def nonneg_int(name: str, value: int) -> int:
    """Validate and return ``value`` as a non-negative ``int``.

    Invariant: raises ``ValueError`` for booleans, non-integrals, or values ``< 0``.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return int(value)


def positive_float(name: str, value: float) -> float:
    """Validate and return ``value`` as a finite ``float > 0``.

    Invariant: raises ``ValueError`` for booleans, non-reals, non-finite numbers, or values ``<= 0``.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def validate_bundle_rows(bundle_rows: int | None) -> int:
    """Validate a ReInsPIRe ``bundle_rows`` (``None`` -> ``1``, else an integer ``>= 0``)."""
    if bundle_rows is None:
        return 1
    return nonneg_int("bundle_rows", bundle_rows)


def tile_columns(row_bytes: int, tile_bytes: int = TILE_BYTES) -> int:
    """Return the number of ``tile_bytes`` plaintext columns needed to hold a ``row_bytes`` row.

    Invariant: equals ``ceil(row_bytes / tile_bytes)``.
    """
    return -(-int(row_bytes) // int(tile_bytes))


def request_layout(
    corpus_documents: int,
    rows_per_query: Sequence[int],
    docs_per_row: int,
    payload_bits_per_doc: int,
) -> dict:
    """Validate and summarize per-request PIR table geometry.

    Invariant: ``rows_per_query`` holds the real (possibly unequal) per-color table heights ``R_i``.
    """
    rows = [positive_int("rows_per_query entry", r) for r in rows_per_query]
    if not rows:
        raise ValueError("rows_per_query must not be empty")
    h, bits = (
        positive_int("docs_per_row", docs_per_row),
        positive_int("payload_bits_per_doc", payload_bits_per_doc),
    )
    return {
        "corpus_documents": positive_int("corpus_documents", corpus_documents),
        "P": len(rows),
        "H": h,
        "payload_bits_per_doc": bits,
        "rows_per_query": rows,
        "row_payload_bytes": (h * bits + 7) // 8,
    }


def reinspire_auto_selector_bits(rows: Sequence[int]) -> int:
    """Return default ReInsPIRe selector bits per physical row (``AutoSelectorBits``: 40 for ``<= 4096``, else 42)."""
    real = [positive_int("rows entry", m) for m in rows]
    if not real:
        raise ValueError("rows must be nonempty")
    return profile_selector_bits(max(real))


def reinspire_packed_row_words(row_u16: int, degree: int = RING_DEGREE) -> int:
    """LWE outputs consumed per color row of ``row_u16`` words (``PackedRowWords``: continuous cross-color packing)."""
    u = positive_int("row_u16", row_u16)
    positive_int("degree", degree)
    return u


def reinspire_orig_row_u16(row_payload_bytes: int, degree: int = RING_DEGREE) -> int:
    """Logical u16 words per row before bundling (``ResolveRowU16``)."""
    row_bytes = positive_int("row_payload_bytes", row_payload_bytes)
    positive_int("degree", degree)
    return (row_bytes + 1) // 2


def reinspire_key_bundle_bytes(degree: int = RING_DEGREE) -> int:
    """Upload bytes of one ReInsPIRe key bundle: ``REINSPIRE_PACKING_KEY_SAMPLES`` 52-bit polynomials of ``degree``."""
    d = positive_int("degree", degree)
    return REINSPIRE_PACKING_KEY_SAMPLES * ((d * 52 + 7) // 8)


def reinspire_bundled_wire_bytes(
    rows: Sequence[int],
    row_u16: int,
    bundle: int,
    *,
    selector_bits: int = 0,
    degree: int = RING_DEGREE,
) -> dict:
    """Analytical ReInsPIRe wire bytes for a candidate plaintext row bundle factor (``BundledWireBytes``)."""
    real = [positive_int("rows entry", m) for m in rows]
    if not real:
        raise ValueError("rows must be nonempty")
    u16 = positive_int("row_u16", row_u16)
    b = positive_int("bundle", bundle)
    d = positive_int("degree", degree)
    phys_rows = [(r + b - 1) // b for r in real]
    bits = (
        positive_int("selector_bits", selector_bits)
        if selector_bits
        else reinspire_auto_selector_bits(phys_rows)
    )
    key_bytes = reinspire_key_bundle_bytes(d)
    selector_sizes = [(r * bits + 7) // 8 for r in phys_rows]
    selector_bytes = sum(selector_sizes)
    upload = key_bytes + selector_bytes
    d_row = reinspire_packed_row_words(b * u16, d)
    phys_c = max(1, (b * u16 + d - 1) // d)
    n_resp = (len(real) * d_row + d - 1) // d
    reply_bytes = ((d * mask_bits(max(phys_rows)) + 7) // 8) + ((d * 18 + 7) // 8)
    download = n_resp * reply_bytes
    return {
        "bundle_rows": b,
        "physical_rows": phys_rows,
        "physical_columns": phys_c,
        "bundled_row_u16": b * u16,
        "d_row": d_row,
        "selector_bits": bits,
        "centered_db": True,
        "response_mask_bits": mask_bits(max(phys_rows)),
        "response_body_bits": 18,
        "packing_digit_bits": 17,
        "protocol_profile": PROFILE_ID,
        "response_ciphertexts": n_resp,
        "key_bundle_upload_bytes": key_bytes,
        "selector_bytes_per_query": selector_sizes,
        "selector_upload_bytes": selector_bytes,
        "upload_bytes": upload,
        "download_bytes": download,
        "total_communication_bytes": upload + download,
    }


def reinspire_choose_bundle_factor(
    rows: Sequence[int],
    row_u16: int,
    *,
    selector_bits: int = 0,
    degree: int = RING_DEGREE,
) -> int:
    """Return the wire-optimal ReInsPIRe plaintext row bundle factor in ``[1, 64]`` (``ChooseBundleFactor``)."""
    real = [positive_int("rows entry", m) for m in rows]
    if not real:
        raise ValueError("rows must be nonempty")
    u16 = positive_int("row_u16", row_u16)
    d = positive_int("degree", degree)
    max_rows = max(real)
    if max_rows <= d:
        return 1
    best_b = 1
    best_key: tuple[int, int] | None = None
    for b in range(1, min(64, max_rows) + 1):
        info = reinspire_bundled_wire_bytes(
            real, u16, b, selector_bits=selector_bits, degree=d
        )
        cand_key = (info["total_communication_bytes"], info["response_ciphertexts"])
        if best_key is None or cand_key < best_key:
            best_b = b
            best_key = cand_key
    return best_b


def resolve_reinspire_bundle(
    rows: Sequence[int],
    row_payload_bytes: int,
    *,
    bundle_rows: int = 1,
    degree: int = RING_DEGREE,
) -> dict:
    """Resolve ``bundle_rows`` (``1`` = unbundled default, ``0`` = ``ChooseBundleFactor``, ``>= 2`` = explicit) and bundled geometry."""
    br = validate_bundle_rows(bundle_rows)
    orig_u16 = reinspire_orig_row_u16(row_payload_bytes, degree)
    b = (
        reinspire_choose_bundle_factor(rows, orig_u16, degree=degree)
        if br == 0
        else br
    )
    info = reinspire_bundled_wire_bytes(rows, orig_u16, b, degree=degree)
    phys_rows = info["physical_rows"]
    simd_rows = sum(((m + 31) // 32) * 32 for m in phys_rows)
    storage_bytes = simd_rows * info["d_row"] * 2
    return {
        **info,
        "orig_row_u16": orig_u16,
        "simd_rows": simd_rows,
        "server_storage_bytes": storage_bytes,
    }


def packing_counts(
    rows: Sequence[int],
    docs_per_row: int,
    bits: int,
    degree: int = RING_DEGREE,
    *,
    bundle_rows: int = 1,
) -> dict:
    """Compute byte alignment, plaintext-polynomial occupancy, and ReInsPIRe response utilization.

    Invariant: ``encoded_row_bytes`` is a multiple of ``2 * degree`` bytes (4096B at degree 2048).
    """
    real = [positive_int("rows entry", m) for m in rows]
    if not real:
        raise ValueError("rows must be nonempty")
    row_bits = docs_per_row * bits
    row_bytes, tile_bytes = (row_bits + 7) // 8, degree * 2
    row_u16_coeffs = (row_bytes + 1) // 2
    columns = tile_columns(row_bytes, tile_bytes)
    encoded_row_bytes = columns * tile_bytes
    rein_bundle = resolve_reinspire_bundle(
        real, row_bytes, bundle_rows=bundle_rows, degree=degree
    )
    reinspire_responses = rein_bundle["response_ciphertexts"]
    reinspire_capacity_bytes = reinspire_responses * tile_bytes
    phys_rows = rein_bundle["physical_rows"]
    return {
        "logical_row_bits": row_bits,
        "row_byte_alignment_bits": row_bytes * 8 - row_bits,
        "row_u16_coeffs": row_u16_coeffs,
        "plaintext_columns": columns,
        "plaintext_bytes_per_column": tile_bytes,
        "encoded_row_bytes": encoded_row_bytes,
        "unused_plaintext_bytes_per_row": encoded_row_bytes - row_bytes,
        "row_tile_utilization": row_bits / (encoded_row_bytes * 8),
        "logical_table_rows": sum(real),
        "encoded_table_rows": sum(real),
        "extra_table_rows": 0,
        "logical_database_bytes": sum(real) * row_bytes,
        "encoded_database_bytes": sum(real) * encoded_row_bytes,
        "retrieved_payload_bytes": len(real) * row_bytes,
        "retrieved_plaintext_capacity_bytes": len(real) * encoded_row_bytes,
        "reinspire_response_ciphertexts": reinspire_responses,
        "reinspire_retrieved_capacity_bytes": reinspire_capacity_bytes,
        "reinspire_response_utilization": (len(real) * row_bits)
        / (reinspire_capacity_bytes * 8),
        "reinspire_extra_simd_rows": sum(
            (m + 31) // 32 * 32 - m for m in phys_rows
        ),
    }


def reinspire_response_layout(
    colors: int,
    row_payload_bytes: int,
    degree: int = RING_DEGREE,
) -> dict:
    """Plan continuous cross-color mapping of ``colors`` Stage 1 LWE row outputs onto degree-``degree`` ReInsPIRe RLWE responses.

    Invariant: packs the flat ``colors * ceil(row_payload_bytes / 2)`` LWE stream into contiguous ``degree``-word
    spans regardless of row width, with ``sum(seg['u16_range'][1] - seg['u16_range'][0]) == colors * ceil(row_payload_bytes / 2)``.
    """
    p = positive_int("colors", colors)
    row_bytes = positive_int("row_payload_bytes", row_payload_bytes)
    d = positive_int("degree", degree)
    row_u16 = (row_bytes + 1) // 2
    columns = tile_columns(row_bytes, d * 2)
    total_u16 = p * row_u16
    spans = [(g0, min(g0 + d, total_u16)) for g0 in range(0, total_u16, d)]
    responses: list[dict] = []
    for g0, g1 in spans:
        segments: list[dict] = []
        pos = g0
        while pos < g1:
            c, u0 = divmod(pos, row_u16)
            take = min(row_u16 - u0, g1 - pos)
            coeff0 = pos - g0
            segments.append(
                {
                    "color": c,
                    "u16_range": [u0, u0 + take],
                    "coeff_range": [coeff0, coeff0 + take],
                }
            )
            pos += take
        used = g1 - g0
        responses.append(
            {
                "response_index": len(responses),
                "lwe_range": [g0, g1],
                "used_u16_coeffs": used,
                "padding_u16_coeffs": d - used,
                "segments": segments,
            }
        )
    capacity = len(responses) * d
    return {
        "cross_color": True,
        "colors": p,
        "degree": d,
        "row_payload_bytes": row_bytes,
        "row_u16_coeffs": row_u16,
        "response_columns": columns,
        "response_ciphertexts": len(responses),
        "total_useful_u16_coeffs": total_u16,
        "total_capacity_u16_coeffs": capacity,
        "unused_u16_coeffs": capacity - total_u16,
        "response_utilization": total_u16 / capacity,
        "responses": responses,
    }


def balanced_rows(k: int, p: int) -> list[int]:
    """Split ``k`` cells over ``p`` colors as evenly as possible (``ceil`` rows first, then ``floor``)."""
    q, r = divmod(int(k), int(p))
    return [q + 1] * r + [q] * (int(p) - r)


def _extract_geometry_inputs(geometry: Mapping) -> tuple[int, list[int], int, int | None]:
    """Extract ``(corpus_documents, rows_per_query, docs_per_row, payload_bits_per_doc)`` from a geometry mapping."""
    if "payload_bits_excluding_ids" in geometry:
        bits = geometry["payload_bits_excluding_ids"]
        if bits is None:
            return 0, [], 0, None
        k, p = (positive_int(name, geometry[name]) for name in ("K", "P"))
        counts = geometry["rows_per_color"]
        if geometry["colored"]:
            if isinstance(counts, Mapping):
                counts = list(counts.values())
            if not isinstance(counts, Sequence) or isinstance(counts, (str, bytes)) or len(counts) != p:
                raise ValueError("color populations must match K and P")
            rows = [positive_int("color population", r) for r in counts]
            if sum(rows) != k:
                raise ValueError("color populations must match K and P")
        else:
            rows = [k] * p
        return (
            positive_int("corpus_documents", geometry["corpus_documents"]),
            rows,
            positive_int("H", geometry["H"]),
            positive_int("payload_bits_excluding_ids", bits),
        )
    if "k" in geometry and "h" in geometry and "bytes_per_doc" in geometry:
        k = positive_int("k", geometry["k"])
        p = positive_int("n_probe", geometry.get("n_probe", 1))
        h = positive_int("h", geometry["h"])
        bpd = positive_int("bytes_per_doc", geometry["bytes_per_doc"])
        docs = positive_int("documents", geometry.get("documents", k * h))
        colored = geometry.get("coloring", "localsearch") != "off"
        rows = balanced_rows(k, p) if colored else [k] * p
        return docs, rows, h, bpd * 8
    raise KeyError("payload_bits_excluding_ids")


def from_geometry(geometry: Mapping, compute) -> dict:
    """Dispatch a geometry mapping to ``compute`` after validating color counts.

    Invariant: returns ``status='not_applicable'`` iff the geometry has no PQ payload (PCA scoring).
    """
    corpus_docs, rows, h, bits = _extract_geometry_inputs(geometry)
    if bits is None:
        return {
            "status": "not_applicable",
            "reason": "PCA scoring is not codes-down PIR",
        }
    layout = request_layout(corpus_docs, rows, h, bits)
    result = compute(
        corpus_documents=layout["corpus_documents"],
        rows_per_query=rows,
        docs_per_row=layout["H"],
        payload_bits_per_doc=bits,
    )
    result["assumptions"]["document_ids_included"] = False
    return result


def _split(n: int, k: int, i: int) -> list[int]:
    return [i * n // k, (i + 1) * n // k]


def reinspire_thread_tasks(
    colors: int,
    row_payload_bytes: int,
    threads: int,
    degree: int = RING_DEGREE,
) -> list[dict]:
    """Partition ReInsPIRe online work across ``threads`` workers without cross-thread synchronization.

    Invariant: workers partition response blocks ``[0, N_resp)`` into disjoint contiguous ranges and own
    the exact Stage 1 ``(color, u16_range)`` slices feeding them.
    """
    t = positive_int("threads", threads)
    layout = reinspire_response_layout(colors, row_payload_bytes, degree)
    n_resp = layout["response_ciphertexts"]
    active = min(n_resp, t)
    responses = layout["responses"]
    tasks_out: list[dict] = []
    for w in range(active):
        m0, m1 = _split(n_resp, active, w)
        owned_resps = responses[m0:m1]
        lwe0 = owned_resps[0]["lwe_range"][0]
        lwe1 = owned_resps[-1]["lwe_range"][1]
        merged: list[dict] = []
        for resp in owned_resps:
            for seg in resp["segments"]:
                c = seg["color"]
                u0, u1 = seg["u16_range"]
                if (
                    merged
                    and merged[-1]["color"] == c
                    and merged[-1]["u16_range"][1] == u0
                ):
                    merged[-1]["u16_range"][1] = u1
                else:
                    merged.append({"color": c, "u16_range": [u0, u1]})
        tasks_out.append(
            {
                "worker": w,
                "responses": [m0, m1],
                "lwe_range": [lwe0, lwe1],
                "colors": [merged[0]["color"], merged[-1]["color"] + 1],
                "stage1_slices": merged,
            }
        )
    return tasks_out


def reinspire_selector_groups(
    rows: Sequence[int], ring_degree: int = RING_DEGREE
) -> list[dict]:
    """Greedy whole-color interval packing of ReInsPIRe selectors into degree-``ring_degree`` polynomials.

    Invariant: preserves color order; colors ``<= ring_degree`` pack into contiguous disjoint
    ``[offset, offset + rows)`` intervals, while any color ``> ring_degree`` forms a standalone
    multi-sample group with ``num_samples = ceil(rows / ring_degree)`` (``BuildSelectorGroupPlans``).
    """
    real = [positive_int("rows entry", m) for m in rows]
    d = positive_int("ring_degree", ring_degree)
    if not real:
        raise ValueError("rows must be nonempty")
    groups: list[dict] = []
    prev_tall = False
    for color, r in enumerate(real):
        tall = r > d
        if not groups or prev_tall or tall or groups[-1]["total_rows"] + r > d:
            groups.append(
                {
                    "group": len(groups),
                    "colors": (color, color + 1),
                    "total_rows": 0,
                    "num_samples": (r + d - 1) // d if tall else 1,
                    "slices": [],
                }
            )
        grp = groups[-1]
        grp["slices"].append({"color": color, "offset": grp["total_rows"], "rows": r})
        grp["total_rows"] += r
        grp["colors"] = (grp["colors"][0], color + 1)
        prev_tall = tall
    return groups


def reinspire_selector_plan(
    rows: Sequence[int],
    ring_degree: int = RING_DEGREE,
    *,
    selector_bits: int | None = None,
) -> dict:
    """Summarize ReInsPIRe grouped selector encryption counts and RLWE sample reductions.

    Invariant: ``grouped_rlwe_samples == selector_samples + packing_key_samples``.
    """
    real = [positive_int("rows entry", m) for m in rows]
    groups = reinspire_selector_groups(real, ring_degree=ring_degree)
    s_groups = len(groups)
    s_samples = sum(g["num_samples"] for g in groups)
    ungrouped_enc = sum((m + ring_degree - 1) // ring_degree for m in real)
    ungrouped_samples = ungrouped_enc + REINSPIRE_PACKING_KEY_SAMPLES
    grouped_samples = s_samples + REINSPIRE_PACKING_KEY_SAMPLES
    bits = (
        reinspire_auto_selector_bits(real)
        if selector_bits is None
        else positive_int("selector_bits", selector_bits)
    )
    key_bundle_bytes = 4 * ((ring_degree * 52 + 7) // 8)
    selector_bytes = sum((m * bits + 7) // 8 for m in real)
    return {
        "groups": groups,
        "selector_groups": s_groups,
        "selector_samples": s_samples,
        "selector_bits": bits,
        "ungrouped_selector_encryptions": ungrouped_enc,
        "packing_key_samples": REINSPIRE_PACKING_KEY_SAMPLES,
        "grouped_rlwe_samples": grouped_samples,
        "ungrouped_rlwe_samples": ungrouped_samples,
        "selector_encryption_reduction": ungrouped_enc / s_samples,
        "rlwe_sample_reduction": ungrouped_samples / grouped_samples,
        "max_colors_per_group": max(len(g["slices"]) for g in groups),
        "key_bundle_upload_bytes": key_bundle_bytes,
        "selector_upload_bytes": selector_bytes,
        "upload_bytes": key_bundle_bytes + selector_bytes,
    }


def resolve_request_layout(
    rows: Sequence[int] | None = None,
    row_bytes: int | None = None,
    *,
    corpus_documents: int | None = None,
    rows_per_query: Sequence[int] | None = None,
    docs_per_row: int | None = None,
    payload_bits_per_doc: int | None = None,
) -> dict:
    """Resolve either call form (``rows, row_bytes`` or the four keyword fields) into ``request_layout``.

    Invariant: with ``row_bytes`` given, ``docs_per_row`` defaults to ``1`` and ``payload_bits_per_doc`` to
    ``8 * row_bytes``; ``corpus_documents`` defaults to ``sum(rows) * docs_per_row`` whenever ``rows`` is given.
    """
    if rows is None:
        rows = rows_per_query
    if rows is None:
        raise ValueError("rows must be provided")
    checked_rows = [positive_int("rows_per_query entry", r) for r in rows]
    if not checked_rows:
        raise ValueError("rows_per_query must not be empty")
    if row_bytes is not None:
        rb = positive_int("row_bytes", row_bytes)
        h_val = 1 if docs_per_row is None else positive_int("docs_per_row", docs_per_row)
        bits_val = (
            rb * 8
            if payload_bits_per_doc is None
            else positive_int("payload_bits_per_doc", payload_bits_per_doc)
        )
    else:
        if docs_per_row is None or payload_bits_per_doc is None:
            raise ValueError(
                "row_bytes or (docs_per_row, payload_bits_per_doc) must be provided"
            )
        h_val = positive_int("docs_per_row", docs_per_row)
        bits_val = positive_int("payload_bits_per_doc", payload_bits_per_doc)
    docs_val = (
        sum(checked_rows) * h_val
        if corpus_documents is None
        else positive_int("corpus_documents", corpus_documents)
    )
    return request_layout(docs_val, checked_rows, h_val, bits_val)


def compute_pir_server_work(
    rows: Sequence[int] | None = None,
    row_bytes: int | None = None,
    *,
    corpus_documents: int | None = None,
    rows_per_query: Sequence[int] | None = None,
    docs_per_row: int | None = None,
    payload_bits_per_doc: int | None = None,
    threads: int = 1,
    bundle_rows: int | None = 1,
) -> dict:
    """Count dominant ReInsPIRe t=1 online kernels at fixed degree 2048 over real (unequal) color heights.

    Accepts ``(rows, row_bytes)`` or the four request-layout keywords (see ``resolve_request_layout``). Invariant:
    every kernel count appears both under ``"counts"`` and at the top level.
    """
    t = positive_int("threads", threads)
    br = validate_bundle_rows(bundle_rows)
    layout = resolve_request_layout(
        rows,
        row_bytes,
        corpus_documents=corpus_documents,
        rows_per_query=rows_per_query,
        docs_per_row=docs_per_row,
        payload_bits_per_doc=payload_bits_per_doc,
    )
    real = layout["rows_per_query"]
    rein_bundle = resolve_reinspire_bundle(
        real, layout["row_payload_bytes"], bundle_rows=br, degree=RING_DEGREE
    )
    sel_bits = rein_bundle["selector_bits"]
    sel_plan = reinspire_selector_plan(
        rein_bundle["physical_rows"], RING_DEGREE, selector_bits=sel_bits
    )
    responses = rein_bundle["response_ciphertexts"]
    storage_bytes = rein_bundle["server_storage_bytes"]
    counts = {
        "database_scalar_macs": rein_bundle["d_row"] * rein_bundle["simd_rows"],
        "packing_scalar_macs": 2 * RING_DEGREE**2 * responses,
        "packing_final_polynomial_products": 2 * responses,
        "packing_key_forward_ffts": 3,
        "packing_final_inverse_ffts": 2 * responses,
        "horner_external_products": 0,
        "response_ciphertexts": responses,
        "key_polynomials_decoded": 4,
        "client_selector_encryptions": sel_plan["selector_samples"],
        "client_rlwe_samples": sel_plan["grouped_rlwe_samples"],
        "server_storage_bytes": storage_bytes,
    }
    return {
        **counts,
        "status": "counted",
        "accounting": "dominant online kernel counts; units differ by kernel",
        "source_revisions": SOURCE_REVISIONS.copy(),
        "packing": packing_counts(
            real,
            layout["H"],
            layout["payload_bits_per_doc"],
            RING_DEGREE,
            bundle_rows=br,
        ),
        "ring_degree": RING_DEGREE,
        "interpolation_degree": 1,
        **layout,
        "threads": t,
        "bundle_rows": rein_bundle["bundle_rows"],
        "selector_bits": sel_bits,
        "centered_db": rein_bundle["centered_db"],
        "response_columns": rein_bundle["physical_columns"],
        "selector_groups": sel_plan["selector_groups"],
        "counts": counts,
        "assumptions": {
            "keys": "one fresh key bundle per entire P-color request",
            "preprocessing": "fixed-mask expansion, database transforms and packing hints offline",
            "rows": "real per-color table heights; the online database rounds each up to a multiple of 32",
            "batching": "sum over P selectors with one shared request key bundle",
            "units": "polynomial operations and scalar multiply-accumulates are distinct; do not add them",
            "excluded": "network wait, scheduling, client work, offline work, negligible bookkeeping",
        },
    }


def server_work_from_geometry(
    geometry: Mapping, *, threads: int = 1, bundle_rows: int | None = 1
) -> dict:
    """Compute ReInsPIRe t=1 server work counts (``compute_pir_server_work``) from an index geometry mapping."""
    t = positive_int("threads", threads)
    br = validate_bundle_rows(bundle_rows)
    return from_geometry(
        geometry,
        lambda **kw: compute_pir_server_work(**kw, threads=t, bundle_rows=br),
    )
