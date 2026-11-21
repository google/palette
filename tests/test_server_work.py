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

"""Tests for src/palette/metrics/server_work.py (ReInsPIRe t=1)."""

from __future__ import annotations

import numpy as np
import pytest

from palette.metrics.bytes import compute_reinspire_costs, plan_geometry
from palette.metrics.server_work import (
    RING_DEGREE,
    compute_pir_server_work,
    packing_counts,
    reinspire_orig_row_u16,
    reinspire_packed_row_words,
    reinspire_response_layout,
    reinspire_selector_groups,
    reinspire_selector_plan,
    reinspire_thread_tasks,
    resolve_reinspire_bundle,
    server_work_from_geometry,
    validate_bundle_rows,
)


def test_compute_pir_server_work_reinspire_t1() -> None:
    work = compute_pir_server_work(
        corpus_documents=500_000, rows_per_query=[300, 300, 300, 300], docs_per_row=256, payload_bits_per_doc=256
    )
    assert (work["status"], work["ring_degree"], work["interpolation_degree"]) == ("counted", RING_DEGREE, 1)
    rc = work["counts"]
    assert (rc["horner_external_products"], rc["packing_key_forward_ffts"], rc["key_polynomials_decoded"], rc["response_ciphertexts"]) == (0, 3, 4, 8)

    from_geom = server_work_from_geometry({
        "K": 1200, "P": 4, "H": 256, "colored": True,
        "rows_per_color": {"0": 300, "1": 300, "2": 300, "3": 300},
        "corpus_documents": 500_000, "payload_bits_excluding_ids": 256,
    })
    assert (from_geom["status"], from_geom["selector_groups"]) == ("counted", 1)
    assert (from_geom["counts"]["client_selector_encryptions"], from_geom["counts"]["client_rlwe_samples"]) == (1, 5)


def test_reinspire_selector_groups_and_proposal2_geometries() -> None:
    plan_16 = reinspire_selector_plan([128] * 16)
    assert (plan_16["selector_groups"], plan_16["max_colors_per_group"]) == (1, 16)
    assert (plan_16["grouped_rlwe_samples"], plan_16["ungrouped_rlwe_samples"]) == (5, 20)
    assert plan_16["upload_bytes"] == 53_248 + 5 * (16 * 128)

    assert len(reinspire_selector_groups([1024, 1024])) == 1
    split_2049 = reinspire_selector_groups([1024, 1025])
    assert len(split_2049) == 2
    assert split_2049[0]["slices"] == [{"color": 0, "offset": 0, "rows": 1024}]
    assert split_2049[1]["slices"] == [{"color": 1, "offset": 0, "rows": 1025}]

    hetero_groups = reinspire_selector_groups([300, 700, 1048, 500, 1548, 1])
    assert [g["total_rows"] for g in hetero_groups] == [2048, 2048, 1]
    assert [[s["offset"] for s in g["slices"]] for g in hetero_groups] == [[0, 300, 1000], [0, 500], [0]]

    # Proposal 2 benchmark geometry: 4 MiB / B=48 (N=3,213,835) for D=768 (TAS-B) and D=384 (MiniLM).
    gp_tasb_grid = plan_geometry(3_213_835, 768, 4 << 20, 48, alpha=1.0, opq_dim=384, dtype="int8", n_train=1_000_000)
    assert (gp_tasb_grid.n_clusters, gp_tasb_grid.max_cluster_size) == (75_956, 85) and -(-75_956 // 128) == 594
    plan_tasb = reinspire_selector_plan([128] * 593 + [75_956 - 593 * 128])
    assert (plan_tasb["ungrouped_selector_encryptions"], plan_tasb["selector_groups"]) == (594, 38)
    assert (plan_tasb["ungrouped_rlwe_samples"], plan_tasb["grouped_rlwe_samples"]) == (598, 42)
    assert pytest.approx(plan_tasb["rlwe_sample_reduction"], rel=1e-3) == 598 / 42
    assert plan_tasb["upload_bytes"] == 53_248 + 5 * 75_956

    gp_minilm_fp32 = plan_geometry(3_213_835, 384, 4 << 20, 48, alpha=1.0, opq_dim=None, dtype="fp32")
    gp_tasb_fp16 = plan_geometry(3_213_835, 768, 4 << 20, 48, alpha=1.0, opq_dim=None, dtype="fp16")
    assert gp_minilm_fp32.n_clusters == gp_tasb_fp16.n_clusters == 76_021
    assert gp_minilm_fp32.max_cluster_size == gp_tasb_fp16.max_cluster_size == 85 and -(-76_021 // 128) == 594
    v_rein = compute_reinspire_costs(
        corpus_documents=3_213_835, rows_per_query=[128] * 593 + [76_021 - 593 * 128],
        docs_per_row=gp_minilm_fp32.max_cluster_size, payload_bits_per_doc=48 * 8,
    )
    assert (v_rein["selector_groups"], v_rein["grouped_rlwe_samples"], v_rein["ungrouped_rlwe_samples"]) == (38, 42, 598)
    assert v_rein["upload_bytes"] == 53_248 + 5 * 76_021

    for bad_rows in ([], [0]):
        with pytest.raises(ValueError):
            reinspire_selector_groups(bad_rows)
    tall_grp = reinspire_selector_groups([2049])
    assert len(tall_grp) == 1 and tall_grp[0]["num_samples"] == 2
    assert tall_grp[0]["slices"] == [{"color": 0, "offset": 0, "rows": 2049}]


def test_reinspire_grouped_selector_mask_rotation_and_noise_isolation() -> None:
    d, q, delta = 64, 1 << 52, 1 << 36
    rng = np.random.default_rng(2026)

    def negacyclic_matrix(a: np.ndarray) -> np.ndarray:
        mat = np.zeros((d, d), dtype=np.uint64)
        for r in range(d):
            for c in range(d):
                if r >= c:
                    mat[r, c] = a[r - c]
                else:
                    val = int(a[d + r - c])
                    mat[r, c] = 0 if val == 0 else (q - val)
        return mat

    def rotate_group_mask(a: np.ndarray, offset: int) -> np.ndarray:
        if offset == 0:
            return a.copy()
        out = np.zeros(d, dtype=np.uint64)
        out[: d - offset] = a[offset:]
        tail = a[:offset]
        out[d - offset :] = np.where(tail == 0, 0, q - tail)
        return out

    a_group = rng.integers(0, q, size=d, dtype=np.uint64)
    mat_group = negacyclic_matrix(a_group)
    groups = reinspire_selector_groups([16, 12, 20, 16], ring_degree=d)
    assert len(groups) == 1
    for sl in groups[0]["slices"]:
        off, r = sl["offset"], sl["rows"]
        np.testing.assert_array_equal(negacyclic_matrix(rotate_group_mask(a_group, off))[:r, :], mat_group[off : off + r, :])

    s_vec = rng.choice(np.array([0, 1, q - 1], dtype=np.uint64), size=d)
    e_vec = rng.integers(-20, 21, size=d, dtype=np.int64)
    e_mod = np.where(e_vec >= 0, e_vec, q + e_vec).astype(np.uint64)
    mask_prod = np.array([sum(int(mat_group[r, c]) * int(s_vec[c]) for c in range(d)) % q for r in range(d)], dtype=np.uint64)

    def encrypt_and_round(targets: list[int]) -> list[np.ndarray]:
        msg = np.zeros(d, dtype=np.uint64)
        for sl, t in zip(groups[0]["slices"], targets, strict=True):
            msg[sl["offset"] + t] = 1
        b = (e_mod - mask_prod + delta * msg) % q
        return [
            ((b[sl["offset"] : sl["offset"] + sl["rows"]] + (1 << 11)) >> 12) & ((1 << 40) - 1)
            for sl in groups[0]["slices"]
        ]

    np.testing.assert_array_equal(encrypt_and_round([5, 0, 0, 0])[0], encrypt_and_round([5, 11, 19, 15])[0])


def test_subtile_response_packing_8mib_16mib_and_32mib_reinspire_counts() -> None:
    n_docs = 3_213_835
    for mib, expected_k, expected_h in ((0.5, 2_556, 2_515), (1.0, 13_041, 493), (2.0, 34_013, 189), (4.0, 75_956, 85)):
        p_low = plan_geometry(n_docs, 768, int(mib * (1 << 20)), 48, alpha=1.0, opq_dim=384, dtype="int8")
        assert (p_low.n_clusters, p_low.max_cluster_size) == (expected_k, expected_h)
        assert expected_h == -(-2 * n_docs // expected_k)

    for mib, exp_k, exp_h, exp_p, exp_cts in ((16, 167_148, 39, 1_306, 1_194), (32, 338_344, 19, 2_644, 1_178)):
        gp = plan_geometry(n_docs, 768, mib << 20, 96, alpha=1.0, opq_dim=384, dtype="int8")
        assert (gp.n_clusters, gp.max_cluster_size, -(-exp_k // 128)) == (exp_k, exp_h, exp_p)
        assert reinspire_response_layout(exp_p, exp_h * 96)["response_ciphertexts"] == exp_cts

    # Table-driven 8 / 16 / 32 MiB subtile vs whole-tile (H=85) ReInsPIRe counts & wire bytes at B=48, M=128.
    subtile_cases = (
        (8, 159_842, 41, 1_249, [128] * 1_219 + [127] * 30, 852_458, 1_245, 601),
        (16, 327_614, 20, 2_560, [128] * 2_494 + [127] * 66, 1_691_318, 2_550, 600),
        (32, 663_159, 10, 5_181, None, None, 5_161, 608),
    )
    for mib, exp_k, exp_h, exp_p, rows, exp_up, whole_cts, sub_cts in subtile_cases:
        gp = plan_geometry(n_docs, 768, mib << 20, 48, alpha=1.0, opq_dim=384, dtype="int8")
        assert (gp.n_clusters, gp.max_cluster_size, -(-exp_k // 128)) == (exp_k, exp_h, exp_p)
        assert reinspire_response_layout(exp_p, 85 * 48)["response_ciphertexts"] == whole_cts
        assert reinspire_response_layout(exp_p, exp_h * 48)["response_ciphertexts"] == sub_cts
        if rows is not None:
            assert sum(rows) == exp_k
            for h_row, want_cts in ((85, whole_cts), (exp_h, sub_cts)):
                w = compute_pir_server_work(corpus_documents=n_docs, rows_per_query=rows, docs_per_row=h_row, payload_bits_per_doc=384)["counts"]
                assert w["response_ciphertexts"] == want_cts
                assert w["packing_scalar_macs"] == 2 * (RING_DEGREE**2) * want_cts
                assert w["database_scalar_macs"] == (h_row * 24) * (exp_p * 128)
                c = compute_reinspire_costs(corpus_documents=n_docs, rows_per_query=rows, docs_per_row=h_row, payload_bits_per_doc=384)
                assert (c["upload_bytes"], c["download_bytes"]) == (exp_up, want_cts * 11_008)


def test_reinspire_response_layout_and_thread_partitioning_invariants() -> None:
    """Verify deterministic LWE-to-response mapping and lock-free worker thread partitioning across all row widths."""
    for p, row_bytes, deg, expected_resps in (
        (1_249, 41 * 48, RING_DEGREE, 601),
        (2_560, 20 * 48, RING_DEGREE, 600),
        (594, 85 * 48, RING_DEGREE, 592),
        (166, 3_104, RING_DEGREE, 126),
        (128, 4_128, RING_DEGREE, 129),
        (5, 18, 32, 2),
        (4, 70, 32, 5),
    ):
        layout = reinspire_response_layout(p, row_bytes, deg)
        d_row = (row_bytes + 1) // 2
        assert layout["cross_color"] is True
        assert layout["response_ciphertexts"] == len(layout["responses"]) == expected_resps
        assert layout["total_useful_u16_coeffs"] == p * d_row

        reconstructed: list[tuple[int, int]] = []
        for m, resp in enumerate(layout["responses"]):
            assert resp["response_index"] == m
            pos_in_poly = 0
            for seg in resp["segments"]:
                u0, u1 = seg["u16_range"]
                k0, k1 = seg["coeff_range"]
                assert k0 == pos_in_poly and (k1 - k0) == (u1 - u0) and 0 <= u0 < u1 <= d_row
                reconstructed.extend((seg["color"], u) for u in range(u0, u1))
                pos_in_poly = k1
            assert pos_in_poly == resp["used_u16_coeffs"]
            if m < expected_resps - 1:
                assert (resp["used_u16_coeffs"], resp["padding_u16_coeffs"]) == (deg, 0)
        assert len(reconstructed) == p * d_row and reconstructed[0] == (0, 0) and reconstructed[-1] == (p - 1, d_row - 1)
        for idx in (0, 983, 984, 2047, 2048, len(reconstructed) - 1):
            if idx < len(reconstructed):
                assert reconstructed[idx] == divmod(idx, d_row)

        for threads in (1, 4, 16, 64):
            tasks = reinspire_thread_tasks(p, row_bytes, threads, deg)
            assert len(tasks) == min(expected_resps, threads)
            assert (tasks[0]["responses"][0], tasks[-1]["responses"][1]) == (0, expected_resps)
            stage1_covered: list[tuple[int, int]] = []
            for i, task in enumerate(tasks):
                if i > 0:
                    assert task["responses"][0] == tasks[i - 1]["responses"][1]
                    assert task["lwe_range"][0] == tasks[i - 1]["lwe_range"][1]
                for sl in task["stage1_slices"]:
                    u0, u1 = sl["u16_range"]
                    assert 0 <= u0 < u1 <= d_row
                    stage1_covered.extend((sl["color"], u) for u in range(u0, u1))
            assert stage1_covered == reconstructed


def test_gen4_m2048_reinspire_exact_workloads() -> None:
    """Verify exact current-profile wire cases, including post-bundling thresholds."""
    cases = [
        ("W1_M2048", [2048], 3072, 63_488, 11_008, 1, 63_488, 11_008),
        ("W1_M4096", [4096], 3072, 73_728, 11_008, 1, 73_728, 11_008),
        ("W1_M8192", [8192], 3072, 96_256, 11_008, 2, 73_728, 22_016),
        ("W1_M32768", [32768], 3072, 225_280, 11_008, 4, 96_256, 33_024),
        ("W1_M65536", [65536], 3072, 397_312, 11_264, 8, 96_256, 66_048),
        ("W1_M131072", [131072], 3072, 741_376, 11_264, 8, 139_264, 66_048),
        ("W2a_M2048", [1999] * 32 + [1998] * 6, 4080, 433_028, 418_304, 1, 433_028, 418_304),
        ("W2a_M4096", [3998] * 13 + [3997] * 6, 4080, 433_028, 209_152, 1, 433_028, 209_152),
        ("W2a_M8192", [7596] * 6 + [7595] * 4, 4080, 452_018, 110_080, 2, 243_148, 220_160),
        ("W2b_M2048", [1999] * 32 + [1998] * 6, 960, 433_028, 99_072, 1, 433_028, 99_072),
        ("W2b_M4096", [3998] * 13 + [3997] * 6, 960, 433_028, 55_040, 3, 179_883, 154_112),
        ("W2b_M8192", [7596] * 6 + [7595] * 4, 960, 452_018, 33_024, 4, 148_198, 110_080),
        ("Auto_M2560_P8_W2048", [2560] * 8, 2048, 155_648, 44_032, 2, 104_448, 88_064),
    ]
    for name, rows, row_bytes, exp_r1_up, exp_r1_down, exp_auto_b, exp_auto_up, exp_auto_down in cases:
        rein_r1 = compute_reinspire_costs(rows, row_bytes, bundle_rows=1)
        assert (rein_r1["bundle_rows"], rein_r1["upload_bytes"], rein_r1["download_bytes"]) == (1, exp_r1_up, exp_r1_down), name
        assert rein_r1["total_communication_bytes"] == exp_r1_up + exp_r1_down, name
        assert compute_reinspire_costs(rows, row_bytes) == rein_r1, name

        sw_def = compute_pir_server_work(rows, row_bytes, threads=32)
        assert (sw_def["bundle_rows"], sw_def["server_storage_bytes"]) == (1, rein_r1["server_storage_bytes"]), name

        rein_auto = compute_reinspire_costs(rows, row_bytes, bundle_rows=0)
        assert (rein_auto["bundle_rows"], rein_auto["upload_bytes"], rein_auto["download_bytes"]) == (exp_auto_b, exp_auto_up, exp_auto_down), name
        assert rein_auto["total_communication_bytes"] == exp_auto_up + exp_auto_down, name

        sw_auto = compute_pir_server_work(rows, row_bytes, threads=32, bundle_rows=0)
        assert (sw_auto["bundle_rows"], sw_auto["server_storage_bytes"]) == (exp_auto_b, rein_auto["server_storage_bytes"]), name

    rein_b4 = compute_reinspire_costs([3072, 3072], 960, bundle_rows=4)
    assert (rein_b4["bundle_rows"], rein_b4["physical_rows_per_query"]) == (4, [768, 768])
    assert rein_b4["centered_db"] is True and rein_b4["selector_bits"] == 40


def test_reinspire_continuous_packing_condensed_storage_and_bundle_defaults() -> None:
    """Verify continuous cross-color packing across >1024 and >2048 row widths, condensed storage, and bundle_rows=1 defaults."""
    for bad in (0, -1, True, False):
        with pytest.raises(ValueError, match="row_u16"):
            reinspire_packed_row_words(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="degree"):
            reinspire_packed_row_words(16, bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="row_payload_bytes"):
            reinspire_orig_row_u16(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="degree"):
            reinspire_orig_row_u16(16, bad)  # type: ignore[arg-type]

    for u16 in (1, 480, 1024, 1025, 1536, 1552, 2040, 2047, 2048, 2049, 2064, 3072, 4128):
        assert reinspire_packed_row_words(u16) == u16
    for rb, exp_u16 in ((3, 2), (960, 480), (2048, 1024), (2050, 1025), (3072, 1536), (3104, 1552), (4096, 2048), (4097, 2049), (4128, 2064)):
        assert reinspire_orig_row_u16(rb) == exp_u16

    # Table-driven continuous packing & condensed storage checks across >1024, >2048, and bundled multi-tile rows.
    packing_cases = (
        ([512] * 4, 3_072, None, 1, 1, 3, 1_536, 4 * 512),
        ([250] * 166, 3_104, None, 1, 1, 126, 1_552, 166 * 256),
        ([4096] * 128, 4_128, None, 1, 2, 129, 2_064, 128 * 4096),
        ([4096] * 128, 4_128, 2, 2, 3, 258, 4_128, 128 * 2048),
    )
    for rows, rb, br, exp_br, exp_cols, exp_cts, exp_d_row, exp_simd in packing_cases:
        c = compute_reinspire_costs(rows, rb) if br is None else compute_reinspire_costs(rows, rb, bundle_rows=br)
        lay = c["response_layout"]
        assert (c["bundle_rows"], c["response_columns"], c["response_ciphertexts"]) == (exp_br, exp_cols, exp_cts)
        assert c["download_bytes"] == exp_cts * 11_008
        assert c["server_storage_bytes"] == exp_simd * exp_d_row * 2
        assert lay["cross_color"] is True and lay["row_u16_coeffs"] == exp_d_row and len(lay["responses"]) == exp_cts
        if exp_d_row == 2_064:
            assert lay["responses"][0]["segments"] == [{"color": 0, "u16_range": [0, 2048], "coeff_range": [0, 2048]}]
            assert lay["responses"][1]["segments"] == [
                {"color": 0, "u16_range": [2048, 2064], "coeff_range": [0, 16]},
                {"color": 1, "u16_range": [0, 2032], "coeff_range": [16, 2048]},
            ]
        if exp_br == 2:
            assert c["physical_rows_per_query"] == [2048] * 128

    for br in (0, 1, 2, 3, 4):
        for rb in (3, 960, 2049, 3072, 3104, 4096, 4097, 4128, 6144):
            b_info = resolve_reinspire_bundle([4000, 4000, 4000], rb, bundle_rows=br)
            costs = compute_reinspire_costs([4000, 4000, 4000], rb, bundle_rows=br)
            sw = compute_pir_server_work([4000, 4000, 4000], rb, bundle_rows=br)
            assert costs["response_layout"]["cross_color"] is True
            assert costs["response_layout"]["row_u16_coeffs"] == b_info["d_row"]
            assert len(costs["response_layout"]["responses"]) == costs["response_ciphertexts"] == b_info["response_ciphertexts"]
            assert costs["server_storage_bytes"] == sw["server_storage_bytes"] == b_info["simd_rows"] * b_info["d_row"] * 2
            assert sw["database_scalar_macs"] == b_info["simd_rows"] * b_info["d_row"] and costs["row_padding_bits"] >= 0

    assert (validate_bundle_rows(None), validate_bundle_rows(0), validate_bundle_rows(2)) == (1, 0, 2)
    for bad in (-1, True):
        with pytest.raises(ValueError, match="bundle_rows"):
            validate_bundle_rows(bad)  # type: ignore[arg-type]

    for m_tall in (4096, 8192):
        geom_tall = {
            "K": 4 * m_tall, "P": 4, "H": 20, "colored": True,
            "rows_per_color": {str(i): m_tall for i in range(4)},
            "corpus_documents": 80 * m_tall, "payload_bits_excluding_ids": 48 * 8,
        }
        assert resolve_reinspire_bundle([m_tall] * 4, 960)["bundle_rows"] == 1
        assert resolve_reinspire_bundle([m_tall] * 4, 960, bundle_rows=0)["bundle_rows"] > 1
        assert packing_counts([m_tall] * 4, 20, 48 * 8)["reinspire_response_ciphertexts"] == 1
        assert packing_counts([m_tall] * 4, 20, 48 * 8, bundle_rows=0)["reinspire_response_ciphertexts"] > 1
        assert server_work_from_geometry(geom_tall)["bundle_rows"] == 1
        assert server_work_from_geometry(geom_tall, bundle_rows=0)["bundle_rows"] > 1
