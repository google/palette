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

"""Tests for src/palette/representations/ and experiments/representation.py."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import experiments.helpers as exp_helpers
import palette.representations.pca_tiptoe as pal_pca
import palette.representations.pq as pal_pq
from experiments.helpers import opt_int
from experiments.representation import (
    evaluate_representation,
    run_representation_experiment,
)
from experiments.representation import main as representation_main
from palette.representations import (
    Int8Tables,
    PCATiptoeRepresentation,
    PQRepresentation,
    Representation,
    dequantize_codebooks_int8,
    dequantize_projection_int8,
    eigenvalue_allocation,
    fit_pq,
    pack_pca_rows,
    pad_to_multiple,
    pq_adc_scores,
    pq_client_bytes,
    pq_code_dtype,
    pq_encode,
    pq_lut,
    pq_reconstruct,
    quantize_codebooks_int8,
    quantize_projection_int8,
    unpack_pca_rows,
)
from tests.conftest import CallCounter, make_eval_problem


def _synthetic_vectors(n: int = 128, d: int = 32, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def test_protocol_conformance_and_bytes_per_row() -> None:
    x = _synthetic_vectors(96, 32, seed=1)
    q = _synthetic_vectors(8, 32, seed=2)

    for rep in (
        PQRepresentation(m_subvectors=8, n_bits=8, metric="ip", dtype="fp32", seed=0),
        PQRepresentation(m_subvectors=8, n_bits=4, metric="ip", dtype="fp16", opq_dim=16, seed=0),
        PCATiptoeRepresentation.from_byte_budget(10, max_dim=32, seed=0),
    ):
        assert isinstance(rep, Representation)
        rep.fit(x)
        encoded = rep.encode(x)
        assert encoded.dtype == np.uint8
        assert isinstance(rep.bytes_per_row, int) and isinstance(rep.client_state_bytes, int)
        assert encoded.shape == (len(x), rep.bytes_per_row) and rep.client_state_bytes > 0

        scores = rep.score(rep.query(q), encoded)
        assert scores.dtype == np.float32 and scores.shape == (len(q), len(x))


def test_pq_and_opq_roundtrip_and_adc_exactness() -> None:
    x = _synthetic_vectors(120, 24, seed=3)
    q = _synthetic_vectors(6, 24, seed=4)

    for opq_dim in (None, 16):
        for metric in ("ip", "l2"):
            codebooks, projection = fit_pq(x, m_subvectors=4, n_bits=4, opq_dim=opq_dim, dtype="fp32", seed=5)
            codes = pq_encode(x, codebooks, projection=projection, n_bits=4)
            reconstructed = pq_reconstruct(codes, codebooks, projection=projection, original_dim=x.shape[1])
            assert reconstructed.shape == x.shape and reconstructed.dtype == np.float32

            adc = pq_adc_scores(pq_lut(q, codebooks, metric=metric, projection=projection), codes)
            assert adc.dtype == np.float32 and adc.shape == (len(q), len(x))

            if opq_dim is None:
                expected = (
                    q @ reconstructed.T
                    if metric == "ip"
                    else q @ reconstructed.T - 0.5 * np.sum(reconstructed * reconstructed, axis=1)
                )
                np.testing.assert_allclose(adc, expected, rtol=1e-5, atol=1e-5)


def test_fp16_vs_fp32_storage_and_lut_agreement() -> None:
    x = _synthetic_vectors(128, 32, seed=7)
    q = _synthetic_vectors(10, 32, seed=8)

    rep32 = PQRepresentation(m_subvectors=8, n_bits=6, opq_dim=16, dtype="fp32", seed=11).fit(x)
    rep16 = PQRepresentation(m_subvectors=8, n_bits=6, opq_dim=16, dtype="fp16", seed=11).fit(x)

    assert rep32.codebooks is not None and rep32.codebooks.dtype == np.float32
    assert rep16.codebooks is not None and rep16.codebooks.dtype == np.float16
    assert rep32.projection is not None and rep32.projection.dtype == np.float32
    assert rep16.projection is not None and rep16.projection.dtype == np.float16
    assert int(rep16.client_state_bytes) * 2 == int(rep32.client_state_bytes)
    assert int(rep16.client_state_bytes) == pq_client_bytes(8, 1 << 6, 16, raw_dim=32, dtype="fp16")

    lut32, lut16 = rep32.query(q), rep16.query(q)
    assert lut32.dtype == np.float32 and lut16.dtype == np.float32
    np.testing.assert_allclose(lut16, lut32, rtol=2e-3, atol=2e-3)

    scores32 = rep32.score(lut32, rep32.encode(x))
    scores16 = rep16.score(lut16, rep16.encode(x))
    assert scores32.dtype == np.float32 and scores16.dtype == np.float32
    np.testing.assert_allclose(scores16, scores32, rtol=1e-2, atol=1e-2)

    rep8 = PQRepresentation(m_subvectors=8, n_bits=6, opq_dim=16, dtype="int8", seed=11).fit(x)
    assert rep8.codebooks is not None and rep8.codebooks.dtype == np.float32
    assert rep8.projection is not None and rep8.projection.dtype == np.float32
    assert isinstance(rep8.int8_tables, Int8Tables)
    assert int(rep8.client_state_bytes) == pq_client_bytes(8, 1 << 6, 16, raw_dim=32, dtype="int8")
    assert int(rep8.client_state_bytes) == ((1 << 6) * 16 + 4 * (16 + 8) + 16 * 32 + 4 * 16)

    tables = rep8.int8_tables
    assert tables.codebooks.dtype == np.int8 and tables.codebooks.shape == rep8.codebooks.shape
    assert tables.codebook_means.dtype == np.float32 and tables.codebook_means.shape == (8, 2)
    assert tables.codebook_scales.dtype == np.float32 and tables.codebook_scales.shape == (8,)
    assert tables.projection is not None and tables.projection.dtype == np.int8 and tables.projection.shape == rep8.projection.shape
    assert tables.projection_scales is not None and tables.projection_scales.dtype == np.float32 and tables.projection_scales.shape == (16,)
    deq_cb, deq_pr = tables.dequantize()
    assert deq_pr is not None
    np.testing.assert_array_equal(deq_cb, rep8.codebooks)
    np.testing.assert_array_equal(deq_pr, rep8.projection)

    tables32 = Int8Tables.quantize(rep32.codebooks, rep32.projection)
    q_cb, cb_means, cb_scales = quantize_codebooks_int8(rep32.codebooks)
    q_pr, pr_scales = quantize_projection_int8(rep32.projection)
    np.testing.assert_array_equal(tables32.codebooks, q_cb)
    np.testing.assert_array_equal(dequantize_codebooks_int8(q_cb, cb_means, cb_scales), tables32.dequantize()[0])
    assert tables32.projection is not None
    np.testing.assert_array_equal(tables32.projection, q_pr)
    np.testing.assert_array_equal(dequantize_projection_int8(q_pr, pr_scales), tables32.dequantize()[1])

    lut8 = rep8.query(q)
    scores8 = rep8.score(lut8, rep8.encode(x))
    assert lut8.dtype == np.float32 and scores8.dtype == np.float32
    np.testing.assert_allclose(scores8, scores32, rtol=5e-2, atol=5e-2)

    rep32_plain = PQRepresentation(m_subvectors=8, n_bits=6, opq_dim=None, dtype="fp32", seed=11).fit(x)
    rep8_plain = PQRepresentation(m_subvectors=8, n_bits=6, opq_dim=None, dtype="int8", seed=11).fit(x)
    np.testing.assert_allclose(rep8_plain.query(q), rep32_plain.query(q), rtol=2e-2, atol=2e-2)
    assert rep8_plain.codebooks is not None
    cb8_plain_direct, proj8_plain_direct = fit_pq(x, 8, 6, opq_dim=None, dtype="int8", seed=11)
    assert proj8_plain_direct is None
    np.testing.assert_array_equal(cb8_plain_direct, rep8_plain.codebooks)
    cb8_direct, proj8_direct = fit_pq(x, 8, 6, opq_dim=16, dtype="int8", seed=11)
    np.testing.assert_array_equal(proj8_direct, rep8.projection)
    np.testing.assert_array_equal(cb8_direct, rep8.codebooks)


def test_pca_tiptoe_clipping_packing_and_scoring() -> None:
    raw = np.random.default_rng(19).integers(-30, 30, size=(25, 11), dtype=np.int16)
    clipped = np.clip(raw, -16, 15).astype(np.int8)
    packed = pack_pca_rows(clipped)
    assert packed.shape == (25, (11 * 5 + 7) // 8)
    np.testing.assert_array_equal(unpack_pca_rows(packed, 11), clipped)

    bad = packed.copy()
    bad[0, -1] |= 0b1000_0000
    with pytest.raises(ValueError, match="nonzero packed padding bits"):
        unpack_pca_rows(bad, 11)

    x = _synthetic_vectors(80, 24, seed=21)
    q = _synthetic_vectors(5, 24, seed=22)
    pca = PCATiptoeRepresentation(n_components=12, normalize=True, seed=23).fit(x)
    unpacked_codes = pca.encode_unpacked(x)
    assert unpacked_codes.dtype == np.int8 and int(unpacked_codes.min()) >= -16 and int(unpacked_codes.max()) <= 15

    packed_codes = pca.encode(x)
    q_proj = pca.query(q)
    np.testing.assert_allclose(pca.score(q_proj, packed_codes), q_proj @ unpacked_codes.astype(np.float32).T, rtol=1e-5, atol=1e-5)

    pca16 = PCATiptoeRepresentation(n_components=12, dtype="fp16", normalize=True, seed=23).fit(x)
    pca8 = PCATiptoeRepresentation(n_components=12, dtype="int8", normalize=True, seed=23).fit(x)
    assert pca.components is not None and pca.components.dtype == np.float32
    assert pca16.components is not None and pca16.components.dtype == np.float16
    assert pca8.components is not None and pca8.components.dtype == np.float32
    assert (pca.client_state_bytes, pca16.client_state_bytes, pca8.client_state_bytes) == (4 * 24 * 12, 2 * 24 * 12, (24 + 4) * 12)
    q_proj16, q_proj8 = pca16.query(q), pca8.query(q)
    assert q_proj16.dtype == np.float32 and q_proj8.dtype == np.float32
    np.testing.assert_allclose(q_proj16, q_proj, rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(q_proj8, q_proj, rtol=2e-2, atol=2e-2)


def test_representation_helpers_and_experiment_runner() -> None:
    assert pad_to_multiple(np.ones((4, 10), dtype=np.float32), 4).shape == (4, 12)
    assert pq_code_dtype(256) == np.dtype(np.uint8) and pq_code_dtype(512) == np.dtype(np.uint16)

    order = eigenvalue_allocation(np.array([16.0, 8.0, 4.0, 2.0, 1.0, 0.5], dtype=np.float64), 2)
    assert sorted(order.tolist()) == list(range(6))

    prob = make_eval_problem(64, 16, 6, seed=30, normalize=True)
    summary = run_representation_experiment(
        prob.x, prob.q, prob.qrels, budgets=(8, 16),
        representations=("pq", "opq", "pca_tiptoe"), opq_dim=16, dtype="fp16", seed=0,
    )
    assert len(summary["rows"]) == 1 + 3 * 2
    for row in summary["rows"]:
        assert row["RR@10"] >= 0.5
        if row["representation"] != "dense":
            assert row["bytes_per_row"] <= row["requested_budget_bytes"] and row["dtype"] == "fp16"

    # Verify PCA component slicing memoization and query-batched evaluation equivalence
    pca_full = PCATiptoeRepresentation(n_components=12, seed=0).fit(prob.x)
    pca_sub_fresh = PCATiptoeRepresentation(n_components=6, seed=0).fit(prob.x)
    pca_sub_sliced = PCATiptoeRepresentation(n_components=6, seed=0).fit(prob.x, components=pca_full.components)
    assert pca_sub_fresh.components is not None and pca_sub_sliced.components is not None
    np.testing.assert_allclose(pca_sub_sliced.components, pca_sub_fresh.components)
    np.testing.assert_array_equal(pca_sub_sliced.encode(prob.x), pca_sub_fresh.encode(prob.x))

    res_single = evaluate_representation(pca_sub_sliced, prob.x, prob.q, prob.qrels, top_k=10, fit=False, query_batch_size=512)
    res_micro = evaluate_representation(pca_sub_sliced, prob.x, prob.q, prob.qrels, top_k=10, fit=False, query_batch_size=2)
    np.testing.assert_array_equal(res_micro["top_positions"], res_single["top_positions"])
    assert res_micro["metrics"] == res_single["metrics"]


def test_representation_experiment_cache_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prob = make_eval_problem(64, 16, 6, seed=41, normalize=True)
    spy = CallCounter(monkeypatch)
    spy.wrap(pal_pca, "fit_pca")
    spy.wrap(pal_pq, "fit_pq")
    spy.wrap(exp_helpers, "dense_baseline")

    out_dir = tmp_path / "rep_out"
    res1 = run_representation_experiment(
        prob.x, prob.q, prob.qrels, budgets=(8,), representations=("pq", "pca_tiptoe"), output_dir=out_dir
    )
    assert (spy["fit_pca"], spy["fit_pq"], spy["dense_baseline"]) == (1, 1, 1)
    assert (out_dir / "representation.json").is_file() and (out_dir / "representation.csv").is_file()

    # Exact resume hits cached points without calling fit_pca, fit_pq, or dense_baseline.
    res2 = run_representation_experiment(
        prob.x, prob.q, prob.qrels, budgets=(8,), representations=("pq", "pca_tiptoe"), output_dir=out_dir
    )
    assert res2 == res1 and (spy["fit_pca"], spy["fit_pq"], spy["dense_baseline"]) == (1, 1, 1)

    # Expanding budgets=(8, 16) reuses cached pca_components and dense_baseline/dense_top from disk
    # (0 new fit_pca or dense_baseline calls) and fits PQ only for the new budget=16 (1 new fit_pq call).
    res3 = run_representation_experiment(
        prob.x, prob.q, prob.qrels, budgets=(8, 16), representations=("pq", "pca_tiptoe"), output_dir=out_dir
    )
    assert len(res3["rows"]) == 1 + 2 * 2
    assert (spy["fit_pca"], spy["fit_pq"], spy["dense_baseline"]) == (1, 2, 1)


def test_representation_cli_flags_and_opt_int(
    tmp_path: Path, prepared_inputs: Callable[..., Path]
) -> None:
    assert opt_int("128") == 128 and opt_int("none") is None and opt_int("ALL") is None
    with pytest.raises(argparse.ArgumentTypeError):
        opt_int("invalid")

    prob = make_eval_problem(48, 16, 6, seed=91, doc_prefix="d", qid_prefix="q", normalize=True)
    inp_dir = prepared_inputs(prob.x, prob.q, prob.qrels, prob.docs, prob.qids)

    out_dir = tmp_path / "rep_cli_out"
    rc = representation_main([
        "--inputs", str(inp_dir), "--output", str(out_dir), "--budgets", "8",
        "--representations", "opq", "pca_tiptoe", "--metric", "ip", "--opq-dim", "8",
        "--dtype", "fp16", "--no-normalize", "--top-k", "10", "--train-size", "32",
        "--batch-size", "16", "--query-batch-size", "2", "--seed", "3", "--no-include-dense",
    ])
    assert rc == 0
    cli_summary = json.loads((out_dir / "representation.json").read_text(encoding="utf-8"))
    direct_summary = run_representation_experiment(
        prob.x, prob.q, prob.qrels, budgets=(8,), representations=("opq", "pca_tiptoe"),
        metric="ip", opq_dim=8, dtype="fp16", normalize=False, doc_ids=prob.docs, query_ids=prob.qids,
        top_k=10, train_size=32, batch_size=16, query_batch_size=2, seed=3, include_dense=False,
    )
    assert cli_summary == direct_summary

    out_l2 = tmp_path / "rep_cli_l2"
    rc_l2 = representation_main([
        "--inputs", str(inp_dir), "--output", str(out_l2), "--budgets", "8", "--representations", "pq",
        "--metric", "l2", "--opq-dim", "none", "--train-size", "all", "--top-k", "10",
        "--batch-size", "16", "--query-batch-size", "2",
    ])
    assert rc_l2 == 0
    l2_summary = json.loads((out_l2 / "representation.json").read_text(encoding="utf-8"))
    assert l2_summary["metric"] == "l2" and len(l2_summary["rows"]) == 2
