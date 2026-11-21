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

"""Tests for palette.metrics geometry budgets and bench.jobs (PALETTE serialization, fp16->fp32 reference client, verify_records)."""

from __future__ import annotations

import ctypes
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import bench.jobs as bench_jobs
from bench._workload import load_workload_ext
from bench.jobs import (
    DTYPES,
    HEADER,
    METRICS,
    Client,
    build_job,
    load_client,
    load_job,
    load_workload,
    reference_lut,
    reference_route,
    reference_topk,
    verify_records,
    write_client,
    write_padded_workload,
)
from bench.records import Record
from palette.config import IndexConfig
from palette.indexer import build_index
from palette.metrics import (
    RING_DEGREE,
    TILE_BYTES,
    InfeasibleGeometry,
    choose_h,
    choose_k,
    choose_p,
    client_state_bytes,
    compute_index_costs,
    dictionary_bytes,
    plan_geometry,
    realized_alpha,
)
from palette.pack import pack_cell
from palette.search import compute_lut, route_cells, score_routed_cells
from palette.storage import sha256_file
from tests.conftest import make_synthetic_index

VERIFIED = {"online_rounds": 1, "wire_delta_bytes": 0, "storage_delta_bytes": 0, "client_state_delta_bytes": 0}


def _cost_fields(job_dir: Path) -> dict[str, int]:
    """Record byte fields equal to the job.json expected costs (what a correct native run reports)."""
    costs = load_job(job_dir)["costs"]
    return {
        "up_bytes": costs["upload_bytes"],
        "down_bytes": costs["download_bytes"],
        "server_storage_bytes": costs["server_storage_bytes"],
        "client_state_bytes": costs["client_state_bytes"],
    }


def _expected_client_pal_size(client: Client, dtype: str, opq_dim: int | None) -> int:
    cw = 1 << client.nbits
    if dtype == "int8":
        books_bytes = client.msub * cw * client.dsub + client.msub * client.dsub * 4 + client.msub * 4
        proj_bytes = 0 if opq_dim is None else opq_dim * client.d + opq_dim * 4
    else:
        elem = 2 if dtype == "fp16" else 4
        books_bytes = client.msub * cw * client.dsub * elem
        proj_bytes = 0 if opq_dim is None else opq_dim * client.d * elem
    tail = client.k * client.msub + 2 * client.k + client.q * client.d * 4 + client.q * client.p * 4
    return HEADER.size + books_bytes + proj_bytes + tail


def _make_record(
    job_dir: Path,
    qi: int,
    route: np.ndarray,
    targets: np.ndarray,
    pos: np.ndarray,
    scores: np.ndarray,
    *,
    is_warmup: bool = False,
) -> Record:
    return Record(
        system="pal-inspire",
        query_index=qi,
        is_warmup=is_warmup,
        setup_ms=1.0,
        client_query_ms=1.0,
        server_ms=1.0,
        network_ms=0.0,
        client_post_ms=0.0,
        **_cost_fields(job_dir),
        route=tuple(map(int, route)),
        routed_rows=tuple(map(int, targets)),
        top_ids=tuple(map(int, pos)),
        top_scores=tuple(map(float, scores)),
    )


def _reference_records(job_dir: Path, *, warmup_first: bool = False) -> list[Record]:
    client = load_client(job_dir / "client.pal")
    _, _, _, _, targets, tables = load_workload(job_dir / "workload.bin")
    records: list[Record] = []
    for qi in range(client.q):
        lut = reference_lut(client, client.queries[qi])
        _, route, exp_targets = reference_route(client, lut)
        np.testing.assert_array_equal(route, client.expected_route[qi])
        np.testing.assert_array_equal(exp_targets, targets[qi])
        _, _, top_pos, top_scores = reference_topk(client, lut, route, tables)
        records.append(_make_record(job_dir, qi, route, exp_targets, top_pos, top_scores, is_warmup=(warmup_first and qi == 0)))
    return records


def test_geometry_budgets_and_selection() -> None:
    assert dictionary_bytes(768, 96, opq_dim=None, dtype="fp32") == 768 * 256 * 4
    assert dictionary_bytes(768, 96, opq_dim=None, dtype="fp16") == 768 * 256 * 2
    assert dictionary_bytes(768, 64, opq_dim=256, dtype="fp16") == (256 * 256 + 256 * 768) * 2
    assert dictionary_bytes(768, 96, n_bits=4, dtype="fp32") == 768 * 16 * 4
    assert dictionary_bytes(768, 96, n_bits=8, n_train=64, dtype="fp32") == 768 * 64 * 4
    assert client_state_bytes(10, 768, 96, colored=True) - client_state_bytes(10, 768, 96, colored=False) == 20

    k = choose_k(100_000, 768, 96, 1_048_576, opq_dim=None, dtype="fp16")
    assert 1 <= k <= 100_000 and client_state_bytes(k, 768, 96, opq_dim=None, dtype="fp16") <= 1_048_576
    k_uncolored = choose_k(100_000, 768, 96, 1_048_576, opq_dim=None, dtype="fp16", colored=False)
    assert k_uncolored >= k and client_state_bytes(k_uncolored, 768, 96, opq_dim=None, dtype="fp16", colored=False) <= 1_048_576

    with pytest.raises(InfeasibleGeometry):
        choose_k(100_000, 768, 96, 1024, dtype="fp32")

    # Pure cell capacity H = min(N, max(1, ceil(rho * N / K))); no PIR tile snapping.
    h = choose_h(documents=100_000, k=1024, rho=1.5)
    assert h == 147 == math.ceil(1.5 * 100_000 / 1024) and 1024 * h >= 100_000
    assert choose_h(documents=10_000, k=1024, rho=1.5) == 15
    assert choose_h(documents=10, k=1, rho=2.0) == 10  # capped at N
    assert choose_h(documents=1, k=1000, rho=1.0) == 1  # at least one slot

    gp = plan_geometry(
        documents=50_000, dimension=128, budget_bytes=512 * 1024, bytes_per_doc=32, alpha=1.0, rho=1.5, dtype="fp16"
    )
    assert gp.n_clusters * gp.max_cluster_size >= 50_000
    assert gp.max_cluster_size == choose_h(50_000, gp.n_clusters, rho=1.5)
    assert client_state_bytes(gp.n_clusters, 128, 32, dtype="fp16") <= 512 * 1024
    assert gp.n_probe == choose_p(50_000, gp.n_clusters, 1.0, rho=1.5) == 49  # round(K / sqrt(1.5 N)), K = 13,492
    assert gp.alpha_feasible and gp.alpha_hat == realized_alpha(50_000, 49, gp.max_cluster_size, rho=1.5)
    assert gp.coloring == ("off" if gp.n_probe == 1 else "localsearch")
    assert gp.num_colors == (None if gp.n_probe == 1 else gp.n_probe)


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "int8"])
@pytest.mark.parametrize("opq_dim", [None, 12])
@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_pal_client_roundtrip_and_fp16_upconversion(
    tmp_path: Path, dtype: str, opq_dim: int | None, metric: str
) -> None:
    idx = make_synthetic_index(k=6, p=2, h=8, m_sub=4, n_bits=8, d=16, opq_dim=opq_dim, metric=metric, dtype=dtype)
    queries = np.random.default_rng(7).standard_normal((3, 16)).astype(np.float32)
    job_dir = tmp_path / f"job_{dtype}_{opq_dim}_{metric}"
    meta = build_job(idx, queries, job_dir, topk=4, dtype=dtype)
    assert meta["format"] == "PALETTE" and meta["dtype"] == dtype
    assert (job_dir / "client.pal").read_bytes()[:8] == b"PALETTE\x00"
    assert (job_dir / "workload.bin").read_bytes()[:8] == b"PALETTE\x00"

    client = load_client(job_dir / "client.pal")
    assert client.dtype == DTYPES[dtype] and client.metric == METRICS[metric] and client.codebooks.dtype == np.float32
    assert (client.projection is not None and client.projection.dtype == np.float32) if opq_dim is not None else (client.projection is None)
    assert (job_dir / "client.pal").stat().st_size == _expected_client_pal_size(client, dtype, opq_dim)

    roundtrip_pal = job_dir / "roundtrip.pal"
    write_client(roundtrip_pal, client)
    assert roundtrip_pal.read_bytes() == (job_dir / "client.pal").read_bytes()

    p, q, columns, rows, targets, tables = load_workload(job_dir / "workload.bin")
    assert (p, q, columns) == (2, 3, 1) and list(rows) == [3, 3] and targets.shape == (3, 2) and len(tables) == 2


@pytest.mark.parametrize("opq_dim", [None, 12])
def test_build_job_int8_override_quantizes_fp32_index_tables(tmp_path: Path, opq_dim: int | None) -> None:
    from palette.representations.pq import (
        dequantize_codebooks_int8,
        dequantize_projection_int8,
        quantize_codebooks_int8,
        quantize_projection_int8,
    )

    fp32_idx = make_synthetic_index(k=6, p=2, h=8, m_sub=4, n_bits=8, d=16, opq_dim=opq_dim, metric="ip", dtype="fp32")
    assert fp32_idx.int8_tables is None
    queries = np.random.default_rng(11).standard_normal((2, 16)).astype(np.float32)
    job_dir = tmp_path / f"override_int8_{opq_dim}"
    meta = build_job(fp32_idx, queries, job_dir, topk=3, dtype="int8")
    assert meta["dtype"] == "int8"

    client = load_client(job_dir / "client.pal")
    assert client.dtype == DTYPES["int8"] == 2
    assert not np.array_equal(client.codebooks, fp32_idx.codebooks)
    np.testing.assert_array_equal(client.codebooks, dequantize_codebooks_int8(*quantize_codebooks_int8(fp32_idx.codebooks)))
    if opq_dim is not None:
        assert fp32_idx.projection is not None and client.projection is not None
        assert not np.array_equal(client.projection, fp32_idx.projection)
        np.testing.assert_array_equal(client.projection, dequantize_projection_int8(*quantize_projection_int8(fp32_idx.projection)))


def test_reference_client_and_verify_records(tmp_path: Path) -> None:
    idx_dir = tmp_path / "idx"
    make_synthetic_index(
        k=8, p=2, h=12, m_sub=4, n_bits=8, d=16, opq_dim=8, metric="ip", dtype="fp16", save_dir=idx_dir
    )
    queries = np.random.default_rng(123).standard_normal((4, 16)).astype(np.float32)
    job_dir = tmp_path / "job"
    build_job(idx_dir, queries, job_dir, topk=5, dtype="fp16")

    records = _reference_records(job_dir, warmup_first=True)
    assert verify_records(job_dir, records) == {**VERIFIED, "verified_queries": 3, "dtype": "fp16"}

    base = records[1]
    with pytest.raises(ValueError, match="route"):
        verify_records(job_dir, [replace(base, route=(999, 0))])
    with pytest.raises(ValueError, match="top_ids"):
        verify_records(job_dir, [replace(base, top_ids=(999999, *base.top_ids[1:]))])
    with pytest.raises(ValueError, match="not bit-identical"):
        verify_records(job_dir, [replace(base, top_scores=(base.top_scores[0] + 10.0, *base.top_scores[1:]))])
    one_ulp = np.nextafter(np.float32(base.top_scores[0]), np.float32(np.inf))
    with pytest.raises(ValueError, match="not bit-identical"):  # scores are exact, not within a tolerance
        verify_records(job_dir, [replace(base, top_scores=(float(one_ulp), *base.top_scores[1:]))])
    for name in ("up_bytes", "down_bytes", "server_storage_bytes", "client_state_bytes"):  # 0 B delta
        with pytest.raises(ValueError, match=f"{name} .* != compute_index_costs"):
            verify_records(job_dir, [replace(base, **{name: getattr(base, name) + 1})])
    with pytest.raises(ValueError, match="online_rounds"):
        verify_records(job_dir, [replace(base, online_rounds=2)])
    for name in ("route", "routed_rows", "top_ids", "top_scores"):
        with pytest.raises(ValueError, match=f"missing {name}"):
            verify_records(job_dir, [replace(base, **{name: ()})])
    with pytest.raises(ValueError, match="top_scores .* not bit-identical"):
        verify_records(job_dir, [replace(base, top_scores=base.top_scores[:-1])])
    with pytest.raises(ValueError, match="out of range"):
        verify_records(job_dir, [replace(base, query_index=len(records))])


def test_build_job_uses_h_eff_when_corpus_is_smaller_than_max_cluster_size(tmp_path: Path) -> None:
    x = np.random.default_rng(0).standard_normal((64, 16)).astype(np.float32)
    idx = build_index(x, IndexConfig(n_clusters=4, max_cluster_size=5000, n_probe=2, m_subvectors=4, train_size=64))
    assert idx.h_eff == 64
    meta = build_job(idx, x[:3], tmp_path / "job", topk=3)
    client = load_client(tmp_path / "job" / "client.pal")
    # H=5000 would give a 5-tile row; the PALETTE header and rows must follow H_eff=64 (one 4 KiB tile).
    assert meta["h"] == client.h == 64 and meta["columns"] == 1
    recs = _reference_records(tmp_path / "job")
    assert verify_records(tmp_path / "job", [recs[1]])["verified_queries"] == 1


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "int8"])
@pytest.mark.parametrize("opq_dim", [None, 8])
def test_search_and_bench_jobs_pal_reference_client_agreement(
    tmp_path: Path, dtype: str, opq_dim: int | None
) -> None:
    rng = np.random.default_rng(77)
    x = rng.standard_normal((256, 16)).astype(np.float32)
    q = rng.standard_normal((4, 16)).astype(np.float32)
    cfg = IndexConfig(
        metric="ip", n_clusters=8, max_cluster_size=40, n_probe=2, coloring="equitable",
        num_colors=2, m_subvectors=4, n_bits=8, opq_dim=opq_dim, dtype=dtype, seed=0,  # type: ignore[arg-type]
    )
    index = build_index(x, cfg)
    job_dir = tmp_path / f"agree_{dtype}_{opq_dim}"
    meta = build_job(index, q, job_dir, topk=index.n_cells * index.h_eff)
    assert meta["dtype"] == dtype

    client = load_client(job_dir / "client.pal")
    assert client.dtype == DTYPES[dtype]
    assert (job_dir / "client.pal").stat().st_size == _expected_client_pal_size(client, dtype, opq_dim)
    _, _, _, _, _, tables = load_workload(job_dir / "workload.bin")

    records: list[Record] = []
    for qi in range(len(q)):
        ref_lut = reference_lut(client, q[qi])
        pal_lut = compute_lut(index, q[qi])
        np.testing.assert_allclose(ref_lut, pal_lut, rtol=1e-5, atol=1e-5)

        _, ref_route, ref_targets = reference_route(client, ref_lut)
        pal_route = route_cells(index, pal_lut)
        np.testing.assert_array_equal(ref_route.astype(np.int32), pal_route)

        c_cells, c_slots, c_pos, c_scores = reference_topk(client, ref_lut, ref_route, tables)
        records.append(_make_record(job_dir, qi, ref_route, ref_targets, c_pos, c_scores))
        doc_ids = index.cells[c_cells, c_slots]
        assert len(np.unique(doc_ids)) == len(doc_ids)  # replicated documents appear once (deduped by code bytes)

        pal_pos, pal_scores = score_routed_cells(index, pal_lut, pal_route, top_k=None)
        np.testing.assert_array_equal(doc_ids, pal_pos)
        np.testing.assert_allclose(c_scores, pal_scores, rtol=1e-5, atol=1e-5)

    assert verify_records(job_dir, records) == {**VERIFIED, "verified_queries": len(q), "dtype": dtype}


def test_reference_topk_dedupes_replicated_codes_to_top_k_distinct(tmp_path: Path) -> None:
    """Every copy of a replicated document has identical (global) PQ code bytes and appears once in the top-k.

    Two distinct documents with identical codes are indistinguishable without doc ids: they collapse to one entry
    (the first slot by ``(-score, cell*H + slot)``), whereas ``palette.search`` returns both with equal scores.
    """
    idx = make_synthetic_index(k=4, p=2, h=6, m_sub=4, n_bits=8, d=8)
    cells, codes = idx.cells.copy(), idx.codes.copy()
    cells[1] = cells[0]  # cells 0 (color 0) and 1 (color 1) hold the same six documents
    codes[cells[2, 1]] = codes[cells[2, 0]]  # two distinct documents of cell 2 share identical codes
    idx = replace(idx, cells=cells, codes=codes)
    queries = np.random.default_rng(5).standard_normal((3, 8)).astype(np.float32)
    build_job(idx, queries, tmp_path / "job", topk=24)
    client = load_client(tmp_path / "job" / "client.pal")
    _, _, _, _, _, tables = load_workload(tmp_path / "job" / "workload.bin")
    shared = {int(cells[2, 0]), int(cells[2, 1])}
    for qi in range(client.q):
        lut = reference_lut(client, client.queries[qi])
        route = np.array([0, 1], dtype=np.uint32)  # both replicas of the shared cell
        c_cells, c_slots, c_pos, c_scores = reference_topk(client, lut, route, tables)
        docs = cells[c_cells, c_slots]
        assert len(docs) == 6 and sorted(docs.tolist()) == sorted(cells[0].tolist())  # 12 slots, 6 distinct docs
        assert list(c_scores) == sorted(c_scores, reverse=True)
        assert set(c_cells.tolist()) == {0} and c_pos.tolist() == c_slots.tolist()
        c_cells, c_slots, _, _ = reference_topk(client, lut, np.array([2, 3], dtype=np.uint32), tables)
        docs = cells[c_cells, c_slots].tolist()
        assert len(docs) == 11 and len(shared & set(docs)) == 1  # identical codes collapse to one entry
        assert len(reference_topk(replace(client, topk=4), lut, np.array([2, 3], dtype=np.uint32), tables)[0]) == 4


def test_build_job_supports_color_exceeding_ring_degree(tmp_path: Path) -> None:
    idx = make_synthetic_index(k=RING_DEGREE + 512, p=1, h=2, m_sub=4, n_bits=8, d=8)
    queries = np.random.default_rng(13).standard_normal((2, 8)).astype(np.float32)
    job_dir = tmp_path / "tall_job"
    meta = build_job(idx, queries, job_dir, topk=3)
    assert meta["p"] == 1 and meta["k"] == RING_DEGREE + 512 and meta["rows_per_color"] == [RING_DEGREE + 512]
    p, q, columns, rows, _, _ = load_workload(job_dir / "workload.bin")
    assert (p, q, columns) == (1, 2, 1) and list(rows) == [RING_DEGREE + 512]
    records = _reference_records(job_dir)
    assert verify_records(job_dir, records) == {**VERIFIED, "verified_queries": 2, "dtype": "fp32"}


def test_build_job_workload_rows_equal_pack_cell(tmp_path: Path) -> None:
    """Vectorised row tables stream the same bytes as packing every cell with ``pack_cell`` (zero-padded tiles);
    a cell's row is its rank among the cells of its color by ascending id (client.pal stores no rows)."""
    idx = make_synthetic_index(k=10, p=3, h=24, m_sub=8, d=16)
    build_job(idx, np.ones((2, 16), dtype=np.float32), tmp_path / "job", topk=3)
    _, _, columns, rows, _, tables = load_workload(tmp_path / "job" / "workload.bin")
    client = load_client(tmp_path / "job" / "client.pal")
    padded_rb = columns * TILE_BYTES
    for cell in range(idx.n_cells):
        color = int(client.cell_color[cell])
        r_idx = int(np.count_nonzero(client.cell_color[:cell] == color))
        row = np.asarray(tables[color][r_idx * padded_rb : (r_idx + 1) * padded_rb])
        packed = np.frombuffer(pack_cell(idx, cell), dtype=np.uint8)
        assert np.array_equal(row[: len(packed)], packed) and not row[len(packed) :].any()
    assert [int(m) for m in rows] == np.bincount(client.cell_color).tolist()


def test_build_job_rejects_non_byte_codes_and_client_pal_holds_only_modeled_state(tmp_path: Path) -> None:
    """client.pal's state arrays (books, projection, 1 B centroid codes, u16 colors) are exactly the
    ``client_state_bytes`` model that job.json records; n_bits != 8 is rejected (1 B codes, bit-exact scores)."""
    q = np.ones((3, 16), dtype=np.float32)
    for dtype, opq_dim in (("fp32", None), ("fp16", 8), ("int8", 8), ("int8", None)):
        idx = make_synthetic_index(k=40, p=4, h=6, m_sub=4, d=16, opq_dim=opq_dim, dtype="fp32")
        meta = build_job(idx, q, tmp_path / f"{dtype}_{opq_dim}", topk=3, dtype=dtype)
        size = (tmp_path / f"{dtype}_{opq_dim}" / "client.pal").stat().st_size
        assert size - HEADER.size - q.nbytes - 3 * 4 * 4 == meta["costs"]["client_state_bytes"]
    with pytest.raises(ValueError, match="n_bits == 8"):
        build_job(make_synthetic_index(k=8, p=2, h=4, m_sub=4, n_bits=6, d=8), q[:, :8], tmp_path / "nb6", topk=2)


def test_write_padded_workload_streams_chunks_identically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    width, rows = 5000, [7, 1, 4]
    tables = [rng.integers(0, 256, size=(m, width), dtype=np.uint8) for m in rows]
    targets = np.array([[6, 0, 3], [0, 0, 0]], dtype=np.uint64)
    whole = write_padded_workload(tmp_path / "whole.bin", rows, targets, tables, width=width)
    monkeypatch.setattr(bench_jobs, "CHUNK_BYTES", 2 * 2 * TILE_BYTES)  # 2-row pad buffer: forces partial blocks
    chunked = write_padded_workload(
        tmp_path / "chunked.bin", rows, targets, [iter([t[:3], t[3:]]) for t in tables], width=width
    )
    assert whole == chunked and whole[1] == 2
    assert (tmp_path / "whole.bin").read_bytes() == (tmp_path / "chunked.bin").read_bytes()
    assert whole[0] == sha256_file(tmp_path / "whole.bin")
    with pytest.raises(ValueError, match="color table must be"):
        write_padded_workload(tmp_path / "bad.bin", rows, targets, [tables[0][:6], *tables[1:]], width=width)
    with pytest.raises(ValueError, match="color table must be"):
        write_padded_workload(tmp_path / "bad.bin", rows, targets, [iter([tables[0], tables[0][:1]]), *tables[1:]], width=width)


@pytest.mark.parametrize("bundle_rows", [None, 0, 2])
def test_build_job_records_compute_index_costs(tmp_path: Path, bundle_rows: int | None) -> None:
    """job.json costs = compute_index_costs(index, bundle_rows): reinspire wire / storage bytes and client state."""
    idx = make_synthetic_index(k=300, p=4, h=16, m_sub=8, n_bits=8, d=16, opq_dim=8, dtype="fp16")
    meta = build_job(idx, np.ones((2, 16), dtype=np.float32), tmp_path / "job", topk=3, bundle_rows=bundle_rows)
    br = 1 if bundle_rows is None else bundle_rows
    costs = compute_index_costs(idx, bundle_rows=br)
    pir = costs["reinspire"]
    assert meta["bundle_rows"] == br and load_job(tmp_path / "job") == meta
    assert meta["costs"] == {
        "upload_bytes": pir["upload_bytes"],
        "download_bytes": pir["download_bytes"],
        "server_storage_bytes": pir["server_storage_bytes"],
        "client_state_bytes": costs["client_state_bytes"],
    }
    # Uncolored indexes are exported one winner per round-robin color cell % P; costs follow that layout.
    uncolored = replace(idx, colors=None, config=replace(idx.config, coloring="off", num_colors=None))
    meta_u = build_job(uncolored, np.ones((2, 16), dtype=np.float32), tmp_path / "job_u", topk=3, bundle_rows=bundle_rows)
    assert meta_u["costs"] == meta["costs"] and meta_u["expected"]["route"] == meta["expected"]["route"]
    with pytest.raises(ValueError, match="bundle_rows"):
        build_job(idx, np.ones((1, 16), dtype=np.float32), tmp_path / "job_bad", topk=3, bundle_rows=-1)


def test_collect_input_digests_reuses_job_json_digests(tmp_path: Path) -> None:
    """Digests recorded at export (job.json / job2.json) are reused: multi-GB workloads are not re-hashed per run."""
    from bench.run import collect_input_digests

    idx = make_synthetic_index(k=6, p=2, h=4, m_sub=4, d=8)
    meta = build_job(idx, np.ones((1, 8), dtype=np.float32), tmp_path, topk=2)
    with (tmp_path / "workload.bin").open("r+b") as f:  # a re-hash would now disagree with the recorded digest
        f.seek(100)
        f.write(b"\xff")
    digests = collect_input_digests(tmp_path)
    assert digests["workload.bin"] == meta["workload_sha256"] != sha256_file(tmp_path / "workload.bin")
    assert digests["client.pal"] == meta["client_sha256"] and digests["job.json"] == sha256_file(tmp_path / "job.json")
    run2 = tmp_path / "pal2"
    for rel in ("client2.pal", "hop1/workload.bin", "hop2/workload.bin"):
        (run2 / rel).parent.mkdir(parents=True, exist_ok=True)
        (run2 / rel).write_bytes(b"x")
    job2 = {
        "client_file": "client2.pal", "client_sha256": "c" * 64,
        "hop1": {"workload_file": "hop1/workload.bin", "workload_sha256": "1" * 64},
        "hop2": {"workload_file": "hop2/workload.bin", "workload_sha256": "2" * 64},
    }
    (run2 / "job2.json").write_text(json.dumps(job2), encoding="utf-8")
    digests = collect_input_digests(run2)
    assert (digests["client2.pal"], digests["hop1/workload.bin"], digests["hop2/workload.bin"]) == (
        "c" * 64, "1" * 64, "2" * 64,
    )


def test_build_job_1hop_openmp_matches_fallback_and_memmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    idx = make_synthetic_index(k=37, p=3, h=70, m_sub=64, n_bits=8, d=64)
    queries = np.random.default_rng(91).standard_normal((3, 64)).astype(np.float32)
    monkeypatch.setattr(bench_jobs, "CHUNK_BYTES", 3 * 2 * TILE_BYTES)

    codes_npy = tmp_path / "codes.npy"
    np.save(codes_npy, idx.codes, allow_pickle=False)
    mmap_codes = np.load(codes_npy, mmap_mode="r", allow_pickle=False)

    for cell_dt in (np.int32, np.int64):
        idx_case = replace(idx, codes=mmap_codes, cells=idx.cells.astype(cell_dt))
        fast_dir = tmp_path / f"fast_{cell_dt.__name__}"
        meta_fast = build_job(idx_case, queries, fast_dir, topk=5)

        monkeypatch.setattr(bench_jobs, "_DEFAULT_WRITE_PADDED_WORKLOAD", object())
        slow_dir = tmp_path / f"slow_{cell_dt.__name__}"
        meta_slow = build_job(idx_case, queries, slow_dir, topk=5)
        monkeypatch.setattr(bench_jobs, "_DEFAULT_WRITE_PADDED_WORKLOAD", write_padded_workload)

        assert meta_fast == meta_slow
        assert (fast_dir / "workload.bin").read_bytes() == (slow_dir / "workload.bin").read_bytes()
        assert (fast_dir / "client.pal").read_bytes() == (slow_dir / "client.pal").read_bytes()


def test_export_palette2_job_openmp_matches_fallback(
    palette2_built: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bench.jobs import PAL2_JOB_FILES, export_palette2_job

    index, _, q = palette2_built
    monkeypatch.setattr(bench_jobs, "CHUNK_BYTES", 2 * 2 * TILE_BYTES)
    fast_dir = tmp_path / "pal2_fast"
    meta_fast = export_palette2_job(index, q[:2], fast_dir, topk=5)

    monkeypatch.setattr(bench_jobs, "_DEFAULT_WRITE_PADDED_WORKLOAD", object())
    slow_dir = tmp_path / "pal2_slow"
    meta_slow = export_palette2_job(index, q[:2], slow_dir, topk=5)

    assert meta_fast == meta_slow
    for rel in PAL2_JOB_FILES:
        assert (fast_dir / rel).read_bytes() == (slow_dir / rel).read_bytes()


def test_load_workload_ext(tmp_path: Path) -> None:
    lib = load_workload_ext()
    assert isinstance(lib, ctypes.CDLL) and load_workload_ext() is lib
    custom = load_workload_ext(cache_dir=tmp_path)
    assert isinstance(custom, ctypes.CDLL) and any(tmp_path.glob("workload_*.so"))
