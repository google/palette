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

"""Contract tests for Palette index validation, saving, and loading."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from palette.cli import main as cli_main
from palette.config import IndexConfig
from palette.evaluation import evaluate_index
from palette.indexer import build_index
from palette.pack import pack_cell
from palette.search import compute_lut, search
from palette.storage import Index, Int8Tables, load, save, validate
from tests.conftest import make_eval_problem, make_synthetic_index


def _make_index(
    *, dtype: str = "fp32", coloring: str = "off", opq_dim: int | None = None, n_bits: int = 8
) -> Index:
    return make_synthetic_index(
        k=2, p=2, h=4, m_sub=2, n_bits=n_bits, d=6, opq_dim=opq_dim, metric="l2", dtype=dtype,
        coloring=coloring, n_codewords=4, n_docs=4,
        cells=np.asarray([[0, 1, 2, 3], [2, 3, 0, 1]], dtype=np.int32),
        n_members=np.asarray([2, 2], dtype=np.int32),
    )


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "int8"])
@pytest.mark.parametrize("coloring", ["off", "equitable"])
@pytest.mark.parametrize("opq_dim", [None, 4])
@pytest.mark.parametrize("mmap", [True, False])
def test_save_and_load_round_trip(
    tmp_path: Path, dtype: str, coloring: str, opq_dim: int | None, mmap: bool
) -> None:
    index = _make_index(dtype=dtype, coloring=coloring, opq_dim=opq_dim)
    validate(index)
    save(tmp_path, index)

    for req in ("config.json", "manifest.json", "cells.npy", "n_members.npy", "centroids.npy",
                "centroid_codes.npy", "codes.npy", "codebooks.npy"):
        assert (tmp_path / req).is_file()
    assert (tmp_path / "codebook_means.npy").is_file() is (dtype == "int8")
    assert (tmp_path / "codebook_scales.npy").is_file() is (dtype == "int8")
    assert (tmp_path / "projection.npy").is_file() is (opq_dim is not None)
    assert (tmp_path / "projection_scales.npy").is_file() is (dtype == "int8" and opq_dim is not None)
    assert (tmp_path / "colors.npy").is_file() is (coloring != "off")

    if dtype == "int8":
        assert np.load(tmp_path / "codebooks.npy").dtype == np.int8
        assert np.load(tmp_path / "codebook_means.npy").dtype == np.float32
        assert np.load(tmp_path / "codebook_scales.npy").dtype == np.float32
        if opq_dim is not None:
            assert np.load(tmp_path / "projection.npy").dtype == np.int8
            assert np.load(tmp_path / "projection_scales.npy").dtype == np.float32

    loaded = load(tmp_path, mmap=mmap)
    assert loaded.config == index.config
    assert (loaded.n_cells, loaded.h_eff, loaded.n_docs, loaded.dim) == (2, 4, 4, 6)
    for field in ("cells", "n_members", "centroids", "centroid_codes", "codes", "codebooks"):
        np.testing.assert_array_equal(getattr(loaded, field), getattr(index, field))
    if opq_dim is not None:
        assert loaded.projection is not None and index.projection is not None
        np.testing.assert_array_equal(loaded.projection, index.projection)
    else:
        assert loaded.projection is None
    if coloring != "off":
        assert loaded.colors is not None and index.colors is not None
        np.testing.assert_array_equal(loaded.colors, index.colors)
    else:
        assert loaded.colors is None
    if dtype == "int8":
        assert isinstance(loaded.int8_tables, Int8Tables) and isinstance(index.int8_tables, Int8Tables)
        for field in ("codebooks", "codebook_means", "codebook_scales"):
            np.testing.assert_array_equal(getattr(loaded.int8_tables, field), getattr(index.int8_tables, field))
    else:
        assert loaded.int8_tables is None
    assert isinstance(loaded.codes, np.memmap) is mmap

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"arrays", "config_file", "config_sha256"}


def test_uint16_codes_when_nbits_exceeds_eight(tmp_path: Path) -> None:
    index = _make_index(n_bits=10)
    assert index.codes.dtype == np.uint16
    save(tmp_path, index)
    loaded = load(tmp_path, mmap=False)
    assert loaded.codes.dtype == np.uint16
    np.testing.assert_array_equal(loaded.codes, index.codes)


def test_validate_rejects_broken_invariants() -> None:
    base = _make_index(coloring="equitable", opq_dim=4)
    bad_cells, bad_codes, bad_cc = base.cells.copy(), base.codes.copy(), base.centroid_codes.copy()
    bad_cells[0, 0] = bad_codes[0, 0] = bad_cc[0, 0] = 99
    assert base.p_eff == 2
    for mutated, match in (
        (replace(base, cells=base.cells.astype(np.int64)), "cells must be int32"),
        (replace(base, cells=bad_cells), r"outside \[0, N\)"),
        (replace(base, n_members=np.asarray([5, 1], dtype=np.int32)), "n_members must lie in"),
        (replace(base, codebooks=base.codebooks.astype(np.float16)), "codebooks shape or dtype"),
        (replace(base, codes=bad_codes), "codes dtype or codeword range"),
        (replace(base, centroid_codes=bad_cc), "centroid_codes"),
        (replace(base, projection=None), "projection"),
        (replace(base, colors=None), "colors"),
        (replace(base, colors=np.asarray([0, 0], dtype=np.int32)), "every label"),
    ):
        with pytest.raises(ValueError, match=match):
            validate(mutated)

    base_int8 = _make_index(dtype="int8", coloring="equitable", opq_dim=4)
    validate(base_int8)
    bad_cb = base_int8.codebooks.copy()
    bad_cb[0, 0, 0] += 1.0
    with pytest.raises(ValueError, match="int8_tables.codebooks"):
        validate(replace(base_int8, codebooks=bad_cb))
    assert base_int8.projection is not None
    bad_proj = base_int8.projection.copy()
    bad_proj[0, 0] += 1.0
    with pytest.raises(ValueError, match="int8_tables.projection"):
        validate(replace(base_int8, projection=bad_proj))


def test_load_rejects_tampered_digests_and_paths(tmp_path: Path) -> None:
    index = _make_index()
    save(tmp_path, index)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest must be a JSON object"):
        load(tmp_path)

    manifest["arrays"]["codes"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load(tmp_path)

    manifest["arrays"]["codes"]["file"] = "../codes.npy"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="plain .npy filename"):
        load(tmp_path)


def test_save_refuses_to_overwrite_existing_index(tmp_path: Path) -> None:
    index = _make_index()
    save(tmp_path, index)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        save(tmp_path, index)


@pytest.mark.parametrize(
    ("dtype", "n_bits", "opq_dim"),
    [("fp32", 4, 8), ("fp16", 8, 8), ("int8", 6, 8), ("int8", 6, None), ("fp32", 10, None)],
)
def test_save_load_mmap_and_cli_embed_lut_agreement(
    tmp_path: Path, dtype: str, n_bits: int, opq_dim: int | None
) -> None:
    x, q, qrels, _, docs, qids = make_eval_problem(64, 16, 4, seed=109, qid_prefix="q")
    cfg = IndexConfig(
        metric="ip", n_clusters=4, max_cluster_size=20, n_probe=2, coloring="equitable", num_colors=2,
        m_subvectors=4, n_bits=n_bits, opq_dim=opq_dim, dtype=dtype, train_size=len(x), seed=0,  # type: ignore[arg-type]
    )
    idx_dir = tmp_path / f"idx_{dtype}_{n_bits}_{opq_dim}"
    index = build_index(x, cfg, output_dir=idx_dir)
    (idx_dir / "query_ids.json").write_text(json.dumps(qids) + "\n", encoding="utf-8")
    np.save(idx_dir / "query_vectors.npy", q, allow_pickle=False)

    if dtype == "int8":
        assert index.codebooks.dtype == np.float32
        assert np.load(idx_dir / "codebooks.npy").dtype == np.int8
        assert np.load(idx_dir / "codebook_means.npy").dtype == np.float32
        assert np.load(idx_dir / "codebook_scales.npy").dtype == np.float32
        if opq_dim is not None:
            assert index.projection is not None and index.projection.dtype == np.float32
            assert np.load(idx_dir / "projection.npy").dtype == np.int8
            assert np.load(idx_dir / "projection_scales.npy").dtype == np.float32

    orig_eval = evaluate_index(index, q, qrels, query_ids=qids, doc_ids=docs, top_k=100)
    orig_search = search(index, q, top_k=10)
    assert isinstance(orig_search, list)

    for mmap in (False, True):
        loaded = load(idx_dir, mmap=mmap)
        np.testing.assert_array_equal(loaded.codebooks, index.codebooks)
        if opq_dim is not None:
            assert loaded.projection is not None and index.projection is not None
            np.testing.assert_array_equal(loaded.projection, index.projection)
        else:
            assert loaded.projection is None
        for cid in range(index.n_cells):
            assert pack_cell(loaded, cid) == pack_cell(index, cid)
        loaded_search = search(loaded, q, top_k=10)
        assert isinstance(loaded_search, list)
        for r1, r2 in zip(orig_search, loaded_search, strict=True):
            np.testing.assert_array_equal(r1.cells, r2.cells)
            np.testing.assert_array_equal(r1.positions, r2.positions)
            np.testing.assert_array_equal(r1.scores, r2.scores)
        loaded_eval = evaluate_index(loaded, q, qrels, query_ids=qids, doc_ids=docs, top_k=100)
        assert loaded_eval["metrics"] == orig_eval["metrics"]
        assert loaded_eval["costs"] == orig_eval["costs"]

    embed_out = tmp_path / f"embed_{dtype}_{n_bits}_{opq_dim}"
    assert cli_main(["embed", "--index_dir", str(idx_dir), "--output_dir", str(embed_out), "--query_id", "q0"]) == 0
    np.testing.assert_array_equal(np.load(embed_out / "adc_lut.npy"), compute_lut(index, q[0]))
