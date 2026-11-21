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

"""Palette (1-hop): index build, plaintext search and evaluation on tiny synthetic data, via the API and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from smoke.conftest import require


@pytest.fixture(autouse=True)
def _needs_palette() -> None:
    require("palette")


def _write_vecs(path: Path, vectors: np.ndarray) -> None:
    """TexMex ``.fvecs`` / ``.ivecs`` records: int32 dimension, then the row."""
    arr = np.ascontiguousarray(vectors, dtype="<f4" if np.issubdtype(vectors.dtype, np.floating) else "<i4")
    out = np.empty((len(arr), 1 + arr.shape[1]), dtype="<i4")
    out[:, 0] = arr.shape[1]
    out[:, 1:] = arr.view("<i4")
    out.tofile(path)


@pytest.mark.parametrize(("dtype", "opq_dim"), [("fp32", None), ("fp16", 8)])
def test_build_index_search_and_evaluate(tmp_path: Path, dtype: str, opq_dim: int | None) -> None:
    from palette.config import IndexConfig
    from palette.evaluation import evaluate_index
    from palette.indexer import build_index
    from palette.search import run_search, search, search_one

    x = np.random.default_rng(123).normal(size=(64, 8)).astype(np.float32)
    queries = x[:4].copy()
    cfg = IndexConfig(
        metric="ip", n_clusters=4, max_cluster_size=24, n_probe=2, coloring="equitable", num_colors=2,
        m_subvectors=4, n_bits=4, train_size=64, opq_dim=opq_dim, dtype=dtype, seed=7,  # type: ignore[arg-type]
    )
    index = build_index(x, cfg, output_dir=tmp_path / "idx")
    assert index.codebooks.dtype == (np.float16 if dtype == "fp16" else np.float32)

    results = search(index, queries, top_k=5)
    assert len(results) == len(queries)
    for i, item in enumerate(results):
        single = search_one(index, queries[i], top_k=5)
        np.testing.assert_array_equal(item.positions, single.positions)
        np.testing.assert_allclose(item.scores, single.scores, rtol=1e-5, atol=1e-6)
        assert item.scores.dtype == np.float32 and len(np.unique(item.positions)) == len(item.positions)

    payload = run_search(tmp_path / "idx", query_vector=queries[0], top_k=3, output_file=tmp_path / "out.json")
    assert len(payload["retrieved_docs"]) == 3 and (tmp_path / "out.json").is_file()

    report = evaluate_index(
        index, queries, {f"q{i}": {f"d{i}": 1} for i in range(4)}, query_ids=[f"q{i}" for i in range(4)],
        doc_ids=[f"d{i}" for i in range(64)], metrics=("R@1", "R@5", "nDCG@5"), top_k=5,
    )
    assert report["counts"]["evaluated_queries"] == 4
    assert {"R@5", "nDCG@5", "reach_colored@2"} <= set(report["metrics"])
    assert report["server_work"]["status"] == "counted"
    assert report["reinspire_costs"]["total_communication_bytes"] > 0


def test_cli_index_embed_search_evaluate(tmp_path: Path) -> None:
    """``palette index / embed / search / evaluate`` on a 24-vector SIFT-format corpus (no encoder needed)."""
    from palette.cli import main

    sift = tmp_path / "sift"
    sift.mkdir()
    base = np.random.default_rng(55).normal(size=(24, 4)).astype(np.float32)
    _write_vecs(sift / "sift_base.fvecs", base)
    _write_vecs(sift / "sift_query.fvecs", base[:3].copy())
    _write_vecs(sift / "sift_groundtruth.ivecs", np.zeros((3, 4), dtype=np.int32))

    idx = tmp_path / "idx"
    assert main([
        "index", "--dataset_name", "sift", "--dataset_root", str(tmp_path), "--subset_size", "24",
        "--num_queries", "3", "--ground_truth_k", "4", "--output_dir", str(idx), "--metric", "l2",
        "--n_clusters", "3", "--max_cluster_size", "10", "--n_probe", "2", "--coloring", "off",
        "--m_subvectors", "2", "--n_bits", "4",
    ]) == 0
    assert (idx / "manifest.json").is_file()
    assert main(["embed", "--index_dir", str(idx), "--output_dir", str(tmp_path / "q"), "--query_id", "q0"]) == 0
    assert (tmp_path / "q" / "adc_lut.npy").is_file()

    out = tmp_path / "search.json"
    assert main(["search", "--index_dir", str(idx), "--query_id", "q0", "--top_k", "4", "--output_file", str(out)]) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["retrieved_docs"]) == 4

    ev = tmp_path / "eval"
    assert main(["evaluate", "--index_dir", str(idx), "--output_dir", str(ev), "--metrics", "R@1", "nDCG@4",
                 "--top_k", "4", "--save_run"]) == 0
    for name in ("summary.json", "summary.csv", "per_query.jsonl", "run.jsonl"):
        assert (ev / name).is_file()
