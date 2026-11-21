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

"""Unit tests for BEIR, MS MARCO document, and TexMex dataset loaders."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from datasets import Dataset

from palette.datasets import (
    MSMARCO_DOCUMENT_FILES,
    exact_l2_neighbors,
    load_beir_subset,
    load_msmarco_document_subset,
    load_texmex_subset,
    read_bvecs,
    read_fvecs,
    read_ivecs,
)
from palette.embedder import doc_text
from tests.conftest import write_msmarco_docs, write_vecs


def _write_bvecs(path: Path, values: np.ndarray) -> None:
    with path.open("wb") as handle:
        for row in values:
            handle.write(np.asarray([len(row)], dtype="<i4").tobytes())
            handle.write(np.asarray(row, dtype=np.uint8).tobytes())


def _tiny_texmex(root: Path, name: str = "sift") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    directory = root / name
    directory.mkdir()
    base = np.asarray([[0, 0, 0], [4, 0, 0], [0, 4, 0], [1, 0, 0], [0, 1, 0], [8, 8, 8]], dtype=np.float32)
    queries = np.asarray([[0, 0, 0], [4, 0, 0]], dtype=np.float32)
    truth = np.asarray([[0, 3, 4], [1, 3, 0]], dtype=np.int32)
    write_vecs(directory / f"{name}_base.fvecs", base)
    write_vecs(directory / f"{name}_query.fvecs", queries)
    write_vecs(directory / f"{name}_groundtruth.ivecs", truth)
    return base, queries, truth


@pytest.mark.parametrize("name", ["sift", "gist"])
def test_texmex_readers_and_subset_ground_truth(tmp_path: Path, name: str) -> None:
    base, queries, truth = _tiny_texmex(tmp_path, name)
    directory = tmp_path / name

    np.testing.assert_array_equal(read_fvecs(directory / f"{name}_base.fvecs"), base)
    np.testing.assert_array_equal(read_ivecs(directory / f"{name}_groundtruth.ivecs"), truth)
    data = load_texmex_subset(name, subset_size=5, num_queries=2, root=tmp_path, ground_truth_k=2, seed=3)

    assert data.doc_ids == ["b0", "b1", "b2", "b3", "b4"]
    np.testing.assert_array_equal(data.query_vectors, queries)
    assert data.qrels == {"q0": {"b0": 2, "b3": 1}, "q1": {"b1": 2, "b3": 1}}
    np.testing.assert_array_equal(data.neighbors, [[0, 3], [1, 3]])
    np.testing.assert_array_equal(data.embeddings, base[:5])


def test_bigann_bvecs_prefix_and_ties(tmp_path: Path) -> None:
    directory = tmp_path / "bigann"
    directory.mkdir()
    base = np.asarray([[0, 2], [6, 2], [4, 2], [2, 2]], dtype=np.uint8)
    queries = np.asarray([[3, 2]], dtype=np.uint8)
    _write_bvecs(directory / "bigann_base.bvecs", base)
    _write_bvecs(directory / "bigann_query.bvecs", queries)

    np.testing.assert_array_equal(read_bvecs(directory / "bigann_base.bvecs"), base)
    data = load_texmex_subset("bigann", 2, 1, root=tmp_path, ground_truth_k=1)
    assert data.doc_ids == ["b0", "b1"]
    assert data.qrels == {"q0": {"b0": 1}}
    assert data.neighbors.tolist() == [[0]]

    with pytest.raises(ValueError, match="cached prefix is too short"):
        load_texmex_subset("bigann", 10, 1, root=tmp_path)


def test_exact_l2_neighbors_matches_dense_oracle_and_ties() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(45, 6)).astype(np.float32)
    base[44] = base[0]
    queries = np.vstack((base[0], rng.normal(size=(3, 6)))).astype(np.float32)

    neighbors = exact_l2_neighbors(base, queries, 8, batch_size=2)
    distances = np.sum((base.astype(np.float64)[None] - queries[:, None]) ** 2, axis=2)
    expected = np.argsort(distances, axis=1, kind="stable")[:, :8]
    np.testing.assert_array_equal(neighbors, expected)


def test_vector_readers_reject_corrupted_headers(tmp_path: Path) -> None:
    path = tmp_path / "bad.fvecs"
    write_vecs(path, np.zeros((16, 2), dtype=np.float32))
    raw = np.memmap(path, dtype=np.int32, mode="r+").reshape(-1, 3)
    raw[3, 0] = 5
    raw.flush()
    with pytest.raises(ValueError, match="inconsistent"):
        read_fvecs(path)

    byte_path = tmp_path / "bad.bvecs"
    _write_bvecs(byte_path, np.zeros((2, 2), dtype=np.uint8))
    with byte_path.open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="invalid"):
        read_bvecs(byte_path)


@pytest.mark.parametrize("compressed", [False, True])
def test_msmarco_document_subset_retains_positives_and_titles(tmp_path: Path, compressed: bool) -> None:
    write_msmarco_docs(tmp_path, compressed=compressed)
    docs, queries, qrels, split = load_msmarco_document_subset(5, 1, root=tmp_path, seed=42)
    assert len(docs) == 5
    assert queries == {"01": "first question"}
    assert qrels == {"01": {"D18": 2, "D19": 1}}
    assert split == "dev"
    assert {"D18", "D19"} <= {d.doc_id for d in docs}
    assert doc_text(docs[-1]) == "Title 19. Body 19"
    assert load_msmarco_document_subset(5, 1, root=tmp_path, seed=42)[0] == docs
    assert load_msmarco_document_subset(5, 1, root=tmp_path, seed=43)[0] != docs


def test_msmarco_document_subset_error_handling(tmp_path: Path) -> None:
    write_msmarco_docs(tmp_path)
    with pytest.raises(ValueError, match="exceed subset_size"):
        load_msmarco_document_subset(1, 1, root=tmp_path)
    with pytest.raises(ValueError, match="official 'dev'"):
        load_msmarco_document_subset(3, 1, root=tmp_path, qrels_split="test")
    (tmp_path / MSMARCO_DOCUMENT_FILES[2]).write_text("01 0 Dmissing 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="absent from corpus"):
        load_msmarco_document_subset(3, 1, root=tmp_path)


def test_beir_subset_loads_and_validates_positives() -> None:
    def mock_load(path: str, name: str | None = None, split: str | None = None) -> Dataset:
        if name == "queries":
            return Dataset.from_list([{"_id": "q0", "text": "zero"}, {"_id": "q1", "text": "positive"}])
        if "qrels" in path:
            assert split == "validation"
            return Dataset.from_list(
                [{"query-id": "q0", "corpus-id": "d0", "score": 0}, {"query-id": "q1", "corpus-id": "d1", "score": 2}]
            )
        return Dataset.from_list(
            [
                {"_id": "d0", "text": "distractor", "title": "T0"},
                {"_id": "d1", "text": "relevant", "title": ""},
                {"_id": "d2", "text": "other", "title": None},
            ]
        )

    with patch("palette.datasets.load_dataset", side_effect=mock_load):
        docs, queries, qrels, split = load_beir_subset("msmarco", 2, 1, seed=0)
        assert len(docs) == 2
        assert queries == {"q1": "positive"}
        assert qrels == {"q1": {"d1": 2}}
        assert split == "validation"
        assert "d1" in {d.doc_id for d in docs}
