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

"""End-to-end Palette index construction from vectors, documents, or datasets."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from palette.clustering import ClusterLayout, build_clusters
from palette.config import IndexConfig
from palette.datasets import TEXMEX_FILES, Document
from palette.embedder import DEFAULT_BATCH_SIZE, embed_documents
from palette.math import BATCH_SIZE
from palette.prepare import (
    NATIVE_ENCODER,
    PrepareSpec,
    load_inputs,
    prepare_inputs,
    read_manifest,
)
from palette.representations.pq import Int8Tables, fit_pq, pq_encode
from palette.storage import (
    Index,
    ensure_empty_output_dir,
    link_index_sidecars,
    save,
    staged_dir,
)


def build_index(
    inputs: np.ndarray | Sequence[Document | str],
    config: IndexConfig | None = None,
    *,
    output_dir: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    compute_batch_size: int = BATCH_SIZE,
    layout: ClusterLayout | None = None,
    pq: tuple[np.ndarray, np.ndarray | None, np.ndarray, Int8Tables | None] | None = None,
    centroid_codes: np.ndarray | None = None,
) -> Index:
    """Build a Palette index from embedded vectors or raw documents.

    Pipeline:
    1. Embed documents with ``config.encoder`` (or validate 2D float32 ``inputs``).
    2. Fit L2 K-means; fail if ``K * H < N``.
    3. Hard capacity assignment without duplicates.
    4. Recompute exact float32 centroids from assigned members.
    5. Pad every cell to ``min(H, N)`` with metric-nearest non-members.
    6. Optional balanced centroid coloring (``'localsearch'`` or ``'equitable'``).
    7. Fit PQ/OPQ in fp32 via ``palette.representations.pq``, store in ``config.dtype``.

    Invariant: returns a validated ``Index`` (and writes it to ``output_dir`` when given).
    """
    cfg = IndexConfig() if config is None else config
    embeddings: np.ndarray | None = None
    if isinstance(inputs, np.ndarray):
        if layout is not None and pq is not None:
            if inputs.ndim != 2 or not len(inputs) or inputs.shape[1] < 1:
                raise ValueError("input embeddings must be a non-empty finite 2D float32 matrix")
        else:
            embeddings = np.ascontiguousarray(inputs, dtype=np.float32)
            if (
                embeddings.ndim != 2
                or not len(embeddings)
                or embeddings.shape[1] < 1
                or not np.isfinite(embeddings).all()
            ):
                raise ValueError("input embeddings must be a non-empty finite 2D float32 matrix")
    else:
        docs = list(inputs)
        if not docs:
            raise ValueError("input documents must not be empty")
        embeddings = embed_documents(
            docs,
            cfg.encoder,
            normalize=cfg.normalize,
            batch_size=batch_size,
        )

    if layout is None:
        assert embeddings is not None
        layout = build_clusters(embeddings, cfg, batch_size=compute_batch_size)
    if pq is None:
        assert embeddings is not None
        fit_res = fit_pq(
            embeddings,
            cfg.m_subvectors,
            cfg.n_bits,
            opq_dim=cfg.opq_dim,
            train_size=cfg.train_size,
            dtype=cfg.dtype,
            batch_size=compute_batch_size,
            seed=cfg.seed,
            return_int8=True,
        )
        assert len(fit_res) == 3
        codebooks, projection, int8_tables = fit_res
        codes = pq_encode(
            embeddings,
            codebooks,
            projection=projection,
            n_bits=cfg.n_bits,
            batch_size=compute_batch_size,
        )
    else:
        codebooks, projection, codes, int8_tables = pq
    if centroid_codes is None:
        centroid_codes = pq_encode(
            layout.centroids,
            codebooks,
            projection=projection,
            n_bits=cfg.n_bits,
            batch_size=compute_batch_size,
        )
    else:
        expected_code_dtype = np.dtype(np.uint8 if cfg.n_bits <= 8 else np.uint16)
        if (
            centroid_codes.dtype != expected_code_dtype
            or centroid_codes.shape != (len(layout.centroids), cfg.m_subvectors)
        ):
            raise ValueError("centroid_codes shape or dtype does not match config")
    index = Index(
        config=cfg,
        cells=layout.cells,
        n_members=layout.n_members,
        centroids=layout.centroids,
        centroid_codes=centroid_codes,
        codes=codes,
        codebooks=codebooks,
        projection=projection,
        colors=layout.colors,
        int8_tables=int8_tables,
    )
    if output_dir is not None:
        save(output_dir, index)
    return index


def build_index_from_inputs(
    inputs_dir: str | Path,
    output_dir: str | Path,
    config: IndexConfig | None = None,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    compute_batch_size: int = BATCH_SIZE,
    verify: bool = True,
) -> Index:
    """Build a Palette index from a ``palette prepare`` folder and link its sidecars next to it.

    Invariant: atomically populates ``output_dir`` with the index files plus ``doc_ids.json``, ``qrels.json``,
    ``query_ids.json``, ``query_vectors.npy`` (and ``queries.json`` / ``ground_truth.npy`` when prepared)
    and ``inputs_manifest.json``; the index encoder/normalize must match the prepared inputs.
    """
    cfg = IndexConfig() if config is None else config
    out, inp = ensure_empty_output_dir(output_dir), Path(inputs_dir)
    spec = read_manifest(inp)["spec"]
    if spec["encoder"] == NATIVE_ENCODER:
        if cfg.metric != "l2" or cfg.normalize:
            raise ValueError("TexMex datasets require metric='l2' and normalize=False")
    elif (spec["encoder"], spec["normalize"]) != (cfg.encoder, cfg.normalize):
        raise ValueError(
            f"index encoder/normalize ({cfg.encoder}, {cfg.normalize}) differ from prepared inputs "
            f"({spec['encoder']}, {spec['normalize']})"
        )
    vectors = np.array(load_inputs(inp, verify=verify)[0], dtype=np.float32)  # writable in-memory copy
    index = build_index(vectors, cfg, batch_size=batch_size, compute_batch_size=compute_batch_size)
    with staged_dir(out) as staging:
        save(staging, index)
        link_index_sidecars(inp, staging)
    return index


def build_dataset_index(
    dataset_name: str,
    subset_size: int,
    num_queries: int,
    output_dir: str | Path,
    config: IndexConfig | None = None,
    *,
    dataset_root: str | Path | None = None,
    qrels_split: str | None = None,
    ground_truth_k: int = 100,
    batch_size: int = DEFAULT_BATCH_SIZE,
    compute_batch_size: int = BATCH_SIZE,
    inputs_dir: str | Path | None = None,
) -> Index:
    """Prepare (or reuse) a benchmark dataset subset, then build its Palette index with sidecars.

    Invariant: inputs come from ``palette.prepare.prepare_inputs`` keyed on the dataset selection and
    ``config.encoder``/``normalize``/``seed``; with ``inputs_dir`` they are created there or reused after
    hash verification, otherwise they live in a temporary folder. See ``build_index_from_inputs``.
    """
    cfg = IndexConfig() if config is None else config
    out = ensure_empty_output_dir(output_dir)
    if dataset_name in TEXMEX_FILES and (cfg.metric != "l2" or cfg.normalize):
        raise ValueError("TexMex datasets require metric='l2' and normalize=False")
    spec = PrepareSpec(
        dataset_name,
        subset_size,
        num_queries,
        encoder=cfg.encoder,
        normalize=cfg.normalize,
        seed=cfg.seed,
        qrels_split=qrels_split,
        ground_truth_k=ground_truth_k,
    )
    kw = {"batch_size": batch_size, "compute_batch_size": compute_batch_size, "verify": False}
    if inputs_dir is not None:
        prepare_inputs(spec, inputs_dir, dataset_root=dataset_root, batch_size=batch_size)
        return build_index_from_inputs(inputs_dir, out, cfg, **kw)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-inputs-", dir=out.parent) as tmp:
        prepare_inputs(spec, Path(tmp) / "inputs", dataset_root=dataset_root, batch_size=batch_size)
        return build_index_from_inputs(Path(tmp) / "inputs", out, cfg, **kw)
