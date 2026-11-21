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

"""BEIR, MS MARCO document, and TexMex vector dataset loaders."""

from __future__ import annotations

import gzip
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from datasets import load_dataset

from palette.embedder import Document
from palette.math import topk_corpus

TEXMEX_FILES: dict[str, tuple[str, str, str]] = {
    "sift": ("sift_base.fvecs", "sift_query.fvecs", "sift_groundtruth.ivecs"),
    "gist": ("gist_base.fvecs", "gist_query.fvecs", "gist_groundtruth.ivecs"),
    "bigann": ("bigann_base.bvecs", "bigann_query.bvecs", "bigann_gnd"),
}
MSMARCO_DOCUMENT_FILES = ("msmarco-docs.tsv", "msmarco-docdev-queries.tsv", "msmarco-docdev-qrels.tsv")


@dataclass(frozen=True, slots=True)
class TexmexData:
    """Prefix of a TexMex vector benchmark with exact L2 nearest-neighbor truth.

    Invariant: ``qrels`` grade the exact top-``ground_truth_k`` neighbors ``K - rank`` (1-NN = K, K-th NN = 1).
    """

    doc_ids: list[str]
    embeddings: np.ndarray
    query_ids: list[str]
    query_vectors: np.ndarray
    qrels: dict[str, dict[str, int]]
    ground_truth_k: int
    source_dir: Path
    neighbors: np.ndarray
    ground_truth_source: str


def _vec_records(path: str | Path, payload_dtype: np.dtype | type) -> np.ndarray:
    path = Path(path)
    elem_bytes = np.dtype(payload_dtype).itemsize
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    if raw.size < 4:
        raise ValueError(f"empty or truncated vector file: {path}")
    dim = int(raw[:4].view("<i4")[0])
    stride = 4 + dim * elem_bytes
    if dim < 1 or raw.size % stride != 0:
        raise ValueError(f"invalid vector records in {path}")
    records = raw.reshape(-1, stride)
    if not np.all(np.ascontiguousarray(records[:, :4]).view("<i4").reshape(-1) == dim):
        raise ValueError(f"inconsistent vector dimensions in {path}")
    return records[:, 4:].view(payload_dtype).reshape(len(records), dim)


def read_fvecs(path: str | Path, rows: np.ndarray | None = None) -> np.ndarray:
    """Read TexMex ``.fvecs`` float32 vectors, optionally indexing ``rows``.

    Invariant: returns a contiguous ``(N, D)`` float32 array after validating record headers.
    """
    vecs = _vec_records(path, "<f4")
    return np.ascontiguousarray(vecs if rows is None else vecs[rows], dtype=np.float32)


def read_ivecs(path: str | Path, rows: np.ndarray | None = None) -> np.ndarray:
    """Read TexMex ``.ivecs`` int32 vectors, optionally indexing ``rows``.

    Invariant: returns a contiguous ``(N, D)`` int32 array after validating record headers.
    """
    vecs = _vec_records(path, "<i4")
    return np.ascontiguousarray(vecs if rows is None else vecs[rows], dtype=np.int32)


def read_bvecs(path: str | Path, rows: np.ndarray | None = None) -> np.ndarray:
    """Read TexMex ``.bvecs`` byte vectors as float32, optionally indexing ``rows``.

    Invariant: returns a contiguous ``(N, D)`` float32 array after validating record headers.
    """
    vecs = _vec_records(path, np.uint8)
    return np.ascontiguousarray(vecs if rows is None else vecs[rows], dtype=np.float32)


def exact_l2_neighbors(base: np.ndarray, queries: np.ndarray, k: int, *, batch_size: int = 65_536) -> np.ndarray:
    """Compute exact L2 top-``k`` neighbors via ``palette.math.topk_corpus`` (streams ``base`` in ``batch_size`` blocks).

    Invariant: returns ``neighbors`` of shape ``(Q, min(k, N))`` int64 ordered by ascending
    L2 distance (tie-broken by ascending corpus index).
    """
    if k < 1 or batch_size < 1 or not len(base):
        raise ValueError("base, k, and batch_size must be positive")
    return topk_corpus(queries, base, k, metric="l2", vector_batch_size=batch_size)[1]


def load_texmex_subset(
    name: str, subset_size: int, num_queries: int, *, root: str | Path = "data/texmex", ground_truth_k: int = 100, seed: int = 0
) -> TexmexData:
    """Load a prefix of SIFT, GIST, or BIGANN and compute its exact L2 ground truth.

    Invariant: returns ``TexmexData`` with at most ``subset_size`` base vectors and
    ``num_queries`` query vectors, finite float32 arrays, and exact prefix L2 truth.
    """
    del seed
    if name not in TEXMEX_FILES or subset_size < 1 or num_queries < 1 or ground_truth_k < 1:
        raise ValueError("invalid dataset name or non-positive subset_size/num_queries/ground_truth_k")
    base_root, (base_file, query_file, _) = Path(root), TEXMEX_FILES[name]
    directory = next((c for c in (base_root / name, base_root) if (c / base_file).is_file() and (c / query_file).is_file()), None)
    if directory is None:
        raise FileNotFoundError(f"{name} vector files not found under {root}")
    reader = read_bvecs if name == "bigann" else read_fvecs
    all_base = _vec_records(directory / base_file, np.uint8 if name == "bigann" else "<f4")
    all_queries = _vec_records(directory / query_file, np.uint8 if name == "bigann" else "<f4")
    if name == "bigann" and (len(all_base) < subset_size or len(all_queries) < num_queries):
        raise ValueError("BIGANN cached prefix is too short for requested subset_size or num_queries")
    count, q_count = min(subset_size, len(all_base)), min(num_queries, len(all_queries))
    embeddings, queries = reader(directory / base_file, np.arange(count)), reader(directory / query_file, np.arange(q_count))
    if embeddings.shape[1] != queries.shape[1] or not (np.isfinite(embeddings).all() and np.isfinite(queries).all()):
        raise ValueError("base and query vectors must be finite and share the same dimension")
    neighbors = exact_l2_neighbors(embeddings, queries, ground_truth_k)
    k_eff = neighbors.shape[1]
    query_ids = [f"q{i}" for i in range(q_count)]
    return TexmexData(
        doc_ids=[f"b{i}" for i in range(count)],
        embeddings=embeddings,
        query_ids=query_ids,
        query_vectors=queries,
        qrels={qid: {f"b{int(pos)}": k_eff - r for r, pos in enumerate(row)} for qid, row in zip(query_ids, neighbors, strict=True)},
        ground_truth_k=k_eff,
        source_dir=directory.resolve(),
        neighbors=neighbors,
        ground_truth_source="recomputed_exact_prefix_l2",
    )


def _open_text_or_gz(root: Path, name: str):
    for candidate in (root / name, root / f"{name}.gz"):
        if candidate.is_file():
            return gzip.open(candidate, "rt", encoding="utf-8") if candidate.suffix == ".gz" else candidate.open(encoding="utf-8")
    raise FileNotFoundError(f"missing {root / name} (or .gz)")


def load_msmarco_document_subset(
    subset_size: int, num_queries: int, *, root: str | Path = "data/msmarco_document", seed: int = 0, qrels_split: str = "dev"
) -> tuple[list[Document], dict[str, str], dict[str, dict[str, int]], str]:
    """Stream MS MARCO documents to retain positive dev queries, their positives, and distractors.

    Invariant: returns ``(documents, queries, qrels, 'dev')`` in original corpus order
    with all positive documents for the selected queries included and no duplicate IDs.
    """
    if subset_size < 1 or num_queries < 1:
        raise ValueError("subset_size and num_queries must be positive")
    if qrels_split != "dev":
        raise ValueError("msmarco_document supports only the official 'dev' qrels split")
    directory = Path(root).expanduser()
    corpus_name, queries_name, qrels_name = MSMARCO_DOCUMENT_FILES

    queries: dict[str, str] = {}
    with _open_text_or_gz(directory, queries_name) as handle:
        for line in handle:
            fields = line.rstrip("\r\n").split("\t", 1)
            if len(fields) != 2 or not fields[0] or fields[0] in queries:
                raise ValueError("invalid or duplicate query in MS MARCO queries file")
            queries[fields[0]] = fields[1]

    relevance: dict[str, dict[str, int]] = {}
    with _open_text_or_gz(directory, qrels_name) as handle:
        for line in handle:
            fields = line.split()
            if len(fields) != 4:
                raise ValueError("invalid TREC qrel line")
            qid, _, doc_id, grade_text = fields
            grade = int(grade_text)
            if grade < 0:
                raise ValueError("qrel grades must be nonnegative")
            prev = relevance.setdefault(qid, {}).get(doc_id)
            if prev is not None and prev != grade:
                raise ValueError(f"conflicting qrels for {qid}/{doc_id}")
            relevance[qid][doc_id] = grade

    selected_ids = sorted(qid for qid in queries if any(g > 0 for g in relevance.get(qid, {}).values()))[:num_queries]
    if not selected_ids:
        raise ValueError("no development queries with positive judgments")
    qrels = {qid: relevance[qid] for qid in selected_ids}
    positives = {doc_id for judgments in qrels.values() for doc_id, g in judgments.items() if g > 0}
    if len(positives) > subset_size:
        raise ValueError("positive documents exceed subset_size")

    capacity, rng = subset_size - len(positives), random.Random(seed)
    positive_rows: dict[str, tuple[int, Document]] = {}
    reservoir: list[tuple[int, Document]] = []
    distractors_seen = 0
    with _open_text_or_gz(directory, corpus_name) as handle:
        for pos, line in enumerate(handle):
            fields = line.rstrip("\r\n").split("\t", 3)
            if len(fields) != 4 or not fields[0]:
                raise ValueError(f"invalid document at line {pos + 1}")
            doc_id, _, title, body = fields
            doc = Document(doc_id, body, title or None)
            if doc_id in positives:
                if doc_id in positive_rows:
                    raise ValueError(f"duplicate document ID {doc_id}")
                positive_rows[doc_id] = (pos, doc)
            else:
                distractors_seen += 1
                slot = len(reservoir) if len(reservoir) < capacity else rng.randrange(distractors_seen)
                if slot < capacity:
                    if slot == len(reservoir):
                        reservoir.append((pos, doc))
                    else:
                        reservoir[slot] = (pos, doc)

    if positives - positive_rows.keys():
        raise ValueError("positive document IDs absent from corpus")
    documents = [doc for _, doc in sorted([*positive_rows.values(), *reservoir])]
    return documents, {qid: queries[qid] for qid in selected_ids}, qrels, "dev"


def load_beir_subset(
    dataset_name: str,
    subset_size: int,
    num_queries: int,
    *,
    seed: int = 0,
    qrels_split: str | None = None,
) -> tuple[list[Document], dict[str, str], dict[str, dict[str, int]], str]:
    """Load a BEIR dataset subset containing selected queries, their positives, and distractors.

    Invariant: returns ``(documents, queries, qrels, split)`` with unique document IDs
    and all positive documents for the selected queries retained.
    """
    if subset_size < 1 or num_queries < 1:
        raise ValueError("subset_size and num_queries must be positive")
    split = qrels_split or ("validation" if dataset_name == "msmarco" else "test")
    q_cols = load_dataset(f"BeIR/{dataset_name}", "queries", split="queries").to_dict()
    all_queries = {str(qid): str(text) for qid, text in zip(q_cols["_id"], q_cols["text"], strict=True)}
    if len(all_queries) != len(q_cols["_id"]):
        raise ValueError("duplicate query IDs")

    r_cols = load_dataset(f"BeIR/{dataset_name}-qrels", split=split).to_dict()
    relevance: dict[str, dict[str, int]] = {}
    for qid, doc_id, score in zip(r_cols["query-id"], r_cols["corpus-id"], r_cols["score"], strict=True):
        grade = int(score)
        if grade < 0 or grade != score:
            raise ValueError("qrels grades must be nonnegative integers")
        judgments = relevance.setdefault(str(qid), {})
        if str(doc_id) in judgments and judgments[str(doc_id)] != grade:
            raise ValueError(f"conflicting qrels for {qid}/{doc_id}")
        judgments[str(doc_id)] = grade

    selected_ids = sorted(qid for qid in all_queries if any(s > 0 for s in relevance.get(qid, {}).values()))[:num_queries]
    if not selected_ids:
        raise ValueError("no queries with positive judgments")
    positives = {doc_id for qid in selected_ids for doc_id, s in relevance[qid].items() if s > 0}
    if len(positives) > subset_size:
        raise ValueError("positive documents exceed subset_size")

    corpus_ds = load_dataset(f"BeIR/{dataset_name}", "corpus", split="corpus")
    corpus_ids = corpus_ds["_id"]
    id_to_pos = {str(doc_id): pos for pos, doc_id in enumerate(corpus_ids)}
    if len(id_to_pos) != len(corpus_ids) or positives - id_to_pos.keys():
        raise ValueError("duplicate or missing positive document IDs in corpus")

    pos_indices = [id_to_pos[doc_id] for doc_id in sorted(positives)]
    pos_set = set(pos_indices)
    distractor_count = min(max(0, subset_size - len(pos_set)), len(corpus_ds) - len(pos_set))
    distractors = (
        random.Random(seed).sample(sorted(set(range(len(corpus_ds))) - pos_set), distractor_count)
        if distractor_count
        else []
    )
    selected = corpus_ds.select(pos_indices + distractors).to_dict()
    titles = selected.get("title") or [None] * len(selected["_id"])
    clean = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)
    documents = [
        Document(str(did), str(txt), clean(title))
        for did, txt, title in zip(selected["_id"], selected["text"], titles, strict=True)
    ]
    return documents, {qid: all_queries[qid] for qid in selected_ids}, {qid: relevance[qid] for qid in selected_ids}, split


@dataclass(frozen=True, slots=True)
class DatasetSubset:
    """A loaded benchmark subset: TexMex vectors (``texmex``) or text ``documents``/``queries``.

    ``kind`` is ``"texmex"``, ``"msmarco_document"`` or ``"beir"``.
    """

    kind: str
    doc_ids: list[str]
    query_ids: list[str]
    qrels: dict[str, dict[str, int]]
    qrels_split: str | None
    texmex: TexmexData | None = None
    documents: list[Document] | None = None
    queries: dict[str, str] | None = None


def load_subset(
    dataset_name: str,
    subset_size: int,
    num_queries: int,
    *,
    root: str | Path | None = None,
    seed: int = 0,
    qrels_split: str | None = None,
    ground_truth_k: int = 100,
) -> DatasetSubset:
    """Load ``dataset_name`` (TexMex name, ``msmarco_document``, or a BEIR name) through its loader.

    Invariant: the single dataset dispatch shared by ``palette.prepare`` and ``build_dataset_index``;
    ``query_ids`` follow the loader's selection order and ``qrels`` covers exactly those queries.
    """
    if dataset_name in TEXMEX_FILES:
        data = load_texmex_subset(
            dataset_name, subset_size, num_queries, root=root or "data/texmex", ground_truth_k=ground_truth_k, seed=seed
        )
        return DatasetSubset("texmex", data.doc_ids, data.query_ids, data.qrels, None, texmex=data)
    if dataset_name == "msmarco_document":
        kind = "msmarco_document"
        docs, queries, qrels, split = load_msmarco_document_subset(
            subset_size, num_queries, root=root or "data/msmarco_document", seed=seed, qrels_split=qrels_split or "dev"
        )
    else:
        kind = "beir"
        docs, queries, qrels, split = load_beir_subset(
            dataset_name, subset_size, num_queries, seed=seed, qrels_split=qrels_split
        )
    return DatasetSubset(kind, [d.doc_id for d in docs], list(queries), qrels, split, documents=docs, queries=queries)
