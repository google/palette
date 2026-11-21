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

"""Batched retrieval, reach, communication-byte, and server-work evaluation for Palette indexes."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from palette.embedder import DEFAULT_BATCH_SIZE
from palette.metrics.bytes import compute_index_costs, flatten_pir_costs
from palette.metrics.reach import GoldCells
from palette.metrics.retrieval import (
    DEFAULT_METRICS,
    compute_retrieval_metrics,
    judged_qrels,
    measures_for,
)
from palette.search import SearchResult, search
from palette.storage import (
    Index,
    ensure_empty_output_dir,
    load,
    load_doc_ids,
    load_query_batch,
    sha256_file,
    staged_dir,
    write_json,
)


def evaluate_index(
    index: Index,
    queries: np.ndarray,
    qrels: Mapping[str, Mapping[str, int]],
    *,
    query_ids: Sequence[str] | None = None,
    doc_ids: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    top_k: int | None = 100,
    n_probe: int | None = None,
    relevance_threshold: int = 1,
) -> dict[str, Any]:
    """Evaluate retrieval metrics, cell reach, PIR bytes, and server work on ``index``.

    Invariant: ``metrics`` aggregates over all evaluated queries (empty rankings score 0.0),
    reach averages over queries with at least one relevant document, and costs reflect
    the exact realized index geometry.
    """
    names = list(DEFAULT_METRICS if metrics is None else metrics)
    measures_for(names, relevance_threshold)
    cutoffs = [int(name.split("@")[1]) for name in names if "@" in name]
    if top_k is not None and (top_k < 1 or (cutoffs and top_k < max(cutoffs))):
        raise ValueError("top_k must be positive and cover every requested metric cutoff")

    q_arr = np.ascontiguousarray(queries, dtype=np.float32)
    if q_arr.ndim != 2 or not len(q_arr):
        raise ValueError("queries must be a non-empty 2D float32 matrix")
    qids = list(query_ids) if query_ids is not None else [f"q{i}" for i in range(len(q_arr))]
    if len(qids) != len(q_arr) or len(set(qids)) != len(qids):
        raise ValueError("query_ids must be unique and match len(queries)")
    dids = list(doc_ids) if doc_ids is not None else [str(i) for i in range(index.n_docs)]
    if len(dids) != index.n_docs:
        raise ValueError("doc_ids length must equal index.n_docs")

    judged = judged_qrels(qrels, qids)
    costs = compute_index_costs(index, n_probe=n_probe)
    gold = GoldCells(index, judged, relevance_threshold, doc_ids=dids)
    reach_key = f"reach_colored@{costs['n_queries']}" if index.colors is not None else f"reach@{costs['n_queries']}"

    raw_results = search(index, q_arr, top_k=top_k, n_probe=n_probe)
    assert isinstance(raw_results, list)
    runs: dict[str, list[dict[str, Any]]] = {}
    served: dict[str, list[int]] = {}
    for qid, res in zip(qids, raw_results, strict=True):
        assert isinstance(res, SearchResult)
        runs[qid] = res.to_run(dids)
        served[qid] = res.cells.tolist()

    aggregate, per_query_metrics = compute_retrieval_metrics(
        judged, runs, names, relevance_threshold=relevance_threshold
    )
    reach_sum, reach_count, empty_runs = 0.0, 0, 0
    per_query_rows: list[dict[str, Any]] = []
    for qid in qids:
        r_val = gold.for_query(qid, served[qid])
        if r_val is not None:
            reach_sum += r_val
            reach_count += 1
        empty_runs += int(not runs[qid])
        per_query_rows.append(
            {
                "query_id": qid,
                **per_query_metrics[qid],
                reach_key: r_val,
                "n_relevant": len(gold.positives[qid]),
                "n_retrieved": len(runs[qid]),
                "selected_cells": served[qid],
            }
        )

    metrics_out = dict(aggregate)
    metrics_out[reach_key] = reach_sum / reach_count if reach_count else None
    return {
        "metrics": metrics_out,
        "counts": {
            "evaluated_queries": len(qids),
            "reach_queries": reach_count,
            "queries_without_relevant_judgments": len(qids) - reach_count,
            "empty_rankings": empty_runs,
        },
        "server_work": costs["server_work"],
        "logical_costs": {k: v for k, v in costs.items() if k not in ("reinspire", "server_work")},
        "reinspire_costs": costs["reinspire"],
        "costs": costs,
        "per_query": per_query_rows,
        "runs": runs,
    }


def evaluate(
    index_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    metrics: Sequence[str] | None = None,
    top_k: int | None = 100,
    n_probe: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    relevance_threshold: int = 1,
    save_run: bool = False,
) -> dict[str, Any]:
    """Evaluate stored queries of a Palette index directory and optionally write ``output_dir``.

    Invariant: loads ``index_dir``, embeds text queries (or loads ``query_vectors.npy``),
    computes retrieval/reach/PIR metrics, and atomically writes ``summary.json``,
    ``manifest.json``, ``per_query.jsonl``, and ``summary.csv`` when ``output_dir`` is given.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    path = Path(index_dir)
    out = None if output_dir is None else ensure_empty_output_dir(output_dir, "evaluation output")
    index = load(path)
    doc_ids = load_doc_ids(path, index.n_docs)
    qrels = json.loads((path / "qrels.json").read_text(encoding="utf-8"))
    query_ids, query_vectors = load_query_batch(
        path, index.config.encoder, normalize=index.config.normalize, batch_size=batch_size
    )

    report = evaluate_index(
        index,
        query_vectors,
        qrels,
        query_ids=query_ids,
        doc_ids=doc_ids,
        metrics=metrics,
        top_k=top_k,
        n_probe=n_probe,
        relevance_threshold=relevance_threshold,
    )
    summary = {
        "metrics": report["metrics"],
        "counts": report["counts"],
        "server_work": report["server_work"],
        "logical_costs": report["logical_costs"],
        "reinspire_costs": report["reinspire_costs"],
    }
    if out is None:
        return summary

    with staged_dir(out) as staging:
        with (staging / "per_query.jsonl").open("w", encoding="utf-8") as pq_file:
            for row in report["per_query"]:
                pq_file.write(json.dumps(row, allow_nan=False) + "\n")
        if save_run:
            with (staging / "run.jsonl").open("w", encoding="utf-8") as run_file:
                for qid in query_ids:
                    run_file.write(
                        json.dumps({"query_id": qid, "retrieved_docs": report["runs"][qid]}, allow_nan=False) + "\n"
                    )
        manifest = {
            "index_dir": str(path.resolve()),
            "config": asdict(index.config),
            "query_ids": query_ids,
            "metrics": list(DEFAULT_METRICS if metrics is None else metrics),
            "ranking_depth": top_k,
            "relevance_threshold": relevance_threshold,
            "requested_n_probe": n_probe,
            "actual_n_probe": report["costs"]["n_queries"],
            "manifest_sha256": sha256_file(path / "manifest.json"),
        }
        write_json(staging / "summary.json", summary)
        write_json(staging / "manifest.json", manifest)

        flat = {**summary["metrics"], **summary["counts"], **flatten_pir_costs(report["costs"])}
        with (staging / "summary.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(flat.keys()))
            writer.writeheader()
            writer.writerow(flat)
    return summary
