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

"""Shared input preparation, dense baseline, and output serialization helpers for Palette experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from palette.cli import opt_int
from palette.config import Coloring, IndexConfig, Metric
from palette.math import BATCH_SIZE, QUERY_BATCH_SIZE, topk, torch_array
from palette.metrics.retrieval import (
    DEFAULT_METRICS,
    compute_retrieval_metrics,
    judged_qrels,
    positions_to_run,
    validate_eval_inputs,
)
from palette.metrics.server_work import positive_int
from palette.prepare import PrefixRangeDocIds, resolve_doc_positions
from palette.storage import write_json


def data_root() -> Path:
    """Return ``$DATA_ROOT`` (default ``data``, relative to the working directory).

    Invariant: holds the large, untracked experiment inputs, StageCaches, fits, and raw timing runs, one directory
    per corpus (``msmarco_document_tasb/inputs``, ``msmarco_tasb/cache``, ``sift1m_k100/{inputs,cache}``, ...).
    """
    return Path(os.environ.get("DATA_ROOT") or "data")


DATA_ROOT = data_root()


@dataclass(frozen=True)
class Dataset:
    """Corpus preset: inputs, StageCache dirs (the first is written), index settings, and the sweep grid.

    Invariant: ``opq_dim``, ``metric`` and ``train_size`` match the corpus's 1-hop ``experiments.payload`` sweep, so
    cached layouts and K-means fits are shared where keys match. K-means fits all ``N`` rows unless
    ``kmeans_train_size`` is set (``--kmeans-train-size``). ``h2`` is the default Hop-2 cell width rule; a non-empty
    ``kappas`` replaces it with one ``K_2 = round(κ K_1)`` build per ``κ``.
    """

    name: str
    inputs: Path
    caches: tuple[Path, ...]
    metric: str
    opq_dim: int
    budgets_mib: tuple[float, ...]
    b2_values: tuple[int, ...]
    h2: int
    kappas: tuple[float, ...] = ()
    b1: int = 16
    bc: int = 32
    train_size: int | None = 1_000_000
    kmeans_train_size: int | None = None
    max_queries: int | None = None
    top_k: int = 100
    headline: str = "RR@100"

    def __post_init__(self) -> None:
        for name in ("opq_dim", "h2", "b1", "bc", "top_k"):
            positive_int(name, getattr(self, name))
        for name in ("train_size", "kmeans_train_size", "max_queries"):
            if getattr(self, name) is not None:
                positive_int(name, getattr(self, name))


def _sift(
    name: str, budgets: tuple[float, ...], train: int, h2: int, *, kmeans_train_size: int | None = None
) -> Dataset:
    root = DATA_ROOT / name
    return Dataset(
        name, root / "inputs", (root / "cache",), "l2", 128, budgets, (32, 64, 128), h2,
        train_size=train, kmeans_train_size=kmeans_train_size, max_queries=None, headline="R@10",
    )  # fmt: skip


DATASETS: dict[str, Dataset] = {
    "msmarco_tasb": Dataset(
        "msmarco_tasb",
        DATA_ROOT / "msmarco_document_tasb" / "inputs",
        (DATA_ROOT / "msmarco_tasb" / "cache", DATA_ROOT / "phase1_msmarco_tasb" / "cache"),
        "ip", 384, (1.0, 2.0, 4.0, 8.0), (48, 96, 192), 32,
    ),
    "sift1m_k100": _sift("sift1m_k100", (0.25, 0.5, 1.0, 2.0, 4.0), 1_000_000, 32),
    "sift10m_k100": _sift("sift10m_k100", (1.0, 2.0, 4.0, 8.0, 16.0), 10_000_000, 64),
    "sift100m_k100": _sift(
        "sift100m_k100", (4.0, 8.0, 16.0, 32.0), 10_000_000, 128, kmeans_train_size=10_000_000
    ),
}


def add_common_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register shared CLI flags across ``representation``, ``routing``, and ``payload`` experiments.

    Invariant: registers ``--inputs``, ``--output``, ``--cache-dir``, ``--metric``, ``--opq-dim``,
    ``--dtype``, ``--top-k``, ``--train-size``, ``--batch-size``, and ``--query-batch-size``.
    """
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--metric", choices=("ip", "l2"), default="ip")
    parser.add_argument("--opq-dim", type=opt_int, default=None)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "int8"), default="fp32")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--train-size", type=opt_int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--query-batch-size", type=int, default=QUERY_BATCH_SIZE)


def maybe_run_plot_only(
    argv: Sequence[str] | None, outputs: Mapping[str, str], render: Callable[..., Any]
) -> bool:
    """Handle ``--plot-only PATH``: call ``render(PATH, *out_paths)`` and return ``True`` (``False`` if absent).

    Invariant: ``outputs`` maps each ``--<flag>`` output override to its default filename, placed in PATH when it is
    a directory, else next to it; prints ``Wrote <out> [and <out>...]``.
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--plot-only" not in raw:
        return False
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--plot-only", type=Path, required=True)
    for flag in outputs:
        parser.add_argument(flag, type=Path, default=None)
    args = vars(parser.parse_args(raw))
    src = args["plot_only"]
    base = src if src.is_dir() else src.parent
    outs = [args[flag[2:].replace("-", "_")] or base / name for flag, name in outputs.items()]
    render(src, *outs)
    print(f"Wrote {' and '.join(map(str, outs))}")
    return True


def corpus_array(vectors: np.ndarray) -> np.ndarray:
    """Return ``vectors`` zero-copy when already a 2D C-contiguous float32 ndarray, else ``torch_array``.

    Invariant: returned array is a 2D C-contiguous ``float32`` ``np.ndarray``; read-only ``mmap`` inputs stay
    backed by the OS page cache instead of duplicating the corpus into anonymous RAM.
    """
    if (
        isinstance(vectors, np.ndarray)
        and vectors.dtype == np.float32
        and vectors.flags.c_contiguous
        and vectors.ndim == 2
    ):
        return vectors
    return torch_array(vectors, dtype=np.float32)


def coerce_id_list(ids: Sequence[str] | None) -> Sequence[str] | None:
    """Coerce an optional ID sequence to ``Sequence[str]``, keeping ``PrefixRangeDocIds`` and ``list[str]`` zero-copy."""
    if ids is None or isinstance(ids, PrefixRangeDocIds):
        return ids
    if isinstance(ids, list) and all(type(item) is str for item in ids):
        return ids
    return [str(item) for item in ids]


def prepare_eval_arrays(
    vectors: np.ndarray,
    queries: np.ndarray,
    doc_ids: Sequence[str] | None = None,
    query_ids: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, Sequence[str], Sequence[str]]:
    """Validate shapes/IDs, keeping 2D C-contiguous float32 ``vectors`` zero-copy and coercing ``queries`` to writable float32.

    Invariant: ``len(docs) == len(x)`` and ``len(qids) == len(q)`` with unique IDs, and ``x.shape[1] == q.shape[1]``.
    """
    val_docs = coerce_id_list(doc_ids)
    val_qids = coerce_id_list(query_ids)
    validate_eval_inputs(vectors, queries, val_docs, val_qids)
    x = corpus_array(vectors)
    q = torch_array(queries, dtype=np.float32)
    docs: Sequence[str] = [str(i) for i in range(len(x))] if val_docs is None else val_docs
    qids: Sequence[str] = [str(i) for i in range(len(q))] if val_qids is None else val_qids
    return x, q, docs, qids


def relevant_positions_from_qrels(
    qrels: Mapping[str, Mapping[str, int]],
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
) -> list[list[int]]:
    """Map positive ``qrels`` document IDs to 0-based corpus positions for each query in ``query_ids``.

    Invariant: returns one list of integer corpus positions per query in ``query_ids``.
    """
    wanted = {
        d if type(d) is str else str(d)
        for qid in query_ids
        for d, grade in qrels.get(qid if type(qid) is str else str(qid), {}).items()
        if grade > 0
    }
    pos_by_doc = resolve_doc_positions(wanted, doc_ids)
    return [
        [
            pos_by_doc[ds]
            for d, grade in qrels.get(qid if type(qid) is str else str(qid), {}).items()
            if grade > 0 and (ds := d if type(d) is str else str(d)) in pos_by_doc
        ]
        for qid in query_ids
    ]


def dense_baseline(
    q: np.ndarray,
    x: np.ndarray,
    qrels: Mapping[str, Mapping[str, int]],
    docs: Sequence[str],
    qids: Sequence[str],
    *,
    top_k: int = 100,
    metric: Metric = "ip",
    query_batch_size: int = QUERY_BATCH_SIZE,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute exact dense top-``k`` baseline retrieval metrics and top positions in query batches.

    Invariant: returns ``(dense_metrics_dict, dense_top_positions)`` averaged over ``qids`` only,
    without materializing a full ``(Q, N)`` matrix.
    """
    dense_scores, dense_top = topk(
        q, x, top_k, metric=metric, batch_size=query_batch_size
    )
    dense_runs = {
        qid: positions_to_run(dense_top[qi], dense_scores[qi], docs)
        for qi, qid in enumerate(qids)
    }
    dense_agg, _ = compute_retrieval_metrics(
        judged_qrels(qrels, qids), dense_runs, DEFAULT_METRICS
    )
    return dense_agg, dense_top


def cached_dense_baseline(
    cache: Any, q: np.ndarray, x: np.ndarray, qrels: Mapping[str, Mapping[str, int]], docs: Sequence[str],
    qids: Sequence[str], *, fingerprints: tuple[str, str, str], top_k: int, metric: Metric, query_batch_size: int,
    with_top: bool = False,
) -> tuple[dict[str, float], np.ndarray | None]:
    """Return the StageCache'd ``dense_baseline`` metrics (and, with ``with_top``, its cached top-k positions).

    Invariant: keys ``("dense_baseline", x_fp, q_fp, eval_fp, top_k, metric)`` / ``("dense_top", x_fp, q_fp, top_k,
    metric)`` with ``fingerprints = (x_fp, q_fp, eval_fp)``; the exhaustive search runs at most once on a miss.
    """  # fmt: skip
    x_fp, q_fp, eval_fp = fingerprints
    pair: list[Any] = []

    def _dense() -> list[Any]:
        if not pair:
            pair.extend(dense_baseline(q, x, qrels, docs, qids, top_k=top_k, metric=metric,
                                       query_batch_size=query_batch_size))  # fmt: skip
        return pair

    agg = cache.point(("dense_baseline", x_fp, q_fp, eval_fp, top_k, metric), lambda: _dense()[0])
    top = cache.array(("dense_top", x_fp, q_fp, top_k, metric), lambda: _dense()[1]) if with_top else None
    return agg, top


def index_config(*, n_probe: int, coloring: Coloring, **fields: Any) -> IndexConfig:
    """Build an ``IndexConfig`` that colors cells into ``n_probe`` classes when coloring is enabled.

    Invariant: ``num_colors == n_probe`` when ``coloring != 'off'``, else ``None``.
    """
    return IndexConfig(
        n_probe=n_probe,
        coloring=coloring,
        num_colors=n_probe if coloring != "off" else None,
        **fields,
    )


def budget_row(
    budget_mib: float,
    budget_bytes: int,
    fields: Mapping[str, Any],
    *,
    reason: str | None = None,
) -> dict[str, Any]:
    """Prefix a budget-sweep row with its budget and feasibility status.

    Invariant: ``status`` is ``'complete'`` when ``reason is None`` and ``'infeasible'`` otherwise,
    followed by ``fields`` in order.
    """
    return {
        "status": "complete" if reason is None else "infeasible",
        "feasible": reason is None,
        "reason": reason,
        "budget_mib": float(budget_mib),
        "budget_bytes": int(budget_bytes),
        **fields,
    }


def pareto_frontier(
    rows: Sequence[Mapping[str, Any]],
    *,
    x_key: str = "ciphertext_count",
    y_key: str = "RR@100",
) -> list[dict[str, Any]]:
    """Extract the non-dominated Pareto frontier minimizing ``x_key`` and maximizing ``y_key``.

    Invariant: returned rows have strictly increasing ``x_key`` and strictly increasing ``y_key``.
    """
    ordered = sorted(
        (
            dict(r)
            for r in rows
            if r.get("status", "complete") == "complete"
            and r.get(x_key) is not None
            and r.get(y_key) is not None
        ),
        key=lambda r: (float(r[x_key]), -float(r[y_key])),
    )
    frontier: list[dict[str, Any]] = []
    best_y = -math.inf
    for row in ordered:
        y = float(row[y_key])
        if y > best_y:
            if frontier and float(frontier[-1][x_key]) == float(row[x_key]):
                frontier[-1] = row
            else:
                frontier.append(row)
            best_y = y
    return frontier


def write_table(
    path: str | Path, rows: Sequence[Mapping[str, Any]], delimiter: str = ","
) -> None:
    """Write ``rows`` as a delimited table with header from ``rows[0]``.

    Invariant: creates parent directories and writes an empty file when ``rows`` is empty.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="utf-8")
        return
    with target.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def read_table(path: str | Path) -> list[dict[str, Any]]:
    """Read a comma-delimited table written by ``write_table`` as one string-valued dict per row."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_experiment_output(
    output_dir: str | Path | None,
    stem: str,
    summary: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write ``{stem}.json`` and (when ``rows`` is non-empty) ``{stem}.csv`` under ``output_dir``.

    Invariant: no-op when ``output_dir is None``.
    """
    if output_dir is None:
        return
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{stem}.json", summary)
    if rows:
        write_table(out / f"{stem}.csv", rows)


def merge_experiment_outputs(
    out_dir: Path, stem: str, part_dirs: Sequence[Path], part_stem: str, **fields: Any
) -> list[dict[str, Any]]:
    """Concatenate the ``rows`` of each ``<part_dir>/<part_stem>.json`` into ``out_dir/<stem>.{json,csv}``.

    Invariant: the merged summary is the first part's with ``fields`` set and ``rows`` replaced; returns the rows.
    """
    summary: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    for part in part_dirs:
        data = json.loads((part / f"{part_stem}.json").read_text(encoding="utf-8"))
        summary = dict(data) if summary is None else summary
        rows.extend(data.get("rows", []))
    assert summary is not None
    summary.update(fields, rows=rows)
    write_experiment_output(out_dir, stem, summary, rows)
    print(f"wrote {len(rows)} rows to {out_dir / f'{stem}.csv'}")
    return rows


__all__ = [
    "DATASETS",
    "DATA_ROOT",
    "Dataset",
    "add_common_cli_args",
    "budget_row",
    "cached_dense_baseline",
    "coerce_id_list",
    "corpus_array",
    "data_root",
    "dense_baseline",
    "index_config",
    "maybe_run_plot_only",
    "merge_experiment_outputs",
    "opt_int",
    "pareto_frontier",
    "prepare_eval_arrays",
    "relevant_positions_from_qrels",
    "write_experiment_output",
    "write_json",
    "write_table",
]
