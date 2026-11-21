"""Palette: product quantization and colored cell routing for private retrieval."""

from __future__ import annotations

from palette.config import VALID_DTYPES, Coloring, DType, IndexConfig, Metric
from palette.evaluation import evaluate, evaluate_index
from palette.indexer import build_dataset_index, build_index, build_index_from_inputs
from palette.prepare import PrepareSpec, load_inputs, prepare_inputs
from palette.search import (
    SearchResult,
    resolve_query_vector,
    route_scores,
    run_search,
    search,
    search_one,
)
from palette.storage import (
    Index,
    Int8Tables,
    load,
    load_doc_ids,
    save,
    sha256_file,
    validate,
)

__all__ = [
    "VALID_DTYPES",
    "Coloring",
    "DType",
    "Index",
    "IndexConfig",
    "Int8Tables",
    "Metric",
    "PrepareSpec",
    "SearchResult",
    "build_dataset_index",
    "build_index",
    "build_index_from_inputs",
    "evaluate",
    "evaluate_index",
    "load",
    "load_doc_ids",
    "load_inputs",
    "prepare_inputs",
    "resolve_query_vector",
    "route_scores",
    "run_search",
    "save",
    "search",
    "search_one",
    "sha256_file",
    "validate",
]
