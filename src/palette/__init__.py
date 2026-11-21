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
