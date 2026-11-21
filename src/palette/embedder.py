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

"""SentenceTransformer wrapper for document and query text encoding."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 1024
_EMBEDDER_CACHE: dict[tuple[str, str | None], SentenceTransformer] = {}


@dataclass(frozen=True, slots=True)
class Document:
    """A corpus document with identifier, body text, and optional title."""

    doc_id: str
    text: str
    title: str | None = None


def get_embedder(name: str, revision: str | None = None) -> SentenceTransformer:
    """Return a cached ``SentenceTransformer`` model instance for ``(name, revision)``.

    Invariant: loads each (model name, revision) at most once per process until ``clear_embedder_cache``;
    ``revision=None`` loads the hub default.
    """
    key = (name, revision)
    if key not in _EMBEDDER_CACHE:
        logger.info("Loading SentenceTransformer model: %s (revision %s)", name, revision or "default")
        _EMBEDDER_CACHE[key] = (
            SentenceTransformer(name) if revision is None else SentenceTransformer(name, revision=revision)
        )
    return _EMBEDDER_CACHE[key]


def clear_embedder_cache() -> None:
    """Remove all cached ``SentenceTransformer`` instances."""
    _EMBEDDER_CACHE.clear()


def encoder_info(name: str, revision: str | None = None) -> dict[str, Any]:
    """Describe the loaded encoder for provenance.

    Invariant: returns ``{"encoder_revision": resolved commit hash or None, "encoder_max_seq_length": int or None}``.
    """
    model = get_embedder(name, revision)
    first = model._first_module() if hasattr(model, "_first_module") else None
    config = getattr(getattr(first, "auto_model", None), "config", None)
    max_len = getattr(model, "max_seq_length", None)
    return {
        "encoder_revision": getattr(config, "_commit_hash", None) or revision,
        "encoder_max_seq_length": None if max_len is None else int(max_len),
    }


def doc_text(doc: Document | str) -> str:
    """Format a ``Document`` (prepending title when present) or plain string for encoding.

    Invariant: returns ``"{title}. {text}"`` when ``doc.title`` is non-empty, else ``doc.text``.
    """
    if isinstance(doc, str):
        return doc
    return f"{doc.title}. {doc.text}" if doc.title else doc.text


def embed_documents(
    documents: Sequence[Document | str],
    model_name: str,
    *,
    normalize: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = False,
    revision: str | None = None,
) -> np.ndarray:
    """Encode ``documents`` into a contiguous ``(N, D)`` float32 matrix.

    Invariant: output has shape ``(len(documents), D)`` and dtype ``float32``;
    rows have unit L2 norm when ``normalize=True``.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    model = get_embedder(model_name, revision)
    texts = [doc_text(doc) for doc in documents]
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return np.ascontiguousarray(embeddings, dtype=np.float32)


def embed_queries(
    queries: Sequence[str],
    model_name: str,
    *,
    normalize: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    revision: str | None = None,
) -> np.ndarray:
    """Encode ``queries`` into a contiguous ``(Q, D)`` float32 matrix.

    Invariant: output has shape ``(len(queries), D)`` and dtype ``float32``.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    model = get_embedder(model_name, revision)
    embeddings = model.encode(
        list(queries),
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return np.ascontiguousarray(embeddings, dtype=np.float32)


def embed_query(
    query: str,
    model_name: str,
    *,
    normalize: bool = False,
) -> np.ndarray:
    """Encode one query string into a 1D ``(D,)`` float32 vector."""
    return embed_queries([query], model_name, normalize=normalize, batch_size=1)[0]
