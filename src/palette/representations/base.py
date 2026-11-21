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

"""Vector representation protocol for Palette quantization and baselines."""

from __future__ import annotations

from typing import Any, Protocol, Self, runtime_checkable

import numpy as np


@runtime_checkable
class Representation(Protocol):
    """Uniform fit/encode/query/score contract across vector representations.

    Invariant: ``encode(vectors)`` produces rows of ``bytes_per_row`` bytes each,
    and ``score(query(queries), encode(vectors))`` returns float32 scores of shape
    ``(len(queries), len(vectors))``.
    """

    def fit(self, vectors: np.ndarray) -> Self:
        """Fit representation parameters on float32 document ``vectors`` of shape ``(N, D)``."""
        ...

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Encode float32 document ``vectors`` of shape ``(N, D)`` into compact rows."""
        ...

    def query(self, queries: np.ndarray) -> Any:
        """Prepare query state from float32 ``queries`` of shape ``(Q, D)``."""
        ...

    def score(self, query_state: Any, encoded_rows: np.ndarray) -> np.ndarray:
        """Score ``encoded_rows`` against ``query_state``, returning ``(Q, N)`` float32 scores."""
        ...

    @property
    def bytes_per_row(self) -> int:
        """Packed byte width of a single encoded document row."""
        ...

    @property
    def client_state_bytes(self) -> int:
        """Auxiliary client state in bytes (codebooks, projection, or PCA basis)."""
        ...


def sample_rows(matrix: np.ndarray, train_size: int | None, seed: int) -> np.ndarray:
    """Subsample at most ``train_size`` rows from ``matrix`` without replacement.

    Invariant: returns ``matrix`` unchanged when ``train_size is None or len(matrix) <= train_size``,
    else a contiguous ``(train_size, D)`` subarray sampled with ``default_rng(seed)``.
    """
    if train_size is None or len(matrix) <= train_size:
        return matrix
    rows = np.random.default_rng(seed).choice(
        len(matrix), size=train_size, replace=False
    )
    return np.ascontiguousarray(matrix[rows])
