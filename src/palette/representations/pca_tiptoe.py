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

"""Tiptoe uniform 5-bit PCA representation with [-16, 15] clipping."""

from __future__ import annotations

import math

import numpy as np
import torch

from palette.config import DType
from palette.math import BATCH_SIZE, fit_pca, torch_array, torch_device
from palette.pack import pack_bit_rows, unpack_bit_rows
from palette.representations.base import sample_rows
from palette.representations.pq import (
    _storage_dtype,
    dequantize_projection_int8,
    quantize_projection_int8,
)

CLIP_MIN = -16
CLIP_MAX = 15
N_BITS = 5


def quantize(values: np.ndarray, *, scale: int = 32) -> np.ndarray:
    """Round ``values * scale`` to nearest integer float32 coordinates.

    Invariant: returns a float32 array of shape ``values.shape`` with integer entries.
    """
    if scale < 1:
        raise ValueError("scale must be positive")
    return np.rint(np.asarray(values, dtype=np.float32) * np.float32(scale)).astype(
        np.float32
    )


def pca_project_block(
    values: np.ndarray,
    components: np.ndarray,
    *,
    divisor: float = 1.0,
    clip_min: int = CLIP_MIN,
    clip_max: int = CLIP_MAX,
) -> np.ndarray:
    """Project one float32 row block by ``components``, round, and clip into int8.

    Invariant: returns an ``int8`` matrix of shape ``(len(values), components.shape[1])`` in ``[clip_min, clip_max]``.
    """
    x, basis = (
        np.ascontiguousarray(values, dtype=np.float32),
        np.ascontiguousarray(components, dtype=np.float32),
    )
    if (
        x.ndim != 2
        or basis.ndim != 2
        or x.shape[1] != basis.shape[0]
        or divisor <= 0
        or not -128 <= clip_min <= clip_max <= 127
    ):
        raise ValueError("invalid PCA block projection arguments")
    return np.clip(
        np.rint((x @ basis) / np.float32(divisor)), clip_min, clip_max
    ).astype(np.int8)


def pca_transform(
    values: np.ndarray,
    components: np.ndarray,
    *,
    divisor: float = 1.0,
    clip_min: int = CLIP_MIN,
    clip_max: int = CLIP_MAX,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Project, round, and clip rows into signed int8 PCA coordinates in batches.

    Invariant: returns an ``int8`` matrix of shape ``(len(values), components.shape[1])`` in ``[clip_min, clip_max]``.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    x, basis = (
        np.ascontiguousarray(values, dtype=np.float32),
        np.ascontiguousarray(components, dtype=np.float32),
    )
    if x.ndim != 2 or basis.ndim != 2 or x.shape[1] != basis.shape[0]:
        raise ValueError("values and components must be compatible 2D matrices")
    output = np.empty((len(x), basis.shape[1]), dtype=np.int8)
    for start in range(0, len(x), batch_size):
        output[start : start + batch_size] = pca_project_block(
            x[start : start + batch_size],
            basis,
            divisor=divisor,
            clip_min=clip_min,
            clip_max=clip_max,
        )
    return output


def pack_pca_rows(rows: np.ndarray) -> np.ndarray:
    """Pack signed 5-bit PCA coefficients in ``[-16, 15]`` into LSB-first bytes.

    Invariant: returns ``uint8`` array of shape ``(len(rows), ceil(5 * C / 8))`` with zero spare bits.
    """
    arr = np.asarray(rows)
    if (
        arr.ndim != 2
        or arr.shape[1] < 1
        or not np.issubdtype(arr.dtype, np.integer)
        or np.any(arr < CLIP_MIN)
        or np.any(arr > CLIP_MAX)
    ):
        raise ValueError("PCA rows must be 2D integers in [-16, 15]")
    shifted = (arr.astype(np.int16) - CLIP_MIN).astype(np.uint8)
    return pack_bit_rows(shifted, N_BITS)


def unpack_pca_rows(packed: np.ndarray, n_components: int) -> np.ndarray:
    """Unpack LSB-first 5-bit PCA bytes into signed ``int8`` coefficients in ``[-16, 15]``.

    Invariant: ``unpack_pca_rows(pack_pca_rows(rows), rows.shape[1])`` equals ``rows``.
    """
    arr = np.asarray(packed)
    if (
        n_components < 1
        or arr.ndim != 2
        or arr.dtype != np.uint8
        or arr.shape[1] != math.ceil(N_BITS * n_components / 8)
    ):
        raise ValueError("invalid packed PCA shape or dtype")
    values = unpack_bit_rows(arr, n_components, N_BITS, check_padding=True)
    return (values.astype(np.int16) + CLIP_MIN).astype(np.int8)


class PCATiptoeRepresentation:
    """Tiptoe uniform 5-bit PCA representation implementing ``Representation``.

    Invariant: fits PCA on ``quantize(vectors)``, encodes to 5-bit ``[-16, 15]`` packed rows, and scores in fp32.
    """

    def __init__(
        self,
        n_components: int,
        *,
        dtype: DType = "fp32",
        normalize: bool = True,
        quant_scale: int = 32,
        divisor: float | None = None,
        clip_min: int = CLIP_MIN,
        clip_max: int = CLIP_MAX,
        train_size: int | None = 1_000_000,
        batch_size: int = BATCH_SIZE,
        seed: int = 0,
    ) -> None:
        _storage_dtype(dtype)
        resolved_div = (
            float(divisor) if divisor is not None else (1.0 if normalize else 10.0)
        )
        if (
            n_components < 1
            or quant_scale < 1
            or resolved_div <= 0
            or not -16 <= clip_min <= clip_max <= 15
        ):
            raise ValueError("invalid PCATiptoeRepresentation parameters")
        self.n_components, self.dtype, self.normalize, self.quant_scale = (
            int(n_components),
            dtype,
            bool(normalize),
            int(quant_scale),
        )
        self.divisor, self.clip_min, self.clip_max = (
            resolved_div,
            int(clip_min),
            int(clip_max),
        )
        self.train_size, self.batch_size, self.seed = (
            train_size,
            int(batch_size),
            int(seed),
        )
        self.components: np.ndarray | None = None
        self.raw_dim: int | None = None
        self._cached_unpacked: tuple[np.ndarray, torch.device, torch.Tensor] | None = (
            None
        )

    @classmethod
    def from_byte_budget(
        cls, byte_budget: int, *, max_dim: int | None = None, **kwargs
    ) -> PCATiptoeRepresentation:
        """Construct a 5-bit PCA representation sized to ``byte_budget`` bytes per row.

        Invariant: ``bytes_per_row <= byte_budget`` and ``n_components == min(max_dim, 8 * byte_budget // 5)``.
        """
        if byte_budget < 1:
            raise ValueError("byte_budget must be >= 1")
        n_comp = (8 * byte_budget) // N_BITS
        return cls(min(n_comp, max_dim) if max_dim is not None else n_comp, **kwargs)

    def fit(
        self, vectors: np.ndarray, *, components: np.ndarray | None = None
    ) -> PCATiptoeRepresentation:
        """Fit PCA basis on quantized training sample of ``vectors`` (or slice precomputed ``components``).

        Invariant: populates ``self.components`` of shape ``(D, n_components)`` quantized according to ``self.dtype``.
        """
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or not len(matrix):
            raise ValueError("vectors must be a non-empty 2D matrix")
        self.raw_dim = int(matrix.shape[1])
        self._cached_unpacked = None
        n_train = (
            len(matrix)
            if self.train_size is None
            else min(len(matrix), self.train_size)
        )
        c_eff = min(self.n_components, self.raw_dim, max(1, n_train - 1))
        if components is not None:
            basis = np.ascontiguousarray(components, dtype=np.float32)
            if (
                basis.ndim != 2
                or basis.shape[0] != self.raw_dim
                or basis.shape[1] < c_eff
            ):
                raise ValueError("components must have shape (D, >= n_components)")
            raw_basis = np.ascontiguousarray(basis[:, :c_eff], dtype=np.float32)
        else:
            matrix = sample_rows(matrix, self.train_size, self.seed)
            quantized = quantize(matrix, scale=self.quant_scale)
            raw_basis = (
                np.eye(quantized.shape[1], c_eff, dtype=np.float32)
                if len(quantized) < 2
                else fit_pca(quantized, c_eff, batch_size=self.batch_size)
            )
        out_dtype = _storage_dtype(self.dtype)
        if out_dtype == np.dtype(np.int8):
            q_proj, p_scales = quantize_projection_int8(raw_basis.T)
            self.components = np.ascontiguousarray(
                dequantize_projection_int8(q_proj, p_scales).T, dtype=np.float32
            )
        else:
            self.components = np.ascontiguousarray(raw_basis, dtype=out_dtype)
        self.n_components = int(self.components.shape[1])
        return self

    def encode_unpacked(self, vectors: np.ndarray) -> np.ndarray:
        """Encode ``vectors`` into unpacked ``int8`` coordinates in ``[clip_min, clip_max]``.

        Invariant: returns ``int8`` array of shape ``(len(vectors), self.n_components)``.
        """
        if self.components is None:
            raise ValueError("PCATiptoeRepresentation must be fitted before encode()")
        return pca_transform(
            quantize(vectors, scale=self.quant_scale),
            self.components,
            divisor=self.divisor,
            clip_min=self.clip_min,
            clip_max=self.clip_max,
            batch_size=self.batch_size,
        )

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Encode ``vectors`` into packed 5-bit ``uint8`` rows of width ``bytes_per_row``.

        Invariant: returns ``uint8`` array of shape ``(len(vectors), int(self.bytes_per_row))``.
        """
        return pack_pca_rows(self.encode_unpacked(vectors))

    def query(self, queries: np.ndarray) -> np.ndarray:
        """Project float32 ``queries`` onto the PCA basis without clipping.

        Invariant: returns float32 array ``queries @ self.components.astype(float32)``.
        """
        if self.components is None:
            raise ValueError("PCATiptoeRepresentation must be fitted before query()")
        return np.ascontiguousarray(
            np.ascontiguousarray(queries, dtype=np.float32)
            @ np.ascontiguousarray(self.components, dtype=np.float32),
            dtype=np.float32,
        )

    def score(self, query_state: np.ndarray, encoded_rows: np.ndarray) -> np.ndarray:
        """Score packed ``uint8`` or unpacked ``int8`` PCA rows in float32.

        Invariant: returns float32 scores of shape ``(Q, len(encoded_rows))`` (or ``(N,)`` for 1D query).
        """
        device = torch_device()
        if (
            self._cached_unpacked is not None
            and self._cached_unpacked[0] is encoded_rows
            and self._cached_unpacked[1] == device
        ):
            rows_t = self._cached_unpacked[2]
        else:
            rows = np.asarray(encoded_rows)
            if rows.dtype == np.uint8 and rows.shape[1] == int(self.bytes_per_row):
                rows = unpack_pca_rows(rows, self.n_components)
            rows_t = torch.from_numpy(torch_array(rows, dtype=np.float32)).to(device)
            self._cached_unpacked = (encoded_rows, device, rows_t)
        q = torch_array(query_state, dtype=np.float32)
        single = q.ndim == 1
        q = q[None, :] if single else q
        with torch.inference_mode():
            q_t = torch.from_numpy(q).to(device)
            scores = (q_t @ rows_t.T).cpu().numpy()
        return scores[0] if single else scores

    @property
    def bytes_per_row(self) -> int:
        """Return packed byte count ``ceil(5 * n_components / 8)`` per row.

        Invariant: positive integer matching ``encode(vectors).shape[1]``.
        """
        return math.ceil(N_BITS * self.n_components / 8)

    @property
    def client_state_bytes(self) -> int:
        """Return auxiliary client state bytes for the PCA basis in ``self.dtype``.

        Invariant: ``4 * D * C`` for fp32, ``2 * D * C`` for fp16, and ``(D + 4) * C`` for int8.
        """
        if self.components is None or self.raw_dim is None:
            raise ValueError(
                "PCATiptoeRepresentation must be fitted before client_state_bytes"
            )
        out_dtype = _storage_dtype(self.dtype)
        if out_dtype == np.dtype(np.int8):
            return int((self.raw_dim + 4) * self.n_components)
        return int(out_dtype.itemsize * self.raw_dim * self.n_components)
