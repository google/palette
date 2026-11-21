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

"""Product quantization and parametric OPQ with fp32/fp16/int8 storage and fp32 ADC."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

from palette.config import DType, Metric
from palette.math import (
    BATCH_SIZE,
    QUERY_BATCH_SIZE,
    fit_pca,
    kmeans_fit,
    torch_array,
    torch_device,
)
from palette.pack import pack_bit_rows, unpack_bit_rows
from palette.representations.base import sample_rows


def _storage_dtype(dtype: DType | np.dtype | type) -> np.dtype:
    if isinstance(dtype, str):
        if dtype in ("fp32", "float32"):
            return np.dtype(np.float32)
        if dtype in ("fp16", "float16"):
            return np.dtype(np.float16)
        if dtype == "int8":
            return np.dtype(np.int8)
        raise ValueError(
            f"unsupported dtype {dtype!r}; expected 'fp32', 'fp16', or 'int8'"
        )
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float16), np.dtype(np.int8)):
        raise ValueError("dtype must be float32, float16, or int8")
    return resolved


def quantize_codebooks_int8(
    codebooks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize ``(M, K, d_sub)`` float32 codebooks to symmetric centered ``int8`` per subspace.

    Invariant: returns contiguous ``(q_codebooks: int8, means: float32, scales: float32)``.
    """
    books = _validate_codebooks(codebooks)
    means = np.ascontiguousarray(
        np.mean(books, axis=1, dtype=np.float64).astype(np.float32),
        dtype=np.float32,
    )
    centered = books - means[:, None, :]
    scales = np.ascontiguousarray(
        (np.max(np.abs(centered), axis=(1, 2)) / np.float32(127.0)).astype(np.float32),
        dtype=np.float32,
    )
    safe_scales = np.where(scales > 0, scales, np.float32(1.0))
    q_books = np.ascontiguousarray(
        np.clip(np.rint(centered / safe_scales[:, None, None]), -127, 127).astype(
            np.int8
        ),
        dtype=np.int8,
    )
    return q_books, means, scales


def dequantize_codebooks_int8(
    q_codebooks: np.ndarray, means: np.ndarray, scales: np.ndarray
) -> np.ndarray:
    """Dequantize ``int8`` codebooks with per-subspace ``means`` and ``scales`` to ``float32``.

    Invariant: returns contiguous ``float32`` ``(M, K, d_sub)``.
    """
    q_books = np.ascontiguousarray(q_codebooks)
    m_arr = np.ascontiguousarray(means, dtype=np.float32)
    s_arr = np.ascontiguousarray(scales, dtype=np.float32)
    if (
        q_books.ndim != 3
        or not all(q_books.shape)
        or q_books.dtype != np.int8
        or m_arr.shape != (q_books.shape[0], q_books.shape[2])
        or s_arr.shape != (q_books.shape[0],)
        or not np.isfinite(m_arr).all()
        or not np.isfinite(s_arr).all()
    ):
        raise ValueError(
            "invalid int8 codebooks, means, or scales shape/dtype/finiteness"
        )
    return np.ascontiguousarray(
        m_arr[:, None, :] + s_arr[:, None, None] * q_books.astype(np.float32),
        dtype=np.float32,
    )


def quantize_projection_int8(
    projection: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a ``(d', d)`` float32 OPQ projection matrix to symmetric row-scaled ``int8``.

    Invariant: returns contiguous ``(q_projection: int8, scales: float32)``.
    """
    proj = np.ascontiguousarray(projection, dtype=np.float32)
    if proj.ndim != 2 or not all(proj.shape) or not np.isfinite(proj).all():
        raise ValueError("projection must be a non-empty finite 2D matrix")
    scales = np.ascontiguousarray(
        (np.max(np.abs(proj), axis=1) / np.float32(127.0)).astype(np.float32),
        dtype=np.float32,
    )
    safe_scales = np.where(scales > 0, scales, np.float32(1.0))
    q_proj = np.ascontiguousarray(
        np.clip(np.rint(proj / safe_scales[:, None]), -127, 127).astype(np.int8),
        dtype=np.int8,
    )
    return q_proj, scales


def dequantize_projection_int8(
    q_projection: np.ndarray, scales: np.ndarray
) -> np.ndarray:
    """Dequantize an ``int8`` OPQ projection matrix with row ``scales`` to ``float32``.

    Invariant: returns contiguous ``float32`` ``(d', d)``.
    """
    q_proj = np.ascontiguousarray(q_projection)
    s_arr = np.ascontiguousarray(scales, dtype=np.float32)
    if (
        q_proj.ndim != 2
        or not all(q_proj.shape)
        or q_proj.dtype != np.int8
        or s_arr.shape != (q_proj.shape[0],)
        or not np.isfinite(s_arr).all()
    ):
        raise ValueError("invalid int8 projection or scales shape/dtype/finiteness")
    return np.ascontiguousarray(
        s_arr[:, None] * q_proj.astype(np.float32), dtype=np.float32
    )


@dataclass(frozen=True, slots=True)
class Int8Tables:
    """Symmetric int8 quantized PQ codebooks and optional OPQ projection with float32 means and scales.

    Invariant: ``codebooks`` is ``(M, K, d_sub)`` int8 with float32 ``codebook_means`` ``(M, d_sub)``
    and ``codebook_scales`` ``(M,)``; when present, ``projection`` is ``(d', d)`` int8 with
    ``projection_scales`` ``(d',)`` float32.
    """

    codebooks: np.ndarray
    codebook_means: np.ndarray
    codebook_scales: np.ndarray
    projection: np.ndarray | None = None
    projection_scales: np.ndarray | None = None

    @classmethod
    def quantize(
        cls, codebooks: np.ndarray, projection: np.ndarray | None = None
    ) -> Int8Tables:
        """Quantize float32 ``codebooks`` and optional ``projection`` into an ``Int8Tables`` bundle."""
        q_cb, means, scales = quantize_codebooks_int8(codebooks)
        if projection is None:
            return cls(q_cb, means, scales)
        q_proj, p_scales = quantize_projection_int8(projection)
        return cls(q_cb, means, scales, q_proj, p_scales)

    def dequantize(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Dequantize ``codebooks`` and optional ``projection`` to float32."""
        books = dequantize_codebooks_int8(
            self.codebooks, self.codebook_means, self.codebook_scales
        )
        proj = (
            None
            if self.projection is None or self.projection_scales is None
            else dequantize_projection_int8(self.projection, self.projection_scales)
        )
        return books, proj

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return the named array dictionary for Palette index and StageCache persistence."""
        arrays: dict[str, np.ndarray] = {
            "codebooks": self.codebooks,
            "codebook_means": self.codebook_means,
            "codebook_scales": self.codebook_scales,
        }
        if self.projection is not None and self.projection_scales is not None:
            arrays["projection"] = self.projection
            arrays["projection_scales"] = self.projection_scales
        return arrays

    @classmethod
    def from_dict(
        cls, data: Mapping[str, np.ndarray], *, copy: bool = False
    ) -> Int8Tables:
        """Reconstruct ``Int8Tables`` from a dictionary or ``NpzFile`` of arrays."""
        take = (lambda a: np.array(a, copy=True)) if copy else (lambda a: a)
        has_proj = "projection" in data and "projection_scales" in data
        return cls(
            codebooks=take(data["codebooks"]),
            codebook_means=take(data["codebook_means"]),
            codebook_scales=take(data["codebook_scales"]),
            projection=take(data["projection"]) if has_proj else None,
            projection_scales=take(data["projection_scales"]) if has_proj else None,
        )


def pad_to_multiple(values: np.ndarray, multiple: int) -> np.ndarray:
    """Zero-pad 2D rows along the final axis to a multiple of ``multiple``.

    Invariant: returns a writable contiguous float32 array with ``shape[1] % multiple == 0``.
    """
    if multiple < 1:
        raise ValueError("multiple must be positive")
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("values must be a two-dimensional matrix")
    rem = (-matrix.shape[1]) % multiple
    return torch_array(
        np.pad(matrix, ((0, 0), (0, rem))) if rem else matrix, dtype=np.float32
    )


def pq_code_dtype(n_codewords: int) -> np.dtype:
    """Select the smallest unsigned integer dtype holding ``n_codewords`` indices.

    Invariant: returns ``uint8`` for ``1 <= n_codewords <= 256`` and ``uint16`` up to ``65536``.
    """
    if not 1 <= n_codewords <= 65_536:
        raise ValueError("n_codewords must be in [1, 65536]")
    return np.dtype(np.uint8 if n_codewords <= 256 else np.uint16)


def _validate_codebooks(codebooks: np.ndarray) -> np.ndarray:
    books = torch_array(codebooks, dtype=np.float32)
    if (
        books.ndim != 3
        or not all(books.shape)
        or books.shape[1] > 65_536
        or not np.all(np.isfinite(books))
    ):
        raise ValueError("codebooks must be finite with shape (M, K<=65536, d_sub)")
    return books


def _validate_codes_for_shape(
    codes: np.ndarray, m_subvectors: int, n_codewords: int
) -> np.ndarray:
    encoded = np.ascontiguousarray(codes)
    if (
        encoded.ndim != 2
        or encoded.shape[1] != m_subvectors
        or not np.issubdtype(encoded.dtype, np.integer)
    ):
        raise ValueError(
            "codes must be a 2D integer array with one column per PQ subspace"
        )
    if len(encoded) and (int(encoded.min()) < 0 or int(encoded.max()) >= n_codewords):
        raise ValueError("codeword index is outside the codebooks")
    return encoded


@dataclass(frozen=True, slots=True)
class PQEncoder:
    """Float32 PQ codebooks and half-norms staged on the active Torch device.

    Invariant: ``codebooks`` is float32 ``(M, K, d_sub)`` and ``device_half_norms`` is ``0.5 * ||c||^2``.
    """

    codebooks: np.ndarray
    device_codebooks: torch.Tensor
    device_half_norms: torch.Tensor


def prepare_pq_encoder(codebooks: np.ndarray) -> PQEncoder:
    """Upconvert ``codebooks`` to float32 and stage them on the Torch device.

    Invariant: returns a ``PQEncoder`` with finite float32 tensors on ``torch_device()``.
    """
    books = _validate_codebooks(codebooks)
    device_books = torch.from_numpy(books).to(torch_device())
    return PQEncoder(
        books, device_books, 0.5 * (device_books * device_books).sum(dim=2)
    )


def _train_codebooks_fp32(
    values: np.ndarray,
    m_subvectors: int,
    n_bits: int,
    *,
    train_size: int | None = 1_000_000,
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
) -> np.ndarray:
    if (
        m_subvectors < 1
        or not 1 <= n_bits <= 16
        or batch_size < 1
        or (train_size is not None and train_size < 1)
    ):
        raise ValueError("invalid PQ training parameters")
    matrix = np.asarray(values, dtype=np.float32)
    if (
        matrix.ndim != 2
        or not len(matrix)
        or matrix.shape[1] < 1
        or not np.all(np.isfinite(matrix))
    ):
        raise ValueError("values must be a non-empty finite 2D matrix")
    matrix = pad_to_multiple(sample_rows(matrix, train_size, seed), m_subvectors)
    n_codewords, d_sub = min(1 << n_bits, len(matrix)), matrix.shape[1] // m_subvectors
    subspaces = matrix.reshape(len(matrix), m_subvectors, d_sub)
    books = [
        kmeans_fit(
            subspaces[:, s, :], n_codewords, batch_size=batch_size, seed=seed + s
        )[1]
        for s in range(m_subvectors)
    ]
    return np.ascontiguousarray(np.stack(books), dtype=np.float32)


def eigenvalue_allocation(eigenvalues: np.ndarray, m_subvectors: int) -> np.ndarray:
    """Order principal axes into subspaces with balanced variance products.

    Invariant: returns a permutation of ``0 .. len(eigenvalues) - 1`` with ``d_sub`` axes per subspace.
    """
    values = np.asarray(eigenvalues, dtype=np.float64)
    if values.ndim != 1 or m_subvectors < 1 or len(values) % m_subvectors:
        raise ValueError("eigenvalue count must be a positive multiple of m_subvectors")
    if not np.all(np.isfinite(values)) or np.any(np.diff(values) > 0):
        raise ValueError("eigenvalues must be finite and in descending order")
    floor = max(float(values[0]), 1.0) * 1e-12
    logs = np.log(np.maximum(values, floor) / max(float(values[-1]), floor))
    d_sub = len(values) // m_subvectors
    products, counts, order = (
        np.zeros(m_subvectors),
        np.zeros(m_subvectors, dtype=np.int64),
        np.empty(len(values), dtype=np.int64),
    )
    for axis, log_value in enumerate(logs):
        open_sub = np.flatnonzero(counts < d_sub)
        target = int(open_sub[np.argmin(products[open_sub])])
        order[target * d_sub + counts[target]] = axis
        products[target] += log_value
        counts[target] += 1
    return order


def _fit_pq_all(
    values: np.ndarray,
    m_subvectors: int,
    n_bits: int = 8,
    *,
    opq_dim: int | None = None,
    train_size: int | None = 1_000_000,
    dtype: DType = "fp32",
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, Int8Tables | None]:
    out_dtype = _storage_dtype(dtype)
    if opq_dim is None:
        raw_books = _train_codebooks_fp32(
            values,
            m_subvectors,
            n_bits,
            train_size=train_size,
            batch_size=batch_size,
            seed=seed,
        )
        if out_dtype == np.dtype(np.int8):
            tables = Int8Tables.quantize(raw_books)
            books, _ = tables.dequantize()
            return books, None, tables
        return np.ascontiguousarray(raw_books, dtype=out_dtype), None, None

    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not len(matrix):
        raise ValueError("values must be a non-empty two-dimensional matrix")
    if (
        m_subvectors < 1
        or not 1 <= opq_dim <= matrix.shape[1]
        or opq_dim % m_subvectors
    ):
        raise ValueError("d_out/opq_dim must be a multiple of m_subvectors in [1, d]")
    matrix = sample_rows(matrix, train_size, seed)
    components, eigenvalues = fit_pca(
        matrix, opq_dim, batch_size=batch_size, return_eigenvalues=True
    )
    order = eigenvalue_allocation(eigenvalues, m_subvectors)
    raw_proj = np.ascontiguousarray(components[:, order].T, dtype=np.float32)
    if out_dtype == np.dtype(np.int8):
        q_proj, p_scales = quantize_projection_int8(raw_proj)
        projection = dequantize_projection_int8(q_proj, p_scales)
    else:
        projection = np.ascontiguousarray(raw_proj, dtype=out_dtype)
    raw_books = _train_codebooks_fp32(
        matrix @ projection.astype(np.float32).T,
        m_subvectors,
        n_bits,
        train_size=None,
        batch_size=batch_size,
        seed=seed,
    )
    if out_dtype == np.dtype(np.int8):
        q_cb, cb_means, cb_scales = quantize_codebooks_int8(raw_books)
        tables = Int8Tables(q_cb, cb_means, cb_scales, q_proj, p_scales)
        books, _ = tables.dequantize()
        return books, projection, tables
    return np.ascontiguousarray(raw_books, dtype=out_dtype), projection, None


def fit_pq(
    values: np.ndarray,
    m_subvectors: int,
    n_bits: int = 8,
    *,
    opq_dim: int | None = None,
    train_size: int | None = 1_000_000,
    dtype: DType = "fp32",
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
    return_int8: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray | None]
    | tuple[np.ndarray, np.ndarray | None, Int8Tables | None]
):
    """Fit plain PQ (``opq_dim=None``) or parametric OPQ in fp32 and store in ``dtype``.

    Invariant: returns ``(codebooks, projection)`` (or ``(codebooks, projection, int8_tables)`` when
    ``return_int8=True``) where ``projection is None`` iff ``opq_dim is None``.
    """
    books, proj, tables = _fit_pq_all(
        values,
        m_subvectors,
        n_bits,
        opq_dim=opq_dim,
        train_size=train_size,
        dtype=dtype,
        batch_size=batch_size,
        seed=seed,
    )
    return (books, proj, tables) if return_int8 else (books, proj)


def pq_client_bytes(
    m_subvectors: int,
    n_codewords: int,
    width: int,
    *,
    raw_dim: int | None = None,
    dtype: DType = "fp32",
) -> int:
    """Return client auxiliary bytes for ``codebooks`` and optional ``projection``.

    Invariant: accounts for fp32/fp16 element sizes or int8 quantized tables plus fp32 means/scales.
    """
    out_dtype = _storage_dtype(dtype)
    if out_dtype == np.dtype(np.int8):
        cb_bytes = n_codewords * width + 4 * (width + m_subvectors)
        proj_bytes = (width * raw_dim + 4 * width) if raw_dim is not None else 0
        return int(cb_bytes + proj_bytes)
    elem = out_dtype.itemsize
    return int(
        elem * n_codewords * width
        + (elem * width * raw_dim if raw_dim is not None else 0)
    )


def pq_encode_prepared(
    values: np.ndarray, encoder: PQEncoder, *, out_dtype: np.dtype | None = None
) -> np.ndarray:
    """Encode one row block against resident float32 codebooks.

    Invariant: returns ``(len(values), M)`` nearest-L2 codeword indices in ``[0, K)``.
    """
    m_subvectors, n_codewords, d_sub = encoder.codebooks.shape
    matrix = pad_to_multiple(values, m_subvectors)
    if matrix.shape[1] != m_subvectors * d_sub or not np.all(np.isfinite(matrix)):
        raise ValueError("values must be finite and compatible with codebooks")
    output = np.empty(
        (len(matrix), m_subvectors),
        dtype=pq_code_dtype(n_codewords) if out_dtype is None else out_dtype,
    )
    reshaped = torch_array(
        matrix.reshape(len(matrix), m_subvectors, d_sub), dtype=np.float32
    )
    with torch.inference_mode():
        block = torch.from_numpy(reshaped).to(encoder.device_codebooks.device)
        for s in range(m_subvectors):
            scores = (
                block[:, s, :] @ encoder.device_codebooks[s].T
                - encoder.device_half_norms[s]
            )
            output[:, s] = scores.argmax(dim=1).cpu().numpy()
    return output


def pq_encode(
    values: np.ndarray,
    codebooks: np.ndarray,
    *,
    projection: np.ndarray | None = None,
    n_bits: int | None = None,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Encode rows by their nearest L2 codeword in each subspace in fp32.

    Invariant: upconverts ``codebooks`` and ``projection`` to fp32 and returns ``(N, M)`` integer codes.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("values must be a two-dimensional matrix")
    proj_f32 = (
        None
        if projection is None
        else np.ascontiguousarray(projection, dtype=np.float32)
    )
    encoder = prepare_pq_encoder(codebooks)
    code_dtype = (
        np.dtype(np.uint8 if n_bits <= 8 else np.uint16)
        if n_bits is not None
        else pq_code_dtype(encoder.codebooks.shape[1])
    )
    output = np.empty((len(matrix), encoder.codebooks.shape[0]), dtype=code_dtype)
    for start in range(0, len(matrix), batch_size):
        block = matrix[start : start + batch_size]
        if proj_f32 is not None:
            block = block @ proj_f32.T
        output[start : start + len(block)] = pq_encode_prepared(
            block, encoder, out_dtype=code_dtype
        )
    return output


def pq_reconstruct(
    codes: np.ndarray,
    codebooks: np.ndarray,
    *,
    projection: np.ndarray | None = None,
    original_dim: int | None = None,
) -> np.ndarray:
    """Reconstruct float32 rows from PQ codes and optional OPQ projection.

    Invariant: returns float32 array of shape ``(len(codes), original_dim or D)``.
    """
    books = _validate_codebooks(codebooks)
    encoded = _validate_codes_for_shape(codes, books.shape[0], books.shape[1])
    reconstructed = np.concatenate(
        [books[s, encoded[:, s]] for s in range(books.shape[0])], axis=1
    ).astype(np.float32, copy=False)
    if projection is not None:
        proj_f32 = np.ascontiguousarray(projection, dtype=np.float32)
        reconstructed = reconstructed[:, : len(proj_f32)] @ proj_f32
    if original_dim is not None:
        if not 0 <= original_dim <= reconstructed.shape[1]:
            raise ValueError("original_dim is outside the reconstructed dimension")
        reconstructed = reconstructed[:, :original_dim]
    return np.ascontiguousarray(reconstructed, dtype=np.float32)


def pq_lut(
    queries: np.ndarray,
    codebooks: np.ndarray,
    *,
    metric: Metric = "ip",
    projection: np.ndarray | None = None,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Build float32 IP or squared-L2 ADC lookup tables from fp32/fp16 codebooks.

    Invariant: accumulates in fp32 and returns shape ``(M, K)`` for 1D query or ``(Q, M, K)`` for 2D.
    """
    if metric not in ("ip", "l2") or batch_size < 1:
        raise ValueError("metric must be 'ip' or 'l2' and batch_size >= 1")
    books = _validate_codebooks(codebooks)
    m_subvectors, n_codewords, d_sub = books.shape
    raw_q = np.asarray(queries, dtype=np.float32)
    single = raw_q.ndim == 1
    raw_q = raw_q[None, :] if single else raw_q
    if raw_q.ndim != 2:
        raise ValueError("queries must be 1D or 2D")
    if projection is not None:
        proj_f32 = np.ascontiguousarray(projection, dtype=np.float32)
        if raw_q.shape[1] != proj_f32.shape[1]:
            raise ValueError("queries dimension does not match projection")
        raw_q = raw_q @ proj_f32.T
    matrix = pad_to_multiple(raw_q, m_subvectors)
    if matrix.shape[1] != m_subvectors * d_sub or not np.all(np.isfinite(matrix)):
        raise ValueError("queries must be finite and compatible with codebooks")
    device = torch_device()
    books_t = torch.from_numpy(books).to(device)
    half_norms = 0.5 * (books_t * books_t).sum(dim=2) if metric == "l2" else None
    queries_sub = matrix.reshape(len(matrix), m_subvectors, d_sub)
    output = np.empty((len(matrix), m_subvectors, n_codewords), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            block = torch.from_numpy(
                torch_array(queries_sub[start : start + batch_size], dtype=np.float32)
            ).to(device)
            lut = torch.einsum("qmd,mkd->qmk", block, books_t)
            if half_norms is not None:
                lut -= half_norms
            output[start : start + len(block)] = lut.cpu().numpy()
    return output[0] if single else output


def pq_adc_scores(
    lut: np.ndarray,
    codes: np.ndarray | torch.Tensor,
    *,
    batch_size: int = QUERY_BATCH_SIZE,
) -> np.ndarray:
    """Accumulate float32 ADC scores by summing ``lut`` entries over ``codes``.

    Invariant: accumulates in fp32 and returns shape ``(N,)`` for 2D ``lut`` or ``(Q, N)`` for 3D.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    tables = torch_array(lut, dtype=np.float32)
    single = tables.ndim == 2
    tables = tables[None, :, :] if single else tables
    if tables.ndim != 3 or not all(tables.shape[1:]):
        raise ValueError("lut must have shape (Q, M, K) or (M, K)")
    device = torch_device()
    if isinstance(codes, torch.Tensor):
        if codes.ndim != 2 or codes.shape[1] != tables.shape[1]:
            raise ValueError("codes must have shape (N, M) matching lut")
        codes_t = codes.to(device)
    else:
        encoded = _validate_codes_for_shape(codes, tables.shape[1], tables.shape[2])
        if len(tables) == 1 and len(encoded) <= BATCH_SIZE:
            scores_np = np.zeros((1, len(encoded)), dtype=np.float32)
            t0 = tables[0]
            for s in range(tables.shape[1]):
                scores_np[0] += t0[s, encoded[:, s]]
            return scores_np[0] if single else scores_np
        compact_dtype = np.uint8 if encoded.dtype == np.uint8 else np.int32
        codes_t = torch.from_numpy(torch_array(encoded, dtype=compact_dtype)).to(device)
    output = np.empty((len(tables), len(codes_t)), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(tables), batch_size):
            block = torch.from_numpy(
                torch_array(tables[start : start + batch_size], dtype=np.float32)
            ).to(device)
            scores = torch.zeros(
                (len(block), len(codes_t)), dtype=torch.float32, device=device
            )
            for s in range(tables.shape[1]):
                scores += block[:, s, :][:, codes_t[:, s].long()]
            output[start : start + len(block)] = scores.cpu().numpy()
    return output[0] if single else output


class PQRepresentation:
    """Product quantization (and parametric OPQ) implementing ``Representation``.

    Invariant: fits in fp32, stores ``codebooks``/``projection`` in ``dtype``, and scores in fp32.
    """

    def __init__(
        self,
        m_subvectors: int,
        n_bits: int = 8,
        *,
        metric: Metric = "ip",
        opq_dim: int | None = None,
        dtype: DType = "fp32",
        train_size: int | None = 1_000_000,
        batch_size: int = BATCH_SIZE,
        seed: int = 0,
    ) -> None:
        if m_subvectors < 1 or not 1 <= n_bits <= 16 or metric not in ("ip", "l2"):
            raise ValueError(
                "m_subvectors >= 1, n_bits in [1, 16], metric in ('ip', 'l2')"
            )
        _storage_dtype(dtype)
        self.m_subvectors, self.n_bits, self.metric = (
            int(m_subvectors),
            int(n_bits),
            metric,
        )
        self.opq_dim, self.dtype, self.train_size = opq_dim, dtype, train_size
        self.batch_size, self.seed = int(batch_size), int(seed)
        self.codebooks: np.ndarray | None = None
        self.projection: np.ndarray | None = None
        self.int8_tables: Int8Tables | None = None
        self.raw_dim: int | None = None
        self._cached_codes: tuple[np.ndarray, torch.device, torch.Tensor] | None = None

    def fit(self, vectors: np.ndarray) -> PQRepresentation:
        """Fit codebooks and optional OPQ projection on ``vectors``.

        Invariant: populates ``self.codebooks`` (and ``self.projection``) in ``self.dtype``.
        """
        self.raw_dim = int(np.asarray(vectors).shape[1])
        self._cached_codes = None
        res = fit_pq(
            vectors,
            self.m_subvectors,
            self.n_bits,
            opq_dim=self.opq_dim,
            train_size=self.train_size,
            dtype=self.dtype,
            batch_size=self.batch_size,
            seed=self.seed,
            return_int8=True,
        )
        assert len(res) == 3
        self.codebooks, self.projection, self.int8_tables = res
        return self

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Encode ``vectors`` into packed rows of width ``bytes_per_row`` bytes.

        Invariant: returns ``uint8`` matrix of shape ``(len(vectors), self.bytes_per_row)``.
        """
        if self.codebooks is None:
            raise ValueError("PQRepresentation must be fitted before encode()")
        codes = pq_encode(
            vectors,
            self.codebooks,
            projection=self.projection,
            n_bits=self.n_bits,
            batch_size=self.batch_size,
        )
        return pack_bit_rows(codes, self.n_bits)

    def _unpack_if_needed(self, encoded_rows: np.ndarray) -> np.ndarray:
        rows = np.ascontiguousarray(encoded_rows)
        if self.n_bits == 8 or (
            rows.shape[1] == self.m_subvectors
            and self.bytes_per_row != self.m_subvectors
        ):
            return rows
        return unpack_bit_rows(rows, self.m_subvectors, self.n_bits)

    def query(self, queries: np.ndarray) -> np.ndarray:
        """Build float32 ADC lookup table for ``queries``.

        Invariant: returns float32 lookup table of shape ``(Q, M, K)`` (or ``(M, K)`` for 1D).
        """
        if self.codebooks is None:
            raise ValueError("PQRepresentation must be fitted before query()")
        return pq_lut(
            queries,
            self.codebooks,
            metric=self.metric,
            projection=self.projection,
            batch_size=self.batch_size,
        )

    def score(self, query_state: np.ndarray, encoded_rows: np.ndarray) -> np.ndarray:
        """Score ``encoded_rows`` using the float32 lookup table ``query_state``.

        Invariant: returns float32 scores of shape ``(Q, len(encoded_rows))``.
        """
        device = torch_device()
        if (
            self._cached_codes is not None
            and self._cached_codes[0] is encoded_rows
            and self._cached_codes[1] == device
        ):
            codes_t = self._cached_codes[2]
        else:
            unpacked = _validate_codes_for_shape(
                self._unpack_if_needed(encoded_rows),
                self.m_subvectors,
                1 << self.n_bits,
            )
            compact_dtype = np.uint8 if unpacked.dtype == np.uint8 else np.int32
            codes_t = torch.from_numpy(torch_array(unpacked, dtype=compact_dtype)).to(
                device
            )
            self._cached_codes = (encoded_rows, device, codes_t)
        return pq_adc_scores(
            query_state,
            codes_t,
            batch_size=min(self.batch_size, QUERY_BATCH_SIZE),
        )

    @property
    def bytes_per_row(self) -> int:
        """Return packed byte count ``ceil(m_subvectors * n_bits / 8)`` per row.

        Invariant: positive integer matching ``encode(vectors).shape[1]``.
        """
        return math.ceil(self.m_subvectors * self.n_bits / 8)

    @property
    def client_state_bytes(self) -> int:
        """Return auxiliary client state bytes for codebooks and optional projection.

        Invariant: delegates to ``pq_client_bytes`` for ``self.dtype``.
        """
        if self.codebooks is None:
            raise ValueError(
                "PQRepresentation must be fitted before client_state_bytes"
            )
        return pq_client_bytes(
            self.m_subvectors,
            int(self.codebooks.shape[1]),
            int(self.codebooks.shape[0] * self.codebooks.shape[2]),
            raw_dim=None
            if self.projection is None
            else int(self.projection.shape[1]),
            dtype=self.dtype,
        )
