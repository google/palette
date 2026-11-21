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

"""Cell-to-fixed-width PIR row bit packing and unpacking."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from palette.storage import Index


def row_bytes(h: int, m_subvectors: int, n_bits: int) -> int:
    """Return the fixed byte width of one PIR cell row of ``h`` slots.

    Invariant: equals ``ceil(h * m_subvectors * n_bits / 8)`` for positive geometry parameters.
    """
    if h < 1 or m_subvectors < 1 or not 1 <= n_bits <= 16:
        raise ValueError("h and m_subvectors must be >= 1 and n_bits in [1, 16]")
    return math.ceil(h * m_subvectors * n_bits / 8)


def pack_bit_rows(codes: np.ndarray, n_bits: int) -> np.ndarray:
    """Pack a 2D array of unsigned ``n_bits`` integers into LSB-first ``uint8`` rows.

    Invariant: returns a ``uint8`` matrix of shape ``(len(codes), ceil(codes.shape[1] * n_bits / 8))``
    with any trailing spare bits in each row set to zero.
    """
    arr = np.asarray(codes)
    if arr.ndim != 2 or arr.shape[1] < 1 or not 1 <= n_bits <= 16:
        raise ValueError("codes must be a 2D array with >= 1 column and n_bits in [1, 16]")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= (1 << n_bits)):
        raise ValueError("codes contain a value outside [0, 2**n_bits)")
    if n_bits == 8:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    n_rows, n_cols = arr.shape
    if n_rows == 0:
        return np.zeros((0, math.ceil(n_cols * n_bits / 8)), dtype=np.uint8)
    shifts = np.arange(n_bits, dtype=np.uint16)
    bits = (
        ((arr.astype(np.uint16)[:, :, None] >> shifts) & 1)
        .astype(np.uint8)
        .reshape(n_rows, n_cols * n_bits)
    )
    return np.packbits(bits, axis=1, bitorder="little")


def unpack_bit_rows(
    packed: np.ndarray,
    n_cols: int,
    n_bits: int,
    *,
    check_padding: bool = False,
) -> np.ndarray:
    """Unpack LSB-first ``uint8`` rows into a ``(len(packed), n_cols)`` unsigned code matrix.

    Invariant: ``unpack_bit_rows(pack_bit_rows(codes, n_bits), codes.shape[1], n_bits)`` recovers
    ``codes`` bit-for-bit with dtype ``uint8`` (``n_bits <= 8``) or ``uint16``.
    """
    arr = np.asarray(packed)
    if arr.ndim != 2 or arr.dtype != np.uint8 or n_cols < 0 or not 1 <= n_bits <= 16:
        raise ValueError("invalid unpack geometry or dtype")
    needed_bits = n_cols * n_bits
    if arr.shape[1] * 8 < needed_bits:
        raise ValueError("packed row buffer is shorter than requested slot count")
    out_dtype = np.uint8 if n_bits <= 8 else np.uint16
    if n_cols == 0 or len(arr) == 0:
        return np.empty((len(arr), n_cols), dtype=out_dtype)
    if n_bits == 8 and not check_padding:
        return np.array(arr[:, :n_cols], dtype=np.uint8, copy=True)
    bits = np.unpackbits(arr, axis=1, bitorder="little")
    if check_padding and np.any(bits[:, needed_bits:]):
        raise ValueError("nonzero packed padding bits")
    shifts = np.arange(n_bits, dtype=np.uint16)
    return (
        (bits[:, :needed_bits].reshape(len(arr), n_cols, n_bits).astype(np.uint16) << shifts)
        .sum(axis=2, dtype=np.uint16)
        .astype(out_dtype, copy=False)
    )


def pack_codes(codes: np.ndarray, h: int, n_bits: int) -> bytes:
    """Pack ``(n <= h, m_subvectors)`` integer codes into LSB-first fixed-width bytes.

    Invariant: returns exactly ``row_bytes(h, codes.shape[1], n_bits)`` bytes with
    slots ``n .. h - 1`` and any trailing spare bits set to zero.
    """
    arr = np.asarray(codes)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError("codes must be a 2D array with at least one subvector column")
    n, m_subvectors = arr.shape
    if h < 1 or n > h:
        raise ValueError("codes row count exceeds cell capacity h")
    if not 1 <= n_bits <= 16:
        raise ValueError("n_bits must be in [1, 16]")
    padded = np.zeros((1, h * m_subvectors), dtype=arr.dtype)
    if n:
        padded[0, : n * m_subvectors] = arr.ravel()
    return pack_bit_rows(padded, n_bits).tobytes()


def unpack_codes(
    row: bytes | bytearray | memoryview | np.ndarray,
    n: int,
    m_subvectors: int,
    n_bits: int,
) -> np.ndarray:
    """Unpack the first ``n`` slots of a packed PIR row into ``(n, m_subvectors)`` codes.

    Invariant: ``unpack_codes(pack_codes(codes, h, n_bits), len(codes), m, n_bits)``
    recovers ``codes`` bit-for-bit with dtype ``uint8`` (``n_bits <= 8``) or ``uint16``.
    """
    if n < 0 or m_subvectors < 1 or not 1 <= n_bits <= 16:
        raise ValueError("invalid unpack geometry")
    buf = (
        np.frombuffer(row, dtype=np.uint8)
        if not isinstance(row, np.ndarray)
        else row.astype(np.uint8, copy=False).ravel()
    )
    return unpack_bit_rows(buf[None, :], n * m_subvectors, n_bits).reshape(
        n, m_subvectors
    )


def pack_cell(index: Index, cell_id: int) -> bytes:
    """Pack cell ``cell_id`` of ``index`` into a fixed-width ``H_eff``-slot PIR row.

    Invariant: gathers ``index.codes[index.cells[cell_id]]`` and packs to
    ``row_bytes(index.h_eff, index.config.m_subvectors, index.config.n_bits)``.
    """
    if not 0 <= cell_id < len(index.cells):
        raise IndexError(f"cell_id {cell_id} out of range [0, {len(index.cells)})")
    cell_codes = index.codes[index.cells[cell_id]]
    return pack_codes(cell_codes, index.h_eff, index.config.n_bits)
