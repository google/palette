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

"""Unit tests for fixed-width PIR cell bit packing and unpacking."""

from __future__ import annotations

import math

import numpy as np
import pytest

from palette.config import IndexConfig
from palette.pack import pack_cell, pack_codes, row_bytes, unpack_codes
from palette.storage import Index


@pytest.mark.parametrize(
    ("h", "m_subvectors", "n_bits"),
    [
        (1, 1, 1),
        (7, 3, 5),
        (16, 32, 8),
        (13, 8, 4),
        (5, 4, 12),
        (4, 2, 16),
    ],
)
def test_row_bytes_matches_ceiling_bit_formula(h: int, m_subvectors: int, n_bits: int) -> None:
    assert row_bytes(h, m_subvectors, n_bits) == math.ceil(h * m_subvectors * n_bits / 8)


@pytest.mark.parametrize("n_bits", [1, 2, 3, 4, 5, 7, 8, 10, 12, 16])
@pytest.mark.parametrize(("n", "h"), [(0, 6), (1, 6), (4, 6), (6, 6)])
def test_pack_and_unpack_codes_round_trip_exact(n_bits: int, n: int, h: int) -> None:
    rng = np.random.default_rng(100 + n_bits * 10 + n)
    m_subvectors = 5
    dtype = np.uint8 if n_bits <= 8 else np.uint16
    codes = rng.integers(0, 1 << n_bits, size=(n, m_subvectors), dtype=dtype)

    packed = pack_codes(codes, h, n_bits)
    assert isinstance(packed, bytes)
    assert len(packed) == row_bytes(h, m_subvectors, n_bits)

    unpacked = unpack_codes(packed, n, m_subvectors, n_bits)
    assert unpacked.dtype == dtype
    assert unpacked.shape == (n, m_subvectors)
    np.testing.assert_array_equal(unpacked, codes)

    # Remaining padding slots in n .. h - 1 must unpack as zeros.
    full = unpack_codes(packed, h, m_subvectors, n_bits)
    np.testing.assert_array_equal(full[:n], codes)
    np.testing.assert_array_equal(full[n:], np.zeros((h - n, m_subvectors), dtype=dtype))


def test_pack_codes_lsb_first_bit_order_and_zero_tail_bits() -> None:
    # 1 slot, 2 subvectors, 3 bits each: codes [0b101=5, 0b011=3] -> bits 1,0,1, 1,1,0, 0,0 -> 0b00011101 = 0x1D.
    codes = np.asarray([[5, 3]], dtype=np.uint8)
    packed = pack_codes(codes, h=1, n_bits=3)
    assert packed == bytes([0b00011101])
    np.testing.assert_array_equal(unpack_codes(packed, 1, 2, 3), codes)


def test_pack_cell_gathers_cell_positions_and_packs_h_eff_slots() -> None:
    cfg = IndexConfig(
        n_clusters=2,
        max_cluster_size=5,
        m_subvectors=4,
        n_bits=8,
    )
    # Corpus has N=3 documents (< H=5), so the PIR row holds exactly H_eff = min(5, 3) = 3 slots.
    codes = np.asarray(
        [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
        ],
        dtype=np.uint8,
    )
    index = Index(
        config=cfg,
        cells=np.asarray([[0, 2, 1], [2, 1, 0]], dtype=np.int32),
        n_members=np.asarray([2, 1], dtype=np.int32),
        centroids=np.zeros((2, 4), dtype=np.float32),
        centroid_codes=np.zeros((2, 4), dtype=np.uint8),
        codes=codes,
        codebooks=np.zeros((4, 256, 1), dtype=np.float32),
    )

    row0 = pack_cell(index, 0)
    assert index.h_eff == 3
    assert len(row0) == row_bytes(index.h_eff, 4, 8)
    np.testing.assert_array_equal(unpack_codes(row0, 3, 4, 8), codes[[0, 2, 1]])

    with pytest.raises(IndexError):
        pack_cell(index, 2)


def test_pack_and_unpack_validation_errors() -> None:
    with pytest.raises(ValueError, match="h and m_subvectors"):
        row_bytes(0, 4, 8)
    with pytest.raises(ValueError, match="n_bits"):
        row_bytes(4, 4, 17)

    with pytest.raises(ValueError, match="2D array"):
        pack_codes(np.zeros(4, dtype=np.uint8), 4, 8)
    with pytest.raises(ValueError, match="exceeds cell capacity"):
        pack_codes(np.zeros((5, 2), dtype=np.uint8), 4, 8)
    with pytest.raises(ValueError, match="outside"):
        pack_codes(np.asarray([[16, 0]], dtype=np.uint8), 2, 4)

    with pytest.raises(ValueError, match="shorter than requested"):
        unpack_codes(b"\x00", n=4, m_subvectors=4, n_bits=8)
