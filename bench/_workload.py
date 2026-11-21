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

"""Process-safe on-demand compilation and ctypes bindings for ``bench/_workload.cc``."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from palette._cpp_ext import I64_P, OPENMP_FLAGS, U8_P, VOID_P, CppExtension

COMPILE_FLAGS = OPENMP_FLAGS
_I64 = ctypes.c_int64
_EXT = CppExtension(
    "workload",
    Path(__file__).with_name("_workload.cc"),
    COMPILE_FLAGS,
    {
        "palette_gather_pad_1hop": [_I64] * 6 + [U8_P, VOID_P, ctypes.c_int32, I64_P, U8_P],
        "palette_gather_pad_3slice_u8": [_I64, _I64, I64_P] + [U8_P, _I64] * 3 + [_I64, U8_P],
    },
)
ensure_workload_so = _EXT.ensure_so
load_workload_ext = _EXT.load


def _check(rc: int, kernel_name: str) -> None:
    if rc != 0:
        raise ValueError(f"{kernel_name} failed with status {rc}")


def gather_pad_1hop_into(codes: np.ndarray, cells: np.ndarray, order_slice: np.ndarray, dst: np.ndarray) -> None:
    """Gather ``codes[cells[order_slice]]`` in OpenMP parallel directly into ``dst[:len(order_slice)]``."""
    n_rows = len(order_slice)
    if n_rows == 0:
        return
    n_docs, msub = codes.shape
    n_cells, h = cells.shape
    if cells.dtype not in (np.int32, np.int64):
        raise TypeError(f"unsupported cells dtype {cells.dtype}")
    rc = load_workload_ext().palette_gather_pad_1hop(
        n_rows, n_docs, n_cells, h, msub, dst.shape[1], codes.ctypes.data_as(U8_P), cells.ctypes.data, cells.itemsize,
        order_slice.ctypes.data_as(I64_P), dst.ctypes.data_as(U8_P),
    )  # fmt: skip
    _check(rc, "palette_gather_pad_1hop")


def gather_pad_slices_into(order_slice: np.ndarray, n_cells: int, slices: tuple[np.ndarray, ...], dst: np.ndarray) -> None:
    """Gather up to three per-cell C-contiguous uint8 row slices into ``dst[:len(order_slice)]``."""
    n_rows = len(order_slice)
    if n_rows == 0:
        return
    if not 1 <= len(slices) <= 3:
        raise ValueError("slices must have 1 to 3 arrays")
    pairs = [(arr.ctypes.data_as(U8_P), int(arr.shape[1])) for arr in slices]
    pairs += [(ctypes.cast(0, U8_P), 0)] * (3 - len(slices))
    rc = load_workload_ext().palette_gather_pad_3slice_u8(
        n_rows, n_cells, order_slice.ctypes.data_as(I64_P), *(x for pair in pairs for x in pair), dst.shape[1],
        dst.ctypes.data_as(U8_P),
    )  # fmt: skip
    _check(rc, "palette_gather_pad_3slice_u8")


__all__ = [
    "COMPILE_FLAGS",
    "ensure_workload_so",
    "gather_pad_1hop_into",
    "gather_pad_slices_into",
    "load_workload_ext",
]
