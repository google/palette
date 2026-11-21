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

"""Process-safe on-demand compilation and ctypes binding for ``_hardassign.cc``."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from palette._cpp_ext import I32_P, I64_P, CppExtension, as_c, check_status

COMPILE_FLAGS = ("-O3", "-std=c++17", "-fPIC", "-shared")
_I64 = ctypes.c_int64

_EXT = CppExtension(
    "hardassign",
    Path(__file__).with_name("_hardassign.cc"),
    COMPILE_FLAGS,
    {"palette_capacity_moves": [_I64, _I64, I64_P, I64_P, I64_P, I32_P, I64_P, _I64, _I64, _I64, I64_P]},
)
ensure_hardassign_so = _EXT.ensure_so


def capacity_moves(
    order: np.ndarray,
    docs: np.ndarray,
    cands: np.ndarray,
    labels: np.ndarray,
    counts: np.ndarray,
    capacity: int,
    needed: int,
    *,
    cache_dir: Path | None = None,
) -> int:
    """Replay one capacity-repair round natively and return the number of documents moved.

    Invariant: visits ``docs[order[i]]`` in order until ``needed`` moved; a document whose cell ``labels[doc]`` still
    holds more than ``capacity`` moves to the first ``cands[order[i]]`` cell holding fewer, updating ``labels``
    (int32) and ``counts`` (int64) in place, exactly as the sequential Python loop would.
    """
    if labels.dtype != np.int32 or not labels.flags.c_contiguous or not labels.flags.writeable:
        raise ValueError("labels must be a writable C-contiguous int32 array")
    if counts.dtype != np.int64 or not counts.flags.c_contiguous or not counts.flags.writeable:
        raise ValueError("counts must be a writable C-contiguous int64 array")
    order_c, docs_c, cands_c = as_c(order, np.int64), as_c(docs, np.int64), as_c(cands, np.int64)
    if cands_c.ndim != 2 or len(cands_c) != len(docs_c) or len(order_c) != len(docs_c):
        raise ValueError("order, docs, and cands must describe the same records")
    moved = np.zeros(1, dtype=np.int64)
    rc = _EXT.load(cache_dir=cache_dir).palette_capacity_moves(
        len(docs_c), cands_c.shape[1], order_c.ctypes.data_as(I64_P), docs_c.ctypes.data_as(I64_P),
        cands_c.ctypes.data_as(I64_P), labels.ctypes.data_as(I32_P), counts.ctypes.data_as(I64_P), len(counts),
        int(capacity), int(needed), moved.ctypes.data_as(I64_P),
    )  # fmt: skip
    check_status(rc, "palette_capacity_moves")
    return int(moved[0])


__all__ = ["capacity_moves", "ensure_hardassign_so"]
