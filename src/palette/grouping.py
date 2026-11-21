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

"""Color grouping of cells and per-color first argmax, shared by ``palette.search``, ``palette2``, and ``bench.jobs``."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import pairwise

import numpy as np


def group_by_color(colors: np.ndarray, n_colors: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(order, offsets, row)``: cells sorted by ``(color, cell id)``, color offsets, and row-in-color.

    Invariant: ``order[offsets[c]:offsets[c + 1]]`` are the cells of color ``c`` by ascending id and
    ``row[cell]`` is the rank of ``cell`` within its color (all int64).
    """
    colors = np.asarray(colors, dtype=np.int64)
    order = np.argsort(colors, kind="stable").astype(np.int64)
    offsets = np.concatenate(([0], np.cumsum(np.bincount(colors, minlength=n_colors)))).astype(np.int64)
    row = np.empty(len(colors), dtype=np.int64)
    row[order] = np.arange(len(colors)) - offsets[colors[order]]
    return order, offsets, row


def first_max_per_group(values: np.ndarray, order: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Return the member of each group (``order[offsets[g]:offsets[g+1]]``, ascending id) with the max value.

    Invariant: every group is non-empty; ties resolve to the first (smallest-id) member; ``values`` may carry
    leading batch axes, so the result has shape ``values.shape[:-1] + (len(offsets) - 1,)``. Raises ValueError
    if a group's maximum is NaN (``maximum.reduceat`` propagates NaN, so this checks every value).
    """
    vals = values[..., order]
    starts = offsets[:-1]
    best = np.maximum.reduceat(vals, starts, axis=-1)
    if best.dtype.kind == "f" and np.isnan(best).any():
        raise ValueError("first_max_per_group: values contain NaN")
    is_best = vals == np.repeat(best, np.diff(offsets), axis=-1)
    n = len(order)
    pos = np.where(is_best, np.arange(n, dtype=np.int32 if n < 2**31 else np.int64), n)
    return order[np.minimum.reduceat(pos, starts, axis=-1)]


def color_row_chunks(
    order: np.ndarray, offsets: np.ndarray, chunk_rows: int, row_table: Callable[[np.ndarray], np.ndarray]
) -> Iterator[Iterator[np.ndarray]]:
    """Yield, per group, an iterator over ``row_table(cells)`` for its cells in chunks of at most ``chunk_rows``.

    Invariant: chunks follow ``order`` (ascending id within the group), so concatenating one group's chunks gives
    ``row_table(order[offsets[g]:offsets[g+1]])``; a group's chunks must be consumed before the next group's.
    """

    def chunks(cells: np.ndarray) -> Iterator[np.ndarray]:
        for start in range(0, len(cells), chunk_rows):
            yield row_table(cells[start : start + chunk_rows])

    for a, b in pairwise(offsets.tolist()):
        yield chunks(order[a:b])
