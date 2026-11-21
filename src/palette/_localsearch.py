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

"""Process-safe on-demand compilation and ctypes binding for ``_localsearch.cc``."""

from __future__ import annotations

import ctypes
import os
import tempfile
from pathlib import Path

import numpy as np

from palette._cpp_ext import (
    F32_P,
    FP_EXACT_OPENMP_FLAGS,
    I32_P,
    I64_P,
    VOID_P,
    CppExtension,
    as_c,
    check_status,
)

COMPILE_FLAGS = FP_EXACT_OPENMP_FLAGS
DEFAULT_REVERSE_RANK_TILE_BYTES = 4 << 30
DEFAULT_CSR_MMAP_MIN_ELEMS = 1_500_000_000
DEFAULT_CSR_CHUNK_MAX_NNZ = 1_000_000_000

_I64, _W = ctypes.c_int64, ctypes.c_int32  # scalar int64 / width-tag argtypes
_EXT = CppExtension(
    "localsearch",
    Path(__file__).with_name("_localsearch.cc"),
    COMPILE_FLAGS,
    {
        "palette_localsearch": [_I64, _I64, _I64, I64_P, VOID_P, _W, F32_P, I64_P, I32_P],
        "palette_reverse_ranks": [_I64, _I64, I32_P, VOID_P, _W, _I64],
        "palette_csr_pass1": [_I64, _I64, I32_P, VOID_P, _W, I64_P, _I64],
        "palette_csr_pass2": [_I64, _I64, I32_P, VOID_P, _W, I64_P, I32_P, F32_P],
        "palette_csr_pass2_fds": [_I64, _I64, I32_P, VOID_P, _W, I64_P, _W, _W, _I64],
    },
)
ensure_localsearch_so = _EXT.ensure_so


def _is_tmpfs(path: Path) -> bool:
    """Return whether ``path`` (or its nearest existing ancestor) lives on a Linux ``tmpfs`` mount."""
    mounts = Path("/proc/mounts")
    if not mounts.is_file():
        return False
    probe = Path(os.path.abspath(path))
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    real = os.path.realpath(probe)
    best_mp = ""
    best_fstype = ""
    try:
        lines = mounts.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mp = parts[1].replace("\\040", " ")
        if (real == mp or mp == "/" or real.startswith(mp + "/")) and len(mp) >= len(best_mp):
            best_mp = mp
            best_fstype = parts[2]
    return best_fstype == "tmpfs"


def resolve_scratch_dir(scratch_dir: str | Path | None = None) -> Path:
    """Resolve a disk-backed directory for unlinked large-graph ``mmap`` files (avoiding RAM-backed ``/tmp``)."""
    if scratch_dir is not None:
        return Path(scratch_dir)
    env_dir = os.environ.get("PALETTE_MMAP_DIR")
    if env_dir:
        return Path(env_dir)
    default_tmp = Path(tempfile.gettempdir())
    if not os.environ.get("TMPDIR") and _is_tmpfs(default_tmp):
        var_tmp = Path("/var/tmp")
        if var_tmp.is_dir() and not _is_tmpfs(var_tmp):
            return var_tmp
    return default_tmp


def localsearch_swap(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    init_colors: np.ndarray,
    perms: np.ndarray,
    n_colors: int,
    *,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """Execute the reciprocal-rank pairwise swap loop on CSR weights with bit-exact NumPy semantics.

    Invariant: given valid CSR arrays ``(indptr, indices, data)``, initial balanced ``init_colors``
    in ``[0, n_colors)``, and per-pass permutations ``perms`` of shape ``(n_passes, K)``, returns
    the updated ``(K,)`` int32 color assignment identical to the reference Python/NumPy loop.
    """
    colors = np.array(init_colors, dtype=np.int32, copy=True, order="C")
    if colors.ndim != 1 or len(colors) < 1:
        raise ValueError("init_colors must be a non-empty 1D array")
    n_cells = len(colors)
    if n_colors < 2 or n_colors > n_cells:
        raise ValueError(f"n_colors must be in [2, {n_cells}], got {n_colors}")

    indptr_c = np.ascontiguousarray(indptr, dtype=np.int64)
    if indptr_c.shape != (n_cells + 1,):
        raise ValueError(f"indptr must have shape ({n_cells + 1},), got {indptr_c.shape}")

    nnz = int(indptr_c[-1])
    data_c = as_c(np.asarray(data), np.float32)
    if data_c.ndim != 1 or len(data_c) < nnz:
        raise ValueError("data must be a 1D float32 array of length >= indptr[-1]")

    perms_c = np.ascontiguousarray(perms, dtype=np.int64)
    if perms_c.ndim != 2 or perms_c.shape[1] != n_cells:
        raise ValueError(f"perms must have shape (n_passes, {n_cells}), got {perms_c.shape}")
    n_passes = int(perms_c.shape[0])

    idx_arr = np.asarray(indices)
    idx_c = as_c(idx_arr, np.int32 if idx_arr.dtype == np.int32 else np.int64)
    if idx_c.ndim != 1 or len(idx_c) < nnz:
        raise ValueError("indices must be a 1D array of length >= indptr[-1]")

    rc = _EXT.load(cache_dir=cache_dir).palette_localsearch(
        n_cells,
        n_colors,
        n_passes,
        indptr_c.ctypes.data_as(I64_P),
        idx_c.ctypes.data,
        idx_c.itemsize,
        data_c.ctypes.data_as(F32_P),
        perms_c.ctypes.data_as(I64_P),
        colors.ctypes.data_as(I32_P),
    )
    check_status(rc, "localsearch")
    return colors


def _as_c_int32_2d(idx: np.ndarray) -> np.ndarray:
    arr = np.asarray(idx)
    if arr.ndim != 2:
        raise ValueError(f"idx must be a 2D array, got shape {arr.shape}")
    return as_c(arr, np.int32)


def _rev_dtype(w: int) -> type:
    return np.int16 if w <= 32_767 else np.int32


def reverse_ranks(
    idx: np.ndarray,
    *,
    cache_dir: Path | None = None,
    max_tile_bytes: int = DEFAULT_REVERSE_RANK_TILE_BYTES,
) -> np.ndarray:
    """Compute ``(K, W)`` reverse ranks ``r(v -> u)`` in ``0 .. W - 1``, or ``W`` when absent, via OpenMP C++.

    Invariant: returns ``int16`` when ``W <= 32767`` else ``int32``, using zero GPU memory and capping
    the sorted-neighbor working tile at ``max_tile_bytes``.
    """
    tile_bytes = int(max_tile_bytes)
    if tile_bytes <= 0:
        raise ValueError(f"max_tile_bytes must be positive, got {max_tile_bytes}")
    idx_c = _as_c_int32_2d(idx)
    n_cells, w = idx_c.shape
    rev = np.empty((n_cells, w), dtype=_rev_dtype(w))
    if n_cells == 0 or w == 0:
        return rev
    lib = _EXT.load(cache_dir=cache_dir)
    rc = lib.palette_reverse_ranks(
        n_cells, w, idx_c.ctypes.data_as(I32_P), rev.ctypes.data, rev.itemsize, tile_bytes
    )
    check_status(rc, "reverse_ranks")
    return rev


def build_rank_weight_csr(
    idx: np.ndarray,
    *,
    cache_dir: Path | None = None,
    scratch_dir: str | Path | None = None,
    mmap_min_elems: int = DEFAULT_CSR_MMAP_MIN_ELEMS,
    max_tile_bytes: int = DEFAULT_REVERSE_RANK_TILE_BYTES,
    max_chunk_nnz: int = DEFAULT_CSR_CHUNK_MAX_NNZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric reciprocal-rank CSR ``(indptr, indices, data)`` from ``(K, W)`` neighbor ``idx`` via OpenMP C++.

    Invariant: mutual edges store ``float32(1 / ((p + 1) * (r_vu + 1)))`` and unilateral edges store
    ``float32(1 / ((p + 1) * (W + 1))) * 0.5`` in both rows, with column indices sorted ascending per row.
    When ``K * W > mmap_min_elems``, streams ``(indices, data)`` sequentially into unlinked temporary files
    in ``resolve_scratch_dir(scratch_dir)`` and returns read-only ``np.memmap`` views with zero ``RssAnon``.
    """
    tile_bytes = int(max_tile_bytes)
    chunk_nnz = int(max_chunk_nnz)
    min_elems = int(mmap_min_elems)
    if tile_bytes <= 0:
        raise ValueError(f"max_tile_bytes must be positive, got {max_tile_bytes}")
    if chunk_nnz <= 0:
        raise ValueError(f"max_chunk_nnz must be positive, got {max_chunk_nnz}")
    idx_c = _as_c_int32_2d(idx)
    n_cells, w = idx_c.shape
    if n_cells == 0 or w == 0:
        return np.zeros(n_cells + 1, dtype=np.int64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    lib = _EXT.load(cache_dir=cache_dir)
    rev = np.empty((n_cells, w), dtype=_rev_dtype(w))
    indptr = np.empty(n_cells + 1, dtype=np.int64)
    idx_ptr, indptr_ptr = idx_c.ctypes.data_as(I32_P), indptr.ctypes.data_as(I64_P)
    check_status(
        lib.palette_csr_pass1(n_cells, w, idx_ptr, rev.ctypes.data, rev.itemsize, indptr_ptr, tile_bytes),
        "csr_pass1",
    )
    nnz = int(indptr[-1])
    if nnz == 0 or n_cells * w <= min_elems:
        indices = np.empty(nnz, dtype=np.int32)
        data = np.empty(nnz, dtype=np.float32)
        rc2 = lib.palette_csr_pass2(
            n_cells,
            w,
            idx_ptr,
            rev.ctypes.data,
            rev.itemsize,
            indptr_ptr,
            indices.ctypes.data_as(I32_P),
            data.ctypes.data_as(F32_P),
        )
        del rev
        check_status(rc2, "csr_pass2")
        return indptr, indices, data

    target_dir = resolve_scratch_dir(scratch_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=target_dir) as idx_f, tempfile.TemporaryFile(dir=target_dir) as dat_f:
        rc2 = lib.palette_csr_pass2_fds(
            n_cells,
            w,
            idx_ptr,
            rev.ctypes.data,
            rev.itemsize,
            indptr_ptr,
            idx_f.fileno(),
            dat_f.fileno(),
            chunk_nnz,
        )
        del rev
        check_status(rc2, "csr_pass2_fds")
        indices = np.memmap(idx_f, dtype=np.int32, mode="r", shape=(nnz,))
        data = np.memmap(dat_f, dtype=np.float32, mode="r", shape=(nnz,))
    return indptr, indices, data


__all__ = [
    "COMPILE_FLAGS",
    "DEFAULT_CSR_CHUNK_MAX_NNZ",
    "DEFAULT_CSR_MMAP_MIN_ELEMS",
    "DEFAULT_REVERSE_RANK_TILE_BYTES",
    "build_rank_weight_csr",
    "ensure_localsearch_so",
    "localsearch_swap",
    "resolve_scratch_dir",
    "reverse_ranks",
]
