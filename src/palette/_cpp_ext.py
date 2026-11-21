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

"""Process-safe on-demand compilation, loading, and ctypes helpers shared by the JIT C++ extensions."""

from __future__ import annotations

import ctypes
import fcntl
import functools
import getpass
import hashlib
import os
import subprocess
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

OPENMP_FLAGS: tuple[str, ...] = ("-O3", "-std=c++17", "-fopenmp", "-fPIC", "-shared")
# Disabling fast-math and FMA contraction keeps every float32 rounding step bit-identical to NumPy.
FP_EXACT_OPENMP_FLAGS: tuple[str, ...] = (
    "-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-fopenmp", "-fPIC", "-shared",
)

F32_P = ctypes.POINTER(ctypes.c_float)
U8_P = ctypes.POINTER(ctypes.c_uint8)
I16_P = ctypes.POINTER(ctypes.c_int16)
I32_P = ctypes.POINTER(ctypes.c_int32)
I64_P = ctypes.POINTER(ctypes.c_int64)
VOID_P = ctypes.c_void_p


def default_cache_dir() -> Path:
    return Path(tempfile.gettempdir()) / f"{getpass.getuser()}-palette-ext"


@functools.lru_cache(maxsize=8)
def compiler_version(cxx: str) -> str:
    proc = subprocess.run([cxx, "--version"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"failed to query C++ compiler {cxx!r}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def as_c(arr: Any, dtype: type | np.dtype) -> np.ndarray:
    """Return ``arr`` itself when already C-contiguous ``dtype``, else a contiguous converted copy."""
    dt = np.dtype(dtype)
    if isinstance(arr, np.ndarray) and arr.dtype == dt and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=dt)


def opt_ptr(arr: Any | None, dtype: type | np.dtype, ptr_type: Any) -> tuple[np.ndarray | None, Any]:
    """Return ``(keep_alive, pointer)`` for an optional array, with a NULL pointer for ``None``."""
    if arr is None:
        return None, ctypes.cast(0, ptr_type)
    c = as_c(arr, dtype)
    return c, c.ctypes.data_as(ptr_type)


def check_status(rc: int, kernel_name: str) -> None:
    if rc == -1:
        raise MemoryError(f"{kernel_name} C++ kernel ran out of memory")
    if rc == -3:
        raise ValueError(f"invalid inputs to {kernel_name} C++ kernel")
    if rc == -4:
        raise OSError(f"{kernel_name} C++ kernel temporary file I/O failed")
    if rc != 0:
        raise RuntimeError(f"{kernel_name} C++ kernel failed with status {rc}")


class CppExtension:
    """One C++ source compiled on demand into ``{name}_{sha256[:16]}.so`` and bound via ctypes.

    ``signatures`` maps each exported ``int``-returning C symbol to its ``argtypes``. The digest covers
    ``src_bytes + "\\0" + compiler_version + "\\0" + flags``, so edits never reuse a stale ``.so``.
    """

    def __init__(self, name: str, src_path: Path, flags: tuple[str, ...], signatures: Mapping[str, Sequence[Any]]):
        self.name, self.src_path, self.flags, self.signatures = name, src_path, flags, signatures
        self._lib: ctypes.CDLL | None = None
        self._lock = threading.Lock()

    def ensure_so(self, *, cache_dir: Path | None = None, cxx: str = "g++") -> Path:
        """Compile the source if missing and return the cached shared-object path.

        Invariant: guarded by ``fcntl.flock`` and installed via same-directory ``os.replace`` so
        concurrent worker processes never observe a partially linked ``.so`` or collide on output paths.
        """
        hasher = hashlib.sha256(self.src_path.read_bytes())
        for part in (compiler_version(cxx), " ".join(self.flags)):
            hasher.update(b"\x00" + part.encode("utf-8"))
        stem = f"{self.name}_{hasher.hexdigest()[:16]}"
        target_dir = default_cache_dir() if cache_dir is None else Path(cache_dir)
        so_path = target_dir / f"{stem}.so"
        if so_path.is_file():
            return so_path
        target_dir.mkdir(parents=True, exist_ok=True)
        with (target_dir / f"{stem}.lock").open("a+b") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if so_path.is_file():
                    return so_path
                fd, tmp_name = tempfile.mkstemp(prefix=f".{stem}_", suffix=".so.tmp", dir=target_dir)
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    proc = subprocess.run(
                        [cxx, *self.flags, str(self.src_path), "-o", str(tmp_path)],
                        capture_output=True, text=True, check=False,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"failed to compile {self.src_path} (exit {proc.returncode}):\n{proc.stderr.strip()}"
                        )
                    os.replace(tmp_path, so_path)
                finally:
                    tmp_path.unlink(missing_ok=True)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        return so_path

    def _open(self, so_path: Path) -> ctypes.CDLL:
        lib = ctypes.CDLL(str(so_path))
        for fn_name, argtypes in self.signatures.items():
            fn = getattr(lib, fn_name)
            fn.argtypes, fn.restype = list(argtypes), ctypes.c_int
        return lib

    def load(self, *, cache_dir: Path | None = None) -> ctypes.CDLL:
        """Compile (if needed) and load the library; the default cache dir yields a process-wide singleton."""
        if cache_dir is not None:
            return self._open(self.ensure_so(cache_dir=cache_dir))
        if self._lib is None:
            with self._lock:
                if self._lib is None:
                    self._lib = self._open(self.ensure_so())
        return self._lib
