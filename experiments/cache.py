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

"""In-memory and optional on-disk stage/point cache with atomic persistence and resume support."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

import palette.clustering as pal_clustering
from palette.clustering import ClusterLayout, build_clusters
from palette.config import DType, IndexConfig
from palette.math import BATCH_SIZE
from palette.prepare import PrefixRangeDocIds
from palette.representations.base import sample_rows
from palette.representations.pq import Int8Tables, fit_pq, pq_encode
from palette.storage import write_json

_EVAL_FP_CHUNK = 65_536
_PLAIN_JSON_SCALARS = (str, int, float, bool, type(None))


def array_fingerprint(arr: np.ndarray) -> str:
    """Compute a fast deterministic SHA-256 fingerprint of an array's shape, dtype, and boundary rows.

    Invariant: returns a 16-hex-character digest sensitive to shape, dtype, and content without full-array copies.
    """
    a = np.asarray(arr)
    hasher = hashlib.sha256()
    hasher.update(f"{a.shape}:{a.dtype}:".encode())
    if a.size > 0:
        indices = {0, len(a) // 2, len(a) - 1}
        for idx in sorted(indices):
            hasher.update(np.ascontiguousarray(a[idx]).tobytes())
    return hasher.hexdigest()[:16]


def _is_plain_qrels_dict(obj: Any) -> bool:
    if type(obj) is not dict:
        return False
    for k, v in obj.items():
        if type(k) is not str or type(v) is not dict:
            return False
        for ik, iv in v.items():
            if type(ik) is not str or type(iv) not in _PLAIN_JSON_SCALARS:
                return False
    return True


def _hash_str_sequence(hasher: Any, seq: Sequence[str]) -> None:
    n = len(seq)
    hasher.update(f":{n}:".encode())
    if n == 0:
        return
    if isinstance(seq, PrefixRangeDocIds):
        p = seq.prefix
        sep = "\x00" + p
        for start in range(0, n, _EVAL_FP_CHUNK):
            stop = min(start + _EVAL_FP_CHUNK, n)
            joined = p + sep.join(map(str, range(start, stop))) + "\x00"
            hasher.update(joined.encode("utf-8"))
        return
    if isinstance(seq, (list, tuple)):
        for start in range(0, n, _EVAL_FP_CHUNK):
            chunk = seq[start : start + _EVAL_FP_CHUNK]
            hasher.update(("\x00".join(chunk) + "\x00").encode("utf-8"))
        return
    buf: list[str] = []
    for item in seq:
        buf.append(item)
        if len(buf) == _EVAL_FP_CHUNK:
            hasher.update(("\x00".join(buf) + "\x00").encode("utf-8"))
            buf.clear()
    if buf:
        hasher.update(("\x00".join(buf) + "\x00").encode("utf-8"))


def eval_fingerprint(
    qrels: Mapping[str, Any], docs: Sequence[str], qids: Sequence[str]
) -> str:
    """Compute a deterministic SHA-256 fingerprint of ``(qrels, docs, qids)`` once per sweep.

    Invariant: returns a 16-hex-character digest sensitive to ``qrels``, ``docs``, and ``qids``.
    """
    hasher = hashlib.sha256()
    norm_qrels = qrels if _is_plain_qrels_dict(qrels) else _normalize_key(qrels)
    hasher.update(
        json.dumps(norm_qrels, sort_keys=True, separators=(",", ":")).encode()
    )
    _hash_str_sequence(hasher, docs)
    _hash_str_sequence(hasher, qids)
    return hasher.hexdigest()[:16]


def _normalize_key(obj: Any) -> Any:
    if type(obj) in _PLAIN_JSON_SCALARS:
        return obj
    if type(obj) is dict and _is_plain_qrels_dict(obj):
        return {k: dict(sorted(v.items())) for k, v in sorted(obj.items())}
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": array_fingerprint(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_normalize_key(x) for x in obj]
    if isinstance(obj, Mapping):
        return {
            (k if type(k) is str else str(k)): _normalize_key(v)
            for k, v in sorted(
                obj.items(), key=lambda kv: kv[0] if type(kv[0]) is str else str(kv[0])
            )
        }
    if isinstance(obj, (set, frozenset)):
        return sorted(_normalize_key(x) for x in obj)
    return obj


PQFit = tuple[np.ndarray, np.ndarray | None, np.ndarray | None, Int8Tables | None]
_LAYOUT_FIELDS = ("cells", "n_members", "centroids")


def _load_npz(path: Path, names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:  # each member read is already a fresh array
        return {name: data[name] for name in (names or data.files)}


class StageCache:
    """In-memory and optional on-disk stage/point cache with atomic writes and resume support.

    Invariant: identical keys return identical cached objects; on-disk writes use temporary files + ``os.replace``.
    """

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self._mem: dict[tuple[str, str], Any] = {}

    def _slug(self, kind: str, key: Any) -> str:
        payload = json.dumps(
            _normalize_key(key), sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256(f"{kind}:{payload}".encode()).hexdigest()[:20]
        return f"{kind}_{digest}"

    @staticmethod
    def _atomic_write(target: Path, suffix: str, writer: Callable[[Path], None]) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.stem}_", suffix=suffix, dir=target.parent
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            writer(tmp_path)
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _get_or_build(self, subdir: str, kind: str, key: Any, ext: str, build_fn: Callable[[], Any],
                      read: Callable[[Path], Any], write: Callable[[Path, Any], None], *, memo: bool = True) -> Any:
        """Return the ``kind`` entry ``key`` from memory, ``<cache_dir>/<subdir>/<slug>.<ext>``, or ``build_fn()``.

        Invariant: a build is persisted via ``_atomic_write`` (when on disk) and memoized unless ``memo=False``.
        """
        slug = self._slug(kind, key)
        mem_key = (kind, slug)
        if mem_key in self._mem:
            return self._mem[mem_key]
        path = None if self.cache_dir is None else self.cache_dir / subdir / f"{slug}.{ext}"
        if path is not None and path.is_file():
            value = read(path)
        else:
            value = build_fn()
            if path is not None:
                self._atomic_write(path, f".{ext}", lambda tmp: write(tmp, value))
        if memo:
            self._mem[mem_key] = value
        return value

    def layout(self, key: Any, build_fn: Callable[[], ClusterLayout]) -> ClusterLayout:
        """Return a cached or newly built uncolored ``ClusterLayout`` (persisted under ``layouts/*.npz``).

        Invariant: entries hold exactly ``cells`` / ``n_members`` / ``centroids``; colors live in ``colors/*.npy``
        (see ``cluster_layout``), so ``build_fn`` must return ``colors=None``.
        """
        def _build() -> ClusterLayout:
            layout = build_fn()
            if layout.colors is not None:
                raise ValueError("StageCache.layout stores uncolored layouts only")
            return layout

        return self._get_or_build(
            "layouts", "layout", key, "npz", _build, lambda path: ClusterLayout(**_load_npz(path, _LAYOUT_FIELDS)),
            lambda tmp, layout: np.savez(tmp, **{name: getattr(layout, name) for name in _LAYOUT_FIELDS}),
        )  # fmt: skip

    @staticmethod
    def _cluster_layout_keys(
        n_rows: int, x_fp: str, config: IndexConfig, kmeans_train_size: int | None
    ) -> tuple[int, int, tuple, tuple, tuple]:
        """Return ``(n_cells, n_train, kmeans_key, base_key, colors_key)`` used by ``cluster_layout``."""
        n_cells = min(config.n_clusters, n_rows)
        n_train = min(max(kmeans_train_size or n_rows, n_cells), n_rows)
        tag = (n_train,) if n_train < n_rows else ()
        cfg = config
        kmeans = ("kmeans_centroids", x_fp, n_cells, cfg.seed, *tag)
        base = ("base_layout", x_fp, cfg.n_clusters, cfg.max_cluster_size, cfg.metric, cfg.seed, *tag)
        colors = ("layout_colors", x_fp, cfg.n_clusters, cfg.max_cluster_size, cfg.resolved_num_colors, cfg.coloring,
                  cfg.metric, cfg.seed, *tag)  # fmt: skip
        return n_cells, n_train, kmeans, base, colors

    def _path(self, subdir: str, kind: str, key: Any, ext: str) -> Path | None:
        """On-disk path of the ``kind`` entry ``key`` (``<cache_dir>/<subdir>/<slug>.<ext>``); ``None`` in memory only."""
        return None if self.cache_dir is None else self.cache_dir / subdir / f"{self._slug(kind, key)}.{ext}"

    def has_arrays(self, key: Any, *, subdir: str) -> bool:
        """Return whether ``cache_dir`` holds the ``arrays(key, ..., subdir=subdir)`` entry (``False`` in memory only)."""
        path = self._path(subdir, subdir, key, "npz")
        return path is not None and path.is_file()

    def has_cluster_layout(
        self, n_rows: int, x_fp: str, config: IndexConfig, *, kmeans_train_size: int | None = None
    ) -> bool:
        """Return whether ``cache_dir`` holds the colors, base layout, or K-means fit ``cluster_layout`` reads.

        Invariant: ``False`` for an in-memory cache (``cache_dir is None``).
        """
        if self.cache_dir is None:
            return False
        _, _, kmeans, base, colors = self._cluster_layout_keys(n_rows, x_fp, config, kmeans_train_size)
        paths = (("colors", "colors", colors, "npy"), ("layouts", "layout", base, "npz"),
                 ("centroids", "centroids", kmeans, "npy"))  # fmt: skip
        return any(self._path(sub, kind, key, ext).is_file() for sub, kind, key, ext in paths)  # type: ignore[union-attr]

    def cluster_layout(
        self,
        x: np.ndarray,
        x_fp: str,
        config: IndexConfig,
        *,
        batch_size: int = BATCH_SIZE,
        kmeans_train_size: int | None = None,
    ) -> ClusterLayout:
        """Return cached uncolored or colored ``ClusterLayout``, reusing the uncolored base layout across colorings.

        Invariant: caches ``('base_layout', x_fp, K, H, metric, seed)`` and, when ``config.coloring != 'off'``, only
        the ``(K,)`` colors under ``('layout_colors', x_fp, K, H, P, coloring, metric, seed)``; a colored layout is the
        base layout's ``cells`` / ``n_members`` / ``centroids`` (shared, not copied) plus those colors. K-means fits
        ``sample_rows(x, n_train, seed)`` with ``n_train = clamp(kmeans_train_size or N, K, N)`` (all of x by default);
        every key gains ``n_train`` only when ``n_train < N``. ``config.train_size`` does not affect K-means.
        """
        n_cells, n_train, kmeans_key, base_key, colors_key = self._cluster_layout_keys(
            len(x), x_fp, config, kmeans_train_size
        )

        def _build_base() -> ClusterLayout:
            pal_clustering._check_capacity(n_cells, config.max_cluster_size, len(x))
            init_c = self.array(
                kmeans_key,
                lambda: pal_clustering.kmeans_fit(
                    np.ascontiguousarray(sample_rows(x, n_train, config.seed), dtype=np.float32),
                    n_cells,
                    batch_size=batch_size,
                    seed=config.seed,
                )[1],
                subdir="centroids",
            )
            return build_clusters(
                x,
                replace(config, n_probe=1, coloring="off", num_colors=None),
                batch_size=batch_size,
                initial_centroids=init_c,
                scratch_dir=self.cache_dir,
            )

        base_layout = self.layout(base_key, _build_base)
        if config.coloring == "off":
            return base_layout
        colors = self.array(
            colors_key,
            lambda: build_clusters(
                x, config, batch_size=batch_size, base_layout=base_layout, scratch_dir=self.cache_dir
            ).colors,
            subdir="colors",
        )
        return replace(base_layout, colors=colors)

    def _write_codes_mmap(self, codes_path: Path, codes: np.ndarray) -> np.ndarray:
        try:
            self._atomic_write(
                codes_path,
                ".npy",
                lambda tmp: np.save(tmp, codes, allow_pickle=False),
            )
            return np.load(codes_path, mmap_mode="r", allow_pickle=False)
        except OSError:
            return codes

    def pq(self, key: Any, build_fn: Callable[[], PQFit]) -> PQFit:
        """Return cached or newly fitted ``(codebooks, projection, codes, int8_tables)`` (persisted under ``pq/*.npz``
        with an uncompressed ``pq/*.codes.npy`` read-only ``mmap`` sidecar when ``codes`` is present)."""
        slug = self._slug("pq", key)
        mem_key = ("pq", slug)
        if mem_key in self._mem:
            return self._mem[mem_key]
        if self.cache_dir is not None:
            path = self.cache_dir / "pq" / f"{slug}.npz"
            codes_path = self.cache_dir / "pq" / f"{slug}.codes.npy"
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    if codes_path.is_file():
                        codes: np.ndarray | None = np.load(
                            codes_path, mmap_mode="r", allow_pickle=False
                        )
                    elif "codes" in data.files:
                        codes = self._write_codes_mmap(codes_path, data["codes"])
                    else:
                        codes = None
                    if "codebook_means" in data.files:
                        tables = Int8Tables.from_dict(data)
                        books, proj = tables.dequantize()
                        loaded = (books, proj, codes, tables)
                    else:
                        loaded = (
                            data["codebooks"],
                            data["projection"]
                            if "projection" in data.files
                            else None,
                            codes,
                            None,
                        )
                self._mem[mem_key] = loaded
                return loaded
        codebooks, projection, codes, int8_tables = build_fn()
        if self.cache_dir is not None:
            path = self.cache_dir / "pq" / f"{slug}.npz"
            codes_path = self.cache_dir / "pq" / f"{slug}.codes.npy"
            if int8_tables is not None:
                arrays = int8_tables.to_dict()
            else:
                arrays = {"codebooks": codebooks}
                if projection is not None:
                    arrays["projection"] = projection
            if codes is not None:
                arrays["codes"] = codes
            self._atomic_write(path, ".npz", lambda tmp: np.savez(tmp, **arrays))
            if codes is not None:
                codes = self._write_codes_mmap(codes_path, codes)
        built = (codebooks, projection, codes, int8_tables)
        self._mem[mem_key] = built
        return built

    def fit_pq_cached(
        self, x: np.ndarray, x_fp: str, m_subvectors: int, n_bits: int = 8, *, opq_dim: int | None, dtype: DType,
        train_size: int | None, seed: int, batch_size: int = BATCH_SIZE, encode_corpus: bool = True,
        kind_tag: str = "rep_pq", build_fn: Callable[[], PQFit] | None = None,
    ) -> PQFit:
        """Return ``pq((kind_tag, x_fp, M, n_bits, opq_dim, dtype, eff_train, seed), ...)`` for the corpus ``x``.

        Invariant: ``eff_train = int(train_size or len(x))``; a miss runs ``build_fn`` or else ``fit_pq(x, ...,
        train_size=eff_train, return_int8=True)`` plus (when ``encode_corpus``) ``pq_encode(x, ...)``.
        """
        eff_train = int(train_size or len(x))

        def _fit() -> PQFit:
            books, proj, tables = fit_pq(x, m_subvectors, n_bits, opq_dim=opq_dim, train_size=eff_train, dtype=dtype,
                                         batch_size=batch_size, seed=seed, return_int8=True)  # type: ignore[misc]
            codes = pq_encode(x, books, projection=proj, n_bits=n_bits, batch_size=batch_size) if encode_corpus else None
            return books, proj, codes, tables  # fmt: skip

        return self.pq((kind_tag, x_fp, m_subvectors, n_bits, opq_dim, dtype, eff_train, seed), build_fn or _fit)

    def array(
        self,
        key: Any,
        build_fn: Callable[[], np.ndarray],
        *,
        subdir: str = "arrays",
    ) -> np.ndarray:
        """Return cached or newly computed ``np.ndarray`` (persisted under ``<subdir>/*.npy``)."""
        kind = "array" if subdir == "arrays" else subdir
        return self._get_or_build(
            subdir, kind, key, "npy", lambda: np.asarray(build_fn()), lambda path: np.load(path, allow_pickle=False),
            lambda tmp, arr: np.save(tmp, arr, allow_pickle=False),
        )  # fmt: skip

    def arrays(
        self, key: Any, build_fn: Callable[[], Mapping[str, np.ndarray]], *, subdir: str, memo: bool = True
    ) -> dict[str, np.ndarray]:
        """Return a cached or newly computed ``{name: np.ndarray}`` bundle (persisted under ``<subdir>/*.npz``).

        Invariant: a hit returns arrays bit-identical (values, dtype, shape) to the ones ``build_fn`` returned;
        ``memo=False`` keeps large one-shot bundles out of the in-memory cache (disk only).
        """
        bundle = self._get_or_build(
            subdir, subdir, key, "npz", lambda: {name: np.asarray(arr) for name, arr in build_fn().items()},
            _load_npz, lambda tmp, b: np.savez(tmp, **b), memo=memo,
        )  # fmt: skip
        return dict(bundle)

    def release(self) -> None:
        """Drop every in-memory entry (layouts, PQ fits, arrays, points); on-disk entries stay and reload on demand."""
        self._mem.clear()
        pal_clustering._clear_color_caches()

    def release_if_disk(self) -> None:
        """``release()`` + ``gc.collect()`` when entries can reload from ``cache_dir`` (no-op in memory only)."""
        if self.cache_dir is not None:
            self.release()
            gc.collect()

    def has_point(self, key: Any) -> bool:
        """Return whether ``point(key, ...)`` would return a stored entry (memoized, or under ``points/*.json``)."""
        if ("point", self._slug("point", key)) in self._mem:
            return True
        path = self._path("points", "point", key, "json")
        return path is not None and path.is_file()

    def point(self, key: Any, build_fn: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
        """Return cached or newly evaluated point dictionary (persisted under ``points/*.json``)."""
        point = self._get_or_build(
            "points", "point", key, "json", lambda: dict(build_fn()),
            lambda path: json.loads(path.read_text(encoding="utf-8")), write_json,
        )  # fmt: skip
        return dict(point)


def resolve_cache_dir(
    output_dir: str | Path | None, cache_dir: str | Path | None
) -> Path | None:
    """Resolve explicit ``cache_dir`` or default to ``Path(output_dir) / 'cache'`` when ``output_dir`` is set.

    Invariant: returns ``None`` iff both ``output_dir`` and ``cache_dir`` are ``None``.
    """
    if cache_dir is not None:
        return Path(cache_dir)
    if output_dir is not None:
        return Path(output_dir) / "cache"
    return None


__all__ = [
    "StageCache",
    "array_fingerprint",
    "eval_fingerprint",
    "resolve_cache_dir",
]
