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

"""Palette on-disk index representation, validation, saving, and loading."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from palette.config import IndexConfig
from palette.embedder import embed_queries
from palette.representations.pq import Int8Tables

CONFIG_FILE = "config.json"
MANIFEST_FILE = "manifest.json"
INDEX_SIDECARS = ("doc_ids.json", "qrels.json", "query_ids.json", "query_vectors.npy", "queries.json", "ground_truth.npy")


@dataclass(frozen=True, slots=True)
class Index:
    """In-memory or memory-mapped Palette index.

    Invariant: ``cells`` has shape ``(K, H_eff)`` int32 with ``H_eff = min(H, N)``,
    ``n_members`` marks where nearest-neighbor padding starts in each cell,
    ``codebooks`` / ``projection`` match ``config.numpy_dtype``, and ``int8_tables``
    carries the quantized ``int8`` tables plus ``float32`` means/scales when ``config.dtype == 'int8'``.
    """

    config: IndexConfig
    cells: np.ndarray
    n_members: np.ndarray
    centroids: np.ndarray
    centroid_codes: np.ndarray
    codes: np.ndarray
    codebooks: np.ndarray
    projection: np.ndarray | None = None
    colors: np.ndarray | None = None
    int8_tables: Int8Tables | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.config, IndexConfig)
            and self.config.dtype == "int8"
            and self.int8_tables is None
            and isinstance(self.codebooks, np.ndarray)
            and self.codebooks.dtype == np.float32
            and (
                self.projection is None
                or (
                    isinstance(self.projection, np.ndarray)
                    and self.projection.dtype == np.float32
                )
            )
        ):
            tables = Int8Tables.quantize(self.codebooks, self.projection)
            books, proj = tables.dequantize()
            object.__setattr__(self, "int8_tables", tables)
            object.__setattr__(self, "codebooks", books)
            object.__setattr__(self, "projection", proj)

    @property
    def n_cells(self) -> int:
        """Number of IVF cells ``K``."""
        return int(self.cells.shape[0])

    @property
    def h_eff(self) -> int:
        """Effective padded width ``min(H, N)`` per cell."""
        return int(self.cells.shape[1])

    @property
    def p_eff(self) -> int:
        """Cells probed per query ``P``: ``min(num_colors, K)`` when colored, else ``min(n_probe, K)``."""
        return min(self.config.resolved_num_colors or self.config.n_probe, self.n_cells)

    @property
    def n_docs(self) -> int:
        """Total number of corpus documents ``N``."""
        return int(self.codes.shape[0])

    @property
    def dim(self) -> int:
        """Raw embedding dimension ``D``."""
        return int(self.centroids.shape[1])


def sha256_file(path: str | Path) -> str:
    """Compute the lowercase hex SHA-256 digest of ``path`` in 1 MiB chunks.

    Invariant: deterministic 64-character hex digest of raw file bytes without loading the whole file at once.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(
    path: str | Path,
    value: object,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
) -> Path:
    """Write ``value`` to ``path`` as UTF-8 JSON with a trailing newline, creating parent directories.

    Invariant: non-ASCII is kept verbatim and NaN/inf are rejected (``allow_nan=False``).
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=indent, sort_keys=sort_keys, ensure_ascii=False, allow_nan=False)
    target.write_text(text + "\n", encoding="utf-8")
    return target


@contextmanager
def staged_dir(out: str | Path) -> Iterator[Path]:
    """Yield a fresh staging directory next to ``out``; on clean exit swap it into place as ``out``.

    Invariant: ``out`` must be absent or an empty directory (callers check before doing work);
    on any exception the staging directory is removed and ``out`` is left untouched.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        yield staging
        if out.exists():
            out.rmdir()
        staging.replace(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def ensure_empty_output_dir(out: str | Path, what: str = "existing output directory") -> Path:
    """Return ``Path(out)``, raising ``FileExistsError`` if it is a file or a non-empty directory."""
    path = Path(out)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"refusing to overwrite {what}: {path}")
    return path


def link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink ``src`` to ``dst``, falling back to a metadata-preserving copy across filesystems."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def link_index_sidecars(inputs_dir: Path, staging: Path) -> None:
    """Link the prepared ``INDEX_SIDECARS`` present in ``inputs_dir`` plus ``inputs_manifest.json`` into ``staging``."""
    for name in INDEX_SIDECARS:
        if (inputs_dir / name).is_file():
            link_or_copy(inputs_dir / name, staging / name)
    link_or_copy(inputs_dir / "manifest.json", staging / "inputs_manifest.json")


def load_doc_ids(directory: str | Path, n_docs: int) -> list[str]:
    """Load ``doc_ids.json`` from ``directory`` when present, else default to ``['0', ..., str(n_docs - 1)]``.

    Invariant: returns a list of ``n_docs`` string document identifiers.
    """
    doc_ids_path = Path(directory) / "doc_ids.json"
    if doc_ids_path.exists():
        return [str(d) for d in json.loads(doc_ids_path.read_text(encoding="utf-8"))]
    return [str(i) for i in range(n_docs)]


def load_query_sidecars(
    directory: str | Path,
) -> tuple[list[str], np.ndarray | None, dict[str, str] | None]:
    """Load stored query sidecars from ``directory`` (``query_vectors.npy``, ``query_ids.json``, and ``queries.json``).

    Invariant: returns ``(query_ids, query_vectors_mmap, queries_map)`` when ``query_vectors.npy`` and
    ``query_ids.json`` exist (with ``queries_map`` also loaded when ``queries.json`` exists),
    ``(query_ids, None, queries_map)`` when only ``queries.json`` exists, or ``([], None, None)``
    when neither sidecar is present.
    """
    path = Path(directory)
    queries_path = path / "queries.json"
    queries_map = (
        {
            str(k): str(v)
            for k, v in json.loads(queries_path.read_text(encoding="utf-8")).items()
        }
        if queries_path.exists()
        else None
    )
    if (path / "query_vectors.npy").exists() and (path / "query_ids.json").exists():
        qids = [str(q) for q in json.loads((path / "query_ids.json").read_text(encoding="utf-8"))]
        qvecs = np.load(path / "query_vectors.npy", mmap_mode="r", allow_pickle=False)
        return qids, qvecs, queries_map
    if queries_map is not None:
        return list(queries_map.keys()), None, queries_map
    return [], None, None


def load_query_batch(
    directory: str | Path, encoder: str, *, normalize: bool, batch_size: int
) -> tuple[list[str], np.ndarray]:
    """Return stored ``(query_ids, float32 query vectors)``, embedding ``queries.json`` when no vectors are stored."""
    query_ids, qvecs, queries_map = load_query_sidecars(directory)
    if qvecs is not None:
        return query_ids, np.asarray(qvecs, dtype=np.float32)
    if queries_map is None:
        raise FileNotFoundError(Path(directory) / "query_vectors.npy")
    return query_ids, embed_queries(
        [queries_map[qid] for qid in query_ids], encoder, normalize=normalize, batch_size=batch_size
    )


def validate(index: Index) -> None:
    """Validate all Palette index array shapes, dtypes, and value bounds on ``index``.

    Invariant: raises ``ValueError`` on any schema or bound violation; returns ``None``
    when ``index`` satisfies every structural invariant.
    """
    if not isinstance(index.config, IndexConfig):
        raise ValueError("index.config must be an IndexConfig")  # noqa: TRY004
    cfg = index.config

    if index.centroids.ndim != 2 or index.centroids.dtype != np.float32 or len(index.centroids) < 1:
        raise ValueError("centroids must be a non-empty 2D float32 array")
    if not np.isfinite(index.centroids).all():
        raise ValueError("centroids must contain only finite values")
    k, raw_dim = index.centroids.shape

    if index.codes.ndim != 2 or len(index.codes) < 1 or index.codes.shape[1] != cfg.m_subvectors:
        raise ValueError("codes must have shape (N, m_subvectors) with N >= 1")
    n_docs = len(index.codes)
    h_eff = min(cfg.max_cluster_size, n_docs)

    if index.cells.dtype != np.int32 or index.cells.shape != (k, h_eff):
        raise ValueError(f"cells must be int32 with shape ({k}, {h_eff})")
    if int(index.cells.min()) < 0 or int(index.cells.max()) >= n_docs:
        raise ValueError("cells contain a document position outside [0, N)")

    if index.n_members.dtype != np.int32 or index.n_members.shape != (k,):
        raise ValueError(f"n_members must be int32 with shape ({k},)")
    if int(index.n_members.min()) < 0 or int(index.n_members.max()) > h_eff:
        raise ValueError("n_members must lie in [0, H_eff]")

    expected_float = cfg.numpy_dtype
    width = raw_dim if cfg.opq_dim is None else cfg.opq_dim
    d_sub = math.ceil(width / cfg.m_subvectors)
    if (
        index.codebooks.ndim != 3
        or index.codebooks.dtype != expected_float
        or index.codebooks.shape[0] != cfg.m_subvectors
        or not (1 <= index.codebooks.shape[1] <= (1 << cfg.n_bits))
        or index.codebooks.shape[2] != d_sub
    ):
        raise ValueError("codebooks shape or dtype does not match config")
    if not np.isfinite(index.codebooks).all():
        raise ValueError("codebooks must be finite")

    n_codewords = index.codebooks.shape[1]
    code_dtype = np.dtype(np.uint8 if cfg.n_bits <= 8 else np.uint16)
    if index.codes.dtype != code_dtype or int(index.codes.max()) >= n_codewords:
        raise ValueError("codes dtype or codeword range is invalid")
    if (
        index.centroid_codes.dtype != code_dtype
        or index.centroid_codes.shape != (k, cfg.m_subvectors)
        or int(index.centroid_codes.max()) >= n_codewords
    ):
        raise ValueError("centroid_codes shape, dtype, or codeword range is invalid")

    if cfg.opq_dim is None:
        if index.projection is not None:
            raise ValueError("projection must be None when opq_dim is None")
    else:
        if (
            index.projection is None
            or index.projection.dtype != expected_float
            or index.projection.shape != (cfg.opq_dim, raw_dim)
            or not np.isfinite(index.projection).all()
        ):
            raise ValueError("projection shape, dtype, or finiteness does not match opq_dim")

    if cfg.coloring == "off":
        if index.colors is not None:
            raise ValueError("colors must be None when coloring is 'off'")
    else:
        if index.colors is None or index.colors.dtype != np.int32 or index.colors.shape != (k,):
            raise ValueError(f"colors must be int32 with shape ({k},) when coloring is enabled")
        n_colors = index.p_eff
        if int(index.colors.min()) < 0 or int(index.colors.max()) >= n_colors:
            raise ValueError("colors contain a label outside [0, num_colors)")
        if len(np.unique(index.colors)) != n_colors:
            raise ValueError("colors must use every label in [0, num_colors)")

    if cfg.dtype == "int8":
        if index.int8_tables is None:
            raise ValueError("int8_tables must be provided when dtype is 'int8'")
        deq_cb, deq_proj = index.int8_tables.dequantize()
        if not np.array_equal(deq_cb, index.codebooks):
            raise ValueError("int8_tables.codebooks does not match codebooks")
        if cfg.opq_dim is None:
            if (
                index.int8_tables.projection is not None
                or index.int8_tables.projection_scales is not None
            ):
                raise ValueError(
                    "int8_tables.projection must be None when opq_dim is None"
                )
        elif deq_proj is None or not np.array_equal(deq_proj, index.projection):
            raise ValueError(
                "int8_tables.projection does not match projection"
            )
    elif index.int8_tables is not None:
        raise ValueError("int8_tables must be None when dtype is not 'int8'")


def _expected_arrays(index: Index) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "cells": index.cells,
        "n_members": index.n_members,
        "centroids": index.centroids,
        "centroid_codes": index.centroid_codes,
        "codes": index.codes,
    }
    if index.config.dtype == "int8":
        assert index.int8_tables is not None
        arrays.update(index.int8_tables.to_dict())
    else:
        arrays["codebooks"] = index.codebooks
        if index.projection is not None:
            arrays["projection"] = index.projection
    if index.colors is not None:
        arrays["colors"] = index.colors
    return arrays


def save(directory: str | Path, index: Index) -> None:
    """Validate and atomically write ``index`` to ``directory``.

    Invariant: writes all ``.npy`` arrays, ``config.json``, and ``manifest.json``
    with shapes, dtypes, and SHA-256 digests; refuses to overwrite an existing manifest.
    """
    validate(index)
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    manifest_path = path / MANIFEST_FILE
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing index manifest: {manifest_path}")

    config_path = path / CONFIG_FILE
    index.config.to_json(config_path)

    descriptors: dict[str, dict[str, object]] = {}
    for name, array in _expected_arrays(index).items():
        file_name = f"{name}.npy"
        file_path = path / file_name
        if file_path.exists():
            raise FileExistsError(f"refusing to overwrite existing array: {file_path}")
        contig = np.ascontiguousarray(array)
        np.save(file_path, contig, allow_pickle=False)
        descriptors[name] = {
            "file": file_name,
            "dtype": contig.dtype.str,
            "shape": list(contig.shape),
            "sha256": sha256_file(file_path),
        }

    manifest = {
        "config_file": CONFIG_FILE,
        "config_sha256": sha256_file(config_path),
        "arrays": descriptors,
    }
    tmp_manifest = path / f".{MANIFEST_FILE}.tmp"
    write_json(tmp_manifest, manifest, sort_keys=True)
    os.replace(tmp_manifest, manifest_path)


def load(directory: str | Path, *, mmap: bool = True) -> Index:
    """Load and validate a Palette index from ``directory``.

    Invariant: verifies file names, shapes, dtypes, and SHA-256 digests against
    ``manifest.json`` before returning a validated ``Index``.
    """
    path = Path(directory)
    manifest_path = path / MANIFEST_FILE
    if not manifest_path.exists():
        raise FileNotFoundError(f"index manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")  # noqa: TRY004

    config_file = manifest.get("config_file", CONFIG_FILE)
    if not isinstance(config_file, str) or Path(config_file).name != config_file:
        raise ValueError("invalid config_file path in manifest")
    config_path = path / config_file
    if not config_path.exists():
        raise FileNotFoundError(f"index config not found: {config_path}")
    if manifest.get("config_sha256") != sha256_file(config_path):
        raise ValueError("config.json sha256 does not match manifest")
    config = IndexConfig.from_json(config_path)

    descriptors = manifest.get("arrays")
    if not isinstance(descriptors, dict):
        raise ValueError("manifest arrays must be an object")  # noqa: TRY004
    expected_names = {"cells", "n_members", "centroids", "centroid_codes", "codes", "codebooks"}
    if config.dtype == "int8":
        expected_names.update({"codebook_means", "codebook_scales"})
    if config.opq_dim is not None:
        expected_names.add("projection")
        if config.dtype == "int8":
            expected_names.add("projection_scales")
    if config.coloring != "off":
        expected_names.add("colors")
    if set(descriptors) != expected_names:
        raise ValueError(f"manifest arrays {sorted(descriptors)} do not match expected {sorted(expected_names)}")

    loaded: dict[str, np.ndarray] = {}
    for name in sorted(expected_names):
        desc = descriptors[name]
        if not isinstance(desc, dict):
            raise ValueError(f"invalid descriptor for {name!r}")  # noqa: TRY004
        file_name = desc.get("file")
        if not isinstance(file_name, str) or Path(file_name).name != file_name or not file_name.endswith(".npy"):
            raise ValueError(f"array artifact {name!r} must be a plain .npy filename")
        file_path = path / file_name
        if not file_path.exists():
            raise FileNotFoundError(f"missing index array: {file_path}")
        if desc.get("sha256") != sha256_file(file_path):
            raise ValueError(f"sha256 mismatch for array {name!r}")
        arr = np.load(file_path, mmap_mode="r" if mmap else None, allow_pickle=False)
        if arr.dtype.str != desc.get("dtype") or list(arr.shape) != desc.get("shape"):
            raise ValueError(f"array {name!r} shape/dtype does not match manifest descriptor")
        loaded[name] = arr

    int8_tables: Int8Tables | None = None
    if config.dtype == "int8":
        int8_tables = Int8Tables.from_dict(loaded)
        codebooks, projection = int8_tables.dequantize()
    else:
        codebooks = loaded["codebooks"]
        projection = loaded.get("projection")

    index = Index(
        config=config,
        cells=loaded["cells"],
        n_members=loaded["n_members"],
        centroids=loaded["centroids"],
        centroid_codes=loaded["centroid_codes"],
        codes=loaded["codes"],
        codebooks=codebooks,
        projection=projection,
        colors=loaded.get("colors"),
        int8_tables=int8_tables,
    )
    validate(index)
    return index
