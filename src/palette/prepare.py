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

"""Create-or-reuse prepared retrieval inputs (embedded corpus, queries, qrels) with hash-verified manifests."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Collection, Iterator, Sequence
from dataclasses import asdict, dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, overload

import numpy as np

from palette.config import IndexConfig
from palette.datasets import TEXMEX_FILES, load_subset
from palette.embedder import (
    DEFAULT_BATCH_SIZE,
    embed_documents,
    embed_queries,
    encoder_info,
)
from palette.metrics.retrieval import validate_eval_inputs
from palette.storage import link_or_copy, sha256_file, staged_dir, write_json


class PrefixRangeDocIds(Sequence[str]):
    """Compact zero-list ``Sequence[str]`` representing ``[f"{prefix}{i}" for i in range(length)]``.

    Invariant: ``len``, indexing, slicing, ``in``, ``index``, and ``resolve_pos`` run without
    materializing the ``length`` strings in memory, rejecting non-canonical digits such as ``'b01'``.
    """

    __slots__ = ("_length", "_prefix")

    def __init__(self, prefix: str, length: int) -> None:
        if not isinstance(prefix, str):
            raise TypeError("prefix must be a str")
        if isinstance(length, bool) or not isinstance(length, Integral) or length < 0:
            raise ValueError("length must be a non-negative integer")
        self._prefix = prefix
        self._length = int(length)

    @property
    def prefix(self) -> str:
        return self._prefix

    def __repr__(self) -> str:
        return f"PrefixRangeDocIds(prefix={self._prefix!r}, length={self._length})"

    def __len__(self) -> int:
        return self._length

    @overload
    def __getitem__(self, index: int) -> str: ...

    @overload
    def __getitem__(self, index: slice) -> list[str]: ...

    def __getitem__(self, index: int | slice) -> str | list[str]:
        if isinstance(index, slice):
            p = self._prefix
            return [f"{p}{i}" for i in range(*index.indices(self._length))]
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError(
                f"indices must be integers or slices, not {type(index).__name__}"
            )
        idx = int(index)
        if idx < 0:
            idx += self._length
        if not 0 <= idx < self._length:
            raise IndexError("PrefixRangeDocIds index out of range")
        return f"{self._prefix}{idx}"

    def __iter__(self) -> Iterator[str]:
        p = self._prefix
        for i in range(self._length):
            yield f"{p}{i}"

    def __reversed__(self) -> Iterator[str]:
        p = self._prefix
        for i in range(self._length - 1, -1, -1):
            yield f"{p}{i}"

    def resolve_pos(self, doc_id: str) -> int | None:
        """Resolve ``doc_id`` to its 0-based position in ``O(1)``, or ``None`` if absent."""
        if not isinstance(doc_id, str) or not doc_id.startswith(self._prefix):
            return None
        suffix = doc_id[len(self._prefix) :]
        if not suffix or not suffix.isascii() or not suffix.isdigit():
            return None
        if len(suffix) > 1 and suffix[0] == "0":
            return None
        pos = int(suffix)
        return pos if 0 <= pos < self._length else None

    def __contains__(self, value: object) -> bool:
        return isinstance(value, str) and self.resolve_pos(value) is not None

    def index(self, value: str, start: int = 0, stop: int | None = None) -> int:
        start_i, stop_i, _ = slice(
            start, self._length if stop is None else stop
        ).indices(self._length)
        pos = self.resolve_pos(value) if isinstance(value, str) else None
        if pos is not None and start_i <= pos < stop_i:
            return pos
        raise ValueError(f"{value!r} is not in PrefixRangeDocIds")

    def count(self, value: str) -> int:
        return 1 if value in self else 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PrefixRangeDocIds):
            return self._length == other._length and (
                self._length == 0 or self._prefix == other._prefix
            )
        return NotImplemented


def resolve_doc_positions(wanted_ids: Collection[str], doc_ids: Sequence[str]) -> dict[str, int]:
    """Map each ``wanted_ids`` entry present in ``doc_ids`` to its 0-based position (absent IDs are omitted).

    Invariant: ``O(|wanted|)`` without materializing strings for ``PrefixRangeDocIds``, else a single
    ``O(N)`` scan comparing ``str(doc_id)``.
    """
    if not wanted_ids:
        return {}
    if isinstance(doc_ids, PrefixRangeDocIds):
        return {ds: pos for ds in wanted_ids if (pos := doc_ids.resolve_pos(ds)) is not None}
    return {ds: i for i, d in enumerate(doc_ids) if (ds := d if type(d) is str else str(d)) in wanted_ids}


NATIVE_ENCODER = "native"
DEFAULT_ENCODER = IndexConfig().encoder
REQUIRED_FILES = (
    "vectors.npy",
    "query_vectors.npy",
    "qrels.json",
    "doc_ids.json",
    "query_ids.json",
)


@dataclass(frozen=True, slots=True)
class PrepareSpec:
    """Identity of a prepared input folder: dataset selection plus encoder.

    Invariant: TexMex datasets use ``encoder="native"`` (no revision, no normalization);
    text datasets require a real SentenceTransformer encoder name.
    """

    dataset: str
    subset_size: int
    num_queries: int
    encoder: str = DEFAULT_ENCODER
    revision: str | None = None
    normalize: bool = False
    seed: int = 0
    qrels_split: str | None = None
    ground_truth_k: int = 100

    def __post_init__(self) -> None:
        if min(self.subset_size, self.num_queries, self.ground_truth_k) < 1:
            raise ValueError(
                "subset_size, num_queries and ground_truth_k must be positive"
            )
        if self.dataset in TEXMEX_FILES:
            if self.normalize:
                raise ValueError("TexMex datasets require normalize=False")
            object.__setattr__(self, "encoder", NATIVE_ENCODER)
            object.__setattr__(self, "revision", None)
        elif self.encoder == NATIVE_ENCODER or not self.encoder.strip():
            raise ValueError(
                f"text dataset {self.dataset!r} needs a SentenceTransformer encoder name"
            )


def read_manifest(inputs_dir: str | Path) -> dict[str, Any]:
    """Read and sanity-check ``inputs_dir/manifest.json``.

    Invariant: returns a manifest dictionary that hashes every required file.
    """
    path = Path(inputs_dir) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sha256"), dict):
        raise ValueError(f"{path}: invalid prepare manifest")  # noqa: TRY004
    missing = set(REQUIRED_FILES) - set(manifest["sha256"])
    if missing:
        raise ValueError(f"{path}: manifest does not hash {sorted(missing)}")
    return manifest


_VERIFIED_STAMP = ".verified.json"
_JSON_WS = b" \t\r\n"
_DOC_ID_CHUNK = 65_536


def _stat_manifest_files(inp: Path, sha_map: dict[str, str]) -> dict[str, list[int]]:
    stats: dict[str, list[int]] = {}
    for name in sha_map:
        path = inp / name
        try:
            st = path.stat()
        except OSError:
            raise ValueError(f"prepared input hash mismatch: {path}") from None
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"prepared input hash mismatch: {path}")
        stats[name] = [st.st_ino, st.st_size, st.st_mtime_ns]
    return stats


def verify_hashes(inputs_dir: str | Path, manifest: dict[str, Any]) -> None:
    """Check every file listed in ``manifest["sha256"]`` against its digest.

    When ``inputs_dir/manifest.json`` exists, caches verified ``(st_ino, st_size, st_mtime_ns)`` metadata
    in ``inputs_dir/.verified.json`` so warm checks return in ``< 1 ms`` without re-reading multi-GB corpora.
    Invariant: raises ``ValueError`` naming the first missing or modified file.
    """
    inp = Path(inputs_dir)
    sha_map: dict[str, str] = manifest["sha256"]
    stats = _stat_manifest_files(inp, sha_map)

    manifest_path = inp / "manifest.json"
    manifest_sha256 = sha256_file(manifest_path) if manifest_path.is_file() else None
    sha_map_digest = hashlib.sha256(
        json.dumps(sha_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    stamp_path = inp / _VERIFIED_STAMP
    if manifest_sha256 is not None and stamp_path.is_file():
        try:
            stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            stamp = None
        if (
            isinstance(stamp, dict)
            and stamp.get("manifest_sha256") == manifest_sha256
            and stamp.get("sha256_map_digest") == sha_map_digest
            and stamp.get("files") == stats
        ):
            return

    for name, digest in sha_map.items():
        path = inp / name
        if sha256_file(path) != digest:
            raise ValueError(f"prepared input hash mismatch: {path}")

    if manifest_sha256 is not None:
        try:
            fresh_stats = _stat_manifest_files(inp, sha_map)
            payload = (
                json.dumps(
                    {
                        "manifest_sha256": manifest_sha256,
                        "sha256_map_digest": sha_map_digest,
                        "files": fresh_stats,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
            fd, tmp_name = tempfile.mkstemp(
                prefix=".verified_", suffix=".tmp", dir=inp
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                os.replace(tmp_name, stamp_path)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        except (OSError, ValueError):
            pass


def _check_spec(manifest: dict[str, Any], spec: PrepareSpec, where: Path) -> None:
    """Raise unless ``manifest`` was prepared for ``spec`` (an unpinned revision matches any recorded one)."""
    recorded = dict(manifest["spec"])
    wanted = asdict(spec)
    recorded_rev = recorded.pop("revision", None)
    wanted_rev = wanted.pop("revision")
    diff = sorted(
        k for k in wanted.keys() | recorded.keys() if wanted.get(k) != recorded.get(k)
    )
    if wanted_rev is not None and wanted_rev not in (
        recorded_rev,
        manifest["metadata"].get("encoder_revision"),
    ):
        diff.append("revision")
    if diff:
        raise ValueError(
            f"prepared inputs at {where} were made for a different spec (differs in {', '.join(diff)})"
        )


def _create(
    spec: PrepareSpec, folder: Path, dataset_root: str | Path | None, batch_size: int
) -> dict[str, Any]:
    sub = load_subset(
        spec.dataset,
        spec.subset_size,
        spec.num_queries,
        root=dataset_root,
        seed=spec.seed,
        qrels_split=spec.qrels_split,
        ground_truth_k=spec.ground_truth_k,
    )
    metadata: dict[str, Any] = {"dataset_kind": sub.kind}
    if sub.texmex is not None:
        data = sub.texmex
        vectors, queries = data.embeddings, data.query_vectors
        np.save(folder / "ground_truth.npy", data.neighbors, allow_pickle=False)
        metadata.update(
            source_dir=str(data.source_dir),
            ground_truth_k=data.ground_truth_k,
            ground_truth_source=data.ground_truth_source,
            qrels_semantics="exact_top_k_neighbors_graded_k_minus_rank",
            subset_policy="prefix",
        )
    else:
        assert sub.documents is not None and sub.queries is not None
        kw = {
            "normalize": spec.normalize,
            "batch_size": batch_size,
            "revision": spec.revision,
        }
        vectors = embed_documents(sub.documents, spec.encoder, **kw)
        queries = embed_queries(
            [sub.queries[qid] for qid in sub.query_ids], spec.encoder, **kw
        )
        write_json(folder / "queries.json", sub.queries)
        metadata.update(
            qrels_split=sub.qrels_split,
            encoder_name=spec.encoder,
            **encoder_info(spec.encoder, spec.revision),
            document_text="title + '. ' + body when the title is non-empty; body otherwise",
            subset_policy="all selected-query positives plus seeded random distractors",
        )
    validate_eval_inputs(vectors, queries, sub.doc_ids, sub.query_ids)
    if not (np.isfinite(vectors).all() and np.isfinite(queries).all()):
        raise ValueError("prepared vectors contain non-finite values")
    np.save(
        folder / "vectors.npy",
        np.ascontiguousarray(vectors, dtype=np.float32),
        allow_pickle=False,
    )
    np.save(
        folder / "query_vectors.npy",
        np.ascontiguousarray(queries, dtype=np.float32),
        allow_pickle=False,
    )
    write_json(folder / "doc_ids.json", sub.doc_ids, indent=None)
    write_json(folder / "query_ids.json", sub.query_ids, indent=None)
    write_json(folder / "qrels.json", sub.qrels)
    metadata.update(
        documents=len(vectors),
        queries=len(queries),
        dimension=int(vectors.shape[1]),
        normalize=spec.normalize,
        qrels_format="graded",
        relevance_threshold=1,
    )
    return {
        "spec": asdict(spec),
        "dataset_root": None
        if dataset_root is None
        else str(Path(dataset_root).expanduser().resolve()),
        "metadata": metadata,
        "sha256": {
            p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()
        },
    }


def prepare_inputs(
    spec: PrepareSpec,
    output_dir: str | Path,
    *,
    dataset_root: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    reuse: str | Path | None = None,
) -> dict[str, Any]:
    """Create or reuse the prepared inputs for ``spec`` in ``output_dir``.

    - ``output_dir/manifest.json`` exists: verify it matches ``spec`` and every hash, then return it (no loading/embedding).
    - else ``reuse`` given: verify that folder the same way and hardlink (or copy) its files, recording ``reused_from``.
    - else load the dataset subset, embed documents and queries, and write the folder atomically.

    Invariant: ``spec`` plus the per-file SHA-256 digests are the identity; ``dataset_root`` is recorded only.
    Returns the manifest.
    """
    out = Path(output_dir)
    if (out / "manifest.json").is_file():
        manifest = read_manifest(out)
        _check_spec(manifest, spec, out)
        verify_hashes(out, manifest)
        return manifest
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(
            f"refusing to overwrite non-empty directory without manifest.json: {out}"
        )
    with staged_dir(out) as staging:
        if reuse is not None:
            src = Path(reuse)
            original = read_manifest(src)
            _check_spec(original, spec, src)
            verify_hashes(src, original)
            for name in original["sha256"]:
                link_or_copy(src / name, staging / name)
            manifest = {
                **original,
                "reused_from": {
                    "path": str(src.resolve()),
                    "manifest_sha256": sha256_file(src / "manifest.json"),
                },
            }
        else:
            manifest = _create(spec, staging, dataset_root, batch_size)
        write_json(staging / "manifest.json", manifest)
    return manifest


def _skip_json_ws(buf: bytes, pos: int) -> int:
    n = len(buf)
    while pos < n and buf[pos : pos + 1] in _JSON_WS:
        pos += 1
    return pos


def _stream_prefix_doc_ids(path: Path, expected_len: int) -> PrefixRangeDocIds | None:
    """Stream-verify ``doc_ids.json`` as ``[f"{prefix}0", ..., f"{prefix}{expected_len - 1}"]`` without ``json.loads``."""
    if expected_len < 1:
        return None
    with path.open("rb") as handle:
        head = handle.read(4096)
        n_head = len(head)
        pos = _skip_json_ws(head, 0)
        if pos >= n_head or head[pos : pos + 1] != b"[":
            return None
        pos = _skip_json_ws(head, pos + 1)
        if pos >= n_head or head[pos : pos + 1] != b'"':
            return None
        first_quote = pos
        end_quote = head.find(b'"', first_quote + 1)
        if end_quote < 0:
            return None
        raw_first = head[first_quote + 1 : end_quote]
        if b"\\" in raw_first or any(b < 0x20 for b in raw_first):
            return None
        try:
            first_str = raw_first.decode("utf-8")
        except UnicodeDecodeError:
            return None
        if not first_str.endswith("0"):
            return None
        prefix = first_str[:-1]
        if expected_len == 1:
            rest = head[end_quote + 1 :] + handle.read(4097)
            if len(rest) > 4096 or rest.strip(_JSON_WS) != b"]":
                return None
            return PrefixRangeDocIds(prefix, 1)
        after = _skip_json_ws(head, end_quote + 1)
        if after >= n_head or head[after : after + 1] != b",":
            return None
        after = _skip_json_ws(head, after + 1)
        if after >= n_head or head[after : after + 1] != b'"':
            return None
        sep_str = head[end_quote + 1 : after].decode("ascii")
        q_prefix = '"' + prefix
        inner_sep = '"' + sep_str + q_prefix
        handle.seek(first_quote)
        for start in range(0, expected_len, _DOC_ID_CHUNK):
            stop = min(start + _DOC_ID_CHUNK, expected_len)
            body = q_prefix + inner_sep.join(map(str, range(start, stop))) + '"'
            expected_bytes = (body if start == 0 else sep_str + body).encode("utf-8")
            if handle.read(len(expected_bytes)) != expected_bytes:
                return None
        tail = handle.read(4097)
        if len(tail) > 4096 or tail.strip(_JSON_WS) != b"]":
            return None
        return PrefixRangeDocIds(prefix, expected_len)


def _load_doc_ids(path: Path, expected_len: int) -> Sequence[str]:
    streamed = _stream_prefix_doc_ids(path, expected_len)
    if streamed is not None:
        return streamed
    raw = json.loads(path.read_text(encoding="utf-8"))
    docs = [d if type(d) is str else str(d) for d in raw]
    del raw
    if docs and docs[0].endswith("0"):
        prefix = docs[0][:-1]
        plen = len(prefix)
        n = len(docs)
        if all(
            len(s) > plen and s.startswith(prefix) and s[plen:] == str(i)
            for i, s in enumerate(docs)
        ):
            return PrefixRangeDocIds(prefix, n)
    return docs


def load_inputs(
    inputs_dir: str | Path, *, verify: bool = True
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, int]], Sequence[str], list[str]]:
    """Load a prepared folder as ``(vectors, queries, qrels, doc_ids, query_ids)``.

    Invariant: vectors/queries are read-only memory maps; with ``verify`` the manifest must exist and every
    hash must match; shapes and ID uniqueness are always checked via ``validate_eval_inputs``. Prefix-range
    ``doc_ids.json`` (``['0', ...]`` or ``[f'{prefix}0', ...]``) load as ``PrefixRangeDocIds`` without keeping
    an ``O(N)`` list of Python strings in RAM.
    """
    inp = Path(inputs_dir)
    if verify:
        verify_hashes(inp, read_manifest(inp))
    vectors = np.load(inp / "vectors.npy", mmap_mode="r", allow_pickle=False)
    queries = np.load(inp / "query_vectors.npy", mmap_mode="r", allow_pickle=False)
    qrels = json.loads((inp / "qrels.json").read_text(encoding="utf-8"))
    expected_n = int(vectors.shape[0]) if vectors.ndim == 2 else 0
    doc_ids = _load_doc_ids(inp / "doc_ids.json", expected_n)
    query_ids = [
        str(q) for q in json.loads((inp / "query_ids.json").read_text(encoding="utf-8"))
    ]
    validate_eval_inputs(vectors, queries, doc_ids, query_ids)
    return vectors, queries, qrels, doc_ids, query_ids


__all__ = [
    "NATIVE_ENCODER",
    "REQUIRED_FILES",
    "PrefixRangeDocIds",
    "PrepareSpec",
    "link_or_copy",
    "load_inputs",
    "prepare_inputs",
    "read_manifest",
    "resolve_doc_positions",
    "verify_hashes",
]
