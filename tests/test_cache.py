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

"""StageCache persistence: colored layouts store only their colors, array bundles, and in-memory release."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments.cache import (
    StageCache,
    _normalize_key,
    array_fingerprint,
    eval_fingerprint,
)
from palette.clustering import build_clusters
from palette.config import IndexConfig
from palette.prepare import PrefixRangeDocIds
from palette.representations.pq import Int8Tables


def _corpus() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(300, 8)).astype(np.float32)


def test_colored_layout_persists_only_colors_and_shares_base(tmp_path: Path) -> None:
    x = _corpus()
    cfg = IndexConfig(n_clusters=12, max_cluster_size=60, n_probe=3, coloring="localsearch", num_colors=3)
    cache = StageCache(tmp_path)
    cold = cache.cluster_layout(x, "fp", cfg)
    base = cache.cluster_layout(x, "fp", replace(cfg, coloring="off", num_colors=None, n_probe=1))
    assert base.colors is None and cold.cells is base.cells and cold.centroids is base.centroids  # shared, not copied
    assert np.array_equal(cold.colors, build_clusters(x, cfg, base_layout=base).colors) and cold.colors.max() == 2

    assert len(list((tmp_path / "colors").iterdir())) == 1
    base_files = list((tmp_path / "layouts").iterdir())
    assert len(base_files) == 1
    with np.load(base_files[0]) as data:
        assert sorted(data.files) == ["cells", "centroids", "n_members"]
    colors_bytes = next((tmp_path / "colors").iterdir()).stat().st_size
    assert colors_bytes < base_files[0].stat().st_size / 10

    warm = StageCache(tmp_path).cluster_layout(x, "fp", cfg)  # fresh instance: everything from disk
    for name in ("cells", "n_members", "centroids", "colors"):
        a, b = getattr(cold, name), getattr(warm, name)
        assert a.dtype == b.dtype and np.array_equal(a, b), name
    assert StageCache(tmp_path).has_cluster_layout(len(x), "fp", cfg)
    assert not StageCache(tmp_path / "empty").has_cluster_layout(len(x), "fp", cfg)
    with pytest.raises(ValueError, match="uncolored"):
        StageCache(tmp_path / "other").layout(("k",), lambda: cold)


def test_arrays_bundle_round_trips_memo_and_release(tmp_path: Path) -> None:
    calls: list[int] = []
    rng = np.random.default_rng(1)
    want = {"a": rng.integers(0, 255, (4, 3), dtype=np.uint8), "b": rng.normal(size=5).astype(np.float32)}

    def build() -> dict[str, np.ndarray]:
        calls.append(1)
        return want

    cache = StageCache(tmp_path)
    assert not cache.has_arrays(("k", 1), subdir="bundles")
    first = cache.arrays(("k", 1), build, subdir="bundles")
    assert cache.arrays(("k", 1), build, subdir="bundles").keys() == first.keys() and len(calls) == 1
    assert cache.has_arrays(("k", 1), subdir="bundles")
    cache.release()
    assert cache._mem == {}
    for memo in (False, True):
        fresh = StageCache(tmp_path)
        got = fresh.arrays(("k", 1), build, subdir="bundles", memo=memo)
        assert len(calls) == 1 and bool(fresh._mem) == memo
        for name, arr in want.items():
            assert got[name].dtype == arr.dtype and np.array_equal(got[name], arr)
    in_memory = StageCache(None)
    in_memory.arrays(("k", 2), build, subdir="bundles", memo=False)
    assert len(calls) == 2 and in_memory._mem == {} and not in_memory.has_arrays(("k", 2), subdir="bundles")


class _CustomStrSeq(Sequence[str]):
    def __init__(self, items: list[str]) -> None:
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int | slice) -> str | list[str]:  # type: ignore[override]
        return self._items[index]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)


def _reference_normalize_key(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": array_fingerprint(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_reference_normalize_key(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _reference_normalize_key(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (set, frozenset)):
        return sorted(_reference_normalize_key(x) for x in obj)
    return obj


def _reference_eval_fp(qrels: Mapping[str, Any], docs: Sequence[str], qids: Sequence[str]) -> str:
    hasher = hashlib.sha256()
    hasher.update(json.dumps(_reference_normalize_key(qrels), sort_keys=True, separators=(",", ":")).encode())
    hasher.update(f":{len(docs)}:".encode())
    for d in docs:
        hasher.update((d + "\x00").encode("utf-8"))
    hasher.update(f":{len(qids)}:".encode())
    for qid in qids:
        hasher.update((qid + "\x00").encode("utf-8"))
    return hasher.hexdigest()[:16]


def test_eval_fingerprint_bit_exact_across_chunk_boundaries_and_prefix_range() -> None:
    plain_qrels = {"q1": {"b5": 2, "b0": 1}, "q0": {}}
    assert _normalize_key(plain_qrels) == _reference_normalize_key(plain_qrels)

    for n in (0, 1, 17, 65_535, 65_536, 65_537, 131_072, 135_000):
        list_docs = [f"b{i}" for i in range(n)]
        range_docs = PrefixRangeDocIds("b", n)
        qids = ["q0", "q1"]
        expected = _reference_eval_fp(plain_qrels, list_docs, qids)
        assert eval_fingerprint(plain_qrels, list_docs, qids) == expected
        assert eval_fingerprint(plain_qrels, range_docs, qids) == expected
        assert eval_fingerprint(plain_qrels, _CustomStrSeq(list_docs), tuple(qids)) == expected

    utf8_docs = ["α0", "β\x001", "γ2"]
    non_plain_qrels: Mapping[Any, Any] = {1: {"α0": 1, "γ2": np.array([1, 2])}}
    assert _normalize_key(non_plain_qrels) == _reference_normalize_key(non_plain_qrels)
    assert eval_fingerprint(non_plain_qrels, utf8_docs, ["1"]) == _reference_eval_fp(
        non_plain_qrels, utf8_docs, ["1"]
    )


def test_pq_codes_npy_mmap_sidecar_and_legacy_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(7)
    books = rng.standard_normal((4, 256, 4)).astype(np.float32)
    proj = rng.standard_normal((16, 16)).astype(np.float32)
    codes = rng.integers(0, 256, size=(120, 4), dtype=np.uint8)

    cold = StageCache(tmp_path)
    got_books, got_proj, got_codes, got_t8 = cold.pq(("pq_fp32", 1), lambda: (books, proj, codes, None))
    assert got_t8 is None and got_proj is not None and got_codes is not None
    assert isinstance(got_codes, np.memmap) and not got_codes.flags.writeable
    assert np.array_equal(got_codes, codes) and np.array_equal(got_books, books) and np.array_equal(got_proj, proj)

    pq_dir = tmp_path / "pq"
    npz_files = list(pq_dir.glob("*.npz"))
    sidecars = list(pq_dir.glob("*.codes.npy"))
    assert len(npz_files) == 1 and len(sidecars) == 1
    with np.load(npz_files[0], allow_pickle=False) as raw_npz:
        assert sorted(raw_npz.files) == ["codebooks", "codes", "projection"]
        assert np.array_equal(raw_npz["codes"], codes)

    # Disk hit uses the uncompressed .codes.npy mmap sidecar WITHOUT inflating data["codes"] from the .npz zip.
    orig_getitem = np.lib.npyio.NpzFile.__getitem__

    def forbid_npz_codes(self: Any, key: str) -> Any:
        if key == "codes":
            raise AssertionError("StageCache.pq read 'codes' from .npz despite .codes.npy sidecar")
        return orig_getitem(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", forbid_npz_codes)
    warm_books, warm_proj, warm_codes, warm_t8 = StageCache(tmp_path).pq(
        ("pq_fp32", 1), lambda: pytest.fail("rebuilt cached pq")
    )
    monkeypatch.undo()
    assert warm_t8 is None and warm_proj is not None and warm_codes is not None
    assert isinstance(warm_codes, np.memmap) and not warm_codes.flags.writeable
    assert np.array_equal(warm_codes, codes) and np.array_equal(warm_books, books) and np.array_equal(warm_proj, proj)

    # Legacy .npz without .codes.npy backfills the sidecar on first hit and returns a read-only memmap.
    sidecars[0].unlink()
    _, _, backfilled_codes, _ = StageCache(tmp_path).pq(("pq_fp32", 1), lambda: pytest.fail("rebuilt cached pq"))
    assert sidecars[0].is_file()
    assert isinstance(backfilled_codes, np.memmap) and not backfilled_codes.flags.writeable
    assert np.array_equal(backfilled_codes, codes)

    # Read-only pq cache dir on legacy .npz gracefully falls back to inflated array without raising OSError.
    sidecars[0].unlink()
    pq_dir.chmod(0o555)
    try:
        _, _, ro_codes, _ = StageCache(tmp_path).pq(("pq_fp32", 1), lambda: pytest.fail("rebuilt cached pq"))
        assert ro_codes is not None and np.array_equal(ro_codes, codes)
    finally:
        pq_dir.chmod(0o755)

    # Int8Tables PQ entry also round-trips cleanly with the .codes.npy sidecar.
    t8 = Int8Tables.quantize(books, proj)
    b8, p8 = t8.dequantize()
    StageCache(tmp_path).pq(("pq_int8", 1), lambda: (b8, p8, codes, t8))
    wb8, wp8, wc8, wt8 = StageCache(tmp_path).pq(("pq_int8", 1), lambda: pytest.fail("rebuilt int8 pq"))
    assert wt8 is not None and isinstance(wc8, np.memmap) and np.array_equal(wc8, codes)
    assert np.array_equal(wb8, b8) and wp8 is not None and p8 is not None and np.array_equal(wp8, p8)
