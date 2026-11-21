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

"""Shared pytest fixtures, synthetic index/corpus builders, and spy helpers for the Palette test suite."""

from __future__ import annotations

import gzip
import socket
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pytest

if TYPE_CHECKING:
    from palette.storage import Index


def free_loopback_addr() -> str:
    """Bind to port 0 on 127.0.0.1 and return a free ``127.0.0.1:<port>`` address."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{sock.getsockname()[1]}"


class CallCounter:
    """Monkeypatch-backed call counter for functions, methods, and classes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._mp = monkeypatch
        self.counts: dict[str, int] = {}

    def __getitem__(self, name: str) -> int:
        return self.counts.get(name, 0)

    def wrap(
        self,
        target: object,
        attr: str,
        name: str | None = None,
        *,
        also: Sequence[object] = (),
        pred: Callable[..., bool] | None = None,
    ) -> str:
        key = name or attr
        self.counts.setdefault(key, 0)
        orig = getattr(target, attr)
        if isinstance(orig, type):

            class _Sub(orig):  # type: ignore[misc, valid-type]
                def __init__(self_sub, *args: Any, **kwargs: Any) -> None:
                    if pred is None or pred(None, *args, **kwargs):
                        self.counts[key] += 1
                    super().__init__(*args, **kwargs)

            wrapper: Any = _Sub
        else:

            def _fn(*args: Any, **kwargs: Any) -> Any:
                res = orig(*args, **kwargs)
                if pred is None or pred(res, *args, **kwargs):
                    self.counts[key] += 1
                return res

            wrapper = _fn
        for obj in (target, *also):
            if hasattr(obj, attr):
                self._mp.setattr(obj, attr, wrapper)
        return key


class EvalProblem(NamedTuple):
    x: np.ndarray
    q: np.ndarray
    qrels: dict[str, dict[str, int]]
    rel_pos: list[set[int]]
    docs: list[str]
    qids: list[str]


def make_eval_problem(
    n_docs: int = 64,
    dim: int = 16,
    n_queries: int = 6,
    *,
    seed: int = 0,
    doc_prefix: str = "",
    qid_prefix: str = "",
    normalize: bool = False,
) -> EvalProblem:
    """Build deterministic Gaussian ``(x, q, qrels, rel_pos, docs, qids)`` where query ``i`` targets doc ``i``."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_docs, dim)).astype(np.float32)
    if normalize:
        x = (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    q = x[:n_queries].copy()
    docs = [f"{doc_prefix}{i}" for i in range(n_docs)]
    qids = [f"{qid_prefix}{i}" for i in range(n_queries)]
    qrels = {qids[i]: {docs[i]: 1} for i in range(n_queries)}
    return EvalProblem(x, q, qrels, [{i} for i in range(n_queries)], docs, qids)


def make_synthetic_index(
    *,
    k: int = 8,
    p: int = 2,
    h: int = 16,
    m_sub: int = 8,
    n_bits: int = 8,
    d: int = 16,
    opq_dim: int | None = None,
    metric: str = "ip",
    dtype: str = "fp32",
    coloring: str = "equitable",
    colors: np.ndarray | None = None,
    n_codewords: int | None = None,
    n_docs: int | None = None,
    cells: np.ndarray | None = None,
    n_members: np.ndarray | None = None,
    seed: int = 42,
    save_dir: Path | None = None,
) -> Index:
    """Construct a valid synthetic ``Index`` without running k-means or PQ fitting."""
    from palette.config import IndexConfig
    from palette.storage import Index, save

    rng = np.random.default_rng(seed)
    eff_dim = d if opq_dim is None else opq_dim
    cw = (1 << n_bits) if n_codewords is None else n_codewords
    f_dt = np.float16 if dtype == "fp16" else np.float32
    c_dt = np.uint8 if n_bits <= 8 else np.uint16
    docs = k * h if n_docs is None else n_docs
    num_colors = None if coloring == "off" else p
    col_arr = None if coloring == "off" else (
        np.arange(k, dtype=np.int32) % p if colors is None else np.asarray(colors, dtype=np.int32)
    )
    cfg = IndexConfig(
        n_clusters=k, n_probe=p, max_cluster_size=h, m_subvectors=m_sub, n_bits=n_bits,
        metric=metric, opq_dim=opq_dim, dtype=dtype, coloring=coloring, num_colors=num_colors,  # type: ignore[arg-type]
    )
    idx = Index(
        config=cfg,
        cells=np.arange(k * h, dtype=np.int32).reshape(k, h) % docs if cells is None else cells,
        n_members=np.full(k, min(h, docs), dtype=np.int32) if n_members is None else n_members,
        centroids=rng.standard_normal((k, d)).astype(np.float32),
        centroid_codes=rng.integers(0, cw, size=(k, m_sub), dtype=c_dt),
        codes=rng.integers(0, cw, size=(docs, m_sub), dtype=c_dt),
        codebooks=rng.standard_normal((m_sub, cw, eff_dim // m_sub)).astype(f_dt),
        projection=None if opq_dim is None else rng.standard_normal((opq_dim, d)).astype(f_dt),
        colors=col_arr,
    )
    if save_dir is not None:
        save(save_dir, idx)
    return idx


def write_vecs(path: Path, vectors: np.ndarray) -> None:
    """Write a 2D float or integer array in TexMex ``.fvecs`` / ``.ivecs`` record format."""
    arr = np.ascontiguousarray(vectors)
    dt = "<f4" if np.issubdtype(arr.dtype, np.floating) else "<i4"
    x = np.ascontiguousarray(arr, dtype=dt)
    out = np.empty((len(x), 1 + x.shape[1]), dtype="<i4")
    out[:, 0] = x.shape[1]
    out[:, 1:] = x.view("<i4")
    out.tofile(path)


def write_msmarco_docs(root: Path, *, compressed: bool = False) -> Path:
    """Populate ``root`` with a 20-doc tiny ``MSMARCO_DOCUMENT_FILES`` fixture (plain or ``.gz``)."""
    from palette.datasets import MSMARCO_DOCUMENT_FILES

    root.mkdir(parents=True, exist_ok=True)
    contents = (
        "".join(f"D{i}\thttps://example/{i}\tTitle {i}\tBody {i}\n" for i in range(20)),
        "02\tsecond question\n01\tfirst question\n00\tzero judgments\n",
        "01 0 D18 2\n01 0 D19 1\n02 0 D17 1\n00 0 D0 0\n",
    )
    for name, content in zip(MSMARCO_DOCUMENT_FILES, contents, strict=True):
        if compressed:
            with gzip.open(root / f"{name}.gz", "wt", encoding="utf-8") as handle:
                handle.write(content)
        else:
            (root / name).write_text(content, encoding="utf-8")
    return root


@pytest.fixture
def fixtures_dir() -> Path:
    """Return the path to ``tests/fixtures``."""
    return Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def prepared_inputs(tmp_path: Path) -> Callable[..., Path]:
    """Return a writer for minimal ``palette prepare``-style folders under ``tmp_path``."""
    from experiments.helpers import write_json
    from palette.storage import sha256_file

    def _write(
        x: np.ndarray,
        q: np.ndarray,
        qrels: dict[str, dict[str, int]],
        docs: list[str],
        qids: list[str],
        name: str = "inputs",
    ) -> Path:
        inp_dir = tmp_path / name
        inp_dir.mkdir(parents=True)
        np.save(inp_dir / "vectors.npy", x)
        np.save(inp_dir / "query_vectors.npy", q)
        write_json(inp_dir / "qrels.json", qrels)
        write_json(inp_dir / "doc_ids.json", docs)
        write_json(inp_dir / "query_ids.json", qids)
        write_json(inp_dir / "manifest.json", {"sha256": {p.name: sha256_file(p) for p in sorted(inp_dir.iterdir())}})
        return inp_dir

    return _write


@pytest.fixture(autouse=True)
def _first_touch_without_numactl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use first touch when this host lacks the benchmark's CPU/NUMA layout."""
    from bench.hosts import server_numactl

    try:
        server_numactl(threads=1, online=8)
    except (RuntimeError, ValueError):
        monkeypatch.setattr("bench.run.server_numactl", lambda **_: [])


P2_DOCS, P2_DIM = 1200, 64  # Palette^2 test corpus: 24 Gaussian clusters in 64 dimensions


@pytest.fixture(scope="session")
def palette2_corpus() -> Callable[..., tuple[np.ndarray, np.ndarray]]:
    """Return ``make(n_queries=6, seed=0) -> (x, q)``: a clustered float32 corpus and nearby queries."""

    def make(n_queries: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        centers = rng.normal(size=(24, P2_DIM)).astype(np.float32) * 3
        x = centers[rng.integers(0, len(centers), P2_DOCS)] + rng.normal(size=(P2_DOCS, P2_DIM)).astype(np.float32)
        noise = 0.3 * rng.normal(size=(n_queries, P2_DIM)).astype(np.float32)
        q = x[rng.choice(P2_DOCS, n_queries, replace=False)] + noise
        return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(q, dtype=np.float32)

    return make


@pytest.fixture(scope="session")
def palette2_config() -> Callable[..., object]:
    """Return ``make(metric, **overrides) -> Palette2Config`` for the test corpus (K_1=24, H_1=100, K_2=150, H_2=16)."""
    from palette2 import Palette2Config

    def make(metric: str, **kw: object) -> Palette2Config:
        base = {"k1": 24, "h1": 100, "k2": 150, "h2": 16, "b2": 32, "p1": 6, "p2": 12, "opq_dim": P2_DIM, "metric": metric}
        return Palette2Config(**{**base, **kw})  # type: ignore[arg-type]

    return make


@pytest.fixture(scope="session", params=["ip", "l2"])
def palette2_built(
    request: pytest.FixtureRequest, palette2_corpus: Callable[..., tuple], palette2_config: Callable[..., object]
) -> tuple[object, np.ndarray, np.ndarray]:
    """Return ``(Palette2Index, x, q)`` built once per metric on ``palette2_corpus()`` / ``palette2_config(metric)``."""
    from palette2 import Palette2Index

    x, q = palette2_corpus()
    return Palette2Index.build(x, palette2_config(request.param)), x, q


@pytest.fixture
def loopback_port_pair(monkeypatch: pytest.MonkeyPatch) -> str:
    """Bind the loopback profile to two free adjacent ports (Hop-1 / Hop-2 servers) so concurrent runs cannot collide."""
    import bench.run as bench_run

    for _ in range(100):
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                second.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
        break
    else:
        raise RuntimeError("no free adjacent loopback port pair")
    load = bench_run.load_hosts_config

    def patched() -> dict:
        cfg = load()
        cfg["profiles"]["loopback"]["bind_addr"] = f"127.0.0.1:{port}"
        return cfg

    monkeypatch.setattr(bench_run, "load_hosts_config", patched)
    return f"127.0.0.1:{port}"
