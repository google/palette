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

"""Accuracy-only MiniLM adapters for the pinned upstream Tiptoe, Pacmann and Amora artifacts."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bench.systems import amora as amora_sys
from experiments.helpers import write_json, write_table
from palette.metrics.retrieval import (
    DEFAULT_METRICS,
    compute_retrieval_metrics,
    judged_qrels,
    knn_depth,
    positive_doc_ids,
)
from palette.prepare import load_inputs, read_manifest, verify_hashes
from palette.storage import sha256_file, staged_dir

METRICS = list(DEFAULT_METRICS)


def _resolve_execution_cpuset(threads: int = 16) -> str:
    """Return taskset CPU list respecting existing affinity or resolving hosts.json cpuset."""
    try:
        affinity = sorted(os.sched_getaffinity(0))
        total_cpus = os.cpu_count() or len(affinity)
        if len(affinity) < total_cpus:
            return ",".join(map(str, affinity))
        from bench.hosts import resolve_cpuset

        return resolve_cpuset(threads, role="server", profile="loopback")
    except (KeyError, ValueError, OSError):
        return ",".join(map(str, sorted(os.sched_getaffinity(0))[:threads]))


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def artifact_functions(
    path: str | Path,
    names: set[str] | Sequence[str],
    namespace: dict[str, Any],
    *,
    replacements: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Extract top-level function AST nodes from ``path`` without executing top-level driver code.

    Invariant: raises ``ValueError`` if any requested function in ``names`` is missing.
    """
    source = Path(path).read_text(encoding="utf-8")
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError(f"upstream source changed: {path}: {before}")
        source = source.replace(before, after)
    wanted = set(names)
    nodes = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    if {n.name for n in nodes} != wanted:
        raise ValueError(f"missing upstream function in {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace


def boundary_members(
    distances: np.ndarray, assignments: np.ndarray, clusters: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce Tiptoe ``assign-all-msmarco.py`` strict 20th-percentile second assignment.

    Invariant: returns ``(rows, offsets)`` with ``len(offsets) == clusters + 1``.
    """
    gap = distances[:, 1] - distances[:, 0]
    duplicate = gap < np.percentile(gap, 20)
    rows = np.concatenate((np.arange(len(gap)), np.flatnonzero(duplicate)))
    labels = np.concatenate((assignments[:, 0], assignments[duplicate, 1]))
    order = np.lexsort((rows, labels))
    offsets = np.r_[0, np.cumsum(np.bincount(labels, minlength=clusters))]
    return rows[order], offsets


def complete_ranking(
    scores: np.ndarray, native_top: Sequence[int] | np.ndarray
) -> np.ndarray:
    """Keep the artifact's top-100 prefix and extend with remaining candidates in ``(-score, pos)`` order.

    Invariant: returns a permutation of ``0 .. len(scores) - 1`` prefixed by ``native_top``.
    """
    prefix = np.asarray(list(native_top), dtype=np.int64)
    remainder = np.ones(len(scores), dtype=bool)
    remainder[prefix] = False
    tail = np.flatnonzero(remainder)
    tail = tail[np.lexsort((tail, -scores[tail]))]
    return np.r_[prefix, tail]


def evaluate_rankings(
    inputs: str | Path,
    out: str | Path,
    name: str,
    rankings: Sequence[Sequence[int] | np.ndarray],
    extra: Mapping[str, Any] | None = None,
    *,
    full_rr: bool = True,
) -> dict[str, Any]:
    """Evaluate top-100 rankings (and full-list ``RR`` when ``full_rr=True``) against ``inputs`` qrels.

    Invariant: writes ``{name}_top100.npy``, ``{name}_per_query.json``, and ``{name}_summary.json``.
    """
    inp_dir, out_dir = Path(inputs), Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, _, qrels, docs, qids = load_inputs(inp_dir)
    depth = knn_depth(judged_qrels(qrels, qids))
    if len(rankings) != len(qids):
        raise ValueError("query count/order mismatch")

    runs: dict[str, list[dict[str, Any]]] = {}
    rr: list[float] = []
    top = np.full((len(qids), 100), -1, dtype=np.int32)
    for qi, (qid, positions_raw) in enumerate(zip(qids, rankings, strict=True)):
        positions = np.asarray(positions_raw, dtype=np.int64)
        positions = positions[positions >= 0]
        if len(np.unique(positions)) != len(positions) or np.any(
            positions >= len(docs)
        ):
            raise ValueError("invalid or repeated result position")
        positives = positive_doc_ids(qrels.get(qid, {}), depth)
        rr.append(
            next(
                (
                    1.0 / rank
                    for rank, p in enumerate(positions, 1)
                    if docs[int(p)] in positives
                ),
                0.0,
            )
        )
        top[qi, : min(100, len(positions))] = positions[:100]
        runs[qid] = [
            {"doc_id": docs[int(p)], "rank": r}
            for r, p in enumerate(positions[:100], 1)
        ]

    aggregate, per_query = compute_retrieval_metrics(judged_qrels(qrels, qids), runs, METRICS[1:])
    if full_rr:
        aggregate["RR"] = float(np.mean(rr))
        for qi, qid in enumerate(qids):
            per_query[qid]["RR"] = rr[qi]
    np.save(out_dir / f"{name}_top100.npy", top)
    write_json(out_dir / f"{name}_per_query.json", per_query)
    result = {"method": name, "queries": len(qids), **aggregate, **(extra or {})}
    write_json(out_dir / f"{name}_summary.json", result)
    return result


def projected_arrays(
    out: str | Path,
    x: np.ndarray,
    q: np.ndarray,
    model: Any,
    *,
    tiptoe: bool = False,
    divisor: float = 1.0,
) -> None:
    """Write projected 192-D document/query arrays and PCA basis for Tiptoe or Pacmann.

    Invariant: writes ``documents.npy``, ``queries.npy``, ``components.npy``, and ``mean.npy``.
    """
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_comp = int(model.components_.shape[0])
    docs = np.lib.format.open_memmap(
        out_dir / "documents.npy", mode="w+", dtype="float32", shape=(len(x), n_comp)
    )
    basis = model.components_.T
    for start in range(0, len(x), 32_768):
        block = x[start : start + 32_768]
        if tiptoe:
            scaled = np.round(np.round(block.astype(np.float64), 6) * 32)
            values = np.clip(np.round((scaled @ basis) / divisor), -16, 15)
        else:
            values = model.transform(block)
        docs[start : start + len(block)] = values
    docs.flush()
    queries = (
        np.clip(np.round((np.round(q * 32) @ basis) / divisor), -16, 15)
        if tiptoe
        else model.transform(q)
    )
    np.save(out_dir / "queries.npy", np.asarray(queries, dtype=np.float32))
    np.save(out_dir / "components.npy", basis)
    np.save(out_dir / "mean.npy", model.mean_)


# --- Faithful Tiptoe/Pacmann/Amora fit ------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
TIPTOE_SOURCE = REPO / "native" / "vendor" / "tiptoe"  # pinned + verified by native/build.py
PACMANN_ACCURACY = REPO / "native" / "bin" / "pacmann-accuracy"
AMORA_HARNESS = REPO / "native" / "bin" / "amora-harness"
UPSTREAM_DIMENSION, PACMANN_DEGREE = 192, 32
AMORA_M, AMORA_EF_CONSTRUCTION = 16, 200  # Upstream HNSW defaults (M0 = 2M).
FIT_MANIFEST = "fit.json"
FIDELITY_NOTE = (
    "algorithmically faithful fit (upstream train_pca, faiss k-means nredo=3, boundary duplication; sklearn "
    "full-SVD PCA, upstream graphann.BuildGraph); not byte-identical across hardware or runs because BLAS "
    "reductions, GPU vs CPU k-means, and multithreaded NGT graph construction vary."
)
AMORA_FIDELITY_NOTE = (
    "algorithmically faithful fit (upstream Amora 8-bit ScalarQuantizer, HNSW M=16/efConstruction=200, MT-METIS "
    "cluster partition, renumberNodesByCluster and subgroups via amora-harness -mode fit); not byte-identical across "
    "runs because multithreaded HNSW construction and MT-METIS vary."
)


def default_tiptoe_clusters(documents: int) -> int:
    """Default Tiptoe cluster count K: 1280 for N >= 1280, else about sqrt(N); invariant: >= 1."""
    return 1280 if documents >= 1280 else max(1, round(math.sqrt(documents)))


def default_amora_clusters(documents: int, raw_dim: int) -> int:
    """Default Amora cluster count C: upstream ``max(1, (int)sqrt((double)N / D))``; invariant: >= 1."""
    return max(1, math.isqrt(documents // max(1, raw_dim)))


def fit_dimension(method: str, raw_dim: int, documents: int, dimension: int | None = None) -> int:
    """Projected dimension: explicit, else Tiptoe ``min(192, D, N)`` and Pacmann ``min(192, D)`` rounded down to 8.

    Invariant: matches the harness limits (Tiptoe 1 <= d <= 256; Pacmann d % 8 == 0).
    """
    if dimension is None:
        dimension = min(UPSTREAM_DIMENSION, raw_dim, documents) if method == "tiptoe" else min(UPSTREAM_DIMENSION, raw_dim) // 8 * 8
    if method == "tiptoe" and not 1 <= dimension <= min(256, raw_dim, documents):
        raise ValueError(f"Tiptoe dimension {dimension} must be in [1, min(256, D={raw_dim}, N={documents})]")
    if method == "pacmann" and not (0 < dimension <= raw_dim and dimension % 8 == 0):
        raise ValueError(f"Pacmann dimension {dimension} must be a positive multiple of 8 and <= D={raw_dim}")
    return int(dimension)


def _fit_devices(gpu: str) -> tuple[bool, int]:
    import faiss

    use_gpu = gpu == "yes" or (gpu == "auto" and faiss.get_num_gpus() > 0)
    if gpu not in ("auto", "yes", "no") or (use_gpu and faiss.get_num_gpus() == 0):
        raise ValueError(f"gpu must be auto/yes/no (and 'yes' needs a faiss GPU build), got {gpu!r}")
    return use_gpu, len(os.sched_getaffinity(0))


def _fit_versions() -> dict[str, str]:
    import faiss
    import sklearn

    return {"faiss": faiss.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__}


def fit_identity(
    inputs_dir: str | Path, method: str, *, clusters: int | None = None, dimension: int | None = None, gpu: str = "auto"
) -> dict[str, Any]:
    """Return the cache identity of a fit: inputs hashes, resolved params, upstream code hash, device and versions.

    Amora fits the raw vectors on CPU (dimension and gpu are ignored), with C = ``default_amora_clusters`` by default.
    """
    if method not in ("tiptoe", "pacmann", "amora"):
        raise ValueError(f"unknown method {method!r}")
    manifest = read_manifest(inputs_dir)
    n, raw_dim = np.load(Path(inputs_dir) / "vectors.npy", mmap_mode="r").shape
    if method == "amora":
        clusters = default_amora_clusters(n, raw_dim) if clusters is None else clusters
        if clusters < 1:
            raise ValueError(f"Amora needs clusters >= 1, got {clusters}")
        params: dict[str, Any] = {
            "clusters": int(clusters), "m": AMORA_M, "ef_construction": AMORA_EF_CONSTRUCTION, "normalize": True,
        }  # fmt: skip
        code = AMORA_HARNESS
    elif method == "tiptoe":
        clusters = default_tiptoe_clusters(n) if clusters is None else clusters
        if clusters < 1:
            raise ValueError(f"Tiptoe needs clusters >= 1, got {clusters}")
        normalize = bool(
            manifest.get("metadata", {}).get(
                "normalize", manifest.get("spec", {}).get("normalize", True)
            )
        )
        params = {
            "dimension": fit_dimension(method, raw_dim, n, dimension),
            "clusters": int(clusters), "nredo": 3, "divisor": 1 if normalize else 10,
        }  # fmt: skip
        code = TIPTOE_SOURCE / "dim-reduce" / "train_pca.py"
    else:
        pac_dim = fit_dimension(method, raw_dim, n, dimension)
        # Full-dimension inputs (e.g. SIFT, D=128) skip PCA entirely and use the raw vectors.
        params = {"dimension": pac_dim, "degree": PACMANN_DEGREE, "pca": pac_dim < raw_dim}
        code = PACMANN_ACCURACY
    if not code.is_file():
        raise FileNotFoundError(f"{code} is missing; run `python native/build.py --protocols {method}{'-accuracy' * (method == 'pacmann')}`")
    return {
        "method": method,
        "params": params,
        "inputs": {name: manifest["sha256"][name] for name in ("vectors.npy", "query_vectors.npy")},
        "code_sha256": sha256_file(code),
        "device": "cpu" if method == "amora" or not _fit_devices(gpu)[0] else "gpu",
        "versions": {"numpy": np.__version__} if method == "amora" else _fit_versions(),
    }


def _fitted_files(root: Path) -> list[Path]:
    """Every fit output under root (results/, reports, and the fit manifest itself are excluded)."""
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.name != FIT_MANIFEST
        and "results" not in p.relative_to(root).parts
        and not p.name.startswith("report.")
        and p.name != "summary.md"
    )


class _IdentityProjection:
    """Pacmann input at full dimension without PCA: identity basis, zero mean, raw float32 vectors."""

    def __init__(self, dim: int) -> None:
        self.components_ = np.eye(dim, dtype=np.float32)
        self.mean_ = np.zeros(dim, dtype=np.float32)

    def transform(self, block: np.ndarray) -> np.ndarray:
        return np.asarray(block, dtype=np.float32)


def _save_go(path: Path, array: np.ndarray) -> None:
    """Write ``array`` as the float64 ``.npy`` that the Pacmann harness's gonpy loader reads."""
    target = np.lib.format.open_memmap(path, mode="w+", dtype="float64", shape=array.shape)
    target[:] = array
    target.flush()


def _write_uncentered_pacmann_arrays(folder: Path, x: np.ndarray, q: np.ndarray) -> None:
    """Write ``{documents,queries}_uncentered{,_go}.npy``: ``x``/``q`` @ the PCA basis without centering (IP search)."""
    basis = np.load(folder / "components.npy")
    for name, arr in (("documents", x), ("queries", q)):
        proj = np.asarray(arr @ basis, dtype=np.float32)
        np.save(folder / f"{name}_uncentered.npy", proj)
        _save_go(folder / f"{name}_uncentered_go.npy", proj)


def fit(inputs_dir: str | Path, root: str | Path, identity: dict[str, Any], *, gpu: str = "auto") -> Path:
    """Fit ``identity["method"]`` from prepared inputs into fitted dir ``root``.

    - Tiptoe: upstream ``train_pca(adjust_precision(x))`` (``NEW_DIM`` injected), round(32x) 5-bit codes, faiss
      ``Kmeans(K, nredo=3)`` on GPU when available (else every CPU), top-2 L2 assignment and upstream's
      20th-percentile boundary duplication.
    - Pacmann: centered ``PCA(d, svd_solver="randomized", random_state=0)``, float64 ``*_go.npy``, and the degree-32 graph from upstream
      ``graphann.BuildGraph`` via ``pacmann-accuracy -q 0``.
    - Amora: ``amora-harness -mode fit`` over the raw vectors into ``amora/index.hnsw_q8`` on every resolved CPU.

    Invariant: writes the fitted-dir layout plus ``config.json`` and a sealed ``fit.json`` (identity + sha256).
    """
    root, method, params = Path(root), identity["method"], identity["params"]
    if method == "amora":
        return _fit_amora(inputs_dir, root, identity)
    import faiss
    from sklearn.decomposition import PCA

    x, q, *_ = load_inputs(inputs_dir)
    d = params["dimension"]
    use_gpu, cpus = _fit_devices(gpu)
    faiss.omp_set_num_threads(cpus)
    out = root / method
    if method == "tiptoe":
        funcs = artifact_functions(
            TIPTOE_SOURCE / "dim-reduce" / "train_pca.py",
            {"train_pca", "adjust_precision"},
            {"PCA": PCA, "numpy": np, "NEW_DIM": d},
            replacements=[('svd_solver="full"', 'svd_solver="randomized", random_state=0')],
        )
        projected_arrays(
            out,
            x,
            q,
            funcs["train_pca"](funcs["adjust_precision"](x)),
            tiptoe=True,
            divisor=params.get("divisor", 1),
        )
        kmeans = faiss.Kmeans(x.shape[1], params["clusters"], nredo=params["nredo"], verbose=False, gpu=use_gpu)
        dense = np.ascontiguousarray(x, dtype=np.float32)
        kmeans.train(dense)
        np.save(out / "centroids.npy", kmeans.centroids)
        distances, assignments = kmeans.index.search(dense, 2)
        rows, offsets = boundary_members(distances, assignments, params["clusters"])
        np.save(out / "members.npy", rows.astype(np.int32))
        np.save(out / "offsets.npy", offsets)
        write_json(out / "layout.json", {"K": params["clusters"], "assignments": len(rows),
                                         "duplication_fraction": len(rows) / len(x) - 1,
                                         "max_cluster_size": int(np.diff(offsets).max())})  # fmt: skip
    else:
        model = (
            PCA(n_components=d, svd_solver="randomized", random_state=0).fit(x)
            if params.get("pca", True)
            else _IdentityProjection(x.shape[1])
        )
        projected_arrays(out, x, q, model)
        for name in ("documents", "queries"):
            _save_go(out / f"{name}_go.npy", np.load(out / f"{name}.npy", mmap_mode="r"))
        graph = root / "pacmann_graph.npy"
        cpuset_arg = _resolve_execution_cpuset(32)
        subprocess.run(
            ["taskset", "-c", cpuset_arg, str(PACMANN_ACCURACY), "-n", str(len(x)), "-d", str(d), "-q", "0",
             "-input", str(out / "documents_go.npy"), "-graph", str(graph), "-out", str(root)],
            check=True, capture_output=True, text=True,
        )  # fmt: skip
        shutil.rmtree(root / "pacmann.ngt", ignore_errors=True)  # NGT scratch index, not part of the fit.
        _write_uncentered_pacmann_arrays(out, x, q)
    return _seal_fit(root, identity, {
        "inputs": str(Path(inputs_dir).resolve()),
        "clusters": params.get("clusters"),
        method: {**params, **({"normalize_after_pca": False} if method == "pacmann" else {})},
        "pacmann_binary": str(PACMANN_ACCURACY) if method == "pacmann" else None,
        "binary_sha256": identity["code_sha256"] if method == "pacmann" else None,
        "environment": {**identity["versions"], "device": identity["device"]},
        "fidelity": FIDELITY_NOTE,
    })  # fmt: skip


def _seal_fit(root: Path, identity: dict[str, Any], config: dict[str, Any]) -> Path:
    """Write ``config.json``, then ``fit.json`` sealing identity and the sha256 of every fitted file under root."""
    write_json(root / "config.json", config)
    write_json(root / FIT_MANIFEST, {
        "identity": identity,
        "sha256": {str(p.relative_to(root)): sha256_file(p) for p in _fitted_files(root)},
    })  # fmt: skip
    return root


def _run_amora(binary: str | Path, mode: str, max_cpus: int, *flags: str) -> None:
    """Run ``binary -mode MODE FLAGS`` under taskset on the resolved cpuset, with one OpenMP thread per CPU."""
    from bench.hosts import parse_cpuset

    cpuset_arg = _resolve_execution_cpuset(max_cpus)
    threads = str(len(parse_cpuset(cpuset_arg)))
    subprocess.run(["taskset", "-c", cpuset_arg, str(binary), "-mode", mode, *flags, "-threads", threads], check=True)


def _fit_amora(inputs_dir: str | Path, root: Path, identity: dict[str, Any]) -> Path:
    """Build ``root/amora/index.hnsw_q8`` with ``amora-harness -mode fit`` on every resolved CPU, then seal the fit."""
    params, vectors = identity["params"], Path(inputs_dir) / "vectors.npy"
    n, raw_dim = np.load(vectors, mmap_mode="r").shape
    (root / "amora").mkdir(parents=True, exist_ok=True)
    _run_amora(
        AMORA_HARNESS, "fit", 32,
        "-input", str(vectors), "-index", str(root / "amora" / "index.hnsw_q8"), "-clusters", str(params["clusters"]),
        "-m", str(params["m"]), "-ef-construction", str(params["ef_construction"]),
        "-normalize", str(int(params["normalize"])),
    )  # fmt: skip
    return _seal_fit(root, identity, {
        "inputs": str(Path(inputs_dir).resolve()),
        "clusters": params["clusters"],
        "documents": int(n),
        "dimension": int(raw_dim),
        "amora": params,
        "amora_binary": str(AMORA_HARNESS),
        "binary_sha256": identity["code_sha256"],
        "environment": {**identity["versions"], "device": identity["device"]},
        "fidelity": AMORA_FIDELITY_NOTE,
    })  # fmt: skip


def cached_fit(
    inputs_dir: str | Path,
    method: str,
    *,
    clusters: int | None = None,
    dimension: int | None = None,
    gpu: str = "auto",
    cache_root: str | Path | None = None,
) -> Path:
    """Return the fitted dir for (inputs, method, params, code, device, versions), fitting it on a cache miss.

    The dir is ``<cache_root or inputs_dir/fits>/<method>-<key16>``. A hit is reused only after its identity and
    every sha256 in ``fit.json`` check out; a corrupted hit raises instead of silently refitting.
    """
    identity = fit_identity(inputs_dir, method, clusters=clusters, dimension=dimension, gpu=gpu)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    root = Path(cache_root or Path(inputs_dir) / "fits") / f"{method}-{key}"
    if (root / FIT_MANIFEST).is_file():
        sealed = _read_json(root / FIT_MANIFEST)
        files = {str(p.relative_to(root)) for p in _fitted_files(root)}
        try:
            if sealed["identity"] != identity or files != set(sealed["sha256"]):
                raise ValueError("identity or file set changed")
            verify_hashes(root, sealed)
        except ValueError as err:
            raise ValueError(f"cached fit {root} does not match its fit.json ({err}); delete it to refit") from None
        return root
    with staged_dir(root) as stage:
        fit(inputs_dir, stage, identity, gpu=gpu)
    return root


def tiptoe_search(root: str | Path) -> dict[str, Any]:
    """Run upstream Tiptoe single-cluster search over prepared projected arrays.

    Invariant: evaluates routed single-cluster rankings via ``evaluate_rankings``.
    """
    root_dir = Path(root)
    cfg = _read_json(root_dir / "config.json")
    inputs, out = Path(cfg["inputs"]), root_dir / "tiptoe"
    q = np.load(inputs / "query_vectors.npy")
    codes, query_codes = (
        np.load(out / "documents.npy", mmap_mode="r"),
        np.load(out / "queries.npy"),
    )
    centroids = np.load(out / "centroids.npy")
    members, offsets = np.load(out / "members.npy"), np.load(out / "offsets.npy")
    routed = np.argmax(np.round(q * 32) @ centroids.T, axis=1)
    funcs = artifact_functions(
        TIPTOE_SOURCE / "cluster" / "kmeans" / "search.py",
        {"find_nearest_docs"},
        {"numpy": np},
    )
    rankings = []
    for qi, cluster in enumerate(routed.tolist()):
        positions = members[offsets[cluster] : offsets[cluster + 1]]
        scores = codes[positions] @ query_codes[qi]
        top = list(funcs["find_nearest_docs"](scores, 100))
        top.sort(key=lambda i: -int(scores[i]))
        rankings.append(positions[complete_ranking(scores, top)])
    return evaluate_rankings(inputs, root_dir / "results", "tiptoe", rankings)


def pacmann_search(root: str | Path) -> list[dict[str, Any]]:
    """Run compiled Pacmann Go search binary and evaluate all 4 variants.

    Variants:
      1. pacmann (upstream: centered PCA, L2 graph, L2 search, partition drops)
      2. pacmann_no_partition_drops (upstream: centered PCA, L2 graph, L2 search, no drops)
      3. pacmann_uncentered_ip (uncentered PCA, L2 graph, IP search, partition drops)
      4. pacmann_uncentered_ip_no_partition_drops (uncentered PCA, L2 graph, IP search, no drops)

    Invariant: verifies ``pacmann_binary`` SHA-256 before executing and evaluates all 4 modes.
    """
    root_dir = Path(root)
    cfg = _read_json(root_dir / "config.json")
    if sha256_file(cfg["pacmann_binary"]) != cfg["binary_sha256"]:
        raise ValueError("Pacmann binary changed after launch")
    folder, out = root_dir / "pacmann", root_dir / "results"
    out.mkdir(parents=True, exist_ok=True)
    x, q = (
        np.load(folder / "documents.npy", mmap_mode="r"),
        np.load(folder / "queries.npy", mmap_mode="r"),
    )
    cpuset_arg = _resolve_execution_cpuset(16)
    graph = root_dir / "pacmann_graph.npy"

    if not (folder / "documents_uncentered_go.npy").is_file():
        _write_uncentered_pacmann_arrays(folder, *load_inputs(cfg["inputs"])[:2])
    # Upstream L2 search over centered PCA, then IP search over the uncentered projection; each run writes both
    # the partition-drop and the no-drop rankings.
    for metric, suffix in (("l2", ""), ("ip", "_uncentered")):
        subprocess.run(
            ["taskset", "-c", cpuset_arg, cfg["pacmann_binary"], "-metric", metric,
             "-input", str(folder / f"documents{suffix}_go.npy"), "-query", str(folder / f"queries{suffix}_go.npy"),
             "-out", str(out), "-graph", str(graph), "-n", str(len(x)), "-q", str(len(q)), "-d", str(x.shape[1])],
            check=True,
        )  # fmt: skip
    names = [f"pacmann{ip}{drops}" for ip in ("", "_uncentered_ip") for drops in ("", "_no_partition_drops")]
    return [evaluate_rankings(cfg["inputs"], out, name, np.load(out / f"{name}_ranks.npy")) for name in names]


def amora_search(
    root: str | Path, *, bv: int | None = None, bn: int | None = None, iterations: int | None = None
) -> dict[str, Any]:
    """Run ``amora-harness -mode search`` (plaintext Amora routing + quantized scoring) over the fitted index.

    bv / bn / iterations override the index's search point (None = upstream default). Results are labelled ``amora``
    for the default point and ``amora_bv<Bv>_bn<Bn>_t<T>`` for an explicit one; a fully explicit DEFAULT_POINT is
    written under both labels. Invariant: verifies ``amora_binary`` SHA-256 before executing and evaluates the
    corpus-id rankings via ``evaluate_rankings``.
    """
    root_dir = Path(root)
    cfg = _read_json(root_dir / "config.json")
    if sha256_file(cfg["amora_binary"]) != cfg["binary_sha256"]:
        raise ValueError("Amora binary changed after the fit")
    point = {"bv": bv, "bn": bn, "iterations": iterations}
    given = {k: int(v) for k, v in point.items() if v is not None}
    resolved = tuple(given.get(k, d) for k, d in zip(point, amora_sys.DEFAULT_POINT))
    labels = (["amora"] if not given or resolved == amora_sys.DEFAULT_POINT else []) + (
        [amora_sys.point_label(*resolved)] if given else []
    )
    out = root_dir / "results"
    out.mkdir(parents=True, exist_ok=True)
    ranks_path = out / f"{labels[-1]}_ranks.npy"
    _run_amora(
        cfg["amora_binary"], "search", 16,
        "-index", str(root_dir / "amora" / "index.hnsw_q8"), "-query", str(Path(cfg["inputs"]) / "query_vectors.npy"),
        "-out", str(ranks_path), *amora_sys.point_flags(given),
    )  # fmt: skip
    ranks = np.load(ranks_path)
    return [evaluate_rankings(cfg["inputs"], out, label, ranks, given) for label in labels][-1]


def _summary_order(path: Path) -> tuple[str, tuple[int, ...]]:
    """Report order: by method name, with Amora's default first and its (Bv, Bn, T) points sorted by (T, Bv, Bn)."""
    point = amora_sys.parse_point(path.name.removesuffix("_summary.json"))
    return (path.name, ()) if point is None else ("amora_summary.json", (point[2], point[0], point[1]))


def report(root: str | Path) -> dict[str, Any]:
    """Aggregate ``results/*_summary.json`` into ``report.json``, ``report.csv``, and ``report.dat``.

    Invariant: writes ``report.json``, ``report.csv``, and ``report.dat`` under ``root``.
    """
    root_dir = Path(root)
    rows = [
        _read_json(p) for p in sorted((root_dir / "results").glob("*_summary.json"), key=_summary_order)
    ]
    payload = {"config": _read_json(root_dir / "config.json"), "results": rows}
    write_json(root_dir / "report.json", payload)
    table = [
        {
            "method": r["method"],
            "queries": r["queries"],
            **{k: r.get(k) for k in METRICS},
        }
        for r in rows
    ]
    write_table(root_dir / "report.csv", table)
    write_table(root_dir / "report.dat", table, delimiter="\t")
    md_lines = [
        "| Method | Queries | MRR@10 | MRR@50 | MRR@100 | Recall@10 | Recall@50 | Recall@100 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['method']}` | {r['queries']:,} | "
            f"{r.get('RR@10', 0)*100:.2f}% | {r.get('RR@50', 0)*100:.2f}% | {r.get('RR@100', 0)*100:.2f}% | "
            f"{r.get('R@10', 0)*100:.2f}% | {r.get('R@50', 0)*100:.2f}% | {r.get('R@100', 0)*100:.2f}% |"
        )
    (root_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for upstream artifact accuracy stages.

    Invariant: ``prepare`` prints the (cached) fitted root for ``--inputs``; ``search``/``report`` run on ``--root``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "search", "report"))
    parser.add_argument("--root", type=Path, default=None, help="fitted root (search/report)")
    parser.add_argument("--method", choices=("tiptoe", "pacmann", "amora"), default="tiptoe")
    parser.add_argument("--inputs", type=Path, default=None, help="palette prepare folder (prepare)")
    parser.add_argument("--clusters", type=int, default=None, help="Tiptoe/Amora K (prepare; default: Tiptoe about sqrt(N), Amora sqrt(N/D))")
    parser.add_argument("--dimension", type=int, default=None, help="projected dimension (prepare)")
    parser.add_argument("--gpu", choices=("auto", "yes", "no"), default="auto")
    parser.add_argument("--cache-root", type=Path, default=None, help="default: <inputs>/fits")
    parser.add_argument("--bv-values", nargs="+", type=int, default=None, help="Amora clusters per round (search)")
    parser.add_argument("--bn-values", nargs="+", type=int, default=None, help="Amora subgroups per round (search)")
    parser.add_argument("--t-values", nargs="+", type=int, default=None, help="Amora rounds T (search)")
    parser.add_argument("--amora-grid", action="store_true",
                        help="sweep unset Amora axes over Bv, Bn in {2,3,4} x T in {2,3,5} (search)")  # fmt: skip
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        if args.inputs is None:
            parser.error("prepare needs --inputs")
        root = cached_fit(
            args.inputs, args.method, clusters=args.clusters, dimension=args.dimension, gpu=args.gpu,
            cache_root=args.cache_root,
        )  # fmt: skip
        print(root)
        return 0
    if args.root is None:
        parser.error(f"{args.stage} needs --root")
    points = amora_sys.grid_points(args.bv_values, args.bn_values, args.t_values, full=args.amora_grid)
    if args.stage == "report":
        report(args.root)
    elif args.method == "amora" and points:
        for bv, bn, t in points:
            amora_search(args.root, bv=bv, bn=bn, iterations=t)
    else:
        {"tiptoe": tiptoe_search, "pacmann": pacmann_search, "amora": amora_search}[args.method](args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
