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

"""End-to-end loopback TCP timing for the Palette geometry grid and the Tiptoe / Pacmann / Amora baselines.

Subcommands:

- ``palette``: run ``pal-inspire`` at T in {1, 32} over the full 176-geometry grid
  (B in {48, 96, 192} x Γ in {0.5, 1, 2, 4, 8, 16, 32} MiB x each cell's ``alpha_grid`` α values), numbered
  ``g001``..``g176`` in grid order (``--extra-points`` are numbered after). Each geometry's ``workload.bin`` / ``client.pal`` is built once from the cached
  layout and PQ fit (fitting on a cache miss), shared by its runs, and deleted afterwards; ``job.json`` is kept and copied into each run,
  which ``bench.run.verify_run`` checks (bit-exact results, 0 B cost delta) into ``verify.json``.
  Other corpora pass their ``experiments.payload`` grid / index flags; see ``experiments/scripts/run_sift_timing.sh``.
- ``baselines``: run ``pacmann_t1`` and ``tiptoe_t1`` (or e.g. ``amora_t1``) on the same timed queries from their
  cached fits; ``--amora-grid`` / ``--bv-values`` / ``--bn-values`` / ``--t-values`` expand ``amora_t<T>`` into one
  ``amora_bv<Bv>_bn<Bn>_t<iters>_t<T>`` run per (Bv, Bn, iters) point. ``pacmann_h<H>_t1`` runs Pacmann at H max hops
  (default 20); ``--amora-k`` / ``--amora-ef`` set Amora's client search knobs (default 100 / 100; paper 10 / 50).
  ``--pacmann-fit`` / ``--amora-fit`` / ``--tiptoe-fit`` reuse existing fits (e.g. SIFT at ``--dimension 128``).
- ``status``: count complete / partial / missing runs.
- ``list-runs``: print every complete run directory (sorted; Palette then baselines), for ``bench.aggregate``.
- ``export``: copy each complete run's ``manifest.json`` / ``records.jsonl`` / ``*_meta.json`` (Palette runs: plus
  ``job.json`` / ``verify.json``) into a snapshot tree such as ``artifacts/msmarco_tasb/tcp_bench``.

Every run issues WARMUPS warmup queries followed by the first TIMED_QUERIES dev queries over loopback TCP, with the
server pinned per ``bench/hosts.json`` (32-core offline setup at T=1, CPU-pinned online serving). Runs are
idempotent: a run directory whose ``records.jsonl`` holds WARMUPS + TIMED_QUERIES valid records (and a
``manifest.json``) is skipped, and any other existing run directory is deleted before it is re-run.

Layout under ``--out``::

    palette_tcp/<gNNN_bB_<Γ>mib_a<α>>/job.json
    palette_tcp/<geom>/pal-inspire_t<T>/{manifest.json,records.jsonl,job.json,verify.json,server.jsonl,client.jsonl,*.out.log}
    baselines/tcp_bench/<label>_t<T>/{manifest.json,records.jsonl,<system>_meta.json,...}   (label: system or point)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bench.jobs import PAL_META_FILE
from bench.records import read_records_jsonl, validate_records
from bench.systems import amora as amora_sys
from bench.systems import fitted, get_adapter
from bench.systems import pacmann as pacmann_sys
from bench.systems.base import check_bundle_rows
from experiments.helpers import data_root
from palette.metrics.bytes import (
    DEFAULT_ALPHA,
    DEFAULT_RHO,
    GeometryPlan,
    InfeasibleGeometry,
    alpha_grid,
    plan_geometry,
)
from palette.metrics.server_work import positive_float

DOCUMENTS = 3_213_835
DIMENSION = 768
OPQ_DIM = 384
DTYPE = "int8"
COLORING = "localsearch"
RHO = DEFAULT_RHO
METRIC = "ip"
TRAIN_SIZE = 1_000_000
SEED = 0
TOPK = 10
WARMUPS = 3
TIMED_QUERIES = 25
EXPECTED_RECORDS = WARMUPS + TIMED_QUERIES

DEFAULT_BYTES_PER_DOC = (48, 96, 192)
DEFAULT_BUDGETS_MIB = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
PAL_SYSTEM = "pal-inspire"
DEFAULT_THREADS = (1, 32)
# (system, threads) baseline runs: both harnesses serve online queries on one CPU (Tiptoe prepares on SETUP_CPUS).
DEFAULT_BASELINES = (("pacmann", 1), ("tiptoe", 1))
BASELINE_SYSTEMS = ("pacmann", "tiptoe", "amora")
BASELINE_DIMENSION = 192
TIPTOE_CLUSTERS = 1280
TIPTOE_HINT_MB = 500

PALETTE_DIR = "palette_tcp"
BASELINE_DIR = Path("baselines") / "tcp_bench"
JOB_FILES = ("workload.bin", "client.pal")
QUERY_ARRAYS = frozenset({"queries.npy", "queries_go.npy"})
COMPLETE_RUN_PATTERNS = (f"{PALETTE_DIR}/g*/*_t*", f"{BASELINE_DIR.as_posix()}/*_t*")  # Palette, then baselines


def default_output_root() -> Path:
    """Return ``$DATA_ROOT/msmarco_tasb`` (``DATA_ROOT`` defaults to ``data``), the default timing output root."""
    return data_root() / "msmarco_tasb"


def geometry_name(index: int, bytes_per_doc: int, budget_mib: float, alpha: float) -> str:
    """Return the run-directory name ``gNNN_bB_<Γ>mib_a<α>`` (e.g. ``g001_b48_0.5mib_a1``)."""
    return f"g{index:03d}_b{bytes_per_doc}_{budget_mib:g}mib_a{alpha:g}"


@dataclass(frozen=True)
class IndexSettings:
    """Corpus-level index settings shared by every geometry of a grid (defaults: MS MARCO Document, TAS-B).

    Invariant: matches the ``experiments.payload`` ``--opq-dim`` / ``--metric`` / ``--train-size`` /
    ``--kmeans-train-size`` / ``--rho`` of the swept StageCache (``kmeans_train_size=None`` fits
    K-means on all rows); ``rho`` fixes each cell's ``alpha_grid``.
    """

    opq_dim: int | None = OPQ_DIM
    metric: str = METRIC
    train_size: int | None = TRAIN_SIZE
    kmeans_train_size: int | None = None
    rho: float = RHO


DEFAULT_SETTINGS = IndexSettings()


@dataclass(frozen=True)
class Geometry:
    """One numbered point ``(B, Γ, α)`` of the timing grid with its planned index geometry."""

    index: int
    bytes_per_doc: int
    budget_mib: float
    alpha: float
    plan: GeometryPlan
    settings: IndexSettings = DEFAULT_SETTINGS

    @property
    def name(self) -> str:
        return geometry_name(self.index, self.bytes_per_doc, self.budget_mib, self.alpha)

    @property
    def budget_bytes(self) -> int:
        return round(self.budget_mib * (1 << 20))

    def manifest_geometry(
        self, documents: int = DOCUMENTS, dimension: int = DIMENSION
    ) -> dict[str, Any]:
        """Return the ``manifest.json`` geometry block: ``(N, D, B, α, α̂, ρ, K, H, P, Γ bytes)``."""
        return {
            "documents": int(documents),
            "dimension": int(dimension),
            "bytes_per_doc": self.bytes_per_doc,
            "alpha": self.alpha,
            "alpha_hat": self.plan.alpha_hat,
            "rho": self.settings.rho,
            "k": self.plan.n_clusters,
            "h": self.plan.max_cluster_size,
            "p": self.plan.n_probe,
            "budget_bytes": self.budget_bytes,
        }

    def index_config(self) -> Any:
        """Return the ``IndexConfig`` the accuracy sweep evaluated for this geometry."""
        from experiments.helpers import index_config

        return index_config(
            n_probe=self.plan.n_probe, coloring=self.plan.coloring, n_clusters=self.plan.n_clusters,
            max_cluster_size=self.plan.max_cluster_size, m_subvectors=self.bytes_per_doc, dtype=DTYPE,
            opq_dim=self.settings.opq_dim, metric=self.settings.metric, train_size=self.settings.train_size, seed=SEED,
        )  # fmt: skip


def plan_grid(
    documents: int = DOCUMENTS,
    dimension: int = DIMENSION,
    *,
    bytes_per_doc: Sequence[int] = DEFAULT_BYTES_PER_DOC,
    budgets_mib: Sequence[float] = DEFAULT_BUDGETS_MIB,
    alphas: Sequence[float] | None = None,
    extra: Sequence[tuple[float, int, float]] = (),
    settings: IndexSettings = DEFAULT_SETTINGS,
) -> list[Geometry]:
    """Plan the B x Γ x α grid in (B, Γ, α) order, numbering feasible points from 1, then the ``extra`` points.

    ``alphas=None`` uses each ``(Γ, B)`` cell's ``alpha_grid`` (``settings.rho``); explicit
    ``alphas`` keep only ``alpha_feasible`` values. ``extra`` holds additional ``(Γ MiB, B, α)`` points,
    numbered after the grid so g001.. never renumber.
    Invariant: with the defaults on MS MARCO Document (TAS-B) this returns the 176 geometries g001..g176.
    Filter with select_geometries rather than shrinking the grid so the numbering never changes.
    """

    explicit_alphas = None if alphas is None else [positive_float("alphas values", a) for a in alphas]

    def _plan(g: float, b: int, alpha: float) -> GeometryPlan:
        return plan_geometry(
            documents,
            dimension,
            round(float(g) * (1 << 20)),
            int(b),
            alpha=alpha,
            rho=settings.rho,
            dtype=DTYPE,
            opq_dim=settings.opq_dim,
            n_train=settings.train_size,
            coloring=COLORING,
        )

    grid: list[Geometry] = []
    for b in bytes_per_doc:
        for g in budgets_mib:
            try:
                k = _plan(g, b, DEFAULT_ALPHA).n_clusters
            except InfeasibleGeometry:
                continue
            cell = (
                alpha_grid(documents, k, rho=settings.rho)
                if explicit_alphas is None
                else explicit_alphas
            )
            for alpha in cell:
                try:
                    plan = _plan(g, b, alpha)
                except InfeasibleGeometry:
                    continue
                if plan.alpha_feasible:
                    grid.append(Geometry(len(grid) + 1, int(b), float(g), float(alpha), plan, settings))
    for g, b, alpha in extra:
        plan = _plan(g, b, alpha)
        if not plan.alpha_feasible:
            raise InfeasibleGeometry(f"extra point Γ={g:g} MiB, B={b}, α={alpha:g} is below sqrt(ρN)/K")
        grid.append(Geometry(len(grid) + 1, int(b), float(g), float(alpha), plan, settings))
    return grid


def ordered_geom_ids(tokens: Iterable[str]) -> list[int]:
    """Parse geometry selectors (``g007``, ``7``, ``g001_b48_0.5mib_a1``, or ranges ``g001-g010``) into indices.

    Invariant: returns each index once, in order of first appearance (ranges expand in ascending order).
    """

    def one(token: str) -> int:
        head = token.strip().lower().split("_", 1)[0].removeprefix("g")
        if not head.isdigit():
            raise ValueError(
                f"invalid geometry selector {token!r} (expected e.g. g007, 7, or g001-g010)"
            )
        return int(head)

    ids: dict[int, None] = {}
    for raw in tokens:
        for token in str(raw).split(","):
            if not token.strip():
                continue
            if "-" in token:
                lo, hi = (one(part) for part in token.split("-", 1))
                if lo > hi:
                    raise ValueError(f"empty geometry range {token!r}")
                ids.update(dict.fromkeys(range(lo, hi + 1)))
            else:
                ids[one(token)] = None
    return list(ids)


def select_geometries(
    grid: Sequence[Geometry],
    *,
    alpha_values: Iterable[float] | None = None,
    b_values: Iterable[int] | None = None,
    budgets_mib: Iterable[float] | None = None,
    geom_ids: Iterable[str] | None = None,
    keep_order: bool = False,
) -> list[Geometry]:
    """Filter the grid and order it for execution; invariant: geometry numbering is preserved.

    The default order is (α, B, Γ), cheapest first. With keep_order and geom_ids, geometries run in the order geom_ids lists them.
    """
    alphas = None if alpha_values is None else {float(a) for a in alpha_values}
    bs = None if b_values is None else {int(b) for b in b_values}
    gs = None if budgets_mib is None else {float(g) for g in budgets_mib}
    order = None if geom_ids is None else ordered_geom_ids(geom_ids)
    ids = None if order is None else set(order)
    chosen = [
        geo
        for geo in grid
        if (alphas is None or geo.alpha in alphas)
        and (bs is None or geo.bytes_per_doc in bs)
        and (gs is None or geo.budget_mib in gs)
        and (ids is None or geo.index in ids)
    ]
    if keep_order and order is not None:
        rank = {index: pos for pos, index in enumerate(order)}
        return sorted(chosen, key=lambda geo: rank[geo.index])
    return sorted(chosen, key=lambda geo: (geo.alpha, geo.bytes_per_doc, geo.budget_mib))


def run_dir_name(system: str, threads: int) -> str:
    """Return the run-directory name ``<system>_t<threads>`` (system may be a run label such as an Amora point)."""
    return f"{system}_t{int(threads)}"


def run_system(label: str) -> str:
    """Adapter system of a run label: ``amora_bv2_bn3_t5`` -> ``amora``, ``pacmann_h16`` -> ``pacmann``; system names
    map to themselves."""
    return label.split("_", 1)[0]


def count_valid_records(run_dir: Path, system: str, *, warmups: int = WARMUPS) -> int:
    """Return how many records ``run_dir/records.jsonl`` holds, or 0 if it is missing, unreadable, or invalid.

    Invariant: a nonzero count means every record validates against the adapter of ``run_system(system)`` and
    exactly ``warmups`` of them are warmups.
    """
    path = Path(run_dir) / "records.jsonl"
    if not path.is_file():
        return 0
    try:
        records = read_records_jsonl(path)
        validate_records(records, get_adapter(run_system(system)).not_applicable)
    except (OSError, ValueError, KeyError, TypeError):
        return 0
    if sum(1 for r in records if r.is_warmup) != warmups:
        return 0
    return len(records)


def run_complete(
    run_dir: Path, system: str, *, warmups: int = WARMUPS, timed: int = TIMED_QUERIES
) -> bool:
    """Return whether run_dir is a finished run: ``manifest.json`` plus warmups + timed valid records."""
    run_dir = Path(run_dir)
    return (run_dir / "manifest.json").is_file() and count_valid_records(
        run_dir, system, warmups=warmups
    ) == (warmups + timed)


def run_oom(run_dir: Path) -> bool:
    """Return whether ``run_dir/manifest.json`` records a skipped ``oom`` run."""
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status") == "oom"
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def run_state(run_dir: Path, system: str) -> str:
    """Return ``'complete'``, ``'oom'``, ``'partial'`` (exists but incomplete), or ``'missing'`` for run_dir."""
    if run_complete(run_dir, system):
        return "complete"
    if run_oom(run_dir):
        return "oom"
    return "partial" if Path(run_dir).exists() else "missing"


def clear_partial(run_dir: Path) -> bool:
    """Delete an incomplete run directory (or stray file); invariant: returns whether anything was removed."""
    run_dir = Path(run_dir)
    if run_dir.is_symlink() or run_dir.is_file():
        run_dir.unlink()
        return True
    if run_dir.is_dir():
        shutil.rmtree(run_dir)
        return True
    return False


def palette_runs(
    out_root: Path, geometry: Geometry, threads: Sequence[int]
) -> list[tuple[str, int, Path]]:
    """Return (``PAL_SYSTEM``, threads, run_dir) for every thread count of geometry, in that order."""
    geom_dir = Path(out_root) / PALETTE_DIR / geometry.name
    return [(PAL_SYSTEM, int(t), geom_dir / run_dir_name(PAL_SYSTEM, t)) for t in threads]


def baseline_runs(
    out_root: Path, baselines: Sequence[tuple[str, int]]
) -> list[tuple[str, int, Path]]:
    """Return (system, threads, run_dir) for every baseline run."""
    return [
        (s, int(t), Path(out_root) / BASELINE_DIR / run_dir_name(s, t))
        for s, t in baselines
    ]


def find_complete_runs(out_root: Path, patterns: Iterable[str]) -> list[Path]:
    """Return every complete (or recorded oom) run dir matching ``patterns`` (globs under out_root), sorted per pattern, in order."""
    root = Path(out_root)
    found: list[Path] = []
    for pattern in patterns:
        for run_dir in sorted(root.glob(pattern)):
            system = run_dir.name.rsplit("_t", 1)[0]
            if run_dir.is_dir() and (run_complete(run_dir, system) or run_oom(run_dir)):
                found.append(run_dir)
    return found


def completed_run_dirs(out_root: Path) -> list[Path]:
    """Return every complete run under out_root: Palette runs sorted by path, then baselines sorted by path.

    Invariant: this order reproduces the published ``comparison.csv`` row order when passed to bench.aggregate.
    """
    return find_complete_runs(out_root, COMPLETE_RUN_PATTERNS)


def copy_run_files(out_root: Path, dest: Path, run_dir: Path, files: Iterable[Path]) -> Path:
    """Copy the existing ``files`` into ``dest / run_dir.relative_to(out_root)``; returns that target dir."""
    target = Path(dest) / Path(run_dir).relative_to(out_root)
    target.mkdir(parents=True, exist_ok=True)
    for src in files:
        if src.is_file():
            shutil.copy2(src, target / src.name)
    return target


def export_artifacts(out_root: Path, dest: Path) -> list[Path]:
    """Copy the published subset of every complete run under out_root into dest (same relative layout).

    Per run: ``manifest.json``, ``records.jsonl`` (uncompressed), ``*_meta.json``, and (Palette runs) ``job.json`` and
    ``verify.json``.
    Raw ``server.jsonl`` / ``client.jsonl`` traces, ``*.out.log``, and ``.bin`` / ``.npy`` / ``.npz`` inputs are
    never copied. Invariant: returns the run directories exported (completed_run_dirs order).
    """
    names = ("manifest.json", "records.jsonl", PAL_META_FILE, "verify.json")
    return export_complete_runs(out_root, dest, COMPLETE_RUN_PATTERNS, names, meta_glob=True)


def export_complete_runs(
    out_root: Path, dest: Path, patterns: Iterable[str], names: Iterable[str], *, meta_glob: bool = False
) -> list[Path]:
    """Copy ``names`` (plus every ``*_meta.json`` with ``meta_glob``) of each complete run matching ``patterns``.

    Invariant: files land in ``dest / run_dir.relative_to(out_root)``; returns the ``find_complete_runs`` order.
    """
    runs = find_complete_runs(out_root, patterns)
    for run_dir in runs:
        metas = sorted(run_dir.glob("*_meta.json")) if meta_glob else ()
        copy_run_files(Path(out_root), dest, run_dir, (*(run_dir / n for n in names), *metas))
    return runs


def _pal_entry(
    threads: int,
    geometry: Geometry,
    config: dict[str, Any],
    profile: str,
    documents: int,
    dimension: int,
    *,
    bundle_rows: int | None = None,
) -> dict[str, Any]:
    check_bundle_rows(bundle_rows)
    cfg = dict(config)
    cfg_br = cfg.get("bundle_rows", None)
    check_bundle_rows(cfg_br)
    resolved_bundle_rows = bundle_rows if bundle_rows is not None else cfg_br
    if resolved_bundle_rows is not None:
        cfg["bundle_rows"] = resolved_bundle_rows
    else:
        cfg.pop("bundle_rows", None)
    return {
        "system": PAL_SYSTEM,
        "config": cfg,
        "geometry": geometry.manifest_geometry(documents, dimension),
        "threads": int(threads),
        "profile": profile,
        "warmups": WARMUPS,
        "repeats": 1,
    }


def _check_finished(run_dir: Path, system: str) -> None:
    if not run_complete(run_dir, system):
        count = count_valid_records(run_dir, system)
        raise RuntimeError(
            f"{run_dir}: expected {EXPECTED_RECORDS} valid records + manifest.json, found {count}"
        )


class Corpus:
    """Lazily loaded corpus vectors, timed queries, fingerprint, and stage caches (loaded on first pending run).

    ``vectors.npy`` is memory-mapped and never hashed (``load_inputs(verify=False)`` semantics; only shapes are
    checked when ``documents`` / ``dimension`` are given). release() drops the vectors mmap, queries, and every
    StageCache's in-memory layouts / PQ fits / tables between points; the next load() reopens them from disk and
    reuses the remembered fingerprint.
    """

    def __init__(
        self,
        inputs_dir: Path,
        cache_dirs: Sequence[Path],
        documents: int | None = None,
        dimension: int | None = None,
    ) -> None:
        self.inputs_dir = Path(inputs_dir)
        self.cache_dirs = [Path(d) for d in cache_dirs]
        self.documents, self.dimension = documents, dimension
        self._loaded: tuple[np.ndarray, np.ndarray, str, list[Any]] | None = None
        self._fingerprint: str | None = None

    def load(self) -> tuple[np.ndarray, np.ndarray, str, list[Any]]:
        """Return ``(vectors mmap, first TIMED_QUERIES queries, fingerprint, [StageCache per cache dir])``."""
        if self._loaded is None:
            from experiments.cache import StageCache, array_fingerprint

            vectors = np.load(self.inputs_dir / "vectors.npy", mmap_mode="r")
            planned = (
                vectors.shape[0] if self.documents is None else self.documents,
                vectors.shape[1] if self.dimension is None else self.dimension,
            )
            if vectors.shape != planned:
                raise ValueError(f"vectors {vectors.shape} != planned (documents, dimension) {planned}")
            queries = np.ascontiguousarray(
                np.load(self.inputs_dir / "query_vectors.npy", mmap_mode="r")[:TIMED_QUERIES]
            )
            if len(queries) != TIMED_QUERIES:
                raise ValueError(f"need {TIMED_QUERIES} queries, found {len(queries)}")
            if self._fingerprint is None:
                self._fingerprint = array_fingerprint(vectors)
            self._loaded = (vectors, queries, self._fingerprint, [StageCache(d) for d in self.cache_dirs])
        return self._loaded

    def release(self) -> None:
        """Drop the loaded arrays and stage caches so the benchmark processes run beside a small parent."""
        if self._loaded is not None:
            for cache in self._loaded[3]:
                cache.release()
        self._loaded = None
        gc.collect()


def build_geometry_index(
    vectors: np.ndarray, x_fp: str, cache: Any, geometry: Geometry
) -> Any:
    """Assemble geometry's Palette index from the stage cache (fitting the layout / PQ only on a cache miss).

    Invariant: uses the same ``base_layout`` / ``layout_colors`` / ``rep_pq`` cache keys as experiments.payload.
    """
    from palette.indexer import build_index

    cfg = geometry.index_config()
    layout = cache.cluster_layout(vectors, x_fp, cfg, kmeans_train_size=geometry.settings.kmeans_train_size)
    pq = cache.fit_pq_cached(vectors, x_fp, cfg.m_subvectors, cfg.n_bits, opq_dim=cfg.opq_dim, dtype=cfg.dtype,
                             train_size=cfg.train_size, seed=cfg.seed)  # fmt: skip
    return build_index(vectors, cfg, layout=layout, pq=pq)


@dataclass(frozen=True)
class PointSystem:
    """How ``run_points`` builds and runs one system's job per timing point.

    ``prepare(point, geom_dir, corpus)`` builds the point's job files in ``geom_dir`` (loading ``corpus`` itself)
    and returns ``entry(threads)``, the ``bench.run.execute_entry`` plan entry of one run; ``entry`` is first
    called after ``corpus.release()``. Each run dir gets ``copies`` (copied) and ``links`` (symlinked, removed after
    the run) from ``geom_dir``; ``scratch`` (files or dirs in ``geom_dir``) is deleted after the point's runs, even
    on failure. ``verify(run_dir)``, if set, checks each run and is written to ``verify.json``.
    """

    system: str
    subdir: str
    prepare: Callable[[Any, Path, Corpus], Callable[[int], dict[str, Any]]]
    links: tuple[str, ...]
    scratch: tuple[str, ...]
    copies: tuple[str, ...] = ()
    verify: Callable[[Path], dict[str, Any]] | None = None
    describe: Callable[[Any], str] = lambda point: point.name


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


# Fitted per-hop pal-inspire-server peak resident memory law (VmHWM across 36 hops, R^2 = 0.99903):
#   RSS_hop = 6.36 GiB (wave + 32-thread setup arena) + 1.103 * server_storage_bytes
#             + 3.062 GiB/MiB * download_bytes (PreprocessMatrixPackOutput<uint64_t, int32_t> hints).
RSS_HOP_BASE_BYTES = round(6.36 * (1 << 30))
RSS_STORAGE_FACTOR = 1.103
RSS_PACKING_PER_DOWNLOAD_BYTE = 3.062 * (1 << 10)
DEFAULT_RAM_FRACTION = 0.90


def mem_available_bytes() -> int:
    """``MemAvailable`` from ``/proc/meminfo`` in bytes."""
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def hop_server_ram_bytes(storage_bytes: int, download_bytes: int = 0) -> int:
    """Estimated peak resident bytes of one ``pal-inspire-server`` (base + condensed DB + PreprocessPacking hints)."""
    return RSS_HOP_BASE_BYTES + round(
        RSS_STORAGE_FACTOR * int(storage_bytes) + RSS_PACKING_PER_DOWNLOAD_BYTE * int(download_bytes)
    )


def one_hop_server_ram_estimate(job: Mapping[str, Any]) -> dict[str, int]:
    """Estimated resident bytes of a 1-hop ``pal-inspire`` server from ``job.json``'s ``costs``."""
    costs = job.get("costs", job)
    hop1 = hop_server_ram_bytes(int(costs.get("server_storage_bytes", 0)), int(costs.get("download_bytes", 0)))
    return {"hop1_bytes": hop1, "total_bytes": hop1}


def _write_oom_manifest(run_dir: Path, entry: Mapping[str, Any]) -> dict[str, Any]:
    from bench.run import collect_input_digests, git_revision, host_snapshot
    from palette.storage import write_json

    try:
        digests = collect_input_digests(run_dir)
    except ValueError:
        digests = {}
    manifest = {
        "system": str(entry["system"]),
        "status": "oom",
        "revision": git_revision(),
        "host_snapshot": host_snapshot(),
        "profile": str(entry.get("profile", "loopback")),
        "threads": int(entry.get("threads", 1)),
        "config": dict(entry["config"]),
        "geometry": dict(entry["geometry"]),
        "server_ram_estimate": dict(entry["server_ram_estimate"]),
        "mem_available_bytes": int(entry["mem_available_bytes"]),
        "ram_fraction": float(entry["ram_fraction"]),
        "input_digests": digests,
    }
    write_json(Path(run_dir) / "manifest.json", manifest, sort_keys=True)
    return manifest


def run_points(
    out_root: Path,
    points: Sequence[Any],
    spec: PointSystem,
    corpus: Corpus,
    *,
    threads: Sequence[int] = DEFAULT_THREADS,
    dry_run: bool = False,
    check_idle: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run every incomplete (point, threads) of ``spec.system``; returns counts of skipped / cleared / ran / planned.

    Invariant: complete (or recorded ``oom``) runs are skipped, incomplete run dirs are deleted first, each point's
    job is built once (``spec.prepare``) and the corpus / stage caches are released before its runs start; dry_run
    only reports.
    """
    from bench.run import execute_entry

    counts = {"skipped": 0, "cleared": 0, "ran": 0, "planned": 0}
    total = len(points)
    for pos, point in enumerate(points, start=1):
        geom_dir = Path(out_root) / spec.subdir / point.name
        runs = [(int(t), geom_dir / run_dir_name(spec.system, t)) for t in threads]
        todo = [(t, d) for t, d in runs if not (run_complete(d, spec.system) or run_oom(d))]
        counts["skipped"] += len(runs) - len(todo)
        header = f"[{pos}/{total}] {spec.describe(point)}"
        if not todo:
            log(f"{header}: all {len(runs)} runs complete, skipping")
            continue
        for t, run_dir in todo:
            action = "clear partial + run" if run_state(run_dir, spec.system) == "partial" else "run"
            log(f"{header}: {run_dir_name(spec.system, t)} {'would ' if dry_run else ''}{action}")
        counts["planned"] += len(todo)
        if dry_run:
            continue
        for _, run_dir in todo:
            counts["cleared"] += int(clear_partial(run_dir))
        geom_dir.mkdir(parents=True, exist_ok=True)
        try:
            entry = spec.prepare(point, geom_dir, corpus)
            # Free the index, corpus mmap, and cached layouts / PQ before the timed servers and client start.
            corpus.release()
            for t, run_dir in todo:
                run_dir.mkdir(parents=True, exist_ok=True)
                for name in spec.copies:
                    shutil.copy2(geom_dir / name, run_dir / name)
                plan_entry = entry(t)
                if plan_entry.get("status") == "oom":
                    _write_oom_manifest(run_dir, plan_entry)
                    counts["skipped"] += 1
                    counts["oom"] = counts.get("oom", 0) + 1
                    ram = plan_entry["server_ram_estimate"]
                    avail = plan_entry["mem_available_bytes"]
                    log(
                        f"{header}: {run_dir_name(spec.system, t)} skipped (oom: need ~{ram['total_bytes']} B > "
                        f"{plan_entry['ram_fraction']} x MemAvailable {avail} B)"
                    )
                    continue
                for name in spec.links:
                    os.symlink(geom_dir / name, run_dir / name)
                result = None
                try:
                    execute_entry(plan_entry, run_dir, check_idle=check_idle)
                    if spec.verify is not None:
                        result = spec.verify(run_dir)
                finally:
                    for name in spec.links:
                        (run_dir / name).unlink(missing_ok=True)
                if result is not None:
                    (run_dir / "verify.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
                _check_finished(run_dir, spec.system)
                counts["ran"] += 1
                log(f"{header}: {run_dir_name(spec.system, t)} done{f' {result}' if result is not None else ''}")
        finally:
            for name in spec.scratch:
                _remove(geom_dir / name)
    return counts


def run_palette(
    out_root: Path,
    geometries: Sequence[Geometry],
    *,
    inputs_dir: Path,
    cache_dir: Path,
    threads: Sequence[int] = DEFAULT_THREADS,
    profile: str = "loopback",
    documents: int = DOCUMENTS,
    dimension: int = DIMENSION,
    bundle_rows: int | None = None,
    ram_fraction: float = DEFAULT_RAM_FRACTION,
    dry_run: bool = False,
    check_idle: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run every incomplete (geometry, threads) and return counts of skipped / cleared / ran / planned runs.

    Complete runs are skipped, incomplete run dirs are deleted first, and each geometry's job files are built once
    and removed after its runs. ``job.json`` is kept, copied into each run, and every run is checked by
    ``bench.run.verify_run`` (written to ``verify.json``). When the server's estimated resident RAM exceeds
    ``ram_fraction * MemAvailable`` (measured after releasing the corpus), records ``manifest.json`` with
    ``status = 'oom'`` without starting the server. dry_run only reports the plan and touches nothing.
    """
    check_bundle_rows(bundle_rows)

    def prepare(geo: Geometry, geom_dir: Path, corpus: Corpus) -> Callable[[int], dict[str, Any]]:
        from bench.jobs import build_job

        vectors, queries, x_fp, caches = corpus.load()
        index = build_geometry_index(vectors, x_fp, caches[0], geo)
        # job.json records the reference expectations and the costs at bundle_rows (None: the binary default, 1).
        job = build_job(index, queries, geom_dir, topk=TOPK, dtype=DTYPE, bundle_rows=bundle_rows)
        ram = one_hop_server_ram_estimate(job or {})
        config = asdict(geo.index_config())
        if geo.settings.kmeans_train_size is not None:
            config["kmeans_train_size"] = geo.settings.kmeans_train_size
        avail: int | None = None

        def entry(t: int) -> dict[str, Any]:
            nonlocal avail
            if avail is None:  # first run: the runner has released the corpus and caches
                avail = mem_available_bytes()
            out = _pal_entry(t, geo, config, profile, documents, dimension, bundle_rows=bundle_rows)
            if ram["total_bytes"] > ram_fraction * avail:
                out["geometry"] = {**out["geometry"], "server_ram_estimate": ram, "mem_available_bytes": avail}
                out.update(status="oom", server_ram_estimate=ram, mem_available_bytes=avail, ram_fraction=ram_fraction)
            return out

        return entry

    def describe(geo: Geometry) -> str:
        plan = geo.plan
        return f"{geo.name} (K={plan.n_clusters}, H={plan.max_cluster_size}, P={plan.n_probe})"

    def verify(run_dir: Path) -> dict[str, Any]:
        from bench.run import verify_run

        return verify_run(run_dir)

    spec = PointSystem(PAL_SYSTEM, PALETTE_DIR, prepare, links=JOB_FILES, scratch=JOB_FILES, copies=(PAL_META_FILE,),
                       verify=verify, describe=describe)  # fmt: skip
    corpus = Corpus(inputs_dir, [cache_dir], documents, dimension)
    return run_points(out_root, geometries, spec, corpus, threads=threads, dry_run=dry_run, check_idle=check_idle,
                      log=log)  # fmt: skip


def subset_fitted_dir(
    fit_root: Path, dest: Path, *, n_queries: int, inputs_dir: Path | None = None
) -> Path:
    """Expose a fitted Tiptoe/Pacmann/Amora dir restricted to its first n_queries queries under dest.

    Query arrays (``queries.npy``, ``queries_go.npy``) and raw ``query_vectors.npy`` are sliced and copied; every
    other file is symlinked, and ``config.json`` points at the sliced inputs. Raw queries come from the fit's
    configured inputs when present, else inputs_dir. Invariant: dest is rebuilt from scratch.
    """
    from palette.storage import write_json

    fit_root, dest = Path(fit_root).resolve(), Path(dest)
    config = fitted.read_config(fit_root)
    configured = Path(config.get("inputs", ""))
    source_inputs = (
        configured
        if config.get("inputs") and (configured / "query_vectors.npy").is_file()
        else inputs_dir
    )
    if source_inputs is None:
        raise ValueError(
            f"{fit_root}: configured inputs {configured} not found; pass inputs_dir"
        )
    raw = np.load(Path(source_inputs) / "query_vectors.npy", mmap_mode="r")
    if len(raw) < n_queries:
        raise ValueError(f"need {n_queries} queries, {source_inputs} has {len(raw)}")
    if dest.exists() or dest.is_symlink():
        clear_partial(dest)
    sub_inputs = dest / "inputs"
    sub_inputs.mkdir(parents=True)
    np.save(sub_inputs / "query_vectors.npy", np.ascontiguousarray(raw[:n_queries]))
    write_json(
        dest / "config.json",
        {**config, "inputs": str(sub_inputs.resolve())},
        sort_keys=True,
    )
    for entry in sorted(fit_root.iterdir()):
        if entry.name in ("config.json", "fit.json"):
            continue
        if entry.is_dir() and any(f.name in QUERY_ARRAYS for f in entry.iterdir()):
            (dest / entry.name).mkdir()
            for f in sorted(entry.iterdir()):
                if f.name in QUERY_ARRAYS:
                    arr = np.load(f, mmap_mode="r")
                    if len(arr) != len(raw):
                        raise ValueError(
                            f"{f} has {len(arr)} queries but the raw inputs have {len(raw)}"
                        )
                    np.save(
                        dest / entry.name / f.name,
                        np.ascontiguousarray(arr[:n_queries]),
                    )
                else:
                    (dest / entry.name / f.name).symlink_to(f.resolve())
        else:
            (dest / entry.name).symlink_to(entry.resolve())
    return dest


def baseline_config(system: str, artifact_dir: Path) -> dict[str, Any]:
    """Return the plan config for a baseline run over artifact_dir (matching the published manifests)."""
    cfg: dict[str, Any] = {
        "dtype": "fp32",
        "opq_dim": None,
        "artifact_dir": str(artifact_dir),
    }
    if system == "tiptoe":
        cfg.update(n_clusters=TIPTOE_CLUSTERS, hint_mb=TIPTOE_HINT_MB)
    elif system == "amora":
        cfg.update(n_clusters=int(fitted.read_config(artifact_dir)["clusters"]))
    return cfg


def run_baselines(
    out_root: Path,
    *,
    inputs_dir: Path,
    fit_cache: Path,
    baselines: Sequence[tuple[str, int]] = DEFAULT_BASELINES,
    fit_roots: dict[str, Path] | None = None,
    amora_search: dict[str, int] | None = None,
    profile: str = "loopback",
    documents: int = DOCUMENTS,
    dimension: int = DIMENSION,
    gpu: str = "auto",
    dry_run: bool = False,
    check_idle: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run every incomplete baseline (label, threads) on the first TIMED_QUERIES queries; returns run counts.

    A label is a system, an Amora ``point_label``, whose (Bv, Bn, iterations) go into the plan config, or a Pacmann
    ``steps_label``, whose max hops go into the plan config as ``steps``. amora_search (``k`` / ``ef``, unset keys
    omitted) goes into every Amora run's config. The fitted
    dir is fit_roots[system] when given, else ``experiments.artifact_accuracy.cached_fit`` under fit_cache (fitting on
    a miss); it is resolved and sliced to TIMED_QUERIES queries under ``baselines/tcp_bench/fits/`` once per system.
    """
    from bench.run import build_plan_entry, execute_entry

    counts = {"skipped": 0, "cleared": 0, "ran": 0, "planned": 0}
    subsets: dict[str, Path] = {}
    for label, t, run_dir in baseline_runs(out_root, baselines):
        system = run_system(label)
        if run_complete(run_dir, label):
            counts["skipped"] += 1
            log(f"{run_dir_name(label, t)}: complete, skipping")
            continue
        state = run_state(run_dir, label)
        log(
            f"{run_dir_name(label, t)}: {'would ' if dry_run else ''}"
            f"{'clear partial + run' if state == 'partial' else 'run'}"
        )
        counts["planned"] += 1
        if dry_run:
            continue
        counts["cleared"] += int(clear_partial(run_dir))
        if system not in subsets:
            root = (fit_roots or {}).get(system)
            if root is None:
                from experiments.artifact_accuracy import cached_fit

                clusters = TIPTOE_CLUSTERS if system == "tiptoe" else None
                root = cached_fit(
                    inputs_dir,
                    system,
                    clusters=clusters,
                    dimension=None if system == "amora" else BASELINE_DIMENSION,
                    gpu=gpu,
                    cache_root=fit_cache,
                )
            subsets[system] = subset_fitted_dir(
                root,
                Path(out_root) / BASELINE_DIR / "fits" / f"{system}_{TIMED_QUERIES}q",
                n_queries=TIMED_QUERIES,
                inputs_dir=inputs_dir,
            )
        point = amora_sys.parse_point(label)
        config = baseline_config(system, subsets[system])
        if point is not None:
            config.update(zip(amora_sys.POINT_KEYS, point))
        if system == "amora":
            config.update({k: int(v) for k, v in (amora_search or {}).items() if v is not None})
        steps = pacmann_sys.parse_steps(label)
        if steps is not None:
            config["steps"] = steps
        entry = build_plan_entry(
            system,
            config,
            documents=documents,
            dimension=dimension,
            threads=t,
            profile=profile,
            warmups=WARMUPS,
            repeats=1,
        )
        queries = np.load(Path(inputs_dir) / "query_vectors.npy", mmap_mode="r")[
            :TIMED_QUERIES
        ]
        execute_entry(
            entry,
            run_dir,
            inputs={"queries": np.ascontiguousarray(queries), "topk": TOPK},
            check_idle=check_idle,
        )
        _check_finished(run_dir, label)
        counts["ran"] += 1
        log(f"{run_dir_name(label, t)}: done")
    return counts


def status_table(
    out_root: Path,
    geometries: Sequence[Geometry],
    *,
    threads: Sequence[int] = DEFAULT_THREADS,
    baselines: Sequence[tuple[str, int]] = DEFAULT_BASELINES,
) -> dict[str, dict[str, int]]:
    """Return {run label: {'complete', 'partial', 'missing'} counts} over the selected Palette runs and baselines."""
    table: dict[str, dict[str, int]] = {}
    rows = [
        (s, t, d)
        for geo in geometries
        for s, t, d in palette_runs(out_root, geo, threads)
    ]
    for system, t, run_dir in [*rows, *baseline_runs(out_root, baselines)]:
        counts = table.setdefault(
            run_dir_name(system, t), {"complete": 0, "partial": 0, "missing": 0}
        )
        state = run_state(run_dir, system)
        counts[state] = counts.get(state, 0) + 1
    return table


def _parse_baseline(token: str) -> tuple[str, int]:
    label, sep, threads = token.rpartition("_t")
    if (
        not sep
        or not threads.isdigit()
        or (
            label not in BASELINE_SYSTEMS
            and amora_sys.parse_point(label) is None
            and pacmann_sys.parse_steps(label) is None
        )
    ):
        raise argparse.ArgumentTypeError(
            f"invalid baseline {token!r} (expected <{'|'.join(BASELINE_SYSTEMS)}>_t<threads>, e.g. tiptoe_t1, "
            "amora_bv<Bv>_bn<Bn>_t<iters>_t<threads>, or pacmann_h<hops>_t<threads>)"
        )
    return label, int(threads)


def expand_baselines(
    baselines: Sequence[tuple[str, int]], points: Sequence[tuple[int, int, int]]
) -> list[tuple[str, int]]:
    """Replace every plain ``("amora", T)`` with one ``(point_label, T)`` per (Bv, Bn, iters) point, if any."""
    return [
        run
        for label, t in baselines
        for run in (
            [(amora_sys.point_label(*p), t) for p in points]
            if label == "amora" and points
            else [(label, t)]
        )
    ]


def _add_baseline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--baselines",
        nargs="+",
        type=_parse_baseline,
        default=list(DEFAULT_BASELINES),
        help="runs as <system>_t<threads>, e.g. amora_t1 or pacmann_h16_t1 (default: pacmann_t1 tiptoe_t1)",
    )
    p.add_argument(
        "--bv-values",
        nargs="+",
        type=int,
        default=None,
        help="Amora clusters per round Bv",
    )
    p.add_argument(
        "--bn-values",
        nargs="+",
        type=int,
        default=None,
        help="Amora subgroups per round Bn",
    )
    p.add_argument(
        "--t-values", nargs="+", type=int, default=None, help="Amora rounds T"
    )
    p.add_argument(
        "--amora-grid",
        action="store_true",
        help="expand amora_t<T> over Bv, Bn in {2,3,4} x T in {2,3,5} (axes not given explicitly)",
    )


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--out",
        type=Path,
        default=default_output_root(),
        help="timing output root (default: %(default)s)",
    )
    p.add_argument(
        "--inputs",
        type=Path,
        default=data_root() / "msmarco_document_tasb" / "inputs",
        help="`palette prepare` inputs dir (default: %(default)s)",
    )
    p.add_argument("--documents", type=int, default=DOCUMENTS)
    p.add_argument("--dimension", type=int, default=DIMENSION)
    p.add_argument(
        "--profile",
        default="loopback",
        help="bench/hosts.json profile (default: %(default)s)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan without deleting or running anything",
    )
    p.add_argument(
        "--check-idle", action="store_true", help="refuse to run on a busy host"
    )


def _extra_point(token: str) -> tuple[float, int, float]:
    """Parse ``BUDGET_MIB,B,ALPHA`` (e.g. ``0.5,96,32``) into ``(Γ MiB, B, α)``."""
    parts = token.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"extra point must be BUDGET_MIB,B,ALPHA, got {token!r}")
    return float(parts[0]), int(parts[1]), float(parts[2])


def _add_palette_filters(p: argparse.ArgumentParser) -> None:
    grid = p.add_argument_group(
        "numbered grid axes and index settings (as passed to experiments.payload; defaults: MS MARCO)"
    )
    grid.add_argument(
        "--bytes-per-doc",
        nargs="+",
        type=int,
        default=list(DEFAULT_BYTES_PER_DOC),
        help="B axis of the numbered grid; --b-values filters it (default: %(default)s)",
    )
    grid.add_argument(
        "--budgets-mib",
        nargs="+",
        type=float,
        default=list(DEFAULT_BUDGETS_MIB),
        help="Γ axis (MiB) of the numbered grid; --budgets filters it (default: %(default)s)",
    )
    grid.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=None,
        help="α axis of the numbered grid (default: each cell's alpha_grid); --alpha-values filters it",
    )
    grid.add_argument(
        "--extra-points",
        nargs="+",
        type=_extra_point,
        default=[],
        help="additional BUDGET_MIB,B,ALPHA points numbered after the grid",
    )
    grid.add_argument("--rho", type=float, default=RHO, help="capacity expansion ρ (default: %(default)s)")
    grid.add_argument("--opq-dim", type=int, default=OPQ_DIM, help="(default: %(default)s)")
    grid.add_argument(
        "--metric", choices=("ip", "l2"), default=METRIC, help="(default: %(default)s)"
    )
    grid.add_argument(
        "--train-size",
        type=int,
        default=TRAIN_SIZE,
        help="OPQ / PQ training rows (default: %(default)s)",
    )
    grid.add_argument(
        "--kmeans-train-size",
        type=int,
        default=None,
        help="K-means training rows (default: all)",
    )
    p.add_argument(
        "--alpha-values", nargs="+", type=float, default=None, help="candidate factors α to keep"
    )
    p.add_argument(
        "--b-values",
        nargs="+",
        type=int,
        default=None,
        help="bytes per document B to keep",
    )
    p.add_argument(
        "--budgets",
        nargs="+",
        type=float,
        default=None,
        help="client-state budgets Γ (MiB) to keep",
    )
    p.add_argument(
        "--geoms",
        nargs="+",
        default=None,
        help="geometry ids / ranges, e.g. g001 g010-g020",
    )
    p.add_argument(
        "--keep-order",
        action="store_true",
        help="run --geoms in the order given instead of the default (α, B, Γ) order",
    )
    p.add_argument("--threads", nargs="+", type=int, default=list(DEFAULT_THREADS))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``palette``, ``baselines``, ``status``, ``list-runs``, and ``export``; returns 0 on success."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_pal = sub.add_parser("palette", help="run the Palette geometry grid")
    _add_common(p_pal)
    _add_palette_filters(p_pal)
    p_pal.add_argument(
        "--bundle-rows",
        type=int,
        default=None,
        help="pal-inspire row bundle factor (default: compute-optimal 1; 0 = wire-optimal ChooseBundleFactor; N >= 2 bundles N rows)",
    )
    p_pal.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="StageCache dir (default: OUT/cache)",
    )
    p_base = sub.add_parser(
        "baselines", help="run the Pacmann / Tiptoe / Amora baselines"
    )
    _add_common(p_base)
    _add_baseline_args(p_base)
    p_base.add_argument(
        "--fit-cache",
        type=Path,
        default=None,
        help="cached_fit root (default: OUT/baselines/cache)",
    )
    p_base.add_argument(
        "--tiptoe-fit",
        type=Path,
        default=None,
        help="existing fitted Tiptoe dir (skips cached_fit)",
    )
    p_base.add_argument(
        "--pacmann-fit",
        type=Path,
        default=None,
        help="existing fitted Pacmann dir (skips cached_fit)",
    )
    p_base.add_argument(
        "--amora-fit",
        type=Path,
        default=None,
        help="existing fitted Amora dir (skips cached_fit)",
    )
    p_base.add_argument(
        "--amora-k",
        type=int,
        default=None,
        help="Amora client results k (default: harness default 100; upstream paper 10)",
    )
    p_base.add_argument(
        "--amora-ef",
        type=int,
        default=None,
        help="Amora client search beam ef (default: harness default 100; upstream paper 50)",
    )
    p_base.add_argument(
        "--gpu",
        default="auto",
        help="cached_fit device on a cache miss (default: auto)",
    )
    p_stat = sub.add_parser("status", help="count complete / partial / missing runs")
    _add_common(p_stat)
    _add_palette_filters(p_stat)
    _add_baseline_args(p_stat)
    p_list = sub.add_parser(
        "list-runs", help="print complete run dirs for bench.aggregate"
    )
    p_list.add_argument("--out", type=Path, default=default_output_root())
    p_export = sub.add_parser(
        "export", help="copy manifests, records.jsonl, *_meta.json, job.json and verify.json into a snapshot tree"
    )
    p_export.add_argument("--out", type=Path, default=default_output_root())
    p_export.add_argument(
        "--dest", type=Path, required=True, help="e.g. artifacts/msmarco_tasb/tcp_bench"
    )
    args = parser.parse_args(argv)

    if args.command == "list-runs":
        for run_dir in completed_run_dirs(args.out):
            print(run_dir)
        return 0
    if args.command == "export":
        runs = export_artifacts(args.out, args.dest)
        print(f"exported {len(runs)} complete runs to {args.dest}")
        return 0
    if args.command in ("baselines", "status"):
        args.baselines = expand_baselines(
            args.baselines,
            amora_sys.grid_points(
                args.bv_values, args.bn_values, args.t_values, full=args.amora_grid
            ),
        )
    if args.command == "baselines":
        fits = {
            k: v
            for k, v in (
                ("tiptoe", args.tiptoe_fit),
                ("pacmann", args.pacmann_fit),
                ("amora", args.amora_fit),
            )
            if v is not None
        }
        counts = run_baselines(
            args.out,
            inputs_dir=args.inputs,
            fit_cache=args.fit_cache or args.out / "baselines" / "cache",
            baselines=args.baselines,
            fit_roots=fits,
            amora_search={"k": args.amora_k, "ef": args.amora_ef},
            profile=args.profile,
            documents=args.documents,
            dimension=args.dimension,
            gpu=args.gpu,
            dry_run=args.dry_run,
            check_idle=args.check_idle,
        )
        print(f"baselines: {counts}")
        return 0

    grid = plan_grid(
        args.documents,
        args.dimension,
        bytes_per_doc=args.bytes_per_doc,
        budgets_mib=args.budgets_mib,
        alphas=args.alphas,
        extra=args.extra_points,
        settings=IndexSettings(
            opq_dim=args.opq_dim,
            metric=args.metric,
            train_size=args.train_size,
            kmeans_train_size=args.kmeans_train_size,
            rho=args.rho,
        ),
    )
    geometries = select_geometries(
        grid,
        alpha_values=args.alpha_values,
        b_values=args.b_values,
        budgets_mib=args.budgets,
        geom_ids=args.geoms,
        keep_order=args.keep_order,
    )
    if not geometries:
        parser.error("no geometries match the given filters")
    if args.command == "status":
        table = status_table(
            args.out,
            geometries,
            threads=args.threads,
            baselines=args.baselines,
        )
        for label, counts in table.items():
            print(f"{label:>18}  " + "  ".join(f"{k}={v}" for k, v in counts.items()))
        return 0
    print(
        f"palette: {len(geometries)}/{len(grid)} geometries x {len(args.threads)} thread counts"
        f" under {args.out / PALETTE_DIR}"
    )
    counts = run_palette(
        args.out,
        geometries,
        inputs_dir=args.inputs,
        cache_dir=args.cache_dir or args.out / "cache",
        threads=args.threads,
        profile=args.profile,
        documents=args.documents,
        dimension=args.dimension,
        bundle_rows=args.bundle_rows,
        dry_run=args.dry_run,
        check_idle=args.check_idle,
    )
    print(f"palette: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
