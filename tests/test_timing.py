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

"""Tests for experiments.timing: geometry grid, selectors, resumable run bookkeeping, baselines, and export."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bench.aggregate import aggregate_runs
from bench.records import Record, write_records_jsonl
from bench.systems import get_adapter
from experiments import timing

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "logs"
ARTIFACT_TCP = (
    Path(__file__).resolve().parents[1] / "artifacts" / "msmarco_tasb" / "tcp_bench"
)


@pytest.fixture(scope="module")
def grid() -> list[timing.Geometry]:
    return timing.plan_grid()


def fixture_records(
    system: str, n: int = timing.EXPECTED_RECORDS, warmups: int = timing.WARMUPS
) -> list[Record]:
    """n valid records for system (warmups leading warmups), cloned from the parsed fixture logs."""
    base = get_adapter(system).parse_logs(
        FIXTURES_DIR / system / "server.jsonl", FIXTURES_DIR / system / "client.jsonl"
    )
    template = base[-1]
    return [replace(template, query_index=i, is_warmup=i < warmups) for i in range(n)]


def write_run(
    run_dir: Path,
    system: str,
    n: int = timing.EXPECTED_RECORDS,
    *,
    manifest: bool = True,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    write_records_jsonl(run_dir / "records.jsonl", fixture_records(system, n))
    if manifest:
        threads = int(run_dir.name.rsplit("_t", 1)[1])
        (run_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "system": system,
                    "threads": threads,
                    "profile": "loopback",
                    "config": {"dtype": "int8"},
                }
            ),
            encoding="utf-8",
        )
    return run_dir


def test_plan_grid_numbers_all_176_geometries(grid: list[timing.Geometry]) -> None:
    assert len(grid) == 176
    assert [g.index for g in grid] == list(range(1, 177))
    # Γ = 0.5 MiB, B = 48: alpha_min = sqrt(2N) / K = 0.992, so the cell's alpha_grid starts at 1.
    assert grid[0].name == "g001_b48_0.5mib_a1"
    assert grid[4].name == "g005_b48_0.5mib_a16"
    assert grid[6].name == "g007_b48_0.5mib_a64"
    assert grid[7].name == "g008_b48_1mib_a0.25"
    assert grid[-1].name == "g176_b192_32mib_a64"
    assert {g.alpha for g in grid} == {0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0}
    assert {g.bytes_per_doc for g in grid} == {48, 96, 192}
    assert {g.budget_mib for g in grid} == {0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0}
    # Truncated cells where alpha_min > 0.25: (0.5, 96) -> {2..64}, (0.5, 192) -> {4..64}, (1, 192) -> {1..64}.
    cells = {(gm, b): [g.alpha for g in grid if (g.budget_mib, g.bytes_per_doc) == (gm, b)]
             for gm, b in ((0.5, 96), (0.5, 192), (1.0, 192))}  # fmt: skip
    assert cells == {
        (0.5, 96): [2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
        (0.5, 192): [4.0, 8.0, 16.0, 32.0, 64.0],
        (1.0, 192): [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
    }  # fmt: skip
    g001 = grid[0]
    manifest = g001.manifest_geometry()
    assert manifest.pop("alpha_hat") == pytest.approx(2515 / (2 * 3_213_835) ** 0.5)
    assert manifest == {
        "documents": 3_213_835, "dimension": 768, "bytes_per_doc": 48, "alpha": 1.0, "rho": 2.0,
        "k": 2556, "h": 2515, "p": 1, "budget_bytes": 524288,
    }  # fmt: skip
    cfg = g001.index_config()
    assert (cfg.n_clusters, cfg.max_cluster_size, cfg.m_subvectors, cfg.n_probe) == (
        2556,
        2515,
        48,
        1,
    )
    assert (cfg.dtype, cfg.opq_dim, cfg.coloring, cfg.num_colors, cfg.train_size) == (
        "int8",
        384,
        "off",
        None,
        1_000_000,
    )
    # msmarco Γ = 8 MiB, B = 96 over ALPHA_GRID = (0.25, ..., 64).
    assert [g.plan.n_probe for g in grid if (g.budget_mib, g.bytes_per_doc) == (8.0, 96)] == [
        8, 16, 32, 64, 129, 257, 515, 1029, 2059
    ]  # fmt: skip


def test_plan_grid_explicit_alphas_and_extra_points() -> None:
    # Explicit alphas keep only alpha_feasible values: (0.5 MiB, 192) has alpha_min = 3.87.
    grid = timing.plan_grid(bytes_per_doc=(192,), budgets_mib=(0.5,), alphas=(1.0, 4.0))
    assert [(g.name, g.plan.n_probe) for g in grid] == [("g001_b192_0.5mib_a4", 1)]
    # Extra points beyond ALPHA_GRID are numbered after the grid.
    grid = timing.plan_grid(bytes_per_doc=(96,), budgets_mib=(0.5,), extra=((0.5, 96, 128.0),))
    assert [g.name for g in grid] == [
        "g001_b96_0.5mib_a2", "g002_b96_0.5mib_a4", "g003_b96_0.5mib_a8", "g004_b96_0.5mib_a16",
        "g005_b96_0.5mib_a32", "g006_b96_0.5mib_a64", "g007_b96_0.5mib_a128",
    ]  # fmt: skip
    assert grid[-1].plan.n_probe == 66
    with pytest.raises(timing.InfeasibleGeometry):
        timing.plan_grid(bytes_per_doc=(192,), budgets_mib=(0.5,), extra=((0.5, 192, 1.0),))
    assert timing._extra_point("0.5,96,32") == (0.5, 96, 32.0)


def test_plan_grid_sift_settings_match_payload_sweep() -> None:
    # (K, H) of these SIFT1M cells as recorded by the experiments.payload sweep (int8 OPQ-128, L2, train 1M).
    grid = timing.plan_grid(
        1_000_000, 128, bytes_per_doc=(64, 128), budgets_mib=(4, 8, 16, 32),
        settings=timing.IndexSettings(opq_dim=128, metric="l2", train_size=1_000_000),
    )  # fmt: skip
    assert len(grid) == 72
    by_name = {g.name: g for g in grid}
    for name, kph in (("g003_b64_4mib_a1", (62785, 44, 32)), ("g069_b128_32mib_a8", (257721, 1458, 8))):
        g = by_name[name]
        assert (g.plan.n_clusters, g.plan.n_probe, g.plan.max_cluster_size) == kph
        cfg = g.index_config()
        assert (cfg.opq_dim, cfg.metric, cfg.train_size, cfg.dtype) == (128, "l2", 1_000_000, "int8")


@pytest.mark.skipif(
    not (ARTIFACT_TCP / timing.PALETTE_DIR).is_dir(),
    reason="tracked tcp_bench artifacts absent",
)
def test_plan_grid_matches_tracked_manifests(grid: list[timing.Geometry]) -> None:
    by_name = {g.name: g for g in grid}
    geom_dirs = sorted((ARTIFACT_TCP / timing.PALETTE_DIR).iterdir())
    assert geom_dirs and all(d.name in by_name for d in geom_dirs)
    for geom_dir in geom_dirs:
        for manifest in geom_dir.glob("*_t*/manifest.json"):
            assert json.loads(manifest.read_text())["geometry"] == by_name[geom_dir.name].manifest_geometry()


def test_ordered_geom_ids() -> None:
    assert timing.ordered_geom_ids(["g007", "8", "g001_b48_0.5mib_a1"]) == [7, 8, 1]
    assert timing.ordered_geom_ids(["g010-g012", "g020,g021"]) == [10, 11, 12, 20, 21]
    for bad in (["gx"], ["g5-g3"], ["b48"]):
        with pytest.raises(ValueError):
            timing.ordered_geom_ids(bad)
    assert timing.ordered_geom_ids(["g040,g045", "g035", "g044-g046", "40"]) == [
        40, 45, 35, 44, 46,
    ]  # fmt: skip


def test_select_geometries_keep_order(grid: list[timing.Geometry]) -> None:
    geoms = ["g079,g176", "g013"]
    # Default (α, B, Γ) order: g079 (α = 2), g013 (α = 8), g176 (α = 64).
    assert [g.index for g in timing.select_geometries(grid, geom_ids=geoms)] == [
        79,
        13,
        176,
    ]
    kept = timing.select_geometries(grid, geom_ids=geoms, keep_order=True)
    assert [g.index for g in kept] == [79, 176, 13]
    filtered = timing.select_geometries(
        grid, geom_ids=geoms, b_values=[96, 192], keep_order=True
    )
    assert [g.index for g in filtered] == [79, 176]
    # keep_order without geom_ids keeps the default (α, B, Γ) order.
    assert timing.select_geometries(grid, keep_order=True) == timing.select_geometries(
        grid
    )


def test_select_geometries_filters_and_orders(grid: list[timing.Geometry]) -> None:
    edges = timing.select_geometries(grid, alpha_values=[0.25, 64])
    # alpha = 64 exists in all 21 cells; alpha = 0.25 only in the 15 cells with alpha_min <= 0.25.
    assert len(edges) == 36 and {g.alpha for g in edges} == {0.25, 64.0}
    assert [g.alpha for g in edges[:15]] == [0.25] * 15
    assert edges[0].name == "g008_b48_1mib_a0.25"
    picked = timing.select_geometries(
        grid, b_values=[96], budgets_mib=[2], geom_ids=["g001-g176"]
    )
    assert [g.name for g in picked] == [
        "g076_b96_2mib_a0.25", "g077_b96_2mib_a0.5", "g078_b96_2mib_a1",
        "g079_b96_2mib_a2", "g080_b96_2mib_a4", "g081_b96_2mib_a8",
        "g082_b96_2mib_a16", "g083_b96_2mib_a32", "g084_b96_2mib_a64",
    ]  # fmt: skip
    assert [
        g.index for g in timing.select_geometries(grid, geom_ids=["g176", "g001"])
    ] == [1, 176]
    assert timing.select_geometries(grid, alpha_values=[128]) == []


def test_run_state_counts_only_complete_valid_runs(tmp_path: Path) -> None:
    complete = write_run(tmp_path / "pal-inspire_t1", "pal-inspire")
    assert timing.count_valid_records(complete, "pal-inspire") == 28
    assert (
        timing.run_complete(complete, "pal-inspire")
        and timing.run_state(complete, "pal-inspire") == "complete"
    )

    short = write_run(tmp_path / "pal-inspire_t32", "pal-inspire", n=27)
    no_manifest = write_run(tmp_path / "nm" / "pal-inspire_t1", "pal-inspire", manifest=False)
    corrupt = tmp_path / "c" / "pal-inspire_t32"
    corrupt.mkdir(parents=True)
    (corrupt / "records.jsonl").write_text("{not json\n", encoding="utf-8")
    (corrupt / "manifest.json").write_text("{}", encoding="utf-8")
    for run_dir, system in (
        (short, "pal-inspire"),
        (no_manifest, "pal-inspire"),
        (corrupt, "pal-inspire"),
    ):
        assert timing.run_state(run_dir, system) == "partial"
    assert timing.count_valid_records(corrupt, "pal-inspire") == 0
    assert timing.run_state(tmp_path / "missing_t1", "pal-inspire") == "missing"

    wrong_warmups = tmp_path / "w" / "pal-inspire_t1"
    wrong_warmups.mkdir(parents=True)
    write_records_jsonl(
        wrong_warmups / "records.jsonl", fixture_records("pal-inspire", warmups=1)
    )
    assert timing.count_valid_records(wrong_warmups, "pal-inspire") == 0

    assert timing.clear_partial(short) and not short.exists()
    assert not timing.clear_partial(short)


def _fake_heavy_steps(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], *, n_records: int = 28
) -> list[str]:
    """Fake the corpus, index, job export, timed run and verify; returns the run dir names verify_run saw."""
    import bench.jobs
    import bench.run

    monkeypatch.setattr(timing.Corpus, "load", lambda self: (None, None, "fp", [None]))
    monkeypatch.setattr(timing, "mem_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(
        timing, "build_geometry_index", lambda vectors, x_fp, cache, geo: geo.name
    )

    def fake_build_job(
        index: Any, queries: Any, out_dir: Path, **kwargs: Any
    ) -> dict[str, Any]:
        for name in (*timing.JOB_FILES, "job.json"):
            (Path(out_dir) / name).write_text(index, encoding="utf-8")
        return {}

    def fake_execute(
        entry: dict[str, Any], out_dir: Path, *, inputs: Any = None, **kwargs: Any
    ) -> dict[str, Any]:
        out_dir = Path(out_dir)
        if str(entry["system"]).startswith("pal-"):
            assert all((out_dir / name).is_symlink() for name in timing.JOB_FILES)
        calls.append({"entry": entry, "out_dir": out_dir, "inputs": inputs})
        write_records_jsonl(
            out_dir / "records.jsonl", fixture_records(entry["system"], n_records)
        )
        (out_dir / "manifest.json").write_text(
            json.dumps({"system": entry["system"]}), encoding="utf-8"
        )
        return {}

    def fake_verify(run_dir: Path) -> dict[str, Any]:
        run_dir = Path(run_dir)
        assert (run_dir / "job.json").is_file() and not (run_dir / "job.json").is_symlink()
        verified.append(run_dir.name)
        return {"verified_queries": n_records, "wire_delta_bytes": 0}

    verified: list[str] = []

    monkeypatch.setattr(bench.jobs, "build_job", fake_build_job)
    monkeypatch.setattr(bench.run, "execute_entry", fake_execute)
    monkeypatch.setattr(bench.run, "verify_run", fake_verify)
    return verified


def test_run_palette_skips_complete_clears_partial_and_cleans_job_files(
    tmp_path: Path, grid: list[timing.Geometry], monkeypatch: pytest.MonkeyPatch
) -> None:
    geo = grid[0]
    geom_dir = tmp_path / timing.PALETTE_DIR / geo.name
    write_run(geom_dir / "pal-inspire_t1", "pal-inspire")
    partial = write_run(geom_dir / "pal-inspire_t32", "pal-inspire", n=10)
    (partial / "stale.log").write_text("old", encoding="utf-8")
    kwargs = {
        "inputs_dir": tmp_path / "inputs",
        "cache_dir": tmp_path / "cache",
        "threads": (1, 32),
        "log": lambda _: None,
    }

    dry = timing.run_palette(tmp_path, [geo], dry_run=True, **kwargs)
    assert dry == {"skipped": 1, "cleared": 0, "ran": 0, "planned": 1}
    assert (partial / "stale.log").exists()

    calls: list[dict[str, Any]] = []
    verified = _fake_heavy_steps(monkeypatch, calls)
    counts = timing.run_palette(tmp_path, [geo], **kwargs)
    assert counts == {"skipped": 1, "cleared": 1, "ran": 1, "planned": 1}
    assert [c["out_dir"].name for c in calls] == ["pal-inspire_t32"] and verified == ["pal-inspire_t32"]
    assert json.loads((partial / "verify.json").read_text())["wire_delta_bytes"] == 0
    assert (partial / "job.json").read_text() == (geom_dir / "job.json").read_text()  # a copy, kept for re-verify
    entry = calls[0]["entry"]
    assert (entry["warmups"], entry["repeats"], entry["threads"]) == (
        timing.WARMUPS,
        1,
        32,
    )
    assert (
        entry["geometry"] == geo.manifest_geometry()
        and entry["config"]["m_subvectors"] == 48
    )
    assert not (partial / "stale.log").exists() and timing.run_complete(
        partial, "pal-inspire"
    )
    assert sorted(p.name for p in geom_dir.iterdir()) == [
        "job.json",
        "pal-inspire_t1",
        "pal-inspire_t32",
    ]
    assert not any((partial / name).exists() for name in timing.JOB_FILES)

    again = timing.run_palette(tmp_path, [geo], **kwargs)
    assert (
        again == {"skipped": 2, "cleared": 0, "ran": 0, "planned": 0}
        and len(calls) == 1
    )


def test_run_palette_releases_corpus_before_each_geometry_runs(
    tmp_path: Path, grid: list[timing.Geometry], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    _fake_heavy_steps(monkeypatch, calls)
    monkeypatch.setattr(
        timing.Corpus, "release", lambda self: calls.append({"released": True})
    )
    counts = timing.run_palette(
        tmp_path,
        grid[:2],
        inputs_dir=tmp_path / "inputs",
        cache_dir=tmp_path / "cache",
        threads=(1, 32),
        log=lambda _: None,
    )
    assert counts["ran"] == 4
    # Each geometry: release (after build_job), then its two timed runs.
    assert ["released" in c for c in calls] == [True, False, False] * 2


def test_corpus_release_drops_arrays_and_reuses_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import experiments.cache

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    np.save(inputs / "vectors.npy", np.ones((6, 4), dtype=np.float32))
    np.save(
        inputs / "query_vectors.npy",
        np.ones((timing.TIMED_QUERIES, 4), dtype=np.float32),
    )
    fingerprints: list[int] = []

    def counting_fingerprint(x: np.ndarray) -> str:
        fingerprints.append(len(x))
        return "fp"

    monkeypatch.setattr(experiments.cache, "array_fingerprint", counting_fingerprint)
    corpus = timing.Corpus(inputs, [tmp_path / "cache"], 6, 4)
    first = corpus.load()
    assert corpus.load() is first and first[2] == "fp"
    first[3][0]._mem[("array", "x")] = np.zeros(3)
    corpus.release()
    assert corpus._loaded is None and first[3][0]._mem == {}  # StageCache memory released too
    second = corpus.load()
    assert second is not first and second[2] == "fp" and second[0].shape == (6, 4)
    assert fingerprints == [6]  # fingerprint computed once across release/reload


def test_run_palette_raises_on_short_run_and_still_removes_job_files(
    tmp_path: Path, grid: list[timing.Geometry], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    _fake_heavy_steps(monkeypatch, calls, n_records=20)
    with pytest.raises(RuntimeError, match="expected 28 valid records"):
        timing.run_palette(
            tmp_path,
            [grid[1]],
            inputs_dir=tmp_path,
            cache_dir=tmp_path,
            threads=(32,),
            log=lambda _: None,
        )
    geom_dir = tmp_path / timing.PALETTE_DIR / grid[1].name
    assert not any((geom_dir / name).exists() for name in timing.JOB_FILES)
    assert timing.run_state(geom_dir / "pal-inspire_t32", "pal-inspire") == "partial"


def test_run_palette_records_oom_and_exports_without_starting_server(
    tmp_path: Path, grid: list[timing.Geometry], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    _fake_heavy_steps(monkeypatch, calls)
    monkeypatch.setattr(timing, "mem_available_bytes", lambda: 1024)
    geo = grid[0]
    counts = timing.run_palette(
        tmp_path, [geo], inputs_dir=tmp_path, cache_dir=tmp_path, threads=(1, 32), log=lambda _: None
    )
    assert counts == {"skipped": 2, "cleared": 0, "ran": 0, "planned": 2, "oom": 2}
    assert calls == []  # execute_entry never called
    geom_dir = tmp_path / timing.PALETTE_DIR / geo.name
    assert not any((geom_dir / name).exists() for name in timing.JOB_FILES)
    for t in (1, 32):
        run_dir = geom_dir / f"pal-inspire_t{t}"
        assert timing.run_oom(run_dir) and timing.run_state(run_dir, "pal-inspire") == "oom"
        manifest = json.loads((run_dir / "manifest.json").read_text())
        assert manifest["status"] == "oom" and manifest["ram_fraction"] == 0.90
        assert manifest["server_ram_estimate"]["total_bytes"] >= timing.RSS_HOP_BASE_BYTES
    # Re-running skips the recorded oom runs.
    again = timing.run_palette(
        tmp_path, [geo], inputs_dir=tmp_path, cache_dir=tmp_path, threads=(1, 32), log=lambda _: None
    )
    assert again == {"skipped": 2, "cleared": 0, "ran": 0, "planned": 0}
    table = timing.status_table(tmp_path, [geo], threads=(1, 32), baselines=())
    assert table["pal-inspire_t1"]["oom"] == 1 and table["pal-inspire_t32"]["oom"] == 1
    dest = tmp_path / "exported"
    exported = timing.export_artifacts(tmp_path, dest)
    assert len(exported) == 2 and [p.name for p in timing.completed_run_dirs(dest)] == [
        "pal-inspire_t1",
        "pal-inspire_t32",
    ]
    summaries = aggregate_runs(timing.completed_run_dirs(dest), tmp_path / "agg")
    assert [s["status"] for s in summaries] == ["oom", "oom"]
    assert all(s["server_ram_estimate_bytes"] >= timing.RSS_HOP_BASE_BYTES for s in summaries)


def make_fitted_dir(root: Path, method: str, n_queries: int = 10) -> Path:
    inputs = root / "full_inputs"
    inputs.mkdir(parents=True)
    np.save(
        inputs / "query_vectors.npy",
        np.arange(n_queries * 6, dtype=np.float32).reshape(n_queries, 6),
    )
    fit = root / f"{method}-fit"
    (fit / method).mkdir(parents=True)
    (fit / "results").mkdir()
    (fit / "config.json").write_text(
        json.dumps({"inputs": str(inputs), "clusters": 4}), encoding="utf-8"
    )
    (fit / "fit.json").write_text("{}", encoding="utf-8")
    np.save(
        fit / method / "queries.npy",
        np.arange(n_queries * 2, dtype=np.int64).reshape(n_queries, 2),
    )
    np.save(fit / method / "documents.npy", np.zeros((50, 2), dtype=np.int8))
    np.save(
        fit / "results" / f"{method}_top100.npy",
        np.zeros((n_queries, 100), dtype=np.int64),
    )
    return fit


def test_subset_fitted_dir_slices_queries_and_links_the_rest(tmp_path: Path) -> None:
    fit = make_fitted_dir(tmp_path, "tiptoe")
    dest = tmp_path / "subset"
    (dest / "stale").mkdir(parents=True)
    out = timing.subset_fitted_dir(fit, dest, n_queries=3)
    assert (
        out == dest
        and not (dest / "stale").exists()
        and not (dest / "fit.json").exists()
    )
    config = json.loads((dest / "config.json").read_text())
    assert (
        config["clusters"] == 4
        and Path(config["inputs"]) == (dest / "inputs").resolve()
    )
    np.testing.assert_array_equal(
        np.load(dest / "inputs" / "query_vectors.npy"),
        np.load(fit.parent / "full_inputs" / "query_vectors.npy")[:3],
    )
    np.testing.assert_array_equal(
        np.load(dest / "tiptoe" / "queries.npy"), np.arange(6).reshape(3, 2)
    )
    assert not (dest / "tiptoe" / "queries.npy").is_symlink()
    assert (dest / "tiptoe" / "documents.npy").is_symlink() and (
        dest / "results"
    ).is_symlink()
    with pytest.raises(ValueError, match="need 11 queries"):
        timing.subset_fitted_dir(fit, tmp_path / "too_many", n_queries=11)


def test_run_baselines_uses_sliced_fit_and_is_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = {
        m: make_fitted_dir(tmp_path / m, m, n_queries=timing.TIMED_QUERIES + 5)
        for m in ("pacmann", "tiptoe")
    }
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    np.save(inputs / "query_vectors.npy", np.ones((30, 6), dtype=np.float32))
    out = tmp_path / "out"
    write_run(out / timing.BASELINE_DIR / "tiptoe_t1", "tiptoe", n=5)  # partial

    calls: list[dict[str, Any]] = []
    _fake_heavy_steps(monkeypatch, calls)
    counts = timing.run_baselines(
        out,
        inputs_dir=inputs,
        fit_cache=tmp_path / "cache",
        fit_roots=fits,
        log=lambda _: None,
    )
    assert counts == {"skipped": 0, "cleared": 1, "ran": 2, "planned": 2}
    by_system = {c["entry"]["system"]: c for c in calls}
    tip = by_system["tiptoe"]["entry"]
    assert (tip["threads"], tip["warmups"], tip["repeats"]) == (1, timing.WARMUPS, 1)
    assert (
        tip["config"]["n_clusters"] == timing.TIPTOE_CLUSTERS
        and tip["config"]["hint_mb"] == timing.TIPTOE_HINT_MB
    )
    subset = Path(tip["config"]["artifact_dir"])
    assert (
        subset == out / timing.BASELINE_DIR / "fits" / f"tiptoe_{timing.TIMED_QUERIES}q"
    )
    assert len(np.load(subset / "tiptoe" / "queries.npy")) == timing.TIMED_QUERIES
    assert by_system["pacmann"]["entry"]["threads"] == 1
    assert by_system["pacmann"]["inputs"]["queries"].shape == (timing.TIMED_QUERIES, 6)
    assert timing.run_baselines(out, inputs_dir=inputs, fit_cache=tmp_path, fit_roots=fits, log=lambda _: None) == {
        "skipped": 2, "cleared": 0, "ran": 0, "planned": 0,
    }  # fmt: skip


def test_run_baselines_amora_slices_inputs_and_links_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit = make_fitted_dir(tmp_path, "amora", n_queries=timing.TIMED_QUERIES + 5)
    (
        fit / "amora" / "queries.npy"
    ).unlink()  # Amora fits keep only the index under amora/.
    (fit / "amora" / "index.hnsw_q8").write_bytes(b"index")
    calls: list[dict[str, Any]] = []
    _fake_heavy_steps(monkeypatch, calls)
    assert timing._parse_baseline("amora_t1") == ("amora", 1)
    counts = timing.run_baselines(
        tmp_path / "out",
        inputs_dir=tmp_path / "full_inputs",
        fit_cache=tmp_path / "cache",
        baselines=[("amora", 1)],
        fit_roots={"amora": fit},
        log=lambda _: None,
    )
    assert counts["ran"] == 1 and calls[0]["entry"]["config"]["n_clusters"] == 4
    subset = Path(calls[0]["entry"]["config"]["artifact_dir"])
    assert (subset / "amora").is_symlink() and (
        subset / "amora" / "index.hnsw_q8"
    ).read_bytes() == b"index"
    assert len(np.load(subset / "inputs" / "query_vectors.npy")) == timing.TIMED_QUERIES
    with pytest.raises(
        Exception, match=r"expected <pacmann\|tiptoe\|amora>_t<threads>"
    ):
        timing._parse_baseline("palette_t1")


def test_amora_grid_runs_share_one_subset_and_resolve_to_amora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit = make_fitted_dir(tmp_path, "amora", n_queries=timing.TIMED_QUERIES + 5)
    (fit / "amora" / "queries.npy").unlink()
    (fit / "amora" / "index.hnsw_q8").write_bytes(b"index")
    assert timing._parse_baseline("amora_bv4_bn3_t2_t32") == ("amora_bv4_bn3_t2", 32)
    assert (
        timing.run_system("amora_bv4_bn3_t2") == "amora" == timing.run_system("amora")
    )
    assert timing.run_system("pal-inspire") == "pal-inspire"
    points = [(2, 2, 2), (4, 3, 5)]
    runs = timing.expand_baselines([("pacmann", 1), ("amora", 32)], points)
    assert runs == [("pacmann", 1), ("amora_bv2_bn2_t2", 32), ("amora_bv4_bn3_t5", 32)]
    assert timing.expand_baselines([("amora", 1)], []) == [("amora", 1)]

    calls: list[dict[str, Any]] = []
    _fake_heavy_steps(monkeypatch, calls)
    built: list[Path] = []
    real_subset = timing.subset_fitted_dir
    monkeypatch.setattr(
        timing,
        "subset_fitted_dir",
        lambda *a, **k: built.append(real_subset(*a, **k)) or built[-1],
    )
    out = tmp_path / "out"
    counts = timing.run_baselines(
        out, inputs_dir=tmp_path / "full_inputs", fit_cache=tmp_path / "cache",
        baselines=runs[1:], fit_roots={"amora": fit}, log=lambda _: None,
    )  # fmt: skip
    assert (
        counts["ran"] == 2 and len(built) == 1
    )  # One sliced fit for both grid points.
    configs = [c["entry"]["config"] for c in calls]
    assert [(c["bv"], c["bn"], c["iterations"]) for c in configs] == points
    assert [c["entry"]["system"] for c in calls] == ["amora", "amora"]
    assert [c["out_dir"].name for c in calls] == [
        "amora_bv2_bn2_t2_t32",
        "amora_bv4_bn3_t5_t32",
    ]
    # Grid run dirs count as complete Amora runs (resumable, listed for bench.aggregate).
    assert (
        timing.run_baselines(
            out,
            inputs_dir=tmp_path,
            fit_cache=tmp_path,
            baselines=runs[1:],
            log=lambda _: None,
        )["skipped"]
        == 2
    )
    assert [p.name for p in timing.completed_run_dirs(out)] == [
        "amora_bv2_bn2_t2_t32",
        "amora_bv4_bn3_t5_t32",
    ]
    table = timing.status_table(out, [], baselines=runs)
    assert (
        table["amora_bv4_bn3_t5_t32"]["complete"] == 1
        and table["pacmann_t1"]["missing"] == 1
    )


def test_pacmann_hop_labels_and_amora_search_knobs_reach_the_plan_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pac = make_fitted_dir(tmp_path, "pacmann", n_queries=timing.TIMED_QUERIES + 5)
    amora = tmp_path / "amora-fit"
    shutil.copytree(pac, amora)
    (amora / "pacmann").rename(amora / "amora")
    (amora / "amora" / "queries.npy").unlink()
    (amora / "amora" / "index.hnsw_q8").write_bytes(b"index")
    assert timing._parse_baseline("pacmann_h16_t1") == ("pacmann_h16", 1)
    assert timing.run_system("pacmann_h16") == "pacmann"
    with pytest.raises(Exception, match="pacmann_h<hops>"):
        timing._parse_baseline("pacmann_hx_t1")
    calls: list[dict[str, Any]] = []
    _fake_heavy_steps(monkeypatch, calls)
    runs = [("pacmann", 1), ("pacmann_h16", 1), ("pacmann_h24", 1), ("amora_bv2_bn2_t3", 32), ("amora", 32)]
    out = tmp_path / "out"
    counts = timing.run_baselines(
        out, inputs_dir=tmp_path / "full_inputs", fit_cache=tmp_path / "cache", baselines=runs,
        fit_roots={"pacmann": pac, "amora": amora}, amora_search={"k": 10, "ef": 50}, log=lambda _: None,
    )  # fmt: skip
    assert counts["ran"] == 5
    configs = [c["entry"]["config"] for c in calls]
    assert [c.get("steps") for c in configs] == [None, 16, 24, None, None]
    assert [(c.get("k"), c.get("ef")) for c in configs] == [(None, None)] * 3 + [(10, 50)] * 2
    assert [c["out_dir"].name for c in calls] == [
        "pacmann_t1", "pacmann_h16_t1", "pacmann_h24_t1", "amora_bv2_bn2_t3_t32", "amora_t32"
    ]  # fmt: skip
    assert [p.name for p in timing.completed_run_dirs(out)] == [
        "amora_bv2_bn2_t3_t32", "amora_t32", "pacmann_h16_t1", "pacmann_h24_t1", "pacmann_t1"
    ]  # fmt: skip


def test_completed_runs_export_and_aggregate_roundtrip(
    tmp_path: Path, grid: list[timing.Geometry]
) -> None:
    root = tmp_path / "root"
    for geo in (grid[1], grid[0]):
        geom_dir = root / timing.PALETTE_DIR / geo.name
        for system, threads in (("pal-inspire", 32), ("pal-inspire", 1)):
            run = write_run(geom_dir / timing.run_dir_name(system, threads), system)
            for noise in (
                "server.jsonl",
                "client.jsonl",
                "server.out.log",
                "workload.bin",
            ):
                (run / noise).write_text("x", encoding="utf-8")
            for kept in ("job.json", "verify.json"):
                (run / kept).write_text("{}", encoding="utf-8")
        (geom_dir / "job.json").write_text("{}", encoding="utf-8")
    write_run(
        root / timing.PALETTE_DIR / grid[2].name / "pal-inspire_t1", "pal-inspire", n=3
    )  # partial: excluded
    pac = write_run(root / timing.BASELINE_DIR / "pacmann_t1", "pacmann")
    (pac / "pacmann_meta.json").write_text("{}", encoding="utf-8")
    np.save(pac / "pacmann_queries.npy", np.zeros(3))
    (root / timing.BASELINE_DIR / "fits").mkdir()

    runs = timing.completed_run_dirs(root)
    rel = [r.relative_to(root).as_posix() for r in runs]
    assert rel == [
        f"{timing.PALETTE_DIR}/g001_b48_0.5mib_a1/pal-inspire_t1",
        f"{timing.PALETTE_DIR}/g001_b48_0.5mib_a1/pal-inspire_t32",
        f"{timing.PALETTE_DIR}/g002_b48_0.5mib_a2/pal-inspire_t1",
        f"{timing.PALETTE_DIR}/g002_b48_0.5mib_a2/pal-inspire_t32",
        f"{timing.BASELINE_DIR.as_posix()}/pacmann_t1",
    ]

    dest = tmp_path / "artifacts"
    assert timing.main(["export", "--out", str(root), "--dest", str(dest)]) == 0
    files = sorted(
        p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()
    )
    assert all(
        Path(f).name
        in {"manifest.json", "records.jsonl", "job.json", "verify.json", "pacmann_meta.json"}
        for f in files
    )
    # Per Palette run: manifest, records, job.json, verify.json; the geometry-level job.json is not exported.
    assert len(files) == 2 * 2 * 4 + 3
    assert not any(f.endswith(f"{timing.PALETTE_DIR}/{grid[0].name}/job.json") for f in files)
    assert [
        r.relative_to(dest).as_posix() for r in timing.completed_run_dirs(dest)
    ] == rel

    aggregate_runs(runs, tmp_path / "agg_root")
    aggregate_runs(timing.completed_run_dirs(dest), tmp_path / "agg_dest")
    for name in ("comparison.csv", "comparison_long.csv", "summary.md"):
        assert (tmp_path / "agg_root" / name).read_bytes() == (
            tmp_path / "agg_dest" / name
        ).read_bytes()


def test_cli_status_list_runs_and_dry_run(
    tmp_path: Path,
    grid: list[timing.Geometry],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(timing, "plan_grid", lambda *a, **k: grid)
    run = write_run(
        tmp_path / timing.PALETTE_DIR / grid[0].name / "pal-inspire_t32", "pal-inspire"
    )
    write_run(
        tmp_path / timing.PALETTE_DIR / grid[0].name / "pal-inspire_t1", "pal-inspire", n=1
    )

    assert (
        timing.main(["status", "--out", str(tmp_path), "--geoms", "g001", "g002"]) == 0
    )
    status = capsys.readouterr().out
    assert "pal-inspire_t32  complete=1  partial=0  missing=1" in status
    assert "pal-inspire_t1  complete=0  partial=1  missing=1" in status

    assert timing.main(["list-runs", "--out", str(tmp_path)]) == 0
    assert capsys.readouterr().out.split() == [str(run)]

    assert (
        timing.main(
            [
                "palette",
                "--out",
                str(tmp_path),
                "--dry-run",
                "--alpha-values",
                "1",
                "--b-values",
                "48",
                "--budgets",
                "0.5",
                "--threads",
                "1",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "1/176 geometries" in out and "pal-inspire_t1 would clear partial + run" in out
    assert (tmp_path / timing.PALETTE_DIR / grid[0].name / "pal-inspire_t1").exists()
    with pytest.raises(SystemExit):
        timing.main(
            ["palette", "--out", str(tmp_path), "--dry-run", "--alpha-values", "128"]
        )
    with pytest.raises(SystemExit):
        timing.main(
            [
                "baselines",
                "--out",
                str(tmp_path),
                "--dry-run",
                "--baselines",
                "carousel_t1",
            ]
        )
