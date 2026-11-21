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

"""Palette^2 ablation knobs: α grid / ratios, Hop-2 ρ_2, H_2 override, per-hop bundling, shared-key column."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import experiments.palette2 as exp_palette2
from bench.records import Record, write_records_jsonl
from experiments.cache import StageCache
from experiments.helpers import read_table, write_table
from experiments.palette2 import (
    ALPHA1_GRID,
    ALPHA2_RATIOS,
    DATASETS,
    Point,
    _ratio,
    plan_cells,
    plan_config,
    point_key,
    probe_fields,
    probe_grid,
    run_palette2_sweep,
)
from experiments.palette2 import (
    main as palette2_main,
)
from palette.metrics import (
    ALPHA_GRID,
    InfeasibleGeometry,
    alpha_min,
    choose_p,
    reinspire_key_bundle_bytes,
)
from palette2 import (
    Palette2Index,
    Palette2SearchSession,
    compute_palette2_costs,
    palette2_cells,
    palette2_dict_bytes,
)

Built = tuple[Palette2Index, np.ndarray, np.ndarray]
SIFT1M = DATASETS["sift1m_k100"]
WIDE_ALPHA1 = (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
WIDE_RATIOS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2)


def test_key_bundle_bytes_match_wire_model() -> None:
    assert reinspire_key_bundle_bytes() == 4 * 2048 * 52 // 8 == 53_248


def test_probe_grid_wide_alpha_and_ratios() -> None:
    assert "ALPHA1_GRID" in exp_palette2.__all__ and "ALPHA2_RATIOS" in exp_palette2.__all__
    assert ALPHA1_GRID == ALPHA_GRID == (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
    assert ALPHA2_RATIOS == (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
    n = 1_000_000
    k1, _, k2, _ = plan_cells(SIFT1M, n, 128, 1.0, 64)  # (27,386, 74, 62,500, 32)
    # Default probe_grid iterates ALPHA1_GRID x ALPHA2_RATIOS (descending per α_1).
    default_pairs = probe_grid(n, k1, k2)
    assert default_pairs == probe_grid(n, k1, k2, alphas1=ALPHA1_GRID, ratios=ALPHA2_RATIOS)
    assert default_pairs == probe_grid(n, k1, k2, rho2=2.0)
    # Only (0.25, 1/64), (0.25, 1/128), and (0.5, 1/64) < α_min(K_2) drop out of the 9 x 6 default grid.
    assert len(default_pairs) == 51
    assert default_pairs[:3] == [(0.25, 0.25), (0.25, 0.125), (0.25, 0.0625)]
    assert default_pairs[-2:] == [(64.0, 4.0), (64.0, 2.0)]
    assert [a2 / a1 for a1, a2 in default_pairs if a1 == 1.0] == list(ALPHA2_RATIOS)
    for a1, a2 in default_pairs:
        plan_config(SIFT1M, n, 128, 1.0, 64, a1, a2)

    pairs = probe_grid(n, k1, k2, alphas1=WIDE_ALPHA1, ratios=WIDE_RATIOS)
    # Only α_2 = 0.25 / 16 < α_min(K_2) = sqrt(2N) / 62,500 drops out of the custom 9 x 6 grid.
    assert len(pairs) == 53 and (0.25, 0.25 / 16) not in pairs
    assert pairs[:3] == [(0.25, 0.03125), (0.25, 0.0625), (0.25, 0.125)] and pairs[-1] == (64.0, 128.0)
    assert [a2 / a1 for a1, a2 in pairs if a1 == 1.0] == list(WIDE_RATIOS)  # ratio order as given
    for a1, a2 in pairs:
        assert a1 >= alpha_min(n, k1) and a2 >= alpha_min(n, k2) and math.ceil(k2 / choose_p(n, k2, a2)) <= 0xFFFF
        plan_config(SIFT1M, n, 128, 1.0, 64, a1, a2)  # never raises on a probe_grid pair
    with pytest.raises(ValueError, match="alpha2 ratio"):
        probe_grid(n, k1, k2, ratios=(0.0,))


def test_rho2_plans_hop2_only() -> None:
    n = 1_000_000
    base = plan_config(SIFT1M, n, 128, 1.0, 64, 1.0, 1.0)
    assert plan_config(SIFT1M, n, 128, 1.0, 64, 1.0, 1.0, rho2=2.0) == base  # ρ_2 = ρ is the default plan
    cfg = plan_config(SIFT1M, n, 128, 1.0, 64, 1.0, 1.0, rho2=1.0)
    # Hop 1 unchanged; K_2 = ceil(N / H_2) (a pure partition: K_2 H_2 = N); P_2 = round(α_2 K_2 / sqrt(ρ_2 N)).
    assert (cfg.k1, cfg.h1, cfg.p1) == (base.k1, base.h1, base.p1) == (27_386, 74, 19)
    assert (cfg.k2, cfg.h2, cfg.p2) == (31_250, 32, 31) and cfg.k2 * cfg.h2 == n
    fields = probe_fields(cfg, n, 2.0, 1.0)
    assert fields["alpha_hat_2"] == pytest.approx(31 * 32 / math.sqrt(n))
    assert fields["alpha_hat_1"] == probe_fields(base, n)["alpha_hat_1"]
    # κ rule: H_2 = choose_h(N, K_2, ρ_2).
    gamma = round(1.0 * (1 << 20))
    _, _, k2, h2 = palette2_cells(n, 128, gamma, 64, kappa=4.0, rho2=1.0, opq_dim=128, dict_b2=128)
    assert (k2, h2) == (109_544, math.ceil(n / 109_544))
    assert plan_cells(SIFT1M, n, 128, 1.0, 64, rho2=1.0) == (27_386, 74, 31_250, 32)
    with pytest.raises(ValueError, match="rho must be >= 1.0"):
        plan_cells(SIFT1M, n, 128, 1.0, 64, rho2=0.5)
    # Hop-2 feasibility at ρ_2: α_min(K_2, ρ_2 = 1) = 0.032 drops α_2 = 1/32 that ρ_2 = 2 kept.
    pairs = probe_grid(n, 27_386, 31_250, rho2=1.0, alphas1=WIDE_ALPHA1, ratios=WIDE_RATIOS)
    assert len(pairs) == 51 and (0.5, 0.03125) not in pairs


def test_h2_override_plans_new_hop2() -> None:
    n = 1_000_000
    for h2, k2 in ((16, 125_000), (64, 31_250), (128, 15_625)):
        assert plan_cells(replace(SIFT1M, h2=h2), n, 128, 0.5, 64) == (11_966, 168, k2, h2)
    with pytest.raises(InfeasibleGeometry, match="narrower"):
        plan_cells(replace(SIFT1M, h2=128), n, 128, 1.0, 64)  # H_1 = 74 <= H_2 = 128


def test_per_hop_bundle_costs(palette2_built: Built) -> None:
    index, _, _ = palette2_built
    one, two = (compute_palette2_costs(index, bundle_rows=b) for b in (1, 2))
    mixed = compute_palette2_costs(index, bundle_rows=(1, 2))
    assert compute_palette2_costs(index, bundle_rows=(2, 2)) == two and compute_palette2_costs(index, bundle_rows=(1, 1)) == one
    assert mixed["hop1"] == one["hop1"] and mixed["hop2"] == two["hop2"] and mixed["hop2"]["pir"]["bundle_rows"] == 2
    for key in ("upload_bytes", "download_bytes", "total_communication_bytes", "server_storage_bytes"):
        assert mixed[key] == one["hop1"]["pir"][key] + two["hop2"]["pir"][key]
    # A config costed from the index's real color heights equals the index's own costs.
    rows = {h: index.rows_per_color(h) for h in (1, 2)}
    assert compute_palette2_costs(index.config, dimension=index.dim, rows_per_color=rows, bundle_rows=(1, 2)) == mixed
    with pytest.raises(ValueError, match="pair"):
        compute_palette2_costs(index, bundle_rows=(1, 2, 3))
    with pytest.raises(ValueError, match="only for a Palette2Config"):
        compute_palette2_costs(index, rows_per_color=rows)
    with pytest.raises(ValueError, match="summing"):
        compute_palette2_costs(index.config, dimension=index.dim, rows_per_color={1: rows[1], 2: rows[2][:-1]})


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_rho2_partition_index_search_is_bit_exact(
    palette2_corpus: Callable[..., tuple], palette2_config: Callable[..., object], metric: str
) -> None:
    """ρ_2 = 1 (K_2 H_2 = N, no Hop-2 duplicates): pointers, dedup and the C++ search stay 0-ULP exact."""
    x, q = palette2_corpus()
    cfg = palette2_config(metric, k2=75, h2=16, p2=6)  # K_2 = ceil(1200 / 16) at ρ_2 = 1
    index = Palette2Index.build(x, cfg)
    assert index.layout2.n_members.sum() == len(x) and (index.layout2.n_members == 16).all()
    results = Palette2SearchSession(index, q).search(index, top_k=20)
    for qv, res in zip(q, results, strict=True):
        ref = index.reference_query(qv, 20)
        assert np.array_equal(res.positions, ref.top_ids) and np.array_equal(res.scores, ref.top_scores)
        assert res.n_hit == int(ref.hit_mask.sum())
    assert [r.positions.tolist() for r in index.search(q, top_k=20)] == [r.positions.tolist() for r in results]


def _qrels(x: np.ndarray, q: np.ndarray, k: int = 10) -> dict[str, dict[str, int]]:
    top = np.argsort(-(q @ x.T), axis=1)[:, :k]
    return {f"q{i}": {f"d{j}": 1 for j in row} for i, row in enumerate(top)}


def _tiny(tmp_path: Path, x: np.ndarray, cache: str) -> object:
    d = x.shape[1]
    budget = (palette2_dict_bytes(d, d, 32) + 34 * 24) / (1 << 20)  # K_1 = 24, H_1 = 100
    return replace(DATASETS["msmarco_tasb"], name="tiny", opq_dim=d, budgets_mib=(budget,), b2_values=(32,), h2=16,
                   caches=(tmp_path / cache,), train_size=None)  # fmt: skip


def test_sweep_columns_shared_keys_and_bundled_reuse(tmp_path: Path, palette2_corpus: Callable[..., tuple]) -> None:
    x, q = palette2_corpus(6)
    n = len(x)
    kw = {"doc_ids": [f"d{i}" for i in range(n)], "query_ids": [f"q{i}" for i in range(len(q))]}
    probes = [(12.0, 4.0), (8.0, 3.25)]
    ds = _tiny(tmp_path, x, "a")
    logs: list[str] = []
    base = run_palette2_sweep(x, q, _qrels(x, q), ds, alpha_pairs=probes, log=logs.append, **kw)["rows"]
    assert sum("build" in s for s in logs) == 1
    for r in base:
        assert r["bundle_rows"] == r["hop1_bundle_rows"] == r["hop2_bundle_rows"] == 1 and r["rho_2"] == r["rho"] == 2.0
        assert r["online_bytes_shared_keys"] == r["online_bytes"] - 53_248
        assert list(r)[-2:] == ["rho_2", "online_bytes_shared_keys"]  # appended after every earlier column
    # Hop-2 bundling over the same cache: metrics come from the cached unbundled points, no build or search.
    logs.clear()
    bundled = run_palette2_sweep(x, q, _qrels(x, q), ds, alpha_pairs=probes, bundle_rows=(1, 2), log=logs.append, **kw)
    assert not any("build" in s for s in logs)
    # A fresh cache builds and searches, and gets the very same rows.
    logs.clear()
    fresh = run_palette2_sweep(x, q, _qrels(x, q), _tiny(tmp_path, x, "b"), alpha_pairs=probes, bundle_rows=(1, 2),
                               log=logs.append, **kw)["rows"]  # fmt: skip
    assert sum("build" in s for s in logs) == 1 and bundled["rows"] == fresh
    for r, b in zip(base, fresh, strict=True):
        assert b["bundle_rows"] == "1/2" and (b["hop1_bundle_rows"], b["hop2_bundle_rows"]) == (1, 2)
        assert b["hop1_upload_bytes"] == r["hop1_upload_bytes"] and b["hop2_upload_bytes"] < r["hop2_upload_bytes"]
        assert b["R@10"] == r["R@10"] and b["index_digest"] == r["index_digest"]
    fp = {"x_fp": "x", "q_fp": "q", "e_fp": "e"}
    cfg = plan_config(ds, n, x.shape[1], ds.budgets_mib[0], 32, 12.0, 4.0)
    assert point_key(**fp, cfg=cfg, top_k=100, bundle_rows=(1, 1)) == (
        "palette2_point_v2", "x", "q", "e", cfg.to_dict(), 100, 1)  # fmt: skip
    assert point_key(**fp, cfg=cfg, top_k=100, bundle_rows=(2, 2))[-1] == 2
    assert point_key(**fp, cfg=cfg, top_k=100, bundle_rows=(1, 2))[-1] == (1, 2)
    assert len(list((tmp_path / "a" / "points").iterdir())) == 4  # 2 unbundled + 2 re-costed bundled points
    assert not StageCache(tmp_path / "a").has_point(("missing",)) and not StageCache(None).has_point(("missing",))


def test_sweep_rho2_h2_and_ratios(tmp_path: Path, palette2_corpus: Callable[..., tuple]) -> None:
    x, q = palette2_corpus(4)
    n = len(x)
    kw = {"doc_ids": [f"d{i}" for i in range(n)], "query_ids": [f"q{i}" for i in range(len(q))], "log": lambda s: None}
    ds = replace(_tiny(tmp_path, x, "c"), caches=(None,))
    rows = run_palette2_sweep(x, q, _qrels(x, q), ds, alphas1=(8.0,), alpha2_ratios=(1.0, 0.5), rho2=1.0, **kw)["rows"]
    assert [(r["K_2"], r["H_2"], r["rho_2"], r["alpha_2"] / r["alpha_1"]) for r in rows] == [(75, 16, 1.0, 1.0),
                                                                                        (75, 16, 1.0, 0.5)]  # fmt: skip
    assert all(r["status"] == "complete" and r["P_2"] == choose_p(n, 75, r["alpha_2"], rho=1.0) for r in rows)
    rows = run_palette2_sweep(x, q, _qrels(x, q), replace(ds, h2=100), alphas1=(8.0,), rho2=1.0, **kw)["rows"]
    assert [(r["status"], r["H_2"], r["rho_2"]) for r in rows] == [("infeasible", 100, 1.0)]  # H_2 >= H_1 = 100


def test_cli_ratio_and_h2_kappa_exclusive(tmp_path: Path) -> None:
    assert [_ratio(t) for t in ("1/16", "0.25", "2")] == [0.0625, 0.25, 2.0]
    for bad in ("x", "1/0"):
        with pytest.raises(argparse.ArgumentTypeError, match="fraction"):
            _ratio(bad)
    with pytest.raises(ValueError, match="at most one"):
        palette2_main(["sweep", "--dataset", "sift1m_k100", "--output", str(tmp_path), "--h2", "16", "--kappa", "2"])
    with pytest.raises(ValueError, match="must be a positive integer"):
        palette2_main(["sweep", "--dataset", "sift1m_k100", "--output", str(tmp_path), "--h2", "0"])


def _write_fake_timed_run(
    run_dir: Path, system: str, config: dict[str, object], online_bytes: int, online_rounds: int = 1
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps({"system": system, "config": config}), encoding="utf-8")
    recs = [
        Record(
            system=system,
            query_index=i,
            setup_ms=1.0,
            client_query_ms=0.5,
            server_ms=1.0,
            network_ms=0.1,
            client_post_ms=0.2,
            up_bytes=1024,
            down_bytes=online_bytes - 1024,
            online_rounds=online_rounds,
            is_warmup=(i < 3),
            online_e2e_ms=1.8,
            client_state_bytes=4096,
            server_storage_bytes=8192,
        )
        for i in range(28)
    ]
    write_records_jsonl(run_dir / "records.jsonl", recs)


def test_compare_frontiers_and_run_palette2_sh(tmp_path: Path) -> None:
    art = tmp_path / "artifacts" / "sift1m_k100"
    timing_out = tmp_path / "p2_timing"
    sweep_csv = tmp_path / "palette2_payload.csv"
    lo_bytes, hi_bytes = 2 << 20, 80 << 20

    # 1-hop offline payload + 2 timed runs (2 MiB and 80 MiB).
    write_table(
        art / "offline" / "payload" / "payload.csv",
        [
            {"status": "complete", "B": 64, "K": 100, "P": 4, "H": 20, "R@10": 0.70, "R@100": 0.90, "RR@100": 0.50},
            {"status": "complete", "B": 64, "K": 100, "P": 32, "H": 20, "R@10": 0.95, "R@100": 0.99, "RR@100": 0.80},
        ],
    )
    for label, p, wire in (("g_lo", 4, lo_bytes), ("g_hi", 32, hi_bytes)):
        _write_fake_timed_run(
            art / "tcp_bench" / "palette_tcp" / label / "pal-inspire_t1",
            "pal-inspire",
            {"m_subvectors": 64, "n_clusters": 100, "n_probe": p, "max_cluster_size": 20},
            wire,
        )

    # Baseline (Tiptoe at 90 MiB).
    write_table(
        art / "offline" / "baselines" / "tiptoe" / "report.csv",
        [{"method": "tiptoe", "R@10": 0.85, "R@100": 0.95, "RR@100": 0.70}],
    )
    _write_fake_timed_run(
        art / "tcp_bench" / "baselines" / "tcp_bench" / "tiptoe_t1", "tiptoe", {}, 90 << 20, online_rounds=2
    )

    # Palette^2 sweep CSV + 2 timed runs (2 MiB and 80 MiB).
    pt_lo, pt_hi = Point(1.0, 64, 1.0, 0.5), Point(1.0, 64, 16.0, 16.0)
    write_table(
        sweep_csv,
        [
            {"status": "complete", "budget_mib": 1.0, "B_2": 64, "alpha_1": 1.0, "alpha_2": 0.5, "kappa": "",
             "R@10": 0.75, "R@100": 0.92, "RR@100": 0.55},
            {"status": "complete", "budget_mib": 1.0, "B_2": 64, "alpha_1": 16.0, "alpha_2": 16.0, "kappa": "",
             "R@10": 0.98, "R@100": 0.995, "RR@100": 0.85},
        ],
    )
    for pt, wire in ((pt_lo, lo_bytes), (pt_hi, hi_bytes)):
        _write_fake_timed_run(
            timing_out / "palette2_tcp" / pt.name / "pal2-inspire_t1", "pal2-inspire", {}, wire, online_rounds=2
        )

    out_dir = tmp_path / "cmp_out"
    assert (
        palette2_main(
            [
                "compare",
                "--dataset",
                "sift1m_k100",
                "--artifacts",
                str(art),
                "--timing-out",
                str(timing_out),
                "--sweep-csv",
                str(sweep_csv),
                "--output",
                str(out_dir),
            ]
        )
        == 0
    )
    assert {r["label"] for r in read_table(out_dir / "points.csv")} == {pt_lo.name, pt_hi.name, "g_lo", "g_hi", "tiptoe"}
    bytes_frontier = {
        r["label"] for r in read_table(out_dir / "frontiers.csv") if r["frontier"] == "online_bytes"
    }
    assert bytes_frontier == {pt_lo.name, pt_hi.name, "g_lo", "g_hi", "tiptoe"}

    script = Path(__file__).resolve().parents[1] / "experiments" / "scripts" / "run_palette2.sh"
    fake_py = tmp_path / "fake_py.sh"
    fake_py.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    fake_py.chmod(0o755)
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "DATA_ROOT": str(tmp_path / "data"),
        "PYTHON": str(fake_py),
    }

    def run_sh(stage: str, *extra: str) -> list[str]:
        res = subprocess.run(
            [str(script), "sift1m_k100", stage, *extra], env=env, capture_output=True, text=True, check=True
        )
        return [ln for ln in res.stdout.splitlines() if not ln.startswith("[run_palette2]")]

    expected_stage_flags = {
        ("sweep", ()): {"--dataset", "--output"},
        ("compare", ()): {"--dataset", "--artifacts", "--timing-out", "--sweep-csv", "--output"},
        ("timing", ("--point", "1,64,1,1", "--dry-run")): {"--dataset", "--out", "--point", "--dry-run"},
    }
    for (st, extra), exp_flags in expected_stage_flags.items():
        toks = run_sh(st, *extra)
        assert toks[toks.index("-m") + 1] == "experiments.palette2"
        assert toks[toks.index("-m") + 2] == st
        assert {t for t in toks if t.startswith("--")} == exp_flags | ({"--cache-dir"} & set(toks))

