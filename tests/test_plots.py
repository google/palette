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

"""Tests for experiments.plots (offline accuracy figures) and its re-exports from the experiment modules."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

from experiments import payload, plots, representation, routing

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
ARTIFACT_OFFLINE = (
    Path(__file__).resolve().parents[1] / "artifacts" / "msmarco_tasb" / "offline"
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _assert_png(path: Path) -> None:
    assert (
        path.is_file()
        and path.read_bytes()[:8] == PNG_MAGIC
        and path.stat().st_size > 1000
    )


def representation_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "representation": "dense",
            "dtype": "fp32",
            "bytes_per_row": 3072,
            "RR": 0.30,
            "client_state_bytes": 0,
        }
    ]
    for rep in ("pq", "opq", "pca_tiptoe"):
        for dt in ("int8", "fp32"):
            for i, b in enumerate((32, 48, 96)):
                rows.append(
                    {
                        "representation": rep,
                        "dtype": dt,
                        "bytes_per_row": b,
                        "RR": 0.1 + 0.03 * i,
                        "client_state_bytes": 4096 * b,
                    }
                )
    return rows


def routing_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    geom, budget = [], []
    for comp, coloring, *_ in plots.GEOM_CONFIGS:
        for i, k in enumerate(plots.K_TICKS[:3]):
            geom.append(
                {
                    "centroid_compression": comp,
                    "coloring": coloring,
                    "n_clusters": k,
                    "reach": 0.5 + 0.05 * i,
                    "routing_state_bytes": 1024 * k,
                    "unique_candidates": 2000 + i,
                }
            )
        for i, g in enumerate((0.5, 1.0, 2.0)):
            budget.append(
                {
                    "centroid_compression": comp,
                    "coloring": coloring,
                    "budget_mib": g,
                    "reach": 0.6 + 0.05 * i,
                    "feasible": i > 0,
                }
            )
    return geom, budget


def payload_rows() -> list[dict[str, Any]]:
    rows = []
    for g in (0.5, 1.0, 64.0):  # 64 MiB has no palette entry: exercises FALLBACK_STYLE
        for b in (48, 96):
            for j, a in enumerate((1.0, 2.0, 4.0)):
                rows.append(
                    {
                        "status": "complete",
                        "feasible": True,
                        "budget_mib": g,
                        "B": b,
                        "alpha": a,
                        "ciphertext_count": 50 * (j + 1) * b // 48,
                        "RR@100": 0.2 + 0.01 * j + 0.001 * g,
                    }
                )
    rows.append(
        {
            "status": "infeasible",
            "feasible": False,
            "budget_mib": 0.25,
            "B": 48,
            "alpha": 1.0,
            "ciphertext_count": "",
            "RR@100": "",
        }
    )
    return rows


def test_experiment_modules_reexport_plots() -> None:
    assert representation.plot_representation_grid is plots.plot_representation_grid
    assert routing.plot_routing_reach is plots.plot_routing_reach
    assert routing.plot_routing_diagnostics is plots.plot_routing_diagnostics
    assert payload.plot_payload_grid is plots.plot_payload_grid


def test_load_csv_rows_accepts_rows_summary_csv_and_directory(tmp_path: Path) -> None:
    rows = [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}]
    assert plots._load_csv_rows(rows, "t.csv") == rows
    assert plots._load_csv_rows({"rows": rows}, "t.csv") == rows
    assert plots._load_csv_rows({}, "t.csv") == []
    csv_path = _write_csv(tmp_path / "t.csv", rows)
    assert plots._load_csv_rows(csv_path, "unused.csv") == rows
    assert plots._load_csv_rows(str(tmp_path), "t.csv") == rows
    # Shards win over the default file and are concatenated in sorted order.
    _write_csv(tmp_path / "pair_b/t.csv", [{"a": "4", "b": "w"}])
    _write_csv(tmp_path / "pair_a/t.csv", [{"a": "3", "b": "z"}])
    assert [
        r["a"]
        for r in plots._load_csv_rows(tmp_path, "t.csv", shard_glob="pair_*/t.csv")
    ] == ["3", "4"]
    with pytest.raises(TypeError):
        plots._load_csv_rows(42, "t.csv")  # type: ignore[arg-type]


def test_lookup_dense_ceiling_precedence() -> None:
    dense_rows = [{"representation": "dense", "RR": "0.25"}]
    summary = {"dense_metrics": {"RR@100": 0.3}}
    assert (
        plots._lookup_dense_ceiling(dense_rows, override=12.5, summary=summary) == 12.5
    )
    assert plots._lookup_dense_ceiling(dense_rows, summary=summary) == pytest.approx(
        30.0
    )
    assert plots._lookup_dense_ceiling(dense_rows) == pytest.approx(25.0)
    assert (
        plots._lookup_dense_ceiling([{"representation": "pq", "RR": 0.1}])
        == plots.DEFAULT_DENSE_CEILING
    )


def test_plot_functions_write_pngs_from_rows_and_files(tmp_path: Path) -> None:
    rep = representation_rows()
    _assert_png(
        plots.plot_representation_grid(rep, tmp_path / "a" / "representation.png")
    )
    rep_csv = _write_csv(tmp_path / "rep" / "representation.csv", rep)
    _assert_png(
        plots.plot_representation_grid(
            rep_csv.parent, tmp_path / "rep.png", dense_baseline_rr=31.0
        )
    )

    geom, budget = routing_rows()
    _assert_png(plots.plot_routing_reach(geom, budget, tmp_path / "reach.png"))
    _assert_png(plots.plot_routing_diagnostics({"rows": geom}, tmp_path / "diag.png"))
    route_dir = tmp_path / "routing"
    _write_csv(route_dir / "geometry" / "geometry.csv", geom)  # nested fallback layout
    _write_csv(route_dir / "budget.csv", budget)
    assert plots.plot_routing_reach(route_dir) == route_dir / "reach.png"
    _assert_png(route_dir / "reach.png")
    _assert_png(plots.plot_routing_diagnostics(route_dir, tmp_path / "diag_dir.png"))
    with pytest.raises(ValueError, match="budget_data"):
        plots.plot_routing_reach(geom)

    pay = payload_rows()
    _assert_png(plots.plot_payload_grid(pay, tmp_path / "payload.png"))
    _assert_png(
        plots.plot_payload_grid(
            {"rows": pay, "dense_metrics": {"RR@100": 0.33}}, tmp_path / "p2.png"
        )
    )
    pay_dir = tmp_path / "payload"
    _write_csv(pay_dir / "pair_b48_g0.5" / "payload.csv", pay[:3])
    _write_csv(pay_dir / "pair_b96_g0.5" / "payload.csv", pay[3:6])
    _assert_png(plots.plot_payload_grid(pay_dir, tmp_path / "p3.png"))


def test_payload_points_skip_infeasible_and_scale_mrr() -> None:
    rows = [
        {
            "budget_mib": "1.0",
            "B": "48",
            "alpha": "1",
            "ciphertext_count": "10",
            "MRR100": "0.25",
        },
        {
            "budget_mib": "1.0",
            "B": "48",
            "alpha": "2",
            "ciphertext_count": "20",
            "RR@100": "27.5",
        },
        {
            "budget_mib": "1.0",
            "B": "48",
            "alpha": "4",
            "ciphertext_count": "30",
            "feasible": "False",
            "RR@100": "0.3",
        },
        {
            "budget_mib": "1.0",
            "B": "48",
            "alpha": "4",
            "ciphertext_count": "x",
            "RR@100": "0.3",
        },
        {
            "budget_mib": "2.0",
            "B": "96",
            "alpha": "4",
            "ciphertext_count": "5",
            "status": "error",
            "RR@100": "0.3",
        },
    ]
    assert plots._payload_points(rows) == {
        1.0: [(10, 25.0, 48, 1.0), (20, 27.5, 48, 2.0)]
    }


def test_cli_subcommands_and_render_all(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    offline = tmp_path / "offline"
    _write_csv(offline / "representation" / "representation.csv", representation_rows())
    geom, budget = routing_rows()
    _write_csv(offline / "routing" / "geometry.csv", geom)
    _write_csv(offline / "routing" / "budget.csv", budget)
    _write_csv(offline / "payload" / "payload.csv", payload_rows())

    assert plots.main(["representation", str(offline / "representation")]) == 0
    _assert_png(offline / "representation" / "representation.png")
    assert (
        plots.main(
            [
                "routing",
                str(offline / "routing" / "geometry.csv"),
                "--budget",
                str(offline / "routing" / "budget.csv"),
                "--reach-out",
                str(tmp_path / "r.png"),
            ]
        )
        == 0
    )
    _assert_png(tmp_path / "r.png")
    _assert_png(offline / "routing" / "routing_diagnostics.png")
    assert (
        plots.main(
            [
                "payload",
                str(offline / "payload" / "payload.csv"),
                "--out",
                str(tmp_path / "p.png"),
            ]
        )
        == 0
    )
    _assert_png(tmp_path / "p.png")

    out = tmp_path / "figs"
    assert plots.main(["all", str(offline), "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "payload.png",
        "reach.png",
        "representation.png",
        "routing_diagnostics.png",
    ]
    assert "Wrote" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        plots.main(["all", str(tmp_path / "empty"), "--out", str(out)])


@pytest.mark.skipif(
    not ARTIFACT_OFFLINE.is_dir(), reason="artifacts/msmarco_tasb/offline not present"
)
def test_render_all_from_tracked_artifacts(tmp_path: Path) -> None:
    written = plots.render_all(ARTIFACT_OFFLINE, tmp_path)
    assert set(written) == {"representation", "reach", "routing_diagnostics", "payload"}
    for path in written.values():
        _assert_png(path)
