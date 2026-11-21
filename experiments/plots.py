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

"""Paper figures for the offline accuracy experiments: representation, routing reach/diagnostics, and payload frontier.

Every figure accepts in-memory rows (a list of row dicts or an experiment summary with a ``rows`` key), a CSV file,
or an experiment output directory, and writes one PNG. ``python -m experiments.plots all OFFLINE_DIR --out DIR``
renders every figure whose inputs exist under ``OFFLINE_DIR/{representation,routing,payload}``.
"""

from __future__ import annotations

import argparse
import functools
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from experiments.helpers import read_table

PlotData = Sequence[Mapping[str, Any]] | Mapping[str, Any] | str | Path

DATASET_TITLE = "MS MARCO Document (TAS-B)"
# Exact fp32 inner-product MRR@100 (%) on MS MARCO Document (TAS-B); used when the rows carry no dense baseline.
DEFAULT_DENSE_CEILING = 34.61
DPI = 200

# (centroid_compression, coloring, color, linestyle, marker, label) for routing curves.
GEOM_CONFIGS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("fp32", "off", "#333333", "-", "s", "fp32 uncolored"),
    ("fp32", "localsearch", "#333333", "--", "s", "fp32 colored"),
    ("pq192", "localsearch", "#1f77b4", "-", "o", "pq192 colored"),
    ("pq96", "localsearch", "#2ca02c", "-", "^", "pq96 colored"),
    ("pq48", "localsearch", "#ff7f0e", "-", "v", "pq48 colored"),
)
# Client-state budget Γ (MiB) -> (color, marker) for payload frontiers.
BUDGET_PALETTE: dict[float, tuple[str, str]] = {
    0.5: ("#8c564b", "o"),
    1.0: ("#e377c2", "s"),
    2.0: ("#9467bd", "^"),
    4.0: ("#d62728", "D"),
    8.0: ("#ff7f0e", "v"),
    16.0: ("#2ca02c", "p"),
    32.0: ("#1f77b4", "h"),
}
FALLBACK_STYLE = ("#333333", "o")
# (representation, dtype) -> (color, linestyle, marker, label) for representation curves.
REPRESENTATION_STYLES: dict[tuple[str, str], tuple[str, str, str, str]] = {
    ("pq", "int8"): ("#1f77b4", "-", "s", "PQ8 (int8)"),
    ("opq", "int8"): ("#2ca02c", "-", "o", "OPQ8 (int8)"),
    ("pca_tiptoe", "int8"): ("#d62728", "--", "^", "Tiptoe 5-bit PCA (int8)"),
    ("pq", "fp32"): ("#1f77b4", ":", "x", "PQ8 (fp32 basis)"),
    ("opq", "fp32"): ("#2ca02c", ":", "+", "OPQ8 (fp32 basis)"),
    ("pca_tiptoe", "fp32"): ("#d62728", ":", "1", "Tiptoe 5-bit PCA (fp32 basis)"),
}
B_TICKS = (16, 24, 32, 48, 64, 96, 128, 192, 384)
K_TICKS = (2535, 5070, 10140, 20280, 40560, 81120)
BUDGET_TICKS_MIB = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
SCAN_SLOTS = 2535


@functools.cache
def _pyplot() -> ModuleType:
    """Return ``matplotlib.pyplot`` on the non-interactive Agg backend (configured once, imported lazily)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _load_csv_rows(
    data: PlotData, default_filename: str, *, shard_glob: str | None = None
) -> list[dict[str, Any]]:
    """Return row dicts from rows, a summary mapping (``rows`` key), a CSV file, or a directory.

    A directory reads every ``shard_glob`` match (sorted) when there is one, else ``dir/default_filename``.
    Invariant: raises TypeError for unsupported inputs and never mutates the caller's rows.
    """
    if isinstance(data, (str, Path)):
        path = Path(data)
        if not path.is_dir():
            return read_table(path)
        shards = sorted(path.glob(shard_glob)) if shard_glob else []
        if shards:
            return [row for shard in shards for row in read_table(shard)]
        return read_table(path / default_filename)
    if isinstance(data, Mapping):
        return [dict(r) for r in data.get("rows", [])]
    if isinstance(data, Sequence):
        return [dict(r) for r in data]
    raise TypeError(f"Unsupported plot data type: {type(data)}")


def _lookup_dense_ceiling(
    rows: Sequence[Mapping[str, Any]],
    *,
    override: float | None = None,
    summary: PlotData | None = None,
) -> float:
    """Return the exact dense MRR@100 ceiling in percent.

    Precedence: ``override``, then ``summary['dense_metrics']['RR@100']``, then the ``representation == 'dense'``
    row's ``RR``, else DEFAULT_DENSE_CEILING.
    """
    if override is not None:
        return float(override)
    if isinstance(summary, Mapping):
        dense_mrr = summary.get("dense_metrics", {}).get("RR@100")
        if dense_mrr is not None:
            return float(dense_mrr) * 100
    dense_row = next((r for r in rows if str(r.get("representation")) == "dense"), None)
    if dense_row and dense_row.get("RR") not in (None, ""):
        return float(dense_row["RR"]) * 100
    return DEFAULT_DENSE_CEILING


def _save_figure(
    fig: Any, out_path: str | Path, *, rect: Sequence[float] | None = None
) -> Path:
    """Lay out, write, and close fig; invariant: creates parent directories and returns the written path."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if rect is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=list(rect))
    fig.savefig(target)
    _pyplot().close(fig)
    return target


def _is_feasible(row: Mapping[str, Any]) -> bool:
    return str(row.get("feasible", "True")).strip().lower() != "false"


def _routing_series(
    rows: Iterable[Mapping[str, Any]],
    compression: str,
    coloring: str,
    *,
    x_key: str,
    feasible_only: bool = False,
) -> list[Mapping[str, Any]]:
    """Rows for one (centroid_compression, coloring) curve sorted by x_key."""
    subset = [
        r
        for r in rows
        if str(r.get("centroid_compression")) == compression
        and str(r.get("coloring")) == coloring
        and (not feasible_only or _is_feasible(r))
    ]
    return sorted(subset, key=lambda r: float(r[x_key]))


def _style_axis(
    ax: Any,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend_loc: str | None = None,
    legend_size: float = 7.5,
    label_size: int = 10,
) -> None:
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=label_size)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=label_size)
    if title:
        ax.set_title(title, fontsize=label_size + 1)
    ax.grid(True, which="both", alpha=0.25)
    if legend_loc:
        ax.legend(fontsize=legend_size, loc=legend_loc, framealpha=0.9)


def _set_log2_ticks(
    ax: Any,
    ticks: Sequence[float],
    labels: Sequence[str],
    *,
    fontsize: float | None = None,
) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ticks))
    if fontsize is None:
        ax.set_xticklabels(list(labels))
    else:
        ax.set_xticklabels(list(labels), fontsize=fontsize)


def plot_representation_grid(
    data: PlotData,
    out_path: str | Path,
    *,
    dense_baseline_rr: float | None = None,
) -> Path:
    """Plot document representation quality (MRR@100 vs byte budget B) and client state size.

    Invariant: writes a two-panel PNG figure to ``out_path`` comparing PQ8, OPQ8,
    and Tiptoe 5-bit PCA with dense baseline.
    """
    plt = _pyplot()
    rows = _load_csv_rows(data, "representation.csv")
    dense_rr = _lookup_dense_ceiling(rows, override=dense_baseline_rr)
    fig, (ax, state_ax) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(8.0, 7.0),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        dpi=DPI,
    )
    for (rep, dt), (color, ls, marker, label) in REPRESENTATION_STYLES.items():
        subset = sorted(
            (
                r
                for r in rows
                if str(r.get("representation")) == rep and str(r.get("dtype")) == dt
            ),
            key=lambda r: int(r["bytes_per_row"]),
        )
        if not subset:
            continue
        xs = [int(r["bytes_per_row"]) for r in subset]
        style = {"color": color, "linestyle": ls, "marker": marker, "linewidth": 1.5}
        ax.plot(
            xs,
            [float(r["RR"]) * 100 for r in subset],
            label=label,
            markersize=5,
            **style,
        )
        state_ax.plot(
            xs,
            [float(r["client_state_bytes"]) / 1024.0 for r in subset],
            markersize=4,
            **style,
        )

    ax.axhline(
        dense_rr,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        label=f"Uncompressed Dense Baseline ({dense_rr:.2f}%)",
    )
    _set_log2_ticks(ax, B_TICKS, [str(t) for t in B_TICKS])
    ax.set_ylabel("MRR@100 (%)", fontsize=11)
    ax.set_title(
        f"{DATASET_TITLE} · Document Representation Quality vs Byte Budget",
        fontsize=12,
        pad=12,
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    _style_axis(
        state_ax,
        xlabel="B (bytes / document, log scale)",
        ylabel="Client State (KiB)",
        label_size=11,
    )
    return _save_figure(fig, out_path)


def _routing_paths(directory: Path) -> tuple[Path, Path]:
    """Return (geometry.csv, budget.csv) in directory, falling back to the geometry/ and budget/ sub-runs."""
    geom = directory / "geometry.csv"
    budget = directory / "budget.csv"
    return (
        geom if geom.exists() else directory / "geometry" / "geometry.csv",
        budget if budget.exists() else directory / "budget" / "budget.csv",
    )


def plot_routing_reach(
    geom_data: PlotData,
    budget_data: PlotData | None = None,
    out_path: str | Path | None = None,
) -> Path:
    """Plot routed candidate reach across geometry and client-budget sweeps.

    Invariant: writes a two-panel PNG figure to ``out_path`` comparing uncolored
    and colored centroid routing across active probes P and client budgets Γ.
    """
    plt = _pyplot()
    if budget_data is None:
        if not (isinstance(geom_data, (str, Path)) and Path(geom_data).is_dir()):
            raise ValueError(
                "budget_data must be provided if geom_data is not a directory containing both CSVs"
            )
        directory = Path(geom_data)
        geom_data, budget_data = _routing_paths(directory)
        out_path = directory / "reach.png" if out_path is None else out_path
    geom_rows = _load_csv_rows(geom_data, "geometry.csv")
    budget_rows = _load_csv_rows(budget_data, "budget.csv")

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=DPI)
    for comp, coloring, color, ls, marker, label in GEOM_CONFIGS:
        style = {
            "color": color,
            "linestyle": ls,
            "marker": marker,
            "label": label,
            "linewidth": 1.4,
            "markersize": 4,
        }
        if geom := _routing_series(geom_rows, comp, coloring, x_key="n_clusters"):
            ax_left.plot(
                [int(r["n_clusters"]) for r in geom],
                [float(r["reach"]) * 100 for r in geom],
                **style,
            )
        if budget := _routing_series(
            budget_rows, comp, coloring, x_key="budget_mib", feasible_only=True
        ):
            ax_right.plot(
                [float(r["budget_mib"]) for r in budget],
                [float(r["reach"]) * 100 for r in budget],
                **style,
            )

    reach_label = "Judged-Positive Candidate Reach (%)"
    _set_log2_ticks(
        ax_left,
        K_TICKS,
        [f"{k:,}\n(P={round(k / SCAN_SLOTS)})" for k in K_TICKS],
        fontsize=8,
    )
    _style_axis(
        ax_left,
        xlabel=f"Clusters K and Probes P (Fixed S = {SCAN_SLOTS:,} slots)",
        ylabel=reach_label,
        title=f"Fixed Geometry Sweep (P = K / {SCAN_SLOTS:,})",
        legend_loc="lower right",
    )
    _set_log2_ticks(
        ax_right, BUDGET_TICKS_MIB, [f"{b:g}M" for b in BUDGET_TICKS_MIB], fontsize=9
    )
    _style_axis(
        ax_right,
        xlabel="Client-State Budget (MiB)",
        ylabel=reach_label,
        title="Fixed Client-State Budget Sweep",
        legend_loc="lower right",
    )
    fig.suptitle(f"{DATASET_TITLE} · Routing Candidate Reach", fontsize=13, y=0.98)
    return _save_figure(
        fig, Path("reach.png") if out_path is None else out_path, rect=(0, 0, 1, 0.95)
    )


def plot_routing_diagnostics(geom_data: PlotData, out_path: str | Path) -> Path:
    """Plot routing diagnostics (system state size and unique candidates scanned) vs clusters K.

    Invariant: writes a two-panel PNG figure to ``out_path`` comparing centroid state sizes
    and candidate counts across configurations.
    """
    plt = _pyplot()
    if isinstance(geom_data, (str, Path)) and Path(geom_data).is_dir():
        geom_data = _routing_paths(Path(geom_data))[0]
    geom_rows = _load_csv_rows(geom_data, "geometry.csv")
    fig, (ax_bytes, ax_cand) = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=DPI)
    for comp, coloring, color, ls, marker, label in GEOM_CONFIGS:
        subset = _routing_series(geom_rows, comp, coloring, x_key="n_clusters")
        if not subset:
            continue
        xs = [int(r["n_clusters"]) for r in subset]
        style = {
            "color": color,
            "linestyle": ls,
            "marker": marker,
            "label": label,
            "linewidth": 1.4,
            "markersize": 4,
        }
        ax_bytes.plot(
            xs,
            [float(r["routing_state_bytes"]) / (1024.0 * 1024.0) for r in subset],
            **style,
        )
        ax_cand.plot(xs, [float(r["unique_candidates"]) for r in subset], **style)

    k_labels = [f"{k:,}" for k in K_TICKS]
    _set_log2_ticks(ax_bytes, K_TICKS, k_labels, fontsize=8)
    ax_bytes.set_yscale("log", base=2)
    _style_axis(
        ax_bytes,
        xlabel="Clusters K",
        ylabel="Routing State Size (MiB, log scale)",
        title="Routing State Size vs K",
        legend_loc="upper left",
    )
    _set_log2_ticks(ax_cand, K_TICKS, k_labels, fontsize=8)
    _style_axis(
        ax_cand,
        xlabel="Clusters K",
        ylabel="Mean Unique Candidates Scanned",
        title=f"Scanned Candidates vs K (Slots = {SCAN_SLOTS:,})",
        legend_loc="lower left",
    )
    fig.suptitle(
        f"{DATASET_TITLE} · Routing System State & Candidate Footprint",
        fontsize=13,
        y=0.98,
    )
    return _save_figure(fig, out_path, rect=(0, 0, 1, 0.95))


def _payload_points(
    rows: Iterable[Mapping[str, Any]],
) -> dict[float, list[tuple[int, float, int, float]]]:
    """Group complete, feasible payload rows by budget Γ as (ciphertexts, MRR@100 %, B, α) points."""
    by_budget: dict[float, list[tuple[int, float, int, float]]] = {}
    for r in rows:
        if not _is_feasible(r) or str(r.get("status", "complete")) != "complete":
            continue
        try:
            mrr_val = r.get("MRR100", r.get("RR@100"))
            if mrr_val is None:
                continue
            mrr = float(mrr_val) * 100 if float(mrr_val) <= 1.0 else float(mrr_val)
            point = (
                int(r["ciphertext_count"]),
                mrr,
                int(r.get("B", r.get("m_subvectors", 0))),
                float(r.get("alpha", 0.0)),
            )
            by_budget.setdefault(float(r["budget_mib"]), []).append(point)
        except (ValueError, KeyError):
            continue
    return by_budget


def plot_payload_grid(
    data: PlotData,
    out_path: str | Path,
    *,
    dense_baseline_rr: float | None = None,
) -> Path:
    """Plot routed end-to-end MRR@100 vs retrieved PIR ciphertexts per query.

    Invariant: writes a PNG figure to ``out_path`` displaying per-client-budget
    Γ in {0.5, 1, 2, 4, 8, 16, 32} MiB Pareto frontier curves (opaque)
    with low-opacity background (B, α) evaluated points and exact baseline.
    """
    plt = _pyplot()
    rows = _load_csv_rows(data, "payload.csv", shard_glob="pair_*/payload.csv")
    dense_rr = _lookup_dense_ceiling(rows, override=dense_baseline_rr, summary=data)
    fig, ax = plt.subplots(figsize=(9.0, 6.0), dpi=DPI)
    for g, pts in sorted(_payload_points(rows).items()):
        color, marker = BUDGET_PALETTE.get(g, FALLBACK_STYLE)
        # 1. Background: all evaluated (B, α) combinations at this budget Γ
        ax.scatter(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=color,
            s=20,
            alpha=0.22,
            edgecolors="none",
            zorder=2,
        )
        b_groups: dict[int, list[tuple[int, float, int, float]]] = {}
        for p in pts:
            b_groups.setdefault(p[2], []).append(p)
        for b_pts in b_groups.values():
            b_pts.sort(key=lambda p: p[0])
            ax.plot(
                [p[0] for p in b_pts],
                [p[1] for p in b_pts],
                color=color,
                linestyle=":",
                linewidth=0.8,
                alpha=0.20,
                zorder=1,
            )
        # 2. Pareto-optimal frontier at this budget Γ
        frontier: list[tuple[int, float]] = []
        best_y = -float("inf")
        for x, y, _b_val, _alpha_val in sorted(pts, key=lambda p: (p[0], -p[1])):
            if y > best_y:
                frontier.append((x, y))
                best_y = y
        ax.plot(
            [p[0] for p in frontier],
            [p[1] for p in frontier],
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=2.2,
            markersize=6,
            label=rf"$\Gamma = {g:g}$ MiB Frontier",
            zorder=4,
        )

    ax.axhline(
        dense_rr,
        color="#333333",
        linestyle="--",
        linewidth=1.3,
        label=f"Exact Dense Baseline ({dense_rr:.2f}%)",
        zorder=3,
    )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Retrieved PIR Ciphertexts per Query (log scale)", fontsize=11)
    ax.set_ylabel("Routed End-to-End MRR@100 (%)", fontsize=11)
    ax.set_title(
        f"{DATASET_TITLE} · Client-State Pareto Frontiers (MRR@100 vs Ciphertext Download)",
        fontsize=12,
        pad=12,
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    return _save_figure(fig, out_path)


def _default_out(source: Path, filename: str) -> Path:
    return source / filename if source.is_dir() else source.parent / filename


def render_all(offline_dir: str | Path, out_dir: str | Path) -> dict[str, Path]:
    """Render every figure whose inputs exist under offline_dir/{representation,routing,payload} into out_dir.

    Invariant: returns {figure stem: written PNG path}; missing experiment directories are skipped.
    """
    root, out = Path(offline_dir), Path(out_dir)
    written: dict[str, Path] = {}
    if (root / "representation" / "representation.csv").is_file():
        written["representation"] = plot_representation_grid(
            root / "representation", out / "representation.png"
        )
    geom_csv, budget_csv = _routing_paths(root / "routing")
    if geom_csv.is_file():
        if budget_csv.is_file():
            written["reach"] = plot_routing_reach(
                geom_csv, budget_csv, out / "reach.png"
            )
        written["routing_diagnostics"] = plot_routing_diagnostics(
            geom_csv, out / "routing_diagnostics.png"
        )
    payload_dir = root / "payload"
    if (payload_dir / "payload.csv").is_file() or any(
        payload_dir.glob("pair_*/payload.csv")
    ):
        written["payload"] = plot_payload_grid(payload_dir, out / "payload.png")
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m experiments.plots``); invariant: returns 0 after writing the requested figures."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="figure", required=True)
    p_rep = sub.add_parser(
        "representation", help="MRR@100 and client state vs bytes per document B"
    )
    p_rep.add_argument(
        "source", type=Path, help="representation.csv or its experiment directory"
    )
    p_rep.add_argument(
        "--out",
        type=Path,
        default=None,
        help="PNG path (default: representation.png next to source)",
    )
    p_rep.add_argument(
        "--dense-rr", type=float, default=None, help="dense MRR@100 ceiling in percent"
    )
    p_route = sub.add_parser("routing", help="routing reach and routing diagnostics")
    p_route.add_argument(
        "source", type=Path, help="routing experiment directory or geometry.csv"
    )
    p_route.add_argument(
        "--budget",
        type=Path,
        default=None,
        help="budget.csv (required when source is a CSV)",
    )
    p_route.add_argument(
        "--reach-out",
        type=Path,
        default=None,
        help="reach PNG (default: reach.png next to source)",
    )
    p_route.add_argument(
        "--diag-out",
        type=Path,
        default=None,
        help="diagnostics PNG (default: routing_diagnostics.png next to source)",
    )
    p_pay = sub.add_parser(
        "payload", help="MRR@100 vs retrieved ciphertexts Pareto frontiers"
    )
    p_pay.add_argument(
        "source",
        type=Path,
        help="payload.csv or a payload directory (pair_*/payload.csv shards)",
    )
    p_pay.add_argument(
        "--out",
        type=Path,
        default=None,
        help="PNG path (default: payload.png next to source)",
    )
    p_pay.add_argument(
        "--dense-rr", type=float, default=None, help="dense MRR@100 ceiling in percent"
    )
    p_all = sub.add_parser(
        "all", help="every figure under an offline results directory"
    )
    p_all.add_argument(
        "source",
        type=Path,
        help="directory holding representation/, routing/, payload/",
    )
    p_all.add_argument(
        "--out", type=Path, required=True, help="output directory for the PNGs"
    )
    args = parser.parse_args(argv)

    src: Path = args.source
    if args.figure == "representation":
        written = [
            plot_representation_grid(
                src,
                args.out or _default_out(src, "representation.png"),
                dense_baseline_rr=args.dense_rr,
            )
        ]
    elif args.figure == "routing":
        reach_out = args.reach_out or _default_out(src, "reach.png")
        geom_csv = _routing_paths(src)[0] if src.is_dir() else src
        written = [
            plot_routing_reach(src, args.budget, reach_out),
            plot_routing_diagnostics(
                geom_csv, args.diag_out or _default_out(src, "routing_diagnostics.png")
            ),
        ]
    elif args.figure == "payload":
        written = [
            plot_payload_grid(
                src,
                args.out or _default_out(src, "payload.png"),
                dense_baseline_rr=args.dense_rr,
            )
        ]
    else:
        written = list(render_all(src, args.out).values())
        if not written:
            parser.error(
                f"no representation/, routing/, or payload/ results found under {src}"
            )
    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
