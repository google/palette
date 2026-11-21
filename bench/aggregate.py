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

"""Amortization horizons, analytical WAN projection, and CSV/Markdown table aggregation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bench.records import Record, read_records_jsonl

HORIZONS: tuple[int | float, ...] = (1, 100, 10_000, math.inf)


def horizon_key(q: float) -> str:
    """Format a query horizon Q as a column suffix ('1', '100', '10000', 'inf'); invariant: non-empty ASCII identifier."""
    if math.isinf(q):
        return "inf"
    if q < 1:
        raise ValueError(f"horizon q must be >= 1 or inf, got {q}")
    return str(int(q))


def parse_wan_spec(spec: str) -> tuple[float, float]:
    """Parse 'RTT_MS:BW_MBPS' into (rtt_ms, bw_mbps); invariant: rtt_ms >= 0 and bw_mbps > 0."""
    if ":" not in spec:
        raise ValueError(f"WAN specification must have form 'RTT_MS:BW_MBPS', got {spec!r}")
    rtt_s, bw_s = spec.split(":", 1)
    rtt_ms, bw_mbps = float(rtt_s), float(bw_s)
    if rtt_ms < 0.0 or bw_mbps <= 0.0:
        raise ValueError(f"invalid WAN parameters rtt_ms={rtt_ms}, bw_mbps={bw_mbps}")
    return rtt_ms, bw_mbps


def summarize_distribution(values: Sequence[float]) -> dict[str, float]:
    """Compute median, q25, q75, mean, and p95 over a non-empty sequence; invariant: q25 <= median <= q75 <= p95."""
    if not values:
        raise ValueError("values must not be empty")
    arr = np.asarray(values, dtype=np.float64)
    q25, median, q75, p95 = np.percentile(arr, [25.0, 50.0, 75.0, 95.0])
    return {
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "mean": float(np.mean(arr)),
        "p95": float(p95),
    }


def _refresh_factor(q: float, window_queries: float | None) -> float:
    """Return the per-query refresh multiplier ceil(Q / W) / Q for window W (or 1 / W at Q = inf)."""
    if window_queries is None or window_queries <= 0:
        return 0.0
    w = float(window_queries)
    if math.isinf(q):
        return 1.0 / w
    return math.ceil(float(q) / w) / float(q)


def amortized_bytes(rec: Record, q: float) -> float:
    """Compute per-query amortized communication bytes at horizon Q; invariant: monotone non-increasing in Q for Q multiples of W."""
    if not math.isinf(q) and q < 1:
        raise ValueError(f"horizon q must be >= 1 or inf, got {q}")
    online_b = float(rec.up_bytes + rec.down_bytes)
    offline_pq_b = float((rec.offline_per_query_up_bytes or 0) + (rec.offline_per_query_down_bytes or 0))
    one_time_b = float((rec.one_time_up_bytes or 0) + (rec.one_time_down_bytes or 0))
    one_time_term = 0.0 if math.isinf(q) else one_time_b / float(q)
    refresh_b = _refresh_factor(q, rec.refreshed_window_queries) * float(rec.refreshed_down_bytes or 0)
    return online_b + offline_pq_b + one_time_term + refresh_b


def amortized_latency_ms(rec: Record, q: float, *, online_ms: float | None = None) -> float:
    """Compute per-query amortized latency (ms) at horizon Q; invariant: >= total_online_ms."""
    if not math.isinf(q) and q < 1:
        raise ValueError(f"horizon q must be >= 1 or inf, got {q}")
    base_online_ms = rec.total_online_ms if online_ms is None else float(online_ms)
    offline_pq_ms = float(rec.offline_per_query_ms or 0.0)
    one_time_ms = 1000.0 * float(rec.one_time_client_s or 0.0)
    one_time_term = 0.0 if math.isinf(q) else one_time_ms / float(q)
    refresh_ms = _refresh_factor(q, rec.refreshed_window_queries) * 1000.0 * float(rec.refreshed_client_s or 0.0)
    return base_online_ms + offline_pq_ms + one_time_term + refresh_ms


def project_wan(rec: Record, *, rtt_ms: float, bw_mbps: float) -> dict[str, float]:
    """Project a Record's network_ms and online_e2e_ms onto a WAN link (rtt_ms, bw_mbps); invariant: preserves compute time."""
    if rtt_ms < 0.0 or bw_mbps <= 0.0:
        raise ValueError("rtt_ms must be >= 0 and bw_mbps > 0")
    total_bytes = float(rec.up_bytes + rec.down_bytes)
    network_ms_wan = float(rec.online_rounds) * float(rtt_ms) + (8.0 * total_bytes) / (float(bw_mbps) * 1000.0)
    base_net_ms = float(rec.network_ms or 0.0)
    compute_ms = max(0.0, rec.total_online_ms - base_net_ms)
    online_e2e_ms_wan = compute_ms + network_ms_wan
    return {
        "network_ms_wan": float(network_ms_wan),
        "online_e2e_ms_wan": float(online_e2e_ms_wan),
        "compute_ms": float(compute_ms),
    }


def summarize_records(
    records: Sequence[Record],
    *,
    horizons: Sequence[int | float] = HORIZONS,
    wan_specs: Sequence[tuple[float, float]] = (),
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-query Records into summary metrics, amortization horizons, and WAN projections; invariant: excludes warmups when non-warmup records exist."""
    if not records:
        raise ValueError("records must not be empty")
    measured = [r for r in records if not r.is_warmup] or list(records)
    first = measured[0]
    row: dict[str, Any] = {
        "system": first.system,
        "num_queries": len(measured),
        "online_rounds": first.online_rounds,
        "offline_rounds": first.offline_rounds,
        "client_state_bytes": first.client_state_bytes,
        "server_storage_bytes": first.server_storage_bytes,
    }
    if metadata:
        for k, v in metadata.items():
            if k not in row:
                row[k] = v
    metric_extractors = {
        "setup_ms": [r.setup_ms for r in measured],
        "client_query_ms": [r.client_query_ms for r in measured],
        "server_ms": [r.server_ms for r in measured],
        "network_ms": [float(r.network_ms or 0.0) for r in measured],
        "client_post_ms": [r.client_post_ms for r in measured],
        "online_e2e_ms": [r.total_online_ms for r in measured],
        "up_bytes": [float(r.up_bytes) for r in measured],
        "down_bytes": [float(r.down_bytes) for r in measured],
        "online_bytes": [float(r.total_online_bytes) for r in measured],
    }
    for name, vals in metric_extractors.items():
        stats = summarize_distribution(vals)
        row[name] = stats["median"]
        for stat_name, stat_val in stats.items():
            row[f"{name}_{stat_name}"] = stat_val
    for q in horizons:
        hk = horizon_key(q)
        b_stats = summarize_distribution([amortized_bytes(r, q) for r in measured])
        t_stats = summarize_distribution([amortized_latency_ms(r, q) for r in measured])
        row[f"amort_bytes_{hk}"] = b_stats["median"]
        row[f"amort_e2e_ms_{hk}"] = t_stats["median"]
    for rtt_ms, bw_mbps in wan_specs:
        tag = f"wan_{round(rtt_ms)}ms_{round(bw_mbps)}mbps"
        projs = [project_wan(r, rtt_ms=rtt_ms, bw_mbps=bw_mbps) for r in measured]
        row[f"{tag}_network_ms"] = summarize_distribution([p["network_ms_wan"] for p in projs])["median"]
        row[f"{tag}_online_e2e_ms"] = summarize_distribution([p["online_e2e_ms_wan"] for p in projs])["median"]
    return row


def write_wide_csv(path: Path, summaries: Sequence[Mapping[str, Any]]) -> None:
    """Write aggregated system summaries in wide CSV format (one row per run); invariant: deterministic column order."""
    if not summaries:
        raise ValueError("summaries must not be empty")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for s in summaries:
        for k in s:
            if k not in cols:
                cols.append(k)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: ("" if s.get(k) is None else s.get(k)) for k in cols})


def write_long_csv(path: Path, summaries: Sequence[Mapping[str, Any]]) -> None:
    """Write aggregated system summaries in tidy long CSV format (system, metric, value); invariant: one metric per row."""
    if not summaries:
        raise ValueError("summaries must not be empty")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    id_keys = ("system", "threads", "profile", "dtype")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*id_keys, "metric", "value"])
        writer.writeheader()
        for s in summaries:
            base = {k: s.get(k, "") for k in id_keys}
            for k, v in s.items():
                if k in id_keys or v is None:
                    continue
                writer.writerow({**base, "metric": k, "value": v})


def format_markdown_table(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Render a concise Markdown comparison table across systems; invariant: includes online latency, bytes, and Q=100 amortization."""
    if not summaries:
        raise ValueError("summaries must not be empty")
    headers = (
        "System",
        "Rounds",
        "Client Query (ms)",
        "Server (ms)",
        "Client Post (ms)",
        "Online E2E (ms)",
        "Online (KB)",
        "Amort E2E Q=100 (ms)",
        "Amort Q=100 (KB)",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for s in summaries:
        online_kb = float(s.get("online_bytes") or 0.0) / 1024.0
        amort_kb = float(s.get("amort_bytes_100") or s.get("online_bytes") or 0.0) / 1024.0
        if s.get("status") == "oom":
            lines.append(
                f"| {s['system']} (oom) | {s.get('online_rounds', 1)} | "
                f"oom | oom | oom | oom | {online_kb:.1f} | oom | {amort_kb:.1f} |"
            )
            continue
        lines.append(
            f"| {s['system']} | {s.get('online_rounds', 1)} | "
            f"{float(s.get('client_query_ms') or 0.0):.2f} | "
            f"{float(s.get('server_ms') or 0.0):.2f} | "
            f"{float(s.get('client_post_ms') or 0.0):.2f} | "
            f"{float(s.get('online_e2e_ms') or 0.0):.2f} | "
            f"{online_kb:.1f} | "
            f"{float(s.get('amort_e2e_ms_100') or s.get('online_e2e_ms') or 0.0):.2f} | "
            f"{amort_kb:.1f} |"
        )
    return "\n".join(lines) + "\n"


def write_markdown_summary(path: Path, summaries: Sequence[Mapping[str, Any]]) -> None:
    """Write the Markdown comparison table to path; invariant: parent directories are created and content matches format_markdown_table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_markdown_table(summaries), encoding="utf-8")


def _summarize_oom(run_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Build a reported non-run summary row for a point skipped with ``status == 'oom'``."""
    system = str(manifest.get("system", run_dir.name.rsplit("_t", 1)[0]))
    ram = manifest.get("server_ram_estimate") or manifest.get("geometry", {}).get("server_ram_estimate") or {}
    avail = manifest.get("mem_available_bytes") or manifest.get("geometry", {}).get("mem_available_bytes")
    row: dict[str, Any] = {
        "system": system,
        "status": "oom",
        "num_queries": 0,
        "online_rounds": 2 if system == "pal2-inspire" else 1,
        "offline_rounds": 0,
        "client_state_bytes": None,
        "server_storage_bytes": None,
        "threads": manifest.get("threads", 1),
        "profile": manifest.get("profile", "loopback"),
        "dtype": manifest.get("config", {}).get("dtype", "int8"),
        "server_ram_estimate_bytes": ram.get("total_bytes"),
        "mem_available_bytes": avail,
    }
    for meta_name in ("job.json", "job2.json"):
        meta_path = Path(run_dir) / meta_name
        if meta_path.is_file():
            try:
                costs = json.loads(meta_path.read_text(encoding="utf-8")).get("costs", {})
                row["client_state_bytes"] = costs.get("client_state_bytes")
                row["server_storage_bytes"] = costs.get("server_storage_bytes")
                up, down = costs.get("upload_bytes"), costs.get("download_bytes")
                if up is not None and down is not None:
                    row["up_bytes"] = float(up)
                    row["down_bytes"] = float(down)
                    row["online_bytes"] = float(int(up) + int(down))
            except (OSError, ValueError, TypeError, AttributeError):
                pass
            break
    return row


def aggregate_runs(
    run_dirs: Sequence[Path],
    out_dir: Path,
    *,
    wan_specs: Sequence[tuple[float, float]] = (),
) -> list[dict[str, Any]]:
    """Aggregate benchmark run directories into comparison.csv, comparison_long.csv, and summary.md; invariant: returns one summary dict per run_dir."""
    summaries: list[dict[str, Any]] = []
    for rdir in run_dirs:
        rdir = Path(rdir)
        manifest_path = rdir / "manifest.json"
        m: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if m.get("status") == "oom":
            summaries.append(_summarize_oom(rdir, m))
            continue
        records = read_records_jsonl(rdir / "records.jsonl")
        meta: dict[str, Any] = (
            {
                "threads": m.get("threads", 1),
                "profile": m.get("profile", "loopback"),
                "dtype": m.get("config", {}).get("dtype", "fp32"),
            }
            if m
            else {}
        )
        summaries.append(summarize_records(records, wan_specs=wan_specs, metadata=meta))
    out_dir = Path(out_dir)
    write_wide_csv(out_dir / "comparison.csv", summaries)
    write_long_csv(out_dir / "comparison_long.csv", summaries)
    write_markdown_summary(out_dir / "summary.md", summaries)
    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for aggregating benchmark run directories; invariant: returns 0 after writing CSV and Markdown tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Benchmark run directories containing records.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for CSV and Markdown tables")
    parser.add_argument("--wan", action="append", default=[], help="WAN spec RTT_MS:BW_MBPS (repeatable)")
    args = parser.parse_args(argv)
    wan_specs = [parse_wan_spec(s) for s in args.wan]
    aggregate_runs(args.runs, args.out, wan_specs=wan_specs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
