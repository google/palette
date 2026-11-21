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

"""Tests for bench.aggregate (horizons, WAN projection, CSV/Markdown tables)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from bench.aggregate import (
    HORIZONS,
    amortized_bytes,
    amortized_latency_ms,
    horizon_key,
    parse_wan_spec,
    project_wan,
)
from bench.aggregate import (
    main as aggregate_main,
)
from bench.records import Record, write_records_jsonl
from bench.systems import get_adapter

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "logs"


def test_horizon_key_and_wan_spec() -> None:
    assert [horizon_key(q) for q in HORIZONS] == ["1", "100", "10000", "inf"]
    with pytest.raises(ValueError):
        horizon_key(0)
    assert parse_wan_spec("50:100") == (50.0, 100.0)
    with pytest.raises(ValueError):
        parse_wan_spec("invalid")
    with pytest.raises(ValueError):
        parse_wan_spec("10:0")


def test_amortization_horizons_and_wan_projection() -> None:
    # 1. Stateless ReInsPIRe (fresh key bundle per request): constant across all horizons Q
    pal_recs = get_adapter("pal-inspire").parse_logs(
        FIXTURES_DIR / "pal-inspire" / "server.jsonl",
        FIXTURES_DIR / "pal-inspire" / "client.jsonl",
    )
    r_pal = pal_recs[1]
    assert (
        amortized_bytes(r_pal, 1) == amortized_bytes(r_pal, math.inf) == 8192 + 12288
    )
    assert amortized_latency_ms(r_pal, 1) == pytest.approx(r_pal.total_online_ms)

    # 2. One-time offline cost record: strictly decreases from Q=1 -> Q=100 -> Q=inf
    r_onetime = Record(
        **{
            **r_pal.__dict__,
            "up_bytes": 8192,
            "down_bytes": 12288,
            "one_time_up_bytes": 98304,
            "one_time_client_s": 0.045,
        }
    )
    b1 = amortized_bytes(r_onetime, 1)
    b100 = amortized_bytes(r_onetime, 100)
    binf = amortized_bytes(r_onetime, math.inf)
    assert b1 == (8192 + 12288) + 98304
    assert b100 == pytest.approx((8192 + 12288) + 98304 / 100.0)
    assert binf == 8192 + 12288
    assert b1 > b100 > binf

    # 3. Tiptoe (real harness log): per-query token round at every horizon, one-time hint + routing state amortized
    tip_recs = get_adapter("tiptoe").parse_logs(
        FIXTURES_DIR / "tiptoe" / "server.jsonl",
        FIXTURES_DIR / "tiptoe" / "client.jsonl",
    )
    r_tip = tip_recs[1]
    tip_online = r_tip.up_bytes + r_tip.down_bytes
    tip_token = r_tip.offline_per_query_up_bytes + r_tip.offline_per_query_down_bytes
    assert (
        tip_token > 0 and r_tip.one_time_down_bytes > 0 and r_tip.one_time_up_bytes == 0
    )
    assert amortized_bytes(r_tip, math.inf) == tip_online + tip_token
    assert (
        amortized_bytes(r_tip, 1) == tip_online + tip_token + r_tip.one_time_down_bytes
    )
    assert amortized_latency_ms(r_tip, math.inf) == pytest.approx(
        r_tip.total_online_ms + r_tip.offline_per_query_ms
    )

    # 4. Pacmann (real harness log): one-time DB download plus a refresh every refreshed_window_queries
    pac_recs = get_adapter("pacmann").parse_logs(
        FIXTURES_DIR / "pacmann" / "server.jsonl",
        FIXTURES_DIR / "pacmann" / "client.jsonl",
    )
    r_pac = pac_recs[1]
    pac_online, window = (
        r_pac.up_bytes + r_pac.down_bytes,
        r_pac.refreshed_window_queries,
    )
    one_time, refresh = r_pac.one_time_down_bytes, r_pac.refreshed_down_bytes
    assert 0 < window and refresh > 0 and r_pac.online_rounds == 20
    assert amortized_bytes(r_pac, 1) == pytest.approx(
        pac_online + one_time + math.ceil(1 / window) * refresh
    )
    assert amortized_bytes(r_pac, 100) == pytest.approx(
        pac_online + one_time / 100 + math.ceil(100 / window) / 100 * refresh
    )
    assert amortized_bytes(r_pac, math.inf) == pytest.approx(
        pac_online + refresh / window
    )

    # WAN projection preserves compute time and scales with online_rounds * rtt_ms
    wan_pal = project_wan(r_pal, rtt_ms=50.0, bw_mbps=100.0)
    assert wan_pal["network_ms_wan"] == pytest.approx(50.0 + 8.0 * 20480 / 100_000.0)
    wan_pac = project_wan(r_pac, rtt_ms=50.0, bw_mbps=100.0)
    assert wan_pac["network_ms_wan"] == pytest.approx(
        20 * 50.0 + 8.0 * pac_online / 100_000.0
    )


def test_aggregate_runs_writes_csv_and_markdown(tmp_path: Path) -> None:
    run_dirs: list[Path] = []
    for idx, sys_name in enumerate(("pal-inspire", "tiptoe", "pacmann")):
        adapter = get_adapter(sys_name)
        recs = adapter.parse_logs(
            FIXTURES_DIR / sys_name / "server.jsonl",
            FIXTURES_DIR / sys_name / "client.jsonl",
        )
        rdir = tmp_path / f"run_{idx}_{sys_name}"
        rdir.mkdir(parents=True, exist_ok=True)
        write_records_jsonl(rdir / "records.jsonl", recs)
        (rdir / "manifest.json").write_text(
            json.dumps(
                {
                    "system": sys_name,
                    "threads": 4,
                    "profile": "loopback",
                    "config": {"dtype": "fp16", "recall_at_10": 0.91 - 0.02 * idx},
                }
            ),
            encoding="utf-8",
        )
        run_dirs.append(rdir)

    out_dir = tmp_path / "agg"
    rc = aggregate_main(
        [
            *[str(d) for d in run_dirs],
            "--out",
            str(out_dir),
            "--wan",
            "25:100",
            "--wan",
            "80:50",
        ]
    )
    assert rc == 0

    wide_csv = out_dir / "comparison.csv"
    long_csv = out_dir / "comparison_long.csv"
    md_path = out_dir / "summary.md"
    assert wide_csv.exists() and long_csv.exists() and md_path.exists()

    with wide_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert {r["system"] for r in rows} == {
        "pal-inspire",
        "tiptoe",
        "pacmann",
    }
    assert "wan_25ms_100mbps_online_e2e_ms" in rows[0]
    assert "amort_bytes_100" in rows[0]

    md_text = md_path.read_text(encoding="utf-8")
    for sys_name in ("pal-inspire", "tiptoe", "pacmann"):
        assert sys_name in md_text

    with long_csv.open(encoding="utf-8", newline="") as handle:
        long_rows = list(csv.DictReader(handle))
    assert {"system", "threads", "metric", "value"} <= set(long_rows[0])
    assert {r["system"] for r in long_rows} == {
        "pal-inspire",
        "tiptoe",
        "pacmann",
    }

    # Include a skipped oom run alongside completed runs.
    oom_dir = tmp_path / "run_3_pal2_oom"
    oom_dir.mkdir()
    (oom_dir / "manifest.json").write_text(
        json.dumps(
            {
                "system": "pal2-inspire",
                "status": "oom",
                "threads": 32,
                "profile": "loopback",
                "config": {"dtype": "int8"},
                "server_ram_estimate": {"hop1_bytes": 100, "hop2_bytes": 200, "total_bytes": 300},
                "mem_available_bytes": 250,
            }
        ),
        encoding="utf-8",
    )
    (oom_dir / "job2.json").write_text(
        json.dumps(
            {
                "costs": {
                    "upload_bytes": 1024,
                    "download_bytes": 2048,
                    "client_state_bytes": 4096,
                    "server_storage_bytes": 8192,
                }
            }
        ),
        encoding="utf-8",
    )
    out_oom = tmp_path / "agg_oom"
    assert aggregate_main([*[str(d) for d in run_dirs], str(oom_dir), "--out", str(out_oom)]) == 0
    with (out_oom / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        oom_rows = list(csv.DictReader(handle))
    assert len(oom_rows) == 4
    last = oom_rows[-1]
    assert last["system"] == "pal2-inspire" and last["status"] == "oom"
    assert last["server_ram_estimate_bytes"] == "300" and last["online_bytes"] == "3072.0"
    assert last["online_e2e_ms"] == ""
    assert "pal2-inspire (oom)" in (out_oom / "summary.md").read_text(encoding="utf-8")
