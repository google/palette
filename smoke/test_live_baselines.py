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

"""Live loopback TCP runs of the three baselines through the ``bench.run`` CLI: plan, run (fit + export + TCP),
verify, aggregate. Each runs at ``--threads 2`` on tiny synthetic data whose queries are perturbed copies of known
documents, so the retrieved top-1 ids are checked exactly.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from smoke.conftest import require, unit_rows

THREADS = 2


@pytest.fixture(autouse=True)
def _one_cpu_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit on one CPU of this process: deterministic (multithreaded graph / HNSW builds are not), and independent of
    the CPU numbers pinned in bench/hosts.json."""
    from experiments import artifact_accuracy

    monkeypatch.setattr(artifact_accuracy, "_resolve_execution_cpuset", lambda threads=16: str(min(os.sched_getaffinity(0))))


def _run_cli(system: str, inputs: Path, root: Path, n: int, d: int, targets: list[int], *plan_flags: str) -> None:
    from bench.aggregate import main as aggregate_main
    from bench.records import read_records_jsonl
    from bench.run import main as run_main
    from bench.run import verify_run

    plan = root / "plan.json"
    assert run_main(["plan", "--system", system, "--documents", str(n), "--dimension", str(d),
                     "--threads", str(THREADS), *plan_flags, "--out", str(plan)]) == 0
    assert run_main(["run", "--plan", str(plan), "--inputs", str(inputs), "--out", str(root)]) == 0
    run_dir = root / f"000_{system}_t{THREADS}"
    assert verify_run(run_dir)["records"] == 1 + len(targets)
    records = read_records_jsonl(run_dir / "records.jsonl")
    assert [(r.query_index, r.is_warmup) for r in records] == [(0, True), *((i, False) for i in range(len(targets)))]
    assert [r.top_ids[0] for r in records if not r.is_warmup] == targets
    for rec in records:
        assert rec.up_bytes > 0 and rec.down_bytes > 0 and all(0 <= i < n for i in rec.top_ids)
    assert aggregate_main([str(run_dir), "--out", str(root / "comparison"), "--wan", "20:100"]) == 0
    assert any((root / "comparison").iterdir())


def _gaussian_inputs(prepared_inputs: Callable[..., Path]) -> Path:
    """1,024 unit vectors (D = 64); queries are perturbed copies of documents 0 and 1."""
    rng = np.random.default_rng(23)
    x = unit_rows(rng.standard_normal((1024, 64)))
    q = unit_rows(x[:2] + 0.05 * rng.standard_normal((2, 64)))
    return prepared_inputs(x, q, {"q0": {"d0": 1}, "q1": {"d1": 1}}, [f"d{i}" for i in range(len(x))], ["q0", "q1"])


def test_tiptoe_loopback(prepared_inputs: Callable[..., Path], loopback: Callable[[int], dict], tmp_path: Path) -> None:
    require("tiptoe")
    loopback(THREADS)
    _run_cli("tiptoe", _gaussian_inputs(prepared_inputs), tmp_path / "bench", 1024, 64, [0, 1],
             "--tiptoe-clusters", "8", "--tiptoe-hint-mb", "1")


def test_pacmann_loopback(prepared_inputs: Callable[..., Path], loopback: Callable[[int], dict], tmp_path: Path) -> None:
    require("pacmann")
    loopback(THREADS)
    _run_cli("pacmann", _gaussian_inputs(prepared_inputs), tmp_path / "bench", 1024, 64, [0, 1])


def test_amora_loopback(prepared_inputs: Callable[..., Path], loopback: Callable[[int], dict], tmp_path: Path) -> None:
    """300 unit vectors (D = 32) around 3 centres; queries perturb documents 200 and 201 (clustered data gives
    Amora's centroid pruning signal; the targets avoid the first HNSW inserts)."""
    require("amora")
    loopback(THREADS)
    rng = np.random.default_rng(29)
    centers = rng.standard_normal((3, 32))
    x = unit_rows(centers[np.arange(300) % 3] + 0.5 * rng.standard_normal((300, 32)))
    q = unit_rows(x[200:202] + 0.05 * rng.standard_normal((2, 32)))
    inputs = prepared_inputs(x, q, {"q0": {"d200": 1}, "q1": {"d201": 1}}, [f"d{i}" for i in range(300)], ["q0", "q1"])
    _run_cli("amora", inputs, tmp_path / "bench", 300, 32, [200, 201])
