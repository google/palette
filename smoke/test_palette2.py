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

"""Palette^2 (two-hop): build, plaintext search against the reference client, and the build2 / eval2 CLI."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from smoke.conftest import P2_GEOMETRY, palette2_built, palette2_corpus, require


@pytest.fixture(autouse=True)
def _needs_palette2() -> None:
    require("palette2")


def test_search_matches_reference_client_and_recalls() -> None:
    index, x, queries = palette2_built()
    for top_k in (None, 1, 10, 100):
        refs = [index.reference_query(q, top_k=top_k) for q in queries]
        for batch_size in (1, 256):
            for res, ref in zip(index.search(queries, top_k=top_k, batch_size=batch_size), refs, strict=True):
                assert np.array_equal(res.positions, ref.top_ids)
                assert np.array_equal(res.scores, ref.top_scores)  # bit-exact float32
                assert res.n_hit == int(ref.hit_mask.sum()) and 1 <= res.n_hit <= index.config.p2
    exact = x @ queries.T
    hits = [int(np.argmax(exact[:, i])) in res.positions for i, res in enumerate(index.search(queries, top_k=10))]
    assert np.mean(hits) >= 0.8


def test_save_load_roundtrip(tmp_path: Path) -> None:
    from palette2 import Palette2Index

    index, _, queries = palette2_built()
    index.save(tmp_path / "idx")
    loaded = Palette2Index.load(tmp_path / "idx")
    assert loaded.config == index.config
    a, b = index.reference_query(queries[0]), loaded.reference_query(queries[0])
    assert np.array_equal(a.top_ids, b.top_ids) and np.array_equal(a.top_scores, b.top_scores)


def test_cli_build2_eval2(prepared_inputs: Callable[..., Path], tmp_path: Path) -> None:
    from palette.cli import main
    from palette2 import Palette2Index

    x, q = palette2_corpus(seed=2)
    docs = [f"d{i}" for i in range(len(x))]
    qrels = {f"q{i}": {docs[int(np.argmax(x @ q[i]))]: 1} for i in range(len(q))}
    inputs = prepared_inputs(x, q, qrels, docs, [f"q{i}" for i in range(len(q))])
    geometry = [f"--{k}={v}" for k, v in P2_GEOMETRY.items()]
    out = tmp_path / "p2"
    assert main(["build2", "--inputs_dir", str(inputs), "--output_dir", str(out), *geometry]) == 0
    cfg = Palette2Index.load(out).config
    assert (cfg.k1, cfg.h1, cfg.k2, cfg.h2, cfg.p1, cfg.p2) == (24, 100, 150, 16, 6, 12)

    ev = tmp_path / "ev"
    assert main(["eval2", "--index_dir", str(out), "--output_dir", str(ev), "--metrics", "R@10", "RR@10"]) == 0
    summary = json.loads((ev / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["R@10"] >= 0.8 and 0 < summary["P_hit"] <= cfg.p2
    assert summary["costs"]["client_state_bytes"] > 0
    assert len((ev / "per_query.jsonl").read_text(encoding="utf-8").splitlines()) == len(q)
