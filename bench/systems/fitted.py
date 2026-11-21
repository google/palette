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

"""Fitted-artifact directory layout shared by the Tiptoe, Pacmann and Amora adapters.

A fitted dir uses the same layout the upstream accuracy runs wrote (and ``experiments.artifact_accuracy.fit``
writes):

- ``config.json``: ``{"inputs": DIR, "clusters": K, "tiptoe": {"divisor": D}}`` (Amora adds ``documents`` and
  ``dimension``). A relative ``inputs`` is resolved against the fitted dir.
- ``<inputs>/query_vectors.npy``: raw float32 queries.
- ``tiptoe/{documents,queries,offsets,members,centroids,components}.npy``.
- ``pacmann/{documents_go,queries_go,mean,components}.npy`` and ``pacmann_graph.npy``.
- ``amora/index.hnsw_q8``: the ``amora-harness -mode fit`` index.
- optional ``results/tiptoe_top100.npy``, used to cross-check routing.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from palette.storage import write_json


def read_config(root: Path) -> dict[str, Any]:
    """Read ``root/config.json``; invariant: returns {} when the fitted dir has no config yet."""
    path = Path(root) / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def raw_queries(root: Path) -> np.ndarray:
    """Load the fitted dir's raw float32 queries via ``config.json`` inputs."""
    root = Path(root)
    configured = Path(read_config(root).get("inputs", "."))
    inputs = configured if configured.is_absolute() else root / configured
    return np.load(inputs / "query_vectors.npy")


def query_order(n_queries: int, warmups: int, repeats: int) -> np.ndarray:
    """Return the exported query sequence: ``warmups`` leading copies of queries ``i % Q``, then every query once.

    Invariant: measured harness query ``i >= warmups`` is query ``i - warmups``, matching PALETTE's measured set.
    """
    if repeats != 1:
        raise ValueError(f"the Go harnesses run each exported query once; repeats must be 1, got {repeats}")
    if n_queries < 1 or warmups < 0:
        raise ValueError("need at least one query and warmups >= 0")
    return np.r_[np.arange(warmups) % n_queries, np.arange(n_queries)].astype(np.int64)


def harness_query_index(index: int, warmups: int, n_measured: int) -> int:
    """Map a harness query index back to the source query; invariant: inverse of ``query_order``."""
    return index - warmups if index >= warmups else index % n_measured


def prepare(
    name: str,
    inputs: dict[str, Any],
    out: Path,
    export: Callable[..., dict[str, Any]],
    *,
    fit_params: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    """Export a fitted dir into out and write ``<name>_meta.json``.

    The fitted dir is ``inputs["artifact_dir"]`` (exported as is, the bit-exact path) or else the cached faithful fit
    ``experiments.artifact_accuracy.cached_fit(inputs["inputs_dir"], name, **fit_params)``.
    Invariant: export is called as ``export(root, out, warmups=..., repeats=...)``, and its meta plus extra is returned.
    """
    if inputs.get("artifact_dir"):
        root = Path(inputs["artifact_dir"])
    elif inputs.get("inputs_dir"):
        from experiments.artifact_accuracy import cached_fit

        root = cached_fit(
            inputs["inputs_dir"], name, gpu=inputs.get("gpu", "auto"), cache_root=inputs.get("fit_cache"), **fit_params
        )
    else:
        raise ValueError(f"{name} needs a prepared inputs dir (bench.run run --inputs) or an artifact_dir")
    out = Path(out)
    warmups, repeats = int(inputs.get("warmups", 1)), int(inputs.get("repeats", 1))
    meta = {**export(root, out, warmups=warmups, repeats=repeats), "artifact_dir": str(root), **extra}
    write_json(out / f"{name}_meta.json", meta, sort_keys=True)
    return meta


def load_meta(name: str, out: Path, warmups: int, repeats: int) -> dict[str, Any]:
    """Read ``<name>_meta.json`` from out; invariant: raises ValueError unless it was exported for warmups/repeats."""
    meta = json.loads((Path(out) / f"{name}_meta.json").read_text(encoding="utf-8"))
    if (meta["warmups"], meta["repeats"]) != (warmups, repeats):
        raise ValueError(f"{name} inputs were exported for warmups={meta['warmups']}, repeats={meta['repeats']}")
    return meta
