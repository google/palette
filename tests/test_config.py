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

"""Unit tests for IndexConfig validation, properties, and JSON serialization."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import numpy as np
import pytest

from palette.config import IndexConfig

EXPECTED_FIELDS = (
    "encoder",
    "normalize",
    "metric",
    "n_clusters",
    "max_cluster_size",
    "n_probe",
    "coloring",
    "num_colors",
    "m_subvectors",
    "n_bits",
    "train_size",
    "opq_dim",
    "dtype",
    "seed",
)


def test_index_config_has_exact_fourteen_fields_in_order() -> None:
    actual = tuple(f.name for f in fields(IndexConfig))
    assert actual == EXPECTED_FIELDS
    assert len(actual) == 14


def test_index_config_defaults_and_immutability() -> None:
    cfg = IndexConfig()
    assert cfg.encoder == "msmarco-distilbert-base-tas-b"
    assert cfg.normalize is False
    assert cfg.metric == "ip"
    assert cfg.n_clusters == 256
    assert cfg.max_cluster_size == 50_000
    assert cfg.n_probe == 1
    assert cfg.coloring == "localsearch"
    assert cfg.num_colors is None
    assert cfg.m_subvectors == 32
    assert cfg.n_bits == 8
    assert cfg.train_size == 1_000_000
    assert cfg.opq_dim is None
    assert cfg.dtype == "fp32"
    assert cfg.seed == 0
    assert cfg.resolved_num_colors == 1
    assert cfg.numpy_dtype == np.dtype(np.float32)

    with pytest.raises(FrozenInstanceError):
        cfg.n_probe = 4  # type: ignore[misc]


def test_resolved_num_colors_and_numpy_dtype() -> None:
    cfg_off = IndexConfig(coloring="off", n_probe=6)
    assert cfg_off.resolved_num_colors is None

    for mode in ("equitable", "localsearch"):
        cfg_default_colors = IndexConfig(coloring=mode, n_probe=6)  # type: ignore[arg-type]
        assert cfg_default_colors.resolved_num_colors == 6

        cfg_explicit_colors = IndexConfig(coloring=mode, n_probe=6, num_colors=8)  # type: ignore[arg-type]
        assert cfg_explicit_colors.resolved_num_colors == 8

    cfg_fp16 = IndexConfig(dtype="fp16")
    assert cfg_fp16.numpy_dtype == np.dtype(np.float16)

    cfg_int8 = IndexConfig(dtype="int8")
    assert cfg_int8.numpy_dtype == np.dtype(np.float32)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"encoder": ""}, "encoder"),
        ({"encoder": "   "}, "encoder"),
        ({"normalize": 1}, "normalize"),  # type: ignore[dict-item]
        ({"metric": "cosine"}, "metric"),  # type: ignore[dict-item]
        ({"n_clusters": 0}, "n_clusters"),
        ({"n_clusters": -5}, "n_clusters"),
        ({"n_clusters": True}, "n_clusters"),
        ({"max_cluster_size": 0}, "max_cluster_size"),
        ({"max_cluster_size": False}, "max_cluster_size"),
        ({"n_probe": 0}, "n_probe"),
        ({"n_probe": -1}, "n_probe"),
        ({"coloring": "random"}, "coloring"),  # type: ignore[dict-item]
        ({"coloring": "weighted"}, "coloring"),  # type: ignore[dict-item]
        ({"coloring": "off", "num_colors": 4}, "num_colors requires coloring"),
        ({"coloring": "equitable", "num_colors": 0}, "num_colors"),
        ({"coloring": "equitable", "num_colors": True}, "num_colors"),
        ({"coloring": "localsearch", "num_colors": 0}, "num_colors"),
        ({"coloring": "localsearch", "num_colors": True}, "num_colors"),
        ({"m_subvectors": 0}, "m_subvectors"),
        ({"n_bits": 0}, "n_bits"),
        ({"n_bits": 17}, "n_bits"),
        ({"train_size": 0}, "train_size"),
        ({"train_size": -10}, "train_size"),
        ({"m_subvectors": 8, "opq_dim": 0}, "opq_dim"),
        ({"m_subvectors": 8, "opq_dim": 15}, "opq_dim"),
        ({"dtype": "fp64"}, "dtype"),  # type: ignore[dict-item]
        ({"dtype": "uint8"}, "dtype"),  # type: ignore[dict-item]
        ({"seed": True}, "seed"),
    ],
)
def test_post_init_rejects_invalid_fields(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        IndexConfig(**kwargs)  # type: ignore[arg-type]


def test_json_string_and_file_round_trip(tmp_path: Path) -> None:
    cfg = IndexConfig(
        encoder="all-MiniLM-L6-v2",
        normalize=True,
        metric="l2",
        n_clusters=64,
        max_cluster_size=128,
        n_probe=4,
        coloring="equitable",
        num_colors=4,
        m_subvectors=16,
        n_bits=4,
        train_size=None,
        opq_dim=64,
        dtype="fp16",
        seed=42,
    )
    text = cfg.to_json()
    assert IndexConfig.from_json(text) == cfg

    json_path = tmp_path / "config.json"
    written = cfg.to_json(json_path)
    assert written == text
    assert json_path.read_text(encoding="utf-8") == text
    assert IndexConfig.from_json(json_path) == cfg
    assert IndexConfig.from_json(str(json_path)) == cfg


def test_from_dict_and_from_json_reject_unknown_or_malformed_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown IndexConfig fields"):
        IndexConfig.from_dict({"scorer": "adc"})

    with pytest.raises(ValueError, match="mapping"):
        IndexConfig.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid IndexConfig JSON"):
        IndexConfig.from_json(bad_json)

    list_json = tmp_path / "list.json"
    list_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        IndexConfig.from_json(list_json)
