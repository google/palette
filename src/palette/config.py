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

"""Validated immutable configuration for Palette IVF-ADC indexes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

import numpy as np

Metric = Literal["ip", "l2"]
Coloring = Literal["off", "equitable", "localsearch"]
DType = Literal["fp32", "fp16", "int8"]
VALID_COLORINGS: frozenset[str] = frozenset({"off", "equitable", "localsearch"})
VALID_DTYPES: frozenset[str] = frozenset({"fp32", "fp16", "int8"})
COLOR_KNN_MULT = 4
MAX_COLOR_KNN = 2560


@dataclass(frozen=True, slots=True)
class IndexConfig:
    """Every parameter that defines a Palette index.

    Invariant: validated once on construction in ``__post_init__`` so internal
    indexing, storage, and search routines can trust all 14 configuration fields.
    """

    encoder: str = "msmarco-distilbert-base-tas-b"
    normalize: bool = False
    metric: Metric = "ip"
    n_clusters: int = 256
    max_cluster_size: int = 50_000
    n_probe: int = 1
    coloring: Coloring = "localsearch"
    num_colors: int | None = None
    m_subvectors: int = 32
    n_bits: int = 8
    train_size: int | None = 1_000_000
    opq_dim: int | None = None
    dtype: DType = "fp32"
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.encoder, str) or not self.encoder.strip():
            raise ValueError("encoder must be a non-empty string")
        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be a bool")  # noqa: TRY004
        if self.metric not in ("ip", "l2"):
            raise ValueError("metric must be 'ip' or 'l2'")
        if isinstance(self.n_clusters, bool) or not isinstance(self.n_clusters, int) or self.n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        if (
            isinstance(self.max_cluster_size, bool)
            or not isinstance(self.max_cluster_size, int)
            or self.max_cluster_size < 1
        ):
            raise ValueError("max_cluster_size must be >= 1")
        if isinstance(self.n_probe, bool) or not isinstance(self.n_probe, int) or self.n_probe < 1:
            raise ValueError("n_probe must be >= 1")
        if self.coloring not in VALID_COLORINGS:
            raise ValueError("coloring must be 'off', 'equitable', or 'localsearch'")
        if self.num_colors is not None:
            if isinstance(self.num_colors, bool) or not isinstance(self.num_colors, int) or self.num_colors < 1:
                raise ValueError("num_colors must be >= 1")
            if self.coloring == "off":
                raise ValueError("num_colors requires coloring to be enabled")
        if isinstance(self.m_subvectors, bool) or not isinstance(self.m_subvectors, int) or self.m_subvectors < 1:
            raise ValueError("m_subvectors must be >= 1")
        if isinstance(self.n_bits, bool) or not isinstance(self.n_bits, int) or not 1 <= self.n_bits <= 16:
            raise ValueError("n_bits must be in [1, 16]")
        if self.train_size is not None and (
            isinstance(self.train_size, bool) or not isinstance(self.train_size, int) or self.train_size < 1
        ):
            raise ValueError("train_size must be >= 1 or None")
        if self.opq_dim is not None and (
            isinstance(self.opq_dim, bool)
            or not isinstance(self.opq_dim, int)
            or self.opq_dim < 1
            or self.opq_dim % self.m_subvectors != 0
        ):
            raise ValueError("opq_dim must be a positive multiple of m_subvectors")
        if self.dtype not in VALID_DTYPES:
            raise ValueError("dtype must be 'fp32', 'fp16', or 'int8'")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an int")  # noqa: TRY004

    @property
    def resolved_num_colors(self) -> int | None:
        """Return effective color count when coloring is enabled, or None when off."""
        if self.coloring == "off":
            return None
        return self.num_colors if self.num_colors is not None else self.n_probe

    @property
    def numpy_dtype(self) -> np.dtype:
        """Return the in-memory float dtype corresponding to ``dtype`` (dequantized float32 for ``int8``)."""
        return np.dtype(np.float16 if self.dtype == "fp16" else np.float32)

    def to_dict(self) -> dict[str, object]:
        """Return a plain dictionary with all 14 configuration fields."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> IndexConfig:
        """Validate and construct an ``IndexConfig`` from a mapping."""
        if not isinstance(values, Mapping):
            raise ValueError("IndexConfig values must be a mapping")  # noqa: TRY004
        allowed = {f.name for f in fields(cls)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown IndexConfig fields: {sorted(unknown)}")
        return cls(**dict(values))  # type: ignore[arg-type]

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize configuration to deterministic JSON, optionally writing ``path``."""
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> IndexConfig:
        """Load and validate an ``IndexConfig`` from a JSON string or file path."""
        if isinstance(source, Path):
            raw_text = source.read_text(encoding="utf-8")
        elif isinstance(source, str) and not source.lstrip().startswith("{"):
            raw_text = Path(source).read_text(encoding="utf-8")
        else:
            raw_text = str(source)
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError("invalid IndexConfig JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("IndexConfig JSON must be an object")  # noqa: TRY004
        return cls.from_dict(payload)
