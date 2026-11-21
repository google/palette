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

"""Canonical per-query benchmark Record and system applicability validation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

NULLABLE_METRIC_FIELDS: frozenset[str] = frozenset({
    "network_ms",
    "one_time_up_bytes",
    "one_time_down_bytes",
    "one_time_client_s",
    "one_time_server_s",
    "offline_per_query_ms",
    "offline_per_query_up_bytes",
    "offline_per_query_down_bytes",
    "refreshed_window_queries",
    "refreshed_down_bytes",
    "refreshed_client_s",
    "client_state_bytes",
    "server_storage_bytes",
})


@dataclass(frozen=True)
class Record:
    """Canonical per-query timing, communication, and retrieval record across all PIR systems."""

    system: str
    query_index: int
    setup_ms: float
    client_query_ms: float
    server_ms: float
    network_ms: float | None
    client_post_ms: float
    up_bytes: int
    down_bytes: int
    online_rounds: int = 1
    offline_rounds: int = 0
    is_warmup: bool = False
    online_e2e_ms: float | None = None
    one_time_up_bytes: int | None = None
    one_time_down_bytes: int | None = None
    one_time_client_s: float | None = None
    one_time_server_s: float | None = None
    offline_per_query_ms: float | None = None
    offline_per_query_up_bytes: int | None = None
    offline_per_query_down_bytes: int | None = None
    refreshed_window_queries: float | None = None
    refreshed_down_bytes: int | None = None
    refreshed_client_s: float | None = None
    client_state_bytes: int | None = None
    server_storage_bytes: int | None = None
    route: tuple[int, ...] = ()
    routed_rows: tuple[int, ...] = ()
    top_ids: tuple[int, ...] = ()
    top_scores: tuple[float, ...] = ()

    @property
    def total_online_ms(self) -> float:
        """Return total online latency in milliseconds; invariant: uses online_e2e_ms when set, else sum of phases."""
        if self.online_e2e_ms is not None:
            return float(self.online_e2e_ms)
        return float(
            self.client_query_ms
            + self.server_ms
            + (0.0 if self.network_ms is None else self.network_ms)
            + self.client_post_ms
        )

    @property
    def total_online_bytes(self) -> int:
        """Return total online communication bytes; invariant: up_bytes + down_bytes."""
        return int(self.up_bytes) + int(self.down_bytes)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Record to a JSON-compatible dictionary; invariant: round-trips with Record.from_dict."""
        out = asdict(self)
        for key in ("route", "routed_rows", "top_ids", "top_scores"):
            out[key] = list(out[key])
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Record:
        """Construct a Record from a dictionary; invariant: tuple fields are coerced from sequences."""
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        for key in ("route", "routed_rows", "top_ids"):
            if key in kwargs and kwargs[key] is not None:
                kwargs[key] = tuple(int(x) for x in kwargs[key])
        if "top_scores" in kwargs and kwargs["top_scores"] is not None:
            kwargs["top_scores"] = tuple(float(x) for x in kwargs["top_scores"])
        return cls(**kwargs)


def validate_records(records: Sequence[Record], not_applicable: AbstractSet[str]) -> None:
    """Validate records against a system's not_applicable set; invariant: fields in not_applicable are None and others are populated."""
    if not records:
        raise ValueError("records must not be empty")
    unknown = set(not_applicable) - NULLABLE_METRIC_FIELDS
    if unknown:
        raise ValueError(f"unknown not_applicable fields: {sorted(unknown)}")
    for rec in records:
        for name in ("setup_ms", "client_query_ms", "server_ms", "client_post_ms", "up_bytes", "down_bytes"):
            val = getattr(rec, name)
            if val is None or float(val) < 0.0:
                raise ValueError(f"query {rec.query_index}: required field {name}={val!r} must be >= 0")
        for name in NULLABLE_METRIC_FIELDS:
            val = getattr(rec, name)
            if name in not_applicable:
                if val is not None:
                    raise ValueError(
                        f"query {rec.query_index}: field {name!r} is declared not_applicable for {rec.system} "
                        f"but has value {val!r}"
                    )
            else:
                if val is None:
                    raise ValueError(
                        f"query {rec.query_index}: applicable field {name!r} for {rec.system} is None"
                    )
                if float(val) < 0.0:
                    raise ValueError(f"query {rec.query_index}: field {name}={val!r} must be >= 0")


def write_records_jsonl(path: Path, records: Sequence[Record]) -> None:
    """Write a sequence of Records to a JSONL file; invariant: one JSON object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")


def read_records_jsonl(path: Path) -> list[Record]:
    """Read a JSONL file of Records; invariant: preserves line order and restores typed Record instances."""
    out: list[Record] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                out.append(Record.from_dict(json.loads(text)))
    return out
