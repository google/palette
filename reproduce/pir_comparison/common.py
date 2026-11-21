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

"""Shared types and helpers for the PIR communication models.

Notation (matches AGENTS.md): one Palette lookup issues P plain-PIR queries, one per
color table; each table has M rows of W bytes. Every model returns a `Cost`.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Cost:
    """Bytes for one Palette lookup.

    key:      key bundle, uploaded once per lookup and shared by the P queries
              (never reused across lookups, since the server keeps no client state).
    query:    upload per PIR query (one per table).
    response: download per PIR query.
    """

    key: int
    query: int
    response: int
    P: int
    feasible: bool = True  # False: outside the protocol's validated parameters
    notes: str = field(default="", compare=False)

    @property
    def total(self) -> int:
        return self.key + self.P * (self.query + self.response)


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def clog2(x: int) -> int:
    """ceil(log2(x)) for x >= 1."""
    return 0 if x <= 1 else (x - 1).bit_length()


def poly_bytes(degree: int, bits: int) -> int:
    """Bit-packed size of one polynomial with `degree` coefficients of `bits` bits."""
    return math.ceil(degree * bits / 8)


def read_csv(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
