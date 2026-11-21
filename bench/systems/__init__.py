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

"""Registry of PIR vector search system adapters."""

from __future__ import annotations

from bench.systems.amora import AmoraAdapter
from bench.systems.base import (
    CommandPair,
    PalSystemAdapter,
    SystemAdapter,
    read_jsonl,
)
from bench.systems.pacmann import PacmannAdapter
from bench.systems.palette2 import CommandGroup, Pal2SystemAdapter
from bench.systems.tiptoe import TiptoeAdapter

ADAPTERS: dict[str, SystemAdapter] = {
    "pal-inspire": PalSystemAdapter(),
    "pal2-inspire": Pal2SystemAdapter(),
    "tiptoe": TiptoeAdapter(),
    "pacmann": PacmannAdapter(),
    "amora": AmoraAdapter(),
}


def get_adapter(system: str) -> SystemAdapter:
    """Return the SystemAdapter for system; invariant: raises KeyError on unknown system names."""
    if system not in ADAPTERS:
        raise KeyError(f"unknown system {system!r}; expected one of {sorted(ADAPTERS)}")
    return ADAPTERS[system]


__all__ = [
    "ADAPTERS",
    "AmoraAdapter",
    "CommandGroup",
    "CommandPair",
    "PacmannAdapter",
    "Pal2SystemAdapter",
    "PalSystemAdapter",
    "SystemAdapter",
    "TiptoeAdapter",
    "get_adapter",
    "read_jsonl",
]
