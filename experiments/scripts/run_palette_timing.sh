#!/usr/bin/env bash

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

# ==============================================================================
# End-to-End Timing: Palette Loopback TCP Benchmarks (full 176-geometry grid)
# ==============================================================================
# Runs pal-inspire at T in {1, 32} over every geometry g001..g176:
#   B (bytes/doc) in {48, 96, 192} x Γ (MiB) in {0.5, 1, 2, 4, 8, 16, 32}
#   x α in each (Γ, B) cell's alpha_grid ({0.25, ..., 64} ∩ {α >= sqrt(ρN)/K, P <= min(K, 65536)})
# Each run issues 3 warmup + 25 timed MS MARCO Document (TAS-B) dev queries over
# loopback TCP with the server pinned per bench/hosts.json (32-core offline
# setup at T=1, CPU-pinned online serving) and the client on its own core.
#
# Idempotent & resumable: a (geometry, scheme, threads) run whose records.jsonl
# holds 28 valid records (+ manifest.json) is skipped; any other existing run
# directory is deleted and re-run. Each geometry's workload.bin / client.pal is
# built from the shared layout/PQ cache and removed after its runs.
#
# Usage:
#   experiments/scripts/run_palette_timing.sh [--dry-run] [--alpha-values 1 2]
#       [--b-values 48 96] [--budgets 0.5 1] [--geoms g001 g010-g020]
#       [--threads 1 32] [--keep-order]
#
# Then aggregate (with the baselines) via experiments/scripts/run_baseline_timing.sh.
# Environment overrides: PYTHON, DATA_ROOT, INPUTS_DIR, OUTPUT_ROOT, CACHE_DIR.
# ==============================================================================

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
init_palette_env

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
INPUTS_DIR="${INPUTS_DIR:-${DATA_ROOT}/msmarco_document_tasb/inputs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_ROOT}/msmarco_tasb}"
CACHE_DIR="${CACHE_DIR:-${OUTPUT_ROOT}/cache}"

print_banner "inputs=${INPUTS_DIR}" "cache=${CACHE_DIR}" "output=${OUTPUT_ROOT}/palette_tcp"

exec "${PYTHON}" -u -m experiments.timing palette \
  --inputs "${INPUTS_DIR}" \
  --out "${OUTPUT_ROOT}" \
  --cache-dir "${CACHE_DIR}" \
  "$@"
