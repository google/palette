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
# End-to-End Timing: Baselines (pacmann_t1, tiptoe_t1) + Comparison Tables
# ==============================================================================
# 1. Runs the upstream Pacmann and Tiptoe harnesses (single-threaded online; add
#    e.g. amora_t1 via --baselines) over loopback TCP on the same 3 warmup + 25
#    timed MS MARCO Document (TAS-B) dev queries as the Palette runs, from their
#    cached fits (fitting on a miss).
#    Complete runs (28 valid records + manifest.json) are skipped; partial run
#    directories are deleted and re-run.
# 2. Aggregates every complete Palette run (palette_tcp/<geom>/<scheme>_t<T>)
#    and baseline run with `python -m bench.aggregate` into
#    ${OUTPUT_ROOT}/comparison/{comparison.csv,comparison_long.csv,summary.md}.
#
# Usage:
#   experiments/scripts/run_baseline_timing.sh [--dry-run] [--aggregate-only]
#       [--baselines pacmann_t1 tiptoe_t1 amora_t1] [--tiptoe-fit DIR] [--pacmann-fit DIR] [--amora-fit DIR]
#       [--amora-grid | --bv-values ... --bn-values ... --t-values ...]
#   --amora-grid expands every amora_t<T> into the 27 (Bv, Bn, iters) points, run
#   sequentially as baselines/tcp_bench/amora_bv<Bv>_bn<Bn>_t<iters>_t<T>.
#
# Environment overrides: PYTHON, DATA_ROOT, INPUTS_DIR, OUTPUT_ROOT, FIT_CACHE, COMPARISON_DIR.
# ==============================================================================

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
init_palette_env

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
INPUTS_DIR="${INPUTS_DIR:-${DATA_ROOT}/msmarco_document_tasb/inputs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_ROOT}/msmarco_tasb}"
FIT_CACHE="${FIT_CACHE:-${OUTPUT_ROOT}/baselines/cache}"
COMPARISON_DIR="${COMPARISON_DIR:-${OUTPUT_ROOT}/comparison}"

AGGREGATE_ONLY=0
DRY_RUN=0
BASELINE_ARGS=()
for arg in "$@"; do
  case "${arg}" in
    --aggregate-only) AGGREGATE_ONLY=1 ;;
    --dry-run) DRY_RUN=1; BASELINE_ARGS+=("${arg}") ;;
    *) BASELINE_ARGS+=("${arg}") ;;
  esac
done

print_banner "inputs=${INPUTS_DIR}" "fit_cache=${FIT_CACHE}" "output=${OUTPUT_ROOT}/baselines/tcp_bench"

if [[ "${AGGREGATE_ONLY}" -eq 0 ]]; then
  "${PYTHON}" -u -m experiments.timing baselines \
    --inputs "${INPUTS_DIR}" --out "${OUTPUT_ROOT}" --fit-cache "${FIT_CACHE}" "${BASELINE_ARGS[@]}"
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[${TAG}] dry run: skipping aggregation"
  exit 0
fi

mapfile -t RUN_DIRS < <("${PYTHON}" -m experiments.timing list-runs --out "${OUTPUT_ROOT}")
if [[ "${#RUN_DIRS[@]}" -eq 0 ]]; then
  echo "[${TAG}] no complete runs under ${OUTPUT_ROOT}" >&2
  exit 1
fi
echo "[${TAG}] aggregating ${#RUN_DIRS[@]} complete runs into ${COMPARISON_DIR}"
"${PYTHON}" -m bench.aggregate "${RUN_DIRS[@]}" --out "${COMPARISON_DIR}"
echo "[${TAG}] wrote ${COMPARISON_DIR}/{comparison.csv,comparison_long.csv,summary.md}"
