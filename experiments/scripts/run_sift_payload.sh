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
# SIFT (TEXMEX, k=100 exact-L2 qrels): End-to-End 1-Hop Payload & PIR Frontier
# ==============================================================================
# Evaluates 1-hop Palette routed retrieval accuracy (R@10, R@100, RR@100,
# candidate reach) vs retrieved PIR ciphertexts and communication bytes across
# the canonical SIFT (Γ, B) scaling grids:
#   - sift1m_k100   (N = 10^6):  Γ in {0.25, 0.5, 1, 2, 4, 8, 16, 32} MiB x B in {64, 128}
#   - sift10m_k100  (N = 10^7):  Γ in {1, 2, 4, 8, 16, 32, 64} MiB        x B in {64, 128}
#   - sift100m_k100 (N = 10^8):  Γ in {16, 32, 64, 128} MiB               x B in {64, 128}
#                                (with --train-size 10000000 --kmeans-train-size 10000000)
#   - Candidate factors α per (Γ, B) cell: alpha_grid ({0.25, ..., 64} where feasible at ρ = 2.0),
#     Pareto frontier on R@10.
#
# Usage (needs one CUDA GPU; FAISS GPU kernels are required):
#   experiments/scripts/run_sift_payload.sh <sift1m_k100|sift10m_k100|sift100m_k100>
#   DATASET=sift1m_k100 experiments/scripts/run_sift_payload.sh
#
# Environment overrides: DATASET, PYTHON, DATA_ROOT, INPUTS_DIR, CACHE_DIR,
#                        OUTPUT_ROOT, OUTPUT_DIR.
# ==============================================================================

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
init_palette_env

DATASET="${1:-${DATASET:-}}"
if [[ $# -gt 1 || -z "${DATASET}" ]]; then
  echo "usage: run_sift_payload.sh <sift1m_k100|sift10m_k100|sift100m_k100> (or set DATASET=...)" >&2
  exit 1
fi
KMEANS_ARGS=()
case "${DATASET}" in
  sift1m_k100) BUDGETS_MIB=(0.25 0.5 1 2 4 8 16 32) TRAIN_SIZE=1000000 ;;
  sift10m_k100) BUDGETS_MIB=(1 2 4 8 16 32 64) TRAIN_SIZE=10000000 ;;
  sift100m_k100) BUDGETS_MIB=(16 32 64 128) TRAIN_SIZE=10000000 KMEANS_ARGS=(--kmeans-train-size 10000000) ;;
  *)
    echo "unknown dataset '${DATASET}' (expected sift1m_k100, sift10m_k100, or sift100m_k100)" >&2
    exit 1
    ;;
esac
BYTES_PER_DOC=(64 128)
resolve_corpus_dirs "${DATASET}" payload

mkdir -p "${OUTPUT_DIR}" "${CACHE_DIR}"
print_banner "dataset=${DATASET}" "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" \
  "inputs=${INPUTS_DIR}" "cache=${CACHE_DIR}" "output=${OUTPUT_DIR}" \
  "budgets_mib=${BUDGETS_MIB[*]} bytes_per_doc=${BYTES_PER_DOC[*]} train_size=${TRAIN_SIZE} kmeans_args=${KMEANS_ARGS[*]:-none}"
require_gpu experiments.payload

"${PYTHON}" -m experiments.payload \
  --inputs "${INPUTS_DIR}" --output "${OUTPUT_DIR}" --cache-dir "${CACHE_DIR}" \
  --metric l2 --opq-dim 128 --dtype int8 \
  --budgets-mib "${BUDGETS_MIB[@]}" \
  --bytes-per-doc "${BYTES_PER_DOC[@]}" \
  --rho 2.0 --headline-metric R@10 --top-k 100 \
  --train-size "${TRAIN_SIZE}" "${KMEANS_ARGS[@]}" \
  --batch-size 65536 --query-batch-size 256 --seed 0
