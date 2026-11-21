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
# Experiment 3: End-to-End Payload & Ciphertext Frontier
# ==============================================================================
# Evaluates end-to-end routed retrieval accuracy (MRR@100, Recall@100, nDCG@10,
# candidate reach) vs retrieved PIR ciphertexts and communication bytes on
# MS MARCO Document (TAS-B, N = 3,213,835, Q = 5,193, D = 768, inner product)
# across:
#   - Client state budgets Γ (MiB): 0.5, 1, 2, 4, 8, 16, 32
#   - Bytes per document B: 48, 96, 192 (parametric OPQ opq_dim = 384, int8)
#   - Candidate factors α per (Γ, B) cell (P = max(1, floor(αK/sqrt(ρN) + 1/2))): the alpha_grid rule
#     {0.25, ..., 64} ∩ {α >= sqrt(ρN)/K, P <= min(K, 65536)}
#
# Usage (needs one CUDA GPU; FAISS GPU kernels are required):
#   experiments/scripts/run_payload.sh
# Environment overrides: PYTHON, DATA_ROOT, INPUTS_DIR, CACHE_DIR, OUTPUT_ROOT, OUTPUT_DIR.
# ==============================================================================

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
init_palette_env
resolve_corpus_dirs msmarco_tasb payload

mkdir -p "${OUTPUT_DIR}" "${CACHE_DIR}"
print_banner "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" "inputs=${INPUTS_DIR}" "cache=${CACHE_DIR}" \
  "output=${OUTPUT_DIR}"
require_gpu experiments.payload

# Γ (--budgets-mib): client state budgets; 0.25 MiB cannot hold the OPQ dictionary for any B.
# B (--bytes-per-doc): bytes per document. α: per-cell feasible alpha_grid {0.25, ..., 64}.
"${PYTHON}" -m experiments.payload \
  --inputs "${INPUTS_DIR}" --output "${OUTPUT_DIR}" --cache-dir "${CACHE_DIR}" \
  --metric ip --opq-dim 384 --dtype int8 \
  --budgets-mib 0.5 1 2 4 8 16 32 \
  --bytes-per-doc 48 96 192 \
  --rho 2.0 --top-k 100 --train-size 1000000 \
  --batch-size 65536 --query-batch-size 256 --seed 0
