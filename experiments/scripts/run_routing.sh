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
# Experiment 2: Colored Routing & Centroid Compression Ablation
# ==============================================================================
# Evaluates candidate reach, gold-hit rate, unique candidates, and routing state
# bytes on MS MARCO Document (TAS-B, N = 3,213,835, Q = 5,193, D = 768,
# inner product, normalize = False) across:
#   - Probes / colors P: 1, 2, 4, 8, 16, 32
#   - Coloring modes: off, localsearch
#   - OPQ configuration: opq_dim = 384, dtype = int8
#   - Two sweeps:
#       1. Geometry sweep at α = 1, ρ = 2 (S = P H ≈ α sqrt(ρN) ≈ 2535): K = P round(sqrt(ρN) / α),
#          H = ceil(ρN / K), across P in {1, 2, 4, 8, 16, 32} (and B in {none, 48, 96, 192})
#       2. Client state budget sweep Γ in {0.25, 0.5, 1, 2, 4, 8, 16, 32} MiB across B in {48, 96, 192}
#          with the 1-hop planner: K = K_max(Γ, B), P = max(1, round(αK / sqrt(ρN))), H = ceil(ρN / K)
#          (P = 1 points with α < sqrt(ρN) / K are kept and flagged alpha_feasible = False)
#
# Usage (needs one CUDA GPU; FAISS GPU kernels are required):
#   experiments/scripts/run_routing.sh
# Environment overrides: PYTHON, DATA_ROOT, INPUTS_DIR, CACHE_DIR, OUTPUT_ROOT, OUTPUT_DIR.
# ==============================================================================

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
init_palette_env
resolve_corpus_dirs msmarco_tasb routing

mkdir -p "${OUTPUT_DIR}/geometry" "${OUTPUT_DIR}/budget" "${CACHE_DIR}"
print_banner "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" "inputs=${INPUTS_DIR}" "cache=${CACHE_DIR}" "output=${OUTPUT_DIR}"
require_gpu experiments.routing

# One process runs both sweeps over B (centroid compression subvectors; "none" = uncompressed fp32
# centroids) with P = colors = probes, writing <output>/{geometry,budget}/B_<b>/routing.*, the merged
# geometry.{json,csv} / budget.{json,csv}, reach.png and routing_diagnostics.png. The geometry sweep
# (α = 1: S = P H ≈ sqrt(ρN)) ignores the Γ (MiB) --budgets-mib grid used by the budget sweep.
"${PYTHON}" -m experiments.routing \
  --inputs "${INPUTS_DIR}" --output "${OUTPUT_DIR}" --cache-dir "${CACHE_DIR}" \
  --metric ip --opq-dim 384 --dtype int8 \
  --n-probes 1 2 4 8 16 32 --colorings off localsearch \
  --mode both --m-subvectors-list none 48 96 192 \
  --budgets-mib 0.25 0.5 1 2 4 8 16 32 \
  --alpha 1 --rho 2.0 --top-k 100 --train-size 1000000 \
  --batch-size 65536 --query-batch-size 256 --seeds 0
