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
# Experiment 1: Exhaustive Vector Representation Ablation
# ==============================================================================
# Evaluates exhaustive top-100 retrieval accuracy (MRR@100, Recall@100, nDCG@10,
# and top-100 overlap with exact fp32 search) on MS MARCO Document (TAS-B,
# N = 3,213,835, Q = 5,193, D = 768, inner product, normalize = False) across:
#   - Representations:
#       * dense      : exact fp32 inner-product baseline (3072 B/doc)
#       * pq         : standard 8-bit Product Quantization
#       * opq        : parametric OPQ (PCA-projected to opq_dim = 384)
#       * pca_tiptoe : Tiptoe 5-bit PCA (divisor = 10.0 for unnormalized TAS-B)
#   - Payload budgets B (bytes/doc): 16, 24, 32, 48, 64, 96, 128, 192, 384
#   - Client state / codebook dtypes: fp32, fp16, int8
#
# Usage (needs one CUDA GPU; FAISS GPU kernels are required):
#   experiments/scripts/run_representation.sh
# Environment overrides: PYTHON, DATA_ROOT, INPUTS_DIR, CACHE_DIR, OUTPUT_ROOT, OUTPUT_DIR.
# ==============================================================================

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
init_palette_env
resolve_corpus_dirs msmarco_tasb representation

mkdir -p "${OUTPUT_DIR}" "${CACHE_DIR}"
print_banner "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" "inputs=${INPUTS_DIR}" "cache=${CACHE_DIR}" "output=${OUTPUT_DIR}"
require_gpu experiments.representation

# One process: fp32 (dense + pq + opq + pca_tiptoe), then fp16 and int8 (pq + opq + pca_tiptoe; dense and
# --include-dense apply to the first dtype only) -> <output>/<dtype>/representation.*, the merged
# <output>/representation.{json,csv} and representation.png. B (--budgets, bytes/doc) divide D = 768 and 384.
"${PYTHON}" -m experiments.representation \
  --inputs "${INPUTS_DIR}" --output "${OUTPUT_DIR}" --cache-dir "${CACHE_DIR}" \
  --metric ip --opq-dim 384 \
  --dtypes fp32 fp16 int8 \
  --representations dense pq opq pca_tiptoe \
  --budgets 16 24 32 48 64 96 128 192 384 \
  --no-normalize --top-k 100 --train-size 1000000 \
  --batch-size 65536 --query-batch-size 256 --seed 0 \
  --include-dense
