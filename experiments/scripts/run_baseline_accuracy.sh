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
# Upstream Baseline Accuracy: Tiptoe, Pacmann & Amora
# ==============================================================================
# Evaluates baseline accuracy (MRR@100, Recall@100, nDCG@10) for upstream systems
# on MS MARCO Document (TAS-B, N = 3,213,835, Q = 5,193, D = 768, inner product):
#   - tiptoe  : 5-bit PCA projection to D=192, K=1280 clusters, 1 cluster probe
#   - pacmann : full SVD PCA projection to D=192, degree-32 NGT graph
#   - amora   : 8-bit quantized HNSW (M=16), C=sqrt(N/D) MT-METIS clusters, swept over
#               Bv, Bn in {2,3,4} x T in {2,3,5} (27 points; (2,2,5) is also reported as `amora`)
#
# Usage:
#   experiments/scripts/run_baseline_accuracy.sh [tiptoe|pacmann|amora|all]
# ==============================================================================

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
PYTHON="${PYTHON:-${PYTHON_BIN:-}}"  # PYTHON_BIN: legacy alias for PYTHON
init_palette_env

METHOD="${1:-${METHOD:-all}}"
# Accuracy reports go to artifacts/msmarco_tasb/offline/baselines/; fitted arrays stay under ${DATA_ROOT}/msmarco_tasb.
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/artifacts/msmarco_tasb/offline/baselines}"
resolve_corpus_dirs msmarco_tasb
CACHE_ROOT="${CACHE_ROOT:-${DATA_ROOT}/msmarco_tasb/baselines/cache}"

print_banner "method=${METHOD}" "inputs=${INPUTS_DIR}" "output_root=${OUTPUT_ROOT}" "cache_root=${CACHE_ROOT}" \
  "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# run_method <tiptoe|pacmann|amora>: prepare (cached fit) -> search -> report, then copy the fit's
# report.{csv,json}, summary.md and results/<summaries> to ${OUTPUT_ROOT}/<method>.
run_method() {
  local method="$1" out_dir="${OUTPUT_ROOT}/$1" fit_root prepare=() search=() summaries="$1*_summary.json" required=0
  case "${method}" in
    tiptoe) prepare=(--clusters 1280 --dimension 192 --gpu auto) summaries="tiptoe_summary.json" ;;
    pacmann) prepare=(--dimension 192) ;;
    amora) search=(--amora-grid) required=1 ;;  # 27-point Bv x Bn x T grid; summary.md + summaries must exist
  esac
  mkdir -p "${out_dir}" "${CACHE_ROOT}"
  echo "[${TAG}] === Running ${method^} Baseline ==="
  echo "[${TAG}] [${method}] prepare ${prepare[*]}"
  fit_root="$("${PYTHON}" -m experiments.artifact_accuracy prepare \
    --method "${method}" --inputs "${INPUTS_DIR}" "${prepare[@]}" --cache-root "${CACHE_ROOT}")"
  echo "[${TAG}] [${method}] fit_root=${fit_root}"
  echo "[${TAG}] [${method}] search ${search[*]}"
  "${PYTHON}" -m experiments.artifact_accuracy search --method "${method}" --root "${fit_root}" "${search[@]}"
  echo "[${TAG}] [${method}] report"
  "${PYTHON}" -m experiments.artifact_accuracy report --root "${fit_root}"
  echo "[${TAG}] [${method}] copying outputs to ${out_dir}"
  cp -f "${fit_root}/report.csv" "${fit_root}/report.json" "${out_dir}/"
  if ((required)) || [[ -f "${fit_root}/summary.md" ]]; then
    cp -f "${fit_root}/summary.md" "${out_dir}/"
  fi
  if ((required)) || compgen -G "${fit_root}/results/${summaries}" > /dev/null; then
    # shellcheck disable=SC2086  # ${summaries} is a glob
    cp -f "${fit_root}"/results/${summaries} "${out_dir}/"
  fi
  echo "[${TAG}] [${method}] complete: ${out_dir}"
}

case "${METHOD}" in
  tiptoe | pacmann | amora) run_method "${METHOD}" ;;
  all) for method in tiptoe pacmann amora; do run_method "${method}"; done ;;
  *)
    echo "Unknown METHOD: ${METHOD} (expected: tiptoe, pacmann, amora, or all)" >&2
    exit 1
    ;;
esac

echo "[${TAG}] Done."
