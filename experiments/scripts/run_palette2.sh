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
# Palette^2 (pal2-inspire): cached payload sweep, live loopback TCP timing, Pareto comparison
# ==============================================================================
# One driver per corpus (msmarco_tasb, sift1m_k100, sift10m_k100, sift100m_k100):
#   sweep   : experiments.palette2 sweep over the corpus preset grid (B_c = 32, B_1 = 16, rho = 2, primary_only;
#             budget Γ x B_2 x (α_1, α_2) with P_h = round(α_h K_h / sqrt(ρN)), α_1 in {0.25, ..., 64} and
#             α_2 / α_1 in {1, 1/2, 1/4, 1/8, 1/16, 1/32} where feasible; Hop 2 uses the preset H_2 rule (32 msmarco/sift1m, 64 sift10m, 128
#             sift100m) unless `--kappa κ ...` sets K_2 = round(κ K_1)), reusing StageCache layouts / K-means fits
#             where (K, H, P) keys match; writes ${OUTPUT_DIR:-artifacts/<ds>/palette2/offline}/palette2_payload.{csv,json}
#   timing  : live 2-server loopback TCP runs (T in {1, 32}, host idle checked before every run) of the points
#             given as `--point BUDGET_MIB,B2,ALPHA1,ALPHA2[,KAPPA]` (repeatable), verified bit-exactly with a 0 B wire /
#             storage delta; output under <DATA_ROOT>/<ds>/palette2/tcp
#   export  : copy complete runs to artifacts/<ds>/palette2/tcp_bench and aggregate them with bench.aggregate
#             into artifacts/<ds>/palette2/{comparison.csv,comparison_long.csv,summary.md}
#   compare : Pareto frontiers of the sweep CSV (same OUTPUT_DIR override) vs the snapshot 1-hop pal-inspire runs and
#             Tiptoe / Pacmann / Amora under artifacts/<ds>/ (read only) -> artifacts/<ds>/palette2/compare/{points,frontiers}.csv
#
# The snapshot 1-hop artifacts/<ds>/comparison.csv baselines are never written.
#
# Usage:
#   experiments/scripts/run_palette2.sh <dataset> <sweep|timing|export|compare> [extra experiments.palette2 args]
#   DATASET=<dataset> STAGE=<sweep|timing|export|compare> experiments/scripts/run_palette2.sh [extra args]
# Environment overrides: DATASET, STAGE, PYTHON, DATA_ROOT, INPUTS_DIR, CACHE_DIR, OUTPUT_DIR (sweep output dir).
# ==============================================================================

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
init_palette_env

USAGE="usage: run_palette2.sh <msmarco_tasb|sift1m_k100|sift10m_k100|sift100m_k100> <sweep|timing|export|compare> [args] (or set DATASET=... STAGE=...)"
if [[ $# -ge 2 && "${1}" != -* ]]; then
  DATASET="${1}"
  STAGE="${2}"
  shift 2
elif [[ $# -eq 1 && "${1}" != -* ]]; then
  echo "${USAGE}" >&2
  exit 1
else
  DATASET="${DATASET:-}"
  STAGE="${STAGE:-}"
  if [[ -z "${DATASET}" || -z "${STAGE}" ]]; then
    echo "${USAGE}" >&2
    exit 1
  fi
fi

# An explicit DATA_ROOT; inputs and caches otherwise default to ${REPO_ROOT}/data.
EFFECTIVE_ROOT="${DATA_ROOT:-}"

FALLBACK_CACHES=()
case "${DATASET}" in
  msmarco_tasb)
    ROOT="${EFFECTIVE_ROOT:-${REPO_ROOT}/data}"
    BASE="${ROOT}/msmarco_tasb"
    if [[ -n "${INPUTS_DIR:-}" ]]; then
      RESOLVED_INPUTS="${INPUTS_DIR}"
    elif [[ ! -d "${ROOT}/msmarco_document_tasb/inputs" && -d "${ROOT}/msmarco_tasb/inputs" ]]; then
      RESOLVED_INPUTS="${ROOT}/msmarco_tasb/inputs"
    else
      RESOLVED_INPUTS="${ROOT}/msmarco_document_tasb/inputs"
    fi
    FALLBACK_CACHES=("${ROOT}/phase1_msmarco_tasb/cache")
    ;;
  sift1m_k100 | sift10m_k100 | sift100m_k100)
    ROOT="${EFFECTIVE_ROOT:-${REPO_ROOT}/data}"
    BASE="${ROOT}/${DATASET}"
    RESOLVED_INPUTS="${INPUTS_DIR:-${BASE}/inputs}"
    if [[ "${DATASET}" == "sift1m_k100" ]]; then
      FALLBACK_CACHES=("${ROOT}/sift1m/cache")
    fi
    ;;
  *)
    echo "unknown dataset ${DATASET}" >&2
    exit 1
    ;;
esac

PRIMARY_CACHE="${CACHE_DIR:-${BASE}/cache}"
ART="${REPO_ROOT}/artifacts/${DATASET}/palette2"
SWEEP_DIR="${OUTPUT_DIR:-${ART}/offline}"
OUT="${BASE}/palette2/tcp"

has_flag() {
  local needle="$1"
  shift
  local arg
  for arg in "$@"; do
    if [[ "${arg}" == "${needle}" || "${arg}" == "${needle}="* ]]; then
      return 0
    fi
  done
  return 1
}

PATH_ARGS=()
if ! has_flag "--inputs" "$@"; then
  if [[ -n "${INPUTS_DIR:-}" || -d "${RESOLVED_INPUTS}" ]]; then
    PATH_ARGS+=(--inputs "${RESOLVED_INPUTS}")
  fi
fi
if ! has_flag "--cache-dir" "$@"; then
  CACHE_ARGS=()
  for fb in "${FALLBACK_CACHES[@]}"; do
    if [[ -d "${fb}" && "${fb}" != "${PRIMARY_CACHE}" ]]; then
      CACHE_ARGS+=(--cache-dir "${fb}")
    fi
  done
  if [[ -n "${CACHE_DIR:-}" || -d "${PRIMARY_CACHE}" || -d "${BASE}" || ( -n "${EFFECTIVE_ROOT}" && -d "${EFFECTIVE_ROOT}" ) || ${#CACHE_ARGS[@]} -gt 0 ]]; then
    PATH_ARGS+=(--cache-dir "${PRIMARY_CACHE}" "${CACHE_ARGS[@]}")
  fi
fi

run() { "${PYTHON}" -P -u -m experiments.palette2 "$@"; }

echo "[${TAG}] dataset=${DATASET} stage=${STAGE} python=${PYTHON} inputs=${RESOLVED_INPUTS} cache=${PRIMARY_CACHE} out=${OUT} artifacts=${ART} sweep_dir=${SWEEP_DIR}"
case "${STAGE}" in
  sweep) run sweep --dataset "${DATASET}" --output "${SWEEP_DIR}" "${PATH_ARGS[@]}" "$@" ;;
  timing) run timing --dataset "${DATASET}" --out "${OUT}" "${PATH_ARGS[@]}" "$@" ;;
  export)
    rm -rf "${ART}/tcp_bench"
    run export --out "${OUT}" --dest "${ART}/tcp_bench"
    mapfile -t RUN_DIRS < <(find "${ART}/tcp_bench" -mindepth 3 -maxdepth 3 -type d -name 'pal2-inspire_t*' | sort)
    "${PYTHON}" -P -m bench.aggregate "${RUN_DIRS[@]}" --out "${ART}"
    ;;
  compare)
    run compare --dataset "${DATASET}" --artifacts "${REPO_ROOT}/artifacts/${DATASET}" --timing-out "${OUT}" \
      --sweep-csv "${SWEEP_DIR}/palette2_payload.csv" --output "${ART}/compare" "$@"
    ;;
  *)
    echo "unknown stage ${STAGE} (expected sweep, timing, export, or compare)" >&2
    exit 1
    ;;
esac
echo "[${TAG}] Done."
