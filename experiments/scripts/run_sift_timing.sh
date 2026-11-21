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
# End-to-End Timing on SIFT (TEXMEX, k=100 exact-L2 qrels): Palette + Amora + Pacmann
# ==============================================================================
# One driver per SIFT corpus that runs every TCP timing run on the local host and
# compiles the snapshot tables under artifacts/<ds>/, with no manual steps:
#   palette   : pal-inspire at T in {1, 32} over the agreed accuracy grid
#               (int8 OPQ-128, L2), reusing the experiments.payload StageCache
#               (layouts / PQ) so the timed indexes are the evaluated ones
#   baselines : Amora at 32 server threads (k = 10, ef = 50, Bv = Bn = 2, every
#               accuracy T) and Pacmann at 1 server thread (every accuracy H)
#   compile   : export complete runs to artifacts/<ds>/tcp_bench, aggregate them with
#               bench.aggregate into artifacts/<ds>/{comparison.csv,comparison_long.csv,
#               summary.md}, and copy each baseline fit's accuracy report (rebuilt with
#               `experiments.artifact_accuracy report`) to artifacts/<ds>/offline/baselines/
#
# Runs are idempotent (complete run dirs are skipped, partial ones re-run), so the
# script can be re-launched after an interruption.
#
# Usage:
#   experiments/scripts/run_sift_timing.sh <sift1m_k100|sift10m_k100|sift100m_k100|all>
#       [palette|baselines|compile|all] [extra experiments.timing args]
# Extra args go to the selected subcommand (e.g. `palette --geoms g001`); with stage
# `all` only flags shared by both subcommands are accepted (--dry-run, --profile).
#
# Expected layout under DATA_ROOT (default ${REPO_ROOT}/data):
#   <ds>/inputs/           `palette prepare` folder
#   <ds>/cache/            StageCache of the experiments.payload accuracy sweep
#   <ds>/fits/<fit>/       Amora / Pacmann fits (see AMORA_FIT / PACMANN_FIT below)
#   <ds>/tcp/              timing output root (created)
# Environment overrides: PYTHON, DATA_ROOT.
# ==============================================================================

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
init_palette_env
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"

# Shared by every SIFT corpus (the experiments.payload sweep flags).
DIMENSION=128
OPQ_DIM=128
METRIC=l2
BYTES=(64 128)

DATASET="${1:?usage: run_sift_timing.sh <sift1m_k100|sift10m_k100|sift100m_k100|all> [stage] [args]}"
shift
STAGE="all"
if [[ $# -gt 0 && "$1" != --* ]]; then
  STAGE="$1"
  shift
fi
EXTRA=("$@")
DRY_RUN=0
for ((i = 0; i < ${#EXTRA[@]}; i++)); do
  case "${EXTRA[i]}" in
    --dry-run) DRY_RUN=1 ;;
    --profile) ((i++)) || true ;;
    *) [[ "${STAGE}" == all ]] && { echo "stage 'all' accepts only --dry-run / --profile, got ${EXTRA[i]}" >&2; exit 1; } ;;
  esac
done

# Per-corpus grid, training size, fits, and baseline sweeps (the accuracy ledger's settings).
configure() {
  case "$1" in
    sift1m_k100)
      DOCUMENTS=1000000; TRAIN_SIZE=1000000; KMEANS_ARGS=()
      BUDGETS=(0.25 0.5 1 2 4 8 16 32)
      AMORA_FIT=amora-c319f70bffe1328f; AMORA_T=(2 3 5 7 11)
      PACMANN_FIT=pacmann-c6e8eb8df890de25; PACMANN_H=(16 20)
      ;;
    sift10m_k100)
      DOCUMENTS=10000000; TRAIN_SIZE=10000000; KMEANS_ARGS=()
      BUDGETS=(1 2 4 8 16 32 64)
      AMORA_FIT=amora-a0b8df07a8d4dd31; AMORA_T=(2 3 5 7 11)
      PACMANN_FIT=pacmann-588c660d9ef473f0; PACMANN_H=(20 24)
      ;;
    sift100m_k100)
      DOCUMENTS=100000000; TRAIN_SIZE=10000000; KMEANS_ARGS=(--kmeans-train-size 10000000)  # its payload sweep's K-means sample; rerun experiments.payload with it too
      BUDGETS=(16 32 64 128)
      AMORA_FIT=amora-01e51e73adc41633; AMORA_T=(2 3 5 7 11 12 13 14 15)
      PACMANN_FIT=pacmann-0b8eba1781c8f864; PACMANN_H=(24 28 32 36 40)
      ;;
    *)
      echo "unknown dataset $1" >&2
      exit 1
      ;;
  esac
  BASE="${DATA_ROOT}/$1"
  OUT="${BASE}/tcp"
  ART="${REPO_ROOT}/artifacts/$1"
}

run_palette() {
  echo "[run_sift_timing] [$1] palette: B=${BYTES[*]} budgets=${BUDGETS[*]} MiB α=alpha_grid per cell"
  "${PYTHON}" -u -m experiments.timing palette \
    --inputs "${BASE}/inputs" --out "${OUT}" --cache-dir "${BASE}/cache" \
    --documents "${DOCUMENTS}" --dimension "${DIMENSION}" \
    --bytes-per-doc "${BYTES[@]}" --budgets-mib "${BUDGETS[@]}" \
    --opq-dim "${OPQ_DIM}" --metric "${METRIC}" --train-size "${TRAIN_SIZE}" "${KMEANS_ARGS[@]}" \
    --check-idle "${EXTRA[@]}"
}

run_baselines() {
  local pac=()
  for h in "${PACMANN_H[@]}"; do pac+=("pacmann_h${h}_t1"); done
  echo "[run_sift_timing] [$1] baselines: amora T=${AMORA_T[*]} (t32), pacmann ${pac[*]}"
  "${PYTHON}" -u -m experiments.timing baselines \
    --inputs "${BASE}/inputs" --out "${OUT}" --documents "${DOCUMENTS}" --dimension "${DIMENSION}" \
    --amora-fit "${BASE}/fits/${AMORA_FIT}" --pacmann-fit "${BASE}/fits/${PACMANN_FIT}" \
    --baselines amora_t32 "${pac[@]}" \
    --bv-values 2 --bn-values 2 --t-values "${AMORA_T[@]}" --amora-k 10 --amora-ef 50 \
    --check-idle "${EXTRA[@]}"
}

# copy_report <method> <fit root>: rebuild the fit's accuracy report and copy it to artifacts/<ds>/offline/baselines/.
copy_report() {
  local dest="${ART}/offline/baselines/$1" fit="$2"
  "${PYTHON}" -m experiments.artifact_accuracy report --root "${fit}" > /dev/null
  rm -rf "${dest}"
  mkdir -p "${dest}"
  cp -f "${fit}/report.csv" "${fit}/report.json" "${fit}/summary.md" "${fit}"/results/*_summary.json "${dest}/"
}

compile() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[run_sift_timing] [$1] dry run: skipping compile"
    return
  fi
  local fit
  for fit in "${BASE}/fits/${AMORA_FIT}" "${BASE}/fits/${PACMANN_FIT}"; do
    if ! compgen -G "${fit}/results/*_summary.json" > /dev/null; then
      echo "[run_sift_timing] [$1] no accuracy summaries under ${fit}/results" >&2
      exit 1
    fi
  done
  echo "[run_sift_timing] [$1] compile -> ${ART}"
  local tmp="${ART}/tcp_bench.tmp" runs
  rm -rf "${tmp}"
  "${PYTHON}" -m experiments.timing export --out "${OUT}" --dest "${tmp}"
  runs="$("${PYTHON}" -m experiments.timing list-runs --out "${tmp}")"
  if [[ -z "${runs}" ]]; then
    echo "[run_sift_timing] [$1] no complete runs under ${OUT}" >&2
    rm -rf "${tmp}"
    exit 1
  fi
  rm -rf "${ART}/tcp_bench"
  mv "${tmp}" "${ART}/tcp_bench"
  mapfile -t RUN_DIRS < <("${PYTHON}" -m experiments.timing list-runs --out "${ART}/tcp_bench")
  "${PYTHON}" -m bench.aggregate "${RUN_DIRS[@]}" --out "${ART}"
  echo "[run_sift_timing] [$1] aggregated ${#RUN_DIRS[@]} runs into ${ART}/{comparison.csv,comparison_long.csv,summary.md}"
  copy_report amora "${BASE}/fits/${AMORA_FIT}"
  copy_report pacmann "${BASE}/fits/${PACMANN_FIT}"
  echo "[run_sift_timing] [$1] offline baseline reports -> ${ART}/offline/baselines/{amora,pacmann}"
}

if [[ "${DATASET}" == all ]]; then
  DATASETS=(sift1m_k100 sift10m_k100 sift100m_k100)
else
  DATASETS=("${DATASET}")
fi

echo "[run_sift_timing] repo_root=${REPO_ROOT} python=${PYTHON} data_root=${DATA_ROOT} stage=${STAGE}"
for ds in "${DATASETS[@]}"; do
  configure "${ds}"
  case "${STAGE}" in
    palette) run_palette "${ds}" ;;
    baselines) run_baselines "${ds}" ;;
    compile) compile "${ds}" ;;
    all)
      run_palette "${ds}"
      run_baselines "${ds}"
      compile "${ds}"
      ;;
    *)
      echo "unknown stage ${STAGE} (expected palette, baselines, compile, or all)" >&2
      exit 1
      ;;
  esac
done
echo "[run_sift_timing] Done."
