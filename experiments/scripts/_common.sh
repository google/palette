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

# shellcheck shell=bash
# ==============================================================================
# Shared setup for experiments/scripts/run_*.sh (sourced, never executed):
#   source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
#
#   init_palette_env            : TAG / REPO_ROOT, cd REPO_ROOT, PYTHONPATH, PYTHON
#   resolve_corpus_dirs C [leaf]: DATA_ROOT, INPUTS_DIR, CACHE_DIR, OUTPUT_ROOT, OUTPUT_DIR
#   print_banner [key=value...] : "[TAG] repo_root=...", "[TAG] python=...", then each argument
#   require_gpu <module>        : PALETTE_REQUIRE_FAISS_GPU=1 + torch/CUDA import probe
# ==============================================================================

# init_palette_env: REPO_ROOT is two levels above the calling script and TAG is its basename.
# PYTHON (env) wins; else ${REPO_ROOT}/.venv/bin/python when executable; else python3.
init_palette_env() {
  local caller="${BASH_SOURCE[1]}" candidate
  TAG="$(basename "${caller}" .sh)"
  REPO_ROOT="$(cd "$(dirname "${caller}")/../.." && pwd)"
  cd "${REPO_ROOT}"
  export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  if [[ -z "${PYTHON:-}" ]]; then
    for candidate in "${REPO_ROOT}/.venv/bin/python"; do
      if [[ -x "${candidate}" ]]; then
        PYTHON="${candidate}"
        break
      fi
    done
    PYTHON="${PYTHON:-python3}"
  fi
}

# resolve_corpus_dirs <msmarco_tasb|sift*_k100> [output_leaf]: DATA_ROOT (default ${REPO_ROOT}/data) holds
# the large untracked inputs and caches, one directory per corpus (msmarco_tasb reads its inputs from
# msmarco_document_tasb/inputs). Offline tables/figures go to artifacts/<corpus>/offline[/<leaf>]. Every variable
# keeps its env override.
resolve_corpus_dirs() {
  local corpus="$1" leaf="${2:-}" inputs_name="$1"
  if [[ "${corpus}" == msmarco_tasb ]]; then
    inputs_name="msmarco_document_tasb"
  fi
  DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
  INPUTS_DIR="${INPUTS_DIR:-${DATA_ROOT}/${inputs_name}/inputs}"
  CACHE_DIR="${CACHE_DIR:-${DATA_ROOT}/${corpus}/cache}"
  OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/artifacts/${corpus}/offline}"
  if [[ -n "${leaf}" ]]; then
    OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${leaf}}"
  fi
}

print_banner() {
  local line
  for line in "repo_root=${REPO_ROOT}" "python=${PYTHON}" "$@"; do
    echo "[${TAG}] ${line}"
  done
}

# require_gpu <module>: make FAISS GPU kernels mandatory and log the job's torch/CUDA device view.
require_gpu() {
  export PALETTE_REQUIRE_FAISS_GPU=1
  "${PYTHON}" -c "import palette, $1, torch; print('[${TAG}] palette=', palette.__file__, 'exp=', $1.__file__, 'cuda=', torch.cuda.is_available(), 'device_count=', torch.cuda.device_count())"
}
