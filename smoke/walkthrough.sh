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

# Run the small SciFact example, Palette/Tiptoe/Pacmann TCP runs, and paper-data check.
# Requires those native binaries. Text inputs download on first use.
# WALKTHROUGH_DIR and THREADS override the temporary output directory and server threads.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

OUT=${WALKTHROUGH_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/palette-walkthrough.XXXXXX")}
THREADS=${THREADS:-2}
mkdir -p "$OUT/logs"
OUT=$(cd "$OUT" && pwd)
echo "walkthrough outputs: $OUT"

step() { # step NAME cmd...
  local name=$1 t0=$SECONDS rc=0
  shift
  "$@" >"$OUT/logs/$name.log" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "[FAIL $name rc=$rc $((SECONDS - t0))s] last lines of $OUT/logs/$name.log:"
    tail -n 30 "$OUT/logs/$name.log"
    exit "$rc"
  fi
  echo "[ok   $name $((SECONDS - t0))s]"
}
py() { uv run --no-sync python "$@"; }
palette() { uv run --no-sync palette "$@"; }

if [ "$THREADS" -lt 2 ] && ! command -v numactl >/dev/null; then
  echo "THREADS=1 runs servers under numactl, which is not installed; use THREADS=2 or more." >&2
  exit 2
fi

# Setup check (informational; it never blocks the walkthrough).
uv run --no-sync python smoke/check_setup.py >"$OUT/logs/check_setup.log" 2>&1 || true
sed -n '/== Capabilities/,$p' "$OUT/logs/check_setup.log"

# bench.run pins CPUs from bench/hosts.json; on a machine without those CPUs, describe this machine's CPUs instead.
py - "$OUT/hosts.json" <<'EOF'
import json, sys
from smoke import _env
p = _env.probe_loopback_cpus()
if not p.ok:
    open(sys.argv[1], "w").write(json.dumps(_env.local_hosts_config(), indent=2))
    print(f"bench/hosts.json does not fit this machine ({p.detail}); using {sys.argv[1]} via BENCH_HOSTS_JSON")
EOF
[ -f "$OUT/hosts.json" ] && export BENCH_HOSTS_JSON="$OUT/hosts.json"

# --- 1-hop Palette, plaintext (README Quickstart) ---
step index palette index --dataset_name scifact --subset_size 1000 --num_queries 100 \
  --output_dir "$OUT/index" --n_clusters 32 --max_cluster_size 64 --n_probe 4 \
  --coloring localsearch --m_subvectors 48 --n_bits 8 --dtype fp16
step embed palette embed --index_dir "$OUT/index" --output_dir "$OUT/query" --query_text "What is DNA?"
step search palette search --index_dir "$OUT/index" --query_text "What is DNA?" --top_k 10
step evaluate palette evaluate --index_dir "$OUT/index" --output_dir "$OUT/evaluation" --top_k 100

# --- Palette^2, plaintext ---
step prepare palette prepare --dataset_name scifact --subset_size 1000 --num_queries 100 --output_dir "$OUT/inputs"
step build2 palette build2 --inputs_dir "$OUT/inputs" --output_dir "$OUT/index2" \
  --k1 32 --h1 64 --k2 125 --h2 16 --b2 96 --p1 4 --p2 8 --opq_dim 384
step eval2 palette eval2 --index_dir "$OUT/index2" --output_dir "$OUT/evaluation2"

# --- Native loopback TCP benchmark: four systems, $THREADS server threads ---
B="$OUT/bench"
step plan py -m bench.run plan --system pal-inspire --system tiptoe --system pacmann \
  --documents 1000 --dimension 768 --bytes-per-doc 96 --alpha 1 --threads "$THREADS" --out "$B/plan.json"
step run py -m bench.run run --plan "$B/plan.json" --inputs "$OUT/inputs" --out "$B"
RUNS=()
for sys in pal-inspire tiptoe pacmann; do
  dir=$(ls -d "$B"/[0-9][0-9][0-9]_"${sys}"_t"$THREADS")
  RUNS+=("$dir")
  step "verify_$sys" py -m bench.run verify --run-dir "$dir"
done
py - "$OUT/logs/verify_pal-inspire.log" <<'EOF'
import json, sys
v = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])
deltas = {k: v[k] for k in ("wire_delta_bytes", "storage_delta_bytes", "client_state_delta_bytes")}
print(f"pal-inspire verify: {v['verified_queries']} queries verified bit-exactly, deltas {deltas}")
if v["verified_queries"] != 100 or any(deltas.values()):
    sys.exit("pal-inspire verification failed")
EOF
step aggregate py -m bench.aggregate "${RUNS[@]}" --out "$B/comparison" --wan 20:100 --wan 50:1000
ls "$B/comparison"

# --- Tiptoe plaintext accuracy on the same cached fit ---
step accuracy_prepare py -m experiments.artifact_accuracy prepare --inputs "$OUT/inputs" --method tiptoe --clusters 32
ROOT=$(tail -n 1 "$OUT/logs/accuracy_prepare.log")
step accuracy_search py -m experiments.artifact_accuracy search --root "$ROOT" --method tiptoe

# Fetch the pinned analysis snapshot and check its generated outputs.
step fetch python3 reproduce/fetch_artifacts.py --output-dir artifacts
step paper_check python3 reproduce/check.py

echo "walkthrough finished in ${SECONDS}s; outputs and logs under $OUT"
