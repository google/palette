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

# Build amora-harness from the pinned Amora checkout: export include/ src/ simplepir/ third_party/, git apply the
# patches listed in PATCHES (harness.patch), compile libmtmetis.a (MT-METIS 0.7.2 library sources; upstream's cmake
# build without cmake), then compile the Amora core (simplepir + quantized HNSW + clustering/subgroups +
# private_hnsw_v2) with main.cpp at -O3 -march=native -fopenmp -DUSE_MTMETIS -DUSE_HNSWLIB (upstream CMakeLists flags).
# Invoked by native/build.py, which verifies the checkout, exports PATCHES from PROTOCOL_SPECS and writes
# amora-harness.provenance.json.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_ROOT="$(cd "$HERE/../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-/tmp/$(id -un)-palette-native}"
WORK="${WORK_DIR:-$CACHE_DIR/amora-build}"
SRC="${AMORA_SOURCE:-$NATIVE_ROOT/vendor/amora}"
CXX_BIN="${CXX:-g++}"
CC_BIN="${CC:-gcc}"
JOBS="${JOBS:-8}"

if [[ -z "${PATCHES:-}" ]]; then
  echo "PATCHES is unset; build amora-harness via python native/build.py --protocols amora" >&2
  exit 1
fi
if [[ ! -d "$SRC/.git" ]]; then
  echo "pinned Amora checkout missing at $SRC; run python native/build.py --protocols amora" >&2
  exit 1
fi

rm -rf "$WORK"
mkdir -p "$WORK/obj" "$NATIVE_ROOT/bin"
git -C "$SRC" archive --format=tar HEAD include src simplepir third_party/hnswlib third_party/mt-metis-0.7.2 |
  tar -x -C "$WORK"
# A private repository makes git apply resolve paths against WORK, never an enclosing checkout.
git -C "$WORK" init -q
IFS=: read -r -a PATCH_FILES <<< "$PATCHES"
git -C "$WORK" apply "${PATCH_FILES[@]}"
rm -rf "$WORK/.git"
cp "$HERE/main.cpp" "$WORK/main.cpp"
cd "$WORK"

# Compile "$1" (source) to obj/<flattened>.o with the remaining arguments as the compiler command line.
compile() {
  local src="$1"
  shift
  "$@" -c "$src" -o "obj/${src//\//_}.o"
}
export -f compile

MT=third_party/mt-metis-0.7.2
# 64-bit MT-METIS types: at N = 1e8 the symmetrized level-0 HNSW graph has ~2.65e9 directed edges, and the default
# 32-bit types segfault in initial partitioning (MTMETIS_par_initpart_cut). 64-bit edges alone were not enough; all
# four type widths (edges, vertices, weights, partitions) let SIFT100M (C = 883) partition. Results are unchanged at
# smaller N (types only).
MTMETIS_DEFS=(-DMTMETIS_64BIT_EDGES -DMTMETIS_64BIT_VERTICES -DMTMETIS_64BIT_WEIGHTS -DMTMETIS_64BIT_PARTITIONS)
MT_FLAGS=(-std=c99 -O3 -march=native -fopenmp -DNDEBUG=1 -DNDEBUG2=1 -DWILDRIVER_INT_WEIGHTS=1 "${MTMETIS_DEFS[@]}"
  -DWILDRIVER_INDEX_TYPE=uint32_t -DWILDRIVER_DIMENSION_TYPE=uint32_t -DWILDRIVER_VALUE_TYPE=int32_t
  -I"$MT/include" -I"$MT/domlib" -I"$MT/wildriver/include" -I"$MT/metis/include" -I"$MT/metis/libmetis"
  -I"$MT/metis/GKlib" -I"$MT/src")
MT_SRCS=()
for f in "$MT"/src/*.c "$MT"/metis/libmetis/*.c "$MT"/domlib/*.c; do
  [[ "$f" == */mtmetis_bin.c ]] || MT_SRCS+=("$f")
done
for g in memory mcore timers random fs error io gk_util string; do MT_SRCS+=("$MT/metis/GKlib/$g.c"); done
printf '%s\n' "${MT_SRCS[@]}" | xargs -P "$JOBS" -I{} bash -c 'compile "$@"' _ {} "$CC_BIN" "${MT_FLAGS[@]}"
ar rcs libmtmetis.a obj/third_party_*.o

# -include cstdint: upstream clustering.h uses uint8_t without <cstdint>, which GCC >= 13 no longer pulls in.
CXX_FLAGS=(-std=c++17 -O3 -march=native -fopenmp -DUSE_MTMETIS -DUSE_HNSWLIB -include cstdint "${MTMETIS_DEFS[@]}"
  -Iinclude -Iinclude/clustering -Iinclude/subgroup -Isimplepir -Ithird_party/hnswlib -I"$MT/include")
AMORA_SRCS=(simplepir/pir_types.cpp simplepir/pir_math.cpp simplepir/random.cpp simplepir/matrix.cpp
  simplepir/simple_pir.cpp simplepir/embedding_pir.cpp simplepir/neighbor_pir.cpp
  src/graph_partitioner.cpp src/clustering/clustering.cpp src/subgroup/subgroup_manager.cpp
  src/hnsw_quantized.cpp src/io.cpp src/private_hnsw_v2.cpp main.cpp)
printf '%s\n' "${AMORA_SRCS[@]}" | xargs -P "$JOBS" -I{} bash -c 'compile "$@"' _ {} "$CXX_BIN" "${CXX_FLAGS[@]}"
AMORA_OBJS=()
for f in "${AMORA_SRCS[@]}"; do AMORA_OBJS+=("obj/${f//\//_}.o"); done
"$CXX_BIN" -fopenmp -o amora-harness "${AMORA_OBJS[@]}" libmtmetis.a -lstdc++ -lpthread -lm
printf 'CXX_VERSION=%s\nCFLAGS=%s\nCXXFLAGS=%s\n' "$("$CXX_BIN" --version | head -n1)" "${MT_FLAGS[*]}" "${CXX_FLAGS[*]}" \
  > build-info.txt

install -m 0755 amora-harness "$NATIVE_ROOT/bin/amora-harness"
