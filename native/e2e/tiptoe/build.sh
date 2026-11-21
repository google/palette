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

# Build tiptoe-harness from the pinned Tiptoe checkout: export search/ + go.mod/go.sum, git apply
# the patches listed in PATCHES (harness.patch), add the benchmark hooks and the cmd/timing driver,
# then go test and go build with a read-only go.sum. Invoked by native/build.py, which verifies the
# checkout, exports PATCHES from PROTOCOL_SPECS and writes tiptoe-harness.provenance.json.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_ROOT="$(cd "$HERE/../.." && pwd)"
GO_BIN="$(command -v "${GO:-go}")"
CACHE_DIR="${CACHE_DIR:-/tmp/$(id -un)-palette-native}"
WORK="${WORK_DIR:-$CACHE_DIR/tiptoe-build}"
SRC="${TIPTOE_SOURCE:-$NATIVE_ROOT/vendor/tiptoe}"
SEAL="${SEAL_ROOT:-}"

if [[ -z "$SEAL" ]]; then
  echo "SEAL_ROOT (build-options.json seal_root; SEAL 4.1.1) is required to build tiptoe-harness" >&2
  exit 1
fi
if [[ -z "${PATCHES:-}" ]]; then
  echo "PATCHES is unset; build tiptoe-harness via python native/build.py --protocols tiptoe" >&2
  exit 1
fi
if [[ ! -d "$SRC/.git" ]]; then
  echo "pinned Tiptoe checkout missing at $SRC; run python native/build.py --protocols tiptoe" >&2
  exit 1
fi

rm -rf "$WORK"
mkdir -p "$WORK" "$NATIVE_ROOT/bin"
git -C "$SRC" archive --format=tar HEAD search go.mod go.sum | tar -x -C "$WORK"
# A private repository makes git apply resolve paths against WORK, never an enclosing checkout.
git -C "$WORK" init -q
IFS=: read -r -a PATCH_FILES <<< "$PATCHES"
git -C "$WORK" apply "${PATCH_FILES[@]}"
rm -rf "$WORK/.git"
mkdir -p "$WORK/cmd/timing"
cp "$HERE/corpus.go.txt" "$WORK/search/corpus/benchmark.go"
cp "$HERE/protocol.go.txt" "$WORK/search/protocol/benchmark.go"
cp "$HERE"/*.go "$WORK/cmd/timing/"

CGO_LDFLAGS="-L$SEAL/lib -lseal-4.1 -lz -lzstd -lm"
IFS=: read -r -a EXTRA <<< "${EXTRA_LIB_DIRS:-}"
for dir in ${EXTRA[@]+"${EXTRA[@]}"}; do
  if [[ -n "$dir" ]]; then CGO_LDFLAGS+=" -L$dir -Wl,-rpath,$dir"; fi
done
export CGO_CXXFLAGS="-I$SEAL/include/SEAL-4.1" CGO_LDFLAGS GOFLAGS=-mod=readonly

(
  cd "$WORK"
  "$GO_BIN" test ./cmd/timing
  "$GO_BIN" build -trimpath -buildvcs=false -o "$WORK/tiptoe-harness" ./cmd/timing
  printf 'GO_VERSION=%s\nCGO_CXXFLAGS=%s\nCGO_LDFLAGS=%s\n' "$("$GO_BIN" version)" "$CGO_CXXFLAGS" "$CGO_LDFLAGS" > build-info.txt
)
install -m 0755 "$WORK/tiptoe-harness" "$NATIVE_ROOT/bin/tiptoe-harness"
