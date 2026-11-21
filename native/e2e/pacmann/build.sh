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

# Build pacmann-harness (default, TCP timing harness) or pacmann-accuracy (plaintext accuracy
# transport) from the pinned Pacmann checkout: export the needed upstream files, git apply the
# tracked patches listed in PATCHES, add the driver, then gofmt-check, go test and go build with a
# read-only go.sum. Invoked by native/build.py, which verifies the checkout, exports PATCHES from
# PROTOCOL_SPECS and writes <binary>.provenance.json.
set -euo pipefail

TARGET="${1:-harness}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_ROOT="$(cd "$HERE/../.." && pwd)"
GO_BIN="$(command -v "${GO:-go}")"
GOFMT_BIN="$("$GO_BIN" env GOROOT)/bin/gofmt"
CACHE_DIR="${CACHE_DIR:-/tmp/$(id -un)-palette-native}"
SRC="${PACMANN_SOURCE:-$NATIVE_ROOT/vendor/pacmann}"
NGT="${NGT_ROOT:-}"
GRAPHANN=(graphann/search.go graphann/loader.go graphann/l2_distance_amd64.s graphann/go.mod graphann/go.sum graphann/build_graph.go)

case "$TARGET" in
  harness)
    BIN=pacmann-harness MAIN=timing.go.txt TEST=timing_test.go.txt
    PATHS=("${GRAPHANN[@]}" pianopir private-search.go go.mod go.sum) ;;
  accuracy)
    BIN=pacmann-accuracy MAIN=main.go TEST=main_test.go
    PATHS=("${GRAPHANN[@]}") ;;
  *) echo "usage: $0 [harness|accuracy]" >&2; exit 2 ;;
esac
WORK="${WORK_DIR:-$CACHE_DIR/$BIN-build}"

if [[ -z "$NGT" ]]; then
  echo "NGT_ROOT (build-options.json ngt_root) is required to build $BIN" >&2
  exit 1
fi
if [[ -z "${PATCHES:-}" ]]; then
  echo "PATCHES is unset; build $BIN via python native/build.py --protocols ${BIN/-harness/}" >&2
  exit 1
fi
if [[ ! -d "$SRC/.git" ]]; then
  echo "pinned Pacmann checkout missing at $SRC; run python native/build.py --protocols pacmann" >&2
  exit 1
fi

rm -rf "$WORK"
mkdir -p "$WORK" "$NATIVE_ROOT/bin"
git -C "$SRC" archive --format=tar HEAD "${PATHS[@]}" | tar -x -C "$WORK"
# A private repository makes git apply resolve paths against WORK, never an enclosing checkout.
git -C "$WORK" init -q
IFS=: read -r -a PATCH_FILES <<< "$PATCHES"
git -C "$WORK" apply "${PATCH_FILES[@]}"
rm -rf "$WORK/.git"
cp "$HERE/$MAIN" "$WORK/main.go"
cp "$HERE/$TEST" "$WORK/main_test.go"

CGO_LDFLAGS="-L$NGT/lib -Wl,-rpath,$NGT/lib"
IFS=: read -r -a EXTRA <<< "${EXTRA_LIB_DIRS:-}"
for dir in ${EXTRA[@]+"${EXTRA[@]}"}; do
  if [[ -n "$dir" ]]; then CGO_LDFLAGS+=" -L$dir -Wl,-rpath,$dir"; fi
done
export CGO_CFLAGS="-I$NGT/include" CGO_LDFLAGS GOFLAGS=-mod=readonly

(
  cd "$WORK"
  unformatted="$("$GOFMT_BIN" -l .)"
  if [[ -n "$unformatted" ]]; then
    echo "gofmt reports unformatted files: $unformatted" >&2
    exit 1
  fi
  "$GO_BIN" test .
  "$GO_BIN" build -trimpath -buildvcs=false -o "$WORK/$BIN" .
  printf 'GO_VERSION=%s\nCGO_CFLAGS=%s\nCGO_LDFLAGS=%s\n' "$("$GO_BIN" version)" "$CGO_CFLAGS" "$CGO_LDFLAGS" > build-info.txt
)
install -m 0755 "$WORK/$BIN" "$NATIVE_ROOT/bin/$BIN"
