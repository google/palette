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

# Build pal-inspire-server, pal-inspire-client and pal2-inspire-client against pinned vendor/reinspire and adc/cpp.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_ROOT="$(cd "$HERE/../.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"

BAZELISK_BIN="${BAZELISK:-bazelisk}"
CXX_COMPILER="${CXX:-gcc}"
CACHE_DIR="${CACHE_DIR:-/tmp/standalone-threads-native}"
WORKSPACE="$CACHE_DIR/reinspire-e2e"
BAZEL_ROOT="${BAZEL_OUTPUT_ROOT:-$CACHE_DIR/bazel}"
JOBS="${JOBS:-8}"

python3 "$HERE/overlay.py" "$NATIVE_ROOT/vendor/reinspire" "$WORKSPACE" --adc-cpp "$NATIVE_ROOT/adc/cpp"

# padc unit tests via its Makefile (incremental in adc/cpp/build, shared with `make test` and pytest).
make -s -C "$NATIVE_ROOT/adc/cpp" "CXX=$CXX_COMPILER" "-j$JOBS" test

(
  cd "$WORKSPACE"
  USE_BAZEL_VERSION=9.0.0 CC="$CXX_COMPILER" CXX="$CXX_COMPILER" \
    "$BAZELISK_BIN" "--output_user_root=$BAZEL_ROOT" build \
    -c opt \
    --copt=-march=znver2 \
    "--jobs=$JOBS" \
    //palette_e2e:reinspire_server \
    //palette_e2e:reinspire_client \
    //palette_e2e:reinspire_client2
)

mkdir -p "$NATIVE_ROOT/bin"
install -m 0755 "$WORKSPACE/bazel-bin/palette_e2e/reinspire_server" "$NATIVE_ROOT/bin/pal-inspire-server"
install -m 0755 "$WORKSPACE/bazel-bin/palette_e2e/reinspire_client" "$NATIVE_ROOT/bin/pal-inspire-client"
install -m 0755 "$WORKSPACE/bazel-bin/palette_e2e/reinspire_client2" "$NATIVE_ROOT/bin/pal2-inspire-client"
