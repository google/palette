// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Parallel OpenMP row gather and 4096 B tile-padding kernels for PALETTE / Palette^2 workloads.
// Every kernel returns 0 on success and -3 on invalid arguments or out-of-range row/doc ids; row tails past the
// payload are left untouched (callers reuse one zeroed padded buffer).
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

template <typename CellIdx>
int GatherPad1HopImpl(
    int64_t n_rows,
    int64_t n_docs,
    int64_t n_cells,
    int64_t h,
    int64_t msub,
    int64_t padded_width,
    const uint8_t* codes,
    const CellIdx* cells,
    const int64_t* order,
    uint8_t* dst) {
  const int64_t width = h * msub;
  if (n_rows < 0 || n_docs <= 0 || n_cells <= 0 || h <= 0 || msub <= 0 ||
      padded_width < width) {
    return -3;
  }
  if (n_rows == 0) return 0;
  if (!codes || !cells || !order || !dst) return -3;

  const size_t hh = static_cast<size_t>(h);
  const size_t m = static_cast<size_t>(msub);
  const size_t pw = static_cast<size_t>(padded_width);
  std::atomic<int> bad{0};

#pragma omp parallel for schedule(static) if (n_rows * width >= 65536)
  for (int64_t r = 0; r < n_rows; ++r) {
    const int64_t cell = order[r];
    if (cell < 0 || cell >= n_cells) {
      bad.store(1, std::memory_order_relaxed);
      continue;
    }
    const CellIdx* slot_ids = cells + static_cast<size_t>(cell) * hh;
    uint8_t* out = dst + static_cast<size_t>(r) * pw;
    for (size_t s = 0; s < hh; ++s) {
      const int64_t doc = static_cast<int64_t>(slot_ids[s]);
      if (doc < 0 || doc >= n_docs) {
        bad.store(1, std::memory_order_relaxed);
        break;
      }
      std::memcpy(out + s * m, codes + static_cast<size_t>(doc) * m, m);
    }
  }
  return bad.load(std::memory_order_relaxed) ? -3 : 0;
}

}  // namespace

extern "C" {

// `cell_width` is the byte width of the `cells` dtype: 4 (int32) or 8 (int64).
int palette_gather_pad_1hop(
    int64_t n_rows,
    int64_t n_docs,
    int64_t n_cells,
    int64_t h,
    int64_t msub,
    int64_t padded_width,
    const uint8_t* codes,
    const void* cells,
    int32_t cell_width,
    const int64_t* order,
    uint8_t* dst) {
  if (cell_width == 4) {
    return GatherPad1HopImpl(n_rows, n_docs, n_cells, h, msub, padded_width, codes,
                             static_cast<const int32_t*>(cells), order, dst);
  }
  if (cell_width == 8) {
    return GatherPad1HopImpl(n_rows, n_docs, n_cells, h, msub, padded_width, codes,
                             static_cast<const int64_t*>(cells), order, dst);
  }
  return -3;
}

int palette_gather_pad_3slice_u8(
    int64_t n_rows,
    int64_t n_cells,
    const int64_t* order,
    const uint8_t* s0,
    int64_t w0,
    const uint8_t* s1,
    int64_t w1,
    const uint8_t* s2,
    int64_t w2,
    int64_t padded_width,
    uint8_t* dst) {
  const int64_t width = w0 + w1 + w2;
  if (n_rows < 0 || n_cells <= 0 || w0 < 0 || w1 < 0 || w2 < 0 ||
      padded_width < width) {
    return -3;
  }
  if (n_rows == 0) return 0;
  if (!order || !dst || (w0 > 0 && !s0) || (w1 > 0 && !s1) || (w2 > 0 && !s2)) {
    return -3;
  }

  const size_t b0 = static_cast<size_t>(w0);
  const size_t b1 = static_cast<size_t>(w1);
  const size_t b2 = static_cast<size_t>(w2);
  const size_t pw = static_cast<size_t>(padded_width);
  std::atomic<int> bad{0};

#pragma omp parallel for schedule(static) if (n_rows * width >= 65536)
  for (int64_t r = 0; r < n_rows; ++r) {
    const int64_t cell = order[r];
    if (cell < 0 || cell >= n_cells) {
      bad.store(1, std::memory_order_relaxed);
      continue;
    }
    const size_t c = static_cast<size_t>(cell);
    uint8_t* out = dst + static_cast<size_t>(r) * pw;
    if (b0 > 0) std::memcpy(out, s0 + c * b0, b0);
    if (b1 > 0) std::memcpy(out + b0, s1 + c * b1, b1);
    if (b2 > 0) std::memcpy(out + b0 + b1, s2 + c * b2, b2);
  }
  return bad.load(std::memory_order_relaxed) ? -3 : 0;
}

}  // extern "C"
