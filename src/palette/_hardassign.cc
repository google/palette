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

// Exact native replay of hard_assign's per-round capacity-repair move loop (palette.clustering.hard_assign).
//
// Visits candidate documents in the given loss order and moves each one whose source cell still overflows into
// its first candidate cell with room, stopping once `needed` documents moved. Integer-only, sequential, and in
// the same order as the reference Python loop, so labels/counts are bit-identical to it.
#include <cstdint>

extern "C" int palette_capacity_moves(int64_t n_rec, int64_t width, const int64_t* order, const int64_t* docs,
                                      const int64_t* cands, int32_t* labels, int64_t* counts, int64_t n_cells,
                                      int64_t capacity, int64_t needed, int64_t* moved_out) {
  if (n_rec < 0 || width < 1 || n_cells < 1 || capacity < 1 || needed < 0 || !moved_out) return -3;
  int64_t moved = 0;
  for (int64_t i = 0; i < n_rec && moved < needed; ++i) {
    const int64_t rec = order[i];
    if (rec < 0 || rec >= n_rec) return -3;
    const int64_t doc = docs[rec];
    const int64_t src = labels[doc];
    if (src < 0 || src >= n_cells) return -3;
    if (counts[src] <= capacity) continue;
    const int64_t* row = cands + rec * width;
    int64_t target = -1;
    for (int64_t j = 0; j < width; ++j) {
      const int64_t cid = row[j];
      if (cid < 0 || cid >= n_cells) return -3;
      if (counts[cid] < capacity) {
        target = cid;
        break;
      }
    }
    if (target >= 0) {
      labels[doc] = static_cast<int32_t>(target);
      counts[src] -= 1;
      counts[target] += 1;
      moved += 1;
    }
  }
  *moved_out = moved;
  return 0;
}
