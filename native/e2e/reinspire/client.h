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

// Native end-to-end client phases for ReInsPIRe (PALETTE): optional OPQ projection,
// LUT construction, colored routing over the K centroid codes, and ADC scoring +
// top-k of the decrypted rows, deduplicated by exact PQ code bytes (codes are global,
// so a document replicated across cells has identical codes in every cell).
// pal-inspire-client (client1.cc) calls these around its PIR round trip (pir_hop.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "padc/padc.hpp"
#include "palette_e2e/pal_common.h"

namespace palette_e2e {

// client.pal: "PALETTE\0" + <12Q header, then the client state (codebooks and
// optional projection in the job dtype, K x MSUB centroid codes, K uint16 colors),
// then the bench inputs (queries, expected routes). NBITS must be 8; a cell's PIR
// row is its rank among its color's cells by ascending cell id, and every cell
// holds H real slots.
struct ClientFile {
  uint64_t D = 0, MSUB = 0, NBITS = 0, DSUB = 0, METRIC = 0, DTYPE = 0, OPQ_DIM = 0, K = 0,
           P = 0, H = 0, Q = 0, TOPK = 0;
  std::vector<float> codebooks;          // MSUB * 256 * DSUB (fp16 / int8 dequantised to f32)
  std::vector<float> projection;         // OPQ_DIM * D (when OPQ_DIM > 0; dequantised to f32)
  std::vector<uint8_t> centroid_codes;   // K * MSUB
  std::vector<uint16_t> cell_color;      // K
  std::vector<float> queries;            // Q * D
  std::vector<uint32_t> expected_route;  // Q * P
  // Stored bytes of each client-state array (codebooks, projection,
  // centroid_codes, cell_color), i.e. the state the client keeps for the run.
  std::vector<std::pair<std::string, uint64_t>> state_bytes;
};

ClientFile LoadClient(const std::string& path);  // throws std::runtime_error

class Client {
 public:
  // Validates the client file against the workload (P, Q, C, rows, targets):
  // each color has exactly rows[color] cells and every expected route maps to
  // exactly the workload's targets.
  Client(ClientFile file, size_t p, size_t q, size_t c, const std::vector<int>& rows,
         const std::vector<size_t>& targets);
  ~Client();

  // client_lut_seconds: query -> float32 LUT (+ ADC group tables).
  void Lut(size_t query);
  // client_route_seconds: centroid ADC, per-color argmax, ordering, targets.
  void Route();
  // Throws unless the route equals expected_route[query] and the targets equal
  // the workload's (untimed check).
  void CheckRoute(size_t query, const std::vector<size_t>& workload_targets) const;
  // Throws unless the top-k is exactly the k best distinct-code slots by
  // (score desc, cell * H + slot asc), each the first slot of its code, with
  // scores within exact float32 ADC tolerance (untimed check).
  void CheckTopk() const;
  // PIR target row of color `color` from the runtime route.
  size_t Target(size_t color) const { return target_[color]; }
  // client_adc_seconds: decode the decrypted coefficients of each color's row
  // (row[color]: first coefficient, one little-endian uint16 payload word per
  // coefficient), score all slots, and keep the global top-k slots with distinct
  // code bytes (a code's first slot by (score desc, cell * H + slot asc) represents it).
  void Score(const std::vector<const uint64_t*>& row);
  const ClientFile& file() const { return f_; }
  double DecodeSeconds() const { return decode_seconds_; }
  double AdcSeconds() const { return adc_seconds_; }

  // JSON fragments (leading comma) for the client records.
  std::string SetupFields() const;
  std::string QueryFields(double lut_s, double route_s, double adc_s, double e2e_s) const;

 private:
  // MSUB codes (one byte each) of ADC slot `pos` = row * H + slot of rows_.
  void SlotCodes(uint64_t pos, uint8_t* out) const;
  // Fills top_ from adc_'s slot scores: the TOPK best distinct-code slots.
  void TopDistinct();

  ClientFile f_;
  size_t p_, c_;
  uint64_t row_bytes_;
  std::vector<float> half_norms_;  // L2: MSUB * 256
  std::vector<float> query_;       // MSUB * DSUB (zero padded)
  std::vector<float> lut_;         // MSUB * 256
  ColorIndex colors_;               // cells of each color and each cell's PIR row
  padc::AlignedArray<uint8_t> codes_;                // centroid codes (+pad)
  std::unique_ptr<padc::Scorer> router_;             // K x MSUB byte codes
  std::unique_ptr<padc::Scorer> adc_;                // P rows x H slots (all slot scores, no heap)
  padc::AlignedArray<uint8_t> rows_;                 // decoded rows in ascending cell order
  std::vector<uint32_t> winner_;    // per color
  std::vector<uint32_t> route_;     // P cells, (score desc, cell asc)
  std::vector<size_t> target_;      // per color
  std::vector<uint32_t> order_;     // ADC row p' -> color (ascending winner cell)
  std::vector<uint64_t> valid_;     // per ADC row: H (every slot is real)
  std::vector<Scored> ranked_;      // scratch for ordering winners
  std::vector<Scored> cand_;        // (score, ADC pos) of every real slot
  std::vector<Scored> top_;         // top-k distinct-code slots, best first
  double decode_seconds_ = 0;  // coefficient -> payload byte decode inside Score()
  double adc_seconds_ = 0;     // pure ADC scoring + top-k inside Score()
};

}  // namespace palette_e2e
