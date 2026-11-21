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

// Native client phases of Palette^2 (two-hop PALETTE over ReInsPIRe): rotate the
// query once, route over the K_1 Hop-1 centroid codes, score the P_1 fetched
// Hop-1 rows, pick one Hop-2 row per Hop-2 color (oblivious bridge), score the
// P_2 fetched Hop-2 rows and return the top-k distinct documents, read from the
// uint32 doc_id tail of each Hop-2 row (exact online deduplication).
//
// Float contract (bit-exact with palette2 and bench reference_lut/adc):
// float32, no FMA (-ffp-contract=off), every sum sequential from 0.0f in index
// order. base[c] = ADC(LUT(q_rot, CB_cent), code_u[c]); slot = base[c] +
// ADC(LUT_res, code[s]) where LUT_res is built from q_rot (IP, once per query) or
// from q_rot - u_hat[c] (L2, once per fetched row; the cross term cancels).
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

// client2.pal: "PALETTE2" + <15Q header, then the client state (int8 rotation and
// codebooks, each with float32 scales / means; Hop-1 centroid codes and uint16
// colors), then the bench inputs (queries, expected Hop-1 routes). A Hop-1 cell's
// row is its rank among its color's cells by ascending cell id.
struct Client2File {
  uint64_t D = 0, D_EFF = 0, METRIC = 0, NBITS = 0, DTYPE = 0, B_C = 0, B_1 = 0, B_2 = 0,
           K_1 = 0, P_1 = 0, H_1 = 0, P_2 = 0, H_2 = 0, Q = 0, TOPK = 0;
  std::vector<float> rotation;           // D_EFF * D (dequantized)
  std::vector<float> cb_cent, cb_res1, cb_res2;  // B * 256 * (D_EFF / B) (dequantized)
  std::vector<uint8_t> code_u1;          // K_1 * B_C
  std::vector<uint16_t> cell_color;      // K_1
  std::vector<float> queries;            // Q * D
  std::vector<uint32_t> expected_route;  // Q * P_1
  // Stored bytes of each client-state array (rotation, cb_cent, cb_res1, cb_res2,
  // code_u1, cell_color), i.e. the state the client keeps for the run.
  std::vector<std::pair<std::string, uint64_t>> state_bytes;

  uint64_t W1() const { return (B_1 + 4) * H_1; }    // Hop-1 row bytes
  uint64_t W2() const { return B_C + H_2 * (B_2 + 4); }  // Hop-2 row bytes (+ uint32 doc_ids)
};

Client2File LoadClient2(const std::string& path);  // throws std::runtime_error

class Client2 {
 public:
  // rows1 / rows2: logical rows per color of the Hop-1 / Hop-2 workloads.
  Client2(Client2File file, const std::vector<int>& rows1, const std::vector<int>& rows2);
  ~Client2();

  // Rotation + LUT_cent (+ IP residual LUTs) of query `query`.
  void Lut(size_t query);
  // Hop-1 centroid ADC, per-color argmax (ties -> smaller cell id), route order.
  void Route();
  size_t Target1(size_t color) const { return target1_[color]; }
  // Decode the P_1 selected logical Hop-1 rows (row[c]: first coefficient of
  // color c's row, one little-endian uint16 payload word per coefficient).
  void DecodeHop1(const std::vector<const uint64_t*>& row);
  void ScoreHop1();
  // Best Hop-1 slot per Hop-2 color (ties -> smaller row_2); unhit -> row 0.
  void Bridge();
  size_t Target2(size_t color) const { return target2_[color]; }
  void DecodeHop2(const std::vector<const uint64_t*>& row);
  void ScoreHop2();
  // Top-k distinct doc_ids over the hit colors' slots: each doc_id keeps its max
  // score, ordered by (score desc, doc_id asc). Dummy (unhit) rows never count.
  void TopK();

  // Untimed checks: runtime routes vs expected_route / workload targets, and
  // the top-k vs a scalar recomputation of every hit slot. Throw on mismatch.
  void CheckRoutes(size_t query, const size_t* targets1, const size_t* targets2) const;
  void CheckTopk() const;

  const Client2File& file() const { return f_; }
  size_t hit_colors() const;
  std::string SetupFields() const;  // JSON fragment, leading comma
  std::string QueryFields() const;  // JSON fragment, leading comma

 private:
  // Slot scores base[r] + ADC(LUT_res, code) of p fetched rows of h slots of b
  // codes: IP in one merged pass (`merged`, LUT `lut`), L2 row by row (`single`).
  void Score(padc::Scorer* merged, padc::Scorer* single, const padc::AlignedArray<uint8_t>& rows,
             const std::vector<uint8_t>& hdr, const std::vector<float>& base,
             const std::vector<float>& book, const std::vector<float>& half,
             const std::vector<float>& lut, const std::vector<uint64_t>& valid, uint64_t b,
             uint64_t p, uint64_t h, float* out);
  // L2 residual LUT (B x 256) of q_rot - u_hat into `out`, u_hat = CB_cent[code_u]
  // (B_C codes); `shift` is D_EFF floats of scratch.
  void ShiftedLut(const uint8_t* code_u, const std::vector<float>& book,
                  const std::vector<float>& half, uint64_t b, float* shift, float* out) const;

  Client2File f_;
  std::vector<int> rows1_, rows2_;
  uint64_t dsub_c_ = 0, dsub_1_ = 0, dsub_2_ = 0;
  std::vector<float> half_cent_, half_res1_, half_res2_;  // L2 half codeword norms
  std::vector<float> q_rot_, lut_cent_, lut_res1_, lut_res2_, lut_row_, shift_;
  padc::AlignedArray<uint8_t> codes1_;           // K_1 centroid codes (+pad)
  std::unique_ptr<padc::Scorer> router_;         // K_1 x B_C
  std::unique_ptr<padc::Scorer> hop1_, hop2_;    // IP: merged P_h rows x H_h slots
  std::unique_ptr<padc::Scorer> row1_, row2_;    // L2: one row x H_h slots
  ColorIndex colors_;                            // Hop-1 cells of each color and their rows
  std::vector<uint32_t> winner_;                 // per Hop-1 color
  std::vector<uint32_t> route_;                  // P_1 cells, (score desc, cell asc)
  std::vector<Scored> ranked_;  // scratch for the route order
  std::vector<size_t> target1_, target2_;        // per color
  std::vector<uint8_t> hit_;                     // per Hop-2 color
  std::vector<float> best_;                      // per Hop-2 color: best Hop-1 slot score
  std::vector<float> base1_, base2_;             // per fetched row
  std::vector<uint8_t> hdr1_, hdr2_;             // per fetched row centroid codes (P_h x B_C)
  std::vector<uint8_t> row_bytes_;               // one decoded row payload
  padc::AlignedArray<uint8_t> res1_, res2_;      // P_h x H_h x B_h residual codes (+pad)
  std::vector<uint32_t> doc2_;                   // P_2 x H_2 corpus positions (doc_ids)
  std::vector<uint16_t> ptr_;                    // P_1 x H_1 x (color_2, row_2)
  std::vector<uint64_t> valid1_, valid2_;        // H_h per fetched row (all slots real)
  std::vector<float> score1_, score2_;           // P_h x H_h slot scores
  std::vector<Scored> top_, pick_;  // (score, doc_id) candidates / top-k
};

}  // namespace palette_e2e
