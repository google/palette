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

// Native end-to-end client phases for ReInsPIRe (PALETTE). See client.h.
#include "palette_e2e/client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include "palette_e2e/net.h"

namespace palette_e2e {
namespace {

void Require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("pal-inspire-client: " + what);
}

// A rows x cols matrix (or a (rows, 256, cols) codebook) stored as DTYPE 0 / 1 / 2
// (fp32 / fp16 / int8), dequantised to f32.
std::vector<float> Table(Reader* r, uint64_t dtype, uint64_t rows, uint64_t cols, const char* what,
                         bool codebook) {
  if (dtype == 2) return codebook ? r->Int8Codebook(rows, cols, what) : r->Int8Rows(rows, cols, what);
  std::vector<float> out;
  const uint64_t n = rows * (codebook ? kCodewords : 1) * cols;
  if (dtype == 0) {
    r->Array(&out, n, what);
  } else {
    std::vector<uint16_t> raw;
    r->Array(&raw, n, what);
    out.resize(n);
    for (uint64_t i = 0; i < n; ++i) out[i] = padc::f16_to_f32(raw[i]);
  }
  return out;
}

}  // namespace

ClientFile LoadClient(const std::string& path) {
  Reader r(path, "PALETTE\0", "pal-inspire-client", "client");
  ClientFile f;
  r.Header({&f.D, &f.MSUB, &f.NBITS, &f.DSUB, &f.METRIC, &f.DTYPE, &f.OPQ_DIM, &f.K, &f.P, &f.H, &f.Q,
            &f.TOPK});
  const uint64_t width = f.OPQ_DIM == 0 ? f.D : f.OPQ_DIM;
  Require(f.D > 0 && f.MSUB > 0 && f.DSUB > 0 && f.K > 0 && f.P > 0 && f.H > 0 && f.Q > 0,
          "client dimensions must be positive");
  Require(f.NBITS == 8, "NBITS must be 8");
  Require(f.METRIC <= 1, "METRIC must be 0 (ip) or 1 (l2)");
  Require(f.DTYPE <= 2, "DTYPE must be 0 (fp32), 1 (fp16), or 2 (int8)");
  Require(f.MSUB * f.DSUB >= width, "MSUB * DSUB must cover width");
  Require(f.P <= f.K && f.K < (uint64_t{1} << 31) && f.MSUB < (1u << 16), "client sizes out of range");
  f.codebooks = Table(&r, f.DTYPE, f.MSUB, f.DSUB, "codebooks", true);
  r.Mark("codebooks");
  if (f.OPQ_DIM > 0) f.projection = Table(&r, f.DTYPE, f.OPQ_DIM, f.D, "projection", false);
  r.Mark("projection");
  r.Array(&f.centroid_codes, f.K * f.MSUB, "centroid_codes");
  r.Mark("centroid_codes");
  r.Array(&f.cell_color, f.K, "cell_color");
  r.Mark("cell_color");
  r.Array(&f.queries, f.Q * f.D, "queries");
  r.Array(&f.expected_route, f.Q * f.P, "expected_route");
  f.state_bytes = r.Finish();
  r.RequireFinite(f.codebooks, "codebooks");
  r.RequireFinite(f.projection, "projection");
  r.RequireFinite(f.queries, "queries");
  for (uint16_t color : f.cell_color) Require(color < f.P, "cell_color out of range");
  return f;
}

Client::Client(ClientFile file, size_t p, size_t q, size_t c, const std::vector<int>& rows,
               const std::vector<size_t>& targets)
    : f_(std::move(file)), p_(p), c_(c) {
  Require(f_.P == p, "client P differs from the workload's");
  Require(f_.Q == q, "client Q differs from the workload's");
  row_bytes_ = f_.H * f_.MSUB;  // NBITS = 8: one byte per code
  Require(row_bytes_ <= c * 4096, "cell payload exceeds the workload row capacity (C * 4096 bytes)");
  // Cells of each color, ascending (argmax ties go to the lower cell id); a cell's
  // PIR row is its rank among them, so each color has exactly rows[color] cells.
  colors_ = ColorIndex(f_.cell_color, p);
  for (size_t i = 0; i < p; ++i)
    Require(colors_.Count(i) == uint32_t(rows[i]), "cells per color differ from the workload rows");
  // Expected routes must be exactly the workload's PIR targets.
  for (size_t qi = 0; qi < q; ++qi) {
    std::vector<int> seen(p, 0);
    for (size_t i = 0; i < p; ++i) {
      const uint32_t cell = f_.expected_route[qi * p + i];
      Require(cell < f_.K, "expected_route cell out of range");
      const uint32_t color = f_.cell_color[cell];
      Require(!seen[color]++, "expected_route repeats a color");
      Require(colors_.row[cell] == targets[qi * p + color],
              "expected_route does not map to the workload targets (query " + std::to_string(qi) +
                  ", color " + std::to_string(color) + ")");
    }
  }
  // Setup (client state only): sequential f32 L2 half codeword norms.
  if (f_.METRIC == 1) half_norms_ = HalfNorms(f_.codebooks, f_.DSUB);
  query_.assign(f_.MSUB * f_.DSUB, 0.f);
  lut_.assign(f_.MSUB * kCodewords, 0.f);
  // Routing scorer: K "slots" of MSUB byte codes (centroid_codes layout).
  codes_.reset(f_.K * f_.MSUB, padc::kRowPad);
  std::memcpy(codes_.data(), f_.centroid_codes.data(), f_.K * f_.MSUB);
  padc::Geometry rg{1, f_.K, f_.MSUB, 8, 0, f_.K * f_.MSUB};
  router_ = std::make_unique<padc::Scorer>(rg);
  // ADC scorer over the P decrypted rows: all slot scores (K = 0, no padc heap);
  // TopDistinct() selects the top-k distinct-code slots from them.
  padc::Geometry ag{p, f_.H, f_.MSUB, 8, 0, row_bytes_};
  adc_ = std::make_unique<padc::Scorer>(ag);
  rows_.reset(p * row_bytes_, padc::kRowPad + 8);
  winner_.resize(p);
  route_.resize(p);
  target_.resize(p);
  order_.resize(p);
  valid_.assign(p, f_.H);
  ranked_.resize(p);
  cand_.reserve(p * f_.H);
  top_.reserve(std::min<uint64_t>(f_.TOPK, p * f_.H));
}

Client::~Client() = default;

void Client::Lut(size_t query) {
  std::fill(query_.begin(), query_.end(), 0.0f);
  const float* q_raw = f_.queries.data() + query * f_.D;
  if (f_.OPQ_DIM > 0) {
    RotateRows(f_.projection.data(), f_.OPQ_DIM, f_.D, q_raw, query_.data());
  } else {
    std::copy_n(q_raw, f_.D, query_.data());
  }
  // lut[m][k] = <q_m, c_mk> (- half norm for L2), sequential float32.
  BuildLut(query_.data(), f_.codebooks, half_norms_, f_.MSUB, f_.DSUB, lut_.data());
  adc_->prepare(lut_.data());
}

void Client::Route() {
  router_->prepare(lut_.data());
  const uint64_t all = f_.K;
  router_->score(codes_.data(), &all);  // sequential float32 sum per centroid
  colors_.Route(router_->slot_scores(), winner_.data(), &ranked_, route_.data());
  for (size_t color = 0; color < p_; ++color) target_[color] = colors_.row[winner_[color]];
}

void Client::CheckRoute(size_t query, const std::vector<size_t>& workload_targets) const {
  const uint32_t* expected = f_.expected_route.data() + query * p_;
  for (size_t i = 0; i < p_; ++i) {
    if (route_[i] != expected[i]) {
      const float* s = router_->slot_scores();
      char buf[256];
      std::snprintf(buf, sizeof buf,
                    "runtime route differs from expected_route (query %zu, rank %zu: cell %u score "
                    "%.9g vs expected cell %u score %.9g)",
                    query, i, route_[i], s[route_[i]], expected[i], s[expected[i]]);
      Require(false, buf);
    }
  }
  for (size_t color = 0; color < p_; ++color)
    Require(target_[color] == workload_targets[query * p_ + color],
             "runtime targets differ from the workload's");
}

void Client::SlotCodes(uint64_t pos, uint8_t* out) const {
  const uint64_t row = pos / f_.H, slot = pos % f_.H;
  std::memcpy(out, rows_.data() + row * row_bytes_ + slot * f_.MSUB, f_.MSUB);
}

void Client::TopDistinct() {
  const float* s = adc_->slot_scores();
  cand_.clear();
  for (size_t r = 0; r < p_; ++r)
    for (uint64_t j = 0; j < valid_[r]; ++j) cand_.emplace_back(s[r * f_.H + j], r * f_.H + j);
  top_.clear();
  // PQ codes are global, so every copy of a replicated document has identical code
  // bytes: walk the slots best-first and keep each code's first slot. As in
  // pal2-inspire-client's TopK, only a growing best-first prefix is sorted; the
  // first TOPK distinct codes found in it are final.
  const size_t n = cand_.size(), k = f_.TOPK;
  std::unordered_set<std::string> seen;
  seen.reserve(2 * std::min(n, k));
  std::string key(f_.MSUB, '\0');
  for (size_t done = 0; top_.size() < k && done < n;) {
    const size_t m = std::min(n, std::max(2 * done, 4 * k));
    std::nth_element(cand_.begin() + done, cand_.begin() + m, cand_.end(), Better);
    std::sort(cand_.begin() + done, cand_.begin() + m, Better);
    for (; done < m && top_.size() < k; ++done) {
      SlotCodes(cand_[done].second, reinterpret_cast<uint8_t*>(&key[0]));
      if (seen.insert(key).second) top_.push_back(cand_[done]);
    }
  }
}

void Client::CheckTopk() const {
  // Each distinct code's first real slot by (score desc, position asc), then the
  // TOPK best of those.
  const float* s = adc_->slot_scores();
  std::map<std::string, Scored> first;
  std::string key(f_.MSUB, '\0');
  for (size_t r = 0; r < p_; ++r) {
    for (uint64_t j = 0; j < valid_[r]; ++j) {
      const Scored e{s[r * f_.H + j], r * f_.H + j};
      SlotCodes(e.second, reinterpret_cast<uint8_t*>(&key[0]));
      auto [it, fresh] = first.emplace(key, e);
      if (!fresh && Better(e, it->second)) it->second = e;
    }
  }
  std::vector<Scored> ref;
  ref.reserve(first.size());
  for (const auto& kv : first) ref.push_back(kv.second);
  const size_t k = std::min<size_t>(f_.TOPK, ref.size());
  std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), Better);
  ref.resize(k);
  Require(top_ == ref, "topk differs from the top-k distinct-code slots (score desc, position asc)");
  std::vector<uint8_t> codes(f_.MSUB);
  for (const auto& [score, pos] : top_) {
    Require(std::isfinite(score), "topk score is not finite");
    SlotCodes(pos, codes.data());
    const float exact = Adc(lut_.data(), codes.data(), f_.MSUB);
    const double dev = std::abs(double(score) - double(exact));
    Require(dev <= 1e-4 * std::max(1.0, std::abs(double(exact))),
            "topk score deviates from exact ADC reference beyond 1e-4");
  }
}

void Client::Score(const std::vector<const uint64_t*>& row) {
  const auto begin = std::chrono::steady_clock::now();
  // Rows in ascending winner-cell order, so the scorer's (score desc, row,
  // slot) tie order is (score desc, cell * H + slot).
  for (size_t i = 0; i < p_; ++i) order_[i] = uint32_t(i);
  std::sort(order_.begin(), order_.end(),
            [this](uint32_t a, uint32_t b) { return winner_[a] < winner_[b]; });
  // Each plaintext coefficient carries two payload bytes (little-endian).
  for (size_t r = 0; r < p_; ++r) UnpackRow(row[order_[r]], row_bytes_, rows_.data() + r * row_bytes_);
  const auto decoded = std::chrono::steady_clock::now();
  decode_seconds_ = std::chrono::duration<double>(decoded - begin).count();
  adc_->score(rows_.data(), valid_.data());
  TopDistinct();
  const auto scored = std::chrono::steady_clock::now();
  adc_seconds_ = std::chrono::duration<double>(scored - decoded).count();
}

std::string Client::SetupFields() const {
  const char* dtype_name = f_.DTYPE == 2 ? "int8" : (f_.DTYPE == 1 ? "fp16" : "fp32");
  std::string s = ",\"e2e\":true,\"format\":\"PALETTE\",\"dtype\":\"";
  s += dtype_name;
  s += "\",\"DTYPE\":\"";
  s += dtype_name;
  s += "\",\"adc_impl\":\"padc\",\"adc_version\":\"";
  s += padc::kVersion;
  s += "\",\"adc_isa\":\"";
  s += adc_->isa();
  s += "\",\"adc_kernel\":\"";
  s += padc::kernel_name(adc_->kernel());
  s += "\",\"route_kernel\":\"";
  s += padc::kernel_name(router_->kernel());
  s += "\",\"metric\":\"";
  s += f_.METRIC == 1 ? "l2" : "ip";
  s += "\"";
  PutInts(&s, {{"D", f_.D}, {"MSUB", f_.MSUB}, {"NBITS", f_.NBITS}, {"DSUB", f_.DSUB},
               {"OPQ_DIM", f_.OPQ_DIM}, {"K", f_.K}, {"H", f_.H}, {"TOPK", f_.TOPK}});
  return s;
}

std::string Client::QueryFields(double lut_s, double route_s, double adc_s, double e2e_s) const {
  std::string s = ",\"client_lut_seconds\":";
  PutFloat(&s, lut_s);
  s += ",\"client_route_seconds\":";
  PutFloat(&s, route_s);
  s += ",\"client_adc_seconds\":";
  PutFloat(&s, adc_s);
  s += ",\"client_e2e_seconds\":";
  PutFloat(&s, e2e_s);
  s += ",\"client_adc_decode_seconds\":";  // included in client_decode_ms
  PutFloat(&s, decode_seconds_);
  s += ",\"route_correct\":true,\"topk_correct\":true,\"routed_rows\":[";
  for (size_t i = 0; i < p_; ++i) s += (i ? "," : "") + std::to_string(target_[i]);
  s += "],\"route\":[";
  for (size_t i = 0; i < p_; ++i) s += (i ? "," : "") + std::to_string(route_[i]);
  std::string cells = "[", slots = "[", global = "[", scores = "[";
  for (size_t i = 0; i < top_.size(); ++i) {
    const uint64_t row = top_[i].second / f_.H, slot = top_[i].second % f_.H;
    const uint64_t cell = winner_[order_[row]];
    const char* sep = i ? "," : "";
    cells += sep + std::to_string(cell);
    slots += sep + std::to_string(slot);
    global += sep + std::to_string(cell * f_.H + slot);
    scores += sep;
    PutFloat(&scores, top_[i].first);
  }
  s += "],\"topk_cells\":" + cells + "],\"topk_slots\":" + slots + "],\"top_ids\":" + global +
       "],\"top_scores\":" + scores + "]";
  return s;
}

}  // namespace palette_e2e
