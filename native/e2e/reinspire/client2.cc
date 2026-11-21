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

// pal2-inspire-client: Palette^2 client phases (see client2.h) and the 2-RTT TCP
// driver over two unmodified pal-inspire-server endpoints (Hop 1, Hop 2).
//
// The PIR helpers (Take, Check, Ms, Prng, SelectorSeed, PackCoeffsAppend, ...)
// are the backend's palette_workload.cc text before Run(), copied verbatim
// by overlay.py into harness_prefix.inc; each hop's request/response round trip
// and decryption check is the Hop shared with pal-inspire-client (pir_hop.h).
#include "palette_e2e/client2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "palette_e2e/harness_prefix.inc"  // generated: backend harness helpers
#include "palette_e2e/pir_hop.h"

namespace palette_e2e {
namespace {

void Require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("pal2-inspire-client: " + what);
}
// Literal messages (hot loops such as Bridge): no std::string unless it throws.
void Require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("pal2-inspire-client: ") + what);
}

// Keep each id's best (score, id) entry, then the k best by (score desc, id asc).
void KeepTopDistinct(std::vector<Scored>* v, size_t k) {
  std::sort(v->begin(), v->end(), [](const auto& a, const auto& b) {
    return a.second < b.second || (a.second == b.second && a.first > b.first);
  });
  v->erase(std::unique(v->begin(), v->end(),
                       [](const auto& a, const auto& b) { return a.second == b.second; }),
           v->end());
  k = std::min(k, v->size());
  std::partial_sort(v->begin(), v->begin() + k, v->end(), Better);
  v->resize(k);
}

}  // namespace

Client2File LoadClient2(const std::string& path) {
  Reader r(path, "PALETTE2", "pal2-inspire-client", "client2");
  Client2File f;
  r.Header({&f.D, &f.D_EFF, &f.METRIC, &f.NBITS, &f.DTYPE, &f.B_C, &f.B_1, &f.B_2, &f.K_1, &f.P_1, &f.H_1,
            &f.P_2, &f.H_2, &f.Q, &f.TOPK});
  Require(f.D > 0 && f.D_EFF > 0 && f.D_EFF <= f.D && f.Q > 0 && f.H_1 > 0 && f.H_2 > 0,
          "client2 dimensions must be positive with D_EFF <= D");
  Require(f.METRIC <= 1, "METRIC must be 0 (ip) or 1 (l2)");
  Require(f.NBITS == 8 && f.DTYPE == 2, "client2 requires NBITS = 8 and DTYPE = 2 (int8)");
  for (uint64_t b : {f.B_C, f.B_1, f.B_2})
    Require(b > 0 && f.D_EFF % b == 0, "codebook widths must divide D_EFF");
  Require(f.P_1 >= 1 && f.P_1 <= f.K_1 && f.K_1 < (uint64_t{1} << 31),
          "need 1 <= P_1 <= K_1 < 2^31");
  Require(f.P_2 >= 1 && f.P_2 <= 65535, "need 1 <= P_2 <= 65535");
  f.rotation = r.Int8Rows(f.D_EFF, f.D, "rotation");
  r.Mark("rotation");
  f.cb_cent = r.Int8Codebook(f.B_C, f.D_EFF / f.B_C, "cb_cent");
  r.Mark("cb_cent");
  f.cb_res1 = r.Int8Codebook(f.B_1, f.D_EFF / f.B_1, "cb_res1");
  r.Mark("cb_res1");
  f.cb_res2 = r.Int8Codebook(f.B_2, f.D_EFF / f.B_2, "cb_res2");
  r.Mark("cb_res2");
  r.Array(&f.code_u1, f.K_1 * f.B_C, "code_u1");
  r.Mark("code_u1");
  r.Array(&f.cell_color, f.K_1, "cell_color");
  r.Mark("cell_color");
  r.Array(&f.queries, f.Q * f.D, "queries");
  r.Array(&f.expected_route, f.Q * f.P_1, "expected_route");
  f.state_bytes = r.Finish();
  for (const auto* t : {&f.rotation, &f.cb_cent, &f.cb_res1, &f.cb_res2, &f.queries})
    for (float v : *t) Require(std::isfinite(v), "client2 tables and queries must be finite");
  for (uint16_t c : f.cell_color) Require(c < f.P_1, "cell_color out of range");
  for (uint32_t k : f.expected_route) Require(k < f.K_1, "expected_route cell out of range");
  return f;
}

Client2::Client2(Client2File file, const std::vector<int>& rows1, const std::vector<int>& rows2)
    : f_(std::move(file)), rows1_(rows1), rows2_(rows2) {
  Require(rows1_.size() == f_.P_1 && rows2_.size() == f_.P_2,
          "workload color counts differ from client2 P_1 / P_2");
  for (int m : rows2_) Require(m >= 1 && m <= 65536, "Hop-2 colors need 1..65536 rows");
  // The Hop-1 table holds exactly one row per cell: a cell's row is its rank among
  // its color's cells by ascending cell id.
  colors_ = ColorIndex(f_.cell_color, f_.P_1);
  for (uint64_t c = 0; c < f_.P_1; ++c)
    Require(colors_.Count(c) == uint32_t(rows1_[c]),
            "Hop-1 rows per color differ from the client2 cell index");
  dsub_c_ = f_.D_EFF / f_.B_C, dsub_1_ = f_.D_EFF / f_.B_1, dsub_2_ = f_.D_EFF / f_.B_2;
  if (f_.METRIC == 1) {
    half_cent_ = HalfNorms(f_.cb_cent, dsub_c_);
    half_res1_ = HalfNorms(f_.cb_res1, dsub_1_);
    half_res2_ = HalfNorms(f_.cb_res2, dsub_2_);
  }
  q_rot_.resize(f_.D_EFF);
  shift_.resize(f_.D_EFF);
  lut_cent_.resize(f_.B_C * kCodewords);
  lut_res1_.resize(f_.B_1 * kCodewords);
  lut_res2_.resize(f_.B_2 * kCodewords);
  lut_row_.resize(std::max(f_.B_1, f_.B_2) * kCodewords);
  codes1_.reset(f_.K_1 * f_.B_C, padc::kRowPad);
  std::memcpy(codes1_.data(), f_.code_u1.data(), f_.code_u1.size());
  router_ = std::make_unique<padc::Scorer>(padc::Geometry{1, f_.K_1, f_.B_C, 8, 0, f_.K_1 * f_.B_C});
  const padc::Geometry g1{f_.P_1, f_.H_1, f_.B_1, 8, 0, f_.H_1 * f_.B_1};
  const padc::Geometry g2{f_.P_2, f_.H_2, f_.B_2, 8, 0, f_.H_2 * f_.B_2};
  if (f_.METRIC == 0) {
    hop1_ = std::make_unique<padc::Scorer>(g1);
    hop2_ = std::make_unique<padc::Scorer>(g2);
  } else {
    row1_ = std::make_unique<padc::Scorer>(padc::Geometry{1, g1.H, g1.MSUB, 8, 0, g1.ROW_BYTES});
    row2_ = std::make_unique<padc::Scorer>(padc::Geometry{1, g2.H, g2.MSUB, 8, 0, g2.ROW_BYTES});
  }
  res1_.reset(f_.P_1 * g1.ROW_BYTES, padc::kRowPad);
  res2_.reset(f_.P_2 * g2.ROW_BYTES, padc::kRowPad);
  winner_.resize(f_.P_1);
  route_.resize(f_.P_1);
  ranked_.resize(f_.P_1);
  target1_.resize(f_.P_1);
  target2_.resize(f_.P_2);
  hit_.resize(f_.P_2);
  best_.resize(f_.P_2);
  base1_.resize(f_.P_1);
  base2_.resize(f_.P_2);
  hdr1_.resize(f_.P_1 * f_.B_C);
  hdr2_.resize(f_.P_2 * f_.B_C);
  ptr_.resize(f_.P_1 * f_.H_1 * 2);
  row_bytes_.resize(std::max(f_.W1(), f_.W2()) + 1);
  valid1_.assign(f_.P_1, f_.H_1);
  valid2_.assign(f_.P_2, f_.H_2);
  score1_.resize(f_.P_1 * f_.H_1);
  score2_.resize(f_.P_2 * f_.H_2);
  doc2_.resize(f_.P_2 * f_.H_2);
  top_.reserve(f_.P_2 * f_.H_2);
  pick_.reserve(f_.P_2 * f_.H_2);
}

Client2::~Client2() = default;

void Client2::Lut(size_t query) {
  const float* q = f_.queries.data() + query * f_.D;
  RotateRows(f_.rotation.data(), f_.D_EFF, f_.D, q, q_rot_.data());
  BuildLut(q_rot_.data(), f_.cb_cent, half_cent_, f_.B_C, dsub_c_, lut_cent_.data());
  if (f_.METRIC == 0) {  // IP residual LUTs do not depend on the fetched row
    BuildLut(q_rot_.data(), f_.cb_res1, {}, f_.B_1, dsub_1_, lut_res1_.data());
    BuildLut(q_rot_.data(), f_.cb_res2, {}, f_.B_2, dsub_2_, lut_res2_.data());
  }
}

void Client2::Route() {
  router_->prepare(lut_cent_.data());
  const uint64_t all = f_.K_1;
  router_->score(codes1_.data(), &all);
  const float* s = router_->slot_scores();
  colors_.Route(s, winner_.data(), &ranked_, route_.data());
  for (uint64_t c = 0; c < f_.P_1; ++c) {
    const uint32_t best = winner_[c];
    target1_[c] = colors_.row[best];
    base1_[c] = s[best];
    std::memcpy(hdr1_.data() + c * f_.B_C, f_.code_u1.data() + best * f_.B_C, f_.B_C);
  }
}

void Client2::DecodeHop1(const std::vector<const uint64_t*>& row) {
  const uint64_t codes = f_.H_1 * f_.B_1;
  for (uint64_t c = 0; c < f_.P_1; ++c) {
    UnpackRow(row[c], f_.W1(), row_bytes_.data());
    std::memcpy(res1_.data() + c * codes, row_bytes_.data(), codes);
    std::memcpy(ptr_.data() + c * f_.H_1 * 2, row_bytes_.data() + codes, f_.H_1 * 4);  // LE u16
  }
}

void Client2::DecodeHop2(const std::vector<const uint64_t*>& row) {
  const uint64_t codes = f_.H_2 * f_.B_2;
  for (uint64_t c = 0; c < f_.P_2; ++c) {
    UnpackRow(row[c], f_.W2(), row_bytes_.data());
    std::memcpy(hdr2_.data() + c * f_.B_C, row_bytes_.data(), f_.B_C);
    std::memcpy(res2_.data() + c * codes, row_bytes_.data() + f_.B_C, codes);
    std::memcpy(doc2_.data() + c * f_.H_2, row_bytes_.data() + f_.B_C + codes, f_.H_2 * 4);  // LE u32
  }
}

void Client2::ShiftedLut(const uint8_t* code_u, const std::vector<float>& book,
                         const std::vector<float>& half, uint64_t b, float* shift, float* out) const {
  for (uint64_t m = 0; m < f_.B_C; ++m) {
    const float* w = f_.cb_cent.data() + (m * kCodewords + code_u[m]) * dsub_c_;
    for (uint64_t j = 0; j < dsub_c_; ++j) shift[m * dsub_c_ + j] = q_rot_[m * dsub_c_ + j] - w[j];
  }
  BuildLut(shift, book, half, b, f_.D_EFF / b, out);
}

void Client2::Score(padc::Scorer* merged, padc::Scorer* single,
                    const padc::AlignedArray<uint8_t>& rows, const std::vector<uint8_t>& hdr,
                    const std::vector<float>& base, const std::vector<float>& book,
                    const std::vector<float>& half, const std::vector<float>& lut,
                    const std::vector<uint64_t>& valid, uint64_t b, uint64_t p, uint64_t h,
                    float* out) {
  if (merged != nullptr) {  // IP: one pass over all P rows, then + base[row]
    merged->prepare(lut.data());
    merged->score(rows.data(), valid.data());
    const float* s = merged->slot_scores();
    for (uint64_t r = 0; r < p; ++r)
      for (uint64_t j = 0; j < h; ++j) out[r * h + j] = base[r] + s[r * h + j];
    return;
  }
  // L2: per row, LUT of q_rot - u_hat[row] (prepare aliases it in O(1)).
  for (uint64_t r = 0; r < p; ++r) {
    ShiftedLut(hdr.data() + r * f_.B_C, book, half, b, shift_.data(), lut_row_.data());
    single->prepare(lut_row_.data());
    single->score(rows.data() + r * h * b, &h);
    const float* s = single->slot_scores();
    for (uint64_t j = 0; j < h; ++j) out[r * h + j] = base[r] + s[j];
  }
}

void Client2::ScoreHop1() {
  Score(hop1_.get(), row1_.get(), res1_, hdr1_, base1_, f_.cb_res1, half_res1_, lut_res1_,
        valid1_, f_.B_1, f_.P_1, f_.H_1, score1_.data());
}

void Client2::Bridge() {
  std::fill(hit_.begin(), hit_.end(), 0);
  std::fill(target2_.begin(), target2_.end(), 0);  // dummy row for unhit colors
  for (uint64_t i = 0; i < f_.P_1 * f_.H_1; ++i) {
    const uint16_t c2 = ptr_[2 * i], r2 = ptr_[2 * i + 1];
    Require(c2 < f_.P_2 && r2 < uint32_t(rows2_[c2]), "Hop-1 pointer outside the Hop-2 table");
    const float s = score1_[i];
    if (!hit_[c2] || s > best_[c2] || (s == best_[c2] && r2 < target2_[c2])) {
      hit_[c2] = 1;
      best_[c2] = s;
      target2_[c2] = r2;
    }
  }
}

void Client2::ScoreHop2() {
  for (uint64_t c = 0; c < f_.P_2; ++c)
    base2_[c] = Adc(lut_cent_.data(), hdr2_.data() + c * f_.B_C, f_.B_C);
  Score(hop2_.get(), row2_.get(), res2_, hdr2_, base2_, f_.cb_res2, half_res2_, lut_res2_,
        valid2_, f_.B_2, f_.P_2, f_.H_2, score2_.data());
}

void Client2::TopK() {
  top_.clear();
  for (uint64_t c = 0; c < f_.P_2; ++c) {
    if (!hit_[c]) continue;  // dummy rows are fetched and scored but never returned
    for (uint64_t j = 0; j < f_.H_2; ++j)
      top_.emplace_back(score2_[c * f_.H_2 + j], doc2_[c * f_.H_2 + j]);
  }
  // A doc's best slot is its first in (score desc, doc_id asc) order, so the top-k
  // distinct docs of the m best slots are final once there are k of them (or m = n).
  for (size_t m = std::min<size_t>(top_.size(), 4 * f_.TOPK);; m = std::min(top_.size(), 2 * m)) {
    std::nth_element(top_.begin(), top_.begin() + m, top_.end(), Better);
    pick_.assign(top_.begin(), top_.begin() + m);
    KeepTopDistinct(&pick_, f_.TOPK);
    if (pick_.size() == f_.TOPK || m == top_.size()) break;
  }
  top_.swap(pick_);
}

size_t Client2::hit_colors() const { return size_t(std::count(hit_.begin(), hit_.end(), 1)); }

void Client2::CheckRoutes(size_t query, const size_t* targets1, const size_t* targets2) const {
  const uint32_t* expected = f_.expected_route.data() + query * f_.P_1;
  for (uint64_t i = 0; i < f_.P_1; ++i)
    Require(route_[i] == expected[i], "runtime Hop-1 route differs from expected_route (query " +
                                          std::to_string(query) + ", rank " + std::to_string(i) + ")");
  for (uint64_t c = 0; c < f_.P_1; ++c)
    Require(target1_[c] == targets1[c], "runtime Hop-1 rows differ from the hop1 workload targets");
  for (uint64_t c = 0; c < f_.P_2; ++c)
    Require(target2_[c] == targets2[c], "runtime bridge rows differ from the hop2 workload targets (query " +
                                            std::to_string(query) + ", color " + std::to_string(c) + ")");
}

void Client2::CheckTopk() const {
  // Scalar float32 score of every hit slot, then each doc_id's max over all of them.
  std::vector<Scored> ref;
  std::vector<float> lut(f_.B_2 * kCodewords), shift(f_.D_EFF);
  for (uint64_t c = 0; c < f_.P_2; ++c) {
    if (!hit_[c]) continue;
    const uint8_t* hdr = hdr2_.data() + c * f_.B_C;
    if (f_.METRIC == 0) {
      lut = lut_res2_;
    } else {
      ShiftedLut(hdr, f_.cb_res2, half_res2_, f_.B_2, shift.data(), lut.data());
    }
    const float base = Adc(lut_cent_.data(), hdr, f_.B_C);
    for (uint64_t j = 0; j < f_.H_2; ++j)
      ref.emplace_back(base + Adc(lut.data(), res2_.data() + (c * f_.H_2 + j) * f_.B_2, f_.B_2),
                       doc2_[c * f_.H_2 + j]);
  }
  KeepTopDistinct(&ref, f_.TOPK);
  Require(top_ == ref, "topk differs from the scalar float32 reference (distinct docs, max score)");
}

std::string Client2::SetupFields() const {
  std::string s = ",\"e2e\":true,\"format\":\"PALETTE2\",\"dtype\":\"int8\",\"metric\":\"";
  s += f_.METRIC == 1 ? "l2" : "ip";
  s += "\",\"adc_impl\":\"padc\",\"adc_version\":\"";
  s += padc::kVersion;
  s += "\",\"route_kernel\":\"";
  s += padc::kernel_name(router_->kernel());
  s += "\",\"adc_kernel\":\"";
  s += padc::kernel_name((hop1_ ? hop1_ : row1_)->kernel());
  s += "\"";
  PutInts(&s, {{"D", f_.D}, {"D_EFF", f_.D_EFF}, {"NBITS", f_.NBITS}, {"B_C", f_.B_C}, {"B_1", f_.B_1},
               {"B_2", f_.B_2}, {"K_1", f_.K_1}, {"P_1", f_.P_1}, {"H_1", f_.H_1}, {"P_2", f_.P_2},
               {"H_2", f_.H_2}, {"W_1", f_.W1()}, {"W_2", f_.W2()}, {"TOPK", f_.TOPK}});
  return s;
}

std::string Client2::QueryFields() const {
  std::string s = ",\"route_correct\":true,\"topk_correct\":true";
  PutList(&s, "route", route_.data(), route_.size());
  std::vector<size_t> rows(target1_);
  rows.insert(rows.end(), target2_.begin(), target2_.end());
  PutList(&s, "routed_rows", rows.data(), rows.size());
  s += ",\"hit_colors\":" + std::to_string(hit_colors());
  std::vector<uint64_t> ids;
  std::vector<float> scores;
  for (const auto& [score, id] : top_) ids.push_back(id), scores.push_back(score);
  PutList(&s, "top_ids", ids.data(), ids.size());
  PutList(&s, "top_scores", scores.data(), scores.size());
  return s;
}

namespace {

int Run2(int argc, char** argv) {
  const auto process_start = Clock::now();
  static const char* kUsage =
      "usage: pal2-inspire-client --client CLIENT2.pal --hop1-workload HOP1.bin --hop1-connect "
      "HOST:PORT --hop2-workload HOP2.bin --hop2-connect HOST:PORT --log CLIENT.jsonl "
      "--warmups W --repeats R [--bundle-rows N]";
  const auto args = ParseFlags(argc, argv, kUsage,
                               {"client", "hop1-workload", "hop1-connect", "hop2-workload",
                                "hop2-connect", "log", "warmups", "repeats"},
                               {"bundle-rows"});
  const size_t warmups = ParseCount(args.at("warmups"), kUsage),
               repeats = ParseCount(args.at("repeats"), kUsage), bundle = BundleRowsFlag(args, kUsage);
  Check(repeats > 0, kUsage);
  Check(std::string(hwy::TargetName(HWY_STATIC_TARGET)) == "AVX2", "AVX2 backend required");
  const std::vector<int> cpus = ThreadCpus();

  const auto setup_begin = Clock::now();
  Client2File file = LoadClient2(args.at("client"));
  const uint64_t w1 = file.W1(), w2 = file.W2(), q = file.Q;
  Hop hops[2] = {Hop(args.at("hop1-workload"), w1, bundle), Hop(args.at("hop2-workload"), w2, bundle)};
  const PirSetup pir[2] = {PirSetup(hops[0].response_mask_bits),
                           PirSetup(hops[1].response_mask_bits)};
  for (const Hop& h : hops) Require(h.w.q == q, "workload Q differs from client2 Q");
  Client2 e2e(std::move(file), hops[0].w.rows, hops[1].w.rows);
  const double client_setup_ms = Ms(setup_begin);

  PinClient(cpus);
  std::ofstream log_out(args.at("log"), std::ios::out | std::ios::trunc);
  Check(bool(log_out), "Failed to open client log file");
  hops[0].conn = ConnectTcp(args.at("hop1-connect"));
  hops[1].conn = ConnectTcp(args.at("hop2-connect"));
  log_out << "{\"type\":\"setup\",\"protocol\":\"pal2-inspire\",\"backend\":\"avx2\",\"Q\":" << q
          << ",\"online_rounds\":2,\"client_setup_ms\":" << client_setup_ms
          << StateFields(e2e.file().state_bytes) << ",\"hop1\":{" << hops[0].SetupFields().substr(1)
          << "},\"hop2\":{" << hops[1].SetupFields().substr(1) << "}" << e2e.SetupFields() << "}"
          << std::endl;

  for (size_t trial = 0; trial < warmups + q * repeats; ++trial) {
    const bool warmup = trial < warmups;
    const size_t qi = warmup ? trial % q : (trial - warmups) / repeats;
    const int rep = warmup ? -1 : int((trial - warmups) % repeats);
    auto tick = Clock::now();
    const auto e2e_begin = tick;
    auto lap = [&tick] {
      const double ms = Ms(tick);
      tick = Clock::now();
      return ms;
    };
    e2e.Lut(qi);
    const double lut_ms = lap();
    e2e.Route();
    const double route_ms = lap();
    auto target1 = [&](size_t c) { return e2e.Target1(c); };
    hops[0].RoundTrip(pir[0], process_start, target1);
    lap();
    e2e.DecodeHop1(hops[0].logical);
    const double hop1_decode_ms = hops[0].unpack_ms + hops[0].decrypt_ms + lap();
    e2e.ScoreHop1();
    const double hop1_adc_ms = lap();
    e2e.Bridge();
    const double bridge_ms = lap();
    auto target2 = [&](size_t c) { return e2e.Target2(c); };
    hops[1].RoundTrip(pir[1], process_start, target2);
    lap();
    e2e.DecodeHop2(hops[1].logical);
    const double hop2_decode_ms = hops[1].unpack_ms + hops[1].decrypt_ms + lap();
    e2e.ScoreHop2();
    const double hop2_adc_ms = lap();
    e2e.TopK();
    const double topk_ms = lap();
    const double e2e_ms = Ms(e2e_begin);
    hops[0].Verify(target1);
    hops[1].Verify(target2);
    e2e.CheckRoutes(qi, hops[0].w.targets.data() + qi * e2e.file().P_1,
                    hops[1].w.targets.data() + qi * e2e.file().P_2);
    e2e.CheckTopk();
    const double verify_ms = lap();
    const size_t up = hops[0].upload.size() + hops[1].upload.size();
    const size_t down = hops[0].download.size() + hops[1].download.size();
    log_out << "{\"type\":\"query\",\"protocol\":\"pal2-inspire\",\"correct\":true,\"repeat_index\":"
            << trial << ",\"query_index\":" << qi << ",\"repeat\":" << rep
            << ",\"warmup\":" << (warmup ? "true" : "false") << ",\"online_rounds\":2"
            << ",\"upload_bytes\":" << up << ",\"download_bytes\":" << down
            << ",\"total_communication_bytes\":" << up + down << ",\"client_lut_ms\":" << lut_ms
            << ",\"client_route_ms\":" << route_ms << ",\"bridge_ms\":" << bridge_ms
            << ",\"topk_ms\":" << topk_ms << ",\"client_e2e_seconds\":" << e2e_ms / 1000.0
            << ",\"client_verify_ms\":" << verify_ms
            << hops[0].QueryFields("hop1_", hop1_decode_ms, hop1_adc_ms)
            << hops[1].QueryFields("hop2_", hop2_decode_ms, hop2_adc_ms) << e2e.QueryFields() << "}"
            << std::endl;
  }
  return 0;
}

}  // namespace
}  // namespace palette_e2e

int main(int argc, char** argv) {
  try {
    return palette_e2e::Run2(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
