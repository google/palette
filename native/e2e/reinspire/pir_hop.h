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

// One PIR hop of pal-inspire-client / pal2-inspire-client against an unmodified
// pal-inspire-server: the hop geometry, derived from the workload exactly as the
// server derives it (PIR_ROW_U16 = ceil(W / 2), --bundle-rows, default
// --selector_bits / --centered_db), the timed request -> response -> decrypt round
// trip, and the untimed decryption check.
//
// Include after harness_prefix.inc (the ReInsPIRe harness helpers: Take,
// Check, Ms, Clock, Prng, SelectorSeed, GroupSelectorSeed, PackCoeffsAppend,
// UnpackCoeffs, Poly and the pm namespace).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "palette_e2e/net.h"
#include "palette_e2e/workload.h"

namespace palette_e2e {

// Each hop selects its response modulus after physical row bundling. The
// server uses the same profile helpers from pir_params.h.
struct PirSetup {
  explicit PirSetup(int response_mask_bits)
      : rlwe(Take(pm::RlweParams<uint64_t>::Create(
            2048, 1ULL << 52, 1ULL << response_mask_bits, 1ULL << 18, 40))),
        params(Take(pm::PirParams<uint64_t>::Create(
            rlwe, 65536, pack_gadget, eval_gadget, 2048, 1, 1))) {}
  pm::RlweParams<uint64_t> rlwe;
  pm::GadgetParams pack_gadget{17, 2}, eval_gadget{19, 3};
  pm::PirParams<uint64_t> params;
  std::string packing_seed = std::string(32, 'K');
};

// Binds the client thread to PIR_ONLINE_CPU, else to PIR_THREAD_CPUS[0] when set
// (`cpus` = ThreadCpus(), which rejects setting both).
inline void PinClient(const std::vector<int>& cpus) {
  if (const char* cpu_env = std::getenv("PIR_ONLINE_CPU")) {
    const int online_cpu = std::stoi(cpu_env);
    Check(online_cpu >= 0 && online_cpu < CPU_SETSIZE, "Invalid PIR_ONLINE_CPU");
    Pin(online_cpu, "Failed to bind online execution to PIR_ONLINE_CPU");
  } else if (!cpus.empty()) {
    Pin(cpus[0], "Failed to bind client to PIR_THREAD_CPUS[0]");
  }
}

struct Hop {
  static constexpr size_t kKeyBytes = 4 * ((2048 * 52 + 7) / 8);

  // `row_payload_bytes`: bytes of one logical row (W); `bundle_flag`: --bundle-rows.
  Hop(const std::string& path, uint64_t row_payload_bytes, size_t bundle_flag) : w(path) {
    orig_row_u16 = (row_payload_bytes + 1) / 2;
    Check(orig_row_u16 > 0 && orig_row_u16 <= w.c * 2048,
          "row payload exceeds the workload row capacity");
    rows = w.rows;
    c = w.c;
    bundle = bundle_flag ? bundle_flag : pm::ChooseBundleFactor(rows, orig_row_u16, 0);
    row_u16 = orig_row_u16;
    if (bundle > 1) {
      // Plaintext row bundling (pm::BundleRows): physical row b of a color holds its
      // logical rows [b * bundle, (b + 1) * bundle).
      c = (bundle * orig_row_u16 + 2047) / 2048;
      for (int& m : rows) m = int((m + bundle - 1) / bundle);
      row_u16 *= bundle;
    }
    const size_t max_rows = size_t(*std::max_element(rows.begin(), rows.end()));
    selector_bits = pm::AutoSelectorBits(max_rows);
    response_mask_bits = pm::AutoResponseMaskBits(max_rows);
    centered = true;
    groups = Take(pm::BuildSelectorGroupPlans(rows, 2048));
    slot_seeds.resize(w.p);
    for (const auto& grp : groups)
      for (const auto& sl : grp.slices) slot_seeds[sl.slot] = GroupSelectorSeed(grp.group_index);
    d_row = pm::PackedRowWords(row_u16);
    n_resp = (w.p * d_row + 2047) / 2048;
    request_bytes = kKeyBytes;
    for (int m : rows) request_bytes += (size_t(m) * selector_bits + 7) / 8;
    response_bytes = n_resp * pm::PaletteResponseBytes(max_rows);
    upload.reserve(request_bytes);
    download.assign(response_bytes, '\0');
    // Decode buffers, allocated once: every round trip overwrites words [0, d_row)
    // of each color's row and the rest stays zero.
    recovered.assign(w.p, std::vector<uint64_t>(c * 2048, 0));
    logical.resize(w.p);
  }

  // JSON members (leading comma) of the hop geometry for the setup records.
  std::string SetupFields() const {
    std::string s = ",\"row_u16\":" + std::to_string(orig_row_u16) +
                    ",\"bundle_rows\":" + std::to_string(bundle) + ",\"C\":" + std::to_string(c) +
                    ",\"logical_C\":" + std::to_string(w.c) + ",\"d_row\":" + std::to_string(d_row) +
                    ",\"responses\":" + std::to_string(n_resp) +
                    ",\"selector_bits\":" + std::to_string(selector_bits) +
                    ",\"response_mask_bits\":" + std::to_string(response_mask_bits) +
                    ",\"response_body_bits\":18,\"packing_digit_bits\":17,\"packing_digits\":2" +
                    ",\"pir_profile\":\"" + pm::kPaletteProfileId + "\"" +
                    ",\"centered_db\":" + (centered ? "true" : "false") +
                    ",\"request_bytes\":" + std::to_string(request_bytes) +
                    ",\"response_bytes\":" + std::to_string(response_bytes);
    PutList(&s, "rows", rows.data(), rows.size());
    PutList(&s, "logical_rows", w.rows.data(), w.rows.size());
    return s;
  }

  // JSON members `,"<px><name>":value` (ostream formatting) of the last round trip
  // for a query record, with the caller's decode and ADC times (ms) of this hop.
  std::string QueryFields(const std::string& px, double decode, double adc) const {
    std::ostringstream o;
    const std::string p = ",\"" + px;
    o << p << "upload_bytes\":" << upload.size() << p << "download_bytes\":" << download.size() << p
      << "client_query_ms\":" << query_ms << p << "key_generation_ms\":" << key_ms << p
      << "selector_ms\":" << selector_ms << p << "request_pack_ms\":" << pack_ms << p
      << "send_to_receive_ms\":" << s2r_ms << p << "response_unpack_ms\":" << unpack_ms << p
      << "decrypt_ms\":" << decrypt_ms << p << "decode_ms\":" << decode << p << "adc_ms\":" << adc << p
      << "send_start_ns\":" << send_start_ns << p << "send_end_ns\":" << send_end_ns << p
      << "recv_start_ns\":" << recv_start_ns << p << "recv_end_ns\":" << recv_end_ns;
    return o.str();
  }

  // One timed PIR round trip for logical targets target(color): fresh client
  // secret and packing key, grouped selectors, TCP request/response, decrypt.
  // Leaves logical[color] at the selected logical row's first coefficient.
  template <class Target>
  void RoundTrip(const PirSetup& pir, Clock::time_point process_start, Target&& target) {
    Check(pir.rlwe.LogModulus1AfterSwitch() == response_mask_bits,
          "PIR setup response modulus differs from hop geometry");
    const auto begin = Clock::now();
    auto client = Take(pm::PirClient<uint64_t>::Create(
        pir.params, Prng(SelectorSeed(0)), Prng(Take(::rlwe::ChaChaPrng::GenerateSeed()))));
    auto key_prng = Prng(pir.packing_seed);
    auto keys = Take(client->CreatePackingKey(key_prng.get()));
    Check(keys.size() == 4, "Unexpected packing key count");
    key_ms = Ms(begin);
    auto t = Clock::now();
    upload.clear();
    for (const auto& key : keys) PackCoeffsAppend(key.Coeffs(), 52, upload);
    Check(upload.size() == kKeyBytes, "Unexpected key bundle size");
    pack_ms = Ms(t), selector_ms = 0;
    const int shift = 52 - selector_bits;
    for (const auto& grp : groups) {
      t = Clock::now();
      auto mask = Prng(slot_seeds[grp.slices[0].slot]);
      group_targets_.clear();
      for (const auto& sl : grp.slices) group_targets_.push_back(int(target(sl.slot) / bundle));
      auto grouped = Take(client->CreateGroupedSelector(grp.slices, group_targets_, mask.get()));
      selector_ms += Ms(t);
      t = Clock::now();
      for (const auto& sl : grp.slices) {
        selector_.assign(grouped.begin() + sl.offset, grouped.begin() + sl.offset + sl.rows);
        for (uint64_t& y : selector_)
          y = ((y + (1ULL << (shift - 1))) >> shift) & ((1ULL << selector_bits) - 1);
        PackCoeffsAppend(selector_, selector_bits, upload);
      }
      pack_ms += Ms(t);
    }
    query_ms = Ms(begin);
    Check(upload.size() == request_bytes, "Unexpected request size");
    conn.SendAllTimed(upload.data(), upload.size(), process_start, &send_start_ns, &send_end_ns);
    Check(conn.RecvExactTimed(&download[0], response_bytes, process_start, &recv_start_ns, &recv_end_ns),
          "Server closed connection before sending response");
    s2r_ms = double(recv_end_ns - send_start_ns) / 1e6;
    const auto decode_begin = Clock::now();
    size_t off = 0;
    unpack_ms = decrypt_ms = 0;
    const size_t p = w.p;
    for (size_t b_idx = 0; b_idx < n_resp; ++b_idx) {
      t = Clock::now();
      pm::PirResponse<uint64_t> response;
      auto a = Take(Poly::Create(UnpackCoeffs(download, off, 2048, response_mask_bits)));
      auto b = Take(Poly::Create(UnpackCoeffs(download, off, 2048, 18)));
      response.ciphertexts.push_back({std::move(a), std::move(b)});
      unpack_ms += Ms(t);
      t = Clock::now();
      auto blk = Take(client->ProcessResponse(response));
      const size_t base = b_idx * 2048, end = std::min(base + 2048, p * d_row);
      for (size_t idx = base; idx < end;) {
        const size_t slot = idx / d_row, off_in_row = idx % d_row;
        const size_t take = std::min(d_row - off_in_row, end - idx);
        std::copy_n(blk.begin() + (idx - base), take, recovered[slot].begin() + off_in_row);
        idx += take;
      }
      decrypt_ms += Ms(t);
    }
    Check(off == download.size(), "Unconsumed response bytes");
    // Bundled rows: keep only the selected logical sub-row.
    for (size_t slot = 0; slot < p; ++slot)
      logical[slot] = recovered[slot].data() + (target(slot) % bundle) * orig_row_u16;
    decode_ms = Ms(decode_begin);
  }

  // Untimed: every decrypted word of each routed physical row equals the workload
  // bytes it bundles (pm::BundleRows): word i is word i % orig_row_u16 of logical
  // row (target / bundle) * bundle + i / orig_row_u16, zero past the color's rows.
  template <class Target>
  void Verify(Target&& target) const {
    for (size_t slot = 0; slot < w.p; ++slot) {
      const size_t first = target(slot) / bundle * bundle;
      const uint64_t* got = recovered[slot].data();
      for (size_t i = 0; i < d_row; ++i) {
        const size_t row = first + i / orig_row_u16;
        const uint64_t want = row < size_t(w.rows[slot]) ? w.Word(slot, row, i % orig_row_u16) : 0;
        Check(got[i] == want, "Decryption mismatch");
      }
    }
  }

  Workload w;
  size_t orig_row_u16 = 0, row_u16 = 0, bundle = 1, c = 0, d_row = 0, n_resp = 0;
  size_t request_bytes = 0, response_bytes = 0;
  int selector_bits = 0, response_mask_bits = 0;
  bool centered = true;
  std::vector<int> rows;  // physical rows per color
  std::vector<pm::SelectorGroupPlan> groups;
  std::vector<std::string> slot_seeds;
  TcpSocket conn;
  std::string upload, download;
  std::vector<std::vector<uint64_t>> recovered;  // per color, c * 2048 words
  std::vector<const uint64_t*> logical;          // per color: selected logical row
  // Last round trip (ms; timestamps in ns since process start). decode_ms spans
  // unpack + decrypt + logical-row selection.
  double key_ms = 0, selector_ms = 0, pack_ms = 0, query_ms = 0, s2r_ms = 0, unpack_ms = 0,
         decrypt_ms = 0, decode_ms = 0;
  int64_t send_start_ns = 0, send_end_ns = 0, recv_start_ns = 0, recv_end_ns = 0;

 private:
  std::vector<int> group_targets_;
  std::vector<uint64_t> selector_;
};

}  // namespace palette_e2e
