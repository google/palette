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

// pal-inspire-client: single-round Palette client (client.h phases) over one
// unmodified pal-inspire-server (pir_hop.h round trip).
//
// The PIR helpers (Take, Check, Ms, Prng, SelectorSeed, PackCoeffsAppend, ...) are
// the backend's palette_workload.cc text before Run(), copied verbatim by
// overlay.py into harness_prefix.inc.
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "palette_e2e/client.h"
#include "palette_e2e/harness_prefix.inc"  // generated: backend harness helpers
#include "palette_e2e/pir_hop.h"

namespace palette_e2e {
namespace {

int Run1(int argc, char** argv) {
  const auto process_start = Clock::now();
  static const char* kUsage =
      "usage: pal-inspire-client --connect HOST:PORT --workload WORKLOAD.bin --client CLIENT.pal "
      "--log CLIENT.jsonl --warmups W --repeats R [--bundle-rows N]";
  const auto args = ParseFlags(argc, argv, kUsage,
                               {"connect", "workload", "client", "log", "warmups", "repeats"},
                               {"bundle-rows"});
  const size_t warmups = ParseCount(args.at("warmups"), kUsage),
               repeats = ParseCount(args.at("repeats"), kUsage);
  Check(repeats > 0, kUsage);
  Check(std::string(hwy::TargetName(HWY_STATIC_TARGET)) == "AVX2", "AVX2 backend required");
  const std::vector<int> cpus = ThreadCpus();

  const auto setup_begin = Clock::now();
  ClientFile file = LoadClient(args.at("client"));
  Hop hop(args.at("workload"), file.H * file.MSUB, BundleRowsFlag(args, kUsage));
  const PirSetup pir(hop.response_mask_bits);
  const Workload& w = hop.w;
  Client e2e(std::move(file), w.p, w.q, w.c, w.rows, w.targets);
  const double client_setup_ms = Ms(setup_begin);

  PinClient(cpus);
  std::ofstream log_out(args.at("log"), std::ios::out | std::ios::trunc);
  Check(bool(log_out), "Failed to open client log file");
  hop.conn = ConnectTcp(args.at("connect"));
  log_out << "{\"type\":\"setup\",\"protocol\":\"pal-inspire\",\"backend\":\"avx2\",\"P\":" << w.p
          << ",\"Q\":" << w.q << ",\"client_setup_ms\":" << client_setup_ms
          << StateFields(e2e.file().state_bytes) << hop.SetupFields() << e2e.SetupFields() << "}"
          << std::endl;

  auto target = [&](size_t color) { return e2e.Target(color); };
  for (size_t trial = 0; trial < warmups + w.q * repeats; ++trial) {
    const bool warmup = trial < warmups;
    const size_t qi = warmup ? trial % w.q : (trial - warmups) / repeats;
    const int rep = warmup ? -1 : int((trial - warmups) % repeats);
    // Client-local phases (query vector -> LUT -> route -> PIR targets), timed
    // separately from the protocol fields.
    const auto e2e_begin = Clock::now();
    e2e.Lut(qi);
    const auto e2e_lut_end = Clock::now();
    e2e.Route();
    const auto e2e_route_end = Clock::now();
    const double client_lut_seconds = std::chrono::duration<double>(e2e_lut_end - e2e_begin).count();
    const double client_route_seconds =
        std::chrono::duration<double>(e2e_route_end - e2e_lut_end).count();
    hop.RoundTrip(pir, process_start, target);
    e2e.Score(hop.logical);
    const double client_decode_ms = hop.decode_ms + e2e.DecodeSeconds() * 1000.0;
    const double client_adc_seconds = e2e.AdcSeconds();
    const double protocol_roundtrip_ms = hop.query_ms + hop.s2r_ms + client_decode_ms;
    const double client_e2e_seconds =
        client_lut_seconds + client_route_seconds + protocol_roundtrip_ms / 1000.0 + client_adc_seconds;
    const auto verify_begin = Clock::now();
    e2e.CheckRoute(qi, w.targets);
    e2e.CheckTopk();
    hop.Verify(target);
    const double client_verify_ms = Ms(verify_begin);
    const size_t up = hop.upload.size(), down = hop.download.size();
    log_out << "{\"type\":\"query\",\"protocol\":\"pal-inspire\",\"correct\":true,\"repeat_index\":"
            << trial << ",\"query_index\":" << qi << ",\"repeat\":" << rep
            << ",\"warmup\":" << (warmup ? "true" : "false")
            << ",\"send_start_ns\":" << hop.send_start_ns << ",\"send_end_ns\":" << hop.send_end_ns
            << ",\"recv_start_ns\":" << hop.recv_start_ns << ",\"recv_end_ns\":" << hop.recv_end_ns
            << ",\"client_send_to_receive_ms\":" << hop.s2r_ms << ",\"wire_upload_bytes\":" << up
            << ",\"wire_download_bytes\":" << down << ",\"logical_upload_bytes\":" << up
            << ",\"logical_download_bytes\":" << down << ",\"key_bundle_upload_bytes\":" << Hop::kKeyBytes
            << ",\"upload_bytes\":" << up << ",\"download_bytes\":" << down
            << ",\"total_communication_bytes\":" << up + down << ",\"client_query_ms\":" << hop.query_ms
            << ",\"client_decode_ms\":" << client_decode_ms
            << ",\"client_key_generation_ms\":" << hop.key_ms << ",\"client_selector_ms\":" << hop.selector_ms
            << ",\"client_request_pack_ms\":" << hop.pack_ms
            << ",\"client_response_unpack_ms\":" << hop.unpack_ms
            << ",\"client_decrypt_ms\":" << hop.decrypt_ms << ",\"client_verify_ms\":" << client_verify_ms
            << ",\"protocol_roundtrip_ms\":" << protocol_roundtrip_ms
            << e2e.QueryFields(client_lut_seconds, client_route_seconds, client_adc_seconds,
                               client_e2e_seconds)
            << "}" << std::endl;
  }
  return 0;
}

}  // namespace
}  // namespace palette_e2e

int main(int argc, char** argv) {
  try {
    return palette_e2e::Run1(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
