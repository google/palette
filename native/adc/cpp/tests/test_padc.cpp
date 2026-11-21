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

// Unit tests: every kernel vs the bit-by-bit reference over a geometry matrix.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "padc/padc.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, ...)                                       \
  do {                                                         \
    ++g_checks;                                                \
    if (!(cond)) {                                             \
      ++g_failures;                                            \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                       \
      std::fputc('\n', stderr);                                \
    }                                                          \
  } while (0)

enum class LutKind { kRandom, kSmallInts };

struct Case {
  padc::Geometry g;
  std::vector<uint64_t> valid;
  std::vector<float> lut;
  padc::AlignedArray<uint8_t> rows;
  std::string name;
};

Case make_case(uint64_t P, uint64_t H, uint64_t msub, uint64_t nbits, int valid_kind, LutKind lk,
               uint32_t seed, bool dup_slots = false) {
  std::mt19937_64 rng(seed);
  Case c;
  c.g = padc::Geometry{P, H, msub, nbits, 0, 0};
  c.g.ROW_BYTES = c.g.expected_row_bytes();
  c.valid.resize(P);
  for (uint64_t p = 0; p < P; ++p) {
    switch (valid_kind) {
      case 0: c.valid[p] = H; break;                          // full
      case 1: c.valid[p] = rng() % (H + 1); break;            // random, may be 0
      case 2: c.valid[p] = p == 0 ? 0 : H - (p % 2); break;   // empty first row
      default: c.valid[p] = std::min<uint64_t>(H, 1 + p); break;
    }
  }
  c.lut.resize(c.g.lut_floats());
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (float& v : c.lut) v = lk == LutKind::kRandom ? u(rng) : float(int(rng() % 4));
  c.rows.reset(P * c.g.ROW_BYTES, padc::kRowPad);
  for (uint64_t i = 0; i < P * c.g.ROW_BYTES; ++i) c.rows[i] = uint8_t(rng());
  if (dup_slots && c.g.byte_aligned()) {
    // Copy slot 0 of row 0 over a scattered set of slots in every row (exact ties).
    const uint64_t sb = c.g.slot_bytes();
    for (uint64_t p = 0; p < P; ++p)
      for (uint64_t j = 0; j < H; j += 3)
        std::memcpy(&c.rows[p * c.g.ROW_BYTES + j * sb], &c.rows[0], sb);
  }
  char buf[160];
  std::snprintf(buf, sizeof buf, "P=%llu H=%llu MSUB=%llu NBITS=%llu valid=%d lut=%d%s",
                (unsigned long long)P, (unsigned long long)H, (unsigned long long)msub,
                (unsigned long long)nbits, valid_kind, int(lk), dup_slots ? " dup" : "");
  c.name = buf;
  return c;
}

void run_case(const Case& c) {
  const padc::Geometry& g = c.g;
  std::vector<float> ref(g.P * g.H, 0.f);
  padc::reference_scores(g, c.lut.data(), c.rows.data(), c.valid.data(), ref.data());
  double lut_abs = 0;
  for (uint64_t s = 0; s < g.MSUB; ++s) {
    float m = 0;
    for (uint64_t v = 0; v < (uint64_t{1} << g.NBITS); ++v)
      m = std::max(m, std::fabs(c.lut[(s << g.NBITS) + v]));
    lut_abs += m;
  }
  const double tol = 1e-6 * lut_abs + 1e-7;

  std::vector<float> group_scores;  // bit-identity across group-table kernels
  for (padc::Kernel k : {padc::Kernel::kScalarGeneric, padc::Kernel::kScalarByte,
                         padc::Kernel::kAvx2Gather, padc::Kernel::kAvx2Shuf, padc::Kernel::kAuto}) {
    if (!padc::kernel_supported(k, g)) continue;
    padc::Scorer sc(g, k);
    sc.prepare(c.lut.data());
    std::vector<float> first;
    for (int rep = 0; rep < 2; ++rep) {  // re-running must give identical results
      sc.score(c.rows.data(), c.valid.data());
      const float* s = sc.slot_scores();
      std::vector<float> mine;
      for (uint64_t p = 0; p < g.P; ++p)
        for (uint64_t j = 0; j < c.valid[p]; ++j) mine.push_back(s[p * g.H + j]);
      if (rep == 0) {
        first = mine;
      } else {
        CHECK(std::memcmp(first.data(), mine.data(), mine.size() * 4) == 0,
              "%s kernel=%s re-run changed scores", c.name.c_str(), padc::kernel_name(sc.kernel()));
      }
      double max_err = 0;
      for (uint64_t p = 0; p < g.P; ++p)
        for (uint64_t j = 0; j < c.valid[p]; ++j)
          max_err = std::max(max_err, std::fabs(double(s[p * g.H + j]) - ref[p * g.H + j]));
      CHECK(max_err <= tol, "%s kernel=%s max_err=%g tol=%g", c.name.c_str(),
            padc::kernel_name(sc.kernel()), max_err, tol);
      // Group-table kernels sum codes sequentially: with one code per group
      // (NBITS >= 5) they must be bit-identical to the sequential reference.
      const bool group_kernel = sc.kernel() == padc::Kernel::kScalarGeneric ||
                                sc.kernel() == padc::Kernel::kScalarByte ||
                                sc.kernel() == padc::Kernel::kAvx2Gather;
      if (group_kernel && g.NBITS >= 5)
        CHECK(max_err == 0.0, "%s kernel=%s not bit-identical to reference (%g)", c.name.c_str(),
              padc::kernel_name(sc.kernel()), max_err);
    }
    if (k == padc::Kernel::kScalarGeneric || k == padc::Kernel::kScalarByte ||
        k == padc::Kernel::kAvx2Gather) {
      if (group_scores.empty()) {
        group_scores = first;
      } else {
        CHECK(std::memcmp(group_scores.data(), first.data(), first.size() * 4) == 0,
              "%s kernel=%s not bit-identical to scalar-generic", c.name.c_str(),
              padc::kernel_name(k));
      }
    }
  }
}

void test_f16_conversion() {
  CHECK(padc::f16_to_f32(0x0000) == 0.0f && !std::signbit(padc::f16_to_f32(0x0000)), "f16 +0");
  CHECK(padc::f16_to_f32(0x8000) == 0.0f && std::signbit(padc::f16_to_f32(0x8000)), "f16 -0");
  CHECK(padc::f16_to_f32(0x3c00) == 1.0f, "f16 1.0");
  CHECK(padc::f16_to_f32(0xc000) == -2.0f, "f16 -2.0");
  CHECK(padc::f16_to_f32(0x0400) == std::ldexp(1.0f, -14), "f16 min normal");
  CHECK(padc::f16_to_f32(0x0001) == std::ldexp(1.0f, -24), "f16 min subnormal");
}

// The scorer keeps no top-k: a non-zero K is rejected.
void test_rejects_topk() {
  padc::Geometry g{1, 8, 8, 8, 1, 64};
  bool threw = false;
  try {
    padc::Scorer sc(g);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw, "K != 0 accepted");
}

}  // namespace

int main() {
  std::printf("avx2 available: %s\n", padc::cpu_has_avx2() ? "yes" : "no");
  test_f16_conversion();
  test_rejects_topk();
  uint32_t seed = 1;
  int cases = 0;
  const uint64_t msubs_small[] = {1, 3, 8, 12, 16, 24};
  for (uint64_t nbits = 1; nbits <= 8; ++nbits) {
    std::vector<uint64_t> msubs(std::begin(msubs_small), std::end(msubs_small));
    for (uint64_t m : {32, 48, 64, 96, 192, 384}) msubs.push_back(m);
    for (uint64_t msub : msubs) {
      if (msub * nbits > 4096) continue;
      for (uint64_t H : {1, 7, 8, 13, 64, 515}) {
        for (uint64_t P : {1, 2, 5}) {
          if (H * P * msub * nbits > (uint64_t{1} << 22)) continue;
          run_case(make_case(P, H, msub, nbits, int(seed % 4), LutKind::kRandom, seed));
          ++seed;
          ++cases;
        }
      }
    }
  }
  // Exact ties: small-integer LUTs (order-independent sums) and duplicated slots.
  for (uint64_t nbits : {1, 2, 3, 4, 8}) {
    for (uint64_t msub : {8, 16, 48, 96}) {
      run_case(make_case(3, 129, msub, nbits, 0, LutKind::kSmallInts, seed++));
      run_case(make_case(4, 77, msub, nbits, 1, LutKind::kRandom, seed++, /*dup=*/true));
      run_case(make_case(38, 21, msub, nbits, 1, LutKind::kSmallInts, seed++, true));
      cases += 3;
    }
  }
  // Large rows / thousands of slots, chunked byte-gather path (tables > 24 KiB).
  for (uint64_t nbits : {1, 2, 4, 8}) {
    const uint64_t msub = 384 / nbits;
    run_case(make_case(2, 2474, msub, nbits, 0, LutKind::kRandom, seed++));
    run_case(make_case(38, 85, 768 / nbits, nbits, 1, LutKind::kRandom, seed++));
    cases += 2;
  }
  // Few real slots per row.
  run_case(make_case(2, 5, 16, 2, 3, LutKind::kRandom, seed++));
  cases += 1;
  std::printf("%d cases, %d checks, %d failures\n", cases, g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
