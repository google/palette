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

// LUT precombination, baseline kernels and dispatch.
#include "padc/padc.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "kernels.hpp"

namespace padc {
namespace {

using detail::KernelArgs;
using detail::RowFn;

inline uint16_t load_u16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, sizeof v);
  return v;
}

// Group tables: entry v of group i = left-to-right float sum of the codes the
// group's bits encode (codes beyond MSUB contribute nothing; table entries for
// those high bits replicate the low ones so any GB-bit extraction is valid).
void build_group_tables(const float* lut, uint64_t msub, uint64_t nbits, uint64_t codes_per_group,
                        uint32_t ts, float* out) {
  const uint64_t c = uint64_t{1} << nbits;
  const uint64_t groups = (msub + codes_per_group - 1) / codes_per_group;
  for (uint64_t i = 0; i < groups; ++i) {
    const uint64_t s0 = i * codes_per_group;
    const uint64_t n = std::min(codes_per_group, msub - s0);
    float* t = out + i * ts;
    const float* l0 = lut + s0 * c;
    for (uint64_t v = 0; v < c; ++v) t[v] = l0[v];
    for (uint64_t u = 1; u < n; ++u) {
      const uint64_t span = uint64_t{1} << (u * nbits);
      const float* lu = lut + (s0 + u) * c;
      for (uint64_t code = c; code-- > 0;) {  // code 0 last: it overwrites the prefix in place
        const float add = lu[code];
        float* dst = t + code * span;
        for (uint64_t v = 0; v < span; ++v) dst[v] = t[v] + add;
      }
    }
    const uint64_t filled = uint64_t{1} << (n * nbits);
    for (uint64_t v = filled; v < ts; ++v) t[v] = t[v & (filled - 1)];
  }
}

bool avx2_runtime() {
#if defined(__x86_64__) || defined(__i386__)
  static const bool ok = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("bmi2");
  }();
  return ok;
#else
  return false;
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Baseline kernels. Every group-table kernel (these and the AVX2 gathers) sums
// a slot's groups strictly in order starting from 0.0f, one add chain per
// slot, interleaving independent slots for ILP. Consequences: all group-table
// kernels are bit-identical to each other, and when a group is a single code
// (NBITS 5..8) they are bit-identical to the sequential float32 reference.
// SLP vectorisation is disabled for them: GCC would otherwise pack the
// independent scalar chains into one xmm and serialise the adds.
#define PADC_NO_SLP __attribute__((optimize("no-tree-slp-vectorize")))


namespace detail {
namespace {

// GBC != 0: compile-time group width. Four slots interleaved.
template <uint32_t GBC>
PADC_NO_SLP void scalar_generic_rows(const KernelArgs& a, const uint8_t* row, uint64_t n,
                                     float* out) {
  const uint32_t gb = GBC ? GBC : a.GB;
  const uint32_t mask = (1u << gb) - 1u;
  const uint32_t ts = 1u << gb;
  const float* T = a.T;
  const uint64_t G = a.G, W = a.W;
  auto ext = [&](uint64_t bit) {
    return (static_cast<uint32_t>(load_u16(row + (bit >> 3))) >> (bit & 7)) & mask;
  };
  for (uint64_t j = 0; j < n; j += 4) {
    // Missing lanes of a final partial group repeat slot n - 1 (same result).
    const uint64_t j1 = j + 1 < n ? j + 1 : n - 1;
    const uint64_t j2 = j + 2 < n ? j + 2 : n - 1;
    const uint64_t j3 = j + 3 < n ? j + 3 : n - 1;
    uint64_t b0 = j * W, b1 = j1 * W, b2 = j2 * W, b3 = j3 * W;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (uint64_t i = 0; i < G; ++i) {
      const float* t = T + i * ts;
      s0 += t[ext(b0)];
      s1 += t[ext(b1)];
      s2 += t[ext(b2)];
      s3 += t[ext(b3)];
      b0 += gb;
      b1 += gb;
      b2 += gb;
      b3 += gb;
    }
    out[j] = s0;
    out[j1] = s1;
    out[j2] = s2;
    out[j3] = s3;
  }
}

// Byte groups on byte-aligned slots: group i is payload byte i of the slot.
// L slots interleaved (L independent chains, 8-byte loads, codes shifted out
// of 64-bit words). SPAN != 0 is a compile-time span length (fully unrolled).
template <uint64_t SPAN, int L>
PADC_NO_SLP inline void byte_lanes(const float* T, const uint8_t* const p[], uint64_t c0,
                                   uint64_t c1, float acc[]) {
  const uint64_t len = SPAN != 0 ? SPAN : c1 - c0;
  const float* t = T + c0 * 256;
  const uint8_t* q[L];
  float a[L];
#pragma GCC unroll 8
  for (int k = 0; k < L; ++k) {
    q[k] = p[k] + c0;
    a[k] = acc[k];
  }
  uint64_t i = 0;
#pragma GCC unroll 8
  for (; i + 8 <= len; i += 8) {
    uint64_t x[L];
#pragma GCC unroll 8
    for (int k = 0; k < L; ++k) std::memcpy(&x[k], q[k] + i, 8);
    const float* tt = t + i * 256;
#pragma GCC unroll 8
    for (int b = 0; b < 8; ++b) {
#pragma GCC unroll 8
      for (int k = 0; k < L; ++k) a[k] += tt[b * 256 + ((x[k] >> (8 * b)) & 0xFF)];
    }
  }
  for (; i < len; ++i) {
    const float* tb = t + i * 256;
#pragma GCC unroll 8
    for (int k = 0; k < L; ++k) a[k] += tb[q[k][i]];
  }
#pragma GCC unroll 8
  for (int k = 0; k < L; ++k) acc[k] = a[k];
}

constexpr int kByteLanes = 4;  // generic widths (fixed widths use oct_span)

// Slots [t0, t1) over payload bytes [c0, c1); partial sums parked between
// chunks (first: start from 0; last: write scores).
template <uint64_t SPAN>
PADC_NO_SLP void byte_tile(const float* T, const uint8_t* row, uint64_t sb, uint64_t t0, uint64_t t1,
                           uint64_t c0, uint64_t c1, bool first, bool last, float* park,
                           float* out) {
  constexpr int L = kByteLanes;
  for (uint64_t j = t0; j < t1; j += L) {
    uint64_t idx[L];
    const uint8_t* p[L];
    float acc[L];
    for (int k = 0; k < L; ++k) {
      // Missing lanes of a final partial group repeat slot t1 - 1 (same result).
      idx[k] = j + k < t1 ? j + k : t1 - 1;
      p[k] = row + idx[k] * sb;
      acc[k] = first ? 0.f : park[idx[k] - t0];
    }
    byte_lanes<SPAN, L>(T, p, c0, c1, acc);
    if (last) {
      for (int k = 0; k < L; ++k) out[idx[k]] = acc[k];
    } else {
      for (int k = 0; k < L; ++k) park[idx[k] - t0] = acc[k];
    }
  }
}

// Fixed slot widths (SB compile-time): eight slots interleaved, every load is
// base + constant, so the eight 32-bit code words, the table pointer and the
// accumulators all stay in registers. Payload bytes [C0, C1) per pass.
template <uint64_t SB, uint64_t C0, uint64_t C1>
PADC_NO_SLP inline void oct_span(const float* T, const uint8_t* base, float acc[8]) {
  float a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
  float a4 = acc[4], a5 = acc[5], a6 = acc[6], a7 = acc[7];
  auto ld = [base](uint64_t off) {
    uint32_t v;
    std::memcpy(&v, base + off, 4);
    return v;
  };
#pragma GCC unroll 64
  for (uint64_t i = C0; i + 4 <= C1; i += 4) {
    const uint32_t x0 = ld(0 * SB + i), x1 = ld(1 * SB + i), x2 = ld(2 * SB + i);
    const uint32_t x3 = ld(3 * SB + i), x4 = ld(4 * SB + i), x5 = ld(5 * SB + i);
    const uint32_t x6 = ld(6 * SB + i), x7 = ld(7 * SB + i);
#pragma GCC unroll 4
    for (int b = 0; b < 4; ++b) {
      const float* tb = T + (i + b) * 256;
      a0 += tb[(x0 >> (8 * b)) & 0xFF];
      a1 += tb[(x1 >> (8 * b)) & 0xFF];
      a2 += tb[(x2 >> (8 * b)) & 0xFF];
      a3 += tb[(x3 >> (8 * b)) & 0xFF];
      a4 += tb[(x4 >> (8 * b)) & 0xFF];
      a5 += tb[(x5 >> (8 * b)) & 0xFF];
      a6 += tb[(x6 >> (8 * b)) & 0xFF];
      a7 += tb[(x7 >> (8 * b)) & 0xFF];
    }
  }
#pragma GCC unroll 4
  for (uint64_t i = C0 + (C1 - C0) / 4 * 4; i < C1; ++i) {
    const float* tb = T + i * 256;
    a0 += tb[base[0 * SB + i]];
    a1 += tb[base[1 * SB + i]];
    a2 += tb[base[2 * SB + i]];
    a3 += tb[base[3 * SB + i]];
    a4 += tb[base[4 * SB + i]];
    a5 += tb[base[5 * SB + i]];
    a6 += tb[base[6 * SB + i]];
    a7 += tb[base[7 * SB + i]];
  }
  acc[0] = a0;
  acc[1] = a1;
  acc[2] = a2;
  acc[3] = a3;
  acc[4] = a4;
  acc[5] = a5;
  acc[6] = a6;
  acc[7] = a7;
}

// One chunk pass over 8-slot groups [g0, g1) (slot index = 8 * group).
template <uint64_t SB, uint64_t CH, uint64_t C>
PADC_NO_SLP void oct_pass(const float* T, const uint8_t* row, uint64_t j0, uint64_t j1, uint64_t t0,
                          float* park, float* out) {
  constexpr uint64_t C0 = C * CH;
  constexpr uint64_t C1 = C0 + CH < SB ? C0 + CH : SB;
  constexpr bool first = C0 == 0, last = C1 == SB;
  for (uint64_t j = j0; j < j1; j += 8) {
    float acc[8];
    for (int k = 0; k < 8; ++k) acc[k] = first ? 0.f : park[j - t0 + k];
    oct_span<SB, C0, C1>(T, row + j * SB, acc);
    float* dst = last ? out + j : park + (j - t0);
    for (int k = 0; k < 8; ++k) dst[k] = acc[k];
  }
}

template <uint64_t SB, uint64_t CH, std::size_t... C>
inline void oct_chunks(const float* T, const uint8_t* row, uint64_t j0, uint64_t j1, uint64_t t0,
                       float* park, float* out, std::index_sequence<C...>) {
  (oct_pass<SB, CH, C>(T, row, j0, j1, t0, park, out), ...);
}

template <uint64_t SB>
void byte_row_fixed(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out) {
  // 24-byte chunks (24 KiB of tables) once the tables exceed L1d (Zen 3:
  // 24/32 equal, 16 and unchunked 48/96 slower).
  constexpr uint64_t CH = SB > 32 ? 24 : SB;
  constexpr std::size_t NCH = (SB + CH - 1) / CH;
  using Seq = std::make_index_sequence<NCH>;
  const uint64_t tile = NCH > 1 ? a.tile_blocks * 8 : ~uint64_t{0} / 2;
  const uint64_t full = n / 8 * 8;
  for (uint64_t t0 = 0; t0 < full; t0 += tile) {
    const uint64_t t1 = t0 + tile < full ? t0 + tile : full;
    oct_chunks<SB, CH>(a.T, row, t0, t1, t0, a.acc, out, Seq{});
  }
  if (const uint64_t rem = n - full) {
    // Final partial group: same arithmetic on a zero-padded scratch copy.
    std::memcpy(a.tail, row + full * SB, rem * SB);
    float tmp[8];
    oct_chunks<SB, CH>(a.T, a.tail, 0, 8, 0, a.acc, tmp, Seq{});
    std::memcpy(out + full, tmp, rem * sizeof(float));
  }
}

}  // namespace

void scalar_generic_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out) {
  switch (a.GB) {
    case 5: return scalar_generic_rows<5>(a, row, n, out);
    case 6: return scalar_generic_rows<6>(a, row, n, out);
    case 7: return scalar_generic_rows<7>(a, row, n, out);
    case 8: return scalar_generic_rows<8>(a, row, n, out);
    default: return scalar_generic_rows<0>(a, row, n, out);
  }
}

// Tables larger than L1 are streamed in chunks of a.chunk_bytes payload bytes
// across a tile of slots.
void scalar_byte_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out) {
  switch (a.SB) {  // common slot widths: fully specialised kernels
#define PADC_FIXED(W) \
  case W: return byte_row_fixed<W>(a, row, n, out);
    PADC_FIXED(4) PADC_FIXED(8) PADC_FIXED(12) PADC_FIXED(16) PADC_FIXED(24) PADC_FIXED(32)
    PADC_FIXED(40) PADC_FIXED(48) PADC_FIXED(56) PADC_FIXED(64) PADC_FIXED(80) PADC_FIXED(96)
    PADC_FIXED(120) PADC_FIXED(128) PADC_FIXED(160) PADC_FIXED(192) PADC_FIXED(240)
    PADC_FIXED(256)
#undef PADC_FIXED
    default: break;
  }
  const float* T = a.T;
  const uint64_t sb = a.SB;
  const uint64_t chunk = a.chunk_bytes ? a.chunk_bytes : sb;
  const uint64_t tile = a.chunk_bytes ? a.tile_blocks * 8 : n;
  float* park = a.acc;  // >= tile floats
  for (uint64_t t0 = 0; t0 < n; t0 += tile) {
    const uint64_t t1 = t0 + tile < n ? t0 + tile : n;
    for (uint64_t c0 = 0; c0 < sb; c0 += chunk) {
      const uint64_t c1 = c0 + chunk < sb ? c0 + chunk : sb;
      const bool first = c0 == 0, last = c1 == sb;
      switch (c1 - c0) {  // common spans get fully unrolled bodies
        case 16: byte_tile<16>(T, row, sb, t0, t1, c0, c1, first, last, park, out); break;
        case 24: byte_tile<24>(T, row, sb, t0, t1, c0, c1, first, last, park, out); break;
        case 32: byte_tile<32>(T, row, sb, t0, t1, c0, c1, first, last, park, out); break;
        case 48: byte_tile<48>(T, row, sb, t0, t1, c0, c1, first, last, park, out); break;
        default: byte_tile<0>(T, row, sb, t0, t1, c0, c1, first, last, park, out); break;
      }
    }
  }
}

}  // namespace detail

// ---------------------------------------------------------------------------
void Geometry::validate() const {
  if (P == 0 || H == 0 || MSUB == 0) throw std::invalid_argument("P, H and MSUB must be positive");
  if (NBITS < 1 || NBITS > 8) throw std::invalid_argument("NBITS must be in 1..8");
  if (ROW_BYTES != expected_row_bytes())
    throw std::invalid_argument("ROW_BYTES must equal ceil(H * MSUB * NBITS / 8)");
  if (P * H >= (uint64_t{1} << 40)) throw std::invalid_argument("P * H too large");
  if (K != 0) throw std::invalid_argument("K must be 0 (the scorer keeps no top-k)");
}

// ---------------------------------------------------------------------------
const char* kernel_name(Kernel k) {
  switch (k) {
    case Kernel::kAuto: return "auto";
    case Kernel::kScalarGeneric: return "scalar-generic";
    case Kernel::kScalarByte: return "scalar-byte";
    case Kernel::kAvx2Gather: return "avx2-gather";
    case Kernel::kAvx2Shuf: return "avx2-shuf";
  }
  return "?";
}

bool cpu_has_avx2() { return detail::avx2_compiled() && avx2_runtime(); }

static bool byte_groups(const Geometry& g) {
  return g.byte_aligned() && (g.NBITS == 1 || g.NBITS == 2 || g.NBITS == 4 || g.NBITS == 8);
}

bool kernel_supported(Kernel k, const Geometry& g) {
  switch (k) {
    case Kernel::kAuto:
    case Kernel::kScalarGeneric: return true;
    case Kernel::kScalarByte: return byte_groups(g);
    case Kernel::kAvx2Gather: return cpu_has_avx2() && g.byte_aligned();
    case Kernel::kAvx2Shuf: return cpu_has_avx2() && byte_groups(g) && g.NBITS <= 4;
  }
  return false;
}

Kernel choose_kernel(const Geometry& g) {
  // Measured on Zen 3 (EPYC 7B13): pshufb byte planes beat vpermps and
  // gathers for NBITS <= 4; AVX2 gathers (~10 cycles per 8 lanes) lose to
  // scalar loads for byte tables, so NBITS 8 stays scalar.
  if (kernel_supported(Kernel::kAvx2Shuf, g)) return Kernel::kAvx2Shuf;
  if (kernel_supported(Kernel::kScalarByte, g)) return Kernel::kScalarByte;
  if (kernel_supported(Kernel::kAvx2Gather, g)) return Kernel::kAvx2Gather;
  return Kernel::kScalarGeneric;
}

// ---------------------------------------------------------------------------
struct Scorer::Impl {
  KernelArgs args;
  RowFn row_fn = nullptr;
  uint64_t codes_per_group = 1;
  bool tables_alias_lut = false;  // T points into the caller's LUT
  AlignedArray<float> tables;
  AlignedArray<float> acc;
  AlignedArray<uint8_t> tail;
  AlignedArray<uint8_t> planes;
};

Scorer::Scorer(const Geometry& g, Kernel kernel)
    : g_(g), kernel_(kernel), impl_(std::make_unique<Impl>()) {
  g_.validate();
  if (kernel_ == Kernel::kAuto) kernel_ = choose_kernel(g_);
  if (!kernel_supported(kernel_, g_))
    throw std::invalid_argument(std::string("kernel ") + kernel_name(kernel_) +
                                " unsupported for this geometry/CPU");

  Impl& m = *impl_;
  KernelArgs& a = m.args;
  a.MSUB = g_.MSUB;
  a.NBITS = g_.NBITS;
  a.W = g_.slot_bits();
  a.SB = g_.byte_aligned() ? g_.slot_bytes() : 0;
  const uint64_t group_bits = kernel_ == Kernel::kAvx2Shuf ? 4 : 8;  // nibble or byte groups
  m.codes_per_group = std::max<uint64_t>(1, group_bits / g_.NBITS);
  // Slots shorter than a group (e.g. MSUB=3, NBITS=1) use one group per slot.
  m.codes_per_group = std::min(m.codes_per_group, g_.MSUB);
  a.GB = static_cast<uint32_t>(m.codes_per_group * g_.NBITS);
  a.TS = 1u << a.GB;
  a.G = (g_.MSUB + m.codes_per_group - 1) / m.codes_per_group;
  // NBITS 8 byte groups and NBITS 4 nibble groups are the LUT itself.
  m.tables_alias_lut = (m.codes_per_group == 1);
  if (!m.tables_alias_lut) m.tables.reset(a.G * a.TS);

  switch (kernel_) {
    case Kernel::kScalarGeneric: m.row_fn = detail::scalar_generic_row; break;
    case Kernel::kScalarByte: m.row_fn = detail::scalar_byte_row; break;
    case Kernel::kAvx2Gather:
      m.row_fn = byte_groups(g_) ? detail::avx2_gather_byte_row : detail::avx2_gather_bits_row;
      break;
    case Kernel::kAvx2Shuf: m.row_fn = detail::avx2_shuf_row; break;
    case Kernel::kAuto: break;
  }

  // Cache blocking for byte-group tables (1 KiB per payload byte): tables that
  // do not stay in the 32 KiB L1d are streamed in chunks across a tile of
  // slots (tuned on Zen 3: scalar 32-byte chunks / 2048-slot tiles, gather
  // 16-byte chunks / 512-slot tiles).
  const bool gather = kernel_ == Kernel::kAvx2Gather;
  const uint64_t table_bytes = a.G * a.TS * 4;
  // Chunks are a multiple of the kernel's step (gather 16-byte windows, scalar 8 bytes).
  const uint64_t chunk = table_bytes > (gather ? 24 : 32) * 1024 ? (gather ? 16 : 32) : 0;
  a.chunk_bytes = (chunk != 0 && a.SB > chunk) ? chunk : 0;
  const uint64_t tile_slots = gather ? 512 : 2048;
  a.tile_blocks = std::max<uint64_t>(1, tile_slots / 8);
  // Tile accumulators, or the transposed-dword scratch of the bit-group kernel.
  m.acc.reset(std::max<uint64_t>(a.tile_blocks * 32, ((a.SB + 15) / 16 * 4 + 1) * 8));
  a.acc = m.acc.data();
  const uint64_t slot_bytes_ceil = (g_.slot_bits() + 7) / 8;
  m.tail.reset(32 * slot_bytes_ceil + 128);
  a.tail = m.tail.data();
  if (kernel_ == Kernel::kAvx2Shuf) {
    m.planes.reset(a.G * 128);
    a.planes = m.planes.data();
  }

  scores_.reset(g_.P * g_.H + 64);
}

Scorer::~Scorer() = default;

const char* Scorer::isa() const {
  switch (kernel_) {
    case Kernel::kAvx2Gather:
    case Kernel::kAvx2Shuf: return "avx2";
    default: return "scalar";
  }
}

void Scorer::prepare(const float* lut) {
  Impl& m = *impl_;
  KernelArgs& a = m.args;
  if (m.tables_alias_lut) {
    a.T = lut;
  } else {
    build_group_tables(lut, g_.MSUB, g_.NBITS, m.codes_per_group, a.TS, m.tables.data());
    a.T = m.tables.data();
  }
  if (kernel_ == Kernel::kAvx2Shuf) {
    // Byte planes: plane b of group i = byte b of each of the 16 float entries,
    // duplicated into both 16-byte lanes (128 bytes per group).
    uint8_t* pl = m.planes.data();
    for (uint64_t i = 0; i < a.G; ++i) {
      uint8_t bytes[64];
      std::memcpy(bytes, a.T + i * 16, 64);
      for (int b = 0; b < 4; ++b)
        for (int v = 0; v < 16; ++v) {
          pl[i * 128 + b * 32 + v] = bytes[v * 4 + b];
          pl[i * 128 + b * 32 + 16 + v] = bytes[v * 4 + b];
        }
    }
  }
}

void Scorer::score(const uint8_t* rows, const uint64_t* valid) {
  Impl& m = *impl_;
  const uint64_t H = g_.H;
  // Byte-aligned rows are contiguous slot arrays (ROW_BYTES = H * SB), so a run
  // of full rows is scored as one stretch: fewer partial blocks and tiles.
  const bool merge = g_.byte_aligned();
  for (uint64_t p = 0; p < g_.P;) {
    uint64_t n = std::min(valid[p], H);
    uint64_t run = 1;
    if (merge && n == H)
      while (p + run < g_.P && valid[p + run] >= H) ++run;
    n += (run - 1) * H;
    float* out = scores_.data() + p * H;
    if (n != 0) m.row_fn(m.args, rows + p * g_.ROW_BYTES, n, out);
    p += run;
  }
}

// ---------------------------------------------------------------------------
void reference_scores(const Geometry& g, const float* lut, const uint8_t* rows,
                      const uint64_t* valid, float* out) {
  const uint64_t c = uint64_t{1} << g.NBITS;
  for (uint64_t p = 0; p < g.P; ++p) {
    const uint8_t* row = rows + p * g.ROW_BYTES;
    for (uint64_t j = 0; j < std::min(valid[p], g.H); ++j) {
      float s = 0.f;
      for (uint64_t sub = 0; sub < g.MSUB; ++sub) {
        uint64_t code = 0;
        for (uint64_t b = 0; b < g.NBITS; ++b) {
          const uint64_t bit = (j * g.MSUB + sub) * g.NBITS + b;
          code |= static_cast<uint64_t>((row[bit >> 3] >> (bit & 7)) & 1u) << b;
        }
        s += lut[sub * c + code];
      }
      out[p * g.H + j] = s;
    }
  }
}

}  // namespace padc
