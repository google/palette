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

// AVX2 kernels (compiled with -mavx2 -mfma -mbmi2; dispatched at runtime).
//
// Every kernel works on blocks of 8 (32 for pshufb) consecutive slots of a
// byte-aligned row. Slot payloads are loaded as 16-byte windows and transposed
// so that one ymm holds the same dword of 8 slots; codes are then extracted
// with shifts/pshufb and looked up with gathers (byte and bit groups) or
// pshufb over byte planes (nibble groups). A partial final block is
// copied into a scratch buffer and run through the same code, so every slot of
// a row is computed with exactly the same arithmetic.
#include <cstring>

#include "kernels.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace padc::detail {

#if defined(__AVX2__)

bool avx2_compiled() { return true; }

namespace {

// x[w] lane L = dword w of the 16-byte window at p + L * sb (L = 0..7).
inline void load_t4(const uint8_t* p, uint64_t sb, __m256i x[4]) {
  auto ld = [](const uint8_t* q) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(q)); };
  const __m256i a0 = _mm256_inserti128_si256(_mm256_castsi128_si256(ld(p)), ld(p + 4 * sb), 1);
  const __m256i a1 = _mm256_inserti128_si256(_mm256_castsi128_si256(ld(p + sb)), ld(p + 5 * sb), 1);
  const __m256i a2 =
      _mm256_inserti128_si256(_mm256_castsi128_si256(ld(p + 2 * sb)), ld(p + 6 * sb), 1);
  const __m256i a3 =
      _mm256_inserti128_si256(_mm256_castsi128_si256(ld(p + 3 * sb)), ld(p + 7 * sb), 1);
  const __m256i t0 = _mm256_unpacklo_epi32(a0, a1);
  const __m256i t1 = _mm256_unpackhi_epi32(a0, a1);
  const __m256i t2 = _mm256_unpacklo_epi32(a2, a3);
  const __m256i t3 = _mm256_unpackhi_epi32(a2, a3);
  x[0] = _mm256_unpacklo_epi64(t0, t2);
  x[1] = _mm256_unpackhi_epi64(t0, t2);
  x[2] = _mm256_unpacklo_epi64(t1, t3);
  x[3] = _mm256_unpackhi_epi64(t1, t3);
}

// Runs `blocks(base, nblocks, out)` over full blocks of `bs` slots and the
// final partial block through the scratch tail buffer.
template <uint64_t BS, class Fn>
inline void run_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out, Fn&& blocks) {
  const uint64_t slot_bytes = a.SB;
  const uint64_t full = n / BS;
  if (full != 0) blocks(row, full, out);
  const uint64_t rem = n - full * BS;
  if (rem != 0) {
    std::memcpy(a.tail, row + full * BS * slot_bytes, rem * slot_bytes);
    alignas(32) float tmp[BS];
    blocks(a.tail, 1, tmp);
    std::memcpy(out + full * BS, tmp, rem * sizeof(float));
  }
}

// ---------------------------------------------------------------------------
// Byte groups (NBITS 1/2/4/8): group i = payload byte i, table T + 256 i. One
// add chain per 8-slot block in byte order (bit-identical to the scalar
// group-table kernels; for NBITS 8 to the sequential reference).
struct ByteGather {
  const float* T;
  __m256i m0, m1, m2;  // pshufb: byte k of each dword -> zero-extended dword
  __m256 acc;

  explicit ByteGather(const float* t) : T(t) {
    auto mk = [](int k) {
      const char z = static_cast<char>(0x80);
      return _mm256_setr_epi8(static_cast<char>(k), z, z, z, static_cast<char>(4 + k), z, z, z,
                              static_cast<char>(8 + k), z, z, z, static_cast<char>(12 + k), z, z,
                              z, static_cast<char>(k), z, z, z, static_cast<char>(4 + k), z, z, z,
                              static_cast<char>(8 + k), z, z, z, static_cast<char>(12 + k), z, z,
                              z);
    };
    m0 = mk(0);
    m1 = mk(1);
    m2 = mk(2);
  }
  // Bytes i0 .. i0 + nbytes - 1 (nbytes <= 4) held in dword lanes of x.
  inline void dword(__m256i x, uint64_t i0, int nbytes) {
    const float* t = T + i0 * 256;
    acc = _mm256_add_ps(acc, _mm256_i32gather_ps(t, _mm256_shuffle_epi8(x, m0), 4));
    if (nbytes > 1)
      acc = _mm256_add_ps(acc, _mm256_i32gather_ps(t + 256, _mm256_shuffle_epi8(x, m1), 4));
    if (nbytes > 2)
      acc = _mm256_add_ps(acc, _mm256_i32gather_ps(t + 512, _mm256_shuffle_epi8(x, m2), 4));
    if (nbytes > 3)
      acc = _mm256_add_ps(acc, _mm256_i32gather_ps(t + 768, _mm256_srli_epi32(x, 24), 4));
  }
  // Bytes [o, c1) of the 8 slots at p (o multiple of 4, c1 - o <= 16).
  inline void window(const uint8_t* p, uint64_t sb, uint64_t o, uint64_t c1) {
    __m256i x[4];
    load_t4(p + o, sb, x);
    if (o + 16 <= c1) {
      dword(x[0], o, 4);
      dword(x[1], o + 4, 4);
      dword(x[2], o + 8, 4);
      dword(x[3], o + 12, 4);
    } else {
      const int r = static_cast<int>(c1 - o);
      dword(x[0], o, r < 4 ? r : 4);
      if (r > 4) dword(x[1], o + 4, r - 4 < 4 ? r - 4 : 4);
      if (r > 8) dword(x[2], o + 8, r - 8 < 4 ? r - 8 : 4);
      if (r > 12) dword(x[3], o + 12, r - 12);
    }
  }
};

void gather_byte_blocks(const KernelArgs& a, const uint8_t* base, uint64_t nblocks, float* out) {
  const uint64_t sb = a.SB;
  ByteGather g(a.T);
  if (a.chunk_bytes == 0) {
    for (uint64_t blk = 0; blk < nblocks; ++blk) {
      const uint8_t* p = base + blk * 8 * sb;
      g.acc = _mm256_setzero_ps();
      for (uint64_t o = 0; o < sb; o += 16) g.window(p, sb, o, sb);
      _mm256_storeu_ps(out + blk * 8, g.acc);
    }
    return;
  }
  // Cache-blocked: stream chunk_bytes worth of tables across a tile of blocks.
  const uint64_t chunk = a.chunk_bytes;
  for (uint64_t tb = 0; tb < nblocks; tb += a.tile_blocks) {
    const uint64_t nb = nblocks - tb < a.tile_blocks ? nblocks - tb : a.tile_blocks;
    for (uint64_t c0 = 0; c0 < sb; c0 += chunk) {
      const uint64_t c1 = c0 + chunk < sb ? c0 + chunk : sb;
      const bool first = c0 == 0, last = c1 == sb;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint64_t blk = tb + b;
        const uint8_t* p = base + blk * 8 * sb;
        float* ap = a.acc + b * 8;
        g.acc = first ? _mm256_setzero_ps() : _mm256_load_ps(ap);
        for (uint64_t o = c0; o < c1; o += 16) g.window(p, sb, o, c1);
        if (last) {
          _mm256_storeu_ps(out + blk * 8, g.acc);
        } else {
          _mm256_store_ps(ap, g.acc);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Bit groups (NBITS 3/5/6/7, byte-aligned slots): groups may straddle dwords.
void gather_bits_blocks(const KernelArgs& a, const uint8_t* base, uint64_t nblocks, float* out) {
  const uint64_t sb = a.SB;
  const uint64_t nwin = (sb + 15) / 16;
  __m256i* X = reinterpret_cast<__m256i*>(a.acc);  // nwin * 4 + 1 transposed dwords
  X[nwin * 4] = _mm256_setzero_si256();
  const __m256i mask = _mm256_set1_epi32(static_cast<int>(a.TS - 1));
  const uint32_t gb = a.GB;
  const uint64_t G = a.G;
  for (uint64_t blk = 0; blk < nblocks; ++blk) {
    const uint8_t* p = base + blk * 8 * sb;
    for (uint64_t w = 0; w < nwin; ++w) load_t4(p + 16 * w, sb, X + 4 * w);
    __m256 acc = _mm256_setzero_ps();
    uint64_t bit = 0;
    for (uint64_t i = 0; i < G; ++i, bit += gb) {
      const uint64_t d = bit >> 5;
      const int sh = static_cast<int>(bit & 31);
      __m256i idx = _mm256_srl_epi32(X[d], _mm_cvtsi32_si128(sh));
      if (sh + static_cast<int>(gb) > 32)
        idx = _mm256_or_si256(idx, _mm256_sll_epi32(X[d + 1], _mm_cvtsi32_si128(32 - sh)));
      idx = _mm256_and_si256(idx, mask);
      acc = _mm256_add_ps(acc, _mm256_i32gather_ps(a.T + i * a.TS, idx, 4));
    }
    _mm256_storeu_ps(out + blk * 8, acc);
  }
}

// ---------------------------------------------------------------------------
// 32-slot byte transposition shared by the pshufb kernels. Given the dword
// vectors x0..x3 (x_g lane L = one dword of slot 8 g + L), returns y[j] =
// byte j of that dword for all 32 slots; byte b of y[j] <-> slot kSlotOfByte[b]
// = {0-3, 8-11, 16-19, 24-27, 4-7, 12-15, 20-23, 28-31}.

inline void transpose32(__m256i x0, __m256i x1, __m256i x2, __m256i x3, __m256i y[4]) {
  const __m256i bytesort = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0,
                                            4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  const __m256i z0 = _mm256_shuffle_epi8(x0, bytesort);
  const __m256i z1 = _mm256_shuffle_epi8(x1, bytesort);
  const __m256i z2 = _mm256_shuffle_epi8(x2, bytesort);
  const __m256i z3 = _mm256_shuffle_epi8(x3, bytesort);
  const __m256i u0 = _mm256_unpacklo_epi32(z0, z1), u1 = _mm256_unpackhi_epi32(z0, z1);
  const __m256i u2 = _mm256_unpacklo_epi32(z2, z3), u3 = _mm256_unpackhi_epi32(z2, z3);
  y[0] = _mm256_unpacklo_epi64(u0, u2);
  y[1] = _mm256_unpackhi_epi64(u0, u2);
  y[2] = _mm256_unpacklo_epi64(u1, u3);
  y[3] = _mm256_unpackhi_epi64(u1, u3);
}

// ---------------------------------------------------------------------------
// Exact pshufb kernel (NBITS 1/2/4): each 16-float nibble table is stored as
// four 16-byte planes (byte b of every entry); four pshufb look up the four
// bytes of 32 slots at once and three unpack levels reassemble the float32
// bit patterns exactly. With the kSlotOfByte order, reassembled vector q holds
// slots 8 q .. 8 q + 7 in natural order. Low/high nibbles accumulate into
// separate sets (shorter add chains): score = sum_low + sum_high.
// Planes are stored pre-broadcast (32 bytes, both lanes) so a plain load feeds
// pshufb without a broadcast uop competing for the shuffle pipes.
inline void plane_lookup(const uint8_t* t, __m256i idx, __m256 acc[4]) {
  auto ld = [](const uint8_t* q) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(q)); };
  const __m256i p0 = _mm256_shuffle_epi8(ld(t), idx);
  const __m256i p1 = _mm256_shuffle_epi8(ld(t + 32), idx);
  const __m256i p2 = _mm256_shuffle_epi8(ld(t + 64), idx);
  const __m256i p3 = _mm256_shuffle_epi8(ld(t + 96), idx);
  const __m256i l01 = _mm256_unpacklo_epi8(p0, p1), h01 = _mm256_unpackhi_epi8(p0, p1);
  const __m256i l23 = _mm256_unpacklo_epi8(p2, p3), h23 = _mm256_unpackhi_epi8(p2, p3);
  acc[0] = _mm256_add_ps(acc[0], _mm256_castsi256_ps(_mm256_unpacklo_epi16(l01, l23)));
  acc[1] = _mm256_add_ps(acc[1], _mm256_castsi256_ps(_mm256_unpackhi_epi16(l01, l23)));
  acc[2] = _mm256_add_ps(acc[2], _mm256_castsi256_ps(_mm256_unpacklo_epi16(h01, h23)));
  acc[3] = _mm256_add_ps(acc[3], _mm256_castsi256_ps(_mm256_unpackhi_epi16(h01, h23)));
}

void shuf_blocks(const KernelArgs& a, const uint8_t* base, uint64_t nblocks, float* out) {
  const uint64_t sb = a.SB;
  const uint8_t* planes = a.planes;
  const __m256i lo4 = _mm256_set1_epi8(0x0F);
  for (uint64_t blk = 0; blk < nblocks; ++blk) {
    const uint8_t* p = base + blk * 32 * sb;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps()};
    for (uint64_t o = 0; o < sb; o += 16) {
      // Phase 1: transpose the 16-byte window of 32 slots into ybuf[byte].
      alignas(32) __m256i ybuf[16];
      {
        __m256i x[4][4];
        for (int g = 0; g < 4; ++g) load_t4(p + g * 8 * sb + o, sb, x[g]);
        for (int w = 0; w < 4; ++w) transpose32(x[0][w], x[1][w], x[2][w], x[3][w], ybuf + 4 * w);
      }
      // Phase 2: two nibble lookups per byte, one add chain per 8 slots.
      const uint8_t* t = planes + o * 256;  // per byte: low nibble table, then high
      if (o + 16 <= sb) {
        for (int k = 0; k < 16; ++k) {
          const __m256i y = ybuf[k];
          plane_lookup(t + 256 * k, _mm256_and_si256(y, lo4), acc);
          plane_lookup(t + 256 * k + 128, _mm256_and_si256(_mm256_srli_epi16(y, 4), lo4), acc);
        }
      } else {
        const int nb = static_cast<int>(sb - o);
        for (int k = 0; k < nb; ++k) {
          const __m256i y = ybuf[k];
          plane_lookup(t + 256 * k, _mm256_and_si256(y, lo4), acc);
          plane_lookup(t + 256 * k + 128, _mm256_and_si256(_mm256_srli_epi16(y, 4), lo4), acc);
        }
      }
    }
    float* o32 = out + blk * 32;
    for (int q = 0; q < 4; ++q) _mm256_storeu_ps(o32 + 8 * q, acc[q]);
  }
}

}  // namespace

void avx2_gather_byte_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out) {
  run_row<8>(a, row, n, out,
             [&](const uint8_t* b, uint64_t nb, float* o) { gather_byte_blocks(a, b, nb, o); });
}
void avx2_gather_bits_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out) {
  run_row<8>(a, row, n, out,
             [&](const uint8_t* b, uint64_t nb, float* o) { gather_bits_blocks(a, b, nb, o); });
}
void avx2_shuf_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out) {
  run_row<32>(a, row, n, out,
              [&](const uint8_t* b, uint64_t nb, float* o) { shuf_blocks(a, b, nb, o); });
}
#else  // !__AVX2__

bool avx2_compiled() { return false; }
void avx2_gather_byte_row(const KernelArgs&, const uint8_t*, uint64_t, float*) {}
void avx2_gather_bits_row(const KernelArgs&, const uint8_t*, uint64_t, float*) {}
void avx2_shuf_row(const KernelArgs&, const uint8_t*, uint64_t, float*) {}

#endif

}  // namespace padc::detail
