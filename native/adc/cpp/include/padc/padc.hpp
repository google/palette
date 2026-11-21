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

// Native client-side ADC scorer for decrypted PIR rows (PALETTE contract).
//
// A query's P decrypted rows each hold H slots; a slot is MSUB product-quantizer
// codes of NBITS bits, LSB-first bit-packed (palette.pack.pack_cell).
// The scorer sums the per-query float32 LUT over each real slot and exposes
// every slot score at position p * H + j; callers deduplicate and select their
// own top-k.
//
// Work split:
//   Scorer::prepare(lut)  pre-request: precombines the LUT into per-byte (or
//                         per-nibble) group tables; reported as prep time.
//   Scorer::score(rows)   timed: unpack + accumulate; no allocations.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace padc {

inline constexpr const char* kVersion = "1.0.0";

// Convert an IEEE 754 binary16 (f16) bit pattern to f32 without loss.
inline float f16_to_f32(uint16_t bits) noexcept {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exp = static_cast<uint32_t>(bits >> 10) & 0x1fu;
  const uint32_t mant = static_cast<uint32_t>(bits & 0x03ffu);
  uint32_t f32_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      f32_bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 14u;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      f32_bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31) {
    f32_bits = sign | 0x7f800000u | (mant << 13);
  } else {
    f32_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

// Readable zero bytes after the last row of any buffer passed to Scorer::score
// (kernels load 16-byte windows that may run up to 15 bytes past a row).
inline constexpr std::size_t kRowPad = 64;

// 64-byte aligned, zero-initialised array (no value-initialisation cost later).
template <class T>
class AlignedArray {
 public:
  AlignedArray() = default;
  explicit AlignedArray(std::size_t n, std::size_t pad_bytes = 0) { reset(n, pad_bytes); }
  void reset(std::size_t n, std::size_t pad_bytes = 0) {
    std::size_t bytes = n * sizeof(T) + pad_bytes;
    bytes = (bytes + 63) / 64 * 64;
    if (bytes == 0) bytes = 64;
    void* p = std::aligned_alloc(64, bytes);
    if (p == nullptr) throw std::bad_alloc();
    std::memset(p, 0, bytes);
    ptr_.reset(static_cast<T*>(p));
    size_ = n;
  }
  T* data() { return ptr_.get(); }
  const T* data() const { return ptr_.get(); }
  std::size_t size() const { return size_; }
  T& operator[](std::size_t i) { return ptr_.get()[i]; }
  const T& operator[](std::size_t i) const { return ptr_.get()[i]; }

 private:
  struct Free {
    void operator()(T* p) const { std::free(p); }
  };
  std::unique_ptr<T, Free> ptr_;
  std::size_t size_ = 0;
};

struct Geometry {
  // K is reserved and must be 0: the scorer keeps no top-k (see header comment).
  uint64_t P = 0, H = 0, MSUB = 0, NBITS = 0, K = 0, ROW_BYTES = 0;
  uint64_t slot_bits() const { return MSUB * NBITS; }
  bool byte_aligned() const { return slot_bits() % 8 == 0; }
  uint64_t slot_bytes() const { return slot_bits() / 8; }  // valid if byte_aligned()
  uint64_t lut_floats() const { return MSUB << NBITS; }
  uint64_t expected_row_bytes() const { return (H * MSUB * NBITS + 7) / 8; }
  void validate() const;  // throws std::invalid_argument
};

enum class Kernel {
  kAuto,           // NBITS<=4 byte-aligned: avx2-shuf; else scalar-byte; else gather/generic
  kScalarGeneric,  // any NBITS / MSUB: per-group unpack from the bitstream (4 slots interleaved)
  kScalarByte,     // byte-aligned slots, NBITS in {1,2,4,8}: one lookup per payload byte
                   // (8 slots interleaved, fixed-width specialisations, L1 chunking)
  kAvx2Gather,     // byte-aligned slots, any NBITS: 8-slot AVX2 gathers
  kAvx2Shuf,       // byte-aligned slots, NBITS in {1,2,4}: pshufb byte-plane nibble LUTs
};

const char* kernel_name(Kernel k);
bool cpu_has_avx2();  // AVX2 + FMA + BMI2 at runtime (and compiled in)
bool kernel_supported(Kernel k, const Geometry& g);
Kernel choose_kernel(const Geometry& g);

class Scorer {
 public:
  explicit Scorer(const Geometry& g, Kernel kernel = Kernel::kAuto);
  ~Scorer();
  Scorer(const Scorer&) = delete;
  Scorer& operator=(const Scorer&) = delete;

  // Pre-request work: precombine `lut` (MSUB x 2^NBITS float32) into group
  // tables. `lut` must stay alive until the matching score() returns (NBITS 8
  // and the NBITS 4 nibble kernel read it in place).
  void prepare(const float* lut);

  // Timed work: score the first valid[p] slots of each of the P rows
  // (rows + p * ROW_BYTES, kRowPad readable bytes after the last row).
  void score(const uint8_t* rows, const uint64_t* valid);

  // Per-slot scores of the last score() call (p * H + j, real slots only);
  // valid until the next call.
  const float* slot_scores() const { return scores_.data(); }

  Kernel kernel() const { return kernel_; }
  const char* isa() const;  // "avx2" or "scalar"
  const Geometry& geometry() const { return g_; }

  struct Impl;

 private:
  Geometry g_;
  Kernel kernel_;
  std::unique_ptr<Impl> impl_;
  AlignedArray<float> scores_;
};

// Straightforward reference (bit-by-bit unpack, sequential float sum), for tests.
void reference_scores(const Geometry& g, const float* lut, const uint8_t* rows,
                      const uint64_t* valid, float* out /* P*H */);

}  // namespace padc
