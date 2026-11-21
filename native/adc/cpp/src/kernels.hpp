// Internal kernel interface shared by the baseline and AVX2 translation units.
#pragma once

#include <cstddef>
#include <cstdint>

namespace padc::detail {

// Group layout: a "group" is g consecutive codes (g * NBITS <= 8 bits) whose
// combined contribution is one precombined table entry. Group i of a slot
// covers bits [i * GB, i * GB + GB) of the slot's bit field.
struct KernelArgs {
  const float* T = nullptr;  // G tables of TS floats (group or nibble tables)
  uint64_t MSUB = 0, NBITS = 0;
  uint64_t W = 0;   // slot bits
  uint64_t SB = 0;  // slot bytes (byte-aligned slots only)
  uint64_t G = 0;   // groups per slot
  uint32_t GB = 0;  // bits per group
  uint32_t TS = 0;  // floats per group table (1 << GB)
  // Scratch owned by the scorer (no allocation in the timed loop).
  float* acc = nullptr;     // tile accumulators: tile_blocks * 4 * 8 floats
  uint8_t* tail = nullptr;  // >= 32 slots * SB + 64 bytes, zeroed
  uint64_t chunk_bytes = 0;  // group-table chunk (payload bytes; 16-multiple for gather, 8 scalar)
  uint64_t tile_blocks = 0;  // 8-slot blocks per tile
  // Byte-plane nibble tables for the exact pshufb kernel: G * 128 bytes; plane b
  // (32 bytes at 32 b) holds byte b of the 16 float entries in both lanes.
  const uint8_t* planes = nullptr;
};

using RowFn = void (*)(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out);

// Baseline (any x86-64).
void scalar_generic_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out);
void scalar_byte_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out);

// AVX2 + FMA + BMI2 (kernels_avx2.cpp); only called when cpu_has_avx2().
bool avx2_compiled();
void avx2_gather_byte_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out);
void avx2_gather_bits_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out);
void avx2_shuf_row(const KernelArgs& a, const uint8_t* row, uint64_t n, float* out);

}  // namespace padc::detail
