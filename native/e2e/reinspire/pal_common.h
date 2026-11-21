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

// Client primitives shared by pal-inspire-client (client.cc) and pal2-inspire-client
// (client2.cc): the client-file Reader with int8 dequantisation, the sequential
// float32 LUT / ADC math, colored routing over a CSR cell index, and PIR row
// decoding. Float contract (bit-exact with the Python references): float32, no FMA
// (-ffp-contract=off), every sum sequential from 0.0f in index order.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace palette_e2e {

constexpr uint64_t kCodewords = 256;  // NBITS = 8

using Scored = std::pair<float, uint64_t>;  // (score, slot position / cell / doc id)

// (score desc, id asc): a strict total order over distinct ids.
inline bool Better(const Scored& a, const Scored& b) {
  return a.first > b.first || (a.first == b.first && a.second < b.second);
}

// Reads a whole client file `path` after its 8-byte magic (little-endian x86-64
// host). Errors throw "<who>: ..." (e.g. "<who>: truncated <file> file: <what>").
class Reader {
 public:
  using State = std::vector<std::pair<std::string, uint64_t>>;

  Reader(const std::string& path, const char* magic, const char* who, const char* file)
      : who_(who), file_(file) {
    std::ifstream in(path, std::ios::binary);
    if (!in) Fail("cannot open " + file_ + " file " + path);
    data_.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (data_.size() < 8 || std::memcmp(data_.data(), magic, 8) != 0)
      Fail("bad " + file_ + " magic (want " + std::string(magic) + ")");
  }
  [[noreturn]] void Fail(const std::string& what) const { throw std::runtime_error(who_ + ": " + what); }
  // The uint64 header fields, in order; client-state accounting (Mark) starts after them.
  void Header(std::initializer_list<uint64_t*> fields) {
    for (uint64_t* v : fields) Bytes(v, 8);
    mark_ = off_;
  }
  template <class T>
  void Array(std::vector<T>* out, uint64_t n, const std::string& what) {
    if (n > (data_.size() - off_) / sizeof(T)) Fail("truncated " + file_ + " file: " + what);
    out->resize(n);
    Bytes(out->data(), n * sizeof(T));
  }
  // int8 (rows, cols) + float32 `<what>_scales` (rows): out[i][j] = scale[i] * q[i][j].
  std::vector<float> Int8Rows(uint64_t rows, uint64_t cols, const std::string& what) {
    std::vector<int8_t> q;
    std::vector<float> scales, out(rows * cols);
    Array(&q, rows * cols, what);
    Finite(&scales, rows, what + "_scales");
    for (uint64_t i = 0; i < rows; ++i)
      for (uint64_t j = 0; j < cols; ++j) out[i * cols + j] = scales[i] * static_cast<float>(q[i * cols + j]);
    return out;
  }
  // int8 (b, 256, dsub) codebook + float32 `<what>_means` (b, dsub) and `<what>_scales`
  // (b): out[s][k][j] = mean[s][j] + scale[s] * q[s][k][j].
  std::vector<float> Int8Codebook(uint64_t b, uint64_t dsub, const std::string& what) {
    std::vector<int8_t> q;
    std::vector<float> means, scales, out(b * kCodewords * dsub);
    Array(&q, out.size(), what);
    Finite(&means, b * dsub, what + "_means");
    Finite(&scales, b, what + "_scales");
    for (uint64_t s = 0; s < b; ++s)
      for (uint64_t k = 0; k < kCodewords; ++k)
        for (uint64_t j = 0; j < dsub; ++j) {
          const uint64_t i = (s * kCodewords + k) * dsub + j;
          out[i] = means[s * dsub + j] + scales[s] * static_cast<float>(q[i]);
        }
    return out;
  }
  void RequireFinite(const std::vector<float>& v, const std::string& what) const {
    for (float x : v)
      if (!std::isfinite(x)) Fail(what + " must be finite");
  }
  // Records the bytes read since the previous Mark (or the header) as client state `name`.
  void Mark(const char* name) {
    state_.emplace_back(name, off_ - mark_);
    mark_ = off_;
  }
  // Throws unless the whole file was read; returns the Mark()ed client state.
  State Finish() {
    if (off_ != data_.size()) Fail("trailing bytes in " + file_ + " file");
    return std::move(state_);
  }

 private:
  void Bytes(void* dst, size_t n) {
    if (n > data_.size() - off_) Fail("truncated " + file_ + " file");
    std::memcpy(dst, data_.data() + off_, n);
    off_ += n;
  }
  void Finite(std::vector<float>* out, uint64_t n, const std::string& what) {
    Array(out, n, what);
    RequireFinite(*out, what);
  }
  const std::string who_, file_;
  std::string data_;
  size_t off_ = 8, mark_ = 8;
  State state_;
};

// half[i] = 0.5f * sequential sum of codeword i's squared entries (L2 LUT term).
inline std::vector<float> HalfNorms(const std::vector<float>& book, uint64_t dsub) {
  std::vector<float> half(book.size() / dsub);
  for (size_t i = 0; i < half.size(); ++i) {
    float s = 0.0f;
    for (uint64_t j = 0; j < dsub; ++j) s += book[i * dsub + j] * book[i * dsub + j];
    half[i] = 0.5f * s;
  }
  return half;
}

// out[i] = <mat[i], v> for the `rows` rows of a row-major rows x cols matrix.
inline void RotateRows(const float* mat, uint64_t rows, uint64_t cols, const float* v, float* out) {
  for (uint64_t i = 0; i < rows; ++i) {
    const float* row = mat + i * cols;
    float acc = 0.0f;
    for (uint64_t j = 0; j < cols; ++j) acc += row[j] * v[j];
    out[i] = acc;
  }
}

// out[m][k] = <v_m, book[m][k]> (- half[m][k] unless `half` is empty), m < b.
inline void BuildLut(const float* v, const std::vector<float>& book, const std::vector<float>& half,
                     uint64_t b, uint64_t dsub, float* out) {
  for (uint64_t m = 0; m < b; ++m) {
    const float* vm = v + m * dsub;
    for (uint64_t k = 0; k < kCodewords; ++k) {
      const float* w = book.data() + (m * kCodewords + k) * dsub;
      float s = 0.0f;
      for (uint64_t j = 0; j < dsub; ++j) s += vm[j] * w[j];
      out[m * kCodewords + k] = half.empty() ? s : s - half[m * kCodewords + k];
    }
  }
}

inline float Adc(const float* lut, const uint8_t* code, uint64_t b) {
  float s = 0.0f;
  for (uint64_t m = 0; m < b; ++m) s += lut[m * kCodewords + code[m]];
  return s;
}

// JSON members `,"name":v` (leading comma).
inline void PutInts(std::string* s, std::initializer_list<std::pair<const char*, uint64_t>> fields) {
  for (const auto& [name, v] : fields) *s += ",\"" + std::string(name) + "\":" + std::to_string(v);
}

// Payload bytes [0, n) of a decrypted PIR row: byte 2i (2i + 1) = low (high) byte of
// coefficient i.
inline void UnpackRow(const uint64_t* words, uint64_t n, uint8_t* dst) {
  for (uint64_t i = 0; i < n / 2; ++i) {
    const uint16_t v = uint16_t(words[i]);
    std::memcpy(dst + 2 * i, &v, 2);
  }
  if (n % 2) dst[n - 1] = uint8_t(words[n / 2]);
}

// Cells grouped by color: CSR `start` / `cells` (ascending cell id within a color),
// and each cell's PIR `row` = its rank among its color's cells.
struct ColorIndex {
  std::vector<uint32_t> start, cells, row;

  ColorIndex() = default;
  ColorIndex(const std::vector<uint16_t>& color, size_t p)
      : start(p + 1, 0), cells(color.size()), row(color.size()) {
    for (uint16_t c : color) ++start[c + 1];
    for (size_t c = 0; c < p; ++c) start[c + 1] += start[c];
    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
    for (size_t k = 0; k < color.size(); ++k) {
      row[k] = fill[color[k]] - start[color[k]];
      cells[fill[color[k]]++] = uint32_t(k);
    }
  }
  uint32_t Count(size_t color) const { return start[color + 1] - start[color]; }

  // winner[c] = color c's best cell by scores `s` (ties -> smaller cell id); route =
  // the winners by (score desc, cell asc); `ranked` (p entries) is scratch.
  void Route(const float* s, uint32_t* winner, std::vector<Scored>* ranked, uint32_t* route) const {
    const size_t p = start.size() - 1;
    for (size_t c = 0; c < p; ++c) {
      uint32_t best = cells[start[c]];
      for (uint32_t i = start[c] + 1; i < start[c + 1]; ++i)
        if (s[cells[i]] > s[best]) best = cells[i];
      winner[c] = best;
      (*ranked)[c] = {s[best], best};
    }
    std::sort(ranked->begin(), ranked->end(), Better);
    for (size_t i = 0; i < p; ++i) route[i] = uint32_t((*ranked)[i].second);
  }
};

}  // namespace palette_e2e
