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

// Read-only mmap of a PALETTE workload (`<8s3Q` p, q, C; rows; targets; tables of
// rows * C * 4096 bytes), validated like pal-inspire-server reads it. Shared by
// pal-inspire-client and pal2-inspire-client: their row payloads are only touched
// by the untimed decryption checks, so neither client holds the database in RAM.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace palette_e2e {

class Workload {
 public:
  explicit Workload(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    Require(fd >= 0, "cannot open workload " + path);
    struct stat st {};
    const bool stat_ok = ::fstat(fd, &st) == 0 && st.st_size >= 32;
    if (!stat_ok) ::close(fd);
    Require(stat_ok, "bad workload " + path);
    size_ = size_t(st.st_size);
    void* base = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    Require(base != MAP_FAILED, "cannot mmap workload " + path);
    base_ = static_cast<const uint8_t*>(base);
    try {
      Parse(path);
    } catch (...) {
      ::munmap(base, size_);
      throw;
    }
  }
  ~Workload() { ::munmap(const_cast<uint8_t*>(base_), size_); }
  Workload(const Workload&) = delete;
  Workload& operator=(const Workload&) = delete;

  // Advise the kernel that the mapped payload will be scanned sequentially.
  void AdviseSequential() const {
    if (size_ > 0) ::madvise(const_cast<uint8_t*>(base_), size_, MADV_SEQUENTIAL);
  }

  // First byte of logical row `row` of color `color` (C * 4096 bytes).
  const uint8_t* Row(size_t color, size_t row) const { return base_ + color_off_[color] + row * c * 4096; }
  // Little-endian uint16 word `i` of logical row `row` of color `color`.
  uint64_t Word(size_t color, size_t row, size_t i) const {
    const uint8_t* b = Row(color, row) + 2 * i;
    return uint64_t(b[0]) | (uint64_t(b[1]) << 8);
  }

  size_t p = 0, q = 0, c = 0;
  std::vector<int> rows;        // logical rows per color
  std::vector<size_t> targets;  // Q x P logical reference targets

 private:
  static void Require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
  }
  uint64_t U64(size_t i) const {
    uint64_t v;
    std::memcpy(&v, base_ + 8 * i, 8);
    return v;
  }
  void Parse(const std::string& path) {
    Require(std::memcmp(base_, "PALETTE\0", 8) == 0, "bad workload magic " + path);
    p = U64(1), q = U64(2), c = U64(3);
    // Bounded before multiplying, so a malformed header cannot wrap the offsets.
    Require(p > 0 && q > 0 && c > 0 && p < 100000 && q < (1u << 24) && c < 100000 &&
                size_ >= 32 + 8 * (p + p * q),
            "invalid workload dimensions " + path);
    size_t off = 32 + 8 * (p + p * q);
    for (size_t i = 0; i < p; ++i) {
      const uint64_t m = U64(4 + i);
      Require(m > 0 && m <= (1u << 22), "unsupported workload M " + path);
      Require(m * c * 4096 <= size_ - off, "workload size mismatch " + path);
      rows.push_back(int(m));
      color_off_.push_back(off);
      off += m * c * 4096;
    }
    Require(off == size_, "workload size mismatch " + path);
    for (size_t i = 0; i < p * q; ++i) {
      targets.push_back(U64(4 + p + i));
      Require(targets.back() < size_t(rows[i % p]), "invalid workload target " + path);
    }
  }

  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
  std::vector<size_t> color_off_;
};

}  // namespace palette_e2e
