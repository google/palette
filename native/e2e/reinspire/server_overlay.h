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

// pal-inspire-server additions to the ReInsPIRe benchmark harness. overlay.py includes
// this right before the harness's Run(), so it builds on the harness helpers (Check,
// Pin, Take, Workers, Task, Server, Prep) and keeps Run() itself close to the original.
#pragma once

#include <malloc.h>  // malloc_trim: return the freed raw tables to the OS

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <ostream>
#include <vector>

#include "palette_e2e/net.h"
#include "palette_e2e/workload.h"

namespace palette_e2e {

using Tables = std::vector<std::vector<uint16_t>>;

// Raw tables resident at once while the server preprocesses a mapped workload.
constexpr size_t kMaxWaveBytes = 1ULL << 30;

// Copies the `needed` colors of the mapped workload into `raw` and frees the rest.
inline void LoadColors(Workers& pool, const Workload& wl, Tables& raw,
                       const std::vector<uint8_t>& needed) {
  const auto table_u16 = [&](size_t s) { return size_t(wl.rows[s]) * wl.c * 2048; };
  std::vector<size_t> load;
  for (size_t s = 0; s < raw.size(); ++s) {
    if (!needed[s]) {
      std::vector<uint16_t>().swap(raw[s]);
    } else if (raw[s].empty()) {
      load.push_back(s);
    }
  }
  if (load.size() == 1 && table_u16(load[0]) * 2 > (size_t(8) << 20)) {
    // One big table: copy it in 4 MiB chunks across the pool.
    const size_t s = load[0], bytes = table_u16(s) * 2;
    constexpr size_t kChunk = size_t(4) << 20;
    raw[s].resize(table_u16(s));
    auto* dst = reinterpret_cast<uint8_t*>(raw[s].data());
    std::atomic<size_t> next{0};
    pool.Run([&](size_t) {
      for (size_t off; (off = next.fetch_add(1, std::memory_order_relaxed) * kChunk) < bytes;)
        std::memcpy(dst + off, wl.Row(s, 0) + off, std::min(kChunk, bytes - off));
    });
    return;
  }
  std::atomic<size_t> next{0};
  pool.Run([&](size_t) {
    for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < load.size();) {
      const size_t s = load[i];
      raw[s].resize(table_u16(s));
      std::memcpy(raw[s].data(), wl.Row(s, 0), table_u16(s) * 2);
    }
  });
}

// Bundled rows are built from whole tables: copy every color (on the PIR_THREAD_CPUS
// count, else PIR_PREPROCESS_THREADS clamped to [1,256], default 8) and unmap.
inline void LoadAllColors(std::unique_ptr<Workload>& wl, Tables& raw, const std::vector<int>& cpus) {
  const char* env = std::getenv("PIR_PREPROCESS_THREADS");
  const size_t threads = !cpus.empty() ? cpus.size()
                                       : size_t(std::clamp(env ? std::stoi(env) : 8, 1, 256));
  Workers pool(std::min(threads, std::max<size_t>(raw.size(), 1)));
  LoadColors(pool, *wl, raw, std::vector<uint8_t>(raw.size(), 1));
  wl.reset();
}

// Grows the wave of steps [step, end) while its new colors fit in kMaxWaveBytes (at
// least one step; all of them when nothing streams) and marks them in `needed`. Step k
// builds response block p0 + k of every block group (stripe 0 task of each group).
inline size_t PlanWave(const std::vector<Task>& tasks, size_t stripes, size_t step, size_t steps,
                       size_t d_row, size_t c, const std::vector<int>& rows, bool streaming,
                       std::vector<uint8_t>& needed) {
  const size_t p = rows.size();
  size_t bytes = 0, end = step;
  while (end < steps) {
    std::vector<size_t> add;
    size_t add_bytes = 0;
    for (size_t g = 0; g < tasks.size(); g += stripes) {
      const Task& t = tasks[g];
      if (t.p0 + end >= t.p1) continue;
      const size_t blk = t.p0 + end, last = std::min((blk + 1) * 2048, p * d_row) - 1;
      for (size_t s = blk * 2048 / d_row; s <= last / d_row; ++s) {
        if (!needed[s] && std::find(add.begin(), add.end(), s) == add.end()) {
          add.push_back(s);
          add_bytes += size_t(rows[s]) * c * 4096;
        }
      }
    }
    if (end > step && bytes + add_bytes > kMaxWaveBytes) break;
    for (size_t s : add) needed[s] = 1;
    bytes += add_bytes;
    end = streaming ? end + 1 : steps;
  }
  return end;
}

// Offline preprocessing: builds every task's response-block servers in waves whose
// tables are streamed from `wl` (null once `raw` holds them all). Pinned (`cpus`), each
// worker pins itself and builds its own task's servers, so their memory is local to the
// CPU that serves them; otherwise PIR_PREPROCESS_THREADS workers (default 8, in [1,256])
// share the fixed-mask blocks of the single task. Returns the offline thread count.
template <class Params, class Build, class Pack>
size_t BuildServers(std::vector<Task>& tasks, Workers& workers, const std::vector<int>& cpus,
                    size_t stripes, size_t n_resp, size_t d_row, size_t c,
                    const std::vector<int>& rows, Workload* wl, Tables& raw, const Params& params,
                    const Build& BuildStripe, const Pack& PackingServer) {
  size_t threads = tasks.size(), steps = 0;
  for (const Task& t : tasks) steps = std::max(steps, t.p1 - t.p0);
  std::optional<Workers> own;
  Workers* pool = &workers;
  if (!cpus.empty()) {
    workers.Run([&](size_t w) {
      Pin(cpus[w], "Failed to pin a worker to its PIR_THREAD_CPUS entry");
      tasks[w].servers.resize(tasks[w].p1 - tasks[w].p0);
    });
  } else {
    const char* env = std::getenv("PIR_PREPROCESS_THREADS");
    const int requested = env ? std::stoi(env) : 8;
    Check(requested > 0 && requested <= 256, "PIR_PREPROCESS_THREADS must be in [1,256]");
    threads = std::min(size_t(requested), n_resp);
    tasks[0].servers.resize(n_resp);
    if (steps) pool = &own.emplace(threads);
  }
  for (size_t step = 0; step < steps;) {
    std::vector<uint8_t> needed(rows.size(), 0);
    const size_t end = PlanWave(tasks, stripes, step, steps, d_row, c, rows, wl, needed);
    if (wl) LoadColors(*pool, *wl, raw, needed);
    if (cpus.empty()) {
      std::atomic<size_t> next{step};
      pool->Run([&](size_t) {
        for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < end;)
          tasks[0].servers[k] = PackingServer(BuildStripe(k, 0));
      });
    } else if (stripes == 1) {
      workers.Run([&](size_t w) {
        Task& t = tasks[w];
        for (size_t k = step; k < std::min(end, t.p1 - t.p0); ++k)
          t.servers[k] = PackingServer(BuildStripe(t.p0 + k, 0));
      });
    } else {
      std::vector<Prep::CrossColorStripe> parts(tasks.size());
      for (size_t k = step; k < end; ++k) {
        workers.Run([&](size_t w) {  // every stripe's rows
          Task& t = tasks[w];
          if (t.p0 + k >= t.p1) return;
          parts[w] = BuildStripe(t.p0 + k, t.s);
          auto& slices = parts[w].db_slices;
          t.servers[k] = t.s == 0 || slices.empty()
                             ? nullptr
                             : Take(Server::CreateCrossColor(params, std::move(slices), {}));
        });
        workers.Run([&](size_t w) {  // stripe 0 packs the hint summed over all stripes
          Task& t = tasks[w];
          if (t.s || t.p0 + k >= t.p1) return;
          auto& hint = parts[w].hint;
          for (size_t s = 1; s < stripes; ++s) {
            auto& other = parts[w + s].hint;
            for (size_t r = 0; r < other.size(); ++r)
              for (size_t j = 0; j < other[r].size(); ++j) hint[r][j] += other[r][j];
            other = {};
          }
          t.servers[k] = PackingServer(std::move(parts[w]));
        });
      }
    }
    step = end;
  }
  return threads;
}

// Wire and storage bytes: the request holds the 4 packing keys (52-bit coefficients)
// and every color's selector; the server stores 32-row-padded tables of d_row words;
// each response uses the mask width selected from the tallest physical table.
struct ServerBytes {
  size_t key, request, storage, response;
};
inline ServerBytes ServerSizes(const std::vector<int>& rows, int selector_bits, size_t d_row,
                               size_t n_resp) {
  const size_t max_rows = size_t(*std::max_element(rows.begin(), rows.end()));
  ServerBytes b{4 * ((2048 * 52 + 7) / 8), 0, 0,
                n_resp * pm::PaletteResponseBytes(max_rows)};
  b.request = b.key;
  for (int m : rows) {
    b.request += (size_t(m) * selector_bits + 7) / 8;
    b.storage += ((size_t(m) + 31) / 32) * 32 * d_row * 2;
  }
  return b;
}

inline std::vector<int> SimdRows(std::vector<int> rows) {
  for (int& m : rows) m = (m + 31) / 32 * 32;
  return rows;
}

// JSON log fields: Fields(os, "k1", v1, "k2", v2, ...) appends ,"k1":v1,"k2":v2 with
// bools as true/false and vectors as arrays (numbers in the stream's own format).
inline void Put(std::ostream& os, bool v) { os << (v ? "true" : "false"); }
template <class T>
void Put(std::ostream& os, const T& v) {
  os << v;
}
template <class T>
void Put(std::ostream& os, const std::vector<T>& v) {
  os << '[';
  for (size_t i = 0; i < v.size(); ++i) os << (i ? "," : "") << v[i];
  os << ']';
}
inline void Fields(std::ostream&) {}
template <class T, class... Rest>
void Fields(std::ostream& os, const char* key, const T& v, const Rest&... rest) {
  os << ",\"" << key << "\":";
  Put(os, v);
  Fields(os, rest...);
}

// ,"tasks":[{"worker":w,"cpu":c|null,"blocks":[p0,p1],"stripe":s},...]
inline void PutTasks(std::ostream& os, const std::vector<Task>& tasks,
                     const std::vector<int>& online_cpus) {
  os << ",\"tasks\":[";
  for (size_t w = 0; w < tasks.size(); ++w) {
    os << (w ? "," : "") << "{\"worker\":" << w << ",\"cpu\":"
       << (w < online_cpus.size() ? std::to_string(online_cpus[w]) : "null") << ",\"blocks\":["
       << tasks[w].p0 << "," << tasks[w].p1 << "],\"stripe\":" << tasks[w].s << "}";
  }
  os << "]";
}

}  // namespace palette_e2e
