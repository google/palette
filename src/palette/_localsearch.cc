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

// Bit-exact C++17 / OpenMP kernels for palette.clustering.
//
// Compiled with: g++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -fopenmp -fPIC -shared
// Disabling fast-math and FMA contraction preserves exact IEEE-754 float32 and
// float64 rounding at every intermediate step so results match NumPy bit-for-bit.

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <omp.h>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PALETTE_PREFETCH_R(addr) __builtin_prefetch((addr), 0, 1)
#define PALETTE_PREFETCH_W(addr) __builtin_prefetch((addr), 1, 1)
#else
#define PALETTE_PREFETCH_R(addr) ((void)0)
#define PALETTE_PREFETCH_W(addr) ((void)0)
#endif

namespace {

inline void advise_range(const void* ptr, std::size_t nbytes, int advice) {
#if defined(__unix__) || defined(__APPLE__)
    if (ptr == nullptr || nbytes < (64ULL << 20)) {
        return;
    }
    constexpr std::uintptr_t kPageMask = 4095ULL;
    const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t end = raw + nbytes;
    const std::uintptr_t aligned = (raw + kPageMask) & ~kPageMask;
    if (aligned < end) {
        (void)::posix_madvise(reinterpret_cast<void*>(aligned), static_cast<std::size_t>(end - aligned), advice);
    }
#else
    (void)ptr;
    (void)nbytes;
    (void)advice;
#endif
}

#if defined(__unix__) || defined(__APPLE__)
inline bool write_all_fd(int fd, const void* buf, std::size_t nbytes, off_t start_offset) {
    const char* p = static_cast<const char*>(buf);
    std::size_t rem = nbytes;
    constexpr std::size_t kMaxStep = 1ULL << 26;  // 64 MiB per write()
    while (rem > 0) {
        const std::size_t step = std::min(rem, kMaxStep);
        const ssize_t n = ::write(fd, p, step);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        p += static_cast<std::size_t>(n);
        rem -= static_cast<std::size_t>(n);
    }
#if defined(__linux__)
    if (nbytes >= (16ULL << 20)) {
        (void)::fdatasync(fd);
        (void)::posix_fadvise(fd, start_offset, static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
    }
#else
    (void)start_offset;
#endif
    return true;
}
#endif

template <typename IndexT>
int run_localsearch(
    int64_t n_cells,
    int64_t n_colors,
    int64_t n_passes,
    const int64_t* __restrict__ indptr,
    const IndexT* __restrict__ indices,
    const float* __restrict__ data,
    const int64_t* __restrict__ perms,
    int32_t* __restrict__ colors) {
    if (n_cells < 1 || n_cells > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        n_colors < 2 || n_colors > n_cells || n_passes < 0) {
        return -3;
    }
    if (indptr == nullptr || perms == nullptr || colors == nullptr) {
        return -3;
    }
    const int64_t nnz = indptr[n_cells];
    if (indptr[0] != 0 || nnz < 0 || (nnz > 0 && (indices == nullptr || data == nullptr))) {
        return -3;
    }

    const std::size_t K = static_cast<std::size_t>(n_cells);
    const std::size_t P = static_cast<std::size_t>(n_colors);

    // Initialize members[c] in ascending node order 0..K-1 (matching np.flatnonzero(colors == c))
    // and where_pos[u] = index of u within members[colors[u]].
    std::vector<int64_t> counts(P, 0);
    for (int64_t u = 0; u < n_cells; ++u) {
        const int32_t c = colors[u];
        if (c < 0 || static_cast<int64_t>(c) >= n_colors) {
            return -3;
        }
        ++counts[static_cast<std::size_t>(c)];
    }
    std::vector<int64_t> offsets(P + 1, 0);
    for (std::size_t c = 0; c < P; ++c) {
        if (counts[c] <= 0) {
            return -3;
        }
        offsets[c + 1] = offsets[c] + counts[c];
    }

    std::vector<int32_t> members(K);
    std::vector<int64_t> where_pos(K);
    std::vector<int64_t> cursor(P, 0);
    for (int64_t u = 0; u < n_cells; ++u) {
        const std::size_t c = static_cast<std::size_t>(colors[u]);
        const int64_t pos = cursor[c]++;
        members[static_cast<std::size_t>(offsets[c] + pos)] = static_cast<int32_t>(u);
        where_pos[static_cast<std::size_t>(u)] = pos;
    }

    // Accumulate initial w_color (K, P) float32 in row/column CSR order (matching np.add.at).
    const std::size_t idx_bytes = static_cast<std::size_t>(nnz) * sizeof(IndexT);
    const std::size_t dat_bytes = static_cast<std::size_t>(nnz) * sizeof(float);
#if defined(__unix__) || defined(__APPLE__)
    advise_range(indices, idx_bytes, POSIX_MADV_SEQUENTIAL);
    advise_range(data, dat_bytes, POSIX_MADV_SEQUENTIAL);
#endif
    std::vector<float> w_color(K * P, 0.0f);
    for (int64_t u = 0; u < n_cells; ++u) {
        float* __restrict__ row_u = w_color.data() + static_cast<std::size_t>(u) * P;
        const int64_t lo = indptr[u];
        const int64_t hi = indptr[u + 1];
        if (lo < 0 || hi < lo || hi > nnz) {
            return -3;
        }
        for (int64_t idx = lo; idx < hi; ++idx) {
            const int64_t nbr = static_cast<int64_t>(indices[idx]);
            if (nbr < 0 || nbr >= n_cells) {
                return -3;
            }
            row_u[static_cast<std::size_t>(colors[nbr])] += data[idx];
        }
    }
#if defined(__unix__) || defined(__APPLE__)
    advise_range(indices, idx_bytes, POSIX_MADV_RANDOM);
    advise_range(data, dat_bytes, POSIX_MADV_RANDOM);
#endif

    const int64_t min_swaps = std::max<int64_t>(1, n_cells / 1000);
    float* __restrict__ wc = w_color.data();
    int32_t* __restrict__ mem = members.data();
    int64_t* __restrict__ wh = where_pos.data();

    for (int64_t pass = 0; pass < n_passes; ++pass) {
        int64_t made = 0;
        const int64_t* __restrict__ perm = perms + pass * n_cells;

        for (int64_t step = 0; step < n_cells; ++step) {
            const int64_t u = perm[step];
            if (u < 0 || u >= n_cells) {
                return -3;
            }
            const std::size_t a = static_cast<std::size_t>(colors[u]);
            const float* __restrict__ row_u = wc + static_cast<std::size_t>(u) * P;

            // Strict '<' selects the smallest index on ties, matching np.argmin(row).
            std::size_t b = 0;
            float min_val = row_u[0];
            for (std::size_t c = 1; c < P; ++c) {
                const float val = row_u[c];
                if (val < min_val) {
                    min_val = val;
                    b = c;
                }
            }

            const float diff_u = row_u[a] - row_u[b];
            const double gain_u = static_cast<double>(diff_u);
            if (b == a || gain_u <= 0.0) {
                continue;
            }

            const int32_t* __restrict__ mb = mem + offsets[b];
            const int64_t mb_len = counts[b];

            int64_t best_j = 0;
            const std::size_t first_node = static_cast<std::size_t>(mb[0]);
            float best_dv = wc[first_node * P + a] - wc[first_node * P + b];
            for (int64_t t = 1; t < mb_len; ++t) {
                if (t + 8 < mb_len) {
                    const std::size_t pf = static_cast<std::size_t>(mb[t + 8]) * P;
                    PALETTE_PREFETCH_R(wc + pf + a);
                    PALETTE_PREFETCH_R(wc + pf + b);
                }
                const std::size_t node_t = static_cast<std::size_t>(mb[t]);
                const float dv_t = wc[node_t * P + a] - wc[node_t * P + b];
                if (dv_t < best_dv) {
                    best_dv = dv_t;
                    best_j = t;
                }
            }

            const int64_t v = static_cast<int64_t>(mb[best_j]);
            const int64_t lo = indptr[u];
            const int64_t hi = indptr[u + 1];
            const IndexT* it = std::lower_bound(indices + lo, indices + hi, static_cast<IndexT>(v));
            const int64_t h = static_cast<int64_t>(it - indices);
            const double wuv = (h < hi && static_cast<int64_t>(indices[h]) == v)
                                   ? static_cast<double>(data[h])
                                   : 0.0;

            if (-gain_u + static_cast<double>(best_dv) - 2.0 * wuv >= -1e-7) {
                continue;
            }

            const int64_t swap_nodes[2] = {u, v};
            const std::size_t swap_srcs[2] = {a, b};
            const std::size_t swap_dsts[2] = {b, a};
            for (int k = 0; k < 2; ++k) {
                const int64_t node = swap_nodes[k];
                const std::size_t src = swap_srcs[k];
                const std::size_t dst = swap_dsts[k];
                const int64_t nl = indptr[node];
                const int64_t nh = indptr[node + 1];
                for (int64_t idx = nl; idx < nh; ++idx) {
                    if (idx + 8 < nh) {
                        const std::size_t pf = static_cast<std::size_t>(indices[idx + 8]) * P;
                        PALETTE_PREFETCH_W(wc + pf + src);
                        PALETTE_PREFETCH_W(wc + pf + dst);
                    }
                    const std::size_t nbr = static_cast<std::size_t>(indices[idx]);
                    const float w = data[idx];
                    float* __restrict__ row_nbr = wc + nbr * P;
                    row_nbr[src] -= w;
                    row_nbr[dst] += w;
                }
                colors[node] = static_cast<int32_t>(dst);
            }

            const int64_t wu = wh[static_cast<std::size_t>(u)];
            const int64_t wv = wh[static_cast<std::size_t>(v)];
            mem[offsets[a] + wu] = static_cast<int32_t>(v);
            mem[offsets[b] + wv] = static_cast<int32_t>(u);
            wh[static_cast<std::size_t>(u)] = wv;
            wh[static_cast<std::size_t>(v)] = wu;
            ++made;
        }

        if (made < min_swaps) {
            break;
        }
    }
    return 0;
}

inline int choose_omp_threads(int64_t total_work) {
    if (total_work < 32768) {
        return 1;
    }
    const int max_t = omp_get_max_threads();
    const int64_t capped = std::max<int64_t>(1, total_work / 16384);
    return static_cast<int>(std::min<int64_t>(max_t, capped));
}

template <typename RevT>
int compute_reverse_ranks(
    int64_t n_cells,
    int64_t w,
    const int32_t* __restrict__ idx,
    RevT* __restrict__ rev_out,
    int64_t* __restrict__ counts_in_out,
    bool require_unique_non_self,
    int64_t max_tile_bytes) {
    if (n_cells < 0 || w < 0 || n_cells > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return -3;
    }
    if (w > static_cast<int64_t>(std::numeric_limits<RevT>::max())) {
        return -3;
    }
    if (max_tile_bytes <= 0) {
        return -3;
    }
    if (n_cells == 0 || w == 0) {
        if (counts_in_out != nullptr) {
            std::fill(counts_in_out, counts_in_out + n_cells, int64_t{0});
        }
        return 0;
    }
    if (idx == nullptr || rev_out == nullptr) {
        return -3;
    }
    if (require_unique_non_self && w >= n_cells) {
        return -3;
    }

    const std::size_t K = static_cast<std::size_t>(n_cells);
    const std::size_t W = static_cast<std::size_t>(w);
    const std::size_t row_bytes = W * (sizeof(int32_t) + sizeof(RevT));
    const std::size_t tile_rows = std::min<std::size_t>(
        K, std::max<std::size_t>(1, static_cast<std::size_t>(max_tile_bytes) / row_bytes));

    std::vector<int32_t> s_idx(tile_rows * W);
    std::vector<RevT> s_rank(tile_rows * W);
    if (counts_in_out != nullptr) {
        std::fill(counts_in_out, counts_in_out + K, int64_t{0});
    }

    const int n_threads = choose_omp_threads(n_cells * w);
    const RevT w_rev = static_cast<RevT>(w);
    int status = 0;

    for (std::size_t v_lo = 0, tile_idx = 0; v_lo < K; v_lo += tile_rows, ++tile_idx) {
        const std::size_t cur_rows = std::min<std::size_t>(tile_rows, K - v_lo);
        const int64_t cur_rows_i64 = static_cast<int64_t>(cur_rows);
        const int64_t v_lo_i64 = static_cast<int64_t>(v_lo);
        const bool full_graph = (cur_rows == K);
        const bool reverse_scan = (!full_graph) && ((tile_idx & 1U) != 0U);

        #pragma omp parallel num_threads(n_threads)
        {
            std::vector<std::pair<int32_t, RevT>> row_pairs;
            try {
                row_pairs.resize(W);
            } catch (...) {
                __atomic_store_n(&status, -1, __ATOMIC_RELAXED);
            }

            #pragma omp barrier

            if (__atomic_load_n(&status, __ATOMIC_RELAXED) == 0) {
                #pragma omp for schedule(static)
                for (int64_t t = 0; t < cur_rows_i64; ++t) {
                    const int64_t v = v_lo_i64 + t;
                    const int32_t v32 = static_cast<int32_t>(v);
                    const int32_t* __restrict__ in_row = idx + static_cast<std::size_t>(v) * W;
                    bool bad = false;
                    for (std::size_t p = 0; p < W; ++p) {
                        const int32_t nbr = in_row[p];
                        if (nbr < 0 || static_cast<int64_t>(nbr) >= n_cells ||
                            (require_unique_non_self && nbr == v32)) {
                            bad = true;
                        }
                        row_pairs[p] = {nbr, static_cast<RevT>(p)};
                    }
                    if (bad) {
                        __atomic_store_n(&status, -3, __ATOMIC_RELAXED);
                        continue;
                    }
                    std::sort(
                        row_pairs.begin(),
                        row_pairs.end(),
                        [](const std::pair<int32_t, RevT>& a, const std::pair<int32_t, RevT>& b) {
                            return a.first < b.first || (a.first == b.first && a.second < b.second);
                        });
                    if (require_unique_non_self) {
                        for (std::size_t p = 1; p < W; ++p) {
                            if (row_pairs[p].first == row_pairs[p - 1].first) {
                                bad = true;
                                break;
                            }
                        }
                        if (bad) {
                            __atomic_store_n(&status, -3, __ATOMIC_RELAXED);
                            continue;
                        }
                    }
                    const std::size_t out_base = static_cast<std::size_t>(t) * W;
                    int32_t* __restrict__ out_idx = s_idx.data() + out_base;
                    RevT* __restrict__ out_rank = s_rank.data() + out_base;
                    for (std::size_t p = 0; p < W; ++p) {
                        out_idx[p] = row_pairs[p].first;
                        out_rank[p] = row_pairs[p].second;
                    }
                }

                if (__atomic_load_n(&status, __ATOMIC_RELAXED) == 0) {
                    const int32_t* __restrict__ s_idx_ptr = s_idx.data();
                    const RevT* __restrict__ s_rank_ptr = s_rank.data();

                    if (full_graph) {
                        #pragma omp for schedule(static)
                        for (int64_t u = 0; u < n_cells; ++u) {
                            const int32_t u32 = static_cast<int32_t>(u);
                            const std::size_t u_base = static_cast<std::size_t>(u) * W;
                            const int32_t* __restrict__ u_idx = idx + u_base;
                            RevT* __restrict__ u_rev = rev_out + u_base;
                            for (std::size_t p = 0; p < W; ++p) {
                                const int32_t v = u_idx[p];
                                const std::size_t v_base = static_cast<std::size_t>(v) * W;
                                const int32_t* __restrict__ v_sidx = s_idx_ptr + v_base;
                                const int32_t* it = std::lower_bound(v_sidx, v_sidx + W, u32);
                                if (it != v_sidx + W && *it == u32) {
                                    u_rev[p] = s_rank_ptr[v_base + static_cast<std::size_t>(it - v_sidx)];
                                } else {
                                    u_rev[p] = w_rev;
                                    if (counts_in_out != nullptr) {
                                        __atomic_fetch_add(&counts_in_out[v], 1, __ATOMIC_RELAXED);
                                    }
                                }
                            }
                        }
                    } else {
                        #pragma omp for schedule(static)
                        for (int64_t step = 0; step < n_cells; ++step) {
                            const int64_t u = reverse_scan ? (n_cells - 1 - step) : step;
                            const int32_t u32 = static_cast<int32_t>(u);
                            const std::size_t u_base = static_cast<std::size_t>(u) * W;
                            const int32_t* __restrict__ u_idx = idx + u_base;
                            RevT* __restrict__ u_rev = rev_out + u_base;
                            for (std::size_t p = 0; p < W; ++p) {
                                const int32_t v = u_idx[p];
                                const std::uint64_t rel = static_cast<std::uint64_t>(
                                    static_cast<int64_t>(v) - v_lo_i64);
                                if (rel < cur_rows) {
                                    const std::size_t v_base = static_cast<std::size_t>(rel) * W;
                                    const int32_t* __restrict__ v_sidx = s_idx_ptr + v_base;
                                    const int32_t* it = std::lower_bound(v_sidx, v_sidx + W, u32);
                                    if (it != v_sidx + W && *it == u32) {
                                        u_rev[p] = s_rank_ptr[v_base + static_cast<std::size_t>(it - v_sidx)];
                                    } else {
                                        u_rev[p] = w_rev;
                                        if (counts_in_out != nullptr) {
                                            __atomic_fetch_add(&counts_in_out[v], 1, __ATOMIC_RELAXED);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (status != 0) {
            return status;
        }
    }
    return status;
}

template <typename RevT>
int csr_pass1(
    int64_t n_cells,
    int64_t w,
    const int32_t* __restrict__ idx,
    RevT* __restrict__ rev_out,
    int64_t* __restrict__ indptr_out,
    int64_t max_tile_bytes) {
    if (indptr_out == nullptr || n_cells < 0 || max_tile_bytes <= 0) {
        return -3;
    }
    indptr_out[0] = 0;
    if (n_cells == 0) {
        return 0;
    }
    if (w == 0) {
        std::fill(indptr_out, indptr_out + n_cells + 1, int64_t{0});
        return 0;
    }
    const int rc = compute_reverse_ranks<RevT>(n_cells, w, idx, rev_out, indptr_out + 1, true, max_tile_bytes);
    if (rc != 0) {
        return rc;
    }
    int64_t running = 0;
    for (int64_t u = 0; u < n_cells; ++u) {
        running += indptr_out[u + 1] + w;
        indptr_out[u + 1] = running;
    }
    return 0;
}

template <typename RevT>
int csr_pass2(
    int64_t n_cells,
    int64_t w,
    const int32_t* __restrict__ idx,
    const RevT* __restrict__ rev,
    const int64_t* __restrict__ indptr,
    int32_t* __restrict__ indices_out,
    float* __restrict__ data_out) {
    if (n_cells < 0 || w < 0 || indptr == nullptr) {
        return -3;
    }
    if (n_cells == 0 || w == 0) {
        return 0;
    }
    if (idx == nullptr || rev == nullptr || indices_out == nullptr || data_out == nullptr) {
        return -3;
    }

    const std::size_t K = static_cast<std::size_t>(n_cells);
    const std::size_t W = static_cast<std::size_t>(w);

    std::vector<int64_t> cursor(K);
    for (std::size_t u = 0; u < K; ++u) {
        cursor[u] = indptr[u] + w;
    }

    std::vector<float> unilat_lut(W);
    const float rw = static_cast<float>(w) + 1.0f;
    for (std::size_t p = 0; p < W; ++p) {
        const float r1 = static_cast<float>(p + 1);
        unilat_lut[p] = (1.0f / (r1 * rw)) * 0.5f;
    }

    const int n_threads = choose_omp_threads(n_cells * w);
    const RevT w_rev = static_cast<RevT>(w);
    int64_t* __restrict__ cur_ptr = cursor.data();
    const float* __restrict__ lut_ptr = unilat_lut.data();
    int status = 0;

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<std::pair<int32_t, float>> row_buf;

        #pragma omp for schedule(static)
        for (int64_t u = 0; u < n_cells; ++u) {
            const int32_t u32 = static_cast<int32_t>(u);
            const std::size_t base = static_cast<std::size_t>(u) * W;
            const int32_t* __restrict__ u_idx = idx + base;
            const RevT* __restrict__ u_rev = rev + base;
            const int64_t out_base = indptr[u];
            for (std::size_t p = 0; p < W; ++p) {
                const int32_t v = u_idx[p];
                const RevT r_vu = u_rev[p];
                const int64_t slot = out_base + static_cast<int64_t>(p);
                indices_out[slot] = v;
                if (r_vu < w_rev) {
                    const float r1 = static_cast<float>(p + 1);
                    const float r2 = static_cast<float>(r_vu) + 1.0f;
                    data_out[slot] = 1.0f / (r1 * r2);
                } else {
                    const float w_half = lut_ptr[p];
                    data_out[slot] = w_half;
                    const int64_t dst = __atomic_fetch_add(&cur_ptr[v], 1, __ATOMIC_RELAXED);
                    indices_out[dst] = u32;
                    data_out[dst] = w_half;
                }
            }
        }

        #pragma omp for schedule(dynamic, 256)
        for (int64_t u = 0; u < n_cells; ++u) {
            if (__atomic_load_n(&status, __ATOMIC_RELAXED) != 0) {
                continue;
            }
            const int64_t lo = indptr[u];
            const int64_t hi = indptr[u + 1];
            const std::size_t len = static_cast<std::size_t>(hi - lo);
            if (len <= 1) {
                continue;
            }
            try {
                if (row_buf.size() < len) {
                    row_buf.resize(len);
                }
            } catch (...) {
                __atomic_store_n(&status, -1, __ATOMIC_RELAXED);
                continue;
            }
            for (std::size_t j = 0; j < len; ++j) {
                row_buf[j] = {indices_out[lo + static_cast<int64_t>(j)], data_out[lo + static_cast<int64_t>(j)]};
            }
            std::sort(
                row_buf.begin(),
                row_buf.begin() + len,
                [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
                    return a.first < b.first;
                });
            for (std::size_t j = 0; j < len; ++j) {
                indices_out[lo + static_cast<int64_t>(j)] = row_buf[j].first;
                data_out[lo + static_cast<int64_t>(j)] = row_buf[j].second;
            }
        }
    }
    return status;
}

template <typename RevT>
int csr_pass2_fds(
    int64_t n_cells,
    int64_t w,
    const int32_t* __restrict__ idx,
    const RevT* __restrict__ rev,
    const int64_t* __restrict__ indptr,
    int indices_fd,
    int data_fd,
    int64_t max_chunk_nnz) {
#if !(defined(__unix__) || defined(__APPLE__))
    (void)n_cells;
    (void)w;
    (void)idx;
    (void)rev;
    (void)indptr;
    (void)indices_fd;
    (void)data_fd;
    (void)max_chunk_nnz;
    return -4;
#else
    if (n_cells < 0 || w < 0 || indptr == nullptr || indices_fd < 0 || data_fd < 0 || max_chunk_nnz < 1) {
        return -3;
    }
    if (n_cells == 0 || w == 0) {
        return 0;
    }
    if (idx == nullptr || rev == nullptr || indptr[0] != 0) {
        return -3;
    }
    for (int64_t u = 0; u < n_cells; ++u) {
        if (indptr[u + 1] - indptr[u] < w) {
            return -3;
        }
    }

    const std::size_t W = static_cast<std::size_t>(w);
    std::vector<std::pair<int64_t, int64_t>> chunks;
    int64_t peak_chunk_nnz = 0;
    for (int64_t v_lo = 0; v_lo < n_cells;) {
        int64_t v_hi = v_lo + 1;
        while (v_hi < n_cells && (indptr[v_hi + 1] - indptr[v_lo]) <= max_chunk_nnz) {
            ++v_hi;
        }
        peak_chunk_nnz = std::max(peak_chunk_nnz, indptr[v_hi] - indptr[v_lo]);
        chunks.emplace_back(v_lo, v_hi);
        v_lo = v_hi;
    }

    std::vector<float> unilat_lut(W);
    const float rw = static_cast<float>(w) + 1.0f;
    for (std::size_t p = 0; p < W; ++p) {
        const float r1 = static_cast<float>(p + 1);
        unilat_lut[p] = (1.0f / (r1 * rw)) * 0.5f;
    }

    std::vector<int32_t> indices_chunk(static_cast<std::size_t>(peak_chunk_nnz));
    std::vector<float> data_chunk(static_cast<std::size_t>(peak_chunk_nnz));
    std::vector<int64_t> cursor;

    const int n_threads = choose_omp_threads(n_cells * w);
    const RevT w_rev = static_cast<RevT>(w);
    const float* __restrict__ lut_ptr = unilat_lut.data();
    int32_t* __restrict__ idx_chunk_ptr = indices_chunk.data();
    float* __restrict__ dat_chunk_ptr = data_chunk.data();

    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const int64_t v_lo = chunks[c].first;
        const int64_t v_hi = chunks[c].second;
        const int64_t chunk_rows_i64 = v_hi - v_lo;
        const std::uint64_t chunk_rows = static_cast<std::uint64_t>(chunk_rows_i64);
        const int64_t base_nnz = indptr[v_lo];
        const int64_t cnnz = indptr[v_hi] - base_nnz;
        const bool reverse_scan = (chunks.size() > 1U) && ((c & 1U) != 0U);

        cursor.resize(static_cast<std::size_t>(chunk_rows_i64));
        for (int64_t t = 0; t < chunk_rows_i64; ++t) {
            cursor[static_cast<std::size_t>(t)] = (indptr[v_lo + t] - base_nnz) + w;
        }
        int64_t* __restrict__ cur_ptr = cursor.data();
        int status = 0;

        #pragma omp parallel num_threads(n_threads)
        {
            std::vector<std::pair<int32_t, float>> row_buf;

            #pragma omp for schedule(static)
            for (int64_t t = 0; t < chunk_rows_i64; ++t) {
                const int64_t u = v_lo + t;
                const std::size_t base = static_cast<std::size_t>(u) * W;
                const int32_t* __restrict__ u_idx = idx + base;
                const RevT* __restrict__ u_rev = rev + base;
                const int64_t out_base = indptr[u] - base_nnz;
                for (std::size_t p = 0; p < W; ++p) {
                    const int32_t v = u_idx[p];
                    const RevT r_vu = u_rev[p];
                    const int64_t slot = out_base + static_cast<int64_t>(p);
                    idx_chunk_ptr[slot] = v;
                    if (r_vu < w_rev) {
                        const float r1 = static_cast<float>(p + 1);
                        const float r2 = static_cast<float>(r_vu) + 1.0f;
                        dat_chunk_ptr[slot] = 1.0f / (r1 * r2);
                    } else {
                        dat_chunk_ptr[slot] = lut_ptr[p];
                    }
                }
            }

            #pragma omp for schedule(static)
            for (int64_t step = 0; step < n_cells; ++step) {
                const int64_t u = reverse_scan ? (n_cells - 1 - step) : step;
                const int32_t u32 = static_cast<int32_t>(u);
                const std::size_t base = static_cast<std::size_t>(u) * W;
                const int32_t* __restrict__ u_idx = idx + base;
                const RevT* __restrict__ u_rev = rev + base;
                for (std::size_t p = 0; p < W; ++p) {
                    if (u_rev[p] == w_rev) {
                        const int32_t v = u_idx[p];
                        const std::uint64_t rel = static_cast<std::uint64_t>(static_cast<int64_t>(v) - v_lo);
                        if (rel < chunk_rows) {
                            const int64_t dst = __atomic_fetch_add(&cur_ptr[rel], 1, __ATOMIC_RELAXED);
                            if (dst >= 0 && dst < cnnz) {
                                idx_chunk_ptr[dst] = u32;
                                dat_chunk_ptr[dst] = lut_ptr[p];
                            } else {
                                __atomic_store_n(&status, -3, __ATOMIC_RELAXED);
                            }
                        }
                    }
                }
            }

            #pragma omp for schedule(dynamic, 256)
            for (int64_t t = 0; t < chunk_rows_i64; ++t) {
                if (__atomic_load_n(&status, __ATOMIC_RELAXED) != 0) {
                    continue;
                }
                const int64_t u = v_lo + t;
                const int64_t lo = indptr[u] - base_nnz;
                const int64_t hi = indptr[u + 1] - base_nnz;
                const std::size_t len = static_cast<std::size_t>(hi - lo);
                if (len <= 1) {
                    continue;
                }
                try {
                    if (row_buf.size() < len) {
                        row_buf.resize(len);
                    }
                } catch (...) {
                    __atomic_store_n(&status, -1, __ATOMIC_RELAXED);
                    continue;
                }
                for (std::size_t j = 0; j < len; ++j) {
                    row_buf[j] = {
                        idx_chunk_ptr[lo + static_cast<int64_t>(j)],
                        dat_chunk_ptr[lo + static_cast<int64_t>(j)],
                    };
                }
                std::sort(
                    row_buf.begin(),
                    row_buf.begin() + len,
                    [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
                        return a.first < b.first;
                    });
                for (std::size_t j = 0; j < len; ++j) {
                    idx_chunk_ptr[lo + static_cast<int64_t>(j)] = row_buf[j].first;
                    dat_chunk_ptr[lo + static_cast<int64_t>(j)] = row_buf[j].second;
                }
            }
        }

        if (status != 0) {
            return status;
        }
        const std::size_t idx_bytes = static_cast<std::size_t>(cnnz) * sizeof(int32_t);
        const std::size_t dat_bytes = static_cast<std::size_t>(cnnz) * sizeof(float);
        if (!write_all_fd(indices_fd, idx_chunk_ptr, idx_bytes, static_cast<off_t>(base_nnz) * 4) ||
            !write_all_fd(data_fd, dat_chunk_ptr, dat_bytes, static_cast<off_t>(base_nnz) * 4)) {
            return -4;
        }
    }
    return 0;
#endif
}

template <typename Fn>
int catch_status(Fn&& fn) {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return -1;
    } catch (...) {
        return -2;
    }
}

// Calls fn(T{}) for T = Narrow or Wide when `width` == sizeof(T), else returns -3.
template <typename Narrow, typename Wide, typename Fn>
int dispatch_width(int32_t width, Fn&& fn) {
    return catch_status([&] {
        if (width == static_cast<int32_t>(sizeof(Narrow))) {
            return fn(Narrow{});
        }
        return width == static_cast<int32_t>(sizeof(Wide)) ? fn(Wide{}) : -3;
    });
}

}  // namespace

// Width-tagged entry points: `rev_width` is 2 (int16) or 4 (int32); `index_width` is 4 (int32) or 8 (int64).
extern "C" {

int palette_reverse_ranks(
    int64_t n_cells, int64_t w, const int32_t* idx, void* rev_out, int32_t rev_width, int64_t max_tile_bytes) {
    return dispatch_width<int16_t, int32_t>(rev_width, [&](auto t) {
        using RevT = decltype(t);
        return compute_reverse_ranks<RevT>(
            n_cells, w, idx, static_cast<RevT*>(rev_out), nullptr, false, max_tile_bytes);
    });
}

int palette_csr_pass1(
    int64_t n_cells, int64_t w, const int32_t* idx, void* rev_out, int32_t rev_width, int64_t* indptr_out,
    int64_t max_tile_bytes) {
    return dispatch_width<int16_t, int32_t>(rev_width, [&](auto t) {
        using RevT = decltype(t);
        return csr_pass1<RevT>(n_cells, w, idx, static_cast<RevT*>(rev_out), indptr_out, max_tile_bytes);
    });
}

int palette_csr_pass2(
    int64_t n_cells, int64_t w, const int32_t* idx, const void* rev, int32_t rev_width, const int64_t* indptr,
    int32_t* indices_out, float* data_out) {
    return dispatch_width<int16_t, int32_t>(rev_width, [&](auto t) {
        using RevT = decltype(t);
        return csr_pass2<RevT>(n_cells, w, idx, static_cast<const RevT*>(rev), indptr, indices_out, data_out);
    });
}

int palette_csr_pass2_fds(
    int64_t n_cells, int64_t w, const int32_t* idx, const void* rev, int32_t rev_width, const int64_t* indptr,
    int32_t indices_fd, int32_t data_fd, int64_t max_chunk_nnz) {
    return dispatch_width<int16_t, int32_t>(rev_width, [&](auto t) {
        using RevT = decltype(t);
        return csr_pass2_fds<RevT>(
            n_cells, w, idx, static_cast<const RevT*>(rev), indptr, indices_fd, data_fd, max_chunk_nnz);
    });
}

int palette_localsearch(
    int64_t n_cells, int64_t n_colors, int64_t n_passes, const int64_t* indptr, const void* indices,
    int32_t index_width, const float* data, const int64_t* perms, int32_t* colors) {
    return dispatch_width<int32_t, int64_t>(index_width, [&](auto t) {
        using IndexT = decltype(t);
        return run_localsearch<IndexT>(
            n_cells, n_colors, n_passes, indptr, static_cast<const IndexT*>(indices), data, perms, colors);
    });
}

}  // extern "C"
