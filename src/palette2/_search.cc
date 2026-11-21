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

// Bit-exact C++17 / OpenMP query kernels for Palette^2 (Hop-1 routing, oblivious bridge,
// Hop-2 scoring, and online deduplicated top-k).
//
// Compiled with: g++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -fopenmp -fPIC -shared
// Disabling fast-math and FMA contraction preserves exact IEEE-754 float32 rounding at
// every intermediate step so results match Palette2Index.reference_query to 0 ULP.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <omp.h>
#include <utility>
#include <vector>

// One Hop-2 variant of palette2_search_from_hop1 (layout mirrors _search.Palette2VariantSpec).
struct Palette2VariantSpec {
    int64_t p2;
    int64_t top_k;    // < 0 keeps all max_out distinct docs.
    int64_t max_out;  // Row stride of out_positions / out_scores (both may be NULL when 0).
    const uint16_t* ptrs1;
    const int64_t* order2;
    const int64_t* offsets2;
    int64_t* out_positions;
    float* out_scores;
    int32_t* out_lengths;
    int32_t* out_n_hits;
};

// Shared Hop-1 inputs of palette2_search_from_hop1 (layout mirrors _search.Palette2SearchArgs).
// books_cent / halves_res1 / halves_res2 / code_u1 are read only for L2 (metric_l2 == 1).
struct Palette2SearchArgs {
    int64_t n_queries, metric_l2, cells2_width, d_eff, b_c, b1, b2, k1, h1, p1, k2, h2, n_variants;
    const float *q_rot, *lut_cent, *books_cent, *books_res1_t, *halves_res1, *books_res2_t, *halves_res2;
    const uint8_t *code_u1, *res_codes1, *code_u2, *res_codes2;
    const void* cells2_docs;
    const int32_t* winners;
    const float* base1_win;
    const Palette2VariantSpec* variants;
};

namespace {

constexpr std::size_t kCodewords = 256;

template <typename IdT>
struct Cand {
    float score;
    IdT id;
};

template <typename IdT>
inline bool better_cand(const Cand<IdT>& a, const Cand<IdT>& b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

template <typename IdT>
inline bool by_id_then_score_desc(const Cand<IdT>& a, const Cand<IdT>& b) {
    return a.id < b.id || (a.id == b.id && a.score > b.score);
}

template <typename IdT>
inline void keep_top_distinct(std::vector<Cand<IdT>>* v, std::size_t k) {
    std::sort(v->begin(), v->end(), by_id_then_score_desc<IdT>);
    v->erase(
        std::unique(
            v->begin(),
            v->end(),
            [](const Cand<IdT>& a, const Cand<IdT>& b) { return a.id == b.id; }),
        v->end());
    k = std::min(k, v->size());
    std::partial_sort(v->begin(), v->begin() + static_cast<std::ptrdiff_t>(k), v->end(), better_cand<IdT>);
    v->resize(k);
}

inline void build_lut_exact(
    const float* __restrict__ vec,
    const float* __restrict__ books_t,
    const float* __restrict__ halves,
    int64_t n_sub,
    int64_t dsub,
    float* __restrict__ lut_out) {
    const std::size_t ns = static_cast<std::size_t>(n_sub);
    const std::size_t ds = static_cast<std::size_t>(dsub);
    for (std::size_t s = 0; s < ns; ++s) {
        float* __restrict__ acc = lut_out + s * kCodewords;
        for (std::size_t k = 0; k < kCodewords; ++k) {
            acc[k] = 0.0f;
        }
        const float* __restrict__ v_s = vec + s * ds;
        const float* __restrict__ b_s = books_t + (s * ds) * kCodewords;
        for (std::size_t j = 0; j < ds; ++j) {
            const float vj = v_s[j];
            const float* __restrict__ b_sj = b_s + j * kCodewords;
            for (std::size_t k = 0; k < kCodewords; ++k) {
                acc[k] += vj * b_sj[k];
            }
        }
        if (halves != nullptr) {
            const float* __restrict__ h_s = halves + s * kCodewords;
            for (std::size_t k = 0; k < kCodewords; ++k) {
                acc[k] -= h_s[k];
            }
        }
    }
}

inline void build_shifted_lut(
    const float* __restrict__ q_rot_qi,
    const uint8_t* __restrict__ code_u,
    const float* __restrict__ books_cent,
    int64_t b_c,
    int64_t dsub_c,
    const float* __restrict__ books_res_t,
    const float* __restrict__ halves_res,
    int64_t b_res,
    int64_t dsub_res,
    float* __restrict__ shift_buf,
    float* __restrict__ lut_out) {
    const std::size_t bc = static_cast<std::size_t>(b_c);
    const std::size_t dsc = static_cast<std::size_t>(dsub_c);
    for (std::size_t m = 0; m < bc; ++m) {
        const float* __restrict__ w =
            books_cent + (m * kCodewords + static_cast<std::size_t>(code_u[m])) * dsc;
        const std::size_t off = m * dsc;
        for (std::size_t j = 0; j < dsc; ++j) {
            shift_buf[off + j] = q_rot_qi[off + j] - w[j];
        }
    }
    build_lut_exact(shift_buf, books_res_t, halves_res, b_res, dsub_res, lut_out);
}

// out[i] = sum_{s=0..b-1} lut[s][codes[i * b + s]] for each of `n_rows` code rows, summed left to right
// from 0.0f in `Unroll` interleaved accumulators. AddBase adds `base_score` only after the loop, matching
// `base + adc_exact(...)` in Palette2Index.reference_query to 0 ULP (never seed accumulators with it).
template <int Unroll, bool AddBase>
inline void adc_rows_exact(
    const float* __restrict__ lut,
    const uint8_t* __restrict__ codes,
    std::size_t n_rows,
    std::size_t b,
    float base_score,
    float* __restrict__ out) {
    std::size_t i = 0;
    for (; i + Unroll <= n_rows; i += Unroll) {
        const uint8_t* __restrict__ c = codes + i * b;
        float acc[Unroll] = {};
        for (std::size_t s = 0; s < b; ++s) {
            const float* __restrict__ ls = lut + s * kCodewords;
            for (int u = 0; u < Unroll; ++u) {
                acc[u] += ls[c[static_cast<std::size_t>(u) * b + s]];
            }
        }
        for (int u = 0; u < Unroll; ++u) {
            if constexpr (AddBase) {
                out[i + u] = base_score + acc[u];
            } else {
                out[i + u] = acc[u];
            }
        }
    }
    if constexpr (Unroll > 1) {
        adc_rows_exact<1, AddBase>(lut, codes + i * b, n_rows - i, b, base_score, out + i);
    }
}

int route_hop1_multi_impl(
    int64_t n_queries,
    int64_t k1,
    int64_t b_c,
    int64_t n_routes,
    const float* __restrict__ lut_cent,
    const uint8_t* __restrict__ code_u1,
    const int32_t* __restrict__ p1_list,
    const int32_t* __restrict__ colors1_all,
    const int64_t* __restrict__ route_offsets,
    int32_t* __restrict__ winners_out,
    float* __restrict__ base1_win_out) {
    if (n_queries < 0 || k1 < 1 || k1 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        b_c < 1 || n_routes < 1) {
        return -3;
    }
    if (p1_list == nullptr || colors1_all == nullptr || route_offsets == nullptr) {
        return -3;
    }
    if (route_offsets[0] != 0) {
        return -3;
    }
    for (int64_t r = 0; r < n_routes; ++r) {
        const int32_t p1 = p1_list[r];
        if (p1 < 1 || static_cast<int64_t>(p1) > k1) {
            return -3;
        }
        if (route_offsets[r + 1] != route_offsets[r] + static_cast<int64_t>(p1)) {
            return -3;
        }
    }
    if (n_queries == 0) {
        return 0;
    }
    if (lut_cent == nullptr || code_u1 == nullptr || winners_out == nullptr || base1_win_out == nullptr) {
        return -3;
    }

    const std::size_t K1 = static_cast<std::size_t>(k1);
    const std::size_t BC = static_cast<std::size_t>(b_c);
    const std::size_t total_p1 = static_cast<std::size_t>(route_offsets[n_routes]);

    // Pre-validate all color arrays once before parallel query execution.
    for (int64_t r = 0; r < n_routes; ++r) {
        const int32_t p1 = p1_list[r];
        std::vector<uint8_t> seen(static_cast<std::size_t>(p1), uint8_t{0});
        const int32_t* __restrict__ col = colors1_all + static_cast<std::size_t>(r) * K1;
        for (std::size_t k = 0; k < K1; ++k) {
            const int32_t c = col[k];
            if (c < 0 || c >= p1) {
                return -3;
            }
            seen[static_cast<std::size_t>(c)] = uint8_t{1};
        }
        for (int32_t c = 0; c < p1; ++c) {
            if (!seen[static_cast<std::size_t>(c)]) {
                return -3;
            }
        }
    }

    const int64_t work = n_queries * k1 * b_c;
    const int max_t = omp_get_max_threads();
    const int n_threads = (work < 65536)
                              ? 1
                              : static_cast<int>(std::min<int64_t>({int64_t{64}, static_cast<int64_t>(max_t), n_queries}));
    int status = 0;

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<float> base1_q;
        try {
            base1_q.resize(K1);
        } catch (...) {
            __atomic_store_n(&status, -1, __ATOMIC_RELAXED);
        }

        #pragma omp barrier

        if (__atomic_load_n(&status, __ATOMIC_RELAXED) == 0) {
            #pragma omp for schedule(static)
            for (int64_t qi = 0; qi < n_queries; ++qi) {
                if (__atomic_load_n(&status, __ATOMIC_RELAXED) != 0) {
                    continue;
                }
                const float* __restrict__ lut_c =
                    lut_cent + static_cast<std::size_t>(qi) * BC * kCodewords;
                float* __restrict__ b1_ptr = base1_q.data();

                adc_rows_exact<8, false>(lut_c, code_u1, K1, BC, 0.0f, b1_ptr);

                bool has_nan = false;
                for (std::size_t idx = 0; idx < K1; ++idx) {
                    if (std::isnan(b1_ptr[idx])) {
                        has_nan = true;
                        break;
                    }
                }
                if (has_nan) {
                    __atomic_store_n(&status, -3, __ATOMIC_RELAXED);
                    continue;
                }

                for (int64_t r = 0; r < n_routes; ++r) {
                    const int32_t p1 = p1_list[r];
                    const std::size_t out_off = static_cast<std::size_t>(route_offsets[r]);
                    int32_t* __restrict__ win_q =
                        winners_out + static_cast<std::size_t>(qi) * total_p1 + out_off;
                    float* __restrict__ bwin_q =
                        base1_win_out + static_cast<std::size_t>(qi) * total_p1 + out_off;
                    std::fill(win_q, win_q + p1, int32_t{-1});
                    const int32_t* __restrict__ col = colors1_all + static_cast<std::size_t>(r) * K1;
                    for (int32_t cell = 0; cell < static_cast<int32_t>(k1); ++cell) {
                        const int32_t c = col[cell];
                        const float sk = b1_ptr[cell];
                        if (win_q[c] < 0 || sk > bwin_q[c]) {
                            win_q[c] = cell;
                            bwin_q[c] = sk;
                        }
                    }
                }
            }
        }
    }
    return status;
}

template <typename Cells2T, bool IsL2>
int search_from_hop1_impl(const Palette2SearchArgs& a) {
    const int64_t n_queries = a.n_queries;
    const int64_t k1 = a.k1;
    const int64_t k2 = a.k2;
    if (n_queries < 0 || a.d_eff < 1 || a.b_c < 1 || a.b1 < 1 || a.b2 < 1 || k1 < 1 || a.h1 < 1 || a.p1 < 1 ||
        a.p1 > k1 || k2 < 1 || a.h2 < 1 || a.n_variants < 1 || a.variants == nullptr) {
        return -3;
    }
    if ((a.d_eff % a.b_c) != 0 || (a.d_eff % a.b1) != 0 || (a.d_eff % a.b2) != 0) {
        return -3;
    }

    int64_t max_p2 = 0;
    for (int64_t v = 0; v < a.n_variants; ++v) {
        const Palette2VariantSpec& sp = a.variants[v];
        if (sp.p2 < 1 || sp.p2 > k2 || sp.p2 > 65535 || sp.max_out < 0) {
            return -3;
        }
        if (sp.ptrs1 == nullptr || sp.order2 == nullptr || sp.offsets2 == nullptr || sp.out_lengths == nullptr ||
            sp.out_n_hits == nullptr) {
            return -3;
        }
        if (sp.max_out > 0 && (sp.out_positions == nullptr || sp.out_scores == nullptr)) {
            return -3;
        }
        max_p2 = std::max(max_p2, sp.p2);
    }

    if (n_queries == 0) {
        return 0;
    }
    if (a.q_rot == nullptr || a.lut_cent == nullptr || a.books_res1_t == nullptr || a.books_res2_t == nullptr ||
        a.res_codes1 == nullptr || a.code_u2 == nullptr || a.res_codes2 == nullptr || a.cells2_docs == nullptr ||
        a.winners == nullptr || a.base1_win == nullptr) {
        return -3;
    }
    if (IsL2 && (a.books_cent == nullptr || a.halves_res1 == nullptr || a.halves_res2 == nullptr ||
                 a.code_u1 == nullptr)) {
        return -3;
    }

    const Cells2T* __restrict__ cells2_docs = static_cast<const Cells2T*>(a.cells2_docs);
    [[maybe_unused]] const int64_t dsub_c = a.d_eff / a.b_c;
    const int64_t dsub_1 = a.d_eff / a.b1;
    const int64_t dsub_2 = a.d_eff / a.b2;
    const std::size_t DEFF = static_cast<std::size_t>(a.d_eff);
    const std::size_t BC = static_cast<std::size_t>(a.b_c);
    const std::size_t B1 = static_cast<std::size_t>(a.b1);
    const std::size_t B2 = static_cast<std::size_t>(a.b2);
    const std::size_t H1 = static_cast<std::size_t>(a.h1);
    const std::size_t P1 = static_cast<std::size_t>(a.p1);
    const std::size_t H2 = static_cast<std::size_t>(a.h2);
    const std::size_t MAX_P2 = static_cast<std::size_t>(max_p2);

    const int64_t work = n_queries * (a.p1 * a.h1 * a.b1 + max_p2 * a.h2 * a.b2);
    const int max_t = omp_get_max_threads();
    const int n_threads = (work < 32768)
                              ? 1
                              : static_cast<int>(std::min<int64_t>({int64_t{64}, static_cast<int64_t>(max_t), n_queries}));
    int status = 0;

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<float> scores1;
        std::vector<float> shift_buf;
        std::vector<float> lut_r1;  // IP: query-only residual LUTs, built once per query.
        std::vector<float> lut_r2;
        std::vector<float> lut_row;  // L2: per-cell shifted residual LUT.
        std::vector<float> row2_scores;
        std::vector<uint8_t> hit;
        std::vector<float> best_score2;
        std::vector<uint16_t> target_row2;
        std::vector<Cand<Cells2T>> cand;
        std::vector<Cand<Cells2T>> pick;

        try {
            scores1.resize(P1 * H1);
            if constexpr (IsL2) {
                shift_buf.resize(DEFF);
                lut_row.resize(std::max(B1, B2) * kCodewords);
            } else {
                lut_r1.resize(B1 * kCodewords);
                lut_r2.resize(B2 * kCodewords);
            }
            row2_scores.resize(H2);
            hit.resize(MAX_P2);
            best_score2.resize(MAX_P2);
            target_row2.resize(MAX_P2);
            pick.reserve(std::min<std::size_t>(MAX_P2 * H2, 4096));
        } catch (...) {
            __atomic_store_n(&status, -1, __ATOMIC_RELAXED);
        }

        #pragma omp barrier

        if (__atomic_load_n(&status, __ATOMIC_RELAXED) == 0) {
            #pragma omp for schedule(dynamic, 4)
            for (int64_t qi = 0; qi < n_queries; ++qi) {
                if (__atomic_load_n(&status, __ATOMIC_RELAXED) != 0) {
                    continue;
                }
                const float* __restrict__ q_rot_qi = a.q_rot + static_cast<std::size_t>(qi) * DEFF;
                const float* __restrict__ lut_c = a.lut_cent + static_cast<std::size_t>(qi) * BC * kCodewords;
                const int32_t* __restrict__ win_q = a.winners + static_cast<std::size_t>(qi) * P1;
                const float* __restrict__ bwin_q = a.base1_win + static_cast<std::size_t>(qi) * P1;

                if constexpr (!IsL2) {
                    build_lut_exact(q_rot_qi, a.books_res1_t, nullptr, a.b1, dsub_1, lut_r1.data());
                    build_lut_exact(q_rot_qi, a.books_res2_t, nullptr, a.b2, dsub_2, lut_r2.data());
                }

                // 1. Score Hop-1 rows once for this query (shared across all V Hop-2 variants).
                bool bad = false;
                for (std::size_t r = 0; r < P1; ++r) {
                    const int32_t cell1 = win_q[r];
                    if (cell1 < 0 || static_cast<int64_t>(cell1) >= k1) {
                        bad = true;
                        break;
                    }
                    const float* lut1 = lut_r1.data();
                    if constexpr (IsL2) {
                        build_shifted_lut(
                            q_rot_qi, a.code_u1 + static_cast<std::size_t>(cell1) * BC, a.books_cent, a.b_c, dsub_c,
                            a.books_res1_t, a.halves_res1, a.b1, dsub_1, shift_buf.data(), lut_row.data());
                        lut1 = lut_row.data();
                    }
                    adc_rows_exact<4, true>(
                        lut1, a.res_codes1 + (static_cast<std::size_t>(cell1) * H1) * B1, H1, B1, bwin_q[r],
                        scores1.data() + r * H1);
                }
                if (bad) {
                    __atomic_store_n(&status, -3, __ATOMIC_RELAXED);
                    continue;
                }

                // 2. For each Hop-2 variant: Bridge -> Hop-2 scoring -> Deduplicated Top-K.
                for (int64_t v = 0; v < a.n_variants; ++v) {
                    const Palette2VariantSpec& sp = a.variants[v];
                    const std::size_t P2 = static_cast<std::size_t>(sp.p2);
                    const int64_t* __restrict__ offsets2 = sp.offsets2;

                    std::fill(hit.begin(), hit.begin() + static_cast<std::ptrdiff_t>(P2), uint8_t{0});
                    for (std::size_t r = 0; r < P1 && !bad; ++r) {
                        const std::size_t cell1 = static_cast<std::size_t>(win_q[r]);
                        const uint16_t* __restrict__ ptr_row = sp.ptrs1 + (cell1 * H1) * 2;
                        const float* __restrict__ sc_row = scores1.data() + r * H1;
                        for (std::size_t j = 0; j < H1; ++j) {
                            const uint16_t c2 = ptr_row[2 * j];
                            const uint16_t r2 = ptr_row[2 * j + 1];
                            if (c2 >= static_cast<uint16_t>(sp.p2)) {
                                bad = true;
                                break;
                            }
                            const float s = sc_row[j];
                            if (!hit[c2] || s > best_score2[c2] || (s == best_score2[c2] && r2 < target_row2[c2])) {
                                hit[c2] = uint8_t{1};
                                best_score2[c2] = s;
                                target_row2[c2] = r2;
                            }
                        }
                    }
                    if (bad) {
                        __atomic_store_n(&status, -3, __ATOMIC_RELAXED);
                        break;
                    }

                    int32_t n_hit = 0;
                    for (std::size_t c2 = 0; c2 < P2; ++c2) {
                        n_hit += static_cast<int32_t>(hit[c2]);
                    }
                    sp.out_n_hits[qi] = n_hit;

                    const std::size_t max_out = static_cast<std::size_t>(sp.max_out);
                    if (max_out == 0 || sp.top_k == 0) {
                        sp.out_lengths[qi] = 0;
                        continue;
                    }
                    int64_t* __restrict__ out_pos_q = sp.out_positions + static_cast<std::size_t>(qi) * max_out;
                    float* __restrict__ out_sc_q = sp.out_scores + static_cast<std::size_t>(qi) * max_out;

                    cand.clear();
                    const std::size_t needed_cand = static_cast<std::size_t>(n_hit) * H2;
                    if (needed_cand > cand.capacity()) {
                        try {
                            cand.reserve(needed_cand);
                        } catch (...) {
                            __atomic_store_n(&status, -1, __ATOMIC_RELAXED);
                            break;
                        }
                    }
                    for (std::size_t c2 = 0; c2 < P2 && !bad; ++c2) {
                        if (!hit[c2]) {
                            continue;
                        }
                        const int64_t ord_idx = offsets2[c2] + static_cast<int64_t>(target_row2[c2]);
                        if (ord_idx < offsets2[c2] || ord_idx >= offsets2[c2 + 1] || ord_idx < 0 || ord_idx >= k2) {
                            bad = true;
                            break;
                        }
                        const int64_t cell2 = sp.order2[ord_idx];
                        if (cell2 < 0 || cell2 >= k2) {
                            bad = true;
                            break;
                        }
                        const std::size_t cell2_u = static_cast<std::size_t>(cell2);
                        const uint8_t* __restrict__ cu2 = a.code_u2 + cell2_u * BC;
                        float base2;
                        adc_rows_exact<1, false>(lut_c, cu2, 1, BC, 0.0f, &base2);
                        const float* lut2 = lut_r2.data();
                        if constexpr (IsL2) {
                            build_shifted_lut(
                                q_rot_qi, cu2, a.books_cent, a.b_c, dsub_c, a.books_res2_t, a.halves_res2, a.b2,
                                dsub_2, shift_buf.data(), lut_row.data());
                            lut2 = lut_row.data();
                        }
                        adc_rows_exact<4, true>(lut2, a.res_codes2 + (cell2_u * H2) * B2, H2, B2, base2, row2_scores.data());
                        const Cells2T* __restrict__ docs_row = cells2_docs + cell2_u * H2;
                        for (std::size_t j = 0; j < H2; ++j) {
                            const float sc = row2_scores[j];
                            if (std::isnan(sc)) {
                                bad = true;
                                break;
                            }
                            cand.push_back(Cand<Cells2T>{sc, docs_row[j]});
                        }
                    }
                    if (bad) {
                        __atomic_store_n(&status, -3, __ATOMIC_RELAXED);
                        break;
                    }

                    const std::size_t want_k =
                        (sp.top_k < 0) ? max_out : std::min<std::size_t>(max_out, static_cast<std::size_t>(sp.top_k));
                    const std::vector<Cand<Cells2T>>* selected = &cand;
                    if (sp.top_k > 0 && 4 * want_k < cand.size()) {
                        for (std::size_t m = 4 * want_k;; m = std::min(cand.size(), 2 * m)) {
                            if (m == cand.size()) {
                                keep_top_distinct(&cand, want_k);
                                selected = &cand;
                                break;
                            }
                            std::nth_element(
                                cand.begin(),
                                cand.begin() + static_cast<std::ptrdiff_t>(m),
                                cand.end(),
                                better_cand<Cells2T>);
                            pick.assign(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(m));
                            keep_top_distinct(&pick, want_k);
                            if (pick.size() == want_k) {
                                selected = &pick;
                                break;
                            }
                        }
                    } else {
                        keep_top_distinct(&cand, want_k);
                    }

                    const std::size_t out_n = std::min(selected->size(), max_out);
                    sp.out_lengths[qi] = static_cast<int32_t>(out_n);
                    const Cand<Cells2T>* __restrict__ sel_ptr = selected->data();
                    for (std::size_t j = 0; j < out_n; ++j) {
                        out_pos_q[j] = static_cast<int64_t>(sel_ptr[j].id);
                        out_sc_q[j] = sel_ptr[j].score;
                    }
                    std::fill(out_pos_q + out_n, out_pos_q + max_out, int64_t{-1});
                    std::fill(out_sc_q + out_n, out_sc_q + max_out, 0.0f);
                }
            }
        }
    }
    return status;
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

}  // namespace

extern "C" {

int palette2_route_hop1_multi(
    int64_t n_queries,
    int64_t k1,
    int64_t b_c,
    int64_t n_routes,
    const float* lut_cent,
    const uint8_t* code_u1,
    const int32_t* p1_list,
    const int32_t* colors1_all,
    const int64_t* route_offsets,
    int32_t* winners_out,
    float* base1_win_out) {
    return catch_status([&] {
        return route_hop1_multi_impl(
            n_queries, k1, b_c, n_routes, lut_cent, code_u1,
            p1_list, colors1_all, route_offsets, winners_out, base1_win_out);
    });
}

// Dispatches on `metric_l2` (0 = IP, 1 = L2) and `cells2_width` (4 = int32, 8 = int64 doc ids).
int palette2_search_from_hop1(const Palette2SearchArgs* args) {
    return catch_status([&] {
        if (args == nullptr) {
            return -3;
        }
        const Palette2SearchArgs& a = *args;
        if (a.cells2_width == 4) {
            return a.metric_l2 == 1   ? search_from_hop1_impl<int32_t, true>(a)
                   : a.metric_l2 == 0 ? search_from_hop1_impl<int32_t, false>(a)
                                      : -3;
        }
        if (a.cells2_width == 8) {
            return a.metric_l2 == 1   ? search_from_hop1_impl<int64_t, true>(a)
                   : a.metric_l2 == 0 ? search_from_hop1_impl<int64_t, false>(a)
                                      : -3;
        }
        return -3;
    });
}

}  // extern "C"
