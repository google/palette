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

package main

// Tiptoe's client-local phases around the encrypted ranking round, as in the
// artifact's client (search/embeddings/embed_text.py and protocol/client.go) and
// the accuracy adapter that produced the exported workload:
//
//   route:   v = round(32 q); cluster = argmax_c <v, centroid_c>  (IndexFlatIP)
//   project: emb = clip(round(<v, C_j> / divisor), -16, 15)         (PCA + 5-bit)
//   sort:    SmoothResults + SortByScores over the decrypted cluster scores
//
// The reference values (export targets and int8 queries) were computed with
// float32 BLAS, whose summation order cannot be reproduced; this code sums in
// float64 and reports a disagreement as a near-tie only when the reference choice
// is within float32 rounding of the native one.

import (
    "math"
)

const (
    routeTieRelative  = 1e-4 // relative score gap treated as a float32 near-tie
    projectTieAbsolute = 1e-2 // distance from a rounding boundary treated as a near-tie
)

// quantizeQuery writes round(32 q) (round half to even, as numpy) into v.
func quantizeQuery(q []float32, v []float64) {
    for i, x := range q { v[i] = math.RoundToEven(float64(x) * 32) }
}

// routeCluster returns argmax_c <v, centroid_c> (lowest index on exact ties),
// filling scores[c]. centroids is row-major k x len(v).
func routeCluster(v []float64, centroids []float32, scores []float64) int {
    dim := len(v)
    best := 0
    for c := range scores {
        row := centroids[c*dim : (c+1)*dim]
        s := 0.0
        for j, x := range v { s += x * float64(row[j]) }
        scores[c] = s
        if s > scores[best] { best = c }
    }
    return best
}

// routeNearTie reports whether choosing `want` instead of `got` is within
// float32 rounding of the scores.
func routeNearTie(scores []float64, got, want int) bool {
    gap := scores[got] - scores[want]
    return gap >= 0 && gap <= routeTieRelative*math.Max(1, math.Abs(scores[got]))
}

// projectQuery writes clip(round(<v, C_j> / divisor), -16, 15) into out and
// returns, per coordinate, the distance of the unrounded value from the nearest
// rounding boundary (x.5) in boundary. components is row-major len(v) x len(out).
func projectQuery(v []float64, components []float32, divisor float64, out []int8, boundary []float64) {
    d := len(out)
    for j := range out {
        s := 0.0
        for i, x := range v { s += x * float64(components[i*d+j]) }
        s /= divisor
        frac := s - math.Floor(s)
        boundary[j] = math.Abs(frac - 0.5)
        r := math.RoundToEven(s)
        if r < -16 { r = -16 }
        if r > 15 { r = 15 }
        out[j] = int8(r)
    }
}

// topWithinCluster keeps the first k positions of a score order that fall inside
// the cluster's real rows (count), preserving order.
func topWithinCluster(order []uint64, count uint64, k int) []uint64 {
    top := make([]uint64, 0, k)
    for _, i := range order {
        if i < count {
            top = append(top, i)
            if len(top) == k { break }
        }
    }
    return top
}
