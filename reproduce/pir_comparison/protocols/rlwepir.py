# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RLWEPIR, original protocol (Peer2PIR).

Paper: "Peer2PIR", IEEE S&P 2025, https://arxiv.org/abs/2405.17307
       (Sec. 8.2, Alg. 4, App. D Alg. 5, Table 1)
Code:  https://github.com/dettanym/private-zikade  pir/simple_rlwe.go, pir/simple_rlwe_helpers.go
       (Go, Lattigo v5.0.2 BGV). Note: the `rlwepir` vendored by this repo is Palette's rewrite.
Validated: within 0.3-5% of Peer2PIR Tables 1-2 (see validate.py).

Single dimension: rows padded to 2^L, query = X^i in max(1, 2^L/4096) ciphertexts expanded by
Galois automorphisms (SealPIR-style tree). Response = uncompressed BGV ciphertexts at
1 record byte per coefficient (16x expansion). Sizes are Lattigo's serialized sizes, measured.
Upload follows the paper's seeded accounting (request / 2); Lattigo itself does not seed.
"""

from __future__ import annotations

from pir_comparison.common import Cost, ceil_div, clog2

N = 4096            # ring degree; Q = 54-bit prime, P = 55-bit special prime   simple_rlwe_helpers.go:32-37
PT_BYTES = 4096     # floor(log2 t)//8 = 1 B/coeff for t = 40961                  simple_rlwe.go:58,65
PARAMS = 205        # serialized BGV parameters, sent per request (measured)      simple_rlwe.go:97
CT = 65_835         # serialized ciphertext (measured)
VEC_HDR = 8         # vector length prefix (measured)
GALOIS_KEY = 131_192  # serialized Galois key, 1 digit x (Q+P) (measured)
KEYSET_HDR = 6
SEED_FACTOR = 2     # paper accounting halves the request: benchmarking_test.go:181-183
# Published key sets: RLWEPIR = one key per expansion level; RLWEPIR3/2 = fixed 3/2 keys
# (simple_rlwe_helpers.go:79-83). We use whichever is cheapest for the shape.
VARIANTS = {"RLWEPIR": None, "RLWEPIR3": 3, "RLWEPIR2": 2}


def comm(M: int, W: int, P: int, variant: str | None = None) -> Cost:
    """`variant` forces one key set (used by validate.py); default: cheapest."""
    L = clog2(M)
    query_cts = 2 ** max(0, L - 12)                    # simple_rlwe.go:187-193
    depth = L - clog2(query_cts)
    query = (VEC_HDR + query_cts * CT) // SEED_FACTOR
    response = VEC_HDR + ceil_div(W, PT_BYTES) * CT    # simple_rlwe_helpers.go:116-119
    best = None
    for name, fixed in VARIANTS.items():
        if variant and name != variant:
            continue
        n_keys = 0 if depth == 0 else (fixed or depth)
        key = (PARAMS + KEYSET_HDR + n_keys * GALOIS_KEY) // SEED_FACTOR
        cost = Cost(key, query, response, P, notes=name)
        best = cost if best is None or cost.total < best.total else best
    return best
