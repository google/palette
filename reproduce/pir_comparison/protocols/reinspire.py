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

"""ReInsPIRe, original protocol and parameters.

Paper: InsPIRe / ReInsPIRe, https://eprint.iacr.org/2025/1352
Code:  the implementation released with that paper (`pir/`, metrics in `pir_metrics_tool.cc`)
Validated: matches 7 logged runs of `pir_metrics_tool` byte-for-byte (see validate.py).

Query = one 52-bit LWE scalar per first-dimension row, plus an RGSW(X^shift) ciphertext when
polynomial interpolation of degree t > 1 folds t rows together. Response = one packed RLWE
ciphertext per 4 KiB tile of the record. All `a` parts come from a public seed (CRS), so only
`b` parts are sent.
"""

from __future__ import annotations

import math

from pir_comparison.common import Cost, ceil_div, poly_bytes

D = 2048            # ring degree                         pir_metrics_tool.cc:54
LOG_Q = 52          # q = 2^52, scalars sent at 52 bits    pir_metrics_tool.cc:79
LOG_P = 16          # p = 65535                           pir_metrics_tool.cc:83,108
Q1_BITS = 16 + 11 + 2   # response mask modulus 2^29       pir_metrics_tool.cc:110
Q2_BITS = 16 + 2        # response body modulus 2^18       pir_metrics_tool.cc:111
RGSW_DIGITS = 3     # RGSW gadget 3 x 19 bits              pir_metrics_tool.cc:84-85
PACK_DIGITS = 2     # packing-key gadget 2 x 19 bits       pir_metrics_tool.cc:56-57
TILE = D * 2        # 4096 B of record per plaintext       pir_metrics_tool.cc:142
POLY = poly_bytes(D, LOG_Q)   # 13,312 B, b-part of one seeded RLWE ciphertext
T_MAX = 32          # interpolation degree t <= 32: largest value exercised by the
                    # code's tests (pir_server_test.cc:62); noise grows with t


def comm(M: int, W: int, P: int, t: int | None = None) -> Cost:
    """`t` forces the interpolation degree (used by validate.py); default: communication-optimal."""
    key = 2 * PACK_DIGITS * POLY  # 2 key-switching matrices (automorphisms 5, 2d-1); pir_client.cc:229-262
    # Records smaller than a tile are packed floor(4096/W) per entry (client-side layout).
    if W < TILE:
        rows, tiles = ceil_div(M, TILE // W), 1
    else:
        rows, tiles = M, ceil_div(W, TILE)

    def query(t: int) -> int:  # t = interpolation degree (power of two)
        first_dim = math.ceil(ceil_div(rows, t) * LOG_Q / 8)     # pir_client.cc:159-161
        rgsw = 2 * RGSW_DIGITS * POLY if t > 1 else 0            # pir_client.cc:177-214
        return first_dim + rgsw

    if t is None:
        t = min((2**i for i in range(T_MAX.bit_length())), key=query)
    response = tiles * poly_bytes(D, Q1_BITS + Q2_BITS)           # 12,032 B per tile
    return Cost(key, query(t), response, P, notes=f"t={t}, tiles={tiles}")
