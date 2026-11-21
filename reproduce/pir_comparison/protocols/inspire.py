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

"""InsPIRe, large-record variant.

Paper: "InsPIRe", https://eprint.iacr.org/2025/1352 (Table 1 parameters, Sec. 7.2, Table 4)
Code:  the implementation released with that paper, research/InsPIRe/src/bin/inspire.rs
Validated: matches local 1 GB / 8 GB logs byte-for-byte and paper Table 4 (see validate.py).

Query = LWE vector (one 56-bit scalar per row of a D-row first dimension) + one RGSW(X^k)
ciphertext; the server interpolates up to t <= 32 records per row. Keys = InspiRING packing keys.
Response = one RLWE ciphertext per 4 KiB of payload (3x expansion).
"""

from __future__ import annotations

import math

from pir_comparison.common import Cost, ceil_div, clog2, poly_bytes

D_RING = 2048       # inspire.rs:806-807
LOG_Q = 56          # q = 268369921 * 249561089                inspire.rs:816
LOG_P = 16          # p = 65535, 16 bits/coeff                 inspire.rs:810-813
T_EXP = 3           # InspiRING key gadget                     inspire.rs:815
T_GSW = 3           # RGSW gadget                              params.rs:87
RESP_BITS = 28 + 20  # response moduli q2' = 2^28, q1' = 2^20  params.rs:282-291
T_MAX = 32          # max interpolation degree (noise bound)   inspire.rs:734-760
TILE = D_RING * LOG_P // 8  # 4096 B of payload per plaintext


def comm(M: int, W: int, P: int, dim0: int | None = None) -> Cost:
    """`dim0` forces the first-dimension size (validate.py); default: communication-optimal."""
    group = max(1, TILE // W)                 # small records grouped per plaintext, inspire.rs:823-831
    rows = ceil_div(M, group)
    tiles = ceil_div(W * group, TILE)
    # Smallest power-of-two first dimension with <= T_MAX records per row: halving it saves
    # <= 7 KiB of query but doubles the response (>= 12 KiB).
    dim0 = max(8, 2 ** clog2(dim0 or ceil_div(rows, T_MAX)))
    per_row = ceil_div(rows, dim0)
    t = 1
    while t < per_row and 2 * t <= T_MAX:     # interpolation degree, inspire.rs:834-842
        t *= 2
    cts = tiles * ceil_div(per_row, t)

    key = 2 * T_EXP * poly_bytes(D_RING, LOG_Q)                 # 86,016 B, packing.rs:1938-1945
    query = math.ceil(dim0 * LOG_Q / 8) + 2 * T_GSW * poly_bytes(D_RING, LOG_Q)  # inspire.rs:614-616
    response = cts * poly_bytes(D_RING, RESP_BITS)              # 12,288 B per ciphertext
    return Cost(key, query, response, P, notes=f"dim0={dim0}, t={t}")
