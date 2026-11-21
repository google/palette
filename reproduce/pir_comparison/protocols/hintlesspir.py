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

"""HintlessPIR: SimplePIR with the hint handled by an RLWE linear-PIR (LinPIR).

Paper: Li, Micciancio, Raykova, Schultz-Wu, https://eprint.iacr.org/2023/1733
Code:  the implementation released with that paper (hintless_pir),
       hintless_simplepir/hintless_simplepir_benchmarks.cc:44-63 (parameters),
       hintless_simplepir/serialization.proto, client.cc, linpir/{client,server,database}.cc
Validated: matches the local 1 GB / 8 GB numbers byte-for-byte (see validate.py).

Records are DB columns of 1-byte LWE entries; a query selects one column and the response is
that column plus a LinPIR answer for the hint rows. With a shared secret (common LinPIR seeds,
per-table LWE seeds), the Galois key and the LinPIR encryption of the LWE secret are sent once
per lookup. Download uses the paper's formula (parse_hintlesspir.py, which produced the local
tables); the released code sends ~3.4x more LinPIR data at 1 GB.
"""

from __future__ import annotations

from pir_comparison.common import Cost, ceil_div, poly_bytes

LWE_Q_BITS = 32     # LWE modulus 2^32 (uint32 query/response)     benchmarks.cc:44-63
N = 4096            # RLWE ring degree
LOG_Q = 45 + 45     # two 45-bit RLWE primes
K_T = 2             # two plaintext moduli -> two LinPIR instances (CRT)
GADGET = 2 * 3      # gadget base 2^16 -> 3 digits per prime


def comm(M: int, W: int, P: int) -> Cost:
    galois_key = GADGET * poly_bytes(N, LOG_Q)       # 276,480 B, b-parts only (seeded)
    linpir_ct = K_T * poly_bytes(N, LOG_Q)           # 92,160 B, encrypts the LWE secret
    key = galois_key + linpir_ct

    def cost(k: int) -> tuple[int, int]:             # k records stacked per column
        rows, cols = k * W, ceil_div(M, k)           # 8-bit plaintext: 1 record byte per entry
        query = cols * LWE_Q_BITS // 8
        response = rows * LWE_Q_BITS // 8 + 2 * K_T * (rows + N) * LOG_Q // 8
        return query, response

    k = min(range(1, M + 1), key=lambda k: sum(cost(k)))
    query, response = cost(k)
    return Cost(key, query, response, P, notes=f"{k} record(s) per column")
