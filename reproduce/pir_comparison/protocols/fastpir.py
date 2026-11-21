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

"""FastPIR (the PIR scheme of Addra).

Paper: Ahmad, Yang, Wang, Tiwari, Ren, "Addra", OSDI 2021 (Sec. 4, Fig. 10)
       https://www.usenix.org/conference/osdi21/presentation/ahmad
Code:  https://github.com/ishtiyaque/FastPIR (master) src/bfvparams.h, fastpirparams.cpp, client.cpp, server.cpp
Validated: query/answer/rotation-key sizes match Addra Fig. 10 exactly (see validate.py).

One dimension: the query packs one indicator per row into N/2 SIMD slots per ciphertext; the
server multiplies, then rotates-and-sums the record's columns into one ciphertext, which needs
log2(columns/2) rotation keys. Records over 10 KiB are split into chunks (Addra Sec. 4.4).
Sizes are bit-packed with SEAL seeding where SEAL supports it.
"""

from __future__ import annotations

from pir_comparison.common import Cost, ceil_div, clog2, poly_bytes

N = 4096                    # bfvparams.h POLY_MODULUS_DEGREE
KEY_PRIMES = (60, 49)       # bfvparams.h COEFF_MOD_ARR
DATA_PRIMES = (60,)         # ciphertexts live mod the 60-bit prime (49-bit is the special prime)
PLAIN_BITS = 20             # bfvparams.h PLAIN_BIT
SEED = 64


def comm(M: int, W: int, P: int, raw: bool = False) -> Cost:
    """raw=True: 8 B per coefficient per prime, unseeded (as Addra Fig. 10 reports)."""

    def ct(primes, seeded):
        if raw:
            return 2 * N * len(primes) * 8
        return poly_bytes(N, sum(primes)) + (SEED if seeded else poly_bytes(N, sum(primes)))

    cap = N * PLAIN_BITS // 8                            # 10,240 B per response ciphertext
    chunks = ceil_div(W, cap)
    w = ceil_div(W, chunks)
    w += w % 2                                           # main.cpp:42 pads odd sizes
    cols = 2 * ceil_div(w * 4, PLAIN_BITS)               # fastpirparams.cpp num_columns_per_obj
    rot_keys = clog2(cols // 2)                          # client.cpp: steps -1, -2, -4, ...
    key = rot_keys * ct(KEY_PRIMES, seeded=True)              # one key-level ct per rotation
    query = ceil_div(M, N // 2) * ct(DATA_PRIMES, seeded=True)  # num_query_ciphertext
    response = chunks * ct(DATA_PRIMES, seeded=False)
    return Cost(key, query, response, P, notes=f"chunks={chunks}, rot_keys={rot_keys}")
