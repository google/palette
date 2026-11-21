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

"""SealPIR (d = 1).

Paper: Angel, Chen, Laine, Setty, IEEE S&P 2018, https://eprint.iacr.org/2017/1142 (Sec. 2, 6-7)
Code:  https://github.com/microsoft/SealPIR (master) src/pir.cpp, pir_client.cpp, pir_server.cpp, main.cpp
Validated: 2018 parameters reproduce the paper's 2.9 MB Galois keys and Addra Fig. 10's d=1
query/answer sizes (see validate.py).

One dimension: the query is ceil(#plaintexts / N) seeded BFV ciphertexts, expanded with log2(N)
Galois keys. Records larger than one plaintext (10 KiB) are split into chunks that share the
query; each chunk returns one ciphertext (paper Sec. 2; the code itself asserts W <= 10 KiB).
Sizes are bit-packed with SEAL seeding where SEAL supports it (raw=True: 8 B per coefficient
per prime, unseeded, as the papers report).
"""

from __future__ import annotations

import math

from pir_comparison.common import Cost, ceil_div, poly_bytes

SEED = 64   # SEAL seed replacing a uniform polynomial


def comm(M: int, W: int, P: int, *, N=4096, logt=20, data_primes=(36, 36), special_prime=37,
         reply_primes=(36,), raw=False) -> Cost:
    """Defaults = current code: N = 4096 (main.cpp:19), logt = 20 (main.cpp:22),
    BFVDefault(4096) = 36+36+37-bit primes (pir.cpp:37, last = special prime), replies
    mod-switched to one prime (pir_server.cpp:169)."""
    key_primes = (*data_primes, special_prime)

    def ct(primes, seeded):
        if raw:
            return 2 * N * len(primes) * 8
        return poly_bytes(N, sum(primes)) + (SEED if seeded else poly_bytes(N, sum(primes)))

    # log2(N) Galois keys (pir_client.cc:248); each is one key-level ciphertext per data prime.
    key = int(math.log2(N)) * len(data_primes) * ct(key_primes, seeded=True)
    cap = N * logt // 8                                    # 10,240 B per plaintext
    chunks = ceil_div(W, cap)
    per_pt = N // ceil_div(8 * ceil_div(W, chunks), logt)  # records per plaintext, pir.cpp:151-156
    query_cts = ceil_div(ceil_div(M, per_pt), N)           # pir_client.cpp:39
    query = query_cts * ct(data_primes, seeded=True)
    response = chunks * ct(reply_primes, seeded=False)
    return Cost(key, query, response, P, notes=f"chunks={chunks}, query_cts={query_cts}")
