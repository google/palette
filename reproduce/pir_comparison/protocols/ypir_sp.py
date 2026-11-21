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

"""YPIR+SP: YPIR's large-record variant built on SimplePIR.

Paper: Menon & Wu, "YPIR", USENIX Security 2024, https://eprint.iacr.org/2024/270
Code:  https://github.com/menonsamir/ypir  src/params.rs, src/scheme.rs, src/server.rs
Validated: matches local 1 GB / 8 GB logs byte-for-byte (see validate.py).

Query = the b-row of an LWE encryption, one 56-bit scalar per DB row (rows padded to a power of
two, at least 2048). Key = YPIR packing key. Response = one packed RLWE ciphertext per
3,584-byte slice ("instance") of the record. With per-table seeds for the LWE matrix, the P
queries share one secret, so the packing key is sent once per lookup.
"""

from __future__ import annotations

import math

from pir_comparison.common import Cost, ceil_div, clog2, poly_bytes

D = 2048            # params.rs (poly_len)
LOG_Q = 56          # q = 268369921 * 249561089                 params.rs DEFAULT_MODULI
LOG_P = 14          # p = 2^14                                   params.rs params_for_scenario_simplepir
T_EXP = 3           # packing-key gadget (t_exp_left)            params.rs
RESP_BITS = 28 + 20  # response moduli q2' = 2^28, q1' = 2^20   params.rs get_q_prime_1/2


def comm(M: int, W: int, P: int) -> Cost:
    key = 11 * T_EXP * poly_bytes(D, LOG_Q)    # log2(d)=11 matrices, row 1 only (seeded); scheme.rs:167-183
    db_rows = 2 ** max(11, clog2(M))           # server.rs:173
    query = math.ceil(db_rows * LOG_Q / 8)     # scheme.rs:186-198
    instances = ceil_div(8 * W, D * LOG_P)     # 3,584 B of record per instance
    response = instances * poly_bytes(D, RESP_BITS)
    return Cost(key, query, response, P, notes=f"db_rows={db_rows}, instances={instances}")
