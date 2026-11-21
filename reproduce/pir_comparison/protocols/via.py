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

"""VIA and VIA-C.

Paper: "VIA: Communication-Efficient Single-Server PIR", https://eprint.iacr.org/2025/2074
       (Sec. 3.2, Fig. 4/6/8, Sec. 5.1, Table 1, App. B Tables 4-6)
Code:  the implementation released with that paper, src/core.hpp, src/functions.cpp
       (printInfoVIA / printInfoVIA_C)
Validated: VIA matches the local logs byte-for-byte and paper Table 1; VIA-C matches the
code's size formula (see validate.py).

VIA: DMux/CMux tree over an I x J database; the query carries RLWE/RGSW selection bits, the
server stops s CMux levels early and returns 2^s small-ring ciphertexts (512 B payload each).
VIA-C: the query is a few LWE scalars, but the client needs ~15 MB of conversion keys that the
server would normally store; here they are uploaded with every lookup (seeded, ~7.6 MB).
"""

from __future__ import annotations

from pir_comparison.common import Cost, ceil_div, clog2, poly_bytes

N1, N2 = 2048, 512   # ring degrees                                 core.hpp
SLOTS = N1 // N2     # 4 records per DB element (sub-ring slots)      paper Fig. 4


def comm_via(M: int, W: int, P: int, log_I: int | None = None) -> Cost:
    """`log_I` forces the row split (validate.py); default fitted to paper App. B Table 4."""
    LOG_Q1, LOG_Q2, LOG_Q3, LOG_Q4 = 57, 35, 31, 15   # core.hpp; paper App. B
    DMUX_L, CMUX_L, RSK_L = 2, 4 + 3, 4               # gadget lengths, paper Table 5
    resp_ct = poly_bytes(N2, LOG_Q3 + LOG_Q4)         # 2,944 B for 512 B of payload
    s = max(3, clog2(ceil_div(W, N2)))                # 2^s response cts (code uses s = 3)
    B = clog2(ceil_div(M, SLOTS))                     # selection bits
    if log_I is None:
        log_I = min(max(B + s - 13, min(3, B)), min(9, B))
    log_J = max(0, B - log_I)                          # CMux levels executed
    t = min(3, log_I)                                  # first t DMux levels pre-expanded by client

    key = RSK_L * poly_bytes(N1, LOG_Q2)               # ring-switching key (VIA sends it per query)
    query = (2**t * poly_bytes(N1, LOG_Q1)                       # pre-expanded DMux level
             + (log_I - t) * 2 * DMUX_L * poly_bytes(N1, LOG_Q1)  # RGSW row bits
             + log_J * CMUX_L * poly_bytes(N2, LOG_Q2))           # RGSW column bits
    return Cost(key, query, 2**s * resp_ct, P, notes=f"log I={log_I}, log J'={log_J}, s={s}")


def comm_via_c(M: int, W: int, P: int, seeded: bool = True) -> Cost:
    """`seeded=False` counts conversion keys as the code does (both halves; 14.84 MiB)."""
    LOG_Q1, LOG_Q3, LOG_Q4 = 75, 23, 12               # core.hpp; paper App. B
    QUERY_L, CONV_L, RSK_L = 2, 18, 8                 # gadget lengths, paper Table 6
    conv = 2 * 11 * CONV_L * (1 if seeded else 2) * poly_bytes(N1, LOG_Q1)  # 22 LWE->RLWE keys
    to_rgsw = CONV_L * poly_bytes(N1, LOG_Q1)          # RLWE->RGSW key RLev(S1^2)
    rsk = RSK_L * poly_bytes(N2, LOG_Q3)               # response ring-switching key
    s = clog2(ceil_div(W, 256))                        # 256 B payload per response ct
    B = clog2(ceil_div(M, SLOTS)) + 2                  # selection bits + log2(N1/N2) rotation bits
    query = -(-QUERY_L * B * LOG_Q1 // 8)              # LWE bodies only, paper Fig. 6
    return Cost(conv + to_rgsw + rsk, query, 2**s * poly_bytes(N2, LOG_Q3 + LOG_Q4), P,
                notes=f"s={s}")
