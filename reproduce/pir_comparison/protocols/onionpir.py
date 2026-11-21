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

"""OnionPIRv2.

Paper: Chen & Ren et al., https://eprint.iacr.org/2025/1142 (Sec. 4; ~113-bit security, Sec. 4.1)
Code:  https://github.com/chenyue42/OnionPIRv2  src/includes/database_constants.h, pir.h, utils.cpp
Validated: response/query sizes match the paper's n=2048 parameter set (see validate.py).

Query = one seeded BFV ciphertext expanded by Galois automorphisms; for M > 1024 the extra
dimensions are folded with RGSW, which needs an RGSW(s) key. Response = one mod-switched
ciphertext per plaintext-sized column of the record. We take the cheaper of the two
recommended parameter sets.
"""

from __future__ import annotations

from pir_comparison.common import Cost, ceil_div, poly_bytes

SEED = 32
# name: ring degree, log q, plaintext bits/coeff, response modulus bits, query RGSW gadget,
#       RGSW(s) gadget, Galois-key gadget, expansion tree height     (database_constants.h)
CONFIGS = {
    "n2048_k1_comp": {"N": 2048, "logq": 58, "pt_bits": 12, "resp_bits": 22, "l_ep": 6, "l_key": 10, "l_ks": 8, "H": 10},
    "n4096_k2_mp": {"N": 4096, "logq": 120, "pt_bits": 39, "resp_bits": 50, "l_ep": 5, "l_key": 8, "l_ks": 8, "H": 10},
}
# The paper's own n=2048 set (Sec. 4.1); used only by validate.py.
PAPER_CONFIGS = {"paper_n2048": {"N": 2048, "logq": 60, "pt_bits": 15, "resp_bits": 27, "l_ep": 5, "l_key": 10, "l_ks": 8, "H": 10}}


def _dims(M: int, l_ep: int, H: int) -> int:
    """Number of dimensions (utils.cpp calculate_db_shape): each extra one uses l_ep slots."""
    for d in range(1, 64):
        first = 2 ** ((2**H - l_ep * (d - 1)).bit_length() - 1)
        if first * 2 ** (d - 1) >= M:
            return d
    raise ValueError(M)


def comm(M: int, W: int, P: int, config: str | None = None) -> Cost:
    configs = CONFIGS if config is None else {config: {**CONFIGS, **PAPER_CONFIGS}[config]}
    best = None
    for name, c in configs.items():
        ct = SEED + poly_bytes(c["N"], c["logq"])                   # seeded BFV ct, pir.h get_BFV_size
        galois = c["H"] * c["l_ks"] * (poly_bytes(c["N"], c["logq"]) + SEED)  # pir.h get_bv_galois_key_size
        rgsw_s = 2 * c["l_key"] * ct if _dims(M, c["l_ep"], c["H"]) > 1 else 0  # pir.h get_gsw_key_size
        cols = ceil_div(W, c["N"] * c["pt_bits"] // 8)              # record split into plaintext columns
        response = cols * 2 * poly_bytes(c["N"], c["resp_bits"])    # server.cpp save_resp_to_stream
        cost = Cost(galois + rgsw_s, ct, response, P, notes=name)
        best = cost if best is None or cost.total < best.total else best
    return best
