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

"""Spiral family, plus a speculative variant without GSW folding.

Paper: Menon & Wu, "Spiral", IEEE S&P 2022, https://eprint.iacr.org/2022/368 (Sec. 4-5, Tables 1-3)
Code:  https://github.com/menonsamir/spiral (parameter search), https://github.com/menonsamir/spiral-rs
Validated: reproduces the paper's response sizes/rates for 2^14 x 100 KB (see validate.py).

Query = one packed Regev ciphertext (Stream variants upload more ciphertexts instead of keys).
Response = ceil(W / (T^2 d log p / 8)) packed instances. Keys (uploaded per lookup, seeded):
expansion, Regev-to-GSW conversion and packing keys; their size comes from the menus in
spiral_params.py. We pick the menu entry and variant with the smallest total for (M, W, P).

`comm_nofold` (SPECULATIVE): no GSW folding (nu_2 = 0, nu_1 = ceil(log2 M)), so only the
first-dimension expansion keys and the packing key remain. The authors never validated
nu_2 = 0; we reuse their sets validated at a first dimension >= nu_1 (noise only shrinks).
For M > 1024 no validated set exists and the result is marked infeasible.
"""

from __future__ import annotations

from pir_comparison.common import Cost, ceil_div, clog2, poly_bytes
from pir_comparison.protocols import spiral_params as menus

D = 2048
POLY = poly_bytes(D, 56)   # 14,336 B: one R_q element, log q = 56 (paper Sec. 5.1)
SEED = 32                  # ChaCha20 seed replacing the `a` rows (spiral-rs SEED_LENGTH)


def _response(W: int, T: int, logp: int, q2: int) -> int:
    """Packed T x T Regev response, q1 = 4p (paper Thm 3.4, Eq. 5.2, Construction 4.8)."""
    instances = ceil_div(8 * W, T * T * D * logp)
    return instances * (T * T * D * (logp + 2) + T * D * q2) // 8


def comm(M: int, W: int, P: int) -> Cost:
    L = max(10, clog2(M))  # the Spiral authors' search space pads the DB to >= 1024 rows
    options = []
    for (T, logp, LL), (q2, polys) in menus.PACK.items():
        options.append(("SpiralPack", LL, T, logp, q2, polys, 1))
    for (logp, LL), (q2, polys) in menus.BASE.items():
        options.append(("Spiral", LL, 2, logp, q2, polys, 1))
    for (logp, LL), (cts, q2, polys) in menus.STREAM.items():
        options.append(("SpiralStream", LL, 2, logp, q2, polys, cts))
    for (T, logp, LL), (cts, q2, polys) in menus.STREAMPACK.items():
        options.append(("SpiralStreamPack", LL, T, logp, q2, polys, cts))
    best = None
    for name, LL, T, logp, q2, polys, query_cts in options:
        if LL != L:
            continue
        cost = Cost(SEED + polys * POLY, SEED + query_cts * POLY, _response(W, T, logp, q2), P,
                    notes=f"{name} T={T} p=2^{logp} q2={q2}")
        best = cost if best is None or cost.total < best.total else best
    return best


def comm_nofold(M: int, W: int, P: int) -> Cost:
    nu1 = max(1, clog2(M))
    feasible = nu1 <= 10
    query = SEED + ceil_div(2**nu1, D) * POLY
    best = None
    for name, menu in (("SpiralPack", menus.NOFOLD_PACK), ("Spiral", menus.NOFOLD_BASE)):
        for T, logp, q2, t_exp, t_conv, validated_nu1 in menu:
            if validated_nu1 < min(nu1, 10):
                continue
            polys = nu1 * t_exp + (T * T * t_conv if name == "SpiralPack" else 4 * t_conv)
            cost = Cost(SEED + polys * POLY, query, _response(W, T, logp, q2), P, feasible,
                        notes=f"{name} nu2=0 T={T} p=2^{logp} q2={q2}")
            best = cost if best is None or cost.total < best.total else best
    return best

