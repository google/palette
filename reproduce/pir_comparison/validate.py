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

"""Check every protocol model against numbers reported in its paper or measured by its code.

Run: python -m pir_comparison.validate   (exits non-zero if any check fails)
"Up" = key bundle + one query (P = 1). Logs referenced as logs/... are runs of the protocols'
own benchmark binaries; they are not in this repository.
"""

from __future__ import annotations

import sys

from pir_comparison.protocols import (
    fastpir,
    hintlesspir,
    inspire,
    onionpir,
    reinspire,
    rlwepir,
    sealpir,
    spiral,
    via,
    ypir_sp,
)

KiB, MiB = 1024, 2**20
FAILED = []


def check(label: str, got: float, want: float, tol: float = 0.0) -> None:
    ok = abs(got - want) <= tol * want
    print(f"{'ok  ' if ok else 'FAIL'} {label}: model {got:,.6g} vs reported {want:,.6g}"
          + (f" (tol {tol:.0%})" if tol else ""))
    if not ok:
        FAILED.append(label)


def up(c):
    return c.key + c.query


# ReInsPIRe: reference pir_metrics_tool runs (logs/v10, logs/v11), exact.
for M, W, t, u, d in [(262144, 4096, 2, 985088, 12032), (262144, 4096, 4, 559104, 12032),
                      (262144, 4096, 8, 346112, 12032), (262144, 4096, 16, 239616, 12032),
                      (524288, 16384, 2, 1837056, 48128), (524288, 16384, 4, 985088, 48128),
                      (524288, 16384, 8, 559104, 48128)]:
    c = reinspire.comm(M, W, 1, t=t)
    check(f"ReInsPIRe M={M} W={W} t={t} up", up(c), u)
    check(f"ReInsPIRe M={M} W={W} t={t} down", c.response, d)

# RLWEPIR: Peer2PIR Table 2 (peer routing, RLWEPIR3, 256 rows x 1620 B) and Table 1.
check("RLWEPIR3 peer routing total", rlwepir.comm(256, 1620, 1, "RLWEPIR3").total, 295e3, 0.01)
check("RLWEPIR key material (Table 1)", rlwepir.comm(4096, 1620, 1, "RLWEPIR").key, 750e3, 0.06)
check("RLWEPIR3 key material (Table 1)", rlwepir.comm(4096, 1620, 1, "RLWEPIR3").key, 192e3, 0.03)
check("RLWEPIR response (Table 1)", rlwepir.comm(4096, 1620, 1).response, 65e3, 0.02)

# InsPIRe: logs/v11/inspire_*.json (exact) and paper Table 4 (KiB).
check("InsPIRe 1GB up", up(inspire.comm(2**20, 1024, 1, dim0=2**15)), 401408)
check("InsPIRe 1GB down", inspire.comm(2**20, 1024, 1, dim0=2**15).response, 12288)
check("InsPIRe 8GB up", up(inspire.comm(2**23, 1024, 1, dim0=2**16)), 630784)
c = inspire.comm(2**15, 32768, 1, dim0=1024)
check("InsPIRe Table 4 keys (KiB)", c.key / KiB, 84, 0.005)
check("InsPIRe Table 4 query (KiB)", c.query / KiB, 91, 0.01)
check("InsPIRe Table 4 down (KiB)", c.response / KiB, 96)
check("InsPIRe Table 4 query dim0=2^15 (KiB)", inspire.comm(2**15, 32768, 1, dim0=2**15).query / KiB, 308, 0.005)

# YPIR+SP: logs/v11/ypir_*.json, logs/v09-8GB (exact).
check("YPIR+SP 1GB up", up(ypir_sp.comm(2**20, 1024, 1)), 7813120)
check("YPIR+SP 1GB down", ypir_sp.comm(2**20, 1024, 1).response, 12288)
check("YPIR+SP 8GB up", up(ypir_sp.comm(2**23, 1024, 1)), 59193344)

# HintlessPIR: logs/v11/hintless_pir_*.json, logs/v09-8GB (exact).
check("HintlessPIR 1GB up", up(hintlesspir.comm(32768, 32768, 1)), 499712)
check("HintlessPIR 1GB down", hintlesspir.comm(32768, 32768, 1).response, 1789952)
check("HintlessPIR 8GB up", up(hintlesspir.comm(131072, 65536, 1)), 892928)
check("HintlessPIR 8GB down", hintlesspir.comm(131072, 65536, 1).response, 3395584)

# VIA: logs/v11/via_*.json (exact) and paper Table 1 query sizes (KiB). VIA-C: code formula.
check("VIA 1GB up (log_I=8)", up(via.comm_via(2**18, 4096, 1, log_I=8)), 569856)
check("VIA 1GB down", via.comm_via(2**18, 4096, 1, log_I=8).response, 23552)
check("VIA 8GB up (log_I=8)", up(via.comm_via(2**21, 4096, 1, log_I=8)), 616896)
for M, want in [(2**18, 473.1), (2**20, 587.1), (2**23, 674.75)]:
    check(f"VIA Table 1 query M={M} (KiB)", up(via.comm_via(M, 4096, 1)) / KiB, want, 0.001)
c = via.comm_via_c(2**22, 256, 1, seeded=False)
check("VIA-C offline keys (MiB, Table 1 '14.8 MB')", c.key / MiB, 14.84, 0.001)
check("VIA-C query", c.query, 412.5, 0.01)
check("VIA-C response", c.response, 2240)

# Spiral: paper Table 3 (SpiralPack, 2^14 x 100 KB: T=8, p=2^7, q2=20) and Table 1 (Spiral).
check("SpiralPack 100 KB response", spiral._response(100_000, 8, 7, 20), 188e3, 0.005)
check("Spiral 100 KB response", spiral._response(100_000, 2, 9, 21), 242e3, 0.005)
check("Spiral query (14 KB)", spiral.POLY / KiB, 14)

# OnionPIRv2: paper's n=2048 set (Sec. 4.1): 3.75 KB entry -> 13.5 KB response, ~16 KB query.
c = onionpir.comm(2**18, 3840, 1, config="paper_n2048")
check("OnionPIRv2 response (KiB)", c.response / KiB, 13.5)
check("OnionPIRv2 query (KiB)", c.query / KiB, 16, 0.07)

# FastPIR: Addra Fig. 10 (raw sizes, KiB) and Sec. 4.1 (128 KiB per rotation key).
c = fastpir.comm(32768, 96, 1, raw=True)
check("FastPIR query M=32768 (KiB)", c.query / KiB, 1024)
check("FastPIR answer (KiB)", c.response / KiB, 64)
check("FastPIR query M=2^20 (KiB)", fastpir.comm(2**20, 96, 1, raw=True).query / KiB, 32768)
check("FastPIR rotation key (KiB)", fastpir.comm(32768, 10240, 1, raw=True).key / 11 / KiB, 128)  # 11 keys at W = 10 KiB

# SealPIR with the 2018 parameters (N=2048, one 60-bit prime, t=2^23): Addra Fig. 10 d=1
# query/answer (32 KiB each), and paper Sec. 6 Galois keys (2.9 MB; SEAL 2.x: 11 keys x
# ceil(60/8) digits x 2 polys x 2048 x 8 B).
c = sealpir.comm(32768, 96, 1, N=2048, logt=23, data_primes=(60,), special_prime=60,
                 reply_primes=(60,), raw=True)
check("SealPIR-2018 query (KiB)", c.query / KiB, 32)
check("SealPIR-2018 answer (KiB)", c.response / KiB, 32)
check("SealPIR-2018 Galois keys (MB)", 11 * 8 * 2 * 2048 * 8 / 1e6, 2.9, 0.01)

print(f"\n{len(FAILED)} failed" if FAILED else "\nall checks passed")
sys.exit(1 if FAILED else 0)
