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

"""Registry of category-5 PIR communication models: comm(M, W, P) -> Cost.

ORIGINAL: published protocols at their own parameters (one module per protocol, each citing
its paper and code).
XPIR (d=1) was evaluated and dropped: worst at every point by 100-1000x.
"""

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

ORIGINAL = {
    "ReInsPIRe": reinspire.comm,
    "RLWEPIR (Peer2PIR)": rlwepir.comm,
    "InsPIRe": inspire.comm,
    "YPIR+SP": ypir_sp.comm,
    "HintlessPIR": hintlesspir.comm,
    "VIA": via.comm_via,
    "VIA-C (keys sent per lookup)": via.comm_via_c,
    "Spiral": spiral.comm,
    "Spiral, no folding (speculative)": spiral.comm_nofold,
    "OnionPIRv2 (~113-bit)": onionpir.comm,
    "SealPIR (d=1)": sealpir.comm,
    "FastPIR": fastpir.comm,
}
