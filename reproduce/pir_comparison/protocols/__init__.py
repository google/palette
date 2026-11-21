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
