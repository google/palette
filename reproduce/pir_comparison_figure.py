#!/usr/bin/env python3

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

"""Data for the PIR protocol comparison figure (Appendix "Selecting a PIR Protocol").

Models the communication of every candidate protocol on every PIR round of the
sweeps in data/current/points.csv and writes

  data/pir_comparison_protocols.csv   one row per protocol in order of publication,
                                      multi-table ReInsPIRe last: quartiles and range
                                      of its total communication relative to the
                                      fetched payload P * W of the round
  data/pir_comparison_rounds.csv      one row per distinct round shape: rows per
                                      table, fetched payload, lowest protocol

It also prints the numbers quoted in the text and in the figure legend.

The protocol models are the `pir_comparison` package on the `pir-comparison`
branch. Check that branch out somewhere and pass the directory that contains
`pir_comparison/`:

    git worktree add /tmp/pir-comparison origin/pir-comparison
    python3 scripts/pir_comparison_figure.py --model-dir /tmp/pir-comparison

Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from reinspire_profile import KEY_BYTES, DEGREE, selector_bits, response_bytes

ROOT = Path(__file__).resolve().parents[1]

# Record layouts of the two designs (bytes).
SKETCH, ADDRESS, HEADER, ITEM_ID = 16, 4, 32, 4
# Multi-table ReInsPIRe, Equation (query-communication).
RING_DEGREE = DEGREE

SPECULATIVE = "Spiral-nf"  # our no-folding variant of Spiral, not validated by its authors; not reported
OURS = "ours"  # multi-table ReInsPIRe
SHORT = {
    "ReInsPIRe": "ReInsPIRe", "RLWEPIR (Peer2PIR)": "RLWEPIR", "InsPIRe": "InsPIRe", "YPIR+SP": "YPIR+SP",
    "HintlessPIR": "HintlessPIR", "VIA": "VIA", "VIA-C (keys sent per lookup)": "VIA-C", "Spiral": "Spiral",
    "Spiral, no folding (speculative)": SPECULATIVE, "OnionPIRv2 (~113-bit)": "OnionPIRv2",
    "SealPIR (d=1)": "SealPIR", "FastPIR": "FastPIR",
}
LABEL = {"RLWEPIR": "RLWEPIR (tree)", OURS: "ReInsPIRe (ours)"}
# Rows of panel (a), oldest first: year of the cited publication, then date of the venue or preprint.
PUBLICATION_ORDER = [
    "SealPIR",      # S&P 2018
    "FastPIR",      # OSDI 2021
    "Spiral",       # S&P 2022
    "YPIR+SP",      # USENIX Security 2024
    "HintlessPIR",  # CRYPTO 2024
    "RLWEPIR",      # S&P 2025
    "OnionPIRv2",   # ePrint 2025/1142
    "InsPIRe",      # S&P 2026
    "VIA",          # S&P 2026
    "VIA-C",        # S&P 2026
    "ReInsPIRe",    # ePrint 2026/1934
    OURS,
]


def rounds_of(row: dict) -> list[tuple[int, int, int]]:
    """(K, P, record bytes) of each PIR round of one configuration."""
    b = int(row["code_bytes"])
    if row["system"] == "palette":
        return [(int(row["K"]), int(row["P"]), int(row["H"]) * b)]
    return [(int(row["K"]), int(row["P"]), int(row["H"]) * (SKETCH + ADDRESS)),
            (int(row["K2"]), int(row["P2"]), HEADER + int(row["H2"]) * (b + ITEM_ID))]


def ours(m: int, w: int, p: int) -> int:
    """Multi-table ReInsPIRe on P tables of M rows of W bytes."""
    bits = selector_bits(m)
    return KEY_BYTES + p * math.ceil(bits * m / 8) + response_bytes(m) * math.ceil(p * math.ceil(w / 2) / RING_DEGREE)


def quantile(values: list[float], q: float) -> float:
    v = sorted(values)
    k = (len(v) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def write_reported_numbers(path, shapes, cache, published, protocols, out_dir):
    """Record the model outputs quoted in prose, tied to their geometry and CSVs."""
    import hashlib
    import json
    from collections import Counter

    from reinspire_profile import PROFILE_ID

    def integer(value):
        return f'{int(value):,}'.replace(',', r'{,}')
    def lowest(shape):
        return min(published, key=lambda name: cache[shape][0][name])
    def winner(shape):
        name = lowest(shape)
        return name if cache[shape][0][name] < cache[shape][2] else 'ours'
    def percent(predicate, group):
        return f'{100*sum(predicate(s) for s in group)/len(group):.0f}'
    def median(values):
        values = sorted(values)
        i = (len(values)-1)/2
        return values[math.floor(i)]*(math.ceil(i)-i)+values[math.ceil(i)]*(i-math.floor(i)) if not i.is_integer() else values[int(i)]

    n = len(shapes)
    overhead = {name: [cache[s][0][name]/(s[1]*s[2]) for s in shapes] for name in published}
    ours_overhead = [cache[s][2]/(s[1]*s[2]) for s in shapes]
    example = (80, 14784, 1066)
    assert example in cache
    others = [cache[example][0][name]/(example[1]*example[2]) for name in ('Spiral','OnionPIRv2','YPIR+SP')]
    spiral = [s for s in shapes if winner(s)=='Spiral']
    keys = [protocols[name](*s).key/(1<<20) for name in ('Spiral','SealPIR','VIA-C') for s in set(shapes) if s[2]==1]
    counts = Counter(winner(s) for s in shapes)
    numbers = {
        'PirRounds':integer(n), 'PirDistinctShapes':integer(len(set(shapes))),
        'PirRowsMin':integer(min(s[0] for s in shapes)), 'PirRowsMax':integer(max(s[0] for s in shapes)),
        'PirRecordMinKiB':f'{min(s[1] for s in shapes)/1024:.2g}',
        'PirRecordMaxMiB':f'{max(s[1] for s in shapes)/(1<<20):.1f}',
        'PirMaxLookups':integer(max(s[2] for s in shapes)),
        'PirPublishedWinPercent':percent(lambda s:lowest(s)=='ReInsPIRe',shapes),
        'PirPublishedMedianOverhead':f"{median(overhead['ReInsPIRe']):.1f}",
        'PirOtherMedianOverhead':f"{min(median(v) for k,v in overhead.items() if k!='ReInsPIRe'):.0f}",
        'PirOursMedianOverhead':f'{median(ours_overhead):.1f}',
        'PirOursImprovedPercent':percent(lambda s:cache[s][0]['ReInsPIRe']>cache[s][2],shapes),
        'PirOursMedianGain':f"{median([cache[s][0]['ReInsPIRe']/cache[s][2] for s in shapes]):.1f}",
        'PirOursWinPercent':f"{100*counts['ours']/n:.0f}",
        'PirShortWinPercent':percent(lambda s:winner(s)=='ours',[s for s in shapes if s[0]<=8192]),
        'PirExampleLookups':integer(example[2]), 'PirExampleRecordKiB':f'{example[1]/1024:.1f}',
        'PirExampleOverhead':f"{cache[example][0]['ReInsPIRe']/(example[1]*example[2]):.1f}",
        'PirExampleOtherMinOverhead':f'{min(others):.1f}', 'PirExampleOtherMaxOverhead':f'{max(others):.1f}',
        'PirKeyMinMiB':f'{min(keys):.0f}', 'PirKeyMaxMiB':f'{max(keys):.0f}',
        'PirSpiralRounds':integer(len(spiral)), 'PirSpiralMinRecordKiB':f'{min(s[1] for s in spiral)/1024:.0f}',
    }
    for name, key in [('ours','Ours'),('ReInsPIRe','Published'),('OnionPIRv2','Onion'),('Spiral','Spiral')]:
        numbers['PirLegend'+key+'Percent'] = f'{100*counts[name]/n:.0f}'
    path = Path(path)
    payload = json.loads(path.read_text())
    payload['pir_comparison'] = {
        'profile_id':PROFILE_ID,
        'key_comparison_lookups':1,
        'geometry_sha256':hashlib.sha256(json.dumps(sorted(shapes),separators=(',',':')).encode()).hexdigest(),
        'csv_sha256':{name:hashlib.sha256((out_dir/name).read_bytes()).hexdigest() for name in ('pir_comparison_protocols.csv','pir_comparison_rounds.csv')},
        'numbers':numbers,
    }
    path.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, type=Path, help="checkout of the pir-comparison branch")
    ap.add_argument("--points", type=Path, default=ROOT / "reproduce/data" / "current" / "points.csv")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reproduce/data")
    ap.add_argument("--numbers-file", type=Path, help="update the prose-number source with model results")
    args = ap.parse_args()

    sys.path.insert(0, str(args.model_dir))
    from pir_comparison.protocols import ORIGINAL, onionpir

    def onion(m: int, w: int, p: int):
        """OnionPIRv2 at the cheapest of its released and published parameter sets."""
        configs = list(onionpir.CONFIGS) + list(onionpir.PAPER_CONFIGS)
        return min((onionpir.comm(m, w, p, config=c) for c in configs), key=lambda c: (not c.feasible, c.total))

    protocols = {SHORT[name]: f for name, f in ORIGINAL.items() if SHORT[name] != SPECULATIVE}
    protocols["OnionPIRv2"] = onion
    published = list(protocols)
    assert sorted(PUBLICATION_ORDER) == sorted([OURS, *protocols])

    with open(args.points, newline="") as f:
        shapes = [(-(-k // p), w, p) for row in csv.DictReader(f) for k, p, w in rounds_of(row)]
    cache: dict[tuple[int, int, int], tuple[dict, dict, int]] = {}
    for shape in set(shapes):
        cost = {n: f(*shape) for n, f in protocols.items()}
        cache[shape] = ({n: c.total for n, c in cost.items()}, {n: c.feasible for n, c in cost.items()}, ours(*shape))
    n = len(shapes)
    ratio = {name: [cache[s][0][name] / cache[s][2] for s in shapes] for name in protocols}

    def total(shape, name):
        return cache[shape][2] if name == OURS else cache[shape][0][name]

    # Panel (a): total communication over the fetched payload P * W, which does not depend on the protocol.
    overhead = {name: [total(s, name) / (s[2] * s[1]) for s in shapes] for name in [OURS, *protocols]}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "pir_comparison_protocols.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["label", "pos", "kind", "p50", "wminus", "wplus", "bminus", "bplus", "median"])
        for pos, name in enumerate(PUBLICATION_ORDER, 1):
            lo, p25, p50, p75, hi = (quantile(overhead[name], q) for q in (0, .25, .5, .75, 1))
            shown = f"{p50:.1f}" if p50 < 10 else f"{p50:.0f}"
            w.writerow([LABEL.get(name, name), pos, "ours" if name == OURS else "pub", f"{p50:.4f}",
                        f"{p50 - lo:.4f}", f"{hi - p50:.4f}", f"{p50 - p25:.4f}", f"{p75 - p50:.4f}", shown])
            print(f"{name:12s} communication / payload: min {lo:6.2f}  p25 {p25:6.2f}  median {p50:6.2f}"
                  f"  p75 {p75:6.2f}  max {hi:7.1f}")

    def lowest_published(shape):
        totals = cache[shape][0]
        return min(published, key=lambda name: totals[name])

    def winner(shape):
        best = lowest_published(shape)
        return best if cache[shape][0][best] < cache[shape][2] else "ours"

    with open(args.out_dir / "pir_comparison_rounds.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["M", "payload", "winner"])
        for m, rec, p in sorted(cache):
            w.writerow([m, f"{p * rec / 2**20:.5f}", winner((m, rec, p))])

    if args.numbers_file is not None:
        write_reported_numbers(args.numbers_file, shapes, cache, published, protocols, args.out_dir)

    def share(pred, group=shapes):
        return 100 * sum(1 for s in group if pred(s)) / len(group)

    wins = {name: sum(1 for s in shapes if winner(s) == name) for name in ["ours"] + published}
    print(f"\nrounds: {n}, distinct shapes: {len(cache)}")
    print("lowest protocol (legend of panel b):",
          ", ".join(f"{k} {v} ({100 * v / n:.1f}%)" for k, v in sorted(wins.items(), key=lambda kv: -kv[1]) if v))
    print(f"published ReInsPIRe is the lowest published protocol in {share(lambda s: lowest_published(s) == 'ReInsPIRe'):.1f}%")
    r = ratio["ReInsPIRe"]
    print(f"published ReInsPIRe / ours: median {quantile(r, .5):.2f}, max {max(r):.1f}, above 1 in {100 * sum(x > 1 for x in r) / n:.1f}%")
    medians = {name: quantile(overhead[name], .5) for name in overhead}
    others = min((name for name in published if name != "ReInsPIRe"), key=medians.get)
    print(f"median communication / payload: ours {medians[OURS]:.2f}, published ReInsPIRe {medians['ReInsPIRe']:.2f}, "
          f"lowest other published protocol {medians[others]:.2f} ({others})")
    short = [s for s in shapes if s[0] <= 8192]
    tall = [s for s in shapes if s[0] > 8192]
    print(f"ours lowest: {share(lambda s: winner(s) == 'ours', short):.1f}% of the {len(short)} rounds with at most 8192 rows, "
          f"{share(lambda s: winner(s) == 'ours', tall):.1f}% of the {len(tall)} others")
    spiral = [s for s in shapes if winner(s) == "Spiral"]
    if spiral:
        print(f"Spiral lowest in {len(spiral)} rounds: records of at least {min(s[1] for s in spiral) / 1024:.1f} KiB, "
              f"payload of at least {min(s[2] * s[1] for s in spiral) / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
