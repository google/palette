# PIR backends for Palette: communication comparison

This directory asks which single-server PIR protocols best serve Palette's retrieval workload.
It compares communication only.

## Narrative: which PIR protocols can scale Palette?

**The workload.** Palette turns one ANN query into **P simultaneous plain-PIR lookups**. Each
lookup reads one record of W bytes from a different color table with M rows. Across the paper's
configurations there are 190 distinct (M, W) shapes, shown below. Each shape comes with its own
P. The list is [`data/paper_shapes.csv`](data/paper_shapes.csv), an archived export of the
shapes behind an earlier version of the paper's figures; it is kept verbatim and is not recomputed.

Three properties shape the choice of protocol:
- **Records are large:** W = 1–512 KiB.
- **Tables are short:** M = 16–64 Ki rows, usually a few thousand or fewer, so recursion buys little.
- **Many queries arrive at once:** P ranges from 1 to 8,270. Per-query overheads are multiplied
  by P, while one key bundle can be shared by all P queries.

Existing protocols fall into five categories against this workload:

1. **Too theoretical:** e.g. doubly efficient PIR. Not practical yet, so excluded.
2. **Payloads too small:** DoublePIR, base YPIR, Respire, InsPIRe₀, InsPIRe⁽²⁾, and small-record
   batch PIR. They are built for records of bytes up to ~256 B. Excluded.
3. **Server stores per-client keys:** e.g. Spiral, OnionPIR, SealPIR, FastPIR, VIA-C. Per-client
   server state does not scale, so these are included with **keys uploaded in every lookup**,
   which places them in category 5.
4. **Client stores state:** the client keeps hints or preprocessing that must be maintained
   between queries, e.g. SimplePIR, Plinko, Piano. One hint per table competes with Palette's
   client budget Γ. Evaluated later.
5. **Stateless / hintless:** no client state and no per-client server state, e.g. ReInsPIRe,
   InsPIRe, YPIR+SP, HintlessPIR, VIA, RLWEPIR, plus category 3 with keys sent per lookup.
   **Evaluated here.**

## Method

- **Cost per lookup:** `key + P · (query + response)`, implemented in [`common.py`](common.py).
- **Key bundle:** sent once per lookup and shared by its P queries. It is never reused across
  lookups, because the server keeps no client state. Sharing across tables only needs a
  different public seed (CRS) per table, and every protocol can do that.
- **Plain PIR:** each protocol runs P independent queries with its **original published
  parameters**, at the communication-optimal setting of its own knobs.
- **Batched variants (this work):** ReInsPIRe and RLWEPIR with batching across the P tables
  (grouped selectors and cross-color response packing), listed separately at the bottom.
- **Models:** one file per protocol in [`protocols/`](protocols/). Each cites its paper and code
  (file:line) for every constant. [`validate.py`](validate.py) checks every model against numbers
  reported by the paper or measured with each protocol's released code. All 53 checks pass, most byte-exact.
- **The 16 points:** [`points.py`](points.py) splits the 190 shapes into 4 × 4 quartile cells over
  log W and log M and keeps the shape closest to each cell's median. See
  [`data/points16.csv`](data/points16.csv).
- **Excluded:** XPIR (d=1) was the most expensive protocol at every point, by 100–1000×.

## Results

Total communication per lookup, in MiB. † = outside the protocol's validated parameters.
Bold = best original protocol at that point (top block), or a batched variant beating every original
protocol (bottom block). All bytes are in [`results/communication.csv`](results/communication.csv).
This table is an archived result of this analysis: the two rows of the batched variants came from
an earlier byte model of those variants that is not part of this tree, so the table is kept as
recorded rather than regenerated. The paper's PIR comparison figure does not use it; it models
multi-table ReInsPIRe directly in `reproduce/pir_comparison_figure.py`.

| point | S01 | S02 | S03 | S04 | S05 | S06 | S07 | S08 | S09 | S10 | S11 | S12 | S13 | S14 | S15 | S16 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| M | 711 | 2,841 | 18,383 | 159 | 89 | 634 | 2,551 | 10,194 | 11,338 | 80 | 635 | 2,559 | 14,080 | 2,161 | 639 | 181 |
| W (B) | 2,208 | 2,208 | 2,336 | 2,920 | 4,256 | 7,296 | 7,296 | 7,584 | 9,072 | 14,784 | 14,784 | 14,784 | 50,560 | 84,672 | 120,720 | 157,568 |
| P | 88 | 22 | 17 | 278 | 707 | 270 | 67 | 8 | 3 | 1,066 | 133 | 33 | 18 | 7 | 4 | 9 |

| protocol | S01 | S02 | S03 | S04 | S05 | S06 | S07 | S08 | S09 | S10 | S11 | S12 | S13 | S14 | S15 | S16 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| *payload P·W* | 0.19 | 0.05 | 0.04 | 0.77 | 2.87 | 1.88 | 0.47 | 0.06 | 0.03 | 15.03 | 1.88 | 0.47 | 0.87 | 0.57 | 0.46 | 1.35 |
| ReInsPIRe | **1.45** | **0.69** | **1.60** | **3.51** | **16.67** | **7.31** | **2.65** | **0.74** | **0.36** | **49.51** | **6.68** | **2.09** | **4.16** | **1.83** | **1.44** | **4.09** |
| RLWEPIR (Peer2PIR) | 8.41 | 2.20 | 5.46 | 26.31 | 111 | 42.51 | 10.64 | 2.13 | 1.07 | 301 | 37.70 | 9.45 | 17.08 | 9.57 | 7.79 | 22.45 |
| InsPIRe | 8.35 | 2.16 | 1.79 | 26.16 | 74.69 | 28.62 | 7.21 | 0.95 | 0.44 | 138 | 17.25 | 4.36 | 4.36 | 2.38 | 1.82 | 4.93 |
| YPIR+SP | 2.69 | 1.31 | 4.37 | 7.51 | 26.69 | 13.63 | 4.64 | 1.61 | 0.88 | 77.49 | 10.06 | 3.29 | 5.58 | 2.61 | 2.10 | 5.21 |
| HintlessPIR | 25.14 | 6.73 | 6.39 | 87.32 | 265 | 141 | 35.62 | 4.90 | 2.28 | 925 | 116 | 29.27 | 47.01 | 29.34 | 23.63 | 68.21 |
| VIA | 18.39 | 5.28 | 4.85 | 49.70 | 132 | 62.41 | 17.52 | 2.36 | 1.16 | 246 | 36.73 | 10.13 | 13.13 | 7.15 | 3.65 | 14.38 |
| VIA-C (keys sent per lookup) | 10.62 | 8.35 | 8.18 | 17.13 | 56.01 | 26.10 | 12.19 | 8.14 | 8.00 | 153 | 25.80 | 12.11 | 17.44 | 15.25 | 11.97 | 27.28 |
| Spiral | 6.12 | 4.77 | 5.96 | 10.95 | 24.69 | 13.98 | 7.39 | 5.16 | 2.60 | 60.35 | 12.03 | 6.90 | 8.80 | 5.71 | 3.70 | 8.09 |
| Spiral, no folding (speculative) | 2.89 | 1.63† | 4.85† | 7.61 | 20.65 | 11.25 | 4.43† | 1.97† | 1.31† | 56.19 | 8.00 | 3.29† | 5.98† | 2.93† | 2.29 | 4.16 |
| OnionPIRv2 (~113-bit) | 3.33 | 1.97 | 1.84 | 8.07 | 26.36 | 13.67 | 4.53 | 1.79 | 1.56 | 73.52 | 10.17 | 3.66 | 4.96 | 3.62 | 2.91 | 6.29 |
| SealPIR (d=1) | 7.47 | 2.83 | 3.07 | 20.84 | 51.03 | 20.28 | 5.99 | 2.41 | 1.70 | 114 | 15.31 | 4.76 | 6.98 | 3.74 | 3.11 | 6.66 |
| FastPIR | 8.22 | 3.06 | 5.97 | 24.98 | 62.71 | 24.33 | 8.45 | 2.23 | 1.29 | 157 | 20.08 | 6.39 | 9.56 | 4.69 | 3.52 | 9.29 |
| ***Batched variants (this work)*** | | | | | | | | | | | | | | | | |
| ReInsPIRe + Palette batching (this work) | **0.85** | **0.47** | 1.72 | **2.35** | **8.07** | **5.92** | **2.13** | **0.62** | **0.29** | **40.85** | **5.50** | **1.71** | 3.66 | **1.65** | **1.30** | **3.70** |
| RLWEPIR + Palette batching (this work) | 1.93 | 1.02 | **0.95** | 3.93 | 16.59 | 8.10 | 2.88 | 0.80 | 0.69 | 48.21 | 7.15 | 2.39 | **3.39** | 2.13 | 1.77 | 4.33 |

**Findings**
- **ReInsPIRe is the best published protocol at all 16 points.** Its total is 3–42× the raw
  payload P·W: close to 3× when P is large, higher when a small payload pays for a whole key
  bundle.
- **Next tier:** YPIR+SP, Spiral without folding (speculative), OnionPIRv2 and InsPIRe. They cost
  1.0–7.4× ReInsPIRe, typically 1.5–2×. The remaining protocols cost more.
- **What drives the cost:** keys dominate when P is small, and response expansion dominates when
  P is large. Each lookup re-sends its key bundle because the server keeps no client state.
- **Batched variants:** batched ReInsPIRe beats every original protocol at 14 of 16 points, by up to
  2× (S05: 8.1 vs 16.7 MiB). Batched RLWEPIR is 1.6–6.7× cheaper than the original RLWEPIR and is
  the best option at the two tall tables (M ≈ 14–18 K).

## Caveats

- **HintlessPIR:** download uses the paper's formula. The released code sends ~3.4× more at 1 GB.
- **OnionPIRv2:** its parameters target ~113-bit security.
- **Spiral without folding:** the authors never validated ν₂ = 0. We reuse their parameter sets
  validated at a first dimension at least as large; for M > 1024 no such set exists (†).
- **VIA-C:** keys are counted seeded (7.6 MB). The code sends them unseeded (14.8 MB).
- **RLWEPIR (Peer2PIR):** upload uses the paper's seeded accounting. Lattigo does not seed, so the
  real upload is 2×.
- **Large records in SealPIR / FastPIR:** records over 10 KiB are chunked as the papers describe;
  the current code rejects them.

## Reproduce

The paper's PIR comparison figure is produced by `reproduce/generate_paper_data.py` (through
`reproduce/pir_comparison_figure.py`), which uses the protocol models in `protocols/` and the
standard library only. This directory's own checks run from `reproduce/`, so that
`pir_comparison` is importable:

```sh
cd reproduce
python3 -m pir_comparison.validate    # model vs paper/code numbers
python3 -m pir_comparison.points      # data/points16.csv from data/paper_shapes.csv
```

| File | Purpose |
|:--|:--|
| `common.py` | `Cost` (key / query / response per lookup) and helpers |
| `protocols/*.py` | One communication model per protocol, with sources; `__init__.py` is the registry |
| `protocols/spiral_params.py` | Spiral parameter menus extracted from the Spiral authors' parameter search |
| `validate.py` | Checks each model against reported or measured numbers |
| `data/paper_shapes.csv` | Archived plain-PIR shapes (input to `points.py`) |
| `points.py` | Paper shapes → 16 representative points |
| `results/communication.{csv,md}` | Archived results table (see above) |
