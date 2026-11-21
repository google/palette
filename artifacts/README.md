# Analysis inputs

This snapshot contains MS MARCO Document and SIFT1M/10M/100M accuracy sweeps,
2,998 Palette/Palette² timing runs, 60 baseline runs, and protocol-cost tables.
The timing host used AMD EPYC 9B45 processors with 192 vCPUs.

`samples.jsonl` stores per-query measured processing time and client/server
components, with warmups marked explicitly. Baseline samples include their
communication and maintenance costs. Palette communication is calculated from
the table geometry and the parameters in `protocols/reinspire.json`.
WAN/LAN latency adds dependent-round RTTs and transmission time to processing.

| Path | Contents |
|---|---|
| `<dataset>/offline/` | One-hop accuracy and baseline reports |
| `<dataset>/palette2/offline/` | Two-hop sweeps and ablations |
| `<dataset>/**/samples.jsonl` | Per-query computation samples |
| `<dataset>/**/manifest.json` | Geometry, configuration, threads, and processor |
| `<dataset>/**/verification.json` | Retrieval and state/storage checks |
| `protocols/` | Current communication formulas and decoding estimates |
| `supplementary/` | Supporting figure and table inputs |

Regenerate the protocol tables with `python3 -B artifacts/protocols/generate_costs.py`.
Use the main branch's `reproduce/` tools for the complete paper extraction.
