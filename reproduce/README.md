# Reproduce the paper data

The root `artifacts.lock.json` pins an exact commit and artifact tree on the
`artifacts` branch. Fetch and verify it, then regenerate all figure series,
table rows, and numerical macros:

```sh
python3 reproduce/fetch_artifacts.py --output-dir artifacts
python3 reproduce/generate_paper_data.py
python3 reproduce/check.py
```

Python 3.10+ and its standard library are sufficient. `check.py` generates into
a temporary directory and compares every output with `reproduce/data/`.

## Inputs and settings

- Accuracy sweeps provide recall, geometry, and client state.
- `protocols/communication.csv` provides Palette/Palette² communication costs.
- Per-run `samples.jsonl` files provide measured computation and timing components.
- Baseline samples also provide their communication and maintenance costs.
- `reported/` and `supplementary/` contain the supporting comparison inputs.

WAN/LAN latency combines measured processing time with dependent-round RTTs and
transmission at the configured bandwidth. The default is 50 ms / 1 Gbit/s WAN
and 1 ms / 10 Gbit/s LAN. Warmups are excluded; summaries use medians. The additive
breakdown uses the query at the median WAN latency.

`paper_views.json` selects budgets, accuracy targets, thread profiles, and plotted
curves. `reported_numbers.json` holds cited constants and checked PIR comparison
summaries. `artifact_source.json` records input and output hashes.

Use `--artifacts-dir` to read another copy of the pinned snapshot and
`--output-dir` to choose a generated-data destination. To publish new measurements,
update the lock's commit and tree and regenerate the outputs.

`pir_comparison/` contains the analytical comparison models. Rebuild its tables
with `pir_comparison_figure.py --help`; `plot_quicklook.py` renders previews.
