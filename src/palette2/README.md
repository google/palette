# Palette²

Palette² uses two ordinary Palette tables. The first table provides coverage:
each returned slot identifies the document's cell in a finer second index.
The client selects the second-hop cells and retrieves higher-precision codes
for scoring. The protocol uses two dependent online rounds.

## Build and evaluate

```sh
uv run palette build2 --inputs_dir inputs --output_dir index2 \
  --k1 32 --h1 64 --k2 125 --h2 16 --b2 96 --p1 4 --p2 8 --opq_dim 384
uv run palette eval2 --index_dir index2 --output_dir evaluation2
```

Explicit geometry uses `--k1`, `--h1`, `--k2`, `--h2`, `--p1`, and `--p2`.
Budget planning uses `--budget_bytes`, `--alpha1`, `--alpha2`, and `--h2` or
`--kappa`. `--b2` selects second-hop code width. See `palette build2 --help`.

## Layout and costs

The client stores coarse centroid codes and the codebooks required by both hops.
First-hop rows include cell identifiers for the precision index. Second-hop rows
include document identifiers and fine codes. Candidate documents are deduplicated
using their maximum score.

`compute_palette2_costs` accounts for each table's realized color heights, row
widths, responses, storage, and client state. Every hop sends its own key bundle.
Payload width and serialized communication are separate quantities.

## Encrypted benchmark

`pal2-inspire-client` connects to two `pal-inspire-server` processes on adjacent
ports. It exports `client2.pal`, two `workload.bin` files, and `job2.json` through
`bench.jobs.export_palette2_job`. Verification compares routes, rows, IDs, scores,
and bytes with the Python reference query.

```sh
experiments/scripts/run_palette2.sh msmarco_tasb sweep
experiments/scripts/run_palette2.sh msmarco_tasb timing
```

See [experiments](../../experiments/README.md) for prepared inputs and CPU placement.
