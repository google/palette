# Palette

Code for **Palette: Scalable and Accurate Private Vector Search**.

Palette lets a client search a server's vector collection without revealing its
query. It combines an inverted-file index, product quantization, and private
information retrieval (PIR) to retrieve and rank candidates with low
communication and a small client index. The server shares its index across
clients and keeps no persistent per-client state.

Paper: [Cryptology ePrint Archive, Paper 2026/3178](https://eprint.iacr.org/2026/3178)

[Measurements](https://github.com/google/palette/tree/artifacts) ·
[ReInsPIRe backend](https://github.com/google/palette/tree/reinspire)

## How it works

Palette groups vectors into small, capacity-bounded clusters and partitions
those clusters into balanced **colors**. Nearby clusters receive different
colors where possible, so a query can retrieve several useful clusters together.

1. The client uses its centroid codes to select one cluster per color.
2. ReInsPIRe retrieves the selected clusters privately, with one lookup in each
   color's table. Together, the tables require one scan of the index.
3. The client scores the returned product-quantized vectors locally and returns
   the top item IDs.

**Palette²** adds a second index: a coarse first round identifies promising
clusters in a finer index, and a second round retrieves wider codes for ranking.
The client only stores the coarse index's centroids.

| | Palette | Palette² |
|---|---|---|
| Online rounds | One | Two dependent rounds |
| Routing | Client selects clusters directly | First-round candidates select second-round clusters |
| Client centroids | Centroids of the search index | Centroids of the coarse index |
| Main tradeoff | One-round retrieval | Higher accuracy at small client-state budgets |

Both support inner-product and squared-Euclidean search. The privacy model is
a public corpus and a semi-honest server; the search output is a ranked list of
item IDs.

The `main` branch contains indexing, encrypted retrieval, benchmarks, and data
extraction. The `artifacts` branch holds the paper's analysis snapshot, and
`reinspire` holds the pinned PIR backend.

## Install

Use Linux, GCC with OpenMP, Bash 4+, Python 3.11–3.13, and
[uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/google/palette.git
cd palette
uv sync --frozen
uv run python smoke/check_setup.py
```

Native PIR benchmarks require Linux x86-64 with AVX2, GCC, and Bazelisk.
[Native setup](native/README.md) covers the baseline toolchains. The setup check
reports which components are available; the Python quickstart below can run
before the native binaries are built.

## Quickstart

These commands build and evaluate a small index locally in Python. They exercise
the routing and ranking used by the encrypted protocol; use the
[native benchmark](#run-encrypted-retrieval) to run PIR between client and server.

First, prepare 1,000 SciFact documents and 100 queries. This downloads the text
dataset and encoder on first use, then saves reusable vectors and relevance
judgments in `inputs/`.

```sh
uv run palette prepare --dataset_name scifact --subset_size 1000 \
  --num_queries 100 --output_dir inputs
```

Build a one-round Palette index, search it, and evaluate the stored queries:

```sh
uv run palette index --inputs_dir inputs --output_dir index \
  --n_clusters 32 --max_cluster_size 64 --n_probe 4 \
  --coloring localsearch --m_subvectors 48 --n_bits 8 --dtype fp16
uv run palette search --index_dir index --query_text "What is DNA?" --top_k 10
uv run palette evaluate --index_dir index --output_dir evaluation --top_k 100
```

Here, `--n_clusters` and `--max_cluster_size` set the cluster layout, `--n_probe`
sets the requested color count, and `--m_subvectors` with `--n_bits` controls the
PQ code width. The saved `index/` contains the fitted index and its configuration.
`evaluation/summary.json` reports retrieval quality, client state, communication,
and server-work estimates; `per_query.jsonl` contains per-query metrics.

Build and evaluate Palette² using the same prepared inputs:

```sh
uv run palette build2 --inputs_dir inputs --output_dir index2 \
  --k1 32 --h1 64 --k2 125 --h2 16 --b2 96 --p1 4 --p2 8 --opq_dim 384
uv run palette eval2 --index_dir index2 --output_dir evaluation2
```

The `k`, `h`, and `p` parameters set each hop's cluster count, capacity, and color
count; `--b2` sets the second-hop code width in bytes. Palette² also supports
planning from a client-state budget with `--budget_bytes`. See
[`src/palette2`](src/palette2/README.md) and `uv run palette build2 --help`.

## Reproduce the paper

The analysis snapshot and its exact Git tree are pinned in `artifacts.lock.json`.
It includes accuracy sweeps, per-query computation samples, baseline measurements,
and protocol communication costs. Regeneration uses Git and Python's standard
library; it does not require downloading the datasets or building native binaries.

```sh
python3 reproduce/fetch_artifacts.py --output-dir artifacts
python3 reproduce/generate_paper_data.py
python3 reproduce/check.py
```

This regenerates figure series, table rows, and numerical macros in
`reproduce/data/`. The final command checks all 266 generated files against the
checked-in outputs. WAN/LAN latency combines measured processing time with
round-trip and transmission costs at the selected network settings. See
[reproduction](reproduce/README.md) for the input format and analysis settings.

## Run encrypted retrieval

Build the Palette server and the one- and two-round clients:

```sh
uv run python native/build.py
```

The builder fetches the pinned ReInsPIRe revision and writes the binaries under
`native/bin/`. Follow the [TCP benchmark example](bench/README.md) to export an
index, start separate server and client processes, verify retrieval outputs, and
aggregate timings. Configure CPU placement with `BENCH_HOSTS_JSON` for your host.

The benchmark also supports Tiptoe, Pacmann, and Amora. Tiptoe and Pacmann are
downloaded at fixed revisions. Amora's upstream source is currently unavailable;
its harness and published measurements are included, and a local pinned source
checkout can be supplied as described in the [Amora guide](native/e2e/amora/README.md).

## Experiments

The paper evaluates text retrieval on MS MARCO Document and nearest-neighbor
search on SIFT:

| Dataset | Corpus size | Representation |
|---|---|---|
| MS MARCO Document | 3,213,835 documents | TAS-B text embeddings |
| SIFT | 1M, 10M, and 100M vectors | Raw SIFT vectors |

The experiment drivers cover representation and routing ablations, accuracy
sweeps, and encrypted CPU timings. They compare retrieval quality with client
state, communication, computation time, and modeled WAN/LAN latency.

Set `DATA_ROOT` for prepared datasets and caches, and `BENCH_HOSTS_JSON` for CPU
placement. Full accuracy sweeps use CUDA/FAISS GPU; native online timings use
CPUs. Set `OUTPUT_ROOT` or `OUTPUT_DIR` when saving new experiments alongside
the published snapshot. See [experiments](experiments/README.md) for dataset
preparation, environment settings, and the commands for each study.

## Project layout

| Directory | Contents |
|---|---|
| [`src/palette`](src/palette/README.md) | Indexing, routing, scoring, storage, and CLI |
| [`src/palette2`](src/palette2/README.md) | Two-hop index and client |
| [`native`](native/README.md) | Native builders and TCP harnesses |
| [`bench`](bench/README.md) | Benchmark planning, execution, and aggregation |
| [`experiments`](experiments/README.md) | Accuracy sweeps and timing drivers |
| [`reproduce`](reproduce/README.md) | Paper data extraction |
| [`tests`](tests), [`smoke`](smoke/README.md) | Unit, integration, and setup checks |

## Checks

```sh
uv run ruff check src bench experiments native tests smoke
uv run pytest -q
```

Tests use small fixtures; native cases skip when their required toolchains or
binaries are absent. See [smoke checks](smoke/README.md) for setup diagnostics.

## Citation

```bibtex
@misc{cryptoeprint:2026/3178,
  author       = {Abdulrahman Diaa and Rasoul Akhavan Mahdavi and Sarvar Patel and Joon Young Seo and Kevin Yeo},
  title        = {Palette: Scalable and Accurate Private Vector Search},
  howpublished = {Cryptology {ePrint} Archive, Paper 2026/3178},
  year         = {2026},
  url          = {https://eprint.iacr.org/2026/3178},
}
```

## License

Licensed under [Apache-2.0](LICENSE). Third-party dependencies retain their own licenses.
This is not an officially supported Google product.

Eligibility for the [Google Open Source Software Vulnerability Rewards
Program](https://bughunters.google.com/open-source-security) is determined by the [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
