# Experiments

Prepare each corpus once, then reuse its embeddings and fitted indexes across
accuracy and timing runs. `StageCache` stores intermediate arrays by input and
configuration digest so interrupted sweeps can resume.

## Data layout

`DATA_ROOT` defaults to `./data`. The wrappers expect:

```text
data/msmarco_document_tasb/inputs/
data/msmarco_tasb/{cache,palette_tcp,baselines}/
data/sift1m_k100/{inputs,cache}/
data/sift10m_k100/{inputs,cache}/
data/sift100m_k100/{inputs,cache}/
```

MS MARCO Document uses TAS-B embeddings (3,213,835 documents, 5,193 dev queries).
SIFT uses raw vectors from TEXMEX, with 10M and 100M prefixes of BIGANN.
Download corpora from [MS MARCO](https://microsoft.github.io/msmarco/) and
[TEXMEX](http://corpus-texmex.irisa.fr/), then use `palette prepare --help` for
the dataset reader options.

## Accuracy sweeps

These wrappers require CUDA/FAISS GPU. Submit them through your GPU scheduler:

```sh
experiments/scripts/run_representation.sh
experiments/scripts/run_routing.sh
experiments/scripts/run_payload.sh
experiments/scripts/run_sift_payload.sh sift1m_k100
experiments/scripts/run_baseline_accuracy.sh all
experiments/scripts/run_palette2.sh msmarco_tasb sweep
```

Tables go to local `artifacts/<dataset>/offline/` and
`artifacts/<dataset>/palette2/offline/`. Set `OUTPUT_ROOT` or `OUTPUT_DIR` to
keep new results separate from a downloaded paper snapshot.

## CPU timing

```sh
experiments/scripts/run_palette_timing.sh --dry-run
experiments/scripts/run_palette_timing.sh
experiments/scripts/run_baseline_timing.sh
experiments/scripts/run_sift_timing.sh sift1m_k100 palette
experiments/scripts/run_palette2.sh msmarco_tasb timing
```

Configure CPU placement through `BENCH_HOSTS_JSON`. Runs use three warmup and
25 timed queries and resume completed configurations. The Amora driver requires
the separately obtained upstream source. See [`bench/`](../bench/README.md).

`representation.py`, `routing.py`, and `payload.py` implement one-hop ablations;
`palette2.py` implements two-hop sweeps and timing; `timing.py` manages one-hop
timing suites; `artifact_accuracy.py` fits and evaluates baseline indexes.

To regenerate the published figures and tables, use
[`reproduce/`](../reproduce/README.md).
