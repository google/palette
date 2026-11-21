# TCP benchmarks

The benchmark plans index geometries, exports native inputs, runs separate
server and client processes, verifies results, and aggregates timings.
All systems use TCP, including single-host runs.

## Run a small benchmark

First prepare `inputs/` with the root quickstart and build the required binaries:

```sh
uv run python native/build.py --protocols pal-inspire
uv run python -m bench.run plan --system pal-inspire \
  --documents 1000 --dimension 768 --bytes-per-doc 96 --alpha 1 \
  --threads 2 --out bench_root/plan.json
uv run python -m bench.run run --plan bench_root/plan.json \
  --inputs inputs --out bench_root
uv run python -m bench.run verify --run-dir bench_root/000_pal-inspire_t2
uv run python -m bench.aggregate bench_root/000_pal-inspire_t2 \
  --out bench_root/comparison --wan 20:100 --wan 50:1000
```

`--documents` and `--dimension` must match the prepared inputs. Use `--help`
for system-specific planning options. Tiptoe and Pacmann can reuse a fitted
index through `--artifact-dir`.

## Describe your host

Copy `hosts.json` and set `BENCH_HOSTS_JSON` to your copy. Set `server_cpuset`,
`client_cpuset`, and `thread_cpusets` to available CPUs. The supplied placement
matches the 192-vCPU measurement host. Server and client CPU sets must be disjoint.
Single-threaded server runs require `numactl`; larger thread counts use first-touch
placement. Cross-host profiles use SSH and `remote_root` for prepared inputs.

## Systems

| Name | Execution |
|---|---|
| `pal-inspire` | One client and one ReInsPIRe server; one online round |
| `pal2-inspire` | One client and two ReInsPIRe servers; two dependent rounds |
| `tiptoe` | Go harness with SimplePIR and LWE scoring |
| `pacmann` | Go harness with PianoPIR and graph search |
| `amora` | C++ harness with SimplePIR and clustered HNSW; upstream source unavailable |

## Outputs and metrics

Each native run writes `manifest.json`, `records.jsonl`, and a verification report.
Palette jobs additionally contain `job.json` or `job2.json`, with routes, candidate
rows, expected scores, and byte counts. Verification checks exact retrieval outputs
and wire, storage, and client-state accounting.

Online time includes client computation, server computation, and networking.
Processing time removes the measured networking component. WAN latency is
processing time plus one RTT per dependent round plus transmission time at the
specified bandwidth. Recurring communication also includes per-query offline
traffic and amortized hint refreshes; those transfers are outside online latency.

Palette's native top IDs are layout positions; Palette² and baseline IDs are
corpus positions. Use the job's mapping when comparing one-hop outputs with
corpus-level retrieval results.

## Code map

- `run.py`: plan, execute, and verify.
- `jobs.py`: client state and fixed-width workload serialization.
- `hosts.py`: CPU placement, process lifetime, SSH, and TCP readiness.
- `records.py`: canonical native run records and validation.
- `systems/`: system adapters, fitted-index exports, and log parsers.
- `aggregate.py`: summaries, amortization, and network models.

Published analysis samples are consumed by [`reproduce/`](../reproduce/README.md).
Use `bench.aggregate` on newly recorded native runs.
