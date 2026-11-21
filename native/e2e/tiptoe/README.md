# `tiptoe-harness` Go Overlay (`native/e2e/tiptoe/`)

`native/e2e/tiptoe/` builds `native/bin/tiptoe-harness` from the pinned upstream [`ahenzinger/tiptoe`](https://github.com/ahenzinger/tiptoe/commit/ba7cae43ab8686328897aabd3b7f861622d8ac8a) (`ba7cae43ab`) checkout via [`build.sh`](build.sh) (invoked by `python native/build.py --protocols tiptoe`; requires `seal_root` for Microsoft SEAL 4.1.1 in `native/build-options.json`):

1. Exports upstream `search/`, `go.mod`, and `go.sum` into `$WORK_DIR` and applies [`harness.patch`](harness.patch) (`go.mod`/`go.sum` pseudo-version fix, nil-safe client cleanup, and server embedding-answer / hint-application timing hooks).
2. Copies [`corpus.go.txt`](corpus.go.txt) and [`protocol.go.txt`](protocol.go.txt) as `search/{corpus,protocol}/benchmark.go`, and the tracked `*.go` driver files (`main.go`, `client.go`, `rpc.go`, `affinity.go`, plus `*_test.go`) into `cmd/timing/`.
3. Runs `go test` (`-mod=readonly`) and builds `tiptoe-harness`, recording build provenance in `native/bin/tiptoe-harness.provenance.json` (see [`../README.md`](../README.md) and [`../../README.md`](../../README.md)).

At runtime, [`bench/systems/tiptoe.py`](../../../bench/systems/tiptoe.py) exports the `TIPTOE\0\0` job file (`tiptoe.bin`) and launches `tiptoe-harness` in `-mode server` (disjoint `-prep-cpus` offline setup and single-core `-online-cpu` serving) and `-mode client` over Gob/TCP, parsing phase timings and per-query Underhood token traffic into canonical `Record` rows (see [`../../../bench/README.md`](../../../bench/README.md)).
