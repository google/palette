# ReInsPIRe for Palette

This branch contains the ReInsPIRe backend used by Palette and Palette², based on
[Google InsPIRe](https://github.com/google/InsPIRe) at commit
`acab7853e8fe11a70b5fa40e17487f7429e82810`.

The Palette extension adds grouped selectors, continuous cross-table response
packing, tall tables, row bundling, persistent preprocessing, and AVX2 kernels.
The two-digit packing profile and height-dependent wire precisions are defined
in `crypto/pir/pir_params.h` and the Palette workload benchmark.
Changed files are listed in [CHANGES.md](CHANGES.md).

## Build and test

Use Linux x86-64 with AVX2, GCC, and Bazelisk. Bazel fetches the dependencies
declared in `MODULE.bazel`.

```sh
bazelisk build -c opt //...
bazelisk test -c opt //...
bazelisk run -c opt //crypto/pir/benchmarking:palette_workload -- --help
```

For the TCP benchmark, index builder, and client interfaces, use this
repository's [main branch](https://github.com/google/palette).

## Layout

`crypto/` contains the RLWE arithmetic, matrix kernels, and LWE-to-RLWE packing.
`crypto/pir/` contains clients, servers, persistence, tests, and benchmarks.
The inherited `crypto/vpir/` implementation provides verifiable PIR.

Licensed under [Apache-2.0](LICENSE). Original Google copyright notices are
retained. This is not an officially supported Google product.
