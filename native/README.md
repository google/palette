# Native builds

Run on Linux x86-64 with AVX2. Palette requires GCC and Bazelisk; Tiptoe and
Pacmann also require Go 1.22+, with SEAL 4.1.1 for Tiptoe and NGT for Pacmann.

```sh
uv run python native/build.py                              # Palette and Palette²
uv run python native/build.py --protocols tiptoe pacmann   # baselines
```

Sources are fetched at exact commits from `PINNED_SOURCES` in `build.py` into
ignored `native/vendor/`. The builder verifies source integrity and records
binary digests and build inputs under `native/bin/`.

| Protocol | Binaries |
|---|---|
| `pal-inspire` | `pal-inspire-server`, `pal-inspire-client`, `pal2-inspire-client` |
| `tiptoe` | `tiptoe-harness` |
| `pacmann` | `pacmann-harness` |
| `pacmann-accuracy` | `pacmann-accuracy` |
| `amora` | `amora-harness` |

The backend is on this repository's `reinspire` branch. Tiptoe and Pacmann come
from their upstream repositories. Amora's source is currently unavailable;
see [the Amora harness](e2e/amora/README.md) to use a local pinned checkout.
`--protocols all` includes Amora and therefore requires that checkout.

## Configure toolchains

Put host settings in ignored `native/build-options.json`:

```json
{
  "cxx": "g++",
  "go": "go",
  "bazelisk": "bazelisk",
  "seal_root": "/opt/seal",
  "ngt_root": "/opt/ngt",
  "jobs": 8
}
```

`cache_dir`, `bazel_output_root`, and `extra_lib_dirs` are also supported.
`--force` rebuilds binaries; `--refetch` replaces the requested source checkouts.
Changes to a verified checkout are rejected until explicitly refetched.

Harness patches live under `e2e/` and apply to build copies. They do not modify
downloaded source trees. See [TCP overlays](e2e/README.md) and
[the ADC scorer](adc/README.md).
