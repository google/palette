# Native Client ADC Scorer (`padc`)

After PIR decryption the client holds, per query, `P` packed rows (one IVF cell
each: `H` slots of `m_subvectors` PQ codes, LSB-first as packed by `palette.pack`).
It scores every real slot with its ADC LUT and keeps the global top-`k`. The C++
`padc` library (`native/adc/cpp/`) implements the scoring step for the end-to-end TCP
clients `pal-inspire-client` and `pal2-inspire-client` ([../e2e](../e2e/README.md)),
which time it as `client_adc_seconds`. `padc` returns every slot score and keeps no
top-`k` itself: the clients deduplicate before their top-`k` (`pal-inspire` by exact
code bytes, `pal2-inspire` by `doc_id`).

## C++ (`cpp/`, `padc`)

Header and library (`include/padc/padc.hpp`, `src/padc.cpp`, `src/kernels_avx2.cpp`)
plus the `test_padc` unit tests.

```bash
make -C native/adc/cpp -j        # -> native/adc/cpp/build/libpadc.a, build/test_padc
make -C native/adc/cpp test      # every kernel vs a bit-by-bit reference (~1800 geometries)
```

`native/e2e/reinspire/build.sh` and `tests/test_native_build.py` run the same
`make test` in `build/`, so the tests are compiled once and rebuilt only when
`padc` changes.

- **`scalar-byte`** (default for `NBITS == 8`): one lookup per payload byte,
  interleaving eight slots with sequential `f32` accumulation.
- **`avx2-shuf`** (default for byte-aligned `NBITS` in `{1, 2, 4}`): 32 slots per
  block using four `pshufb` lookups over byte planes to reconstruct exact `float32`
  values.
- **`avx2-gather`** / **`scalar-generic`**: byte-aligned slots with other `NBITS`,
  and the non-byte-aligned fallback.
- **Exactness.** With `NBITS == 8`, scores are bit-identical to the sequential
  `float32` reference in `bench/jobs.py` across `fp32`, `fp16`, and `int8` `client.pal` tables.
