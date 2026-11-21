# Palette over ReInsPIRe

```sh
uv run python native/build.py
```

`overlay.py` adds the `palette_e2e` Bazel package to a build copy of the pinned
backend. `server_overlay.h` supplies TCP and persistent preprocessing;
`client1.cc` and `client2.cc` implement the one-hop and two-hop clients.
`pir_hop.h` shares query construction, transport, and decryption. ADC scoring
uses `native/adc/cpp/`.

The profile uses degree 2048, a 52-bit ciphertext modulus, centered 16-bit
database words, and two 17-bit packing digits. Selector precision is 40 bits
through 4096 physical rows and 42 bits above. Response masks use 25 bits through
32768 rows and 26 bits above; response bodies use 18 bits. Each hop sends a
fresh 53,248-byte key bundle. The matching Python accounting is in
`src/palette/reinspire_profile.py`.

The default `--bundle-rows 1` serves one logical row per physical query.
`0` selects the minimum-wire bundle analytically; larger values select an
explicit bundle. Responses pack continuously across colors.

```sh
python3 -B native/e2e/reinspire/test_profile.py
```

Set `REINSPIRE_TEST_SOURCE` to the pinned backend checkout for the profile tests.
