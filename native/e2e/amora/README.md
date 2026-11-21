# Amora harness

The upstream source is currently unavailable. This directory retains the TCP
driver and harness patch against `meander-wqh/Amora` commit
`491f5ade135dcfb0f3d67a262f1e4d13f49b90b6`.

Place a clean Git checkout at that revision in `native/vendor/amora`, then run:

```sh
uv run python native/build.py --protocols amora
```

`main.cpp` provides fitting, plaintext search, and TCP server/client modes.
`harness.patch` implements the fixed query schedule, sizes the per-query secret
pool, and keeps distinct nodes in the result heap. The driver deduplicates
candidate IDs before measuring recall. Client state includes the retained PIR
hints and index metadata.

The paper's Amora measurements are available through the `artifacts` branch;
regenerating its plots does not require the Amora source.
