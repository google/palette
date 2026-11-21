# TCP harnesses

The harnesses adapt each system to the benchmark's server/client interface.
`native/build.py` downloads pinned sources, applies the corresponding overlay
to a build copy, and writes binaries and provenance under `native/bin/`.

| Directory | Contents |
|---|---|
| [`reinspire`](reinspire/README.md) | Palette and Palette² clients, shared hop code, server overlay |
| [`tiptoe`](tiptoe/README.md) | Tiptoe transport and timing hooks |
| [`pacmann`](pacmann/README.md) | Pacmann transport, graph, and accuracy hooks |
| [`amora`](amora/README.md) | Amora transport, fixed schedule, and accuracy driver |

Palette clients load PQ dictionaries as fp32, fp16, or int8 and accumulate ADC
scores in fp32. Both hops of Palette² use the same ReInsPIRe server.
The serialized `PALETTE`/`PALETTE2` layouts are implemented in `bench/jobs.py`
and consumed by `reinspire/client.h` and `reinspire/client2.h`.
