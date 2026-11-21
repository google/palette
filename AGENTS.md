# Contributor guide

Read the root README and the guide for the package being changed.
Use `uv` and preserve rankings, score semantics, input order, and cache identity.
Changes to third-party systems belong in the patches under `native/e2e/`.
Keep downloaded source trees and generated experiments out of Git.

Use Γ for client state, B for bytes per vector, α for candidate factor, ρ for
capacity expansion, K for cells, H for cell capacity, and P for colors/probes.
The planner and its rounding rules live in `src/palette/metrics/bytes.py`.

Run focused tests while editing, then:

```sh
uv run ruff check src bench experiments native tests smoke
uv run pytest -q
python3 reproduce/check.py
```

Full-corpus accuracy sweeps require CUDA. On hosts using `gpu-enqueue`, submit
GPU work through that scheduler. Configure paths with `DATA_ROOT` and CPU
placement with `BENCH_HOSTS_JSON`; do not add host-specific defaults.
