# Paper measurements

The `artifacts` branch contains accuracy results, per-query computation samples,
baseline measurements, and protocol costs. `artifacts.lock.json` pins the snapshot.

```sh
python3 reproduce/fetch_artifacts.py --output-dir artifacts
python3 reproduce/generate_paper_data.py
python3 reproduce/check.py
```

See [reproduction](reproduce/README.md) for the analysis workflow.
Local experiments also write to ignored `artifacts/` paths; use `OUTPUT_ROOT`
or `OUTPUT_DIR` when keeping those outputs alongside the published snapshot.
