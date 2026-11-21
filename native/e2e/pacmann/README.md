# Pacmann harness

The pinned Pacmann implementation uses PCA vectors, an NGT graph, and PianoPIR.
The build applies `graphann.patch` and either `harness.patch` for encrypted TCP
retrieval or `accuracy.patch` for plaintext accuracy evaluation.

```sh
uv run python native/build.py --protocols pacmann pacmann-accuracy
```

The benchmark uses graph degree 32 and a fixed 20-round traversal. The TCP client
issues the fixed PIR schedule even when repeated nodes are served from its local
search cache. Query projection is included in client timing.

Accuracy comparisons use the dataset's declared metric. The paper appendix
details the reproduction settings and the distinction between inner-product
and centered-L2 scoring.
