# Palette index

`IndexConfig` configures the representation, cell layout, coloring, and routing.
`build_index` trains shared document/centroid codebooks, assigns documents to
capacity-bounded cells, pads the cells, and assigns balanced colors.

At query time, one lookup table scores compressed centroids and document codes.
Routing selects one cell per represented color; scoring returns a deduplicated
top-k over the retrieved candidates. Palette supports raw inner product and
squared L2, with metric-specific corrections in the stored representation.

## Modules

| Module | Role |
|---|---|
| `config.py` | Validated index configuration |
| `datasets.py`, `prepare.py`, `embedder.py` | Corpus readers and reusable prepared inputs |
| `clustering.py`, `grouping.py` | Capacity assignment, padding, coloring, and row groups |
| `representations/` | PQ/OPQ and Tiptoe-style PCA |
| `indexer.py`, `storage.py` | Build, save, load, and validate |
| `search.py`, `evaluation.py` | Routing, scoring, retrieval quality, and costs |
| `pack.py` | Fixed-width PIR payloads |
| `metrics/` | Recall, candidate reach, communication, and server work |
| `cli.py` | `palette` command |

Saved indexes contain their configuration, input identity, codebooks, centroid
codes, cell contents, and color map. Validate loaded indexes before exporting
native workloads. Cache keys cover fitted state; query-time parameters do not
change the identity of stored arrays.

For commands, see the root [quickstart](../../README.md).
