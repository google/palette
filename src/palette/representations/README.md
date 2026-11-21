# Vector Representations (`src/palette/representations/`)

Reference for `src/palette/representations/` and the exhaustive representation experiment (`experiments/representation.py`).

## 1. Package Layout & `Representation` Protocol (`base.py`)

```text
src/palette/representations/
├── __init__.py       # Exports Representation, PQRepresentation, PCATiptoeRepresentation, helpers
├── base.py           # Representation structural protocol
├── pq.py             # PQRepresentation: Product Quantization & parametric OPQ
└── pca_tiptoe.py     # PCATiptoeRepresentation: Tiptoe uniform 5-bit PCA clipped to [-16, 15]
```

Every representation in `src/palette/representations/` implements the `@runtime_checkable` `Representation` protocol defined in `src/palette/representations/base.py`:

```python
from typing import Any, Protocol, Self, runtime_checkable
import numpy as np

@runtime_checkable
class Representation(Protocol):
    """Uniform fit/encode/query/score contract across vector representations.

    Invariant: ``encode(vectors)`` produces rows of ``bytes_per_row`` bytes each,
    and ``score(query(queries), encode(vectors))`` returns float32 scores of shape
    ``(len(queries), len(vectors))``.
    """

    def fit(self, vectors: np.ndarray) -> Self:
        """Fit representation parameters on float32 document ``vectors`` of shape ``(N, D)``."""
        ...

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Encode float32 document ``vectors`` of shape ``(N, D)`` into compact rows."""
        ...

    def query(self, queries: np.ndarray) -> Any:
        """Prepare query state from float32 ``queries`` of shape ``(Q, D)``."""
        ...

    def score(self, query_state: Any, encoded_rows: np.ndarray) -> np.ndarray:
        """Score ``encoded_rows`` against ``query_state``, returning ``(Q, N)`` float32 scores."""
        ...

    @property
    def bytes_per_row(self) -> int:
        """Packed byte width of a single encoded document row."""
        ...

    @property
    def client_state_bytes(self) -> int:
        """Auxiliary client state in bytes (codebooks, projection, or PCA basis)."""
        ...
```

All modules in `src/palette/representations/` accept NumPy arrays and return NumPy arrays (`float32` vectors and scores, compact integer/packed byte codes) and require no private helpers from core index modules.

---

## 2. Palette Quantization: PQ & Parametric OPQ (`pq.py`)

`src/palette/representations/pq.py` implements `PQRepresentation` and `Int8Tables` along with the functional primitives (`fit_pq`, `eigenvalue_allocation`, `prepare_pq_encoder`, `pq_encode`, `pq_encode_prepared`, `pq_lut`, `pq_adc_scores`, `pq_reconstruct`, `pq_client_bytes`, `pq_code_dtype`, `pad_to_multiple`, `quantize_codebooks_int8`, `dequantize_codebooks_int8`, `quantize_projection_int8`, `dequantize_projection_int8`) used by `src/palette/indexer.py`, `src/palette/storage.py`, and `src/palette/search.py`.

### Training (`fit` / `fit_pq`)
1. **Training Sample**: Draws at most `train_size` rows without replacement using `np.random.default_rng(seed)`.
2. **Parametric OPQ Rotation (`opq_dim is not None`)**:
   - Fits a centered PCA basis over the training sample via `math.fit_pca` (`float64` covariance accumulation) to obtain the top `opq_dim` eigenvectors and descending eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_{\text{opq\_dim}}$.
   - Assigns principal axes greedily across the $M = \text{m\_subvectors}$ subspaces (`eigenvalue_allocation`) so each subspace receives $d_{\text{sub}} = \text{opq\_dim} / M$ axes with balanced geometric eigenvalue products $\prod_{j \in \mathcal{S}_m} \lambda_j$ (Ge et al., *Optimized Product Quantization*).
   - Produces an orthonormal projection matrix $R \in \mathbb{R}^{\text{opq\_dim} \times d}$.
3. **Subspace Codebooks**: Splits the (optionally projected and zero-padded via `pad_to_multiple`) training vectors into $M$ contiguous subvectors of width $d_{\text{sub}} = \lceil d / M \rceil$ (or $\text{opq\_dim} / M$) and fits $K_{\text{sub}} = \min(2^{\text{n\_bits}}, N_{\text{train}})$ centroids per subspace in `float32` using `math.kmeans_fit` with seed `seed + m`.
4. **Precision (`dtype: "fp32" | "fp16" | "int8"`, `Int8Tables`)**:
   - Fitting always runs in `float32` (with `float64` covariance for OPQ).
   - When `dtype` is `"fp32"` or `"fp16"`, `codebooks` of shape `(M, K_sub, d_sub)` and `projection` of shape `(opq_dim, d)` are stored in `np.float32` or `np.float16`.
   - When `dtype == "int8"`, `Int8Tables.quantize` (`quantize_codebooks_int8`, `quantize_projection_int8`) centers each subspace by its `float32` mean (`codebook_means` of shape `(M, d_sub)`), scales each subspace symmetrically to `int8` in `[-127, 127]` (`codebook_scales` of shape `(M,)`), and row-scales `projection` to `int8` (`projection_scales` of shape `(opq_dim,)`). `Int8Tables.dequantize` (`dequantize_codebooks_int8`, `dequantize_projection_int8`) reconstructs the exact `float32` tables used in memory for encoding, routing, and ADC scoring.
   - Document and centroid encoding (`pq_encode`) uses the stored/dequantized `float32` palette so quantized indices match online client LUTs.

### Querying, Scoring & Footprint
- **Query (`query` / `pq_lut`)**: Upconverts `projection` and `codebooks` to `float32`, applies $q \leftarrow q R^T$ when OPQ is active, and computes the `(Q, M, K_sub)` or `(M, K_sub)` lookup table in `float32`:
  $$\text{LUT}[m, c] = q_m \cdot C_{m, c} \quad (\text{or } q_m \cdot C_{m, c} - \tfrac{1}{2}\|C_{m, c}\|_2^2 \text{ for } \text{metric}=\text{"l2"}).$$
- **Scoring (`score` / `pq_adc_scores`)**: Accumulates $\sum_{m=0}^{M-1} \text{LUT}[m, \text{codes}[i, m]]$ in `float32`.
- **Payload & Client State**:
  - `bytes_per_row`: $\lceil M \cdot n_{\text{bits}} / 8 \rceil$ bytes ($M$ bytes when $n_{\text{bits}} = 8$).
  - `client_state_bytes` (`pq_client_bytes`): For `"fp32"` (`elem = 4`) and `"fp16"` (`elem = 2`), $\text{elem} \times \left(M \cdot K_{\text{sub}} \cdot d_{\text{sub}} + (\text{opq\_dim} \cdot d \text{ if OPQ else } 0)\right)$ bytes. For `"int8"`, $M \cdot K_{\text{sub}} \cdot d_{\text{sub}} + 4(M \cdot d_{\text{sub}} + M)$ bytes for `codebooks`, `codebook_means`, and `codebook_scales`, plus $\text{opq\_dim} \cdot d + 4\,\text{opq\_dim}$ bytes when OPQ is enabled. At $d = 384, M = 48, n_{\text{bits}} = 8$, a shared `fp32` codebook occupies $384\text{ KiB}$, `fp16` halves it to $192\text{ KiB}$, and `int8` reduces it to $96\text{ KiB} + 1{,}728\text{ B}$.

---

## 3. Tiptoe Uniform 5-Bit PCA (`pca_tiptoe.py`)

`src/palette/representations/pca_tiptoe.py` implements `PCATiptoeRepresentation` and the quantization/packing helpers (`quantize`, `pca_project_block`, `pca_transform`, `pack_pca_rows`, `unpack_pca_rows`) for the uniform 5-bit linear PCA quantization baseline from Tiptoe (Henzinger et al., SOSP 2023).

### Algorithm
1. **Input Scaling & Basis Fit (`fit`)**:
   - Given byte budget $B$ (or explicit `pca_dim`), uses component count $d_{\text{pca}} = \min(d, \lfloor 8 B / 5 \rfloor)$.
   - Quantizes training vectors via $Q(x) = \text{round}(\text{quant\_scale} \cdot x)$ (default `quant_scale = 32`) and fits a top-$d_{\text{pca}}$ PCA basis $W \in \mathbb{R}^{d \times d_{\text{pca}}}$ via `math.fit_pca`.
2. **Encoding (`encode`, `pack_pca_rows`, `unpack_pca_rows`)**:
   - Projects and clips each vector into signed 5-bit integers in $[-16, 15]$:
     $$P(x) = \text{clip}\!\left(\text{round}\!\left(\frac{Q(x) W}{\text{divisor}}\right), -16, 15\right) \in \{-16, \dots, 15\}^{d_{\text{pca}}},$$
     where `divisor` defaults to `1.0` when normalized and `10.0` otherwise.
   - Packs the 5-bit offset values $(P(x) + 16) \in \{0, \dots, 31\}$ LSB-first into $\lceil 5 d_{\text{pca}} / 8 \rceil$ `uint8` bytes per row.
3. **Query & Scoring (`query`, `score`)**:
   - Projects `float32` queries $q$ onto the PCA basis via `q @ self.components` without clipping or bit-shift truncation, and computes inner-product scores `q_state @ rows.T` in `float32` (automatically unpacking packed 5-bit `uint8` rows via `unpack_pca_rows`).
4. **Payload & Client State**:
   - `bytes_per_row`: $\lceil 5 d_{\text{pca}} / 8 \rceil$ bytes.
   - `client_state_bytes`: $d \cdot d_{\text{pca}} \cdot 4$ bytes for the `float32` projection basis $W$.

---

## 4. Exhaustive Representation Experiment (`experiments/representation.py`)

`experiments/representation.py` benchmarks `pq` (`PQRepresentation`, plain PQ and parametric OPQ) and `pca_tiptoe` (`PCATiptoeRepresentation`) at matched byte budgets $B \in \{32, 48, 64, 96, 192\}$ bytes/document alongside an uncompressed `fp32` reference (`1,536` bytes/document at $d = 384$) using full-corpus exhaustive scoring (no routing truncation):

```bash
uv run --no-sync python -m experiments.representation \
  --inputs ./data/msmarco_document_inputs --output ./results/representation \
  --budgets 32 48 64 96 192 --representations pq pca_tiptoe
```
