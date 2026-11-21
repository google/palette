# PIR Cost & Server-Work Models (`src/palette/metrics/`)

Reference for the analytical PIR byte and server-work models (`bytes.py`, `server_work.py`) alongside retrieval (`retrieval.py`) and candidate-reach (`reach.py`) evaluation in `src/palette/metrics/`. Cell bit-packing (`src/palette/pack.py`) is documented in [`../README.md`](../README.md#6-cell-packing-srcpalettepackpy), the `PALETTE` job wire format and bit-exact verification (`bench/jobs.py`) in [`../../../bench/README.md`](../../../bench/README.md#8-palette-job-format--bit-exact-verification-benchjobspy), and the native `pal-inspire` / `pal2-inspire` binaries and `padc` (C++) ADC scorer in [`../../../native/README.md`](../../../native/README.md).

## 1. Analytical Byte Models (`bytes.py`)

`src/palette/metrics/bytes.py` holds the exact serialized wire-byte model for the single-round PIR backend, **ReInsPIRe** ($t = 1$, $p = 65536$, ring degree $n = 2048$): `compute_reinspire_costs(rows, row_bytes, *, bundle_rows=1)` and `reinspire_from_geometry(geometry, *, bundle_rows=1)`.

Let $P$ be the number of color tables (probes per query), $R_i \ge 1$ the real (possibly unequal) cell count in color $i$, $u = \lceil B_{\text{row}} / 2 \rceil$ the `u16` words per row, and $b$ the resolved row bundle factor (`bundle_rows`, below). Each color table has $R'_i = \lceil R_i / b \rceil$ physical rows of $b \cdot u$ words. Every query is stateless across clients and carries a fresh key bundle inside the online request:

| | Bytes |
|---|---:|
| Online upload | $53248 + \sum_{i=0}^{P-1} \lceil \sigma R'_i / 8 \rceil$ |
| Online download | $(256(a+18)) \cdot N_{\text{resp}}$, with $N_{\text{resp}} = \lceil P \cdot b \cdot u / 2048 \rceil$ |
| Server storage | $2 \cdot b \cdot u \cdot \sum_i \text{round\_up}(R'_i, 32)$ |

- **Upload**: 4 packing-key polynomials at 52 bits (`53,248 B`) plus one seeded selector coefficient of $\sigma$ bits per physical row ($\sigma = 40$, i.e. `5 B`, when $\max_i R'_i \le 4096$, else $42$; `reinspire_auto_selector_bits`). Selectors of colors with $R'_i \le 2048$ share degree-2048 polynomials in contiguous whole-color intervals; a color with $R'_i > 2048$ uses $\lceil R'_i / 2048 \rceil$ samples of its own and all tables use centered words (`reinspire_selector_groups` / `reinspire_selector_plan`).
- **Download (continuous cross-color packing)**: The $P$ Stage-1 row outputs ($P \cdot b \cdot u$ LWE words) are concatenated across colors and packed into contiguous 2048-word RLWE responses, each rounded to `mask25/body18` through 32,768 rows (`11,008 B`) and `mask26/body18` above (`11,264 B`); `reinspire_response_layout` gives the per-response `(color, u16_range)` segments. Without bundling, $N_{\text{resp}} = \lceil P \lceil B_{\text{row}}/2 \rceil / 2048 \rceil$.
- **Row bundling (`bundle_rows`, `--bundle-rows`)**: `1` (default) retrieves one cell row per physical row; `>= 2` concatenates that many consecutive rows per physical row (shrinking selectors by $b$, growing responses by $b$); `0` picks the wire-optimal $b \in [1, 64]$ (`reinspire_choose_bundle_factor`, upstream `ChooseBundleFactor`; $b = 1$ whenever $\max_i R_i \le 2048$). `validate_bundle_rows(bundle_rows)` accepts any integer $\ge 0$; `resolve_reinspire_bundle` returns the resolved geometry.
- **Online database rows**: the server's inner-product loop rounds each color table up to a multiple of 32 physical rows (SIMD granularity); no other row padding is applied.
- **`Palette^2`** (`palette2.compute_palette2_costs`): each hop is costed as one `reinspire` table of `W_h`-byte rows (`compute_reinspire_costs(rows_h, W_h, bundle_rows=b)`), and the two hops are summed; see [`../../palette2/README.md`](../../palette2/README.md#3-wire-and-storage).

### Canonical Client-State Accounting (`client_state_bytes`, `compute_index_costs`)
- **`client_state_bytes(k, dimension, m_subvectors, *, n_bits=8, opq_dim=None, dtype="fp32", colored=True, n_codewords=None, n_train=None) -> int`**:
  Single canonical client-state byte formula shared across `compute_index_costs`, `choose_k` / `plan_geometry`, `bench`, and `experiments`:
  $$\text{client\_state\_bytes} = \text{router\_bytes} + \text{inner\_bytes} + \text{color\_bytes},$$
  where $\text{color\_bytes} = 2K$ (`uint16` color label per centroid) when `colored=True` and $0$ when `colored=False`, $\text{router\_bytes} = \lceil K \cdot M_{\text{sub}} \cdot n_{\text{bits}} / 8 \rceil$ (or $4 K d$ when `m_subvectors is None`), and $\text{inner\_bytes} = \text{pq\_client\_bytes}(M_{\text{sub}}, K_{\text{sub}}, \text{width}, \text{raw\_dim}, \text{dtype})$ ($0$ when `m_subvectors is None`).
- **`compute_index_costs(index)`** returns the ReInsPIRe wire model under `"reinspire"` and the online server work under `"server_work"`; `flatten_pir_costs` projects every scalar of `costs["reinspire"]` into a `reinspire_<key>` CSV column, plus the server-work counts. Configs without realized color counts use `balanced_rows(k, p)` (even floor/ceil split of $K$ rows over $P$ colors).

### Geometry Planning (`choose_k`, `choose_h`, `choose_p`, `plan_geometry`)
- `choose_k` picks the largest $K \le N$ whose `client_state_bytes` fits the budget $\Gamma$.
- `choose_h(documents, k, *, rho=DEFAULT_RHO)` is the pure cell capacity $H = \min(N, \max(1, \lceil \rho N / K \rceil))$ ($\rho = 2$ by default), shared by Palette and `Palette^2` (for Hop 1, and with $K/H$ swapped for $K_2$ under the $H_2$ rule).
- `choose_p(documents, k, alpha, *, rho=DEFAULT_RHO)` sets $P = \max(1, \lfloor \alpha K / \sqrt{\rho N} + \tfrac{1}{2} \rfloor)$ (half-up, $P \le \min(K, \text{MAX\_COLORS})$ with $\text{MAX\_COLORS} = 65{,}536$) so $S = P \cdot H \approx \alpha \sqrt{\rho N}$, and `plan_geometry(...) -> GeometryPlan(n_clusters, max_cluster_size, n_probe, coloring, alpha, alpha_hat, alpha_feasible)` derives $(K, H, P)$ from $(\Gamma, B, \alpha)$ and reports $\hat{\alpha} = P \cdot \min(H, N) / \sqrt{\rho N}$ and `alpha_feasible` ($\alpha \ge \sqrt{\rho N} / K$). Table height $M = \lceil K / P \rceil$ is derived; the realized per-color row counts are the actual color class sizes.

---

## 2. Dominant Online Server Work (`server_work.py`)

`compute_pir_server_work(rows, row_bytes, *, threads=1, bundle_rows=1)` and `server_work_from_geometry(geometry, *, threads=1, bundle_rows=1)` count the dominant ReInsPIRe ($t = 1$) online kernels, matching the native C++ implementation in `native/vendor/reinspire/` plus the `native/e2e/reinspire/` overlay. With $R'_i$, $b$, $u$, and $N_{\text{resp}}$ as in §1:

```text
database_scalar_macs              = b * u * sum_i round_up(R'_i, 32)
packing_scalar_macs               = 2 * n^2 * N_resp
packing_final_polynomial_products = 2 * N_resp
packing_key_forward_ffts          = 3
packing_final_inverse_ffts        = 2 * N_resp
```

The request's packing key is transformed once (`3` paired forward FFTs) and shared across all $P$ color tables.

### Multithreaded Partitioning (`reinspire_thread_tasks`, `PIR_THREAD_CPUS`)
When `PIR_THREAD_CPUS` lists $T$ logical CPUs, the server splits the $N_{\text{resp}}$ response blocks into $G = \min(N_{\text{resp}}, T)$ contiguous block groups; each group owns the Stage-1 `(color, u16_range)` slices feeding its responses, so block groups never synchronize. Spare threads split tall tables into $S = \min(\lceil \max_i R'_i / 2048 \rceil, \lfloor T / G \rfloor)$ 2048-row stripes whose Stage-1 outputs are summed before packing. Worker $w = g \cdot S + s$ pins itself to `online_cpus[w]` and first-touches its own prepared tables offline on its local NUMA node.

The packing gadget has two 17-bit digits. The exact profile is defined in `palette.reinspire_profile`; all precision choices use the tallest physical color table after row bundling.
