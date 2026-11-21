# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PALETTE / PALETTE2 job writers, fp16-to-fp32 upconverting Python reference client, and bit-exact record verification."""

from __future__ import annotations

import functools
import hashlib
import json
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from bench._workload import gather_pad_1hop_into, gather_pad_slices_into
from bench.records import Record
from palette.grouping import color_row_chunks, first_max_per_group, group_by_color
from palette.metrics import (
    TILE_BYTES,
    client_state_bytes,
    compute_index_costs,
    tile_columns,
)
from palette.metrics.server_work import reinspire_orig_row_u16, validate_bundle_rows
from palette.representations.pq import Int8Tables
from palette.storage import Index, write_json
from palette.storage import load as load_index
from palette2 import (
    adc_exact,
    compute_palette2_costs,
    half_norms,
    lut_exact,
    rotate_exact,
)

if TYPE_CHECKING:
    from palette2 import Palette2Index

MAGIC = b"PALETTE\x00"
HEADER = struct.Struct("<8s12Q")
WORKLOAD_HEADER = struct.Struct("<8s3Q")
METRICS = {"ip": 0, "l2": 1}
METRIC_NAMES = {0: "ip", 1: "l2"}
DTYPES = {"fp32": 0, "fp16": 1, "int8": 2}
DTYPE_NAMES = {0: "fp32", 1: "fp16", 2: "int8"}
QUERY_BATCH = 64  # queries per batched reference LUT / route in build_job
CHUNK_BYTES = 32 << 20  # padded workload bytes per streamed row chunk
PAL_META_FILE = "job.json"  # pal-inspire job metadata: digests, reference expectations, expected costs
PAL_JOB_FILES = ("client.pal", "workload.bin")
_I8, _U1, _U2, _U4, _F4 = (np.dtype(t) for t in (np.int8, np.uint8, "<u2", "<u4", "<f4"))
_Spec = tuple[np.dtype[Any], tuple[int, ...]]


def _chunk_rows(columns: int) -> int:
    """Rows of ``columns`` 4096 B tiles per streamed workload chunk (at most ``CHUNK_BYTES``, at least one row)."""
    return max(1, CHUNK_BYTES // (columns * TILE_BYTES))


def _table_dtype(tag: int) -> np.dtype[Any]:
    """Little-endian on-disk dtype of PALETTE float tables for dtype tag (1 = fp16, else fp32)."""
    return np.dtype("<f2") if tag == 1 else np.dtype("<f4")


@dataclass(frozen=True)
class Client:
    """In-memory PALETTE client state with codebooks and optional projection upconverted to float32."""

    d: int
    msub: int
    nbits: int
    dsub: int
    metric: int
    dtype: int
    opq_dim: int
    k: int
    p: int
    h: int
    q: int
    topk: int
    codebooks: np.ndarray
    projection: np.ndarray | None
    centroid_codes: np.ndarray
    cell_color: np.ndarray
    queries: np.ndarray
    expected_route: np.ndarray
    int8_tables: Int8Tables | None = None


def _book_specs(b: int, dsub: int) -> list[_Spec]:
    """``Int8Tables`` codebook layout: ``(b, 256, dsub)`` int8 books, ``(b, dsub)`` means and ``(b,)`` scales."""
    return [(_I8, (b, 256, dsub)), (_F4, (b, dsub)), (_F4, (b,))]


def _book_arrays(tables: Int8Tables) -> list[np.ndarray]:
    return [tables.codebooks, tables.codebook_means, tables.codebook_scales]


def _tail_specs(k: int, width: int, q: int, d: int, p: int) -> list[_Spec]:
    """Client file tail shared by PALETTE / PALETTE2: centroid codes, cell colors, queries, expected route."""
    return [(_U1, (k, width)), (_U2, (k,)), (_F4, (q, d)), (_U4, (q, p))]


def _validate_client_tail(
    codes: np.ndarray, color: np.ndarray, queries: np.ndarray, route: np.ndarray, *, k: int, width: int, q: int, d: int, p: int
) -> None:
    """Validate a client tail against ``_tail_specs(k, width, q, d, p)``; colors must cover exactly ``0 .. P - 1``."""
    if codes.shape != (k, width) or codes.dtype != np.uint8:
        raise ValueError(f"centroid codes must be ({k}, {width}) uint8")
    if color.shape != (k,) or color.dtype != np.uint16:
        raise ValueError(f"cell colors must be ({k},) uint16")
    if int(color.max()) >= p or len(np.unique(color)) != p:
        raise ValueError(f"cell colors must cover exactly 0 .. {p} - 1")
    if queries.shape != (q, d) or queries.dtype != np.float32 or not np.isfinite(queries).all():
        raise ValueError(f"queries must be finite ({q}, {d}) float32")
    if route.shape != (q, p) or route.dtype != np.uint32:
        raise ValueError(f"expected route must be ({q}, {p}) uint32")


def _write_client_file(path: Path, header: bytes, specs: Sequence[_Spec], arrays: Sequence[np.ndarray]) -> str:
    """Write ``header`` then each array in its on-disk spec dtype to path; invariant: returns the file's SHA-256."""
    payload = b"".join([header, *(np.ascontiguousarray(a, dtype=dt).tobytes() for (dt, _), a in zip(specs, arrays, strict=True))])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _read_client_file(data: bytes, at: int, specs: Sequence[_Spec], label: str) -> list[np.ndarray]:
    """Slice native-endian copies of every ``(dtype, shape)`` spec from ``data[at:]``; raises on truncated/trailing bytes."""
    arrays = []
    for dt, shape in specs:
        count = int(np.prod(shape, dtype=np.int64))
        if at + count * dt.itemsize > len(data):
            raise ValueError(f"truncated {label} body")
        arrays.append(np.frombuffer(data, dtype=dt, count=count, offset=at).astype(dt.newbyteorder("=")).reshape(shape))
        at += count * dt.itemsize
    if at != len(data):
        raise ValueError(f"trailing bytes in {label} file")
    return arrays


def _client_specs(dtype: int, d: int, msub: int, dsub: int, opq_dim: int, k: int, q: int, p: int) -> list[_Spec]:
    """``client.pal`` body: int8 books (+ projection) with ``<f4`` means / scales, or fp32/fp16 tables, then the tail."""
    if dtype == 2:
        tables = _book_specs(msub, dsub) + ([(_I8, (opq_dim, d)), (_F4, (opq_dim,))] if opq_dim else [])
    else:
        tdt = _table_dtype(dtype)
        tables = [(tdt, (msub, 256, dsub))] + ([(tdt, (opq_dim, d))] if opq_dim else [])
    return tables + _tail_specs(k, msub, q, d, p)


def validate_client(client: Client) -> None:
    """Validate PALETTE Client shapes, dtypes, and routing invariants; invariant: raises ValueError on any violation."""
    c = client
    if c.nbits != 8 or c.metric not in (0, 1) or c.dtype not in (0, 1, 2):
        raise ValueError("invalid PALETTE nbits (must be 8), metric, or dtype tag")
    if c.d < 1 or c.msub < 1 or c.dsub < 1 or c.msub * c.dsub < (c.opq_dim or c.d):
        raise ValueError("invalid PALETTE dimension/subvector geometry")
    if c.k < 1 or c.p < 1 or c.h < 1 or c.q < 1 or c.p > c.k:
        raise ValueError("invalid PALETTE cluster/probe/query counts")
    if c.codebooks.shape != (c.msub, 256, c.dsub) or not np.isfinite(c.codebooks).all():
        raise ValueError("invalid codebooks shape or non-finite entries")
    if (c.projection is None) != (c.opq_dim == 0) or (
        c.projection is not None and (c.projection.shape != (c.opq_dim, c.d) or not np.isfinite(c.projection).all())
    ):
        raise ValueError("projection shape or finiteness does not match opq_dim")
    _validate_client_tail(
        c.centroid_codes, c.cell_color, c.queries, c.expected_route, k=c.k, width=c.msub, q=c.q, d=c.d, p=c.p
    )


def write_client(path: Path, client: Client) -> str:
    """Serialize a PALETTE Client to path with fp32, fp16, or int8 tables; invariant: load_client(path) round-trips."""
    validate_client(client)
    c = client
    if c.dtype == 2:
        t8 = c.int8_tables if c.int8_tables is not None else Int8Tables.quantize(c.codebooks, c.projection)
        tables = [*_book_arrays(t8), *((t8.projection, t8.projection_scales) if c.opq_dim else ())]
    else:
        tables = [c.codebooks, *((c.projection,) if c.opq_dim else ())]
    hdr = HEADER.pack(MAGIC, c.d, c.msub, c.nbits, c.dsub, c.metric, c.dtype, c.opq_dim, c.k, c.p, c.h, c.q, c.topk)
    specs = _client_specs(c.dtype, c.d, c.msub, c.dsub, c.opq_dim, c.k, c.q, c.p)
    return _write_client_file(path, hdr, specs, [*tables, c.centroid_codes, c.cell_color, c.queries, c.expected_route])


def load_client(path: Path) -> Client:
    """Load a PALETTE Client from path and upconvert fp16/int8 tables to float32 on load; invariant: tables are float32."""
    data = Path(path).read_bytes()
    if len(data) < HEADER.size:
        raise ValueError("truncated PALETTE client header")
    magic, d, msub, nbits, dsub, metric, dtype, opq_dim, k, p, h, q, topk = HEADER.unpack_from(data, 0)
    if magic != MAGIC or dtype not in (0, 1, 2) or nbits != 8:
        raise ValueError("invalid PALETTE header")
    specs = _client_specs(dtype, d, msub, dsub, opq_dim, k, q, p)
    *tables, codes, color, queries, route = _read_client_file(data, HEADER.size, specs, "PALETTE client")
    if dtype == 2:
        tables8: Int8Tables | None = Int8Tables(*tables)
        books, proj = tables8.dequantize()
    else:
        tables8, books, proj = None, tables[0].astype(np.float32), tables[1].astype(np.float32) if opq_dim else None
    client = Client(d, msub, nbits, dsub, metric, dtype, opq_dim, k, p, h, q, topk, books, proj, codes, color, queries, route, tables8)
    validate_client(client)
    return client


def reference_lut(client: Client, queries: np.ndarray) -> np.ndarray:
    """Build the ``(msub, 2^nbits)`` float32 ADC LUT of a ``(d,)`` query, or ``(Q, msub, 2^nbits)`` of ``(Q, d)``.

    Invariant: bit-exact with the native PALETTE client; projection, codebook sums, and L2 half norms use the
    sequential float32 primitives of ``palette2`` (``rotate_exact`` / ``lut_exact`` / ``half_norms``).
    """
    q = np.asarray(queries, dtype=np.float32)
    padded = np.zeros(q.shape[:-1] + (client.msub * client.dsub,), dtype=np.float32)
    if client.opq_dim > 0 and client.projection is not None:
        padded[..., : client.opq_dim] = rotate_exact(q, client.projection.astype(np.float32, copy=False))
    else:
        padded[..., : client.d] = q
    books = client.codebooks.astype(np.float32, copy=False)
    return lut_exact(padded, books, half_norms(books) if client.metric == METRICS["l2"] else None)


def reference_route(
    client: Client,
    lut: np.ndarray,
    *,
    groups: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Route one ``(msub, cw)`` or a batch of ``(Q, msub, cw)`` LUTs across the K centroid codes.

    Invariant: returns ``(cell_scores, route, targets)``: the float32 centroid scores, the per-color winners
    (first max by cell id) ordered by ``(-score, cell id)`` as uint32, and each color's winner row (its rank among
    the cells of its color by ascending id) as uint64 in color order. ``groups`` is
    ``group_by_color(client.cell_color, client.p)``.
    """
    order, offsets, row = group_by_color(client.cell_color, client.p) if groups is None else groups
    if lut.ndim == 2:
        scores = adc_exact(lut, client.centroid_codes)
    else:
        scores = np.stack([adc_exact(one, client.centroid_codes) for one in lut])
    winners = first_max_per_group(scores, order, offsets)
    rank = np.lexsort((winners, -np.take_along_axis(scores, winners, axis=-1)), axis=-1)
    route = np.take_along_axis(winners, rank, axis=-1).astype(np.uint32)
    return scores, route, row[winners].astype(np.uint64)


def _distinct_topk(lut: np.ndarray, codes: np.ndarray, pos: np.ndarray, topk: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``(pos, scores)`` of the top-``topk`` distinct-code candidate slots, ranked by ``(-score, pos)``.

    Invariant: a slot is dropped when a better-ranked slot has identical code bytes, so the result holds
    ``min(topk, distinct codes)`` entries (the e64b6d24 code-bytes dedupe).
    """
    scores = adc_exact(lut, codes)
    ranked = np.lexsort((pos, -scores))
    keys = np.ascontiguousarray(codes[ranked]).view(np.dtype((np.void, codes.shape[1] * codes.itemsize))).ravel()
    first = np.unique(keys, return_index=True)[1]  # first (best-ranked) occurrence of every distinct code
    picked = ranked[np.sort(first)[:topk]]
    return pos[picked], scores[picked]


def reference_topk(
    client: Client, lut: np.ndarray, route: np.ndarray, tables: Sequence[bytes | np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score the routed PIR rows decoded from ``tables`` and select the global top-k distinct-code slots.

    Invariant: bit-exact with the native client and ``build_job``'s stored expectations: returns ``(cells, slots,
    cell*H + slot, scores)`` ranked by ``(-score, cell*H + slot)`` over all ``H`` slots of every routed cell. PQ
    codes are global, so every copy of a document replicated across cells has identical code bytes; each distinct
    code keeps its first slot, and the result holds ``min(topk, distinct codes)`` entries.
    """
    row = group_by_color(client.cell_color, client.p)[2]
    row_width = client.h * client.msub
    col_bytes = tile_columns(row_width) * TILE_BYTES
    cells = np.sort(np.asarray(route, dtype=np.int64))
    codes = np.stack([
        np.asarray(tables[int(client.cell_color[c])][int(row[c]) * col_bytes :][:row_width]).reshape(client.h, client.msub)
        for c in cells
    ])
    pos = (cells.astype(np.uint64)[:, None] * np.uint64(client.h) + np.arange(client.h, dtype=np.uint64)).ravel()
    top_pos, scores = _distinct_topk(lut, codes.reshape(-1, client.msub), pos, client.topk)
    return (top_pos // client.h).astype(np.uint32), (top_pos % client.h).astype(np.uint32), top_pos, scores


def _row_table(index: Index, cells: np.ndarray) -> np.ndarray:
    """Return the ``(len(cells), H_eff * M)`` uint8 PIR rows of ``cells``: the 1 B codes of their ``H_eff`` slots."""
    codes = index.codes[index.cells[np.asarray(cells, dtype=np.int64)]]
    return np.ascontiguousarray(codes.reshape(len(codes), -1), dtype=np.uint8)


def build_job(
    index: Index | Path,
    queries: np.ndarray,
    out_dir: Path,
    *,
    topk: int = 10,
    dtype: str | None = None,
    bundle_rows: int | None = None,
) -> dict[str, Any]:
    """Export a Palette Index and queries into a ``pal-inspire`` job: ``workload.bin``, ``client.pal``, ``job.json``.

    ``job.json`` holds the SHA-256 digests, the bit-exact reference expectations (``route`` / ``routed_rows`` /
    ``top_ids`` / ``top_scores`` per query) and the expected ``costs``: ``compute_index_costs(index,
    bundle_rows)["reinspire"]`` wire / storage bytes (``bundle_rows=None`` is the binaries' default, 1) and the
    ``client_state_bytes`` model of the state ``client.pal`` ships (codebooks, projection, 1 B centroid codes,
    u16 colors), which ``verify_records`` checks against the bytes the native client reports holding (0 B delta).
    Uncolored indexes are routed one winner per round-robin color ``cell % P``, and their costs are computed for
    that layout. Invariant: ``n_bits == 8`` and every one of a cell's ``H`` slots holds a corpus position (padding
    replicates documents), so the client needs neither slot counts nor rows: row ``r`` of color ``c`` is the
    ``r``-th cell of color ``c`` by ascending id. The workload is streamed in row chunks, never materialised.
    """
    br = validate_bundle_rows(bundle_rows)
    idx = load_index(index, mmap=False) if isinstance(index, (str, Path)) else index
    cfg = idx.config
    if cfg.n_bits != 8:
        raise ValueError(f"pal-inspire jobs require n_bits == 8 (1 B codes, bit-exact scores), got {cfg.n_bits}")
    if idx.cells.shape != (idx.n_cells, idx.h_eff) or int(idx.cells.min()) < 0 or int(idx.cells.max()) >= idx.n_docs:
        raise ValueError("every one of a cell's H slots must hold a corpus position")
    dt_name = cfg.dtype if dtype is None else dtype
    dt_tag = DTYPES[dt_name]
    tdt = _table_dtype(dt_tag)
    q_arr = np.ascontiguousarray(queries, dtype=np.float32)
    k, h, msub, nbits = idx.n_cells, idx.h_eff, cfg.m_subvectors, cfg.n_bits
    p = idx.p_eff
    colors = (np.arange(k) % p if idx.colors is None else np.asarray(idx.colors)).astype(np.uint16)
    groups = group_by_color(colors, p)
    order, offsets, _ = groups
    rows_per_color = np.diff(offsets).astype(int).tolist()
    # PQ trains min(2^n_bits, N) codewords, but PALETTE tables are always 2^n_bits wide: zero-pad the unused codewords,
    # which no code ever indexes.
    if dt_name == "int8":
        raw8 = idx.int8_tables if idx.int8_tables is not None else Int8Tables.quantize(idx.codebooks, idx.projection)
        pad_cw = (1 << nbits) - raw8.codebooks.shape[1]
        tables8: Int8Tables | None = (
            Int8Tables(
                np.pad(raw8.codebooks, ((0, 0), (0, pad_cw), (0, 0))),
                raw8.codebook_means,
                raw8.codebook_scales,
                raw8.projection,
                raw8.projection_scales,
            )
            if pad_cw
            else raw8
        )
        books_up, proj_up = tables8.dequantize()
    else:
        tables8 = None
        books_up = idx.codebooks.astype(tdt).astype(np.float32)
        books_up = np.pad(books_up, ((0, 0), (0, (1 << nbits) - books_up.shape[1]), (0, 0)))
        proj_up = None if idx.projection is None else idx.projection.astype(tdt).astype(np.float32)
    nq = len(q_arr)
    client = Client(
        q_arr.shape[1], msub, nbits, books_up.shape[2], METRICS[cfg.metric], dt_tag,
        0 if proj_up is None else proj_up.shape[0], k, p, h, nq, topk,
        books_up, proj_up, idx.centroid_codes.astype(np.uint8), colors, q_arr, np.zeros((nq, p), dtype=np.uint32),
        tables8,
    )  # fmt: skip
    exp_route, targets = np.zeros((nq, p), dtype=np.uint32), np.zeros((nq, p), dtype=np.uint64)
    top_ids, top_scores = [], []
    slot = np.arange(h, dtype=np.uint64)
    for start in range(0, nq, QUERY_BATCH):
        luts = reference_lut(client, q_arr[start : start + QUERY_BATCH])
        _, exp_route[start : start + len(luts)], targets[start : start + len(luts)] = reference_route(
            client, luts, groups=groups
        )
        for qi, lut in enumerate(luts, start=start):
            cells = np.sort(exp_route[qi].astype(np.int64))
            pos = (cells.astype(np.uint64)[:, None] * np.uint64(h) + slot).ravel()
            codes = idx.codes[idx.cells[cells]].reshape(len(pos), msub)
            top_pos, scores = _distinct_topk(lut, codes, pos, topk)
            top_ids.append(top_pos.tolist())
            top_scores.append([float(s) for s in scores])
    client = replace(client, expected_route=exp_route)
    out_dir = Path(out_dir)
    c_sha = write_client(out_dir / "client.pal", client)
    width = h * msub
    if (
        write_padded_workload is _DEFAULT_WRITE_PADDED_WORKLOAD
        and idx.codes.dtype == np.uint8
        and idx.codes.ndim == 2
        and idx.codes.flags.c_contiguous
        and idx.cells.dtype in (np.int32, np.int64)
        and idx.cells.ndim == 2
        and idx.cells.flags.c_contiguous
    ):
        w_sha, columns = _write_ordered_workload(
            out_dir / "workload.bin",
            rows_per_color,
            targets,
            order,
            lambda sl, dst: gather_pad_1hop_into(idx.codes, idx.cells, sl, dst),
            width=width,
        )
    else:
        chunks = color_row_chunks(order, offsets, _chunk_rows(tile_columns(width)), functools.partial(_row_table, idx))
        w_sha, columns = write_padded_workload(out_dir / "workload.bin", rows_per_color, targets, chunks, width=width)
    as_run = idx if idx.colors is not None else replace(
        idx, colors=colors.astype(np.int32), config=replace(cfg, coloring="equitable", num_colors=p)
    )
    pir = compute_index_costs(as_run, bundle_rows=br)["reinspire"]
    state = client_state_bytes(k, client.d, msub, n_bits=nbits, opq_dim=client.opq_dim or None, dtype=dt_name)  # type: ignore[arg-type]
    meta = {
        "format": "PALETTE", "system": "pal-inspire", "dtype": dt_name, "client_file": "client.pal",
        "client_sha256": c_sha, "workload_file": "workload.bin", "workload_sha256": w_sha, "p": p, "q": nq,
        "columns": columns, "k": k, "h": h, "topk": topk, "rows_per_color": rows_per_color, "bundle_rows": br,
        "costs": {
            "upload_bytes": int(pir["upload_bytes"]), "download_bytes": int(pir["download_bytes"]),
            "server_storage_bytes": int(pir["server_storage_bytes"]), "client_state_bytes": int(state),
        },
        "expected": {
            "route": exp_route.tolist(), "routed_rows": targets.tolist(), "top_ids": top_ids, "top_scores": top_scores,
        },
    }  # fmt: skip
    write_json(out_dir / PAL_META_FILE, meta, sort_keys=True)
    return meta


def load_job(job_dir: Path, name: str = PAL_META_FILE) -> dict[str, Any]:
    """Load the JSON metadata ``name`` (``job.json``; also ``job2.json``, ``amora_meta.json``) of a job or run dir."""
    return json.loads((Path(job_dir) / name).read_text(encoding="utf-8"))


def _verify(
    meta: Mapping[str, Any], records: Sequence[Record | Mapping[str, Any]], *, rounds: int, include_warmups: bool,
    cost_source: str,
) -> dict[str, Any]:
    """Verify Records bit-exactly against the reference ``expected`` and ``costs`` of a job's metadata.

    Invariant: every checked record (warmups only when ``include_warmups``) has ``online_rounds == rounds``, the
    reference ``route`` / ``routed_rows`` / ``top_ids``, float32-identical ``top_scores``, and exactly the
    expected upload, download, server storage, and client state bytes (0 B delta); raises ValueError on any
    missing field or mismatch, or when no record was checked.
    """
    expected, costs = meta["expected"], meta["costs"]
    checked = 0
    for item in records:
        rec = item if isinstance(item, Record) else Record.from_dict(dict(item))
        if rec.is_warmup and not include_warmups:
            continue
        qi = rec.query_index
        if not 0 <= qi < int(meta["q"]):
            raise ValueError(f"query_index {qi} out of range [0, {meta['q']})")
        missing = [name for name in ("route", "routed_rows", "top_ids", "top_scores") if not getattr(rec, name)]
        if missing:
            raise ValueError(f"query {qi}: missing {', '.join(missing)}")
        if rec.online_rounds != rounds:
            raise ValueError(f"query {qi}: online_rounds {rec.online_rounds} != {rounds}")
        for name in ("route", "routed_rows", "top_ids"):
            got, want = tuple(getattr(rec, name)), tuple(int(x) for x in expected[name][qi])
            if got != want:
                raise ValueError(f"query {qi}: {name} {got} != expected {want}")
        got_s = np.asarray(rec.top_scores, dtype=np.float32)
        want_s = np.asarray(expected["top_scores"][qi], dtype=np.float32)
        if got_s.shape != want_s.shape or not np.array_equal(got_s.view(np.uint32), want_s.view(np.uint32)):
            raise ValueError(f"query {qi}: top_scores {got_s.tolist()} are not bit-identical to {want_s.tolist()}")
        for name, key in (
            ("up_bytes", "upload_bytes"),
            ("down_bytes", "download_bytes"),
            ("server_storage_bytes", "server_storage_bytes"),
            ("client_state_bytes", "client_state_bytes"),
        ):
            if getattr(rec, name) != int(costs[key]):
                raise ValueError(f"query {qi}: {name} {getattr(rec, name)} != {cost_source} {costs[key]}")
        checked += 1
    if checked == 0:
        raise ValueError("no records to verify")
    return {
        "verified_queries": checked,
        "dtype": meta["dtype"],
        "online_rounds": rounds,
        "wire_delta_bytes": 0,
        "storage_delta_bytes": 0,
        "client_state_delta_bytes": 0,
    }


def verify_records(job_dir: Path, records: Sequence[Record | Mapping[str, Any]]) -> dict[str, Any]:
    """Verify ``pal-inspire`` (1 round) non-warmup Records against ``job.json`` (``compute_index_costs``)."""
    meta = load_job(job_dir)
    source = f"compute_index_costs(bundle_rows={meta['bundle_rows']})"
    return _verify(meta, records, rounds=1, include_warmups=False, cost_source=source)


# ---------------------------------------------------------------------------------------------------------------
# PALETTE2 (Palette^2, ``pal2-inspire``): two unmodified ``pal-inspire-server`` tables + one 2-RTT client
# ---------------------------------------------------------------------------------------------------------------

MAGIC2 = b"PALETTE2"
HEADER2 = struct.Struct("<8s15Q")
PAL2_CLIENT_FILE, PAL2_META_FILE = "client2.pal", "job2.json"
PAL2_WORKLOADS = ("hop1/workload.bin", "hop2/workload.bin")
PAL2_JOB_FILES = (PAL2_CLIENT_FILE, *PAL2_WORKLOADS)
PAL2_DTYPE = 2  # int8 tables with <f4 means / scales (the only Palette^2 dtype)


@dataclass(frozen=True)
class Client2:
    """In-memory ``client2.pal``: geometry, the ``int8`` rotation and three ``int8`` codebooks, and the Hop-1 cells.

    Invariant: ``books`` are ``(CB_cent, CB_res1, CB_res2)`` with ``(B, 256, d_eff / B)`` int8 codebooks; ``code_u1``
    is ``(K_1, B_c)`` uint8; ``cell_color_1`` is ``(K_1,)`` uint16 (a cell's row is its rank among the cells of its
    color by ascending id); ``expected_route_1`` is ``(Q, P_1)`` uint32. The stored client state is exactly ``Γ``:
    R, the codebooks, ``code_u1`` and the colors; queries and expected routes are job metadata.
    """

    d: int
    d_eff: int
    metric: int
    b_c: int
    b_1: int
    b_2: int
    k_1: int
    p_1: int
    h_1: int
    p_2: int
    h_2: int
    q: int
    topk: int
    rotation_int8: np.ndarray
    rotation_scales: np.ndarray
    books: tuple[Int8Tables, Int8Tables, Int8Tables]
    code_u1: np.ndarray
    cell_color_1: np.ndarray
    queries: np.ndarray
    expected_route_1: np.ndarray


def _client2_specs(d: int, d_eff: int, b_c: int, b_1: int, b_2: int, k_1: int, p_1: int, q: int) -> list[_Spec]:
    """``client2.pal`` body: int8 rotation + ``<f4`` scales, the three int8 codebooks, then the client tail."""
    books = [s for b in (b_c, b_1, b_2) for s in _book_specs(b, d_eff // b)]
    return [(_I8, (d_eff, d)), (_F4, (d_eff,)), *books, *_tail_specs(k_1, b_c, q, d, p_1)]


def validate_client2(client: Client2) -> None:
    """Validate Client2 shapes, dtypes, and Hop-1 routing invariants; invariant: raises ValueError on any violation."""
    c = client
    if c.metric not in (0, 1) or min(c.d, c.d_eff, c.b_c, c.b_1, c.b_2, c.k_1, c.p_1, c.h_1, c.p_2, c.h_2, c.q) < 1:
        raise ValueError("invalid PALETTE2 header")
    if c.p_1 > c.k_1 or max(c.p_1, c.p_2) > 0xFFFF or c.h_2 >= c.h_1:
        raise ValueError("invalid PALETTE2 probes or cell widths")
    if c.rotation_int8.shape != (c.d_eff, c.d) or c.rotation_int8.dtype != np.int8 or c.rotation_scales.shape != (c.d_eff,):
        raise ValueError("rotation must be int8 (d_eff, d) with (d_eff,) scales")
    for b, tables in zip((c.b_c, c.b_1, c.b_2), c.books, strict=True):
        if c.d_eff % b or tables.codebooks.shape != (b, 256, c.d_eff // b) or tables.codebooks.dtype != np.int8:
            raise ValueError(f"codebook of {b} subvectors must be int8 ({b}, 256, d_eff / {b})")
        if tables.codebook_means.shape != (b, c.d_eff // b) or tables.codebook_scales.shape != (b,):
            raise ValueError("codebook means / scales shape mismatch")
    _validate_client_tail(
        c.code_u1, c.cell_color_1, c.queries, c.expected_route_1, k=c.k_1, width=c.b_c, q=c.q, d=c.d, p=c.p_1
    )


def write_client2(path: Path, client: Client2) -> str:
    """Serialize a Client2 to ``client2.pal``; invariant: ``load_client2(path)`` round-trips and the SHA-256 is returned."""
    validate_client2(client)
    c = client
    hdr = HEADER2.pack(
        MAGIC2, c.d, c.d_eff, c.metric, 8, PAL2_DTYPE, c.b_c, c.b_1, c.b_2,
        c.k_1, c.p_1, c.h_1, c.p_2, c.h_2, c.q, c.topk,
    )  # fmt: skip
    arrays = [
        c.rotation_int8, c.rotation_scales, *(a for t in c.books for a in _book_arrays(t)),
        c.code_u1, c.cell_color_1, c.queries, c.expected_route_1,
    ]  # fmt: skip
    return _write_client_file(path, hdr, _client2_specs(c.d, c.d_eff, c.b_c, c.b_1, c.b_2, c.k_1, c.p_1, c.q), arrays)


def load_client2(path: Path) -> Client2:
    """Load ``client2.pal``; invariant: the int8 tables stay quantized (dequantize with ``Int8Tables.dequantize``)."""
    data = Path(path).read_bytes()
    if len(data) < HEADER2.size:
        raise ValueError("truncated PALETTE2 client header")
    magic, d, d_eff, metric, nbits, dtype, b_c, b_1, b_2, k_1, p_1, h_1, p_2, h_2, q, topk = HEADER2.unpack_from(data)
    if magic != MAGIC2 or nbits != 8 or dtype != PAL2_DTYPE:
        raise ValueError("invalid PALETTE2 header")
    specs = _client2_specs(d, d_eff, b_c, b_1, b_2, k_1, p_1, q)
    rot, rot_s, *arrays = _read_client_file(data, HEADER2.size, specs, "PALETTE2 client")
    books = tuple(Int8Tables(*arrays[i : i + 3]) for i in (0, 3, 6))
    client = Client2(
        d, d_eff, metric, b_c, b_1, b_2, k_1, p_1, h_1, p_2, h_2, q, topk, rot, rot_s, books, *arrays[9:]  # type: ignore[arg-type]
    )  # fmt: skip
    validate_client2(client)
    return client


def _validate_workload_targets(rows: Sequence[int], targets: np.ndarray) -> np.ndarray:
    tgt = np.ascontiguousarray(targets, dtype="<u8")
    if tgt.ndim != 2 or tgt.shape[1] != len(rows) or (tgt >= np.asarray(rows, dtype=np.uint64)[None, :]).any():
        raise ValueError("workload targets must be (Q, P) row indices within each color")
    return tgt


def _write_workload(
    path: Path,
    rows: Sequence[int],
    targets: np.ndarray,
    width: int,
    body: Callable[[Callable[[bytes | np.ndarray], None], np.ndarray], None],
) -> tuple[str, int]:
    """Stream a PALETTE workload: the ``<8s3Q`` header, ``<u8`` rows and ``(Q, P)`` targets, then ``body(put, padded)``.

    ``padded`` is a zeroed ``(_chunk_rows(columns), columns * 4096)`` uint8 buffer whose first ``width`` bytes per row
    ``body`` refills before each ``put``. Returns ``(sha256, columns)``.
    """
    columns = tile_columns(width)
    tgt = _validate_workload_targets(rows, targets)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("wb") as handle:

        def put(chunk: bytes | np.ndarray) -> None:
            handle.write(chunk)
            digest.update(chunk)

        put(WORKLOAD_HEADER.pack(MAGIC, len(rows), tgt.shape[0], columns))
        put(np.ascontiguousarray(rows, dtype="<u8").tobytes())
        put(tgt.tobytes())
        body(put, np.zeros((_chunk_rows(columns), columns * TILE_BYTES), dtype=np.uint8))
    return digest.hexdigest(), columns


def _write_ordered_workload(
    path: Path,
    rows: Sequence[int],
    targets: np.ndarray,
    order: np.ndarray,
    fill_chunk: Callable[[np.ndarray, np.ndarray], None],
    *,
    width: int,
) -> tuple[str, int]:
    order_i64 = np.ascontiguousarray(order, dtype=np.int64)
    if len(order_i64) != sum(int(m) for m in rows):
        raise ValueError(f"order length {len(order_i64)} != total rows {sum(int(m) for m in rows)}")

    def body(put: Callable[[bytes | np.ndarray], None], padded: np.ndarray) -> None:
        for pos in range(0, len(order_i64), len(padded)):
            order_slice = order_i64[pos : pos + len(padded)]
            fill_chunk(order_slice, padded)
            put(padded[: len(order_slice)])

    return _write_workload(path, rows, targets, width, body)


def write_padded_workload(
    path: Path,
    rows: Sequence[int],
    targets: np.ndarray,
    tables: Iterable[np.ndarray | Iterable[np.ndarray]],
    *,
    width: int,
) -> tuple[str, int]:
    """Stream a PALETTE workload file whose color ``c`` table is ``tables[c]``: ``rows[c]`` uint8 rows of ``width``.

    ``tables[c]`` is one ``(rows[c], width)`` array or an iterable of ``(r_i, width)`` row chunks with
    ``sum(r_i) == rows[c]``. Invariant: the file is the ``<8s3Q`` header, the ``<u8`` rows and ``(Q, P)`` targets,
    then every row zero-padded to ``columns = tile_columns(width)`` 4096 B tiles; at most ``CHUNK_BYTES`` of padded
    rows are buffered. Returns ``(sha256, columns)``.
    """

    def body(put: Callable[[bytes | np.ndarray], None], padded: np.ndarray) -> None:
        fill = 0
        for m, table in zip(rows, tables, strict=True):
            n_rows = 0
            for part in (table,) if isinstance(table, np.ndarray) else table:
                if part.ndim != 2 or part.shape[1] != width or part.dtype != np.uint8:
                    raise ValueError(f"color table must be ({m}, {width}) uint8, got {part.dtype} {part.shape} rows")
                n_rows += len(part)
                start = 0
                while start < len(part):
                    take = min(len(part) - start, len(padded) - fill)
                    padded[fill : fill + take, :width] = part[start : start + take]
                    fill, start = fill + take, start + take
                    if fill == len(padded):
                        put(padded)
                        fill = 0
            if n_rows != int(m):
                raise ValueError(f"color table must be ({m}, {width}) uint8, got {n_rows} rows")
        if fill:
            put(padded[:fill])

    return _write_workload(path, rows, targets, width, body)


_DEFAULT_WRITE_PADDED_WORKLOAD = write_padded_workload


def load_workload(path: Path) -> tuple[int, int, int, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Map a PALETTE workload file read-only; invariant: returns ``(p, q, columns, rows, targets, tables)``.

    ``tables[c]`` is a zero-copy uint8 view of color ``c``'s padded rows (the file is never read into memory).
    """
    data = np.memmap(path, dtype=np.uint8, mode="r")
    magic, p, q, columns = WORKLOAD_HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError(f"bad PALETTE workload magic: {magic!r}")
    at = WORKLOAD_HEADER.size
    rows = np.frombuffer(data, dtype="<u8", count=p, offset=at).copy()
    targets = np.frombuffer(data, dtype="<u8", count=q * p, offset=at + p * 8).copy().reshape(q, p)
    at += (p + q * p) * 8
    tables = []
    for m in rows:
        nbytes = int(m) * columns * TILE_BYTES
        tables.append(data[at : at + nbytes])
        at += nbytes
    if at != len(data):
        raise ValueError("trailing bytes in PALETTE workload file")
    return p, q, columns, rows, targets, tables


def _c_u8_rows(arr: np.ndarray, k: int, dtypes: tuple[Any, ...]) -> np.ndarray | None:
    if arr.shape[:1] != (k,) or not arr.flags.c_contiguous or arr.dtype not in tuple(np.dtype(d) for d in dtypes):
        return None
    return arr.view(np.uint8).reshape(k, -1)


def _palette2_hop_slices(
    index: Palette2Index, hop: int, k: int, width: int
) -> tuple[np.ndarray, tuple[np.ndarray, ...]] | None:
    parts = (
        ((index.res_codes1, (np.uint8,)), (index.ptrs1, ("<u2",)))
        if hop == 1
        else ((index.code_u2, (np.uint8,)), (index.res_codes2, (np.uint8,)), (index.layout2.cells, ("<i4", "<u4")))
    )
    slices = tuple(_c_u8_rows(arr, k, dtypes) for arr, dtypes in parts)
    if any(s is None for s in slices) or sum(int(s.shape[1]) for s in slices if s is not None) != width:
        return None
    return index._cache[f"groups{hop}"][0], slices  # type: ignore[return-value]


def export_palette2_job(
    index: Palette2Index, queries: np.ndarray, out_dir: Path, *, topk: int = 10, bundle_rows: int = 1
) -> dict[str, Any]:
    """Export a Palette2Index and queries into a ``pal2-inspire`` job directory.

    Writes ``client2.pal``, ``hop1/workload.bin`` (targets = reference Hop-1 rows), ``hop2/workload.bin`` (targets =
    reference bridge rows, dummy ``0`` for unhit colors) and ``job2.json`` holding every hop's ``PIR_ROW_U16``,
    ``compute_palette2_costs(index, bundle_rows=bundle_rows)`` and the bit-exact ``Palette2Index.reference_query``
    expectations that ``verify_palette2_records`` checks. Invariant: row ``r`` of color ``c`` is the ``r``-th cell
    of color ``c`` by ascending cell id (``Palette2Index.cell_at``), so offline pointers never depend on bundling.
    """
    cfg, out = index.config, Path(out_dir)
    q_arr = np.ascontiguousarray(queries, dtype=np.float32)
    if q_arr.ndim != 2 or q_arr.shape[1] != index.dim or not len(q_arr):
        raise ValueError(f"queries must be a non-empty (Q, {index.dim}) matrix")
    traces = [index.reference_query(q, topk) for q in q_arr]
    client = Client2(
        index.dim, cfg.opq_dim, METRICS[cfg.metric], cfg.bc, cfg.b1, cfg.b2, cfg.k1, cfg.p1, cfg.h1, cfg.p2, cfg.h2,
        len(q_arr), int(topk), index.rotation_int8, index.rotation_scales, (index.cb_cent, index.cb_res1, index.cb_res2),
        index.code_u1, np.asarray(index.layout1.colors, dtype=np.uint16), q_arr,
        np.stack([t.route_1 for t in traces]).astype(np.uint32),
    )  # fmt: skip
    c_sha = write_client2(out / PAL2_CLIENT_FILE, client)
    costs = compute_palette2_costs(index, bundle_rows=bundle_rows)
    hops: dict[str, Any] = {}
    for h, rel, targets in (
        (1, PAL2_WORKLOADS[0], np.stack([t.targets_1 for t in traces])),
        (2, PAL2_WORKLOADS[1], np.stack([t.rows_2 for t in traces])),
    ):
        k, hh, p, b = cfg.hop(h)
        width, rows = cfg.row_bytes[h - 1], index.rows_per_color(h)
        fast = (
            _palette2_hop_slices(index, h, k, width)
            if write_padded_workload is _DEFAULT_WRITE_PADDED_WORKLOAD
            else None
        )
        if fast is not None:
            order_h, slices_h = fast
            w_sha, columns = _write_ordered_workload(
                out / rel,
                rows,
                targets,
                order_h,
                lambda sl, dst, n=k, s=slices_h: gather_pad_slices_into(sl, n, s, dst),
                width=width,
            )
        else:
            tables = index.color_tables(h, _chunk_rows(tile_columns(width)))
            w_sha, columns = write_padded_workload(out / rel, rows, targets, tables, width=width)
        pir = costs[f"hop{h}"]["pir"]
        hops[f"hop{h}"] = {
            "workload_file": rel, "workload_sha256": w_sha, "k": k, "h": hh, "p": p, "b": b, "row_bytes": width,
            "pir_row_u16": reinspire_orig_row_u16(width), "columns": columns, "rows_per_color": rows,
            "bundle_rows": int(pir["bundle_rows"]), "upload_bytes": int(pir["upload_bytes"]),
            "download_bytes": int(pir["download_bytes"]), "server_storage_bytes": int(pir["server_storage_bytes"]),
        }  # fmt: skip
    meta = {
        "format": "PALETTE2", "system": "pal2-inspire", "dtype": "int8", "metric": cfg.metric,
        "client_file": PAL2_CLIENT_FILE, "client_sha256": c_sha, "q": len(q_arr), "topk": int(topk),
        "bundle_rows": int(bundle_rows), "config": cfg.to_dict(), **hops,
        "costs": {key: int(costs[key]) for key in (
            "upload_bytes", "download_bytes", "total_communication_bytes", "server_storage_bytes",
            "client_state_bytes", "dict_bytes", "hop1_index_bytes",
        )},
        "expected": {
            "route": [t.route_1.tolist() for t in traces],
            "routed_rows": [[*t.targets_1.tolist(), *t.rows_2.tolist()] for t in traces],
            "hit_colors": [int(t.hit_mask.sum()) for t in traces],
            "top_ids": [t.top_ids.tolist() for t in traces],
            "top_scores": [[float(s) for s in t.top_scores] for t in traces],
        },
    }  # fmt: skip
    write_json(out / PAL2_META_FILE, meta, sort_keys=True)
    return meta


def load_palette2_job(job_dir: Path) -> dict[str, Any]:
    """Load ``job2.json`` from a ``pal2-inspire`` job or run directory."""
    return load_job(job_dir, PAL2_META_FILE)


def verify_palette2_records(job_dir: Path, records: Sequence[Record | Mapping[str, Any]]) -> dict[str, Any]:
    """Verify ``pal2-inspire`` (2 rounds) Records, warmups included, against ``job2.json`` (``compute_palette2_costs``).

    ``routed_rows`` are the Hop-1 rows followed by the bridge rows.
    """
    return _verify(load_palette2_job(job_dir), records, rounds=2, include_warmups=True, cost_source="compute_palette2_costs")
