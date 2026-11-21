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

"""Unified Palette CLI with subcommands: prepare, index, embed, search, evaluate, build2, eval2."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import numpy as np

from palette.config import IndexConfig
from palette.embedder import DEFAULT_BATCH_SIZE
from palette.evaluation import evaluate
from palette.indexer import build_dataset_index, build_index_from_inputs
from palette.math import BATCH_SIZE
from palette.metrics.bytes import DEFAULT_RHO, realized_alpha
from palette.prepare import (
    DEFAULT_ENCODER,
    NATIVE_ENCODER,
    PrepareSpec,
    load_inputs,
    prepare_inputs,
    read_manifest,
)
from palette.search import compute_lut, resolve_query_vector, run_search
from palette.storage import (
    ensure_empty_output_dir,
    link_index_sidecars,
    load,
    load_doc_ids,
    load_query_batch,
    staged_dir,
    write_json,
)
from palette2 import (
    Palette2Config,
    Palette2Index,
    evaluate_palette2,
    plan_palette2_geometry,
)


def opt_int(value: str) -> int | None:
    """Parse an optional CLI integer where ``'none'`` or ``'all'`` (case-insensitive) returns ``None``.

    Invariant: returns ``int(value)`` or ``None``, raising ``argparse.ArgumentTypeError`` otherwise.
    """
    if value.strip().lower() in ("none", "all"):
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer or 'all'/'none', got {value!r}") from exc


def _add_index_config_flags(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags dynamically from the 14 fields of ``IndexConfig``."""
    defaults = IndexConfig()
    choices_map = {
        "metric": ("ip", "l2"),
        "coloring": ("off", "equitable", "localsearch"),
        "dtype": ("fp32", "fp16", "int8"),
    }
    optional_ints = {"num_colors", "train_size", "opq_dim"}
    for f in fields(IndexConfig):
        default_val = getattr(defaults, f.name)
        flag = f"--{f.name}"
        if f.name == "normalize":
            parser.add_argument(
                flag,
                action=argparse.BooleanOptionalAction,
                default=default_val,
                help="L2-normalize encoder outputs",
            )
        elif f.name in choices_map:
            parser.add_argument(flag, choices=choices_map[f.name], default=default_val)
        elif f.name in optional_ints:
            parser.add_argument(flag, type=opt_int, default=default_val)
        elif isinstance(default_val, int):
            parser.add_argument(flag, type=int, default=default_val)
        else:
            parser.add_argument(flag, type=str, default=default_val)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``palette`` argument parser with 7 subcommands.

    Invariant: ``index`` flags cover all 14 ``IndexConfig`` fields dynamically, while
    batch size flags remain CLI-only across subcommands.
    """
    parser = argparse.ArgumentParser(
        prog="palette",
        description="Palette quantization and colored cell routing CLI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_prep = sub.add_parser("prepare", help="Create or reuse embedded dataset inputs (vectors, queries, qrels).")
    p_prep.add_argument("--dataset_name", required=True, help="BEIR name, msmarco_document, sift, gist, or bigann")
    p_prep.add_argument("--subset_size", type=int, required=True, help="Target corpus size")
    p_prep.add_argument("--num_queries", type=int, required=True, help="Number of queries to retain")
    p_prep.add_argument("--output_dir", required=True, help="Prepared inputs directory (reused if it matches)")
    p_prep.add_argument("--dataset_root", help="Optional local dataset root (recorded, not part of the identity)")
    p_prep.add_argument("--qrels_split", help="Optional qrels split override")
    p_prep.add_argument("--ground_truth_k", type=int, default=100, help="TexMex ground-truth neighbors")
    p_prep.add_argument("--encoder", default=DEFAULT_ENCODER, help="SentenceTransformer name (ignored for TexMex)")
    p_prep.add_argument("--encoder_revision", help="Pin the encoder's hub revision (default: latest, recorded)")
    p_prep.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=False, help="L2-normalize")
    p_prep.add_argument("--seed", type=int, default=0, help="Distractor sampling seed")
    p_prep.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Encoder batch size")
    p_prep.add_argument("--reuse_inputs", help="Existing prepared directory to verify and hardlink from")

    p_index = sub.add_parser("index", help="Build a Palette index.")
    p_index.add_argument("--dataset_name", help="BEIR name, msmarco_document, sift, gist, or bigann")
    p_index.add_argument("--subset_size", type=int, help="Target corpus size")
    p_index.add_argument("--num_queries", type=int, help="Number of queries to retain")
    p_index.add_argument("--output_dir", required=True, help="Output index directory")
    p_index.add_argument(
        "--inputs_dir",
        help="Prepared inputs directory: alone, build from it; with --dataset_name, create or reuse it first",
    )
    p_index.add_argument("--dataset_root", help="Optional local dataset root")
    p_index.add_argument("--qrels_split", help="Optional qrels split override")
    p_index.add_argument("--ground_truth_k", type=int, default=100, help="TexMex ground-truth neighbors")
    p_index.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Encoder batch size (CLI-only)")
    p_index.add_argument("--compute_batch_size", type=int, default=BATCH_SIZE, help="Kernel batch size (CLI-only)")
    _add_index_config_flags(p_index)

    p_embed = sub.add_parser("embed", help="Embed a query and export its raw vector and ADC LUT.")
    p_embed.add_argument("--index_dir", required=True, help="Palette index directory")
    p_embed.add_argument("--output_dir", required=True, help="Output query artifact directory")
    g_embed = p_embed.add_mutually_exclusive_group(required=True)
    g_embed.add_argument("--query_text", help="Query text to encode")
    g_embed.add_argument("--query_id", help="Stored query ID to look up")
    p_embed.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Encoder batch size (CLI-only)")

    p_search = sub.add_parser("search", help="Route and search a single query against an index.")
    p_search.add_argument("--index_dir", required=True, help="Palette index directory")
    g_search = p_search.add_mutually_exclusive_group(required=True)
    g_search.add_argument("--query_text", help="Query text to search")
    g_search.add_argument("--query_id", help="Stored query ID to search")
    p_search.add_argument("--n_probe", type=int, help="Override uncolored probe count")
    p_search.add_argument("--top_k", type=int, default=10, help="Number of top results to return")
    p_search.add_argument("--output_file", help="Optional path to write JSON search result")

    p_eval = sub.add_parser("evaluate", help="Evaluate stored queries for retrieval, reach, and PIR costs.")
    p_eval.add_argument("--index_dir", required=True, help="Palette index directory")
    p_eval.add_argument("--output_dir", required=True, help="Output evaluation directory")
    p_eval.add_argument("--top_k", type=opt_int, default=100, help="Cutoff depth or 'all'")
    p_eval.add_argument("--metrics", nargs="+", help="Retrieval metrics to compute")
    p_eval.add_argument("--n_probe", type=int, help="Override uncolored probe count")
    p_eval.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Query batch size (CLI-only)")
    p_eval.add_argument("--save_run", action="store_true", help="Write full per-query rankings to run.jsonl")

    p_b2 = sub.add_parser("build2", help="Build a two-hop Palette^2 index from a prepared inputs directory.")
    p_b2.add_argument("--inputs_dir", required=True, help="Prepared inputs directory (palette prepare)")
    p_b2.add_argument("--output_dir", required=True, help="Output Palette^2 index directory")
    p_b2.add_argument("--budget_bytes", type=int, help="Client state budget Γ (plans K_1, H_1, K_2, H_2, P_1, P_2)")
    p_b2.add_argument("--alpha1", type=float, help="Hop-1 candidate factor α_1 (with --budget_bytes)")
    p_b2.add_argument("--alpha2", type=float, help="Hop-2 candidate factor α_2 (with --budget_bytes)")
    g_hop2 = p_b2.add_mutually_exclusive_group(required=True)
    g_hop2.add_argument("--h2", type=int, help="Hop-2 cell width H_2 (< H_1; the H_2 rule plans K_2)")
    g_hop2.add_argument("--kappa", type=float, help="Hop-2 cell ratio κ: K_2 = round(κ K_1) (with --budget_bytes)")
    for name, text in (("k1", "Hop-1 cells"), ("h1", "Hop-1 cell width"), ("k2", "Hop-2 cells"),
                       ("p1", "Hop-1 colors / probes"), ("p2", "Hop-2 colors / probes")):  # fmt: skip
        p_b2.add_argument(f"--{name}", type=int, help=f"{text} (explicit geometry instead of --budget_bytes)")
    p_b2.add_argument("--b2", type=int, required=True, help="Hop-2 residual code bytes B_2")
    p_b2.add_argument("--b1", type=int, default=16, help="Hop-1 residual code bytes B_1")
    p_b2.add_argument("--bc", type=int, default=32, help="Centroid code bytes B_c")
    p_b2.add_argument("--rho", type=float, default=DEFAULT_RHO, help="Capacity expansion ρ shared by both hops")
    p_b2.add_argument("--metric", choices=("ip", "l2"), default="ip")
    p_b2.add_argument("--opq_dim", type=opt_int, default=None, help="Rotation output dim d_eff (default d)")
    p_b2.add_argument("--train_size", type=opt_int, default=1_000_000, help="PCA / codebook training sample")
    p_b2.add_argument("--kmeans_train_size", type=opt_int, default=None, help="K-means training sample")
    p_b2.add_argument("--seed", type=int, default=0)
    p_b2.add_argument("--compute_batch_size", type=int, default=BATCH_SIZE, help="Compute batch size (CLI-only)")

    p_e2 = sub.add_parser("eval2", help="Evaluate stored queries against a Palette^2 index.")
    p_e2.add_argument("--index_dir", required=True, help="Palette^2 index directory")
    p_e2.add_argument("--output_dir", help="Optional output directory for summary.json and per_query.jsonl")
    p_e2.add_argument("--top_k", type=opt_int, default=100, help="Ranking depth or 'all'")
    p_e2.add_argument("--metrics", nargs="+", help="Retrieval metrics to compute")
    p_e2.add_argument("--bundle_rows", type=int, default=1, help="ReInsPIRe row bundling (1 off, 0 auto, b >= 2)")
    p_e2.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Query embedding batch size")
    return parser


def _cmd_prepare(args: argparse.Namespace) -> None:
    spec = PrepareSpec(
        args.dataset_name,
        args.subset_size,
        args.num_queries,
        encoder=args.encoder,
        revision=args.encoder_revision,
        normalize=args.normalize,
        seed=args.seed,
        qrels_split=args.qrels_split,
        ground_truth_k=args.ground_truth_k,
    )
    meta = prepare_inputs(
        spec, args.output_dir, dataset_root=args.dataset_root, batch_size=args.batch_size, reuse=args.reuse_inputs
    )["metadata"]
    print(f"{args.output_dir}: {meta['documents']} docs x {meta['dimension']}, {meta['queries']} queries")


def _cmd_index(args: argparse.Namespace) -> None:
    cfg_names = {f.name for f in fields(IndexConfig)}
    cfg = IndexConfig(**{k: getattr(args, k) for k in cfg_names})
    kw = {"batch_size": args.batch_size, "compute_batch_size": args.compute_batch_size}
    if args.dataset_name is None:
        if args.inputs_dir is None:
            raise ValueError("index needs --dataset_name/--subset_size/--num_queries or --inputs_dir")
        build_index_from_inputs(args.inputs_dir, args.output_dir, cfg, **kw)
        return
    if args.subset_size is None or args.num_queries is None:
        raise ValueError("--dataset_name requires --subset_size and --num_queries")
    build_dataset_index(
        args.dataset_name,
        args.subset_size,
        args.num_queries,
        args.output_dir,
        cfg,
        dataset_root=args.dataset_root,
        qrels_split=args.qrels_split,
        ground_truth_k=args.ground_truth_k,
        inputs_dir=args.inputs_dir,
        **kw,
    )


def _cmd_embed(args: argparse.Namespace) -> None:
    path = Path(args.index_dir)
    out = ensure_empty_output_dir(args.output_dir, "non-empty directory")
    index = load(path)
    vec, text = resolve_query_vector(
        path, index, query_text=args.query_text, query_id=args.query_id
    )
    lut = compute_lut(index, vec)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "raw_embedding.npy", vec, allow_pickle=False)
    np.save(out / "adc_lut.npy", lut, allow_pickle=False)
    write_json(
        out / "query_data.json",
        {"query": text, "query_id": args.query_id},
    )


def _cmd_build2(args: argparse.Namespace) -> None:
    inp, out = Path(args.inputs_dir), ensure_empty_output_dir(args.output_dir)
    spec = read_manifest(inp).get("spec") or {}
    if spec.get("encoder") == NATIVE_ENCODER and args.metric != "l2":
        raise ValueError("TexMex datasets require --metric l2")
    vectors = np.asarray(load_inputs(inp)[0], dtype=np.float32)
    n_docs, dim = vectors.shape
    common = {
        "b1": args.b1,
        "bc": args.bc,
        "metric": args.metric,
        "train_size": args.train_size,
        "kmeans_train_size": args.kmeans_train_size,
        "seed": args.seed,
        **{key: spec[key] for key in ("encoder", "normalize") if key in spec},
    }
    explicit = (args.k1, args.h1, args.k2, args.p1, args.p2)
    planned = (args.budget_bytes, args.alpha1, args.alpha2)
    if all(v is not None for v in explicit) and all(v is None for v in planned) and args.h2 is not None:
        cfg = Palette2Config(
            k1=args.k1, h1=args.h1, k2=args.k2, h2=args.h2, b2=args.b2, p1=args.p1, p2=args.p2,
            opq_dim=dim if args.opq_dim is None else args.opq_dim, **common,
        )  # fmt: skip
    elif all(v is not None for v in planned) and all(v is None for v in explicit):
        cfg = plan_palette2_geometry(
            n_docs, dim, args.budget_bytes, args.b2, args.alpha1, args.alpha2, h2=args.h2, kappa=args.kappa,
            rho=args.rho, opq_dim=args.opq_dim, **common,
        )  # fmt: skip
    else:
        raise ValueError(
            "build2 needs --budget_bytes/--alpha1/--alpha2 with --h2 or --kappa, "
            "or all of --k1/--h1/--k2/--p1/--p2 with --h2"
        )
    index = Palette2Index.build(vectors, cfg, batch_size=args.compute_batch_size)
    with staged_dir(out) as staging:
        index.save(staging)
        link_index_sidecars(inp, staging)
    alpha_hat = [realized_alpha(n_docs, cfg.hop(h)[2], cfg.hop(h)[1], rho=args.rho) for h in (1, 2)]
    print(
        f"{out}: K1={cfg.k1} H1={cfg.h1} K2={cfg.k2} H2={cfg.h2} B2={cfg.b2} P1={cfg.p1} P2={cfg.p2} "
        f"alpha_hat1={alpha_hat[0]:.3g} alpha_hat2={alpha_hat[1]:.3g} kappa_hat={cfg.k2 / cfg.k1:.3g} "
        f"client_state={index.client_state_bytes} B"
    )


def _cmd_eval2(args: argparse.Namespace) -> dict:
    path = Path(args.index_dir)
    out = None if args.output_dir is None else ensure_empty_output_dir(args.output_dir, "evaluation output")
    index = Palette2Index.load(path)
    qrels = json.loads((path / "qrels.json").read_text(encoding="utf-8"))
    query_ids, queries = load_query_batch(
        path, index.config.encoder, normalize=index.config.normalize, batch_size=args.batch_size
    )
    report = evaluate_palette2(
        index,
        queries,
        qrels,
        query_ids=query_ids,
        doc_ids=load_doc_ids(path, index.n_docs),
        metrics=args.metrics,
        top_k=args.top_k,
        bundle_rows=args.bundle_rows,
    )
    summary = {
        "config": index.config.to_dict(),
        "metrics": report["metrics"],
        "P_hit": report["P_hit"],
        "costs": report["costs"],
    }
    if out is not None:
        with staged_dir(out) as staging:
            write_json(staging / "summary.json", summary)
            with (staging / "per_query.jsonl").open("w", encoding="utf-8") as handle:
                for row in report["per_query"]:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``palette`` CLI."""
    args = build_parser().parse_args(argv)
    try:
        if args.subcommand == "prepare":
            _cmd_prepare(args)
        elif args.subcommand == "index":
            _cmd_index(args)
        elif args.subcommand == "embed":
            _cmd_embed(args)
        elif args.subcommand == "search":
            res = run_search(
                args.index_dir,
                query_text=args.query_text,
                query_id=args.query_id,
                n_probe=args.n_probe,
                top_k=args.top_k,
                output_file=args.output_file,
            )
            for row in res["retrieved_docs"]:
                print(f"{row['rank']:3d}. {row['doc_id']} ({row['score']:.4f})")
        elif args.subcommand == "evaluate":
            summary = evaluate(
                args.index_dir,
                args.output_dir,
                metrics=args.metrics,
                top_k=args.top_k,
                n_probe=args.n_probe,
                batch_size=args.batch_size,
                save_run=args.save_run,
            )
            for name, val in summary["metrics"].items():
                print(f"{name}: {val}")
        elif args.subcommand == "build2":
            _cmd_build2(args)
        elif args.subcommand == "eval2":
            summary = _cmd_eval2(args)
            for name, val in summary["metrics"].items():
                print(f"{name}: {val}")
            print(f"P_hit: {summary['P_hit']}")
            costs = summary["costs"]
            print(f"client_state_bytes: {costs['client_state_bytes']}")
            print(f"total_communication_bytes: {costs['total_communication_bytes']}")
    except (OSError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
