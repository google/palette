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

"""Tests for ``palette prepare``: create-or-reuse inputs, hash verification, reuse links, and index-from-inputs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from palette.cli import main
from palette.config import IndexConfig
from palette.embedder import clear_embedder_cache
from palette.indexer import build_dataset_index, build_index_from_inputs
from palette.prepare import (
    PrefixRangeDocIds,
    PrepareSpec,
    _stream_prefix_doc_ids,
    load_inputs,
    prepare_inputs,
    read_manifest,
    verify_hashes,
)
from palette.storage import load, sha256_file
from tests.conftest import write_msmarco_docs, write_vecs

INDEX_KW = {
    "n_clusters": 3,
    "max_cluster_size": 10,
    "n_probe": 2,
    "coloring": "off",
    "m_subvectors": 2,
    "n_bits": 4,
}


@pytest.fixture
def sift_root(tmp_path: Path) -> Path:
    root = tmp_path / "texmex"
    (root / "sift").mkdir(parents=True)
    base = np.random.default_rng(3).normal(size=(24, 4)).astype(np.float32)
    write_vecs(root / "sift" / "sift_base.fvecs", base)
    write_vecs(root / "sift" / "sift_query.fvecs", base[:3] + 0.01)
    write_vecs(root / "sift" / "sift_groundtruth.ivecs", np.zeros((3, 4), dtype=np.int32))
    return root


@pytest.fixture
def msmarco_root(tmp_path: Path) -> Path:
    return write_msmarco_docs(tmp_path / "msmarco")


@pytest.fixture
def stub_encoder(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Deterministic 3-dim fake SentenceTransformer that counts encode calls and reports a commit hash."""
    calls = SimpleNamespace(encode=0, loads=[])

    class _Stub:
        max_seq_length = 128

        def __init__(self, name: str, revision: str | None = None) -> None:
            calls.loads.append((name, revision))
            self._config = SimpleNamespace(_commit_hash=revision or "abc123")

        def _first_module(self) -> SimpleNamespace:
            return SimpleNamespace(auto_model=SimpleNamespace(config=self._config))

        def encode(self, texts: list[str], *, normalize_embeddings: bool = False, **_: object) -> np.ndarray:
            calls.encode += 1
            vecs = np.asarray([[len(t), sum(map(ord, t)) % 97, 1.0] for t in texts], dtype=np.float32)
            return vecs / np.linalg.norm(vecs, axis=1, keepdims=True) if normalize_embeddings else vecs

    monkeypatch.setattr("palette.embedder.SentenceTransformer", _Stub)
    clear_embedder_cache()
    yield calls
    clear_embedder_cache()


def test_texmex_prepare_layout_and_reuse(
    tmp_path: Path, sift_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = PrepareSpec("sift", 24, 3, ground_truth_k=4)
    assert spec.encoder == "native" and spec.revision is None
    out = tmp_path / "inputs"
    manifest = prepare_inputs(spec, out, dataset_root=sift_root)
    assert {p.name for p in out.iterdir()} == {
        "vectors.npy", "query_vectors.npy", "qrels.json", "doc_ids.json",
        "query_ids.json", "ground_truth.npy", "manifest.json",
    }
    assert manifest["metadata"]["dataset_kind"] == "texmex"
    assert manifest["metadata"]["documents"] == 24 and manifest["metadata"]["dimension"] == 4
    assert manifest["dataset_root"] == str(sift_root.resolve())
    vectors, queries, qrels, doc_ids, query_ids = load_inputs(out)
    assert vectors.shape == (24, 4) and queries.shape == (3, 4) and not vectors.flags.writeable
    assert doc_ids[0] == "b0" and query_ids == ["q0", "q1", "q2"] and set(qrels) == set(query_ids)

    # Reuse never reloads: dataset_root is not part of the identity, the spec and hashes are.
    monkeypatch.setattr("palette.prepare.load_subset", lambda *a, **k: pytest.fail("reloaded dataset"))
    assert prepare_inputs(spec, out, dataset_root=tmp_path / "moved") == read_manifest(out)
    with pytest.raises(ValueError, match="differs in subset_size"):
        prepare_inputs(PrepareSpec("sift", 20, 3, ground_truth_k=4), out)
    with pytest.raises(ValueError, match="normalize=False"):
        PrepareSpec("sift", 24, 3, normalize=True)


def test_text_prepare_embeds_once_and_pins_revision(
    tmp_path: Path, msmarco_root: Path, stub_encoder: SimpleNamespace
) -> None:
    spec = PrepareSpec("msmarco_document", 6, 2, encoder="stub-model", seed=1)
    out = tmp_path / "inputs"
    manifest = prepare_inputs(spec, out, dataset_root=msmarco_root)
    assert stub_encoder.encode == 2  # documents + queries
    meta = manifest["metadata"]
    assert meta["dataset_kind"] == "msmarco_document" and meta["qrels_split"] == "dev"
    assert meta["encoder_name"] == "stub-model" and meta["encoder_revision"] == "abc123"
    assert meta["encoder_max_seq_length"] == 128 and meta["queries"] == 2 and meta["dimension"] == 3
    _, queries, qrels, doc_ids, query_ids = load_inputs(out)
    assert query_ids == ["01", "02"] and qrels == {"01": {"D18": 2, "D19": 1}, "02": {"D17": 1}}
    assert {"D17", "D18", "D19"} <= set(doc_ids) and len(doc_ids) == 6
    assert json.loads((out / "queries.json").read_text()) == {"01": "first question", "02": "second question"}
    np.testing.assert_array_equal(queries[0], [len("first question"), sum(map(ord, "first question")) % 97, 1.0])

    # Reuse: unpinned or matching pin is accepted without re-embedding; a different pin or encoder is not.
    prepare_inputs(spec, out)
    prepare_inputs(PrepareSpec("msmarco_document", 6, 2, encoder="stub-model", seed=1, revision="abc123"), out)
    assert stub_encoder.encode == 2
    with pytest.raises(ValueError, match="revision"):
        prepare_inputs(PrepareSpec("msmarco_document", 6, 2, encoder="stub-model", seed=1, revision="zzz"), out)
    with pytest.raises(ValueError, match="encoder, normalize"):
        prepare_inputs(PrepareSpec("msmarco_document", 6, 2, encoder="other", seed=1, normalize=True), out)
    with pytest.raises(ValueError, match="encoder name"):
        PrepareSpec("msmarco_document", 6, 2, encoder="native")

    # A pinned revision is passed to the model loader.
    prepare_inputs(
        PrepareSpec("msmarco_document", 6, 2, encoder="stub-model", revision="r1"),
        tmp_path / "pinned",
        dataset_root=msmarco_root,
    )
    assert ("stub-model", "r1") in stub_encoder.loads
    assert read_manifest(tmp_path / "pinned")["metadata"]["encoder_revision"] == "r1"


def test_hash_verification_reuse_links_and_overwrite_guard(tmp_path: Path, sift_root: Path) -> None:
    spec = PrepareSpec("sift", 24, 3, ground_truth_k=4)
    src = tmp_path / "src"
    prepare_inputs(spec, src, dataset_root=sift_root)

    dst = tmp_path / "dst"
    manifest = prepare_inputs(spec, dst, reuse=src)
    assert manifest["sha256"] == read_manifest(src)["sha256"]
    assert manifest["reused_from"]["path"] == str(src.resolve())
    assert (dst / "vectors.npy").stat().st_ino == (src / "vectors.npy").stat().st_ino
    with pytest.raises(ValueError, match="different spec"):
        prepare_inputs(PrepareSpec("sift", 24, 2, ground_truth_k=4), tmp_path / "dst2", reuse=src)
    assert not (tmp_path / "dst2").exists()

    (src / "doc_ids.json").unlink()  # break the hardlink before tampering
    (src / "doc_ids.json").write_text(json.dumps([f"x{i}" for i in range(24)]) + "\n")
    with pytest.raises(ValueError, match="hash mismatch.*doc_ids.json"):
        prepare_inputs(spec, src)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_inputs(src)
    assert load_inputs(src, verify=False)[3][0] == "x0"
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare_inputs(spec, tmp_path / "dst3", reuse=src)

    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "file").write_text("x")
    with pytest.raises(FileExistsError, match="without manifest.json"):
        prepare_inputs(spec, tmp_path / "junk", dataset_root=sift_root)


def test_index_from_inputs_matches_dataset_index_and_cli(tmp_path: Path, sift_root: Path) -> None:
    cfg = IndexConfig(metric="l2", **INDEX_KW)
    direct = build_dataset_index("sift", 24, 3, tmp_path / "direct", cfg, dataset_root=sift_root, ground_truth_k=4)

    flags = ["--dataset_name", "sift", "--subset_size", "24", "--num_queries", "3", "--ground_truth_k", "4"]
    assert main(["prepare", *flags, "--dataset_root", str(sift_root), "--output_dir", str(tmp_path / "inputs")]) == 0
    index_flags = ["--metric", "l2", *(x for k, v in INDEX_KW.items() for x in (f"--{k}", str(v)))]
    assert main(["index", "--inputs_dir", str(tmp_path / "inputs"), "--output_dir", str(tmp_path / "idx"), *index_flags]) == 0
    from_inputs = load(tmp_path / "idx")
    np.testing.assert_array_equal(from_inputs.codes, direct.codes)
    np.testing.assert_array_equal(from_inputs.cells, direct.cells)
    for name in ("doc_ids.json", "qrels.json", "query_ids.json", "query_vectors.npy", "ground_truth.npy"):
        assert (tmp_path / "idx" / name).read_bytes() == (tmp_path / "direct" / name).read_bytes()
    assert json.loads((tmp_path / "idx" / "inputs_manifest.json").read_text())["spec"]["dataset"] == "sift"

    # --dataset_name with --inputs_dir creates-or-reuses that folder; evaluate runs on the result.
    assert main(["index", *flags, "--inputs_dir", str(tmp_path / "inputs"), "--output_dir", str(tmp_path / "idx2"), *index_flags]) == 0
    assert main(["evaluate", "--index_dir", str(tmp_path / "idx2"), "--output_dir", str(tmp_path / "eval")]) == 0
    assert main(["index", "--output_dir", str(tmp_path / "idx3")]) == 1
    with pytest.raises(ValueError, match="metric='l2'"):
        build_index_from_inputs(tmp_path / "inputs", tmp_path / "idx4", IndexConfig(**INDEX_KW))


def test_text_index_from_inputs_requires_matching_encoder(
    tmp_path: Path, msmarco_root: Path, stub_encoder: SimpleNamespace
) -> None:
    prepare_inputs(
        PrepareSpec("msmarco_document", 6, 2, encoder="stub-model"), tmp_path / "inputs", dataset_root=msmarco_root
    )
    kw = {**INDEX_KW, "n_clusters": 2, "max_cluster_size": 4, "m_subvectors": 1}
    with pytest.raises(ValueError, match="differ from prepared inputs"):
        build_index_from_inputs(tmp_path / "inputs", tmp_path / "bad", IndexConfig(**kw))
    build_index_from_inputs(tmp_path / "inputs", tmp_path / "idx", IndexConfig(encoder="stub-model", **kw))
    assert (tmp_path / "idx" / "queries.json").is_file() and (tmp_path / "idx" / "query_vectors.npy").is_file()
    assert stub_encoder.encode == 2

    from palette.search import resolve_query_vector, run_search

    idx = load(tmp_path / "idx")
    # --query_id uses the stored pre-embedded vector (no new encode call) AND resolves text from queries.json.
    vec_id, text_id = resolve_query_vector(tmp_path / "idx", idx, query_id="01")
    assert text_id == "first question" and stub_encoder.encode == 2
    np.testing.assert_array_equal(vec_id, [len("first question"), sum(map(ord, "first question")) % 97, 1.0])
    res_id = run_search(tmp_path / "idx", query_id="01", top_k=2)
    assert res_id["query_text"] == "first question" and res_id["query_id"] == "01" and stub_encoder.encode == 2

    assert main(["embed", "--index_dir", str(tmp_path / "idx"), "--output_dir", str(tmp_path / "embed_id"), "--query_id", "01"]) == 0
    assert json.loads((tmp_path / "embed_id" / "query_data.json").read_text())["query"] == "first question"
    assert main(["search", "--index_dir", str(tmp_path / "idx"), "--query_id", "01", "--output_file", str(tmp_path / "search_id.json")]) == 0
    assert json.loads((tmp_path / "search_id.json").read_text())["query_text"] == "first question"
    assert stub_encoder.encode == 2

    # Free-text queries (--query_text) on prepared text-dataset indexes embed via the configured encoder.
    vec_txt, text_txt = resolve_query_vector(tmp_path / "idx", idx, query_text="free text query")
    assert text_txt == "free text query" and stub_encoder.encode == 3
    np.testing.assert_array_equal(vec_txt, [len("free text query"), sum(map(ord, "free text query")) % 97, 1.0])
    res_txt = run_search(tmp_path / "idx", query_text="another query", top_k=2)
    assert res_txt["query_text"] == "another query" and res_txt["query_id"] is None

    assert main(["search", "--index_dir", str(tmp_path / "idx"), "--query_text", "cli free text", "--output_file", str(tmp_path / "search_txt.json")]) == 0
    assert json.loads((tmp_path / "search_txt.json").read_text())["query_text"] == "cli free text"
    assert main(["embed", "--index_dir", str(tmp_path / "idx"), "--output_dir", str(tmp_path / "embed_txt"), "--query_text", "cli embed text"]) == 0
    assert json.loads((tmp_path / "embed_txt" / "query_data.json").read_text())["query"] == "cli embed text"


def test_verified_json_stamp_fast_skip_and_invalidation(
    tmp_path: Path, sift_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = PrepareSpec("sift", 24, 3, ground_truth_k=4)
    out = tmp_path / "inputs"
    prepare_inputs(spec, out, dataset_root=sift_root)
    assert not (out / ".verified.json").exists()

    manifest = read_manifest(out)
    verify_hashes(out, manifest)
    assert (out / ".verified.json").is_file()

    real_sha = sha256_file

    def guard_sha(path: Path) -> str:
        p = Path(path)
        if p.name == "manifest.json":
            return real_sha(p)
        raise AssertionError(f"unexpected data file re-hash on warm stamp hit: {p}")

    monkeypatch.setattr("palette.prepare.sha256_file", guard_sha)
    verify_hashes(out, manifest)
    vectors, _, _, doc_ids, _ = load_inputs(out)
    assert vectors.shape == (24, 4) and isinstance(doc_ids, PrefixRangeDocIds)
    monkeypatch.undo()

    # 1-byte in-place edit invalidates the stamp and raises ValueError.
    vec_path = out / "vectors.npy"
    orig_vec = vec_path.read_bytes()
    tampered = bytearray(orig_vec)
    tampered[-1] ^= 0xFF
    vec_path.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match=r"hash mismatch.*vectors\.npy"):
        verify_hashes(out, manifest)
    vec_path.write_bytes(orig_vec)
    verify_hashes(out, manifest)

    # File size change invalidates the stamp and raises ValueError.
    qids_path = out / "query_ids.json"
    orig_qids = qids_path.read_bytes()
    qids_path.write_bytes(orig_qids + b" ")
    with pytest.raises(ValueError, match=r"hash mismatch.*query_ids\.json"):
        verify_hashes(out, manifest)
    qids_path.write_bytes(orig_qids)
    verify_hashes(out, manifest)

    # In-memory sha256 map change (even with untouched manifest.json on disk) invalidates stamp.
    bad_manifest = {**manifest, "sha256": {**manifest["sha256"], "qrels.json": "0" * 64}}
    with pytest.raises(ValueError, match=r"hash mismatch.*qrels\.json"):
        verify_hashes(out, bad_manifest)

    # Corrupt .verified.json gracefully falls back to full verification and rewrites stamp.
    (out / ".verified.json").write_text("{corrupt", encoding="utf-8")
    verify_hashes(out, manifest)
    assert json.loads((out / ".verified.json").read_text(encoding="utf-8"))["manifest_sha256"] == sha256_file(
        out / "manifest.json"
    )

    # Read-only directory falls back cleanly without raising OSError when writing .verified.json.
    (out / ".verified.json").unlink()
    out.chmod(0o555)
    try:
        verify_hashes(out, manifest)
        assert not (out / ".verified.json").exists()
    finally:
        out.chmod(0o755)


def test_prefix_range_doc_ids_sequence_and_resolve_pos() -> None:
    for prefix, n in (("b", 25), ("", 12), ("doc_", 0)):
        ids = PrefixRangeDocIds(prefix, n)
        ref = [f"{prefix}{i}" for i in range(n)]
        assert len(ids) == len(ref) and list(ids) == ref and list(reversed(ids)) == list(reversed(ref))
        assert [ids[i] for i in range(-n, n)] == [ref[i] for i in range(-n, n)]
        for sl in (slice(None, 5), slice(-4, None), slice(2, 17, 3), slice(None, None, -1), slice(10, 2, -2)):
            assert ids[sl] == ref[sl]
        for bad_idx in (n, -n - 1):
            with pytest.raises(IndexError):
                _ = ids[bad_idx]
        with pytest.raises(TypeError):
            _ = ids[True]  # type: ignore[index]
        for i, item in enumerate(ref):
            assert item in ids and ids.resolve_pos(item) == i and ids.count(item) == 1 and ids.index(item) == i

    ids = PrefixRangeDocIds("b", 25)
    for non_canonical in ("b00", "b01", "00", "01", "-1", "b-1", "b25", "b", "", "x0", "b1a", "b\uff11"):
        assert ids.resolve_pos(non_canonical) is None and non_canonical not in ids and ids.count(non_canonical) == 0
        with pytest.raises(ValueError, match="not in PrefixRangeDocIds"):
            ids.index(non_canonical)
    assert ids.index("b7", 5, 10) == 7
    with pytest.raises(ValueError, match="not in PrefixRangeDocIds"):
        ids.index("b7", 8, 10)
    assert PrefixRangeDocIds("", 10).resolve_pos("0") == 0
    assert PrefixRangeDocIds("", 10).resolve_pos("00") is None
    assert PrefixRangeDocIds("", 10).resolve_pos("01") is None


def test_load_inputs_prefix_range_doc_ids_and_eval_parity(
    tmp_path: Path, prepared_inputs: object
) -> None:
    from experiments.helpers import prepare_eval_arrays, relevant_positions_from_qrels
    from palette.metrics.retrieval import (
        evaluate_search_positions,
        prepare_retrieval_eval,
        validate_eval_inputs,
    )

    make_inputs = prepared_inputs  # type: ignore[assignment]
    rng = np.random.default_rng(9)
    x = rng.standard_normal((40, 4)).astype(np.float32)
    q = rng.standard_normal((3, 4)).astype(np.float32)
    list_docs = [f"b{i}" for i in range(40)]
    qids = ["q0", "q1", "q2"]
    qrels = {"q0": {"b0": 3, "b39": 1, "b01": 2, "b999": 1}, "q1": {"b1": 2, "b15": 1}, "q2": {}}
    inp = make_inputs(x, q, qrels, list_docs, qids, name="pref_b")
    assert _stream_prefix_doc_ids(inp / "doc_ids.json", 40) == PrefixRangeDocIds("b", 40)
    _, _, loaded_qrels, doc_ids, loaded_qids = load_inputs(inp)
    assert isinstance(doc_ids, PrefixRangeDocIds) and doc_ids == PrefixRangeDocIds("b", 40)

    # Pretty-printed numeric doc_ids.json and single-item doc_ids.json also stream cleanly.
    pretty = tmp_path / "pretty_docs.json"
    pretty.write_text(json.dumps([str(i) for i in range(15)], indent=2) + "\n", encoding="utf-8")
    assert _stream_prefix_doc_ids(pretty, 15) == PrefixRangeDocIds("", 15)
    single = tmp_path / "single_docs.json"
    single.write_text('["d0"]\n', encoding="utf-8")
    assert _stream_prefix_doc_ids(single, 1) == PrefixRangeDocIds("d", 1)

    # Arbitrary or mid-array-diverging doc_ids.json falls back cleanly to list[str].
    inp_arb = make_inputs(x[:4], q[:1], {"q0": {"b0": 1}}, ["b0", "b1", "b2_custom", "b3"], ["q0"], name="arb")
    assert _stream_prefix_doc_ids(inp_arb / "doc_ids.json", 4) is None
    _, _, _, arb_docs, _ = load_inputs(inp_arb)
    assert isinstance(arb_docs, list) and arb_docs == ["b0", "b1", "b2_custom", "b3"]

    # Bit-exact parity between PrefixRangeDocIds and list[str] across retrieval & helper functions.
    validate_eval_inputs(x, q, doc_ids, loaded_qids)
    _, _, eval_docs, _ = prepare_eval_arrays(x, q, doc_ids, loaded_qids)
    assert eval_docs is doc_ids
    assert relevant_positions_from_qrels(loaded_qrels, doc_ids, loaded_qids) == relevant_positions_from_qrels(
        loaded_qrels, list_docs, loaded_qids
    )
    metrics = ["RR", "R@10", "P@10", "nDCG@10"]
    prep_range = prepare_retrieval_eval(loaded_qrels, doc_ids, loaded_qids, metrics=metrics)
    prep_list = prepare_retrieval_eval(loaded_qrels, list_docs, loaded_qids, metrics=metrics)
    pos_mat = np.array([[0, 1, 39, 5], [1, 15, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    assert evaluate_search_positions(prep_range, pos_mat) == evaluate_search_positions(prep_list, pos_mat)
