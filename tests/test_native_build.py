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

"""Tests for native/build.py: pinned source fetch/verify, per-protocol identities, options."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NATIVE = REPO / "native"


def _load_build():
    spec = importlib.util.spec_from_file_location("palette_native_build_under_test", NATIVE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_build()


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args], cwd=cwd, text=True
    ).strip()


def _upstream_repo(path: Path, files: dict[str, str]) -> str:
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    for name, text in files.items():
        (path / name).write_text(text)
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "pin")
    _git(path, "config", "uploadpack.allowReachableSHA1InWant", "true")
    return _git(path, "rev-parse", "HEAD")


def _archive(path: Path, files: dict[str, str]) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"proj-rev/{name}")
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    path.write_bytes(buf.getvalue())
    return hashlib.sha256(buf.getvalue()).hexdigest()


FAKE_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
mkdir -p "$ROOT/bin" "$WORK_DIR"
echo "$1" >> "$ROOT/builds.log"
env | sort > "$ROOT/env-$1.txt"
printf 'GO_VERSION=fake\\nCGO_LDFLAGS=-Lx\\n' > "$WORK_DIR/build-info.txt"
echo "$1 $RANDOM$RANDOM" > "$WORK_DIR/$1-bin"
cp "$WORK_DIR/$1-bin" "$ROOT/bin/$1-bin"
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A native root with two fake protocols over a git pin and an archive pin."""
    rev = _upstream_repo(tmp_path / "upstream", {"a.txt": "alpha\n"})
    archive = tmp_path / "arch.tar.gz"
    digest = _archive(archive, {"x.txt": "x\n", "sub/y.txt": "y\n"})
    pins = {
        "gitsrc": {"kind": "git", "repository": str(tmp_path / "upstream"), "revision": rev, "path": "vendor/gitsrc"},
        "arcsrc": {
            "kind": "archive",
            "repository": "https://github.com/o/arcsrc.git",
            "revision": "f" * 40,
            "archive_sha256": digest,
            "archive_url": archive.as_uri(),
            "path": "vendor/arcsrc",
        },
    }
    root = tmp_path / "native"
    for proto in ("pa", "pb"):
        (root / "e2e" / proto).mkdir(parents=True)
        (root / "e2e" / proto / "build.sh").write_text(FAKE_SCRIPT)
        (root / "e2e" / proto / "overlay.txt").write_text(proto)
    (root / "e2e/pb/changes.patch").write_text("header\n- change one\n- change two\ndiff --git a/x b/x\n- not a change\n")
    specs = {
        "pa": {
            "script": "e2e/pa/build.sh", "args": ("pa",), "binaries": ("pa-bin",), "trees": ("e2e/pa",),
            "sources": ("gitsrc",), "options": ("bazelisk",),
        },
        "pb": {
            "script": "e2e/pb/build.sh", "args": ("pb",), "binaries": ("pb-bin",), "trees": ("e2e/pb",),
            "sources": ("arcsrc",), "options": ("go", "seal_root"), "patches": ("e2e/pb/changes.patch",),
        },
    }
    monkeypatch.setattr(build, "PINNED_SOURCES", pins)
    monkeypatch.setattr(build, "PROTOCOL_SPECS", specs)
    (root / "build-options.json").write_text(json.dumps({"cache_dir": str(tmp_path / "cache")}))
    return root


def _builds(root: Path) -> list[str]:
    log = root / "builds.log"
    return log.read_text().split() if log.exists() else []


def _manifest(root: Path) -> dict:
    return json.loads((root / "bin/build.json").read_text())


def test_git_source_fetch_rejects_dirty_untracked_and_wrong_head(fake):
    record = build.ensure_source("gitsrc", fake)
    assert record["revision"] == build.PINNED_SOURCES["gitsrc"]["revision"]
    checkout = fake / "vendor/gitsrc"
    (checkout / "a.txt").write_text("edited\n")
    with pytest.raises(build.SourceError, match="modified checkout"):
        build.verify_source("gitsrc", fake)
    with pytest.raises(build.SourceError, match="--refetch"):
        build.ensure_source("gitsrc", fake)
    assert (checkout / "a.txt").read_text() == "edited\n"  # never discarded without --refetch
    build.ensure_source("gitsrc", fake, refetch=True)
    assert (checkout / "a.txt").read_text() == "alpha\n"
    (checkout / "new.txt").write_text("untracked\n")
    with pytest.raises(build.SourceError, match="modified checkout"):
        build.verify_source("gitsrc", fake)
    (checkout / "new.txt").unlink()
    _git(checkout, "commit", "-q", "--allow-empty", "-m", "moved")
    with pytest.raises(build.SourceError, match="HEAD"):
        build.verify_source("gitsrc", fake)


def test_archive_source_detects_edits_additions_and_bad_digest(fake, tmp_path):
    cache = tmp_path / "cache"
    record = build.ensure_source("arcsrc", fake, cache)
    assert record["archive_sha256"] == build.PINNED_SOURCES["arcsrc"]["archive_sha256"]
    tree = fake / "vendor/arcsrc"
    assert (tree / "sub/y.txt").read_text() == "y\n"
    (tree / "bazel-out").symlink_to(tmp_path)  # build output links are ignored
    build.verify_source("arcsrc", fake)
    (tree / "sub/y.txt").write_text("tampered\n")
    with pytest.raises(build.SourceError, match="modified"):
        build.verify_source("arcsrc", fake)
    build.ensure_source("arcsrc", fake, cache, refetch=True)
    (tree / "extra.txt").write_text("added\n")
    with pytest.raises(build.SourceError, match="modified"):
        build.verify_source("arcsrc", fake)
    (tree / "extra.txt").unlink()
    # An extraction without the marker is rejected until --refetch is passed.
    (tree / build.SOURCE_MARKER).unlink()
    with pytest.raises(build.SourceError, match="--refetch"):
        build.ensure_source("arcsrc", fake, cache)
    build.ensure_source("arcsrc", fake, cache, refetch=True)
    # A corrupted cached archive is rejected and removed before extraction.
    build.PINNED_SOURCES["arcsrc"]["archive_sha256"] = "0" * 64
    with pytest.raises(build.SourceError, match="archive sha256"):
        build.ensure_source("arcsrc", fake, cache, refetch=True)
    assert not list(cache.glob("arcsrc-*.tar.gz"))


def test_subset_build_preserves_unrequested_identity(fake):
    build.ensure_native(("pa", "pb"), root=fake)
    assert _builds(fake) == ["pa", "pb"]
    before = _manifest(fake)
    (fake / "e2e/pa/README.md").write_text("# doc edit does not invalidate overlay\n")
    (fake / "e2e/pb/overlay.txt").write_text("changed")
    build.ensure_native(("pa",), root=fake)
    after = _manifest(fake)
    assert _builds(fake) == ["pa", "pb"]  # pa up to date, pb not requested
    assert after["identity"]["pb"] == before["identity"]["pb"]  # stale pb not marked current
    assert after["binaries_sha256"] == before["binaries_sha256"]
    build.ensure_native(("pb",), root=fake)
    assert _builds(fake) == ["pa", "pb", "pb"]
    build.ensure_native(("pa", "pb"), root=fake)
    assert _builds(fake) == ["pa", "pb", "pb"]
    (fake / "bin/pa-bin").write_text("clobbered")
    build.ensure_native(("pa",), root=fake)
    assert _builds(fake)[-1] == "pa"


def test_options_exported_and_only_consumed_options_in_identity(fake):
    opts = {"bazelisk": "/opt/bzl", "cxx": "clang", "go": "/opt/go",
            "seal_root": "/opt/seal", "ngt_root": "/opt/ngt", "extra_lib_dirs": ["/l1", "/l2"], "jobs": 3}
    build.ensure_native(("pa", "pb"), root=fake, options=opts)
    env = dict(line.split("=", 1) for line in (fake / "env-pa.txt").read_text().splitlines() if "=" in line)
    expected = {"BAZELISK": "/opt/bzl", "CC": "clang", "CXX": "clang",
                "GO": "/opt/go", "SEAL_ROOT": "/opt/seal", "NGT_ROOT": "/opt/ngt", "EXTRA_LIB_DIRS": "/l1:/l2",
                "JOBS": "3", "GITSRC_SOURCE": str(fake / "vendor/gitsrc")}
    assert {k: env.get(k) for k in expected} == expected
    assert _manifest(fake)["identity"]["pa"]["options"] == {"bazelisk": "/opt/bzl"}
    pb_env = dict(line.split("=", 1) for line in (fake / "env-pb.txt").read_text().splitlines() if "=" in line)
    assert pb_env["PATCHES"] == str(fake / "e2e/pb/changes.patch") and env["PATCHES"] == ""
    build.ensure_native(("pa", "pb"), root=fake, options={**opts, "go": "/other/go", "jobs": 5})
    assert _builds(fake) == ["pa", "pb", "pb"]  # go is pb's input only; jobs is in no identity


def test_builder_identity_covers_own_spec_only(fake):
    build.ensure_native(("pa", "pb"), root=fake)
    build.PROTOCOL_SPECS["pb"]["binaries"] = ("pb-bin", "pb-extra")  # another protocol's spec edit
    build.ensure_native(("pa",), root=fake)
    assert _builds(fake) == ["pa", "pb"]
    build.PROTOCOL_SPECS["pa"]["libraries"] = ()  # own spec edit, seen only via builder_sha256
    build.ensure_native(("pa",), root=fake)
    assert _builds(fake) == ["pa", "pb", "pa"]


def test_unknown_options_and_protocols_rejected(fake):
    (fake / "build-options.json").write_text(json.dumps({"cxxx": "gcc"}))
    with pytest.raises(ValueError, match="unknown build options"):
        build.load_options(fake)
    with pytest.raises(ValueError, match="unknown protocols"):
        build.ensure_native(("nope",), root=fake)


def test_patched_builds_write_provenance(fake):
    build.ensure_native(("pb",), root=fake)
    prov_path = fake / "bin/pb-bin.provenance.json"
    prov = json.loads(prov_path.read_text())
    assert prov["changes"] == ["change one", "change two"]
    assert prov["go_version"] == "fake" and prov["environment"] == {"CGO_LDFLAGS": "-Lx"}
    assert prov["binary_sha256"] == build.sha256_file(fake / "bin/pb-bin")
    assert prov["sha256"]["pb-bin"] == prov["binary_sha256"]
    assert prov["source"]["arcsrc"]["revision"] == "f" * 40
    assert _manifest(fake)["provenance_sha256"]["pb-bin"] == build.sha256_file(prov_path)


def test_amora_requires_supplied_source_and_preserves_checkout(fake, monkeypatch):
    pin = {**build.PINNED_SOURCES["gitsrc"], "path": "vendor/amora"}
    monkeypatch.setitem(build.PINNED_SOURCES, "amora", pin)
    with pytest.raises(build.SourceError, match="upstream source is currently unavailable"):
        build.ensure_source("amora", fake)
    checkout = fake / pin["path"]
    assert not checkout.exists()
    _git(fake, "clone", "--quiet", pin["repository"], str(checkout))
    assert build.ensure_source("amora", fake)["revision"] == pin["revision"]
    with pytest.raises(build.SourceError, match="upstream source is currently unavailable"):
        build.ensure_source("amora", fake, refetch=True)
    assert (checkout / "a.txt").read_text() == "alpha\n"


def test_real_specs_reference_pins_scripts_and_trees():
    from palette.metrics.server_work import SOURCE_REVISIONS

    assert set(SOURCE_REVISIONS) == {"reinspire", "tiptoe", "pacmann"}
    assert SOURCE_REVISIONS == {k: build.PINNED_SOURCES[k]["revision"] for k in SOURCE_REVISIONS}
    assert "palette" not in (NATIVE / "build.py").read_text(encoding="utf-8").split("SOURCE_MARKER")[0]
    for name, pin in build.PINNED_SOURCES.items():
        assert len(pin["revision"]) == 40 and int(pin["revision"], 16) >= 0, name
        assert pin["kind"] in ("git", "archive") and pin["path"].startswith("vendor/")
        if pin["kind"] == "archive":
            assert len(pin["archive_sha256"]) == 64
    for name, spec in build.PROTOCOL_SPECS.items():
        assert (NATIVE / spec["script"]).is_file(), name
        assert all((NATIVE / t).is_dir() for t in spec["trees"]), name
        assert set(spec["sources"]) <= set(build.PINNED_SOURCES), name
        assert set(spec["options"]) <= set(build.DEFAULT_OPTIONS), name
        assert all((NATIVE / p).is_file() and build.patch_changes(NATIVE / p) for p in spec.get("patches", ())), name


# Upstream paths each Go build.sh exports before applying the protocol's PROTOCOL_SPECS patches.
EXPORTED_PATHS = {
    "tiptoe": ("search", "go.mod", "go.sum"),
    "pacmann": ("graphann", "pianopir", "private-search.go", "go.mod", "go.sum"),
    "pacmann-accuracy": ("graphann",),
}


@pytest.mark.parametrize("protocol", sorted(EXPORTED_PATHS))
def test_tracked_patches_apply_to_pinned_checkouts(tmp_path, protocol):
    spec = build.PROTOCOL_SPECS[protocol]
    (source,) = spec["sources"]
    try:
        build.verify_source(source, NATIVE)
    except build.SourceError as exc:
        pytest.skip(f"pinned {source} checkout not fetched: {exc}")
    checkout = NATIVE / build.PINNED_SOURCES[source]["path"]
    paths = EXPORTED_PATHS[protocol]
    tar = subprocess.run(["git", "-C", str(checkout), "archive", "HEAD", *paths], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp_path)], input=tar, check=True)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "apply", "--check", *(str(NATIVE / p) for p in spec["patches"]))


def test_cpp_padc_unit_tests():
    """Run padc's own `make test` (same flags and build/ directory as build.sh and the gate)."""
    cxx = build.load_options(NATIVE)["cxx"]
    with (NATIVE / ".build.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # build.sh runs the same make under this lock
        res = subprocess.run(
            ["make", "-s", "-C", str(NATIVE / "adc/cpp"), f"CXX={cxx}", f"-j{os.cpu_count() or 1}", "test"],
            capture_output=True, text=True, check=False,
        )
    assert res.returncode == 0, res.stdout + res.stderr
    assert " 0 failures" in res.stdout
