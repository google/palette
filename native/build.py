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

"""Fetch and verify pinned protocol sources, then build overlays via per-protocol build.sh scripts.

Every protocol has its own build identity (verified sources, overlay trees, script, its PROTOCOL_SPECS
entry and the build.sh environment contract, the build options and tool versions it consumes, native
library digests); native/bin/build.json records
the identity and binary SHA-256 of each protocol that was built, and builds of a protocol subset
leave the other protocols' records untouched.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import getpass
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCE_MARKER = ".palette-source.json"
# Fixed upstream commits; builds never follow moving branches. Git pins are shallow-fetched at the
# commit and must stay clean; archive pins are codeload tarballs checked against archive_sha256 and
# re-hashed (tree_sha256 in SOURCE_MARKER) on every build.
PINNED_SOURCES: dict[str, dict[str, str]] = {
    "reinspire": {
        "kind": "git",
        "repository": "https://github.com/google/palette.git",
        "revision": "22931f18c9789210c07dc389d83d13dbb152db7f",
        "path": "vendor/reinspire",
    },
    "tiptoe": {
        "kind": "git",
        "repository": "https://github.com/ahenzinger/tiptoe.git",
        "revision": "ba7cae43ab8686328897aabd3b7f861622d8ac8a",
        "path": "vendor/tiptoe",
    },
    "pacmann": {
        "kind": "git",
        "repository": "https://github.com/wuwuz/Pacmann.git",
        "revision": "5dc056d75ceaeeedba8cbbd6b0b1c0a00a78b674",
        "path": "vendor/pacmann",
    },
    "amora": {
        "kind": "git",
        "repository": "https://github.com/meander-wqh/Amora.git",
        "revision": "491f5ade135dcfb0f3d67a262f1e4d13f49b90b6",
        "path": "vendor/amora",
    },
}
DEFAULT_OPTIONS: dict[str, Any] = {
    "bazelisk": "bazelisk",
    "cxx": "gcc",
    "go": "go",
    "seal_root": None,
    "ngt_root": None,
    "extra_lib_dirs": [],
    "cache_dir": f"/tmp/{getpass.getuser()}-palette-native",
    "bazel_output_root": None,
    "jobs": 8,
}
_GO_TOOLS = {"go": ("{go}", "version")}
_PACMANN = {
    "script": "e2e/pacmann/build.sh",
    "trees": ("e2e/pacmann",),
    "sources": ("pacmann",),
    "options": ("go", "ngt_root", "extra_lib_dirs"),
    "tools": _GO_TOOLS,
    "libraries": (("ngt_root", "lib/libngt.so"),),
}
# Paths are relative to the native root. "options" lists the build options a protocol's binaries
# depend on (part of its identity); "tools" are version probes; "libraries" are (option, relative
# path) native dependencies whose SHA-256 joins the identity; "patches" are exported to build.sh
# as PATCHES (applied in order) and listed in provenance.json.
PROTOCOL_SPECS: dict[str, dict[str, Any]] = {
    "pal-inspire": {
        "script": "e2e/reinspire/build.sh",
        "binaries": ("pal-inspire-server", "pal-inspire-client", "pal2-inspire-client"),
        "trees": ("e2e/reinspire", "adc/cpp"),
        "sources": ("reinspire",),
        "options": ("bazelisk", "cxx"),
        "tools": {"cxx": ("{cxx}", "--version")},
    },
    "tiptoe": {
        "script": "e2e/tiptoe/build.sh",
        "binaries": ("tiptoe-harness",),
        "trees": ("e2e/tiptoe",),
        "sources": ("tiptoe",),
        "options": ("go", "seal_root", "extra_lib_dirs"),
        "tools": _GO_TOOLS,
        "libraries": (("seal_root", "lib/libseal-4.1.a"), ("seal_root", "include/SEAL-4.1/seal/util/config.h")),
        "patches": ("e2e/tiptoe/harness.patch",),
    },
    "pacmann": {
        **_PACMANN,
        "args": ("harness",),
        "binaries": ("pacmann-harness",),
        "patches": ("e2e/pacmann/graphann.patch", "e2e/pacmann/harness.patch"),
    },
    "pacmann-accuracy": {
        # Plaintext accuracy transport run by experiments/artifact_accuracy.pacmann_search.
        **_PACMANN,
        "args": ("accuracy",),
        "binaries": ("pacmann-accuracy",),
        "patches": ("e2e/pacmann/graphann.patch", "e2e/pacmann/accuracy.patch"),
    },
    "amora": {
        # amora-harness: fit / plaintext search / TCP server / TCP client.
        "script": "e2e/amora/build.sh",
        "binaries": ("amora-harness",),
        "trees": ("e2e/amora",),
        "sources": ("amora",),
        "options": ("cxx",),
        "tools": {"cxx": ("{cxx}", "--version")},
        "patches": ("e2e/amora/harness.patch",),
    },
}
DEFAULT_PROTOCOLS = ("pal-inspire",)


class SourceError(RuntimeError):
    """A vendored source is missing, modified, or not at its pinned revision."""


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a single file.

    Invariant: deterministic 64-char hex digest of raw file bytes.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


OVERLAY_EXCLUDE = ("build", "__pycache__", "README.md")


def tree_sha256(path: Path, exclude: tuple[str, ...] = OVERLAY_EXCLUDE, skip_files: tuple[str, ...] = ()) -> str:
    """Return deterministic SHA-256 digest over relative file paths and contents under path.

    Invariant: skips symlinks (e.g. bazel-* output links), any path with a component in exclude,
    and the relative paths in skip_files.
    """
    digest = hashlib.sha256()
    for item in sorted(Path(path).rglob("*")):
        rel = item.relative_to(path)
        if item.is_symlink() or not item.is_file() or rel.as_posix() in skip_files:
            continue
        if any(part in exclude for part in rel.parts):
            continue
        digest.update(rel.as_posix().encode("utf-8") + b"\0" + hashlib.sha256(item.read_bytes()).digest())
    return digest.hexdigest()


def source_tree_sha256(path: Path) -> str:
    """Return the tree digest of an extracted archive source (every regular file but SOURCE_MARKER)."""
    return tree_sha256(path, exclude=(), skip_files=(SOURCE_MARKER,))


def _git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True, stderr=subprocess.STDOUT).strip()


def verify_source(name: str, root: Path = ROOT) -> dict[str, str]:
    """Verify vendored source `name` against its pin and return its provenance record.

    Invariant: raises SourceError unless a git source is clean at its pinned HEAD, or an archive
    source's files hash to the tree_sha256 recorded when its pinned archive was extracted.
    """
    pin = PINNED_SOURCES[name]
    path = root / pin["path"]
    if not path.is_dir():
        raise SourceError(f"{name}: missing {path}")
    record = {"repository": pin["repository"], "revision": pin["revision"]}
    if pin["kind"] == "git":
        if not (path / ".git").exists():
            raise SourceError(f"{name}: {path} is not a git checkout")
        try:
            head = _git(path, "rev-parse", "HEAD")
            dirty = _git(path, "status", "--porcelain", "--untracked-files=all")
        except subprocess.CalledProcessError as exc:
            raise SourceError(f"{name}: git failed in {path}: {exc.output}") from exc
        if head != pin["revision"]:
            raise SourceError(f"{name}: HEAD {head} != pinned {pin['revision']}")
        if dirty:
            raise SourceError(f"{name}: modified checkout {path}:\n{dirty}")
        return record
    marker = path / SOURCE_MARKER
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SourceError(f"{name}: missing or unreadable {marker}") from exc
    expected = {"revision": pin["revision"], "archive_sha256": pin["archive_sha256"]}
    if {k: meta.get(k) for k in expected} != expected or "tree_sha256" not in meta:
        raise SourceError(f"{name}: {marker} does not match pin {expected}")
    actual = source_tree_sha256(path)
    if actual != meta["tree_sha256"]:
        raise SourceError(f"{name}: files under {path} were modified (tree {actual} != {meta['tree_sha256']})")
    return {**record, "archive_sha256": meta["archive_sha256"], "tree_sha256": actual}


def archive_url(pin: dict[str, str]) -> str:
    """Return the tarball URL for an archive pin (GitHub codeload unless archive_url overrides it)."""
    if "archive_url" in pin:
        return pin["archive_url"]
    slug = pin["repository"].removeprefix("https://github.com/").removesuffix(".git")
    return f"https://codeload.github.com/{slug}/tar.gz/{pin['revision']}"


@contextlib.contextmanager
def _staged(dest: Path) -> Iterator[Path]:
    """Yield a sibling staging directory that replaces dest only if the block succeeds."""
    staging = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=dest.parent))
    staging.chmod(0o755)
    try:
        yield staging
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        elif dest.exists():
            shutil.rmtree(dest)
        staging.replace(dest)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _fetch_git(pin: dict[str, str], dest: Path) -> None:
    with _staged(dest) as staging:
        subprocess.run(["git", "init", "-q", str(staging)], check=True)
        subprocess.run(["git", "-C", str(staging), "fetch", "-q", "--depth=1", pin["repository"], pin["revision"]], check=True)
        subprocess.run(["git", "-C", str(staging), "-c", "advice.detachedHead=false", "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)


def _fetch_archive(name: str, pin: dict[str, str], dest: Path, cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{name}-{pin['revision']}.tar.gz"
    if not archive.exists():
        partial = archive.with_name(archive.name + ".partial")
        with urllib.request.urlopen(archive_url(pin), timeout=300) as response:
            partial.write_bytes(response.read())
        partial.replace(archive)
    digest = sha256_file(archive)
    if digest != pin["archive_sha256"]:
        archive.unlink()
        raise SourceError(f"{name}: archive sha256 {digest} != pinned {pin['archive_sha256']}")
    with _staged(dest) as staging:
        with tarfile.open(archive) as handle:
            for member in handle.getmembers():
                rel = Path(*Path(member.name).parts[1:])
                if ".." in rel.parts or rel.is_absolute() or member.issym() or member.islnk():
                    raise SourceError(f"{name}: unsafe archive member {member.name}")
                if member.isfile():
                    out = staging / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(handle.extractfile(member).read())
                    out.chmod(member.mode & 0o777)
        meta = {
            "repository": pin["repository"],
            "revision": pin["revision"],
            "archive_sha256": digest,
            "tree_sha256": source_tree_sha256(staging),
        }
        (staging / SOURCE_MARKER).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def ensure_source(name: str, root: Path = ROOT, cache: Path | None = None, refetch: bool = False) -> dict[str, str]:
    """Fetch source `name` at its pin when missing (or when refetch is set), then verify it.

    Invariant: never discards an existing modified checkout unless refetch is True; returns the
    verify_source record.
    """
    pin = PINNED_SOURCES[name]
    dest = root / pin["path"]
    cache = Path(cache or DEFAULT_OPTIONS["cache_dir"])
    try:
        if not refetch:
            return verify_source(name, root)
    except SourceError as exc:
        if dest.exists():
            raise SourceError(f"{exc}; rerun with --refetch to discard it and fetch the pin") from exc
    if name == "amora":
        raise SourceError(
            "Amora upstream source is currently unavailable. Supply a clean checkout at "
            f"{pin['revision']} in {dest}; see native/e2e/amora/README.md."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if pin["kind"] == "git":
        _fetch_git(pin, dest)
    else:
        _fetch_archive(name, pin, dest, cache)
    return verify_source(name, root)


def load_options(root: Path = ROOT, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge DEFAULT_OPTIONS with root/build-options.json and overrides.

    Invariant: raises ValueError on unknown keys or non-positive jobs.
    """
    path = root / "build-options.json"
    options = dict(DEFAULT_OPTIONS)
    for layer in (json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}, overrides or {}):
        unknown = sorted(set(layer) - set(DEFAULT_OPTIONS))
        if unknown:
            raise ValueError(f"unknown build options {unknown}; known: {sorted(DEFAULT_OPTIONS)}")
        options.update(layer)
    if int(options["jobs"]) < 1:
        raise ValueError("jobs must be positive")
    options["extra_lib_dirs"] = [str(d) for d in options["extra_lib_dirs"]]
    return options


def build_env(options: dict[str, Any], root: Path = ROOT) -> dict[str, str]:
    """Return the build.sh environment: every build option exported plus vendored source paths.

    Invariant: build options override ambient BAZELISK/CC/CXX/GO/... variables.
    """
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(Path.home() / ".local/bin"), env.get("PATH", "")])
    cache = Path(options["cache_dir"])
    exported = {
        "BAZELISK": options["bazelisk"],
        "CC": options["cxx"],
        "CXX": options["cxx"],
        "GO": options["go"],
        "SEAL_ROOT": options["seal_root"] or "",
        "NGT_ROOT": options["ngt_root"] or "",
        "EXTRA_LIB_DIRS": os.pathsep.join(options["extra_lib_dirs"]),
        "CACHE_DIR": str(cache),
        "BAZEL_OUTPUT_ROOT": str(options["bazel_output_root"] or cache / "bazel"),
        "JOBS": str(options["jobs"]),
    }
    env.update({k: str(v) for k, v in exported.items()})
    for name, pin in PINNED_SOURCES.items():
        env[f"{name.upper()}_SOURCE"] = str(root / pin["path"])
    return env


def _tool_version(argv: list[str], env: dict[str, str]) -> str | None:
    try:
        out = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = (out.stdout or out.stderr).strip().splitlines()
    return lines[0] if out.returncode == 0 and lines else None


def _builder_sha256(spec: dict[str, Any]) -> str:
    """Digest of the builder logic a protocol's binaries depend on: its PROTOCOL_SPECS entry and the
    build_env contract exported to every build.sh (edits elsewhere in this file do not rebuild it).
    """
    payload = json.dumps(spec, sort_keys=True) + "\0" + inspect.getsource(build_env)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def protocol_identity(
    name: str, sources: dict[str, dict[str, str]], options: dict[str, Any], env: dict[str, str], root: Path = ROOT
) -> dict[str, Any]:
    """Return the build identity of protocol `name` from its verified sources and options.

    Invariant: depends only on inputs that protocol consumes, so other protocols' changes leave it unchanged.
    """
    spec = PROTOCOL_SPECS[name]
    libraries = {}
    for key, rel in spec.get("libraries", ()):
        lib = Path(options[key]) / rel if options.get(key) else None
        libraries[f"{key}/{rel}"] = sha256_file(lib) if lib is not None and lib.is_file() else None
    return {
        "sources": {s: sources[s] for s in spec["sources"]},
        "trees": {t: tree_sha256(root / t) for t in spec["trees"]},
        "script_sha256": sha256_file(root / spec["script"]),
        "args": list(spec.get("args", ())),
        "builder_sha256": _builder_sha256(spec),
        "options": {k: options[k] for k in spec["options"]},
        "tools": {k: _tool_version([p.format(**options) for p in argv], env) for k, argv in spec.get("tools", {}).items()},
        "libraries": libraries,
    }


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def patch_changes(patch: Path) -> list[str]:
    """Return the '- ' change lines of a patch header (text before the first 'diff --git')."""
    changes = []
    for line in patch.read_text(encoding="utf-8").splitlines():
        if line.startswith("diff --git"):
            break
        if line.startswith("- "):
            changes.append(line[2:].strip())
    return changes


def write_provenance(name: str, work: Path, identity: dict[str, Any], bin_dir: Path, root: Path = ROOT) -> Path:
    """Write bin/<binary>.provenance.json for a patched Go or C++ build from its WORK tree.

    Invariant: records the pin, patch change lists, go version, build environment (CGO_* or C/C++ compiler and
    flags from build-info.txt), native library digests and the SHA-256 of every file in WORK (sources, go.sum and
    the built binary).
    """
    spec = PROTOCOL_SPECS[name]
    binary = spec["binaries"][0]
    info = {}
    info_path = work / "build-info.txt"
    for line in info_path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        info[key] = value
    patches = [root / p for p in spec.get("patches", ())]
    payload = {
        "protocol": name,
        "binary": binary,
        "binary_sha256": sha256_file(bin_dir / binary),
        "source": identity["sources"],
        "changes": [c for p in patches for c in patch_changes(p)],
        "patches_sha256": {str(p.relative_to(root)): sha256_file(p) for p in patches},
        "go_version": info.get("GO_VERSION"),
        "environment": {k: v for k, v in info.items() if k != "GO_VERSION"},
        "native_dependency_sha256": identity["libraries"],
        "options": identity["options"],
        "sha256": {
            p.relative_to(work).as_posix(): sha256_file(p) for p in sorted(work.rglob("*")) if p.is_file() and not p.is_symlink()
        },
    }
    out = bin_dir / f"{binary}.provenance.json"
    _write_json_atomic(out, payload)
    return out


def ensure_native(
    protocols: tuple[str, ...] = DEFAULT_PROTOCOLS,
    force: bool = False,
    refetch: bool = False,
    root: Path = ROOT,
    options: dict[str, Any] | None = None,
) -> Path:
    """Fetch/verify sources, rebuild stale protocol binaries via build.sh, and update native/bin/build.json.

    Invariant: every requested binary in native/bin matches its recorded SHA-256 digest on return;
    records of protocols not requested are carried over unchanged.
    """
    unknown = sorted(set(protocols) - set(PROTOCOL_SPECS))
    if unknown:
        raise ValueError(f"unknown protocols {unknown}")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".build.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        options = load_options(root, options)
        cache = Path(options["cache_dir"])
        env = build_env(options, root)
        bin_dir = root / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        marker = bin_dir / "build.json"
        prev = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
        known_bins = {b for spec in PROTOCOL_SPECS.values() for b in spec["binaries"]}
        manifest = {
            "sources": PINNED_SOURCES,
            "identity": {k: v for k, v in prev.get("identity", {}).items() if k in PROTOCOL_SPECS},
            "binaries_sha256": {k: v for k, v in prev.get("binaries_sha256", {}).items() if k in known_bins},
            "provenance_sha256": {k: v for k, v in prev.get("provenance_sha256", {}).items() if k in known_bins},
        }
        verified: dict[str, dict[str, str]] = {}
        for name in dict.fromkeys(protocols):
            spec = PROTOCOL_SPECS[name]
            for source in spec["sources"]:
                if source not in verified:
                    verified[source] = ensure_source(source, root, cache, refetch)
            identity = protocol_identity(name, verified, options, env, root)
            recorded = manifest["binaries_sha256"]
            bins_ok = all(
                (bin_dir / b).is_file() and sha256_file(bin_dir / b) == recorded.get(b) for b in spec["binaries"]
            )
            if not force and bins_ok and manifest["identity"].get(name) == identity:
                continue
            work = cache / f"{name}-build"
            patches = os.pathsep.join(str(root / p) for p in spec.get("patches", ()))
            run_env = dict(env, WORK_DIR=str(work), PATCHES=patches)
            subprocess.run(["bash", str(root / spec["script"]), *spec.get("args", ())], env=run_env, check=True)
            for b in spec["binaries"]:
                recorded[b] = sha256_file(bin_dir / b)
            if spec.get("patches"):
                prov = write_provenance(name, work, identity, bin_dir, root)
                manifest["provenance_sha256"][spec["binaries"][0]] = sha256_file(prov)
            manifest["identity"][name] = identity
            _write_json_atomic(marker, manifest)
        _write_json_atomic(marker, manifest)
        return bin_dir


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for fetching, verifying and building native protocol binaries.

    Invariant: exits 0 only when all requested protocol binaries are up to date and verified.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--protocols", nargs="+", default=list(DEFAULT_PROTOCOLS), choices=[*PROTOCOL_SPECS, "all"],
        help="protocols to build ('all' for every protocol)",
    )
    parser.add_argument("--force", action="store_true", help="Force rebuild even when identities and digests match")
    parser.add_argument("--refetch", action="store_true", help="Discard and re-download the requested vendored sources")
    args = parser.parse_args(argv)
    protocols = tuple(PROTOCOL_SPECS) if "all" in args.protocols else tuple(args.protocols)
    bin_dir = ensure_native(protocols, force=args.force, refetch=args.refetch)
    print(f"Verified native binaries in {bin_dir}")


if __name__ == "__main__":
    main()
