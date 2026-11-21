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

"""Environment probes shared by ``smoke/check_setup.py`` and the smoke tests.

Every probe returns a :class:`Probe` with a one-line detail and, when it fails, the command or setting that fixes it.
Capabilities are named sets of probes; the smoke tests skip with the failing probes of the
capability they need, so a skip reason reads exactly like the setup check.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
NATIVE = REPO / "native"
BIN_DIR = NATIVE / "bin"
BUILD_CMD = "uv run --no-sync python native/build.py --protocols {}"
SYNC_CMD = "uv sync --frozen"

# Native binary -> native/build.py protocol that produces it.
BINARIES: dict[str, str] = {
    "pal-inspire-server": "pal-inspire",
    "pal-inspire-client": "pal-inspire",
    "pal2-inspire-client": "pal-inspire",
    "tiptoe-harness": "tiptoe",
    "pacmann-harness": "pacmann",
    "pacmann-accuracy": "pacmann-accuracy",
    "amora-harness": "amora",
}
# Fallback when native/build.py cannot be loaded (its own DEFAULT_OPTIONS are authoritative).
_DEFAULT_OPTIONS: dict[str, Any] = {"bazelisk": "bazelisk", "cxx": "gcc", "go": "go", "seal_root": None, "ngt_root": None}
_THIRD_PARTY = ("numpy", "scipy", "torch", "datasets", "sentence_transformers", "ir_measures", "matplotlib", "pytest")
_FIRST_PARTY = ("palette", "palette2", "bench", "experiments")
_FIT = ("faiss", "sklearn")
MIN_GO = (1, 22)


@dataclass(frozen=True)
class Probe:
    key: str
    label: str
    ok: bool
    detail: str
    fix: str = ""

    def reason(self) -> str:
        return f"{self.label}: {self.detail}" + (f" -> {self.fix}" if self.fix else "")


def _run(argv: list[str], timeout: float = 30.0) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def _first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _ensure_paths() -> None:
    for path in (REPO / "src", REPO):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


@functools.lru_cache(maxsize=1)
def build_options() -> tuple[dict[str, Any], str]:
    """Return (options, source description) as ``native/build.py`` would resolve them."""
    try:
        spec = importlib.util.spec_from_file_location("_smoke_native_build", NATIVE / "build.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        opts = dict(module.load_options(NATIVE))
    except Exception as exc:  # noqa: BLE001 - any failure falls back to the documented defaults
        opts = dict(_DEFAULT_OPTIONS)
        path = NATIVE / "build-options.json"
        if path.is_file():
            try:
                opts.update(json.loads(path.read_text(encoding="utf-8")))
            except ValueError as json_exc:
                return opts, f"native/build-options.json is not valid JSON ({json_exc})"
        return opts, f"defaults (native/build.py not loadable: {type(exc).__name__}: {exc})"
    src = "native/build-options.json" if (NATIVE / "build-options.json").is_file() else "built-in defaults"
    return opts, src


# --- individual probes ------------------------------------------------------------------------------------------


def probe_python() -> Probe:
    v = sys.version_info
    ok = (3, 11) <= (v.major, v.minor) < (3, 14)
    venv = "virtualenv" if sys.prefix != sys.base_prefix else "NOT a virtualenv"
    return Probe("python", "Python interpreter", ok, f"{v.major}.{v.minor}.{v.micro} at {sys.executable} ({venv})",
                 "" if ok else f"use Python 3.11-3.13 (the repo pins it in .python-version); then {SYNC_CMD}")


def probe_module(name: str) -> Probe:
    _ensure_paths()
    kind = "first-party" if name in _FIRST_PARTY else ("fit extra" if name in _FIT else "dependency")
    fix = (f"{SYNC_CMD} (the dev group includes the fit extra), or {SYNC_CMD} --extra fit" if name in _FIT
           else f"run from the repository root after {SYNC_CMD}; use `uv run --no-sync ...`")
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - report any import failure
        return Probe(f"py:{name}", f"import {name} ({kind})", False, f"{type(exc).__name__}: {exc}", fix)
    version = getattr(module, "__version__", "")
    return Probe(f"py:{name}", f"import {name} ({kind})", True, str(version) or "ok")


def probe_duplicate_dists() -> Probe:
    """Two installed versions of one distribution (two ``*.dist-info`` in one site-packages) can leave a package as a
    mix of files from both, which fails at import time or, worse, changes results."""
    from importlib import metadata

    seen: dict[tuple[str, str], set[str]] = {}
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        where = str(getattr(dist, "_path", Path(".")).parent)
        seen.setdefault((name, where), set()).add(dist.version)
    dupes = sorted(f"{n} ({', '.join(sorted(v))})" for (n, _), v in seen.items() if n and len(v) > 1)
    return Probe("py_dupes", "single version per installed package", not dupes,
                 "no duplicates" if not dupes else f"several versions installed at once: {'; '.join(dupes)}",
                 "" if not dupes else f"recreate the environment: rm -rf .venv && {SYNC_CMD}")


@functools.lru_cache(maxsize=1)
def probe_jit_cxx() -> Probe:
    """The Palette^2 search kernel and the PIR workload exporter are compiled on first use with ``g++ -fopenmp``."""
    label = "g++ with OpenMP (JIT kernels)"
    fix = "install g++ with OpenMP (libgomp), e.g. the distribution's g++ package"
    if shutil.which("g++") is None:
        return Probe("jit_cxx", label, False, "g++ not on PATH", fix)
    src = "#include <omp.h>\nextern \"C\" int f(){int s=0;\n#pragma omp parallel for reduction(+:s)\nfor(int i=0;i<4;++i)s+=i;return s;}\n"
    with tempfile.TemporaryDirectory(prefix="smoke-jit-") as tmp:
        (Path(tmp) / "t.cc").write_text(src, encoding="utf-8")
        res = _run(["g++", "-O1", "-std=c++17", "-fopenmp", "-fPIC", "-shared", f"{tmp}/t.cc", "-o", f"{tmp}/t.so"])
    if res is None or res.returncode != 0:
        return Probe("jit_cxx", label, False, f"test compile failed: {_first_line(res.stderr) if res else 'timeout'}", fix)
    ver = _run(["g++", "-dumpfullversion"])
    return Probe("jit_cxx", label, True, f"g++ {ver.stdout.strip() if ver else '?'}, -fopenmp compiles")


def probe_cxx() -> Probe:
    opts, _ = build_options()
    cxx = str(opts.get("cxx") or "gcc")
    res = _run([cxx, "--version"])
    if res is None or res.returncode != 0:
        return Probe("cxx", "native C/C++ compiler", False, f"{cxx!r} not runnable",
                     "install gcc/g++, or set \"cxx\" in native/build-options.json")
    return Probe("cxx", "native C/C++ compiler", True, f"{cxx}: {_first_line(res.stdout)}")


def probe_tool(key: str, tool: str, label: str, fix: str) -> Probe:
    path = shutil.which(tool)
    return Probe(key, label, path is not None, path or f"{tool!r} not on PATH", "" if path else fix)


def probe_bazelisk() -> Probe:
    opts, _ = build_options()
    tool = str(opts.get("bazelisk") or "bazelisk")
    return probe_tool("bazelisk", tool, "Bazel launcher (bazelisk)",
                      "install bazelisk (it fetches the pinned Bazel), or set \"bazelisk\" in native/build-options.json")


def probe_go() -> Probe:
    opts, _ = build_options()
    go = str(opts.get("go") or "go")
    fix = f"install Go {MIN_GO[0]}.{MIN_GO[1]}+ and set \"go\" in native/build-options.json"
    res = _run([go, "version"])
    if res is None or res.returncode != 0:
        return Probe("go", "Go toolchain", False, f"{go!r} not runnable", fix)
    m = re.search(r"go(\d+)\.(\d+)", res.stdout)
    ok = bool(m) and (int(m.group(1)), int(m.group(2))) >= MIN_GO
    return Probe("go", "Go toolchain", ok, res.stdout.strip(), "" if ok else fix)


def _library(key: str, label: str, option: str, rel_paths: Iterable[str], fix: str) -> Probe:
    opts, _ = build_options()
    root = opts.get(option)
    if not root:
        return Probe(key, label, False, f"\"{option}\" not set in native/build-options.json", fix)
    missing = [rel for rel in rel_paths if not (Path(root) / rel).is_file()]
    if missing:
        return Probe(key, label, False, f"{root} lacks {', '.join(missing)}", fix)
    return Probe(key, label, True, str(root))


def probe_seal() -> Probe:
    return _library("seal", "Microsoft SEAL 4.1 (Tiptoe)", "seal_root",
                    ("lib/libseal-4.1.a", "include/SEAL-4.1/seal/util/config.h"),
                    "install SEAL 4.1.1 and set \"seal_root\" to its install prefix in native/build-options.json")


def probe_ngt() -> Probe:
    return _library("ngt", "NGT graph library (Pacmann)", "ngt_root", ("lib/libngt.so",),
                    "install NGT 1.14.3 and set \"ngt_root\" to its install prefix in native/build-options.json")


def probe_numactl() -> Probe:
    return probe_tool("numactl", "numactl", "numactl (single-threaded runs)",
                      "install numactl to run --threads 1 benchmark entries; --threads 2+ runs do not need it")


def probe_taskset() -> Probe:
    return probe_tool("taskset", "taskset", "taskset (CPU pinning)",
                      "install util-linux; bench.run pins every server and client with taskset")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def _recorded_digests() -> dict[str, str]:
    try:
        return dict(json.loads((BIN_DIR / "build.json").read_text(encoding="utf-8")).get("binaries_sha256", {}))
    except (OSError, ValueError, AttributeError):
        return {}


def probe_binary(name: str) -> Probe:
    path, fix = BIN_DIR / name, BUILD_CMD.format(BINARIES[name])
    label = f"native/bin/{name}"
    if not path.is_file():
        return Probe(f"bin:{name}", label, False, "not built", fix)
    if not os.access(path, os.X_OK):
        return Probe(f"bin:{name}", label, False, "not executable", fix)
    ldd = _run(["ldd", str(path)])
    if ldd is not None and "not found" in ldd.stdout:
        libs = sorted({line.split()[0] for line in ldd.stdout.splitlines() if "not found" in line})
        return Probe(f"bin:{name}", label, False, f"shared libraries not found: {', '.join(libs)}",
                     "the library prefixes moved since the build; fix native/build-options.json and rebuild: " + fix)
    recorded = _recorded_digests().get(name)
    if recorded and recorded != _sha256(path):
        return Probe(f"bin:{name}", label, False, "differs from the digest recorded in native/bin/build.json",
                     f"rebuild: {fix}")
    return Probe(f"bin:{name}", label, True, f"{path.stat().st_size:,} bytes" + (", matches build.json" if recorded else ""))


def tiptoe_source() -> Path:
    """Directory of the Tiptoe upstream scripts the Tiptoe fit runs (``dim-reduce/train_pca.py``)."""
    _ensure_paths()
    try:
        from experiments import artifact_accuracy

        return Path(artifact_accuracy.TIPTOE_SOURCE)
    except Exception:  # noqa: BLE001 - fall back to the in-tree layout
        return NATIVE / "vendor" / "tiptoe"


def probe_tiptoe_source() -> Probe:
    script = tiptoe_source() / "dim-reduce" / "train_pca.py"
    ok = script.is_file()
    rel = script.relative_to(REPO) if script.is_relative_to(REPO) else script
    return Probe("tiptoe_src", "Tiptoe upstream scripts (fit)", ok, str(rel) if ok else f"{rel} missing",
                 "" if ok else "run python native/build.py --protocols tiptoe")


SOURCES = {"reinspire": "vendor/reinspire", "tiptoe": "vendor/tiptoe", "pacmann": "vendor/pacmann", "amora": "vendor/amora"}


def probe_source(name: str) -> Probe:
    path = NATIVE / SOURCES[name]
    ok = path.is_dir() and any(path.iterdir())
    return Probe(f"src:{name}", f"native/{SOURCES[name]} source tree", ok, "present" if ok else "missing",
                 "" if ok else "run python native/build.py for the required protocol; see native/README.md")


def probe_build_options() -> Probe:
    opts, src = build_options()
    ok = not src.startswith(("defaults (", "native/build-options.json is not"))
    shown = {k: opts.get(k) for k in ("cxx", "bazelisk", "go", "seal_root", "ngt_root") if k in opts}
    return Probe("build_options", "native build options", ok, f"{src}: {json.dumps(shown)}",
                 "" if ok else "copy the example from native/README.md to native/build-options.json and fix it")


ARTIFACTS = REPO / "artifacts"
EXTRACT_CMD = "python3 reproduce/fetch_artifacts.py --output-dir artifacts"

@functools.lru_cache(maxsize=1)
def probe_artifacts() -> Probe:
    spec = importlib.util.spec_from_file_location("snapshot", REPO / "reproduce/paper_artifacts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        module.verify_snapshot(ARTIFACTS, module.load_lock())
    except (OSError, ValueError) as exc:
        return Probe("artifacts", "pinned analysis snapshot", False, str(exc), EXTRACT_CMD)
    return Probe("artifacts", "pinned analysis snapshot", True, "tree digest matches")

def probe_native_platform() -> Probe:
    cpuinfo = Path("/proc/cpuinfo")
    ok = (sys.platform == "linux" and platform.machine() in {"x86_64", "AMD64"}
          and cpuinfo.is_file() and "avx2" in cpuinfo.read_text())
    return Probe("native_platform", "Linux x86-64 with AVX2", ok,
                 f"{sys.platform}/{platform.machine()}",
                 "" if ok else "run native PIR and ADC benchmarks on Linux x86-64 with AVX2")


def probe_reproduce() -> Probe:
    script = REPO / "reproduce" / "check.py"
    ok = script.is_file()
    return Probe("reproduce", "paper-data generator (reproduce/)", ok, "reproduce/check.py present" if ok
                 else "reproduce/check.py missing", "" if ok else "git checkout -- reproduce/")


def affinity() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def local_hosts_config(bind_port: int = 50091) -> dict[str, Any]:
    """A ``bench/hosts.json``-schema config whose ``loopback`` profile uses this process's CPUs: the last usable CPU
    for the client, the others for servers (CPU 0 left free when there are at least 4)."""
    cpus = affinity()
    pool = cpus[1:] if len(cpus) >= 4 else cpus
    client, server = pool[-1], (pool[:-1] or pool)
    spec = ",".join(map(str, server))
    prof = {"server_host": None, "client_host": None, "bind_addr": f"127.0.0.1:{bind_port}",
            "server_cpuset": spec, "client_cpuset": str(client), "thread_cpusets": {}}
    return {"default_profile": "loopback", "client_cpuset": str(client), "thread_cpusets": {},
            "profiles": {"loopback": prof}}


def probe_loopback_cpus() -> Probe:
    """bench.run's default ``loopback`` profile pins fixed CPUs; check that this machine has them."""
    _ensure_paths()
    label = "bench/hosts.json loopback CPUs"
    try:
        from bench.hosts import load_hosts_config, parse_cpuset

        cfg = load_hosts_config()
        prof = cfg["profiles"]["loopback"]
        specs = [prof.get("server_cpuset"), prof.get("client_cpuset"), cfg.get("client_cpuset")]
        specs += list(prof.get("thread_cpusets", cfg.get("thread_cpusets", {})).values())
        wanted = sorted({c for spec in specs if spec for c in parse_cpuset(str(spec))})
    except Exception as exc:  # noqa: BLE001
        return Probe("loopback_cpus", label, False, f"cannot read bench/hosts.json: {exc}", f"{SYNC_CMD}")
    have = set(affinity())
    lacking = [c for c in wanted if c not in have]
    if lacking:
        return Probe("loopback_cpus", label, False,
                     f"profile pins CPUs up to {max(wanted)}; this process may use {len(have)} CPUs "
                     f"(lacks {len(lacking)} of them)",
                     "edit profiles.loopback server_cpuset/client_cpuset and thread_cpusets in bench/hosts.json "
                     "before running bench.run or the walkthrough (the smoke tests pick CPUs themselves)")
    return Probe("loopback_cpus", label, True, f"all {len(wanted)} pinned CPUs available ({len(have)} usable)")


# --- registry and capabilities -----------------------------------------------------------------------------------

GROUPS: dict[str, list[str]] = {
    "Python environment": ["python", "py_dupes", *(f"py:{m}" for m in (*_THIRD_PARTY, *_FIRST_PARTY, *_FIT)),
                           "jit_cxx"],
    "Native build toolchain": ["native_platform", "build_options", "cxx", "make", "bazelisk", "go", "seal", "ngt",
                               *(f"src:{name}" for name in SOURCES)],
    "Benchmark runtime": ["taskset", "numactl", "loopback_cpus", "tiptoe_src"],
    "Native binaries (native/bin)": [f"bin:{b}" for b in BINARIES],
    "Paper data": ["artifacts", "reproduce"],
}
_CORE = ["python", *(f"py:{m}" for m in (*_THIRD_PARTY, *_FIRST_PARTY))]  # py_dupes is reported, never blocking
_LIVE = ["jit_cxx", "taskset"]
_FIT_KEYS = [f"py:{m}" for m in _FIT]
CAPABILITIES: dict[str, list[str]] = {
    "palette": _CORE,
    "palette2": [*_CORE, "jit_cxx"],
    "adc": ["native_platform", "cxx", "make"],
    "pal-inspire": [*_CORE, *_LIVE, "bin:pal-inspire-server", "bin:pal-inspire-client"],
    "pal2-inspire": [*_CORE, *_LIVE, "bin:pal-inspire-server", "bin:pal2-inspire-client"],
    "tiptoe": [*_CORE, *_FIT_KEYS, "taskset", "tiptoe_src", "bin:tiptoe-harness"],
    "pacmann": [*_CORE, *_FIT_KEYS, "taskset", "bin:pacmann-harness", "bin:pacmann-accuracy"],
    "amora": [*_CORE, "taskset", "bin:amora-harness"],
    "single-thread": ["numactl"],
    "paper-data": ["artifacts", "reproduce"],
    "build:pal-inspire": ["src:reinspire", "cxx", "make", "bazelisk"],
    "build:tiptoe": ["src:tiptoe", "go", "seal"],
    "build:pacmann": ["src:pacmann", "go", "ngt"],
    "build:amora": ["src:amora", "cxx", "make"],
}
CAPABILITY_LABELS: dict[str, str] = {
    "palette": "Palette 1-hop index build / search / evaluate (plaintext)",
    "palette2": "Palette^2 two-hop build / search / evaluate (plaintext)",
    "adc": "native ADC scorer unit tests (make -C native/adc/cpp test)",
    "pal-inspire": "pal-inspire live TCP run (1 server + client), bit-exact verify",
    "pal2-inspire": "pal2-inspire live TCP run (2 servers + client), bit-exact verify",
    "tiptoe": "Tiptoe baseline: fit + live TCP run",
    "pacmann": "Pacmann baseline: fit + live TCP run",
    "amora": "Amora baseline: fit + live TCP run",
    "single-thread": "single-threaded (--threads 1) benchmark entries",
    "paper-data": "regenerate the paper's plot/table data from artifacts/",
    "build:pal-inspire": "build pal-inspire-{server,client}, pal2-inspire-client",
    "build:tiptoe": "build tiptoe-harness",
    "build:pacmann": "build pacmann-harness, pacmann-accuracy",
    "build:amora": "build amora-harness",
}


def _make_probe(key: str) -> Probe:
    simple = {
        "python": probe_python, "py_dupes": probe_duplicate_dists, "jit_cxx": probe_jit_cxx, "cxx": probe_cxx,
        "bazelisk": probe_bazelisk,
        "go": probe_go, "seal": probe_seal, "ngt": probe_ngt, "numactl": probe_numactl, "taskset": probe_taskset,
        "tiptoe_src": probe_tiptoe_source, "build_options": probe_build_options,
        "artifacts": probe_artifacts, "native_platform": probe_native_platform,
        "reproduce": probe_reproduce, "loopback_cpus": probe_loopback_cpus,
        "make": lambda: probe_tool("make", "make", "make", "install make (GNU make)"),
    }
    if key in simple:
        return simple[key]()
    if key.startswith("py:"):
        return probe_module(key[3:])
    if key.startswith("bin:"):
        return probe_binary(key[4:])
    if key.startswith("src:"):
        return probe_source(key[4:])
    raise KeyError(key)


_CACHE: dict[str, Probe] = {}


def probe(key: str) -> Probe:
    if key not in _CACHE:
        _CACHE[key] = _make_probe(key)
    return _CACHE[key]


def missing_for(capability: str) -> list[Probe]:
    """Failing probes that block ``capability`` (empty when it is available)."""
    return [p for p in map(probe, CAPABILITIES[capability]) if not p.ok]


def skip_reason(capability: str) -> str | None:
    """``None`` when ``capability`` is available, else a one-line reason naming each missing piece and its fix."""
    missing = missing_for(capability)
    if not missing:
        return None
    return f"{CAPABILITY_LABELS[capability]} unavailable: " + "; ".join(p.reason() for p in missing)
