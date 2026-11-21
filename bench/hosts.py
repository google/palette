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

"""Host execution primitive, taskset CPU placement, idle check, and TCP RTT/bandwidth probe."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

HOSTS_JSON_PATH = Path(__file__).resolve().with_name("hosts.json")
# Environment variable naming an alternative hosts file (same schema) that replaces bench/hosts.json.
HOSTS_JSON_ENV = "BENCH_HOSTS_JSON"
LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1"})
# Server setup (offline preprocessing, Tiptoe hints, loading a multi-GB DB) can take long at scale; an early exit is
# still detected immediately, so a generous ready deadline costs nothing.
DEFAULT_READY_TIMEOUT_S = 3600.0
# Query execution across large tile counts or single-threaded regimes can take longer than 10 minutes at scale;
# early exit or failure is detected immediately, so a generous client deadline costs nothing.
DEFAULT_CLIENT_TIMEOUT_S = 3600.0


def load_hosts_config(path: Path | None = None) -> dict[str, Any]:
    """Load and validate hosts.json; invariant: returns a dict with 'default_profile', 'profiles', and 'thread_cpusets'.

    Without path, reads ``$BENCH_HOSTS_JSON`` when set, else ``bench/hosts.json``.
    """
    cfg_path = Path(os.environ.get(HOSTS_JSON_ENV) or HOSTS_JSON_PATH) if path is None else Path(path)
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "profiles" not in data or "default_profile" not in data:
        raise ValueError(f"invalid hosts configuration in {cfg_path}")
    return data


def parse_cpuset(cpuset: str) -> tuple[int, ...]:
    """Expand a taskset CPU list string into sorted unique CPU indices; invariant: all indices are >= 0."""
    text = cpuset.strip()
    if not text:
        raise ValueError("cpuset must not be empty")
    cpus: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"empty token in cpuset {cpuset!r}")
        if "-" in token:
            lo_str, hi_str = token.split("-", 1)
            lo, hi = int(lo_str), int(hi_str)
            if lo < 0 or hi < lo:
                raise ValueError(f"invalid CPU range {token!r} in {cpuset!r}")
            cpus.update(range(lo, hi + 1))
        else:
            cpu = int(token)
            if cpu < 0:
                raise ValueError(f"negative CPU index {cpu} in {cpuset!r}")
            cpus.add(cpu)
    return tuple(sorted(cpus))


def format_cpuset(cpus: Sequence[int] | str) -> str:
    """Normalize a CPU sequence or string into a compact taskset -c specification; invariant: parse_cpuset round-trips."""
    indices = parse_cpuset(cpus) if isinstance(cpus, str) else parse_cpuset(",".join(str(int(c)) for c in cpus))
    ranges: list[str] = []
    start = prev = indices[0]
    for cpu in indices[1:]:
        if cpu == prev + 1:
            prev = cpu
        else:
            ranges.append(f"{start}-{prev}" if prev > start else f"{start}")
            start = prev = cpu
    ranges.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(ranges)


def resolve_cpuset(
    threads: int = 1,
    *,
    role: str = "server",
    profile: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Resolve the taskset CPU list for a role and thread count from hosts.json; invariant: returns a valid cpuset.

    A profile's own ``thread_cpusets`` replace the top-level map.
    """
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    cfg = load_hosts_config() if config is None else dict(config)
    prof = cfg["profiles"][cfg["default_profile"] if profile is None else profile]
    thread_map = prof.get("thread_cpusets", cfg.get("thread_cpusets", {}))
    if role == "server" and str(threads) in thread_map:
        return format_cpuset(str(thread_map[str(threads)]))
    base_spec = prof.get(f"{role}_cpuset") or cfg.get(f"{role}_cpuset")
    if base_spec:
        base_cpus = parse_cpuset(str(base_spec))
        if len(base_cpus) >= threads:
            return format_cpuset(base_cpus[:threads])
    if str(threads) in thread_map:
        return format_cpuset(str(thread_map[str(threads)]))
    return format_cpuset(tuple(range(threads)))


NODE_SYSFS = Path("/sys/devices/system/node")


def cpu_node(cpu: int, *, node_root: Path = NODE_SYSFS) -> int:
    """Return the NUMA node whose sysfs ``node*/cpulist`` lists cpu (memory-only nodes list none); raises ValueError if
    no node does."""
    for d in node_root.glob("node[0-9]*"):
        cpulist = (d / "cpulist").read_text().strip()
        if cpulist and cpu in parse_cpuset(cpulist):
            return int(d.name[4:])
    raise ValueError(f"CPU {cpu} is on no NUMA node under {node_root}")


def server_numactl(*, threads: int, online: int, require_binary: bool = True, node_root: Path = NODE_SYSFS) -> list[str]:
    """Return the server's ``numactl`` prefix: ``--preferred=<online CPU's node>`` for every single-threaded server, so
    its memory lands next to the CPU that serves queries whichever threads preprocessed it; [] (kernel first touch)
    for multi-threaded servers, whose workers build their own tables.

    Invariant: multi-threaded servers trigger no numactl/PATH or sysfs lookup; require_binary=False (dry runs) skips
    the numactl/PATH check.
    """
    if threads != 1:
        return []
    if require_binary and shutil.which("numactl") is None:
        raise RuntimeError("single-threaded servers run under numactl --preferred; install numactl")
    return ["numactl", f"--preferred={cpu_node(online, node_root=node_root)}"]


def is_local_host(host: str | None) -> bool:
    """Return True when host refers to the local machine; invariant: None and loopback addresses are local."""
    return host is None or host.strip() in LOCAL_HOSTS


def build_command(
    argv: Sequence[str],
    *,
    host: str | None = None,
    cpuset: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    use_taskset: bool | None = None,
    numa: Sequence[str] = (),
) -> list[str]:
    """Build the command list with optional taskset pinning, a ``numactl`` memory prefix and SSH wrapping.

    Invariant: preserves argv order; numa goes inside taskset (``taskset -c CPUS numactl ... argv``).
    """
    if not argv:
        raise ValueError("argv must not be empty")
    cmd = [*map(str, numa), *map(str, argv)]
    if cpuset is not None:
        normalized = format_cpuset(cpuset)
        taskset_ok = (shutil.which("taskset") is not None or not is_local_host(host)) if use_taskset is None else use_taskset
        if taskset_ok:
            cmd = ["taskset", "-c", normalized, *cmd]
    if is_local_host(host):
        return cmd
    # The remote shell execs the command, so a backgrounded `{ ...; } &` group's $! is the command's own pid.
    remote_parts: list[str] = []
    if cwd is not None:
        remote_parts.append(f"cd {shlex.quote(str(cwd))} &&")
    remote_parts.append("exec")
    if env:
        remote_parts.append("env " + " ".join(f"{k}={shlex.quote(str(v))}" for k, v in sorted(env.items())))
    remote_parts.append(shlex.join(cmd))
    return ["ssh", "-o", "BatchMode=yes", str(host).strip(), " ".join(remote_parts)]


_EXCLUSIVE_PIR_ENV = ("PIR_THREAD_CPUS", "PIR_ONLINE_CPU")


def _local_env(env: Mapping[str, str] | None) -> dict[str, str] | None:
    """Merge env into os.environ for local execution; invariant: drops mutually-exclusive ambient PIR_* vars when overridden."""
    if env is None:
        return None
    merged = dict(os.environ)
    if any(k in env for k in _EXCLUSIVE_PIR_ENV):
        for k in _EXCLUSIVE_PIR_ENV:
            merged.pop(k, None)
    merged.update({k: str(v) for k, v in env.items()})
    return merged


def _popen_kwargs(host: str | None, cwd: Path | None, env: Mapping[str, str] | None) -> dict[str, Any]:
    """Local cwd/env for a build_command() argv; invariant: remote commands carry both inside the ssh string."""
    local = is_local_host(host)
    return {"cwd": cwd if local else None, "env": _local_env(env) if local else None}


def run(
    argv: Sequence[str],
    *,
    host: str | None = None,
    cpuset: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute argv locally or over SSH with optional taskset CPU pinning; invariant: single execution primitive."""
    final_argv = build_command(argv, host=host, cpuset=cpuset, cwd=cwd, env=env)
    return subprocess.run(
        final_argv, text=True, capture_output=True, timeout=timeout, check=check, **_popen_kwargs(host, cwd, env)
    )


def stage_remote(
    host: str, remote_root: str, run_dir: Path, binaries: Sequence[str | Path]
) -> tuple[PurePosixPath, PurePosixPath]:
    """Copy run_dir's input files to ``<remote_root>/<run_dir name>/`` and binaries to ``<remote_root>/bin/`` on host.

    Invariant: logs (``*.jsonl``, ``*.log``) are not staged; returns ``(remote_run_dir, remote_bin_dir)``.
    """
    root = PurePosixPath(remote_root)
    remote_dir, remote_bin = root / Path(run_dir).name, root / "bin"
    run(["mkdir", "-p", str(remote_dir), str(remote_bin)], host=host, timeout=60.0)
    inputs = sorted(str(p) for p in Path(run_dir).iterdir() if p.is_file() and p.suffix not in (".jsonl", ".log"))
    for files, dest in ((inputs, remote_dir), ([str(b) for b in binaries], remote_bin)):
        if files:
            subprocess.run(
                ["rsync", "-a", "-e", "ssh -o BatchMode=yes", *files, f"{host.strip()}:{dest}/"],
                check=True,
                capture_output=True,
                text=True,
            )
    return remote_dir, remote_bin


def host_snapshot(host: str | None = None) -> dict[str, Any]:
    """Collect CPU, kernel, and memory provenance from host via run(); invariant: returns a JSON-serializable dict."""
    script = "uname -srm; hostname; nproc; grep -m1 'model name' /proc/cpuinfo || true; grep -m1 'MemTotal' /proc/meminfo || true"
    proc = run(["sh", "-lc", script], host=host, check=False, timeout=15.0)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return {
        "host": host or "localhost",
        "hostname": lines[1] if len(lines) > 1 else (host or socket.gethostname()),
        "uname": lines[0] if len(lines) > 0 else "unknown",
        "logical_cpus": int(lines[2]) if len(lines) > 2 and lines[2].isdigit() else (os.cpu_count() or 1),
        "cpu_model": next((l.split(":", 1)[1].strip() for l in lines if l.startswith("model name")), "unknown"),
        "mem_total": next((l.split(":", 1)[1].strip() for l in lines if l.startswith("MemTotal")), "unknown"),
    }


def _parse_proc_stat(line: str) -> tuple[int, int]:
    parts = [int(x) for x in line.split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    return sum(parts) - idle, sum(parts)


def check_host_idle(
    host: str | None = None,
    *,
    sample_seconds: float = 0.2,
    max_busy_fraction: float = 0.15,
    enforce: bool = True,
) -> dict[str, Any]:
    """Measure CPU busy fraction over sample_seconds; invariant: raises RuntimeError when enforce and busy > max_busy_fraction."""
    cmd = f"head -n 1 /proc/stat; sleep {max(0.05, float(sample_seconds)):.3f}; head -n 1 /proc/stat; cat /proc/loadavg"
    proc = run(["sh", "-lc", cmd], host=host, timeout=max(5.0, sample_seconds + 5.0))
    lines = [l.strip() for l in proc.stdout.splitlines() if l.strip()]
    if len(lines) < 3:
        raise RuntimeError(f"unexpected /proc/stat output from {host or 'localhost'}: {proc.stdout!r}")
    busy0, total0 = _parse_proc_stat(lines[0])
    busy1, total1 = _parse_proc_stat(lines[1])
    busy_fraction = max(0.0, min(1.0, (busy1 - busy0) / max(1, total1 - total0)))
    status = {
        "host": host or "localhost",
        "busy_fraction": busy_fraction,
        "loadavg_1m": float(lines[2].split()[0]),
        "max_busy_fraction": float(max_busy_fraction),
        "idle": busy_fraction <= max_busy_fraction,
    }
    if enforce and not status["idle"]:
        raise RuntimeError(f"host {status['host']} busy_fraction={busy_fraction:.3f} exceeds limit {max_busy_fraction:.3f}")
    return status


def probe_network(
    bind_host: str = "127.0.0.1",
    *,
    port: int = 0,
    count: int = 5,
    payload_bytes: int = 65536,
) -> dict[str, float]:
    """Measure loopback or TCP socket RTT (ms) and throughput (Mbps); invariant: rtt_ms >= 0 and bw_mbps > 0."""
    if count < 1 or payload_bytes < 1:
        raise ValueError("count and payload_bytes must be >= 1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((bind_host, port))
        srv.listen(1)
        actual_host, actual_port = srv.getsockname()

        def _server_worker() -> None:
            conn, _ = srv.accept()
            with conn:
                for _ in range(count):
                    ping = conn.recv(1)
                    if not ping:
                        return
                    conn.sendall(ping)
                rem = payload_bytes
                while rem > 0:
                    chunk = conn.recv(min(65536, rem))
                    if not chunk:
                        break
                    rem -= len(chunk)
                conn.sendall(b"K")

        thread = threading.Thread(target=_server_worker, daemon=True)
        thread.start()
        rtts_ms: list[float] = []
        with socket.create_connection((actual_host, actual_port), timeout=5.0) as cli:
            cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for _ in range(count):
                t0 = time.perf_counter()
                cli.sendall(b"P")
                cli.recv(1)
                rtts_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            cli.sendall(b"x" * payload_bytes)
            cli.recv(1)
            elapsed_s = max(1e-9, time.perf_counter() - t0)
        thread.join(timeout=5.0)
    rtts_sorted = sorted(rtts_ms)
    return {"rtt_ms": float(rtts_sorted[len(rtts_sorted) // 2]), "bw_mbps": float((payload_bytes * 8.0) / (elapsed_s * 1e6))}


def out_log_path(jsonl_log: Path) -> Path:
    """Return the sibling ``<stem>.out.log`` capturing a process's stdout/stderr; invariant: never equals jsonl_log."""
    jsonl_log = Path(jsonl_log)
    return jsonl_log.with_name(f"{jsonl_log.stem}.out.log")


def _tail(path: Path, limit: int = 4000) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")[-limit:]
    except FileNotFoundError:
        return ""


def _stop(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass


def _remote_script(shell_cmd: str, remote_log: str, *, mirror: bool) -> str:
    """Wrap an ``exec``-style remote shell command so it runs in the background with its pid in ``<remote_log>.pid``.

    Invariant: the command's stdout/stderr go to the ssh stderr, the pid file exists only while it runs, and the
    script exits with the command's code. With mirror, the remote JSONL log is mirrored live on the ssh stdout.
    """
    log, pid = shlex.quote(remote_log), shlex.quote(f"{remote_log}.pid")
    clear, tail = (f"rm -f {log}; ", f"tail -n +1 -F --pid=$pid {log} 2>/dev/null & ") if mirror else ("", "")
    return f"{clear}{{ {shell_cmd}; }} 1>&2 & pid=$!; echo $pid > {pid}; {tail}wait $pid; rc=$?; rm -f {pid}; exit $rc"


def _kill_remote(host: str, remote_log: str) -> None:
    pid = shlex.quote(f"{remote_log}.pid")
    run(["sh", "-c", f"test -f {pid} && kill $(cat {pid}) 2>/dev/null; rm -f {pid}"], host=host, check=False, timeout=30.0)


def _wait_ready(proc: subprocess.Popen[str], log: Path, out: Path, ready_text: str, timeout_s: float) -> None:
    """Poll log until it contains ready_text; raise RuntimeError (with out's tail) if proc exits or timeout_s passes."""
    deadline = time.monotonic() + timeout_s
    while not (log.is_file() and ready_text in log.read_text(encoding="utf-8", errors="replace")):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before ready; {out}:\n{_tail(out)}")
        if time.monotonic() >= deadline:
            raise RuntimeError(f"server not ready within {timeout_s}s; {out}:\n{_tail(out)}")
        time.sleep(0.05)


def _run_tcp_group(
    servers: Sequence[tuple[Sequence[str], Path, Mapping[str, str] | None, str | None]],
    client_argv: Sequence[str],
    *,
    client_log: Path,
    server_host: str | None = None,
    client_host: str | None = None,
    client_remote_log: str | None = None,
    server_cpuset: str | None = None,
    client_cpuset: str | None = None,
    client_env: Mapping[str, str] | None = None,
    server_numa: Sequence[str] = (),
    ready_text: str = "listening",
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    client_timeout_s: float = DEFAULT_CLIENT_TIMEOUT_S,
    done_timeout_s: float = 60.0,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Start each ``(argv, jsonl_log, env, remote_log)`` server on server_host in order, waiting for ready_text in its
    log before starting the next, run the client, then wait for every server to exit.

    Invariant: servers set up one at a time (no overlapping offline setup) and share server_cpuset / server_numa;
    process stdout/stderr go to ``out_log_path(log)``, never to the JSONL logs the binaries write themselves; raises
    RuntimeError unless every server became ready and every process exited 0. All servers are stopped before return.

    A remote side's argv must write its JSONL log to its remote log on that host. A remote server's log is mirrored
    into its local log for the ready wait, every remote log is copied back after a successful run, and a remote
    server left running (or a remote client past client_timeout_s) is killed via its pid file.
    """
    srv_local, cli_local = is_local_host(server_host), is_local_host(client_host)
    for local, remote_log, side in (*((srv_local, s[3], "server") for s in servers), (cli_local, client_remote_log, "client")):
        if not local and remote_log is None:
            raise ValueError(f"{side}_remote_log is required for a remote {side} host")
    logs, client_log = [Path(s[1]) for s in servers], Path(client_log)
    outs, client_out = [out_log_path(log) for log in logs], out_log_path(client_log)
    for log in (*logs, client_log):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.unlink(missing_ok=True)  # A stale ready record must not satisfy the ready wait.
    cmds = [build_command(s[0], host=server_host, cpuset=server_cpuset, cwd=cwd, env=s[2], numa=server_numa) for s in servers]
    if not srv_local:
        cmds = [[*cmd[:-1], _remote_script(cmd[-1], str(s[3]), mirror=True)] for cmd, s in zip(cmds, servers)]
    cli_cmd = build_command(client_argv, host=client_host, cpuset=client_cpuset, cwd=cwd, env=client_env)
    if not cli_local:
        cli_cmd = [*cli_cmd[:-1], _remote_script(cli_cmd[-1], str(client_remote_log), mirror=False)]
    procs: list[subprocess.Popen[str]] = []
    codes: list[int | None] = [None] * len(servers)
    with contextlib.ExitStack() as stack:
        cli_out = stack.enter_context(client_out.open("w", encoding="utf-8"))
        try:
            for (_, log, env, _), cmd, out in zip(servers, cmds, outs):
                srv_out = stack.enter_context(out.open("w", encoding="utf-8"))
                # A remote server's ssh stdout is the live mirror of its JSONL log; the child keeps its own copy of the fd.
                with contextlib.nullcontext(srv_out) if srv_local else Path(log).open("w", encoding="utf-8") as stdout:
                    procs.append(subprocess.Popen(
                        cmd, stdout=stdout, stderr=subprocess.STDOUT if srv_local else srv_out, text=True,
                        **_popen_kwargs(server_host, cwd, env),
                    ))  # fmt: skip
                _wait_ready(procs[-1], Path(log), out, ready_text, ready_timeout_s)
            try:
                cli_rc = subprocess.run(
                    cli_cmd, stdout=cli_out, stderr=subprocess.STDOUT, text=True, timeout=client_timeout_s, check=False,
                    **_popen_kwargs(client_host, cwd, client_env),
                ).returncode  # fmt: skip
            except subprocess.TimeoutExpired:
                if not cli_local:
                    _kill_remote(str(client_host), str(client_remote_log))
                raise RuntimeError(f"client timed out after {client_timeout_s}s; {client_out}:\n{_tail(client_out)}") from None
            if cli_rc != 0:
                tails = "".join(f"\n{out}:\n{_tail(out)}" for out in outs)
                raise RuntimeError(f"client exited with code {cli_rc}; {client_out}:\n{_tail(client_out)}{tails}")
            for i, (proc, out) in enumerate(zip(procs, outs)):
                try:
                    codes[i] = proc.wait(timeout=done_timeout_s)
                except subprocess.TimeoutExpired:
                    raise RuntimeError(
                        f"server still running {done_timeout_s}s after the client exited; {out}:\n{_tail(out)}"
                    ) from None
                if codes[i] != 0:
                    raise RuntimeError(f"server exited with code {codes[i]}; {out}:\n{_tail(out)}")
        finally:
            for proc, code, s in zip(procs, codes, servers):
                if not srv_local and code is None:
                    _kill_remote(str(server_host), str(s[3]))
                _stop(proc)
    remote = [(server_host, s[3], log) for s, log in zip(servers, logs) if not srv_local]
    for host, remote_log, log in remote + ([] if cli_local else [(client_host, client_remote_log, client_log)]):
        log.write_text(run(["cat", str(remote_log)], host=host, timeout=120.0).stdout, encoding="utf-8")
    return {
        "server_cmds": cmds, "client_cmd": cli_cmd, "server_logs": [str(log) for log in logs],
        "client_log": str(client_log), "server_outs": [str(out) for out in outs], "client_out": str(client_out),
        "server_returncodes": codes, "client_returncode": cli_rc,
    }  # fmt: skip


def run_tcp_pair(
    server_argv: Sequence[str],
    client_argv: Sequence[str],
    *,
    server_log: Path,
    server_env: Mapping[str, str] | None = None,
    server_remote_log: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Launch a TCP server, wait for ready_text in server_log, run the client, and wait for the server to exit.

    One-server ``_run_tcp_group`` (same keyword options: client_log, hosts, client_remote_log, cpusets, client_env,
    server_numa, timeouts, cwd); also returns ``server_cmd`` / ``server_log`` / ``server_out`` / ``server_returncode``.
    """
    res = _run_tcp_group([(server_argv, server_log, server_env, server_remote_log)], client_argv, **kwargs)
    return res | {key[:-1]: res[key][0] for key in ("server_cmds", "server_logs", "server_outs", "server_returncodes")}


def run_tcp_servers(
    servers: Sequence[tuple[Sequence[str], Path, Mapping[str, str]]], client_argv: Sequence[str], **kwargs: Any
) -> dict[str, Any]:
    """Local multi-server ``_run_tcp_group``: start each ``(argv, jsonl_log, env)`` server in order (each waited
    ready), run the client, then wait for every server to exit."""
    return _run_tcp_group([(argv, log, env, None) for argv, log, env in servers], client_argv, **kwargs)
