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

"""Standalone overlay that builds `pal-inspire-server`, `pal-inspire-client` and
`pal2-inspire-client` on the ReInsPIRe benchmark harness.

The protocol path uses the first-party backend in `native/reinspire`:
`prepare_workspace` copies that tree into a cache directory, adds the overlay
`//palette_e2e` package (handwritten clients `client1.cc` / `client2.cc` over the
shared hop `pir_hop.h`, the server additions `server_overlay.h`, the
`native/adc/cpp` `padc` scorer and minimal TCP transport) and writes:
- `palette_e2e/reinspire_server.cc` (backend harness + `SERVER_SPANS`),
- `palette_e2e/harness_prefix.inc` (the harness helpers before `Run()`, included
  verbatim by both clients; `harness_prefix`).
Each anchor must occur exactly once in `crypto/pir/benchmarking/palette_workload.cc`,
so any drift in the backend harness fails loudly instead of silently changing the harness.

Stdlib only (loaded by the native build without importing palette).
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = "crypto/pir/benchmarking/palette_workload.cc"

# pal-inspire-server = backend harness with server_overlay.h included before Run() and
# each harness span [start, end) of Run() replaced (the end anchor stays).
SERVER_SPANS = [
    (  # Arguments and the read-only mmapped workload instead of the in-memory one.
        "  const std::vector<char*> args = absl::ParseCommandLine(argc, argv);\n",
        "  if (bundle > 1) {\n    const size_t phys_c",
        r"""  static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
                "little-endian uint16 layout required");
  const auto process_start = Clock::now();
  const auto server_args = palette_e2e::ParseServerArgs(argc, argv);
  Check(std::string(hwy::TargetName(HWY_STATIC_TARGET)) == "AVX2",
        "AVX2 backend required");
  const std::vector<int> cpus = ThreadCpus();
  auto wl = std::make_unique<palette_e2e::Workload>(server_args.workload_path);
  wl->AdviseSequential();
  size_t p = wl->p, q = wl->q, c = wl->c;
  std::vector<int> rows = wl->rows;
  std::vector<size_t> targets = wl->targets;
  std::vector<std::vector<uint16_t>> raw(p);
  size_t row_u16 = ResolveRowU16(server_args.workload_path, c, rows, {});
  int selector_bits = absl::GetFlag(FLAGS_selector_bits);
  Check(selector_bits == 0 || selector_bits == 40 || selector_bits == 42,
        "--selector_bits must be 0, 40 or 42");
  size_t bundle = server_args.bundle_rows;
  if (bundle == 0) bundle = pm::ChooseBundleFactor(rows, row_u16, selector_bits);
  if (bundle > 1) palette_e2e::LoadAllColors(wl, raw, cpus);
""",
    ),
    (  # Wave-streamed offline preprocessing, then free the raw tables before serving.
        "  Workers workers(tasks.size());\n",
        '  const char* cpu_env = std::getenv("PIR_ONLINE_CPU");\n',
        r"""  Workers workers(tasks.size());
  const auto offline_begin = Clock::now();
  size_t offline_threads = palette_e2e::BuildServers(
      tasks, workers, cpus, stripes, n_resp, d_row, c, rows, wl.get(), raw, params,
      BuildStripe, PackingServer);
  const double offline_ms = Ms(offline_begin);
  wl.reset();
  // The servers own copies of their preprocessed slices; the raw tables have
  // no online use, so free them before serving (malloc_trim also returns
  // tables glibc kept on its heap rather than in their own mappings).
  std::vector<std::vector<uint16_t>>().swap(raw);
  malloc_trim(0);
""",
    ),
    (  # Setup log, TCP listener and the per-request receive instead of the in-process client.
        '  std::cout << "{\\"type\\":\\"setup\\",\\"protocol\\":\\"reinspire\\"',
        "    const auto server_begin = Clock::now();\n",
        r"""  std::ofstream log_out(server_args.log_path, std::ios::out | std::ios::trunc);
  Check(bool(log_out), "Failed to open server log file");
  auto fft_ctx = Take(pm::FftContext::Create(11));  // log2(2048)
  const auto bytes = palette_e2e::ServerSizes(rows, selector_bits, d_row, n_resp);
  palette_e2e::TcpListener listener(server_args.listen_addr);
  log_out << "{\"type\":\"setup\",\"protocol\":\"pal-inspire\",\"format\":\"PALETTE\","
             "\"backend\":\"avx2\"";
  palette_e2e::Fields(
      log_out, "online_threads", threads, "plaintext_modulus", 65536, "interpolation_degree", 1,
      "offline_ms", offline_ms, "online_cpu", online_cpu, "offline_threads", offline_threads,
      "P", p, "Q", q, "C", c, "d_row", d_row, "responses", n_resp, "bundle_rows", bundle,
      "selector_bits", selector_bits, "centered_db", centered,
      "pir_profile", std::string("\"") + pm::kPaletteProfileId + "\"", "packing_digit_bits", 17, "packing_digits", 2,
      "response_mask_bits", response_mask_bits, "response_body_bits", 18,
      "server_storage_bytes", bytes.storage, "rows", rows,
      "simd_rows", palette_e2e::SimdRows(rows), "online_cpus", online_cpus,
      "block_groups", block_groups, "stripes", stripes);
  palette_e2e::PutTasks(log_out, tasks, online_cpus);
  log_out << "}" << std::endl;
  log_out << "{\"type\":\"ready\",\"protocol\":\"pal-inspire\",\"listen_addr\":\""
          << listener.bound_addr() << "\"}" << std::endl;
  palette_e2e::TcpSocket conn = listener.Accept();
  std::string upload(bytes.request, '\0');
  for (size_t trial = 0;; ++trial) {
    int64_t recv_start_ns = 0, recv_end_ns = 0;
    if (!conn.RecvExactTimed(&upload[0], upload.size(), process_start,
                             &recv_start_ns, &recv_end_ns)) {
      break;
    }
""",
    ),
    (  # Send the response and log the request instead of the client decode / verify.
        "    const auto decode_begin = Clock::now();\n",
        "  return 0;\n}\nint main(",
        r"""    Check(download.size() == bytes.response, "Unexpected response size");
    int64_t send_start_ns = 0, send_end_ns = 0;
    conn.SendAllTimed(download.data(), download.size(), process_start,
                      &send_start_ns, &send_end_ns);
    const double server_other_ms = std::max(
        0.0, server_ms - ingest_ms - db_ms - reduce_ms - packing_ms -
                 modswitch_ms - poly_eval_ms - encode_ms);
    log_out << "{\"type\":\"query\",\"protocol\":\"pal-inspire\"";
    palette_e2e::Fields(
        log_out, "repeat_index", trial, "warmup", false, "recv_start_ns", recv_start_ns,
        "recv_end_ns", recv_end_ns, "send_start_ns", send_start_ns, "send_end_ns", send_end_ns,
        "server_residence_ms", double(send_end_ns - recv_start_ns) / 1e6,
        "wire_upload_bytes", upload.size(), "wire_download_bytes", download.size(),
        "logical_upload_bytes", upload.size(), "logical_download_bytes", download.size(),
        "key_bundle_upload_bytes", bytes.key, "upload_bytes", upload.size(),
        "download_bytes", download.size(),
        "total_communication_bytes", upload.size() + download.size(), "server_ms", server_ms,
        "server_cpu_ms", server_cpu_ms, "server_ingest_ms", ingest_ms,
        "server_request_unpack_ms", ingest_ms, "server_inner_product_ms", db_ms,
        "server_stripe_reduce_ms", reduce_ms, "server_packing_ms", packing_ms,
        "server_pack_matrix_ms", matrix_ms, "server_pack_key_fft_ms", fft_ms,
        "server_pack_finalize_ms", finalize_ms, "server_modswitch_ms", modswitch_ms,
        "server_poly_eval_ms", poly_eval_ms, "server_encode_ms", encode_ms,
        "server_other_ms", server_other_ms);
    log_out << "}" << std::endl;
  }
""",
    ),
]


# Overlay sources copied into //palette_e2e (destination name -> source path).
def overlay_files(adc_cpp: Path) -> dict[str, Path]:
    """Return mapping of destination paths inside //palette_e2e to local source files.

    Invariant: includes BUILD.bazel, client headers/sources, and padc C++ library sources.
    """
    files = {
        "BUILD.bazel": HERE / "BUILD.overlay",
        "client.h": HERE / "client.h",
        "client.cc": HERE / "client.cc",
        "client1.cc": HERE / "client1.cc",
        "client2.h": HERE / "client2.h",
        "client2.cc": HERE / "client2.cc",
        "net.h": HERE / "net.h",
        "pal_common.h": HERE / "pal_common.h",
        "pir_hop.h": HERE / "pir_hop.h",
        "server_overlay.h": HERE / "server_overlay.h",
        "workload.h": HERE / "workload.h",
        "padc/include/padc/padc.hpp": adc_cpp / "include/padc/padc.hpp",
    }
    for name in ("padc.cpp", "kernels_avx2.cpp", "kernels.hpp"):
        files[f"padc/src/{name}"] = adc_cpp / "src" / name
    return files


# Both clients include the backend harness text before Run() verbatim (PIR
# helpers) and repeat these Run() lines (PIR parameters and seeds; pir_hop.h
# PirSetup / Hop), so both must still be in the harness for their requests to match
# pal-inspire-server's.
HARNESS_RUN = "int Run(int argc, char** argv) {\n"
CLIENT_PINNED_LINES = (
    (
        "  const auto rlwe_params = Take(pm::RlweParams<uint64_t>::Create(\n"
        "      2048, 1ULL << 52, 1ULL << response_mask_bits, 1ULL << 18, 40));\n"
        "  const pm::GadgetParams pack_gadget{17, 2}, eval_gadget{19, 3};\n"
        "  const auto params = Take(pm::PirParams<uint64_t>::Create(\n"
        "      rlwe_params, 65536, pack_gadget, eval_gadget, 2048, 1, 1));\n"
        "  const std::string packing_seed(32, 'K');\n"
    ),
    "      slot_seeds[sl.slot] = GroupSelectorSeed(grp.group_index);\n",
)


def _require_once(text: str, anchor: str, label: str) -> None:
    """Raise RuntimeError unless `anchor` occurs exactly once in the backend harness text."""
    count = text.count(anchor)
    if count != 1:
        raise RuntimeError(
            f"{label} overlay: backend {HARNESS} changed; anchor occurs {count} times (want 1):\n{anchor}"
        )


def harness_prefix(text: str) -> str:
    """Return the backend harness text before Run() for the clients.

    Invariant: raises RuntimeError unless Run() and every CLIENT_PINNED_LINES block occur exactly once.
    """
    for anchor in (HARNESS_RUN, *CLIENT_PINNED_LINES):
        _require_once(text, anchor, "clients")
    return text[: text.index(HARNESS_RUN)]


def apply_server_edits(text: str) -> str:
    """Include server_overlay.h before Run() and replace every SERVER_SPANS span of the backend harness text.

    Invariant: every anchor occurs exactly once, each span's start precedes its end, or raises RuntimeError.
    """
    _require_once(text, HARNESS_RUN, "pal-inspire-server")
    text = text.replace(
        HARNESS_RUN, '#include "palette_e2e/server_overlay.h"\n' + HARNESS_RUN
    )
    for start, end, replacement in SERVER_SPANS:
        for anchor in (start, end):
            _require_once(text, anchor, "pal-inspire-server")
        i, j = text.index(start), text.index(end)
        if not i < j:
            raise RuntimeError(
                f"pal-inspire-server overlay: backend {HARNESS} span ends before it starts:\n{start}"
            )
        text = text[:i] + replacement + text[j:]
    return text


def _write_if_changed(path: Path, data: bytes) -> None:
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def prepare_workspace(source: Path, workspace: Path, adc_cpp: Path) -> Path:
    """Copy the ReInsPIRe source tree to `workspace` and add the //palette_e2e overlay.

    Invariant: unchanged files keep their bytes so Bazel caches by content; returns the package path.
    """
    source, workspace = Path(source), Path(workspace)
    harness = (source / HARNESS).read_text()
    generated_server = apply_server_edits(harness)
    for item in sorted(source.rglob("*")):
        rel = item.relative_to(source)
        if rel.parts[0].startswith("bazel-") or item.is_symlink() or not item.is_file():
            continue
        _write_if_changed(workspace / rel, item.read_bytes())
    package = workspace / "palette_e2e"
    expected = set()
    for name, source in overlay_files(Path(adc_cpp)).items():
        _write_if_changed(package / name, Path(source).read_bytes())
        expected.add(name)
    for name, content in (
        ("reinspire_server.cc", generated_server),
        ("harness_prefix.inc", harness_prefix(harness)),
    ):
        _write_if_changed(package / name, content.encode())
        expected.add(name)
    for stale in [p for p in package.rglob("*") if p.is_file()]:
        if str(stale.relative_to(package)) not in expected:
            stale.unlink()
    return package


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--adc-cpp", type=Path, default=HERE.parents[1] / "adc/cpp")
    args = parser.parse_args()
    print(prepare_workspace(args.source, args.workspace, args.adc_cpp))
