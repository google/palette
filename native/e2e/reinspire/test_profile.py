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

"""Current-profile generation and portable native geometry tests (no AVX2 required).

Run directly with Python's stdlib unittest. REINSPIRE_TEST_SOURCE can point to
an already fetched pinned tree; no source is downloaded by these tests.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location(
    "reinspire_profile_overlay", HERE / "overlay.py"
)
assert spec and spec.loader
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


class ProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidates = [ROOT / "native/reinspire", ROOT / "native/vendor/reinspire"]
        if os.environ.get("REINSPIRE_TEST_SOURCE"):
            candidates.insert(0, Path(os.environ["REINSPIRE_TEST_SOURCE"]))
        cls.source = next(
            (p for p in candidates if (p / overlay.HARNESS).is_file()), None
        )
        if cls.source is None:
            raise unittest.SkipTest(
                "set REINSPIRE_TEST_SOURCE to the pinned source tree"
            )
        cls.temp = tempfile.TemporaryDirectory(prefix="reinspire-profile-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.workspace = Path(cls.temp.name) / "build"
        cls.original_harness = (cls.source / overlay.HARNESS).read_bytes()
        cls.original_params = (cls.source / "crypto/pir/pir_params.h").read_bytes()
        overlay.prepare_workspace(cls.source, cls.workspace, ROOT / "native/adc/cpp")

    def test_generated_profile_and_vendor_immutability(self):
        self.assertEqual(
            (self.source / overlay.HARNESS).read_bytes(), self.original_harness
        )
        self.assertEqual(
            (self.source / "crypto/pir/pir_params.h").read_bytes(), self.original_params
        )
        server = (self.workspace / "palette_e2e/reinspire_server.cc").read_text()
        self.assertIn("pack_gadget{17, 2}", server)
        self.assertIn("const bool centered = true;", server)
        self.assertIn("1ULL << response_mask_bits", server)
        self.assertLess(
            server.index(
                "rows[slot] = static_cast<int>((rows[slot] + bundle - 1) / bundle)"
            ),
            server.index("AutoResponseMaskBits(max_rows)"),
        )
        self.assertIn('"response_mask_bits", response_mask_bits', server)
        self.assertIn('"packing_digit_bits", 17', server)
        self.assertIn("server->GetPrepackedAModSwitched(0)", server)
        # Repeating generation is stable, including the patched workspace files.
        paths = [
            self.workspace / overlay.HARNESS,
            self.workspace / "crypto/pir/pir_params.h",
            self.workspace / "palette_e2e/reinspire_server.cc",
        ]
        before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
        overlay.prepare_workspace(self.source, self.workspace, ROOT / "native/adc/cpp")
        self.assertEqual(
            before, [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
        )

    def test_source_drift_rejected(self):
        with self.assertRaises(RuntimeError):
            overlay.harness_prefix(
                self.original_harness.decode().replace(
                    "pack_gadget{17, 2}", "pack_gadget{18, 2}"
                )
            )

    def test_client_uses_each_hops_own_precision(self):
        hop = (HERE / "pir_hop.h").read_text()
        client = (HERE / "client2.cc").read_text()
        self.assertIn("UnpackCoeffs(download, off, 2048, response_mask_bits)", hop)
        self.assertIn("pir.rlwe.LogModulus1AfterSwitch() == response_mask_bits", hop)
        self.assertIn("PirSetup(hops[0].response_mask_bits)", client)
        self.assertIn("PirSetup(hops[1].response_mask_bits)", client)
        self.assertIn("hops[0].RoundTrip(pir[0],", client)
        self.assertIn("hops[1].RoundTrip(pir[1],", client)

    def test_compiled_geometry_bundling_and_two_hop_parameters(self):
        compiler = shutil.which("c++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("a C++17 compiler is required")
        params = (self.workspace / "crypto/pir/pir_params.h").read_text()
        start = params.index("inline constexpr char kPaletteProfileId")
        end = (
            params.index("\n}", params.index("inline size_t ChooseBundleFactor", start))
            + 2
        )
        helpers = params[start:end]
        hop = (HERE / "pir_hop.h").read_text()
        setup = hop[
            hop.index("struct PirSetup {") : hop.index("// Binds the client thread")
        ]
        constructor = hop[
            hop.index("  Hop(const std::string&") : hop.index(
                "  // JSON members (leading"
            )
        ]
        fields = hop[
            hop.index("  std::string SetupFields()") : hop.index("  // JSON members `")
        ]
        server = (HERE / "server_overlay.h").read_text()
        server_sizes = server[
            server.index("struct ServerBytes {") : server.index(
                "inline std::vector<int> SimdRows"
            )
        ]
        fixture = (self.workspace / "crypto/pir/pir_tall_table_test.cc").read_text()
        begin = fixture.index(
            "TEST(TallTablePlanTest, ChooseBundleFactorMinimizesExactWireBytes)"
        )
        finish = fixture.index("\n}\n", begin) + 2
        planning = fixture[begin:finish].replace(
            "TEST(TallTablePlanTest, ChooseBundleFactorMinimizesExactWireBytes)",
            "void CheckPlanningFixtures()",
        )
        begin = fixture.index(
            "  struct Config {",
            fixture.index(
                "TEST_F(TallTableTest, BundledContinuousCrossColorDecryptsAcrossModesAndStripes)"
            ),
        )
        finish = fixture.index("  for (size_t cfg_idx", begin)
        choices = (
            "void CheckBundleFixtures() {\n"
            + fixture[begin:finish]
            + """
  for (const auto& cfg : configs) {
    const size_t resolved = cfg.bundle_flag ? cfg.bundle_flag :
        ChooseBundleFactor(cfg.rows, cfg.orig_row_u16);
    assert(resolved == cfg.expected_bundle);
  }
}
"""
        )
        program = (
            r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
using std::size_t;
void Check(bool ok, const char*) { assert(ok); }
template<class T> T Take(T value) { return value; }
namespace pm {
"""
            + helpers
            + r"""
struct GadgetParams { int log_digit, num_digits; };
template<class T> struct RlweParams {
  T q1;
  static RlweParams Create(int n,T q,T a,T b,int variance) {
    assert(n==2048 && q==(1ULL<<52) && b==(1ULL<<18) && variance==40);
    return {a};
  }
  int LogModulus1AfterSwitch() const { return q1==(1ULL<<25) ? 25 : 26; }
};
template<class T> struct PirParams {
  T q1; GadgetParams gadget;
  static PirParams Create(RlweParams<T> r,int p,GadgetParams g,GadgetParams,int,int,int) {
    assert(p==65536); return {r.q1,g};
  }
};
struct Slice { size_t slot; };
struct SelectorGroupPlan { size_t group_index; std::vector<Slice> slices; };
std::vector<SelectorGroupPlan> BuildSelectorGroupPlans(const std::vector<int>& rows,int) {
  std::vector<SelectorGroupPlan> plans;
  for(size_t i=0;i<rows.size();++i) plans.push_back({i,{{i}}});
  return plans;
}
}
std::string GroupSelectorSeed(size_t) { return "seed"; }
struct Workload {
  explicit Workload(const std::string& path): rows{std::stoi(path)} {}
  size_t c=1,p=1;
  std::vector<int> rows;
};
void PutList(std::string* s,const char* name,const int* p,size_t n) {
  *s+=",\""+std::string(name)+"\":[";
  for(size_t i=0;i<n;++i) *s+=(i?",":"")+std::to_string(p[i]);
  *s+="]";
}
"""
            + setup
            + r"""
struct Hop {
  static constexpr size_t kKeyBytes=53248;
"""
            + constructor
            + fields
            + r"""
  Workload w;
  size_t orig_row_u16=0,row_u16=0,bundle=0,c=0,d_row=0,n_resp=0;
  int selector_bits=0,response_mask_bits=0;
  bool centered=false;
  size_t request_bytes=0,response_bytes=0;
  std::vector<int> rows;
  std::vector<pm::SelectorGroupPlan> groups;
  std::vector<std::string> slot_seeds;
  std::string upload,download;
  std::vector<std::vector<uint64_t>> recovered;
  std::vector<const uint64_t*> logical;
};
"""
            + server_sizes
            + r"""
size_t Reference(const std::vector<int>& rows,size_t words,size_t bundle) {
  size_t height=0,up=53248;
  for(int r:rows) height=std::max(height,(r+bundle-1)/bundle);
  const size_t bits=height<=4096?40:42;
  for(int r:rows) up+=(((r+bundle-1)/bundle)*bits+7)/8;
  return up+((rows.size()*bundle*words+2047)/2048)*(height<=32768?11008:11264);
}
int main() {
  for(int r:{1,2048,4096,4097,8192,32768,32769,65536}) {
    for(size_t bundle:{1,2,3}) {
      Hop h(std::to_string(r),4096,bundle);
      size_t height=(r+bundle-1)/bundle;
      assert(h.selector_bits==(height<=4096?40:42));
      assert(h.response_mask_bits==(height<=32768?25:26));
      assert(h.centered);
      auto server=ServerSizes(h.rows,h.selector_bits,h.d_row,h.n_resp);
      assert(server.request==h.request_bytes && server.response==h.response_bytes);
      assert(h.request_bytes+h.response_bytes==Reference({r},2048,bundle));
      assert(pm::BundledWireBytes({r},2048,bundle,0)==Reference({r},2048,bundle));
    }
  }
  for(const auto& rows:std::vector<std::vector<int>>{{8192,4097},{65536,32769},{4096,1}}) {
    size_t best=1;
    for(size_t b=2;b<=64;++b) if(Reference(rows,128,b)<Reference(rows,128,best)) best=b;
    assert(pm::ChooseBundleFactor(rows,128)==best);
  }
  Hop first("4096",4096,1),second("32769",4096,1),bundled("65536",4096,2);
  PirSetup p1(first.response_mask_bits),p2(second.response_mask_bits),pb(bundled.response_mask_bits);
  assert(p1.params.q1==(1ULL<<25) && p2.params.q1==(1ULL<<26) && pb.params.q1==(1ULL<<25));
  assert(p1.params.gadget.log_digit==17 && p1.params.gadget.num_digits==2);
  std::cout<<"{"<<first.SetupFields().substr(1)<<"}\n";
  std::cout<<"{"<<second.SetupFields().substr(1)<<"}\n";
}
"""
        )
        program = program.replace(
            "int main() {",
            "using namespace pm;\n"
            "#define EXPECT_EQ(a,b) assert((a)==(b))\n"
            + planning
            + "\n"
            + choices
            + "\nint main() { CheckPlanningFixtures(); CheckBundleFixtures();",
        )
        path = Path(self.temp.name) / "profile.cc"
        path.write_text(program)
        binary = path.with_suffix("")
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(path),
                "-o",
                str(binary),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        output = subprocess.check_output([str(binary)], text=True)
        logs = [json.loads(line) for line in output.splitlines()]
        self.assertEqual([row["response_mask_bits"] for row in logs], [25, 26])
        for row in logs:
            self.assertEqual(row["pir_profile"], "centered-g17-q40_42-a25_26-b18-v1")
            self.assertTrue(row["centered_db"])
            self.assertEqual(row["packing_digit_bits"], 17)
            self.assertEqual(row["packing_digits"], 2)
            self.assertEqual(row["response_body_bits"], 18)


if __name__ == "__main__":
    unittest.main()
