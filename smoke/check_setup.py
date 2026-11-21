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

"""Setup check: report which parts of the toolchain are present and which systems you can therefore run.

    uv run --no-sync python smoke/check_setup.py          # or: python -m smoke.check_setup

Exit status: 0 when the core Python environment works (the plaintext Palette systems run), 1 otherwise. Pass
``--strict`` to exit 1 when anything at all is missing. Nothing is downloaded or built.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: make `smoke` importable from the repository root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smoke import _env

OK, MISSING = "ok", "MISSING"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strict", action="store_true", help="exit 1 if any probe fails")
    args = parser.parse_args(argv)

    failed = 0
    for group, keys in _env.GROUPS.items():
        print(f"\n== {group}")
        for key in keys:
            p = _env.probe(key)
            failed += not p.ok
            print(f"  [{OK if p.ok else MISSING:>7}] {p.label}: {p.detail}")
            if not p.ok and p.fix:
                print(f"            fix: {p.fix}")

    print("\n== Capabilities")
    for cap, label in _env.CAPABILITY_LABELS.items():
        missing = _env.missing_for(cap)
        mark = "yes" if not missing else "no"
        why = "" if not missing else "  (needs: " + ", ".join(p.label for p in missing) + ")"
        print(f"  [{mark:>3}] {label}{why}")

    core_ok = not _env.missing_for("palette")
    print()
    if not core_ok:
        print("The core Python environment is not usable; fix the items above (start with `uv sync --frozen`).")
    elif failed:
        print(f"{failed} item(s) missing; the systems marked 'yes' above are ready. "
              "Smoke tests for the others skip with the same reasons.")
    else:
        print("Everything is present: every system can be built and run.")
    return 1 if (not core_ok or (args.strict and failed)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
