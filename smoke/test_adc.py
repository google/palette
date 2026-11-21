"""Native client ADC scorer (padc): every kernel against its bit-by-bit reference, built out of tree."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from smoke import _env
from smoke.conftest import require


def test_padc_kernels_match_reference(tmp_path: Path) -> None:
    require("adc")
    cxx = str(_env.build_options()[0].get("cxx") or "gcc")
    res = subprocess.run(
        ["make", "-s", "-C", str(_env.NATIVE / "adc" / "cpp"), f"CXX={cxx}", f"BUILD={tmp_path / 'build'}",
         f"-j{min(8, os.cpu_count() or 1)}", "test"],
        capture_output=True, text=True, check=False, timeout=600,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert " 0 failures" in res.stdout, res.stdout
