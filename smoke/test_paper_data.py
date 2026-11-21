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

"""Regenerate the paper data from the pinned analysis snapshot."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from smoke import _env
from smoke.conftest import require


def test_paper_data_regenerates_identically(tmp_path: Path) -> None:
    require("paper-data")
    res = subprocess.run(
        [sys.executable, str(_env.REPO / "reproduce" / "check.py"), "--output-dir", str(tmp_path / "out")],
        cwd=_env.REPO, capture_output=True, text=True, check=False, timeout=1800,
    )
    assert res.returncode == 0, f"reproduce/check.py exited {res.returncode}\n{res.stdout[-4000:]}\n{res.stderr[-4000:]}"
