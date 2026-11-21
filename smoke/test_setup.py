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

"""The setup check itself runs, resolves every probe, and passes on a working core environment."""

from __future__ import annotations

import pytest

from smoke import _env, check_setup


def test_setup_check_runs_and_core_environment_works(capsys: pytest.CaptureFixture[str]) -> None:
    rc = check_setup.main([])
    out = capsys.readouterr().out
    assert rc == 0, out
    for label in _env.CAPABILITY_LABELS.values():
        assert label in out
    assert all(_env.probe(key).key == key for keys in _env.GROUPS.values() for key in keys)
    assert {k for keys in _env.CAPABILITIES.values() for k in keys} <= {k for keys in _env.GROUPS.values() for k in keys}
