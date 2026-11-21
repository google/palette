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
