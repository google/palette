# Setup and smoke checks

```sh
uv run python smoke/check_setup.py
uv run pytest -q smoke
```

The setup check reports available Python packages, compilers, libraries, binaries,
and artifact inputs. Smoke tests use small synthetic indexes. Native cases skip
when their Linux toolchain or binaries are absent; the skip reason identifies
the missing dependency. The paper-data check needs the pinned analysis snapshot.

The full unit and integration suite is under `tests/`.
