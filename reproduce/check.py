#!/usr/bin/env python3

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

"""Regenerate the paper data and compare it byte-for-byte with the committed copy.

Run from the repository root:

    python3 reproduce/check.py [--artifacts-dir artifacts] [--output-dir DIR] [--reference-dir reproduce/data]

The regeneration is written to DIR (a fresh temporary directory by default, removed afterwards),
never into the committed reproduce/data. Every generated file must match the reference byte for
byte, including the provenance manifest artifact_source.json, which records SHA-256 digests of
every consumed artifact file and every generated file. On a mismatch the differing files are
listed, together with the artifact inputs whose digests differ from the committed manifest. The
story-selection audit (test_story_views.py) then runs on the regenerated data.

Exit status 0 means everything matched, 1 a mismatch, and 2 a usage problem, such as an
artifacts/ directory whose archives have not been extracted yet (run `python3 artifacts/extract.py`).
Standard library only; no network access and no git.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = 'artifact_source.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(directory):
    return {str(p.relative_to(directory)): p for p in sorted(directory.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts}


def compare(generated, reference):
    """Return a list of human-readable problems; empty when the trees are identical."""
    new, old = files(generated), files(reference)
    problems = [f'missing from regeneration: {name}' for name in sorted(old.keys() - new.keys())]
    problems += [f'not in reference: {name}' for name in sorted(new.keys() - old.keys())]
    for name in sorted(new.keys() & old.keys()):
        if new[name].read_bytes() != old[name].read_bytes():
            problems.append(f'differs: {name}')
    if MANIFEST in new and MANIFEST in old and f'differs: {MANIFEST}' in problems:
        a, b = (json.loads(tree[MANIFEST].read_text()) for tree in (new, old))
        for key in sorted(a.keys() | b.keys()):
            if a.get(key) == b.get(key):
                continue
            if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
                changed = sorted(k for k in a[key].keys() | b[key].keys() if a[key].get(k) != b[key].get(k))
                shown = ', '.join(changed[:10]) + (f' ... ({len(changed)} entries)' if len(changed) > 10 else '')
                problems.append(f'  {MANIFEST}: {key} differs for {shown}')
            else:
                problems.append(f'  {MANIFEST}: {key} differs')
    return problems


def story_audit(data_dir):
    """Run the story-selection unittest on data_dir; return True when it passes."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    import test_story_views
    test_story_views.DATA = Path(data_dir).resolve()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_story_views)
    return unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()


def run(artifacts, output, reference):
    command = [sys.executable, '-B', str(HERE / 'generate_paper_data.py'),
               '--artifacts-dir', str(artifacts), '--output-dir', str(output)]
    print('+', ' '.join(command), flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=False)
    if result.returncode:
        print(result.stdout)
        print(f'generation failed with exit status {result.returncode}')
        return 1
    problems = compare(output, reference)
    count = len(files(output))
    if problems:
        print(f'{len([p for p in problems if not p.startswith("  ")])} of {count} files do not match {reference}:')
        print('\n'.join(problems))
    else:
        print(f'all {count} generated files are byte-identical to {reference}')
    audited = story_audit(output)
    return 1 if problems or not audited else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--artifacts-dir', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--output-dir', type=Path,
                        help='where to regenerate (default: a temporary directory that is removed)')
    parser.add_argument('--reference-dir', type=Path, default=HERE / 'data')
    args = parser.parse_args(argv)
    reference = args.reference_dir.resolve()
    if not reference.is_dir():
        parser.error(f'reference directory not found: {reference}')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    if args.output_dir is not None:
        output = args.output_dir.resolve()
        if output == reference:
            parser.error('output-dir must differ from the reference directory')
        return run(args.artifacts_dir, output, reference)
    with tempfile.TemporaryDirectory(prefix='paper-data-check-') as tmp:
        return run(args.artifacts_dir, Path(tmp) / 'data', reference)


if __name__ == '__main__':
    sys.exit(main())
