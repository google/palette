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

"""Checks for exact-commit artifact fetching and snapshot validation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from fetch_artifacts import materialize
from paper_artifacts import load_lock, tree_hash, verify_snapshot


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


class ArtifactWorkflowTests(unittest.TestCase):
    def fixture(self, root):
        repository = root / 'repository'
        repository.mkdir()
        git(repository, 'init', '--quiet')
        git(repository, 'config', 'user.name', 'Artifact test')
        git(repository, 'config', 'user.email', 'artifact-test@example.invalid')
        artifacts = repository / 'artifacts'
        (artifacts / 'sample').mkdir(parents=True)
        (artifacts / 'sample/records.jsonl').write_text('{"latency_ms": 3}\n')
        (artifacts / 'sample.csv').write_text('value\n1\n')
        script = artifacts / 'run.sh'
        script.write_text('#!/bin/sh\nexit 0\n')
        script.chmod(0o755)
        git(repository, 'add', 'artifacts')
        git(repository, 'commit', '--quiet', '-m', 'Initial measurements')
        lock = dict(repository=str(repository), ref='refs/heads/artifacts',
                    commit=git(repository, 'rev-parse', 'HEAD'), path='artifacts',
                    tree=git(repository, 'rev-parse', 'HEAD:artifacts'))
        git(repository, 'branch', 'artifacts')
        return repository, artifacts, lock

    def test_tree_hash_matches_git_and_checks_all_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            repository, artifacts, lock = self.fixture(Path(tmp))
            (artifacts / 'empty/nested').mkdir(parents=True)
            self.assertEqual(tree_hash(artifacts), lock['tree'])
            self.assertEqual(verify_snapshot(artifacts, lock), artifacts.resolve())
            (artifacts / 'sample.csv').write_text('value\n2\n')
            with self.assertRaisesRegex(ValueError, 'does not match pinned commit'):
                verify_snapshot(artifacts, lock)

    def test_fetch_uses_exact_commit_after_branch_advances(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repository, artifacts, lock = self.fixture(root)
            (artifacts / 'sample.csv').write_text('value\n2\n')
            git(repository, 'commit', '--quiet', '-am', 'New measurements')
            git(repository, 'branch', '-f', 'artifacts')
            # No objects are available locally: exercise the fetch path.
            unrelated = root / 'unrelated'
            unrelated.mkdir()
            git(unrelated, 'init', '--quiet')
            destination = root / 'download'
            materialize(lock, destination, unrelated)
            self.assertEqual((destination / 'sample.csv').read_text(), 'value\n1\n')
            self.assertEqual(tree_hash(destination), lock['tree'])
            self.assertEqual(materialize(lock, destination, unrelated), destination.resolve())
            (destination / 'sample.csv').write_text('local change\n')
            with self.assertRaisesRegex(ValueError, 'does not match pinned commit'):
                materialize(lock, destination, unrelated)
            self.assertEqual((destination / 'sample.csv').read_text(), 'local change\n')

    def test_outputs_cannot_modify_the_pinned_input_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, artifacts, lock = self.fixture(root)
            lock_path = root / 'artifacts.lock.json'
            lock_path.write_text(json.dumps(lock))
            output = artifacts / 'generated'
            script = Path(__file__).with_name('generate_paper_data.py')
            run = subprocess.run([sys.executable, str(script), '--artifacts-dir', str(artifacts),
                                  '--artifacts-lock', str(lock_path), '--output-dir', str(output)],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('dedicated generated-data directory', run.stderr)
            self.assertFalse(output.exists())
            self.assertEqual(tree_hash(artifacts), lock['tree'])

    def test_lock_and_missing_snapshot_fail_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, lock = self.fixture(root)
            path = root / 'artifacts.lock.json'
            path.write_text(json.dumps(lock))
            self.assertEqual(load_lock(path), lock)
            lock['commit'] = lock['commit'][:8]
            path.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, 'full Git object ID'):
                load_lock(path)
            with self.assertRaisesRegex(ValueError, 'fetch_artifacts.py'):
                verify_snapshot(root / 'missing', lock)


if __name__ == '__main__':
    unittest.main()
