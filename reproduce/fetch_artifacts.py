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

"""Materialize the exact artifact commit pinned by the paper, outside tracked sources."""
import argparse
from pathlib import Path
import subprocess
import tarfile
import tempfile

from paper_artifacts import DEFAULT_LOCK, ROOT, load_lock, snapshot_path, verify_snapshot


def git(repository, *args):
    return subprocess.check_output(['git', '-C', str(repository), *args], text=True).strip()


def materialize(lock, destination, repository_dir=ROOT):
    destination = Path(destination).resolve()
    if destination.exists():
        verify_snapshot(destination, lock)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='artifact-fetch-', dir=destination.parent) as tmp:
        staging = Path(tmp)
        source = Path(repository_dir).resolve()
        available = subprocess.run(['git', '-C', str(source), 'cat-file', '-e', lock['commit'] + '^{commit}'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if not available:
            source = staging / 'objects.git'
            subprocess.run(['git', 'init', '--bare', '--quiet', str(source)], check=True)
            subprocess.run(['git', '-C', str(source), 'fetch', '--quiet', '--no-tags', '--depth=1',
                            lock['repository'], lock['commit']], check=True)
        tree = git(source, 'rev-parse', lock['commit'] + ':' + lock['path'])
        if tree != lock['tree']:
            raise ValueError(f'Pinned commit contains tree {tree}, not {lock["tree"]}')
        unpacked = staging / 'unpacked'
        unpacked.mkdir()
        process = subprocess.Popen(['git', '-C', str(source), 'archive', '--format=tar',
                                    lock['commit'], lock['path']], stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
                archive.extractall(unpacked, filter='data')
        finally:
            process.stdout.close()
            code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, process.args)
        artifact_dir = verify_snapshot(unpacked / lock['path'], lock)
        artifact_dir.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, default=DEFAULT_LOCK)
    parser.add_argument('--output-dir', type=Path, help='artifact directory; defaults to ignored cache at the pinned commit')
    parser.add_argument('--repository-dir', type=Path, default=ROOT,
                        help='reuse the pinned Git objects from this local repository when available')
    args = parser.parse_args()
    try:
        lock = load_lock(args.lock)
        result = materialize(lock, args.output_dir or snapshot_path(lock), args.repository_dir)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')
    print(result)


if __name__ == '__main__':
    main()
