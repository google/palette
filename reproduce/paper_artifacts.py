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

"""Load and verify the artifact snapshot pinned by the paper."""
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = ROOT / 'artifacts.lock.json'
CACHE = ROOT / '.cache/paper-artifacts'


def load_lock(path=DEFAULT_LOCK):
    lock = json.loads(Path(path).read_text())
    required = {'repository', 'ref', 'commit', 'path', 'tree'}
    if set(lock) != required:
        raise ValueError(f'Artifact lock must contain exactly {sorted(required)}')
    for field in ('commit', 'tree'):
        if not re.fullmatch(r'[0-9a-f]{40}', lock[field]):
            raise ValueError(f'Artifact {field} must be a full Git object ID')
    if not lock['repository'] or not lock['ref'].startswith('refs/heads/'):
        raise ValueError('Artifact lock requires a repository and branch ref')
    path = Path(lock['path'])
    if path.is_absolute() or '..' in path.parts or str(path) != lock['path'] or path == Path('.'):
        raise ValueError('Artifact path must be a nonempty relative directory')
    return lock


def snapshot_path(lock):
    return CACHE / lock['commit'] / lock['path']


def _blob(path):
    if path.is_symlink():
        content = os.fsencode(os.readlink(path))
        return hashlib.sha1(f'blob {len(content)}\0'.encode() + content).digest()
    digest = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            digest.update(chunk)
    return digest.digest()


def tree_hash(directory):
    """Hash a plain directory exactly as Git would, without a Git checkout."""
    entries = []
    for path in directory.iterdir():
        name = os.fsencode(path.name)
        if path.is_symlink():
            mode, digest, key = b'120000', _blob(path), name
        elif path.is_dir():
            if not any(path.iterdir()):
                continue  # Git does not track empty directories.
            digest = bytes.fromhex(tree_hash(path))
            if digest == hashlib.sha1(b'tree 0\0').digest():
                continue
            mode, key = b'40000', name + b'/'
        elif path.is_file():
            mode = b'100755' if path.stat().st_mode & 0o111 else b'100644'
            digest, key = _blob(path), name
        else:
            raise ValueError(f'Unsupported artifact file: {path}')
        entries.append((key, mode + b' ' + name + b'\0' + digest))
    content = b''.join(value for _, value in sorted(entries))
    return hashlib.sha1(f'tree {len(content)}\0'.encode() + content).hexdigest()


def verify_snapshot(directory, lock):
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError('Artifact snapshot is missing. Run python3 reproduce/fetch_artifacts.py, '
                         'or pass --artifacts-dir with the pinned artifact directory.')
    actual = tree_hash(directory)
    if actual != lock['tree']:
        raise ValueError(f'Artifact snapshot does not match pinned commit {lock["commit"]}: '
                         f'expected tree {lock["tree"]}, found {actual}. '
                         'Fetch the pinned snapshot, or update artifacts.lock.json for a new snapshot.')
    return directory
