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

"""Record the artifact files actually consumed by a paper-data extraction."""
import hashlib
from pathlib import Path

ROOT = None
USED = set()


def configure(root):
    global ROOT
    ROOT = root.resolve()
    USED.clear()


def track(path):
    path = Path(path).resolve()
    if ROOT is not None and path.is_relative_to(ROOT):
        USED.add(path)
    return path


def read_text(path):
    return track(path).read_text()


def hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(USED)}
