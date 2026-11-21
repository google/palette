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
