#!/usr/bin/env python3
"""Verify every distributed file against the artifact's SHA-256 manifest."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    failures = []
    for name, expected in manifest["files"].items():
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            failures.append(f"Unsafe path: {name}")
            continue
        if not path.is_file():
            failures.append(f"Missing: {name}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            failures.append(f"Changed: {name}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified {len(manifest['files'])} files.")
    return manifest


if __name__ == "__main__":
    verify()
