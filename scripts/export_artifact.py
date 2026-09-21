#!/usr/bin/env python3
"""Export only verified artifact files, with normalized archive metadata."""

import argparse
from pathlib import Path
import shutil
import tarfile

from verify_artifact import ROOT, verify


def check_copy_space(directory, names):
    """Check the destination filesystem before creating any export files."""
    existing = directory.parent
    while not existing.exists():
        existing = existing.parent
    # Account for filesystem blocks and leave room for directory entries.
    required = sum(
        ((ROOT / name).stat().st_size + 4095) // 4096 * 4096 for name in names
    )
    required += 16 * 1024 * 1024
    available = shutil.disk_usage(existing).free
    if available < required:
        raise SystemExit(
            f"Not enough space on {existing}: this copy needs at least "
            f"{required / 1024**2:.0f} MiB, but only {available / 1024**2:.0f} MiB is free. "
            "No export files were created. Choose another disk or use the "
            "Git-only publishing method in docs/DISTRIBUTION.md."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path, help="New .tar.gz archive")
    destination.add_argument("--directory", type=Path, help="New standalone folder")
    args = parser.parse_args()
    manifest = verify()
    if args.directory is not None:
        directory = args.directory.resolve()
        if directory.exists() or directory.is_relative_to(ROOT):
            parser.error("Choose a new folder outside the artifact.")
        names = sorted([*manifest["files"], "MANIFEST.json"])
        check_copy_space(directory, names)
        directory.mkdir(parents=True)
        try:
            for name in names:
                target = directory / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
        except (OSError, KeyboardInterrupt):
            # This directory was created by this invocation, never supplied
            # by the user. Remove incomplete output if space disappears.
            shutil.rmtree(directory)
            raise
        print(f"Exported {directory}")
        return
    out = args.out.resolve()
    if out.exists() or not out.name.endswith(".tar.gz"):
        parser.error("Choose a new filename ending in .tar.gz.")
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "outputs"):
        parser.error("Within the artifact, write exports only under outputs/.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name in sorted([*manifest["files"], "MANIFEST.json"]):
            path = ROOT / name
            info = archive.gettarinfo(str(path), arcname=f"OMUSA/{name}")
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            with path.open("rb") as source:
                archive.addfile(info, source)
    print(f"Exported {out}")


if __name__ == "__main__":
    main()
