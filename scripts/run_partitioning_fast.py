#!/usr/bin/env python3
"""Run the published reduced-budget partitioning profile."""

from pathlib import Path
import os
import sys

from run_partitioning_assessment import main

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    if "--assessment" in sys.argv or "--smoke" in sys.argv:
        raise SystemExit(
            "Use the training runner to select assessment or smoke profiles."
        )
    if "--fast" not in sys.argv:
        sys.argv.append("--fast")
    main()
