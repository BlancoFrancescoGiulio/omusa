#!/usr/bin/env python3
"""Execution duration + qubit stalls, using the categorical sweep protocol."""

from run_omusa_categorical_sweep import main

if __name__ == "__main__":
    main(default_objective="coherence")
