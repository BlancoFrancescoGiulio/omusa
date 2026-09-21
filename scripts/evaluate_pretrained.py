#!/usr/bin/env python3
"""Evaluate an included OMUSA checkpoint without training or changing references."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from train_omusa_categorical import (
    CategoricalActorCritic,
    Environment,
    evaluate,
    make_config,
)

EXPERIMENTS = {
    "categorical": "omusa_sweep_scaled",
    "coherence": "omusa_coherence_scaled",
    "partition-fast": "milestone4_partitioning_fast",
    "partition-repeat": "partition_fast_repeat",
    "partition-assessment": "partition_assessment",
    "partition-training": "milestone4_partitioning_training",
}


def read_json(path):
    if path.exists():
        return json.loads(path.read_text())
    return json.loads(
        gzip.decompress(path.with_suffix(path.suffix + ".gz").read_bytes())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="categorical")
    parser.add_argument("--mesh", choices=["3x3", "4x4", "6x6", "8x8"], default="3x3")
    parser.add_argument("--cost", type=int, choices=[100, 500, 1000, 5000], default=100)
    parser.add_argument(
        "--partitioner",
        choices=["OMUSA", "WBCP", "METIS", "CONTIGUOUS", "LDG", "HEAVY_EDGE"],
        default="OMUSA",
    )
    parser.add_argument("--seed", type=int, default=6001)
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--jobs", type=int, help="Prefix size; must contain whole arrival streams"
    )
    size.add_argument(
        "--full", action="store_true", help="Evaluate the full archived test workload"
    )
    parser.add_argument("--out", type=Path, required=True, help="New JSON output file")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT / "reference") or out.exists():
        parser.error("Choose a new output file outside reference/.")
    base = ROOT / "reference" / EXPERIMENTS[args.experiment]
    partitioned = args.experiment.startswith("partition-")
    case = base / args.mesh / f"{args.cost}ns"
    if partitioned:
        case = base / args.partitioner / args.mesh / f"{args.cost}ns"
        if args.experiment == "partition-assessment":
            case = case / f"seed_{args.seed}"
        elif args.seed != 6001:
            parser.error("This archived experiment has only training seed 6001.")
        corpus = base / "populations" / args.partitioner / "final.pkl"
        config_path = case / "test/evaluation_config.json"
    else:
        corpus = base / "populations/final_test.pkl"
        config_path = case / "evaluation/evaluation_config.json"
    checkpoint = case / "joint/best.pth"
    if not checkpoint.exists() or not config_path.exists():
        parser.error(
            "No completed evaluation is packaged for this selection; see reference/index.json."
        )
    metadata = read_json(config_path)
    config = make_config(
        args.cost,
        args.mesh,
        "scaled",
        "coherence" if args.experiment == "coherence" else "latency",
    )
    archived = (
        metadata["config"] if partitioned else metadata["configs"][str(args.cost)]
    )
    vars(config).update(archived)
    batch = metadata["batch"] if partitioned else metadata["batch_jobs"]
    maximum = metadata["test_jobs"]
    count = maximum if args.full else (args.jobs if args.jobs is not None else batch)
    if count <= 0 or count > maximum or count % batch:
        parser.error(
            f"--jobs must be a positive multiple of {batch}, at most {maximum}."
        )
    torch.set_num_threads(1)
    torch.manual_seed(6001)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = CategoricalActorCritic(
        learn_priority=any(k.startswith("priority.") for k in state)
    )
    model.load_state_dict(state)
    model.eval()
    population = pickle.loads(corpus.read_bytes())
    started = time.monotonic()
    metrics, details, _ = evaluate(
        Environment(config, seed=6001, training_mode=False),
        config,
        population,
        model,
        91002,
        n=count,
        batch_jobs=batch,
        retain_features=False,
    )
    reference_path = case / (
        "test/details.json"
        if partitioned
        else f"evaluation/{args.cost}_OMUSA_evaluation.json"
    )
    saved = read_json(reference_path)
    expected = saved if partitioned else saved["details"]
    fields = ["corpus_index", "completed", "reward", "latency_ns"]
    differences = []
    for actual, old in zip(details, expected[:count]):
        for key in fields:
            if actual.get(key) != old.get(key):
                differences.append(
                    {
                        "corpus_index": actual["corpus_index"],
                        "field": key,
                        "observed": actual.get(key),
                        "archived": old.get(key),
                    }
                )
    matched = len(details) == count and len(expected) >= count and not differences
    result = dict(
        experiment=args.experiment,
        mesh=args.mesh,
        cost_ns=args.cost,
        checkpoint=str(checkpoint.relative_to(ROOT)),
        jobs=count,
        batch_jobs=batch,
        full_evaluation=count == maximum,
        elapsed_seconds=time.monotonic() - started,
        metrics=metrics,
        archived_outcomes_match=matched,
        differences=differences,
        details=details,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ["details", "differences"]},
            indent=2,
        )
    )
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
