#!/usr/bin/env python3
"""Resumable partitioner-specific OMUSA PPO training and matched final testing."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import fcntl
import json
from pathlib import Path
import pickle
import platform
from importlib.metadata import version
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from omusa.partitioners.gate_dag import METHODS, ALGORITHMS
from omusa.partitioning_assessment import (
    assess_trace,
    fingerprint,
    summarize_measurements,
)
from omusa.quantum_circuit import _build_gate_dag
from omusa.metrics_quantum import aggregate_multi_core_metrics, write_csv
from omusa.workload_trace import _job_from_dict, _job_to_dict, _jsonable
from omusa.deadline_policy import relative_deadline
from train_omusa_categorical import (
    make_config,
    Environment,
    episode,
    workload_size,
    CategoricalActorCritic,
)
from run_omusa_categorical_sweep import run_stage, write_json, sha256, source_files

SPLIT_SEEDS = {"train": 61001, "validation": 71001, "test": 81001, "final": 91001}


def atomic_pickle(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(pickle.dumps(value, protocol=4))
    temporary.replace(path)


def counts(args):
    largest_batch = max(
        workload_size(args.train_jobs, m, args.load_mode) for m in args.meshes
    )
    final = (
        max(workload_size(args.test_batch_jobs, m, args.load_mode) for m in args.meshes)
        * args.test_batches
    )
    return {
        "train": args.train_population,
        "validation": (
            max(args.validation_population, 8 * largest_batch)
            if not args.smoke
            else max(4, largest_batch)
        ),
        "test": 4 if args.smoke or args.fast or args.assessment else 512,
        "final": final,
    }


def apply_profile(args):
    """Fixed, auditable budgets for quick results without changing the full run."""
    if args.fast:
        args.meshes, args.costs = ["3x3"], [100, 5000]
        args.partitioners = ["OMUSA", "WBCP", "METIS", "CONTIGUOUS"]
        args.updates, args.paired, args.episodes_per_update = 10, 2, 1
        args.train_jobs, args.train_population, args.validation_population = 4, 64, 32
        args.test_batch_jobs, args.test_batches, args.repeats = 8, 8, 3
        if args.out == Path("outputs/partitioning-assessment"):
            args.out = Path("outputs/partitioning-fast")
    if args.assessment:
        args.meshes = ["3x3", "4x4"] if args.include_4x4 else ["3x3"]
        args.costs = [100, 5000]
        args.partitioners = ["OMUSA", "WBCP", "METIS", "CONTIGUOUS"]
        args.training_seeds = [6001, 6002, 6003]
        args.updates, args.paired, args.episodes_per_update = 30, 2, 1
        args.train_jobs, args.train_population, args.validation_population = 4, 256, 64
        args.test_batch_jobs, args.test_batches, args.repeats = 8, 32, 3
        if args.out == Path("outputs/partitioning-assessment"):
            args.out = Path("outputs/partitioning-multiseed")
    if args.smoke:
        args.updates, args.paired, args.episodes_per_update = 1, 2, 1
        args.train_jobs, args.train_population, args.validation_population = 2, 12, 4
        args.test_batch_jobs, args.test_batches, args.repeats = 2, 1, 1
    return args


def prepare_original(args):
    """Common original gate circuits; checkpoint each split for interruption recovery."""
    directory = args.out / "populations/original"
    directory.mkdir(parents=True, exist_ok=True)
    config = make_config(100)
    env = Environment(config, seed=6001, training_mode=False)
    gen = env.circuit_gen
    seen, manifest = set(), {}
    for split, n in counts(args).items():
        path = directory / f"{split}.pkl"
        if path.exists():
            entries = pickle.loads(path.read_bytes())
        else:
            entries, own = [], set()
            gen.rng = np.random.default_rng(SPLIT_SEEDS[split])
            attempts = 0
            while len(entries) < n:
                pair = gen.generate_circuit()
                qc = gen.last_qiskit_circuit
                if qc is None:
                    continue
                gates, edges, width = _build_gate_dag(qc)
                payload = dict(
                    gates=gates,
                    edges=edges,
                    num_qubits=width,
                    depth=pair[0].circuit_depth,
                )
                signature = fingerprint(payload)
                attempts += 1
                if signature in seen or signature in own:
                    if attempts > max(1000, n * 100):
                        raise RuntimeError(
                            "Could not generate enough distinct circuit structures"
                        )
                    continue
                own.add(signature)
                deadline = relative_deadline(
                    pair[0].min_latency,
                    config.training_deadline_factor,
                    config.scheduling_period,
                    config,
                )
                entries.append(
                    dict(
                        job=_job_to_dict(pair[0]),
                        subjob_specs=pair[1],
                        gate_dag_payload=payload,
                        generated_family=pair[1][0].get("family"),
                        arrival_time=0.0,
                        deadline=deadline,
                        relative_deadline=deadline,
                        circuit_signature=signature,
                    )
                )
                if len(entries) % 25 == 0 or len(entries) == n:
                    print(f"Original {split}: {len(entries)}/{n}", flush=True)
            atomic_pickle(path, entries)
        hashes = {e["circuit_signature"] for e in entries}
        if len(entries) != n or len(hashes) != n or seen & hashes:
            raise ValueError("Original population count or disjointness mismatch")
        seen.update(hashes)
        manifest[split] = dict(
            count=n,
            seed=SPLIT_SEEDS[split],
            sha256=sha256(path),
            fingerprints=sorted(hashes),
        )
    write_json(directory / "manifest.json", manifest)


def prepare_method(args):
    method = args.prepare_method
    directory = args.out / "populations" / method
    directory.mkdir(parents=True, exist_ok=True)
    original = args.out / "populations/original"
    prepared = {}
    for split in counts(args):
        path = directory / f"{split}.pkl"
        measurement_path = directory / f"{split}_measurements.json"
        if path.exists() and measurement_path.exists():
            prepared[split] = pickle.loads(path.read_bytes())
            continue
        events = pickle.loads((original / f"{split}.pkl").read_bytes())
        pairs, samples = [], []
        for index, source in enumerate(events):
            variants, measured = assess_trace(
                {"jobs": [source]},
                [method],
                capacity=9,
                max_subjobs=80,
                repeats=args.repeats if split == "final" else 1,
                seed=SPLIT_SEEDS[split] + index,
                rounds=args.rounds,
                candidate_budget=args.candidate_budget,
            )
            event = variants[method]["jobs"][0]
            # JSON trace keys must be restored to int for the native pair path.
            specs = event["subjob_specs"]
            for spec in specs:
                for key in (
                    "qubit_lifetimes",
                    "shared_qubits_out",
                    "transferred_qubits_out",
                ):
                    spec[key] = {int(k): v for k, v in spec[key].items()}
            specs[0]["assessment_partitioner"] = method
            specs[0]["assessment_circuit_signature"] = source["circuit_signature"]
            pairs.append((_job_from_dict(event["job"]), specs))
            samples.extend(dict(r, circuit_index=index, split=split) for r in measured)
            if (index + 1) % 25 == 0 or index + 1 == len(events):
                print(f"{method} {split}: {index + 1}/{len(events)}", flush=True)
        atomic_pickle(path, pairs)
        write_json(measurement_path, samples)
        write_csv(directory / f"{split}_measurements.csv", samples)
        prepared[split] = pairs
    atomic_pickle(
        directory / "training.pkl",
        {k: prepared[k] for k in ("train", "validation", "test")},
    )
    write_json(
        directory / "manifest.json",
        {
            "partitioner": method,
            "original_manifest_sha256": sha256(original / "manifest.json"),
            "partition_capacity": 9,
            "max_subjobs": 80,
            "algorithm": ALGORITHMS[method],
            "counts": {k: len(v) for k, v in prepared.items()},
            "training_sha256": sha256(directory / "training.pkl"),
            "final_sha256": sha256(directory / "final.pkl"),
        },
    )


def case_directory(args, method, mesh, cost, seed):
    directory = args.out / method / mesh / f"{cost}ns"
    # Preserve the original layout for legacy single-seed profiles.
    return directory if args.training_seeds == [6001] else directory / f"seed_{seed}"


def evaluate_case(args):
    """OMUSA only, no other scheduler or model enters this test stage."""
    method, mesh, cost = args.method, args.mesh, args.cost
    case = case_directory(args, method, mesh, cost, args.training_seed)
    directory = case / "test"
    directory.mkdir(parents=True, exist_ok=True)
    corpus_dir = args.out / "populations" / method
    final_path = corpus_dir / "final.pkl"
    checkpoint = case / "joint/best.pth"
    config = make_config(cost, mesh, args.load_mode)
    config.partitioner = method
    model = CategoricalActorCritic(learn_priority=True)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    model.eval()
    batch = workload_size(args.test_batch_jobs, mesh, args.load_mode)
    population = pickle.loads(final_path.read_bytes())[: batch * args.test_batches]
    if len(population) != batch * args.test_batches:
        raise ValueError("Final population smaller than requested evaluation")
    measured = json.loads((corpus_dir / "final_measurements.json").read_text())
    measured = [r for r in measured if r["circuit_index"] < len(population)]
    signature = dict(
        config=vars(config),
        checkpoint_sha256=sha256(checkpoint),
        population_sha256=sha256(final_path),
        batch=batch,
        test_jobs=len(population),
        arrival_seed=91002,
        training_seed=args.training_seed,
    )
    config_path = directory / "evaluation_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != signature:
        raise ValueError("Evaluation configuration changed on resume")
    write_json(config_path, signature)
    env = Environment(config, seed=6001, training_mode=False)
    batches, details, episode_metrics, online = [], [], [], []
    for offset in range(0, len(population), batch):
        path = directory / f"batch_{offset:06d}.json"
        if args.resume and path.exists():
            result = json.loads(path.read_text())
        else:
            torch.manual_seed(91002 + offset)
            m, _, d = episode(
                env,
                config,
                population,
                list(range(offset, offset + batch)),
                91002 + offset,
                model=model,
            )
            offered = []
            for detail, stat in zip(d, env._job_stats.values()):
                detail.update(
                    arrival_time_ns=stat["arrival_time"],
                    relative_deadline_ns=stat["deadline"] - stat["arrival_time"],
                )
                job, specs = population[detail["corpus_index"]]
                offered.append(
                    dict(
                        job=_job_to_dict(job),
                        subjob_specs=_jsonable(specs),
                        arrival_time=stat["arrival_time"],
                        deadline=stat["deadline"],
                    )
                )
            trace_path = directory / f"batch_{offset:06d}_trace.json"
            write_json(trace_path, dict(jobs=offered, max_subjobs_per_job=80))
            normal = aggregate_multi_core_metrics(
                env,
                baseline="OMUSA",
                mesh_rows=config.mesh_rows,
                mesh_cols=config.mesh_cols,
                core_capacity=config.qcore_capacity,
                deadline_tightness="medium",
                decision_times=[],
                trace_path=str(trace_path),
            )
            result = dict(metrics=m, normal_metrics=normal, details=d)
            write_json(path, result)
        batches.append(dict(result["normal_metrics"], batch_offset=offset))
        details.extend(result["details"])
        episode_metrics.append(result["metrics"])
        timing = []
        by_index = {d["corpus_index"]: d for d in result["details"]}
        for row in measured:
            if row["circuit_index"] in by_index:
                detail = by_index[row["circuit_index"]]
                timing.append(
                    dict(
                        row,
                        arrival_time_ns=detail["arrival_time_ns"],
                        relative_deadline_ns=detail["relative_deadline_ns"],
                    )
                )
        online.append(summarize_measurements(timing, args.online_budget_ms))
        print(
            f"OMUSA + {method} {mesh} {cost} ns final test: {offset + batch}/{len(population)}",
            flush=True,
        )
    summary = {
        k: float(np.mean([m[k] for m in episode_metrics])) for k in episode_metrics[0]
    }
    completed = [d for d in details if d["completed"]]
    summary["latency_ns"] = (
        float(np.mean([d["latency_ns"] for d in completed])) if completed else 0.0
    )
    summary.update(summarize_measurements(measured, args.online_budget_ms))
    # Replace the artificial all-arrivals-at-zero preparation estimate with
    # actual finite arrival-stream estimates, one independent worker per batch.
    summary["estimated_serial_partition_worker_max_response_ms"] = max(
        r["estimated_serial_partition_worker_max_response_ms"] for r in online
    )
    summary["avg_pipeline_to_deadline_ratio"] = float(
        np.mean([r["avg_pipeline_to_deadline_ratio"] for r in online])
    )
    summary.update(
        partitioner=method,
        mesh=mesh,
        cost_ns=cost,
        scheduler="OMUSA",
        test_jobs=len(details),
        service_success_ratio=1 - summary["miss_rate"],
        checkpoint_sha256=sha256(checkpoint),
        protocol="separately trained core + joint PPO",
        complete=True,
        budget=(
            "assessment"
            if args.assessment
            else "fast" if args.fast else "smoke" if args.smoke else "full"
        ),
        training_seed=args.training_seed,
        ppo_updates_per_stage=args.updates,
    )
    for stage in ("core", "joint"):
        selection = json.loads((case / stage / "selection.json").read_text())
        summary[f"{stage}_selected_update"] = selection["best_update"]
        summary[f"{stage}_best_validation_reward"] = selection["best_validation_reward"]
    for key in (
        "offered_jobs",
        "completed_jobs",
        "rejected_jobs",
        "num_intercore_transfers",
    ):
        summary[key] = sum(b[key] for b in batches)
    for key in ("avg_normalized_latency_ratio", "avg_response_time"):
        summary[key] = sum(b[key] * b["completed_jobs"] for b in batches) / max(
            summary["completed_jobs"], 1
        )
    summary["avg_batch_makespan_ns"] = float(np.mean([b["makespan"] for b in batches]))
    summary["jobs_throughput_per_s"] = (
        summary["completed_jobs"] * 1e9 / max(sum(b["makespan"] for b in batches), 1)
    )
    write_csv(directory / "normal_metrics_by_batch.csv", batches)
    write_json(directory / "details.json", details)
    write_json(directory / "summary.json", summary)


def plan(args):
    script = ROOT / "scripts/run_partitioning_assessment.py"
    py = [sys.executable, "-u"]
    common = [
        "--out",
        str(args.out),
        "--meshes",
        *args.meshes,
        "--costs",
        *map(str, args.costs),
        "--partitioners",
        *args.partitioners,
        "--load-mode",
        args.load_mode,
        "--train-jobs",
        str(args.train_jobs),
        "--train-population",
        str(args.train_population),
        "--validation-population",
        str(args.validation_population),
        "--test-batch-jobs",
        str(args.test_batch_jobs),
        "--test-batches",
        str(args.test_batches),
        "--repeats",
        str(args.repeats),
        "--rounds",
        str(args.rounds),
        "--candidate-budget",
        str(args.candidate_budget),
        "--online-budget-ms",
        str(args.online_budget_ms),
        "--updates",
        str(args.updates),
        "--training-seeds",
        *map(str, args.training_seeds),
    ]
    if args.smoke:
        common += ["--smoke"]
    if args.fast:
        common += ["--fast"]
    if args.assessment:
        common += ["--assessment"]
        if args.include_4x4:
            common += ["--include-4x4"]
    stages = []

    def add(name, command, outputs):
        stages.append(
            dict(
                name=name,
                command=list(map(str, command)),
                outputs=list(map(str, outputs)),
            )
        )

    add(
        "populations",
        py + [script, *common, "--prepare-original"],
        [
            args.out / "populations/original/manifest.json",
            *[args.out / f"populations/original/{k}.pkl" for k in counts(args)],
        ],
    )
    for method in args.partitioners:
        population_dir = args.out / "populations" / method
        add(
            f"partition/{method}",
            py + [script, *common, "--prepare-method", method],
            [
                population_dir / "training.pkl",
                population_dir / "final.pkl",
                population_dir / "final_measurements.json",
                population_dir / "manifest.json",
            ],
        )
        for mesh in args.meshes:
            jobs = workload_size(args.train_jobs, mesh, args.load_mode)
            validation = (
                counts(args)["validation"]
                if args.assessment
                else min(counts(args)["validation"], 8 * jobs)
            )
            for cost in args.costs:
                for seed in args.training_seeds:
                    directory = case_directory(args, method, mesh, cost, seed)
                    name = f"{method}/{mesh}/{cost}/seed_{seed}"
                    train = py + [
                        ROOT / "scripts/train_omusa_categorical.py",
                        "--partitioner",
                        method,
                        "--seed",
                        seed,
                        "--cost",
                        cost,
                        "--mesh",
                        mesh,
                        "--load-mode",
                        args.load_mode,
                        "--updates",
                        args.updates,
                        "--paired",
                        args.paired,
                        "--episodes-per-update",
                        args.episodes_per_update,
                        "--batch-jobs",
                        jobs,
                        "--validation-jobs",
                        validation,
                        "--population",
                        population_dir / "training.pkl",
                        "--skip-test",
                    ]
                    add(
                        f"{name}/core",
                        train + ["--out", directory / "core"],
                        [
                            directory / "core/best.pth",
                            directory / "core/learning.json",
                            directory / "core/resume.pt",
                            directory / "core/selection.json",
                        ],
                    )
                    add(
                        f"{name}/joint",
                        train
                        + [
                            "--out",
                            directory / "joint",
                            "--learn-priority",
                            "--checkpoint",
                            directory / "core/best.pth",
                        ],
                        [
                            directory / "joint/best.pth",
                            directory / "joint/learning.json",
                            directory / "joint/resume.pt",
                            directory / "joint/selection.json",
                        ],
                    )
                    add(
                        f"{name}/test",
                        py
                        + [
                            script,
                            *common,
                            "--evaluate-case",
                            "--training-seed",
                            seed,
                            "--method",
                            method,
                            "--mesh",
                            mesh,
                            "--cost",
                            cost,
                        ],
                        [
                            directory / "test/summary.json",
                            directory / "test/details.json",
                            directory / "test/normal_metrics_by_batch.csv",
                        ],
                    )
    return stages


def paired_interval(differences, repeats=2000):
    """Crossed bootstrap: matched training seeds and matched arrival streams.

    A stream (not a circuit) is the independent scheduling workload. Reuse the
    same resampled stream indices across seeds because the test corpus is shared.
    With only three training seeds these are exploratory percentile intervals.
    """
    values = np.asarray(differences, dtype=float)
    if values.ndim != 2 or not values.size:
        raise ValueError("Expected a nonempty seed-by-stream matrix")
    rng = np.random.default_rng(92001)
    seeds = rng.integers(values.shape[0], size=(repeats, values.shape[0]))
    streams = rng.integers(values.shape[1], size=(repeats, values.shape[1]))
    means = values[seeds[:, :, None], streams[:, None, :]].mean(axis=(1, 2))
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def paired_comparisons(args):
    rows = []
    for mesh in args.meshes:
        batch = workload_size(args.test_batch_jobs, mesh, args.load_mode)
        for cost in args.costs:
            for method in args.partitioners:
                if method == "OMUSA":
                    continue
                differences = {"service_success_ratio": [], "reward": []}
                complete = True
                for seed in args.training_seeds:
                    directories = [
                        case_directory(args, m, mesh, cost, seed) / "test"
                        for m in ("OMUSA", method)
                    ]
                    if not all((d / "summary.json").exists() for d in directories):
                        complete = False
                        break
                    streams = {k: [] for k in differences}
                    for offset in range(0, batch * args.test_batches, batch):
                        reference, alternative = [
                            json.loads((d / f"batch_{offset:06d}.json").read_text())
                            for d in directories
                        ]

                        def workload(result):
                            return [
                                (
                                    d["corpus_index"],
                                    d["arrival_time_ns"],
                                    d["relative_deadline_ns"],
                                )
                                for d in result["details"]
                            ]

                        if workload(reference) != workload(alternative):
                            raise ValueError(
                                "Paired comparison requires identical circuits, arrivals and deadlines"
                            )
                        streams["service_success_ratio"].append(
                            reference["metrics"]["miss_rate"]
                            - alternative["metrics"]["miss_rate"]
                        )
                        streams["reward"].append(
                            alternative["metrics"]["reward"]
                            - reference["metrics"]["reward"]
                        )
                    for metric in differences:
                        differences[metric].append(streams[metric])
                if complete:
                    for metric, values in differences.items():
                        delta, low, high = paired_interval(values)
                        rows.append(
                            dict(
                                partitioner=method,
                                reference="OMUSA",
                                mesh=mesh,
                                cost_ns=cost,
                                metric=metric,
                                mean_difference=delta,
                                ci95_low=low,
                                ci95_high=high,
                                training_seeds=len(args.training_seeds),
                                matched_streams=args.test_batches,
                                unique_test_circuits=batch * args.test_batches,
                                bootstrap_repeats=2000,
                                uncertainty="exploratory crossed seed/stream percentile bootstrap",
                            )
                        )
    return rows


def aggregate(args):
    rows = []
    for method in args.partitioners:
        for mesh in args.meshes:
            for cost in args.costs:
                for seed in args.training_seeds:
                    path = (
                        case_directory(args, method, mesh, cost, seed)
                        / "test/summary.json"
                    )
                    if path.exists():
                        rows.append(json.loads(path.read_text()))
    if not rows:
        return
    write_csv(args.out / "summary.csv", rows)
    write_json(args.out / "results.json", rows)
    lines = [
        "# Milestone 4 — Separately trained OMUSA partitioners",
        "",
        "Separate OMUSA core/joint policies are trained for each partitioner, hardware/cost point and seed. No other scheduler is evaluated.",
        "",
        f"Budget: {args.updates} core + {args.updates} joint PPO updates; training seeds {args.training_seeds}; {args.test_batches} matched final arrival streams per case.",
        "",
        "| Partitioner | Mesh | ns/qubit-hop | Seed | Mean / median / max partition ms | Pipeline p95 ms | Service success | Normalized latency | Transfers | Selected core / joint update |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        times = " / ".join(
            f'{r[k + "_partitioning_time_ms"]:.3f}' for k in ("avg", "median", "max")
        )
        lines.append(
            f'| {r["partitioner"]} | {r["mesh"]} | {r["cost_ns"]} | {r["training_seed"]} | {times} | {r["p95_partitioning_pipeline_time_ms"]:.3f} | {r["service_success_ratio"]:.3f} | {r["avg_normalized_latency_ratio"]:.3f} | {r["num_intercore_transfers"]} | {r["core_selected_update"]} / {r["joint_selected_update"]} |'
        )
    comparisons = paired_comparisons(args)
    if comparisons:
        write_csv(args.out / "comparisons.csv", comparisons)
        lines.extend(
            [
                "",
                "## Matched differences versus OMUSA streaming",
                "",
                "Positive values favor the alternative. Service-success differences are percentage points. Each comparison appears only after all requested seeds finish for both methods.",
                "",
                "| Alternative | Mesh | ns/qubit-hop | Metric | Mean difference | Exploratory 95% interval |",
                "|---|---|---:|---|---:|---:|",
            ]
        )
        for r in comparisons:
            scale = 100 if r["metric"] == "service_success_ratio" else 1
            lines.append(
                f'| {r["partitioner"]} | {r["mesh"]} | {r["cost_ns"]} | {r["metric"]} | {scale*r["mean_difference"]:.3f} | [{scale*r["ci95_low"]:.3f}, {scale*r["ci95_high"]:.3f}] |'
            )
    lines.extend(
        [
            "",
            "Intervals resample matched training seeds and whole arrival streams; the same test corpus is reused across seeds, not counted as additional unique circuits. Three training seeds provide limited uncertainty resolution. An interval containing zero does not establish equivalence. This budget does not establish convergence or best-achievable performance.",
            "",
            "Timing is uncached CPU wall time; simulation excludes that CPU delay. All methods use the same original gate corpus, original ideal latency, deadline law and arrival seeds. Timing samples are reused across training seeds and hardware/cost points, not independent timing replications. Inspect learning.json and selected updates before drawing conclusions. A COMPLETE file marks completion of the entire configured protocol.",
        ]
    )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/partitioning-assessment"))
    p.add_argument("--resume", action="store_true")
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument(
        "--smoke",
        action="store_true",
        help="One PPO update per stage and tiny corpora; never a full-training result",
    )
    profiles.add_argument(
        "--fast",
        action="store_true",
        help="3x3, 100/5000 ns; streaming, Kaur/WBCP, METIS, contiguous; 10+10 updates and 64 final circuits",
    )
    profiles.add_argument(
        "--assessment",
        action="store_true",
        help="Bounded assessment: 3 seeds, 30+30 updates, 256 final circuits; four methods at 100/5000 ns",
    )
    p.add_argument(
        "--include-4x4",
        action="store_true",
        help="Also run 4x4 in --assessment (roughly doubles model count)",
    )
    p.add_argument("--training-seeds", nargs="+", type=int, default=[6001])
    p.add_argument("--training-seed", type=int, default=6001, help=argparse.SUPPRESS)
    p.add_argument(
        "--meshes", nargs="+", choices=["3x3", "4x4", "6x6"], default=["3x3", "6x6"]
    )
    p.add_argument(
        "--costs", nargs="+", type=int, choices=[100, 5000], default=[100, 5000]
    )
    p.add_argument("--partitioners", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--load-mode", choices=["fixed", "scaled"], default="scaled")
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--paired", type=int, default=4)
    p.add_argument("--episodes-per-update", type=int, default=4)
    p.add_argument("--train-jobs", type=int, default=8)
    p.add_argument("--train-population", type=int, default=2000)
    p.add_argument("--validation-population", type=int, default=256)
    p.add_argument("--test-batch-jobs", type=int, default=32)
    p.add_argument("--test-batches", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--candidate-budget", type=int, default=2000)
    p.add_argument("--online-budget-ms", type=float, default=1.0)
    p.add_argument("--prepare-original", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--prepare-method", choices=METHODS, help=argparse.SUPPRESS)
    p.add_argument("--evaluate-case", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--method", choices=METHODS, help=argparse.SUPPRESS)
    p.add_argument("--mesh", choices=["3x3", "4x4", "6x6"], help=argparse.SUPPRESS)
    p.add_argument("--cost", type=int, help=argparse.SUPPRESS)
    p.add_argument("--plan-only", action="store_true")
    return p


def main():
    p = parser()
    args = apply_profile(p.parse_args())
    args.out = args.out.resolve()
    numeric = (
        args.updates,
        args.paired,
        args.episodes_per_update,
        args.train_jobs,
        args.train_population,
        args.validation_population,
        args.test_batch_jobs,
        args.test_batches,
        args.repeats,
        args.rounds,
        args.candidate_budget,
        args.online_budget_ms,
    )
    if min(numeric) <= 0 or any(
        len(v) != len(set(v))
        for v in (args.meshes, args.costs, args.partitioners, args.training_seeds)
    ):
        p.error("Use positive counts and distinct sweep values")
    if any(not 0 <= seed < 2**32 for seed in args.training_seeds):
        p.error("Training seeds must be in [0, 2**32)")
    if args.include_4x4 and not args.assessment:
        p.error("--include-4x4 requires --assessment; otherwise use --meshes")
    if args.evaluate_case and args.training_seed not in args.training_seeds:
        p.error("Evaluation seed must be in --training-seeds")
    if "OMUSA" not in args.partitioners:
        p.error("Include OMUSA as the streaming reference")
    torch.set_num_threads(1)
    if args.prepare_original:
        return prepare_original(args)
    if args.prepare_method:
        return prepare_method(args)
    if args.evaluate_case:
        return evaluate_case(args)
    stages = plan(args)
    if args.plan_only:
        print(json.dumps(stages, indent=2))
        return
    if "METIS" in args.partitioners:
        import pymetis
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error("This output directory already has a running sweep")
    paths = set(source_files()) | {Path(__file__)}
    source = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(paths)}
    path = args.out / "sweep.json"
    if path.exists():
        state = json.loads(path.read_text())
        if (
            not args.resume
            or state["plan"] != stages
            or state["source_sha256"] != source
        ):
            p.error(
                "Use --resume with unchanged source/commands, or choose a new --out"
            )
    else:
        state = dict(
            plan=stages,
            source_sha256=source,
            stages={},
            created=time.time(),
            python=sys.version,
            platform=platform.platform(),
            smoke=args.smoke,
            fast=args.fast,
            assessment=args.assessment,
            training_seeds=args.training_seeds,
            packages={name: version(name) for name in ("numpy", "torch", "qiskit")},
            torch_threads=torch.get_num_threads(),
        )
        if "METIS" in args.partitioners:
            state["packages"]["pymetis"] = version("pymetis")
        for name in source:
            dest = args.out / "source" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, dest)
        write_json(path, state)
        write_json(args.out / "algorithms.json", ALGORITHMS)
    (args.out / "logs").mkdir(exist_ok=True)
    for index, stage in enumerate(stages, 1):
        previous = state["stages"].get(stage["name"], {})
        if previous.get("status") == "complete":
            if any(
                not Path(file).exists() or sha256(Path(file)) != digest
                for file, digest in previous["outputs_sha256"].items()
            ):
                p.error(f'Completed outputs changed: {stage["name"]}')
            print(f'SKIP [{index}/{len(stages)}] {stage["name"]}', flush=True)
            continue
        record = dict(status="running", started=time.time())
        state["stages"][stage["name"]] = record
        write_json(path, state)
        log = args.out / "logs" / (stage["name"].replace("/", "_") + ".log")
        print(f"STAGE [{index}/{len(stages)}]", flush=True)
        try:
            run_stage(stage, args, log)
            record.update(
                status="complete",
                finished=time.time(),
                outputs_sha256={file: sha256(Path(file)) for file in stage["outputs"]},
            )
        except BaseException as error:
            record.update(
                status=(
                    "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                ),
                finished=time.time(),
                error=str(error),
                log=str(log),
            )
            write_json(path, state)
            raise
        write_json(path, state)
        aggregate(args)
    (args.out / ("SMOKE_COMPLETE" if args.smoke else "COMPLETE")).write_text(
        time.ctime() + "\n"
    )
    print(f"Completed configured protocol: {args.out}", flush=True)


if __name__ == "__main__":
    import os

    os.chdir(ROOT)
    main()
