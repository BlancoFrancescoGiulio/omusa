#!/usr/bin/env python3
"""Sequential, resumable categorical OMUSA sweep for long-running tmux sessions."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import shlex
import shutil
import subprocess
import sys
import time

from train_omusa_categorical import (
    COSTS,
    MESHES,
    ROOT,
    Environment,
    fingerprint,
    make_config,
    population,
    workload_size,
    add_objective_arguments,
)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corpus_sizes(args):
    validation = max(
        256,
        max(
            8 * workload_size(args.train_jobs, mesh, args.load_mode)
            for mesh in args.meshes
        ),
    )
    final = max(
        args.test_batches * workload_size(args.test_batch_jobs, mesh, args.load_mode)
        for mesh in args.meshes
    )
    return validation, final


def prepare_populations(args):
    directory = args.out / "populations"
    directory.mkdir(parents=True, exist_ok=True)
    validation_size, final_size = corpus_sizes(args)
    env = Environment(make_config(100), seed=6001, training_mode=False)
    path = directory / "training.pkl"
    if path.exists():
        populations = pickle.loads(path.read_bytes())
    else:
        populations, seen, manifest = {}, set(), {}
        for name, count, seed in (
            ("train", 2000, 61001),
            ("validation", validation_size, 71001),
            ("test", 512, 81001),
        ):
            populations[name], hashes = population(env, count, seed, seen)
            seen.update(hashes)
            manifest[name] = dict(seed=seed, count=count, fingerprints=sorted(hashes))
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(populations))
        temporary.replace(path)
        write_json(path.with_suffix(".json"), manifest)
    excluded = {fingerprint(pair) for pairs in populations.values() for pair in pairs}
    final_path = directory / "final_test.pkl"
    if final_path.exists():
        final = pickle.loads(final_path.read_bytes())
    else:
        final, hashes = population(env, final_size, 91001, excluded)
        temporary = final_path.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(final))
        temporary.replace(final_path)
        write_json(
            final_path.with_suffix(".json"),
            dict(seed=91001, count=final_size, fingerprints=sorted(hashes)),
        )
    if (
        len(populations["train"]) != 2000
        or len(populations["validation"]) < validation_size
        or len(final) < final_size
    ):
        raise ValueError("Existing populations do not match this sweep")
    split_sets = [
        {fingerprint(pair) for pair in pairs}
        for pairs in [*populations.values(), final]
    ]
    if any(
        split_sets[i] & split_sets[j] for i in range(len(split_sets)) for j in range(i)
    ):
        raise ValueError("QGEN population splits overlap")
    # Repair manifests if an interruption happened after committing a population.
    for artifact, entries in (
        (
            path,
            {
                name: dict(
                    seed=seed,
                    count=len(populations[name]),
                    fingerprints=sorted(
                        fingerprint(pair) for pair in populations[name]
                    ),
                )
                for name, seed in (
                    ("train", 61001),
                    ("validation", 71001),
                    ("test", 81001),
                )
            },
        ),
        (
            final_path,
            dict(
                seed=91001,
                count=len(final),
                fingerprints=sorted(map(fingerprint, final)),
            ),
        ),
    ):
        write_json(artifact.with_suffix(".json"), entries)
    print(
        f"Prepared 2000 train, {len(populations['validation'])} validation, "
        f"512 diagnostic and {len(final)} final-test circuits; all splits disjoint.",
        flush=True,
    )


def build_plan(args):
    py = [sys.executable, "-u"]
    train_population = args.out / "populations/training.pkl"
    final_population = args.out / "populations/final_test.pkl"
    validation_size, final_size = corpus_sizes(args)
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
        py
        + [
            ROOT / "scripts/run_omusa_categorical_sweep.py",
            "--out",
            args.out,
            "--prepare-only",
            "--load-mode",
            args.load_mode,
            "--train-jobs",
            args.train_jobs,
            "--test-batch-jobs",
            args.test_batch_jobs,
            "--test-batches",
            args.test_batches,
            "--meshes",
            *args.meshes,
        ],
        [train_population, final_population],
    )
    for mesh in args.meshes:
        train_jobs = workload_size(args.train_jobs, mesh, args.load_mode)
        test_jobs = workload_size(args.test_batch_jobs, mesh, args.load_mode)
        for cost in args.costs:
            directory = args.out / mesh / f"{cost}ns"
            common = py + [
                ROOT / "scripts/train_omusa_categorical.py",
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
                train_jobs,
                "--validation-jobs",
                8 * train_jobs,
                "--validation-population-size",
                validation_size,
                "--population",
                train_population,
                "--skip-test",
            ]
            common += [
                "--objective",
                args.objective,
                "--stall-weight",
                args.stall_weight,
            ]
            if args.objective == "response_time":
                common += ["--response-timeout-ns", args.response_timeout_ns]
            for phase in ("core", "joint"):
                command = common + ["--out", directory / phase]
                if phase == "joint":
                    command += [
                        "--learn-priority",
                        "--checkpoint",
                        directory / "core/best.pth",
                    ]
                add(
                    f"{mesh}/{cost}ns/{phase}",
                    command,
                    [
                        directory / phase / filename
                        for filename in (
                            "best.pth",
                            "last.pth",
                            "initial.pth",
                            "learning.json",
                            "resume.pt",
                        )
                    ],
                )
        # The shared evaluator runs every baseline (including DEHAINI_SA_FAST)
        # for each mesh/cost/load configuration and aggregates standard metrics.
        # All independently trained costs are available for cross-cost evaluation.
        models = [
            f"{cost}={args.out / mesh / f'{cost}ns/joint/best.pth'}"
            for cost in args.costs
        ]
        for cost in args.costs:
            out = args.out / mesh / f"{cost}ns/evaluation"
            command = py + [
                ROOT / "scripts/evaluate_omusa_categorical.py",
                "--fresh-test",
                "--mesh",
                mesh,
                "--load-mode",
                args.load_mode,
                "--models",
                *models,
                "--evaluate-cost",
                cost,
                "--population",
                train_population,
                "--final-population",
                final_population,
                "--population-size",
                final_size,
                "--test-jobs",
                args.test_batches * test_jobs,
                "--batch-jobs",
                test_jobs,
                "--out",
                out,
            ]
            command += [
                "--objective",
                args.objective,
                "--stall-weight",
                args.stall_weight,
            ]
            if args.objective == "response_time":
                command += ["--response-timeout-ns", args.response_timeout_ns]
            add(
                f"{mesh}/{cost}ns/evaluation",
                command,
                [
                    out / "summary.json",
                    out / f"{cost}_jobs.json",
                    out / f"{cost}_counterexamples.json",
                ],
            )
    return stages


def source_files():
    paths = [
        p
        for directory in ("src", "scripts", "qgen")
        for p in (ROOT / directory).rglob("*.py")
        if "__pycache__" not in p.parts
    ]
    paths.append(ROOT / "configs/experiments/omusa_categorical.yaml")
    return sorted(paths)


def aggregate(args):
    rows = []
    for mesh in args.meshes:
        for cost in args.costs:
            path = args.out / mesh / f"{cost}ns/evaluation/summary.json"
            if path.exists():
                result = json.loads(path.read_text())[str(cost)]
                for policy, metrics in result["metrics"].items():
                    rows.append(dict(mesh=mesh, cost_ns=cost, policy=policy, **metrics))
    if rows:
        path = args.out / "summary.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def run_stage(stage, args, log):
    command = stage["command"][:]
    if args.resume and stage["name"] != "populations":
        command.append("--resume")
    print(f"\nSTART {stage['name']}\n{shlex.join(command)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("MPLCONFIGDIR", "/tmp/omusa_mpl")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    with log.open("a", buffering=1) as handle:
        handle.write(f"\n{time.ctime()} {shlex.join(command)}\n")
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            for line in proc.stdout:
                handle.write(line)
                print(line, end="", flush=True)
            code = proc.wait()
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def parser(default_objective="latency", default_updates=300):
    p = argparse.ArgumentParser(description=__doc__)
    add_objective_arguments(p, default=default_objective)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--meshes", nargs="+", choices=MESHES, default=list(MESHES))
    p.add_argument("--costs", nargs="+", type=int, choices=COSTS, default=list(COSTS))
    p.add_argument("--load-mode", choices=["scaled", "fixed"], default="scaled")
    p.add_argument(
        "--updates",
        type=int,
        default=default_updates,
        help="Updates per training stage (two stages per model)",
    )
    p.add_argument("--paired", type=int, default=4)
    p.add_argument("--episodes-per-update", type=int, default=4)
    p.add_argument(
        "--train-jobs",
        type=int,
        default=8,
        help="3x3 training Jobs per episode, before scaling",
    )
    p.add_argument(
        "--test-batch-jobs",
        type=int,
        default=32,
        help="3x3 test Jobs per stream, before scaling",
    )
    p.add_argument(
        "--test-batches",
        type=int,
        default=32,
        help="Independent final-test arrival streams",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without creating or running a sweep",
    )
    p.add_argument("--prepare-only", action="store_true", help=argparse.SUPPRESS)
    return p


def main(default_objective="latency", default_updates=300):
    p = parser(default_objective, default_updates)
    args = p.parse_args()
    args.out = args.out.resolve()
    if args.response_timeout_ns < 0:
        p.error("Response timeout must be nonnegative")
    if (
        min(
            args.updates,
            args.paired,
            args.episodes_per_update,
            args.train_jobs,
            args.test_batch_jobs,
            args.test_batches,
        )
        < 1
    ):
        p.error("All counts must be positive")
    if len(set(args.meshes)) != len(args.meshes) or len(set(args.costs)) != len(
        args.costs
    ):
        p.error("Duplicate meshes/costs are not allowed")
    if args.prepare_only:
        prepare_populations(args)
        return
    plan = build_plan(args)
    if args.dry_run:
        for stage in plan:
            print(stage["name"], shlex.join(stage["command"]), sep="\n")
        print(f"{len(plan)} stages; workload mode={args.load_mode}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error("Another process is already running this sweep")
    source = {str(path.relative_to(ROOT)): sha256(path) for path in source_files()}
    path = args.out / "sweep.json"
    if path.exists():
        if not args.resume:
            p.error("Sweep already exists; use --resume or a new --out")
        state = json.loads(path.read_text())
        if state["plan"] != plan or state["source_sha256"] != source:
            p.error(
                "Commands or source changed since this sweep started; use a new --out"
            )
    else:
        state = dict(
            plan=plan,
            source_sha256=source,
            stages={},
            created=time.time(),
            python=sys.version,
            platform=platform.platform(),
            executable=sys.executable,
        )
        snapshot = args.out / "source"
        for name in source:
            dest = snapshot / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, dest)
        with (args.out / "requirements.freeze.txt").open("w") as handle:
            subprocess.run(
                [sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True
            )
        write_json(path, state)
    (args.out / "logs").mkdir(exist_ok=True)
    for index, stage in enumerate(plan, 1):
        previous = state["stages"].get(stage["name"], {})
        if previous.get("status") == "complete":
            if any(
                not Path(file).exists() or sha256(Path(file)) != digest
                for file, digest in previous["outputs_sha256"].items()
            ):
                p.error(f"Completed outputs changed or disappeared: {stage['name']}")
            print(f"SKIP [{index}/{len(plan)}] {stage['name']}", flush=True)
            continue
        record = dict(status="running", started=time.time())
        state["stages"][stage["name"]] = record
        write_json(path, state)
        log = args.out / "logs" / (stage["name"].replace("/", "_") + ".log")
        try:
            print(f"STAGE [{index}/{len(plan)}]", flush=True)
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
    state["completed"] = time.time()
    write_json(path, state)
    print(f"Sweep complete. Results: {args.out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
