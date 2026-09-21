#!/usr/bin/env python3
"""Paired final comparison on the reserved half of the disjoint QGEN test set."""

import argparse, hashlib, json, pickle
from pathlib import Path
import numpy as np
import torch
from train_omusa_categorical import (
    make_config,
    Environment,
    CategoricalActorCritic,
    evaluate,
    population as generate_population,
    fingerprint,
    MESHES,
    COSTS,
    COHERENCE_METRICS,
    add_objective_arguments,
)


def bootstrap_difference(a, b, seed=991, n=4000, batch_jobs=8):
    # Resample arrival batches, preserving the weight of a partial final batch.
    delta = np.asarray(a) - np.asarray(b)
    chunks = [delta[i : i + batch_jobs] for i in range(0, len(delta), batch_jobs)]
    totals = np.array([chunk.sum() for chunk in chunks])
    counts = np.array([len(chunk) for chunk in chunks])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(chunks), (n, len(chunks)))
    samples = totals[indices].sum(1) / counts[indices].sum(1)
    return dict(
        mean=float(delta.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist()
    )


def main():
    p = argparse.ArgumentParser()
    add_objective_arguments(p)
    p.add_argument("--fresh-test", action="store_true")
    p.add_argument("--batch-jobs", type=int, default=8)
    p.add_argument("--model-100", type=Path)
    p.add_argument("--model-5000", type=Path)
    p.add_argument("--models", nargs="+", metavar="COST=CHECKPOINT")
    p.add_argument("--evaluate-cost", type=int, choices=COSTS)
    p.add_argument("--mesh", choices=MESHES, default="3x3")
    p.add_argument("--load-mode", choices=["fixed", "scaled"], default="fixed")
    p.add_argument(
        "--population", type=Path, default=Path("runs/omusa_categorical_population.pkl")
    )
    p.add_argument(
        "--final-population",
        type=Path,
        default=Path("runs/omusa_categorical_final_population.pkl"),
    )
    p.add_argument("--population-size", type=int, default=1024)
    p.add_argument("--test-jobs", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=Path("reports/omusa_learning/final"))
    a = p.parse_args()
    paths = {}
    if a.model_100:
        paths[100] = a.model_100
    if a.model_5000:
        paths[5000] = a.model_5000
    for entry in a.models or []:
        cost, path = entry.split("=", 1)
        if int(cost) not in COSTS:
            p.error(f"Unsupported cost: {cost}")
        paths[int(cost)] = Path(path)
    if not paths or (a.evaluate_cost is not None and a.evaluate_cost not in paths):
        p.error("Supply --models COST=CHECKPOINT (or the two legacy --model-* options)")
    if (
        a.batch_jobs < 1
        or a.population_size < 1
        or (a.test_jobs is not None and a.test_jobs < 1)
    ):
        p.error("Workload sizes must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if a.fresh_test:
        corpus_path = a.final_population
        if corpus_path.exists():
            with corpus_path.open("rb") as handle:
                population = pickle.load(handle)
        else:
            old = pickle.loads(a.population.read_bytes())
            excluded = {fingerprint(pair) for pairs in old.values() for pair in pairs}
            env = Environment(make_config(100), seed=6001, training_mode=False)
            population, hashes = generate_population(
                env, a.population_size, 91001, excluded
            )
            corpus_path.parent.mkdir(parents=True, exist_ok=True)
            with corpus_path.open("wb") as handle:
                pickle.dump(population, handle)
            corpus_path.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        seed=91001, count=a.population_size, fingerprints=sorted(hashes)
                    ),
                    indent=2,
                )
            )
        evaluation_seed = 91002
    else:
        population = pickle.loads(a.population.read_bytes())["test"][256:]
        evaluation_seed = 81002

    if a.test_jobs is not None:
        if len(population) < a.test_jobs:
            p.error("Final population is smaller than --test-jobs")
        population = population[: a.test_jobs]
    old = pickle.loads(a.population.read_bytes())
    excluded = {fingerprint(pair) for pairs in old.values() for pair in pairs}
    if a.fresh_test and excluded.intersection(map(fingerprint, population)):
        p.error(
            "Final QGEN test set overlaps training/validation/diagnostic populations"
        )
    signature = dict(
        configs={
            str(cost): vars(
                make_config(
                    cost,
                    a.mesh,
                    a.load_mode,
                    a.objective,
                    a.stall_weight,
                    a.response_timeout_ns,
                )
            )
            for cost in paths
        },
        mesh=a.mesh,
        load_mode=a.load_mode,
        batch_jobs=a.batch_jobs,
        evaluation_seed=evaluation_seed,
        test_jobs=len(population),
        population_sha256=hashlib.sha256(pickle.dumps(population)).hexdigest(),
        models={
            str(cost): hashlib.sha256(path.read_bytes()).hexdigest()
            for cost, path in paths.items()
        },
        initial_models={
            str(cost): hashlib.sha256(
                (path.parent / "initial.pth").read_bytes()
            ).hexdigest()
            for cost, path in paths.items()
        },
    )
    metadata_path = a.out / "evaluation_config.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != signature:
        p.error(
            "Evaluation output belongs to different models/configuration; use a new --out"
        )
    metadata_path.write_text(json.dumps(signature, indent=2))

    def load_model(path):
        state = torch.load(path, weights_only=True)
        model = CategoricalActorCritic(
            learn_priority=any(k.startswith("priority.") for k in state)
        )
        model.load_state_dict(state)
        return model

    models = {}
    for cost, path in paths.items():
        model = load_model(path)
        models[cost] = model
    all_results = {}
    for cost in ([a.evaluate_cost] if a.evaluate_cost is not None else sorted(models)):
        c = make_config(
            cost,
            a.mesh,
            a.load_mode,
            a.objective,
            a.stall_weight,
            a.response_timeout_ns,
        )
        env = Environment(c, seed=6001, training_mode=False)
        metrics = {}
        details = {}
        all_records = {}
        initial = load_model(paths[cost].parent / "initial.pth")
        torch.manual_seed(6001)
        untrained = CategoricalActorCritic(learn_priority=models[cost].learn_priority)
        policies = {
            "OMUSA": models[cost],
            "Initial": initial,
            "Untrained": untrained,
        }
        if set(models) == {100, 5000}:
            policies["OtherCostModel"] = models[5000 if cost == 100 else 100]
        else:
            policies.update(
                {
                    f"Model_{other}ns": model
                    for other, model in models.items()
                    if other != cost
                }
            )
        for name in list(policies) + [
            "random",
            "EDF",
            "SJF",
            "FCFS",
            "LocalityGuide",
            "BootstrapGuide",
            "OSDQC_MMFT",
            "OSDQC_SHORTEST",
            "DEHAINI_SA_FAST",
            "CloudQC",
            "KAUR_COMMON",
        ]:
            cached = a.out / f"{cost}_{name}_evaluation.json"
            if a.resume and cached.exists():
                result = json.loads(cached.read_text())
                m, d, r = result["metrics"], result["details"], result["records"]
                print("RESUME evaluation", cost, name, flush=True)
            else:
                m, d, r = evaluate(
                    env,
                    c,
                    population,
                    policies.get(name),
                    evaluation_seed,
                    batch_jobs=a.batch_jobs,
                    n=len(population),
                    baseline=None if name in policies else name,
                    retain_features=False,
                )
                temporary = cached.with_suffix(".tmp")
                temporary.write_text(json.dumps(dict(metrics=m, details=d, records=r)))
                temporary.replace(cached)
            metrics[name] = m
            details[name] = d
            all_records[name] = r
            print(cost, name, json.dumps(m), flush=True)
        comparisons = {}
        for name, d in details.items():
            if name == "OMUSA":
                continue
            common = [
                (x, y)
                for x, y in zip(details["OMUSA"], d)
                if x["completed"] and y["completed"]
            ]
            comparisons[name] = dict(
                reward_improvement=bootstrap_difference(
                    [x["reward"] for x in details["OMUSA"]],
                    [x["reward"] for x in d],
                    batch_jobs=a.batch_jobs,
                ),
                common_completed=len(common),
                common_latency_ns_omusa=(
                    float(np.mean([x["latency_ns"] for x, y in common]))
                    if common
                    else None
                ),
                common_latency_ns_baseline=(
                    float(np.mean([y["latency_ns"] for x, y in common]))
                    if common
                    else None
                ),
            )
            if a.objective in ("coherence", "deadline_misses", "response_time"):
                for key in COHERENCE_METRICS:
                    for label, index in (("omusa", 0), ("baseline", 1)):
                        comparisons[name][f"common_{key}_{label}"] = (
                            float(np.mean([pair[index][key] for pair in common]))
                            if common
                            else None
                        )
        examples = []
        for name in ["LocalityGuide", "BootstrapGuide"]:
            for x, y in zip(details["OMUSA"], details[name]):
                if (
                    x["reward"] > y["reward"] + 0.02
                    and x["placements"] != y["placements"]
                ):
                    examples.append(dict(baseline=name, omusa=x, guide=y))
        examples.sort(
            key=lambda x: x["omusa"]["reward"] - x["guide"]["reward"], reverse=True
        )
        record = all_records["OMUSA"]
        choices = np.bincount(
            [r["action"] for r in record if r.get("kind", "core") == "core"],
            minlength=c.num_qcores,
        ).tolist()
        all_results[cost] = dict(
            metrics=metrics,
            comparisons=comparisons,
            chosen_cores=choices,
            better_than_guide_cases=len(examples),
        )
        (a.out / f"{cost}_jobs.json").write_text(json.dumps(details, indent=2))
        (a.out / f"{cost}_counterexamples.json").write_text(
            json.dumps(examples[:20], indent=2)
        )
    (a.out / "summary.json").write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
