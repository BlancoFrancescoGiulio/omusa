#!/usr/bin/env python3
"""Export paper data from saved results; never train or modify experiments.

Run from any directory with the repository's Python environment and PYTHONPATH=src.
Bootstrap units are independent arrival streams, not individual circuit jobs.
"""

from pathlib import Path
from collections import defaultdict
import argparse
import csv
import hashlib
import json
import pickle
import gzip
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--scope",
    choices=["paper", "available"],
    default="paper",
    help="Use the manuscript's recorded case/policy selection, or all completed records",
)
args = parser.parse_args()
OUT = ROOT / "outputs" / ("paper_data" if args.scope == "paper" else "available_data")
with (ROOT / "paper_data/metrics.csv").open() as handle:
    paper_selection = {
        (r["objective"], r["mesh"], int(r["cost_ns"]), r["policy"])
        for r in csv.DictReader(handle)
    }
OUT.mkdir(parents=True, exist_ok=True)
provenance = {}


def read(path):
    raw = (
        gzip.decompress(path.with_suffix(path.suffix + ".gz").read_bytes())
        if not path.exists()
        else path.read_bytes()
    )
    provenance[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return raw


def dump(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def ci(a, b, batch, seed=991):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    chunks = [delta[i : i + batch] for i in range(0, len(delta), batch)]
    totals = np.array([x.sum() for x in chunks])
    counts = np.array([len(x) for x in chunks])
    ids = np.random.default_rng(seed).integers(0, len(chunks), (4000, len(chunks)))
    boots = totals[ids].sum(axis=1) / counts[ids].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(delta=float(delta.mean()), ci95_low=float(lo), ci95_high=float(hi))


populations = {}
family_rows, circuit_rows, coverage, metrics, comparisons, paired, learning = (
    [],
    [],
    [],
    [],
    [],
    [],
    [],
)
for objective, folder in [
    ("response", "omusa_sweep_scaled"),
    ("coherence", "omusa_coherence_scaled"),
]:
    run = ROOT / "reference" / folder
    pop = pickle.loads(read(run / "populations/final_test.pkl"))
    populations[objective] = pop
    for i, (j, specs) in enumerate(pop):
        circuit_rows.append(
            dict(
                objective=objective,
                corpus_index=i,
                family=specs[0]["family"],
                qubits=j.num_logical_qubits,
                qgen_depth_hint=j.circuit_depth,
                gates=sum(s["gate_count"] for s in specs),
                subjobs=len(specs),
                ideal_ns=j.min_latency,
                max_subjob_qubits=max(s["num_qubits_used"] for s in specs),
                boundary_qubits=sum(
                    sum(s["shared_qubits_out"].values()) for s in specs
                ),
            )
        )
    for mesh in ("3x3", "4x4", "6x6", "8x8"):
        for cost in (100, 500, 1000, 5000):
            directory = run / mesh / f"{cost}ns" / "evaluation"
            files = sorted(
                {
                    p.with_suffix("") if p.suffix == ".gz" else p
                    for p in directory.glob("*_evaluation.json*")
                }
            )
            if args.scope == "paper":
                files = [
                    p
                    for p in files
                    if (
                        objective,
                        mesh,
                        cost,
                        p.name[len(str(cost)) + 1 : -len("_evaluation.json")],
                    )
                    in paper_selection
                ]
            coverage.append(
                dict(
                    objective=objective,
                    mesh=mesh,
                    cost_ns=cost,
                    policy_files=len(files),
                    final_evaluation=bool(files),
                    dehaini_available=any("DEHAINI" in p.name for p in files),
                )
            )
            if not files or not any(
                (directory / name).exists()
                for name in ("summary.json", "summary.json.gz")
            ):
                continue
            config = json.loads(read(directory / "evaluation_config.json"))
            batch = config["batch_jobs"]
            policy_results = {}
            for path in files:
                policy = path.name[len(str(cost)) + 1 : -len("_evaluation.json")]
                result = json.loads(read(path))
                policy_results[policy] = result
                metrics.append(
                    dict(
                        objective=objective,
                        mesh=mesh,
                        cost_ns=cost,
                        policy=policy,
                        offered_jobs=config["test_jobs"],
                        streams=(config["test_jobs"] + batch - 1) // batch,
                        **result["metrics"],
                        source=str(path.relative_to(ROOT)),
                    )
                )
                d = result["details"]
                assert (
                    len(d) == config["test_jobs"]
                ), "Admission/identity alignment needs explicit handling"
                assert [x["corpus_index"] for x in d] == list(range(len(d)))
                assert (
                    abs(
                        sum(x["completed"] for x in d) / len(d)
                        - result["metrics"]["completed_fraction"]
                    )
                    < 1e-10
                )
            summary = json.loads(read(directory / "summary.json"))[str(cost)]
            for policy, comp in summary["comparisons"].items():
                if policy not in policy_results:
                    continue
                comparisons.append(
                    dict(
                        objective=objective,
                        mesh=mesh,
                        cost_ns=cost,
                        baseline=policy,
                        **{k: v for k, v in comp.items() if k != "reward_improvement"},
                        reward_delta=comp["reward_improvement"]["mean"],
                        reward_ci95_low=comp["reward_improvement"]["ci95"][0],
                        reward_ci95_high=comp["reward_improvement"]["ci95"][1],
                    )
                )
            om = policy_results["OMUSA"]["details"]

            def hit(d):
                if not d["completed"]:
                    return 0
                response = d.get("response_time_ns", d["latency_ns"])
                ideal = pop[d["corpus_index"]][0].min_latency
                return int(response <= max(1.15 * (max(ideal, 1) + 20000), 5000) + 1e-8)

            for policy, result in policy_results.items():
                ds = result["details"]
                assert (
                    abs(
                        1
                        - np.mean([hit(d) for d in ds])
                        - result["metrics"]["miss_rate"]
                    )
                    < 1e-10
                )
                if policy == "OMUSA":
                    continue
                for field, getter in [
                    ("on_time_fraction", hit),
                    ("completed_fraction", lambda x: int(x["completed"])),
                    ("reward", lambda x: x["reward"]),
                ]:
                    paired.append(
                        dict(
                            objective=objective,
                            mesh=mesh,
                            cost_ns=cost,
                            baseline=policy,
                            metric=field,
                            **ci(
                                [getter(d) for d in om], [getter(d) for d in ds], batch
                            ),
                        )
                    )
            for stage in ("core", "joint"):
                path = run / mesh / f"{cost}ns" / stage / "learning.json"
                for row in json.loads(read(path)):
                    if "validation" in row:
                        learning.append(
                            dict(
                                objective=objective,
                                mesh=mesh,
                                cost_ns=cost,
                                stage=stage,
                                update=row["update"],
                                **row["validation"],
                            )
                        )

for objective in populations:
    for mesh, n in [("3x3", 1024), ("4x4", 1824), ("6x6", 4096), ("full_corpus", 7296)]:
        groups = defaultdict(list)
        for row in circuit_rows:
            if row["objective"] == objective and row["corpus_index"] < n:
                groups[row["family"]].append(row)
        for family, rows in groups.items():
            rec = dict(objective=objective, mesh=mesh, family=family, count=len(rows))
            for key in (
                "qubits",
                "qgen_depth_hint",
                "gates",
                "subjobs",
                "ideal_ns",
                "boundary_qubits",
            ):
                a = np.array([r[key] for r in rows])
                rec.update(
                    {
                        key + "_min": int(a.min()),
                        key + "_median": float(np.median(a)),
                        key + "_max": int(a.max()),
                    }
                )
            family_rows.append(rec)

dump("metrics.csv", metrics)
dump("coverage.csv", coverage)
dump("common_completion.csv", comparisons)
dump("paired_stream_bootstrap.csv", paired)
dump("learning.csv", learning)
dump("circuits.csv", circuit_rows)
dump("workload_families.csv", family_rows)
partition_rows = []
for folder in ("partition_assessment", "partition_fast_repeat"):
    raw = read(ROOT / "reference" / folder / "summary.csv").decode()
    rows = list(csv.DictReader(raw.splitlines()))
    for row in rows:
        partition_rows.append(dict(experiment=folder, **row))
dump("partition_runs.csv", partition_rows)
groups = defaultdict(list)
for r in partition_rows:
    if r["experiment"] == "partition_assessment":
        groups[(r["partitioner"], r["cost_ns"])].append(r)
partition_summary = []
for (method, cost), rows in groups.items():
    rec = dict(partitioner=method, cost_ns=cost, seeds=len(rows))
    for field in (
        "miss_rate",
        "completed_fraction",
        "latency_ns",
        "reward",
        "avg_boundary_qubit_transfers",
        "avg_num_subjobs",
        "avg_partitioning_pipeline_time_ms",
    ):
        a = np.array([float(r[field]) for r in rows])
        rec[field + "_mean"] = float(a.mean())
        rec[field + "_sd"] = float(a.std(ddof=1))
    partition_summary.append(rec)
dump("partition_summary.csv", partition_summary)
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
print(
    f"Exported {len(metrics)} evaluations, {len(paired)} paired comparisons, {len(partition_rows)} partition runs."
)
print("Missing results remain absent; see the output coverage.csv.")
