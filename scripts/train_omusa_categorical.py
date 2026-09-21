#!/usr/bin/env python3
"""Controlled QGEN categorical PPO training; no guide in optimization.

The population is generated once from disjoint RNG streams and saved as an
experiment artifact, not the old 120-template training cache. Final test data
is never used for gradient updates or checkpoint selection.
"""

from __future__ import annotations
import argparse, copy, hashlib, json, math, pickle, time
from pathlib import Path
import numpy as np
import torch
import yaml
from omusa.utils import Config
from omusa.environment_quantum import Environment
from omusa.categorical import CategoricalActorCritic, CorePolicy, ppo_update
from omusa.guided_exploration import build_omusa_guided_action
from omusa.simulation import build_heuristic_action
from omusa.osdqc import OSDQCSchedulingPolicy
from omusa.dehaini_sa import DehainiSAFastPolicy
from omusa.cloudqc_bridge import CloudQCSchedulingBridge
from omusa.kaur import KaurSchedulingPolicy

MESHES = ("3x3", "4x4", "6x6", "8x8")
COSTS = (100, 500, 1000, 5000)
ROOT = Path(__file__).resolve().parents[1]

COHERENCE_METRICS = (
    "execution_duration_ns",
    "response_time_ns",
    "qubit_stall_time_ns",
    "mean_qubit_stall_ns",
    "max_qubit_stall_ns",
    "execution_reward_component",
    "stall_reward_component",
    "intercore_comm_time_ns",
)


def stall_weight(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("Stall weight must be in [0, 1]")
    return value


def add_objective_arguments(parser, default="latency"):
    parser.add_argument(
        "--objective",
        choices=("latency", "coherence", "deadline_misses", "response_time"),
        default=default,
    )
    parser.add_argument(
        "--stall-weight",
        type=stall_weight,
        default=0.5,
        help="Coherence stall weight; execution weight is 1 minus this (default: 0.5)",
    )
    parser.add_argument(
        "--response-timeout-ns",
        type=int,
        default=8000000,
        help="Response-time-only per-job timeout (default: 8000000 ns); 0 disables timeouts and fails on an undrained episode",
    )


def load_factor(mesh, load_mode):
    rows, cols = map(int, mesh.split("x"))
    return rows * cols / 9 if load_mode == "scaled" else 1.0


def workload_size(base, mesh, load_mode):
    return math.ceil(base * load_factor(mesh, load_mode))


def make_config(
    cost,
    mesh="3x3",
    load_mode="fixed",
    objective="latency",
    stall_weight=0.5,
    response_timeout_ns=8000000,
):
    if cost not in COSTS or mesh not in MESHES or load_mode not in ("fixed", "scaled"):
        raise ValueError("Unsupported cost, mesh or load mode")
    c = yaml.safe_load(
        (ROOT / "configs/experiments/omusa_categorical.yaml").read_text()
    )["config"]
    rows, cols = map(int, mesh.split("x"))
    c.update(
        teledata_cost=cost,
        mesh_rows=rows,
        mesh_cols=cols,
        num_qcores=rows * cols,
        num_sas=rows * cols,
    )
    factor = load_factor(mesh, load_mode)
    c["arrival_rate_multiplier"] *= factor
    for key in ("max_active_jobs", "max_ready_queue_size"):
        c[key] = math.ceil(c[key] * factor)
    if objective not in ("latency", "coherence", "deadline_misses", "response_time"):
        raise ValueError("Unsupported objective")
    if not math.isfinite(stall_weight) or not 0 <= stall_weight <= 1:
        raise ValueError("Stall weight must be in [0, 1]")
    if objective == "coherence":
        c.update(
            reward_mode="coherence",
            latency_reward_uses_response_time=False,
            reward_w_latency=1.0 - stall_weight,
            reward_w_deadline=0.0,
            reward_w_stall=stall_weight,
        )
    elif objective == "deadline_misses":
        c.update(
            reward_mode="deadline_misses",
            latency_reward_uses_response_time=False,
            reward_w_latency=0.0,
            reward_w_deadline=1.0,
            reward_w_stall=0.0,
            dropped_job_penalty=-1.0,
            rejected_job_penalty=-1.0,
            hrt_miss_penalty=0.0,
            enable_balancing_reward=False,
        )
    elif objective == "response_time":
        if not math.isfinite(response_timeout_ns) or response_timeout_ns < 0:
            raise ValueError("Response timeout must be nonnegative and finite")
        c.update(
            reward_mode="response_time",
            latency_reward_uses_response_time=True,
            response_time_reward_scale_ns=20000.0,
            response_timeout_ns=float(response_timeout_ns),
            dropped_job_penalty=-response_timeout_ns / 20000.0,
            rejected_job_penalty=-response_timeout_ns / 20000.0,
            reward_w_latency=1.0,
            reward_w_deadline=0.0,
            reward_w_stall=0.0,
            drop_incomplete_jobs_after_deadline=False,
            hrt_miss_penalty=0.0,
            enable_balancing_reward=False,
        )
    return Config(**c)


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def fingerprint(pair):
    # Circuit topology, timing and physical qubits; no generator Job ID.
    return hashlib.sha256(pickle.dumps(pair[1], protocol=4)).hexdigest()


def population(env, n, seed, excluded):
    gen = env.circuit_gen
    gen.rng = np.random.default_rng(seed)
    out = []
    seen = set(excluded)
    tries = 0
    while len(out) < n:
        pair = gen.generate_circuit()
        h = fingerprint(pair)
        tries += 1
        if h in seen:
            continue
        seen.add(h)
        out.append(pair)
        if len(out) % 250 == 0:
            print(
                f"population seed={seed} unique={len(out)}/{n} draws={tries}",
                flush=True,
            )
    return out, seen - set(excluded)


def episode(env, c, pop, ids, seed, model=None, stochastic=False, baseline=None):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    env.next_job_instance_id = 0
    env.reset(no_new_jobs=True)
    env.new_jobs_arrival = lambda *args, **kwargs: None
    env.categorical_core_policy = (
        CorePolicy(model, stochastic) if model is not None else None
    )
    env.kaur_policy = KaurSchedulingPolicy(c) if baseline == "KAUR_COMMON" else None
    cloud = CloudQCSchedulingBridge(c) if baseline == "CloudQC" else None
    env.osdqc_policy = (
        OSDQCSchedulingPolicy(baseline)
        if baseline and baseline.startswith("OSDQC")
        else None
    )
    if baseline == "DEHAINI_SA_FAST":
        env.osdqc_policy = DehainiSAFastPolicy(c, seed=seed)
    env.use_sa_assignement_heuristic = baseline in ("EDF", "SJF", "FCFS")
    job_rewards = {}
    original = Environment._compute_completion_reward

    def completion(jid):
        r = original(env, jid)
        job_rewards[jid] = r
        return r

    env._compute_completion_reward = completion
    # Match the production Pareto arrival law, finite offered batch then drain.
    arrivals = np.r_[0.0, np.cumsum(rng.pareto(c.alpha, len(ids) - 1) * env.scale)]
    cursor = 0
    reward = 0.0
    step_rewards = []
    max_steps = 400
    if c.reward_mode == "response_time" and c.response_timeout_ns:
        # Allow even the last offered arrival its full per-job observation window.
        max_steps = max(
            max_steps,
            math.ceil((arrivals[-1] + c.response_timeout_ns) / env.scheduling_period)
            + 1,
        )
    for step in range(max_steps):
        while cursor < len(ids) and arrivals[cursor] <= env.current_time:
            env._new_quantum_job_arrival(
                float(arrivals[cursor]), generated_job=copy.deepcopy(pop[ids[cursor]])
            )
            cursor += 1
        env.sort_ready_queue()
        if cloud is not None:
            action = cloud.build_action(env)
        elif baseline in ("LocalityGuide", "BootstrapGuide"):
            gc = copy.copy(c)
            gc.guided_exploration_policy = (
                "locality"
                if baseline == "LocalityGuide"
                else "cost_aware_earliest_finish"
            )
            action = build_omusa_guided_action(env, gc)
        else:
            action = build_heuristic_action(
                env,
                c,
                baseline if baseline in ("random", "EDF", "SJF", "FCFS") else "EDF",
            )
        _, _, r, *_ = env.step(action)
        reward += r
        step_rewards.append((env.current_time, r))
        if cursor == len(ids) and not env.rq:
            break
    else:
        raise RuntimeError("Episode did not drain")
    stats = list(env._job_stats.values())
    completed = [s for s in stats if s.get("completed")]
    if c.reward_mode == "response_time":
        accounted = len(completed) + sum(
            s.get("response_timed_out", False) for s in stats
        )
        if len(stats) != len(ids) or accounted != len(ids):
            raise RuntimeError(
                "Every offered job must complete or have an explicit response timeout"
            )
    cores = {jid: set() for jid in env._job_stats}
    for h in env.schedule_history:
        cores[h["job_instance_id"]].add(h["qcore_id"])
    metrics = dict(
        reward=reward / len(ids),
        miss_rate=1
        - sum(s["completed"] and s["finish_time"] <= s["deadline"] for s in stats)
        / len(ids),
        latency_ns=(
            float(np.mean([s["finish_time"] - s["arrival_time"] for s in completed]))
            if completed
            else 0.0
        ),
        completed_fraction=len(completed) / len(ids),
        communications_per_job=sum(s["cross_core_count"] for s in stats) / len(ids),
        cores_per_job=sum(map(len, cores.values())) / len(ids),
    )
    details = []
    for jid, s in env._job_stats.items():
        jr = job_rewards.get(jid, env._dropped_job_penalty)
        details.append(
            dict(
                job=jid,
                corpus_index=int(ids[len(details)]),
                reward=jr,
                completed=s["completed"],
                latency_ns=(
                    s["finish_time"] - s["arrival_time"] if s["completed"] else None
                ),
                communications=s["cross_core_count"],
                cores=sorted(map(int, cores[jid])),
                placements=[
                    dict(
                        subjob=int(h["subjob_id"]),
                        core=int(h["qcore_id"]),
                        start=float(h["start_time"]),
                        finish=float(h["finish_time"]),
                    )
                    for h in env.schedule_history
                    if h["job_instance_id"] == jid
                ],
            )
        )
        if c.reward_mode in ("deadline_misses", "response_time"):
            details[-1].update(
                deadline_ns=s["deadline"],
                deadline_met=bool(s["completed"] and s["finish_time"] <= s["deadline"]),
            )
        if c.reward_mode in ("coherence", "deadline_misses", "response_time"):
            detail = details[-1]
            detail.update({key: None for key in COHERENCE_METRICS})
            detail.update(
                arrival_time_ns=s["arrival_time"],
                start_time_ns=s["start_time"],
                finish_time_ns=s["finish_time"] if s["completed"] else None,
                participating_qubits=s.get("participating_qubits"),
                qubit_stalls_ns=s.get("qubit_stalls_ns"),
            )
            if s["completed"]:
                detail.update(
                    {
                        key: s[key]
                        for key in COHERENCE_METRICS
                        if key not in ("response_time_ns", "intercore_comm_time_ns")
                    }
                )
                detail["response_time_ns"] = s["finish_time"] - s["arrival_time"]
                detail["intercore_comm_time_ns"] = s["intercore_comm_time"]
                # Keep response time and active execution explicitly separate.
                detail["latency_ns"] = (
                    detail["response_time_ns"]
                    if c.reward_mode == "response_time"
                    else s["execution_duration_ns"]
                )
        if c.reward_mode == "response_time":
            details[-1].update(
                timed_out=bool(s.get("response_timed_out", False)),
                penalized_response_time_ns=(
                    s["finish_time"] - s["arrival_time"]
                    if s["completed"]
                    else c.response_timeout_ns
                ),
            )
    if c.reward_mode in ("coherence", "deadline_misses", "response_time"):
        for key in COHERENCE_METRICS:
            values = [d[key] for d in details if d["completed"]]
            metrics[key] = float(np.mean(values)) if values else 0.0
        metrics["latency_ns"] = metrics[
            (
                "response_time_ns"
                if c.reward_mode == "response_time"
                else "execution_duration_ns"
            )
        ]
    if c.reward_mode == "response_time":
        metrics["timeout_rate"] = sum(d["timed_out"] for d in details) / len(ids)
        metrics["penalized_response_time_ns"] = float(
            np.mean([d["penalized_response_time_ns"] for d in details])
        )
    records = env.categorical_core_policy.records if model is not None else []
    for record in records:
        # Undiscounted global reward-to-go: includes effects on other Jobs.
        record["return"] = sum(r for t, r in step_rewards if t >= record["time"]) / len(
            ids
        )
    return metrics, records, details


def evaluate(
    env, c, pop, model, seed, n=64, baseline=None, batch_jobs=8, retain_features=True
):
    metrics = []
    weights = []
    details = []
    records = []
    for offset in range(0, min(n, len(pop)), batch_jobs):
        m, r, d = episode(
            env,
            c,
            pop,
            list(range(offset, min(offset + batch_jobs, n, len(pop)))),
            seed + offset,
            model=model,
            baseline=baseline,
        )
        metrics.append(m)
        weights.append(len(d))
        details.extend(d)
        if not retain_features:
            r = [
                {k: v for k, v in record.items() if k not in ("x", "mask")}
                for record in r
            ]
        records.extend(r)
    aggregate = {
        k: float(np.average([m[k] for m in metrics], weights=weights))
        for k in metrics[0]
    }
    latencies = [d["latency_ns"] for d in details if d["completed"]]
    aggregate["latency_ns"] = float(np.mean(latencies)) if latencies else 0.0
    # Completed-job quantities must be weighted by completions, not offered
    # batch sizes (especially when drops differ between arrival streams).
    for key in COHERENCE_METRICS:
        if key in aggregate:
            values = [d[key] for d in details if d["completed"]]
            aggregate[key] = float(np.mean(values)) if values else 0.0
    return aggregate, details, records


def main():
    p = argparse.ArgumentParser()
    add_objective_arguments(p)
    p.add_argument("--learn-priority", action="store_true")
    p.add_argument("--paired", type=int, default=1)
    p.add_argument("--cost", type=int, choices=COSTS, required=True)
    p.add_argument("--mesh", choices=MESHES, default="3x3")
    p.add_argument("--load-mode", choices=["fixed", "scaled"], default="fixed")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--batch-jobs", type=int, default=8)
    p.add_argument("--validation-jobs", type=int, default=64)
    p.add_argument("--validation-population-size", type=int, default=256)
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--seed", type=int, default=6001)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--population", type=Path, default=Path("runs/omusa_categorical_population.pkl")
    )
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--episodes-per-update", type=int, default=8)
    p.add_argument("--test-jobs", type=int, default=256)
    from omusa.partitioners.gate_dag import METHODS

    p.add_argument("--partitioner", choices=METHODS, default="OMUSA")
    a = p.parse_args()
    if (
        min(
            a.updates,
            a.paired,
            a.episodes_per_update,
            a.batch_jobs,
            a.validation_jobs,
            a.test_jobs,
        )
        < 1
    ):
        p.error("Counts must be positive")
    if a.resume and a.eval_only:
        p.error("--resume cannot be combined with --eval-only")
    if not 0 <= a.seed < 2**32:
        p.error("--seed must be in [0, 2**32)")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    c = make_config(
        a.cost, a.mesh, a.load_mode, a.objective, a.stall_weight, a.response_timeout_ns
    )
    if a.partitioner != "OMUSA":
        c.partitioner = a.partitioner
    env = Environment(c, seed=a.seed, training_mode=False)
    if a.population.exists():
        with a.population.open("rb") as f:
            pop = pickle.load(f)
    else:
        pop = {}
        seen = set()
        manifest = {}
        for name, n, seed in [
            ("train", 2000, 61001),
            ("validation", a.validation_population_size, 71001),
            ("test", 512, 81001),
        ]:
            pop[name], hashes = population(env, n, seed, seen)
            if a.partitioner != "OMUSA":
                for _, specs in pop[name]:
                    specs[0]["assessment_partitioner"] = a.partitioner
            seen.update(hashes)
            manifest[name] = dict(seed=seed, count=n, fingerprints=sorted(hashes))
        a.population.parent.mkdir(parents=True, exist_ok=True)
        with a.population.open("wb") as f:
            pickle.dump(pop, f)
        a.population.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    if len(pop["validation"]) < a.validation_jobs or len(pop["train"]) < a.batch_jobs:
        p.error("Population is smaller than the requested training/validation workload")
    for pairs in pop.values():
        for _, specs in pairs:
            label = specs[0].get("assessment_partitioner", "OMUSA")
            if label != a.partitioner:
                p.error("Population partitioner does not match --partitioner")
    split_hashes = [
        {fingerprint(pair) for pair in pop[name]}
        for name in ("train", "validation", "test")
    ]
    if any(split_hashes[i] & split_hashes[j] for i in range(3) for j in range(i)):
        p.error("QGEN population splits overlap")
    signature = dict(
        training_seed=a.seed,
        checkpoint_selection_version=2,
        config=vars(c),
        learn_priority=a.learn_priority,
        paired=a.paired,
        episodes_per_update=a.episodes_per_update,
        batch_jobs=a.batch_jobs,
        validation_jobs=a.validation_jobs,
        population_sha256=hashlib.sha256(a.population.read_bytes()).hexdigest(),
        checkpoint_sha256=(
            hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
            if a.checkpoint
            else None
        ),
    )
    resume_path = a.out / "resume.pt"
    if not a.resume and not a.eval_only and resume_path.exists():
        p.error("Output already contains a training run; use --resume or a new --out")
    model = CategoricalActorCritic(learn_priority=a.learn_priority)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    if a.checkpoint:
        model.load_state_dict(torch.load(a.checkpoint, weights_only=True), strict=False)
    initial = torch.cat(
        [p.detach().flatten() for p in model.actor.parameters()]
    ).clone()
    rows = []
    rng = np.random.default_rng(a.seed)
    best = -float("inf")
    best_state = None
    best_update = None
    first_update = 1
    if a.resume and resume_path.exists():
        saved = torch.load(resume_path, weights_only=False)
        if saved["signature"] != signature:
            p.error("Resume configuration or population differs from the saved run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        rows, best, best_state, initial = (
            saved["rows"],
            saved["best"],
            saved["best_state"],
            saved["initial"],
        )
        first_update = saved["update"] + 1
        best_update = saved["best_update"]
        if a.updates < saved["update"]:
            p.error("Requested updates are fewer than already completed")
        if best_state is not None:
            atomic_save(best_state, a.out / "best.pth")
        print(f"RESUME at update {first_update}", flush=True)
    (a.out / "resolved_config.json").write_text(json.dumps(vars(c), indent=2))
    (a.out / "training_config.json").write_text(
        json.dumps(dict(signature, updates=a.updates), indent=2)
    )
    if not a.eval_only:
        if first_update == 1:
            val, _, _ = evaluate(
                env,
                c,
                pop["validation"],
                model,
                71002,
                n=a.validation_jobs,
                batch_jobs=a.batch_jobs,
                retain_features=False,
            )
            print("INITIAL", val, flush=True)
            rows.append(dict(update=0, validation=val))
            atomic_save(model.state_dict(), a.out / "initial.pth")
            best = val["reward"]
            best_state = copy.deepcopy(model.state_dict())
            best_update = 0
            atomic_save(best_state, a.out / "best.pth")
        for update in range(first_update, a.updates + 1):
            metrics = []
            records = []
            start = time.monotonic()
            for _ in range(a.episodes_per_update):
                ids = rng.choice(
                    len(pop["train"]), a.batch_jobs, replace=False
                ).tolist()
                seed = int(rng.integers(1, 2**30))
                group = []
                for replica in range(a.paired):
                    m, r, _ = episode(env, c, pop["train"], ids, seed, model, True)
                    metrics.append(m)
                    group.append((m, r))
                for m, r in group:
                    if a.paired > 1:
                        baseline = (
                            sum(mm["reward"] for mm, _ in group) - m["reward"]
                        ) / (a.paired - 1)
                        for record in r:
                            record["advantage"] = m["reward"] - baseline
                    records.extend(r)
            losses = ppo_update(model, optimizer, records)
            row = dict(
                update=update,
                train={k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]},
                **losses,
                seconds=time.monotonic() - start,
            )
            if update % 10 == 0 or update == a.updates:
                val, _, _ = evaluate(
                    env,
                    c,
                    pop["validation"],
                    model,
                    71002,
                    n=a.validation_jobs,
                    batch_jobs=a.batch_jobs,
                    retain_features=False,
                )
                row["validation"] = val
                if val["reward"] > best:
                    best = val["reward"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_update = update
            rows.append(row)
            print(json.dumps(row), flush=True)
            # Commit RNG, optimizer, weights and metrics together at the update boundary.
            atomic_save(
                dict(
                    signature=signature,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    numpy_rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),
                    rows=rows,
                    update=update,
                    best=best,
                    best_state=best_state,
                    best_update=best_update,
                    initial=initial,
                ),
                resume_path,
            )
            (a.out / "learning.json").write_text(json.dumps(rows, indent=2))
            atomic_save(model.state_dict(), a.out / "last.pth")
            if best_state is not None:
                atomic_save(best_state, a.out / "best.pth")
        delta = float(
            torch.linalg.vector_norm(
                torch.cat([p.detach().flatten() for p in model.actor.parameters()])
                - initial
            )
        )
        (a.out / "parameter_delta.json").write_text(
            json.dumps(dict(actor_l2_change=delta))
        )
        (a.out / "selection.json").write_text(
            json.dumps(
                dict(
                    best_update=best_update,
                    best_validation_reward=best,
                    training_seed=a.seed,
                    evaluated_updates=[r["update"] for r in rows if "validation" in r],
                ),
                indent=2,
            )
        )
        (a.out / "learning.json").write_text(json.dumps(rows, indent=2))
        atomic_save(model.state_dict(), a.out / "last.pth")
        model.load_state_dict(torch.load(a.out / "best.pth", weights_only=True))
    if a.skip_test:
        return
    final = {}
    detail = {}
    for name in [
        "OMUSA",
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
        m, d, r = evaluate(
            env,
            c,
            pop["test"],
            model if name == "OMUSA" else None,
            81002,
            n=a.test_jobs,
            baseline=None if name == "OMUSA" else name,
            batch_jobs=a.batch_jobs,
            retain_features=False,
        )
        final[name] = m
        detail[name] = d
        print("TEST", name, json.dumps(m), flush=True)
    (a.out / "test.json").write_text(json.dumps(final, indent=2))
    (a.out / "test_jobs.json").write_text(json.dumps(detail, indent=2))
    (a.out / "resolved_config.json").write_text(json.dumps(vars(c), indent=2))


if __name__ == "__main__":
    main()
