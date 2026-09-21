"""Protocol checks for the categorical multi-mesh training/test sweep."""

import importlib
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
train = importlib.import_module("train_omusa_categorical")
sweep = importlib.import_module("run_omusa_categorical_sweep")
eval_script = importlib.import_module("evaluate_omusa_categorical")


@pytest.mark.parametrize("mesh", train.MESHES)
@pytest.mark.parametrize("cost", train.COSTS)
def test_scaled_physical_configuration(mesh, cost):
    c = train.make_config(cost, mesh, "scaled")
    n = int(mesh.split("x")[0]) ** 2
    assert (c.mesh_rows, c.mesh_cols, c.num_qcores, c.num_sas) == (
        int(math.sqrt(n)),
        int(math.sqrt(n)),
        n,
        n,
    )
    assert c.teledata_cost == cost
    assert c.arrival_rate_multiplier / n == pytest.approx(3 / 9)
    assert c.max_active_jobs == 3 * n
    assert c.max_ready_queue_size == math.ceil(400 * n / 9)
    assert c.qcore_capacity == 32 and c.comm_qubits_per_link == 1
    assert c.guided_exploration_enabled is False
    assert c.circuit_pool_size == 0
    assert c.scheduling_period == 20_000


def option(command, flag):
    return command[command.index(flag) + 1]


def test_sweep_has_all_16_independent_models_and_matching_evaluations(tmp_path):
    args = sweep.parser().parse_args(["--out", str(tmp_path)])
    plan = sweep.build_plan(args)
    assert len(plan) == 49
    assert sweep.corpus_sizes(args) == (456, 7296)
    for mesh in train.MESHES:
        for cost in train.COSTS:
            stages = {
                s["name"].split("/")[-1]: s
                for s in plan
                if s["name"].startswith(f"{mesh}/{cost}ns/")
            }
            assert set(stages) == {"core", "joint", "evaluation"}
            for phase in ("core", "joint", "evaluation"):
                command = stages[phase]["command"]
                assert option(command, "--mesh") == mesh
                assert option(command, "--load-mode") == "scaled"
            assert option(stages["joint"]["command"], "--checkpoint") == str(
                tmp_path / mesh / f"{cost}ns/core/best.pth"
            )
            assert "--learn-priority" in stages["joint"]["command"]
            assert "--learn-priority" not in stages["core"]["command"]
            for phase in ("core", "joint"):
                assert option(stages[phase]["command"], "--cost") == str(cost)
                assert option(stages[phase]["command"], "--batch-jobs") == str(
                    train.workload_size(8, mesh, "scaled")
                )
            evaluation = stages["evaluation"]["command"]
            assert option(evaluation, "--evaluate-cost") == str(cost)
            assert int(option(evaluation, "--test-jobs")) == 32 * int(
                option(evaluation, "--batch-jobs")
            )
            for other in train.COSTS:
                assert (
                    f"{other}={tmp_path / mesh / f'{other}ns/joint/best.pth'}"
                    in evaluation
                )
                train_index = next(
                    i
                    for i, s in enumerate(plan)
                    if s["name"] == f"{mesh}/{other}ns/joint"
                )
                assert train_index < plan.index(stages["evaluation"])


def test_partial_batch_aggregation_is_per_job(monkeypatch):
    def fake_episode(env, c, pop, ids, seed, **kwargs):
        reward = float(np.mean(ids))
        return (
            dict(reward=reward, latency_ns=0),
            [],
            [dict(completed=False) for _ in ids],
        )

    monkeypatch.setattr(train, "episode", fake_episode)
    metrics, details, _ = train.evaluate(
        None, None, list(range(5)), None, 0, n=5, batch_jobs=4
    )
    assert metrics["reward"] == 2
    assert len(details) == 5


def test_bootstrap_handles_partial_batches():
    result = eval_script.bootstrap_difference([0, 0, 0, 0, 10], [0] * 5, batch_jobs=4)
    assert result["mean"] == 2
    assert all(np.isfinite(result["ci95"]))


def test_dehaini_runs_through_shared_aggregation_and_resets_between_baselines():
    from omusa.dehaini_sa import DehainiSAFastPolicy

    config = train.make_config(100)
    env = train.Environment(config, seed=6001, training_mode=False)
    pop, _ = train.population(env, 3, 91001, set())
    metrics, details, _ = train.evaluate(
        env, config, pop, None, 91002, n=3, batch_jobs=2, baseline="DEHAINI_SA_FAST"
    )
    assert isinstance(env.osdqc_policy, DehainiSAFastPolicy)
    assert env.osdqc_policy.decision_count > 0
    assert len(details) == 3
    edf, _, _ = train.evaluate(env, config, pop, None, 91002, n=3, baseline="EDF")
    assert env.osdqc_policy is None
    assert (
        set(metrics)
        == set(edf)
        == {
            "reward",
            "miss_rate",
            "latency_ns",
            "completed_fraction",
            "communications_per_job",
            "cores_per_job",
        }
    )
    assert all(np.isfinite(value) for value in metrics.values())
