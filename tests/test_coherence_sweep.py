"""Coherence objective arithmetic and the shared end-to-end sweep protocol."""

import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

from omusa.coherence import execution_metrics, record_execution
from omusa.environment_quantum import Environment
from omusa.job import Job, SubJob
from omusa.simulation import build_heuristic_action

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
train = importlib.import_module("train_omusa_categorical")
sweep = importlib.import_module("run_omusa_categorical_sweep")


def record(sid, start, finish, qubits, lifetimes=None):
    sj = SubJob(
        0,
        0,
        sid,
        qubits_used=qubits,
        start_time=start,
        finish_time=finish,
        estimated_exec_time=finish - start,
        qubit_lifetimes=lifetimes,
    )
    stats = {}
    record_execution(stats, sj, Environment._relative_execution_profile(sj))
    return stats["_coherence_executions"][sid]


def test_stalls_are_per_qubit_unions_excluding_initial_and_final_idle():
    # q0: [100,110] U [105,115] U [125,130], hence 10 idle ns.
    # q1: [100,110] U [130,140], hence 20 idle ns.
    # q2 initializes late, executes once and retires: zero stall.
    records = [
        record(0, 100, 110, [0, 1]),
        record(1, 105, 115, [0]),
        record(2, 120, 140, [0, 1, 2], {0: [5, 10], 1: [10, 20], 2: [10, 15]}),
    ]
    m = execution_metrics(list(reversed(records)))
    assert m["qubit_stalls_ns"] == {"0": 10, "1": 20, "2": 0}
    assert m["qubit_stall_time_ns"] == 30
    assert m["mean_qubit_stall_ns"] == 10
    assert m["max_qubit_stall_ns"] == 20
    assert (m["start_time"], m["finish_time"]) == (100, 140)


def test_completion_reward_ignores_arrival_and_deadline_but_penalizes_both_terms():
    env = Environment(
        train.make_config(100, objective="coherence"), seed=6001, training_mode=False
    )
    env.reset(no_new_jobs=True)
    stats = dict(
        arrival_time=0,
        start_time=100,
        finish_time=200,
        ideal_latency=100,
        mean_qubit_stall_ns=0,
        deadline=300,
        owner=None,
        is_hrt=False,
    )
    env._job_stats = {0: stats}
    base = env._compute_completion_reward(0)
    assert base == 0.5
    stats.update(arrival_time=-10000, deadline=150)
    assert env._compute_completion_reward(0) == base
    assert env.deadline_misses_be == 1
    stats["finish_time"] = 300
    assert env._compute_completion_reward(0) < base
    stats["finish_time"] = 200
    previous = base
    for stall in (1, 100, 10000, 1000000):
        stats["mean_qubit_stall_ns"] = stall
        current = env._compute_completion_reward(0)
        assert current < previous
        previous = current
    assert env._compute_dropped_job_penalty({0}) < current


def test_same_protocol_and_physics_for_all_configurations(tmp_path):
    args = sweep.parser("coherence").parse_args(["--out", str(tmp_path)])
    plan = sweep.build_plan(args)
    assert len(plan) == 49
    assert sweep.corpus_sizes(args) == (456, 7296)
    for stage in plan[1:]:
        cmd = stage["command"]
        assert cmd[cmd.index("--objective") + 1] == "coherence"
        assert cmd[cmd.index("--stall-weight") + 1] == "0.5"
    for mesh in train.MESHES:
        for cost in train.COSTS:
            old = vars(train.make_config(cost, mesh, "scaled"))
            new = vars(train.make_config(cost, mesh, "scaled", "coherence"))
            changed = {k for k in old if old[k] != new[k]}
            assert changed == {
                "reward_mode",
                "latency_reward_uses_response_time",
                "reward_w_deadline",
                "reward_w_stall",
            }
            assert new["reward_w_latency"] == new["reward_w_stall"] == 0.5


@pytest.mark.parametrize("value", ["nan", "inf", "-0.1", "1.1"])
def test_invalid_stall_weight_is_rejected(value):
    with pytest.raises(SystemExit):
        sweep.parser("coherence").parse_args(
            ["--out", "/tmp/unused", "--stall-weight", value]
        )


def run_chain(
    cost,
    split,
    training_mode=False,
    scheduling_period=20000,
    defer_child_first_period=False,
):
    c = train.make_config(cost, objective="coherence")
    c.scheduling_period = scheduling_period
    env = Environment(c, seed=6001, training_mode=training_mode)
    env.reset(no_new_jobs=True)
    env.new_jobs_arrival = lambda *args, **kwargs: None
    job = Job(0, 2, 2, 20, 2, [(0, 1)])
    specs = [
        dict(
            subjob_id=i,
            num_qubits_used=2,
            qubits_used=[0, 1],
            topological_rank=i,
            comm_edges_out=0 if i else 1,
            estimated_exec_time=10,
            predecessors=[0] if i else [],
            successors=[] if i else [1],
            shared_qubits_out={} if i else {1: 2},
            transferred_qubits_out={} if i else {1: [0, 1]},
            is_last=bool(i),
        )
        for i in range(2)
    ]
    env._new_quantum_job_arrival(0, generated_job=(job, specs), absolute_deadline=1e6)

    class FixedPolicy:
        def select_core(self, env, index, *args):
            if (
                defer_child_first_period
                and env.rq[index].subjob_id == 1
                and env.current_time <= scheduling_period
            ):
                return None
            return int(split and env.rq[index].subjob_id == 1)

    env.categorical_core_policy = FixedPolicy()
    total = 0
    for _ in range(10):
        total += env.step(build_heuristic_action(env, c, "EDF"))[2]
        if not env.rq:
            break
    stats = next(iter(env._job_stats.values()))
    assert stats["completed"]
    return stats, total


def test_real_communication_cost_increases_execution_stalls_and_reduces_reward():
    local, local_reward = run_chain(100, False)
    assert local["execution_duration_ns"] == 20
    assert local["qubit_stall_time_ns"] == 0
    low, low_reward = run_chain(100, True)
    high, high_reward = run_chain(5000, True)
    assert low["execution_duration_ns"] == 220
    assert low["qubit_stall_time_ns"] == 400  # two qubits, each waits 200 ns
    assert high["execution_duration_ns"] == 10020
    assert high["qubit_stall_time_ns"] == 20000
    assert local_reward > low_reward > high_reward
    # Accounting works without schedule_history, including metadata cleanup.
    trained, trained_reward = run_chain(5000, True, training_mode=True)
    assert trained_reward == high_reward
    assert trained["qubit_stalls_ns"] == high["qubit_stalls_ns"]


def test_stalls_survive_predecessor_removal_across_scheduling_periods():
    stats, reward = run_chain(
        100, True, scheduling_period=5000, defer_child_first_period=True
    )
    assert stats["execution_duration_ns"] == 5210
    assert stats["qubit_stall_time_ns"] == 10380
    assert reward == pytest.approx(0.5 * 20 / 5210 - 0.5 * 5190 / 5210)


def test_completed_metrics_do_not_average_batch_means(monkeypatch):
    def fake_episode(env, c, pop, ids, seed, **kwargs):
        values = [10] if ids[0] == 0 else [100, 200]
        details = [
            dict(
                completed=True,
                latency_ns=v,
                **{key: v for key in train.COHERENCE_METRICS},
            )
            for v in values
        ]
        details += [dict(completed=False) for _ in range(len(ids) - len(values))]
        return (
            dict(
                reward=0,
                latency_ns=np.mean(values),
                **{key: np.mean(values) for key in train.COHERENCE_METRICS},
            ),
            [],
            details,
        )

    monkeypatch.setattr(train, "episode", fake_episode)
    metrics, _, _ = train.evaluate(
        None, None, list(range(5)), None, 0, n=5, batch_jobs=3
    )
    assert metrics["execution_duration_ns"] == pytest.approx(310 / 3)
    assert metrics["mean_qubit_stall_ns"] == pytest.approx(310 / 3)
