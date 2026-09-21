import pickle
from types import SimpleNamespace

import pytest
import numpy as np

from omusa.dehaini_sa import DehainiSAFastPolicy, NAME
from omusa.mesh_topology import MeshTopology
from test_quantum_parallelism import _minimal_environment


def test_sa_improves_parent_deadline_count_and_budget_is_per_event():
    env = _minimal_environment(1, [1, 1, 1])
    env.current_time = 100
    for i, (sj, duration) in enumerate(zip(env.rq, [9, 2, 2])):
        sj.job_instance_id = i
        sj.estimated_exec_time = duration
        sj.absolute_deadline = sj.relative_deadline = 10
    policy = DehainiSAFastPolicy(seed=7)
    candidates = [0, 1, 2]
    projection = policy._projection(env, candidates)
    initial = policy._decode(env, [[]], 0, candidates, dict.fromkeys(candidates, 0))
    assert policy._score(env, initial, projection) == 1
    choice = policy.select(env, [[]], 0)
    assert choice.rq_index in (1, 2)
    best = [choice, *policy._plan]
    assert policy._score(env, best, projection) == 2.1
    count = policy.neighbor_evaluations
    assert 1 <= count <= 64
    policy.select(env, [[]], 0)
    assert policy.neighbor_evaluations == count


def test_score_counts_parent_once_and_includes_unready_sibling_path():
    env = _minimal_environment(10, [1, 1, 1])
    env.current_time = 5
    for sj in env.rq:
        sj.arrival_time = 100
        sj.absolute_deadline = 120
    env.current_time = 100
    env.rq[0].children = [2]
    env.rq[2].dependencies = [0]
    env.rq[2].estimated_exec_time = 100
    policy = DehainiSAFastPolicy()
    projection = policy._projection(env, [0, 1])
    placements = policy._decode(env, [[]], 100, [0, 1], {0: 0, 1: 0})
    assert policy._score(env, placements, projection) == 0
    env.rq[2].estimated_exec_time = 5
    assert policy._score(env, placements, projection) == 1.05


def test_filters_future_unready_committed_and_search_does_not_mutate():
    env = _minimal_environment(10, [1, 1, 1, 1])
    env.rq[0].arrival_time = 100
    env.rq[1].dependencies = [0]
    env.rq[2].qcore_id, env.rq[2].start_time, env.rq[2].finish_time = 0, 0, 10
    before = pickle.dumps(env.rq)
    assert DehainiSAFastPolicy().select(env, [[]], 0).rq_index == 3
    assert pickle.dumps(env.rq) == before


def test_joint_predictions_preserve_mesh_contention_and_rollback():
    env = _minimal_environment(10, [1, 1, 1])
    env.num_qcores = 2
    env.effective_capacities = [10, 10]
    env.current_time = 100
    env.mesh = MeshTopology(1, 2, 1, 5)
    env.mesh.set_failure_mode(True, success_prob=0.8, rng=np.random.default_rng(42))
    parent = env.rq[0]
    parent.qcore_id, parent.start_time, parent.finish_time = 0, 0, 10
    parent.children = [1, 2]
    parent.shared_qubits_out = {1: 1, 2: 1}
    env.rq[1].dependencies = env.rq[2].dependencies = [0]
    reservations = [[], []]
    before = pickle.dumps((env.rq, env.mesh, reservations))
    policy = DehainiSAFastPolicy()
    placements = policy._decode(env, reservations, 0, [1, 2], {1: 1, 2: 1})
    assert len(placements) == 2
    assert placements[1].finish >= placements[0].finish + 5
    assert pickle.dumps((env.rq, env.mesh, reservations)) == before


def test_real_step_uses_predictions_and_releases_retention():
    env = _minimal_environment(1, [1, 1, 1])
    env.scheduling_period = 5
    env.rq[0].children = [1]
    env.rq[0].transferred_qubits_out = {1: [0]}
    env.rq[1].qubits_used = [0]
    env.rq[1].dependencies = [0]
    env.imminents = {0, 2}
    policy = DehainiSAFastPolicy(seed=3)
    jobs = list(env.rq)
    for _ in range(10):
        env.step(policy.build_action(env))
        if not env.rq:
            break
    assert not env.rq
    assert jobs[1].start_time >= jobs[0].finish_time
    assert all(sj.finish_time is not None for sj in jobs)
    assert not env.qcore_retained[0]


def test_blocked_window_does_not_starve_feasible_later_candidate():
    env = _minimal_environment(1, [2] * 8 + [1])
    assert DehainiSAFastPolicy().select(env, [[]], 0).rq_index == 8


def test_config_validates_search_limits():
    policy = DehainiSAFastPolicy(SimpleNamespace(dehaini_sa_max_neighbor_evaluations=0))
    assert policy.max_neighbor_evaluations == 0
    with pytest.raises(ValueError):
        DehainiSAFastPolicy(SimpleNamespace(dehaini_sa_candidate_window=0))


def test_custom_neighbor_cap_and_reproducible_local_rng():
    env = _minimal_environment(1, [1, 1, 1])
    env.current_time = 100
    config = SimpleNamespace(dehaini_sa_max_neighbor_evaluations=2)
    policies = [DehainiSAFastPolicy(config, seed=17) for _ in range(2)]
    choices = [p.select(env, [[]], 0) for p in policies]
    assert choices[0] == choices[1]
    assert all(p.neighbor_evaluations == 2 for p in policies)
