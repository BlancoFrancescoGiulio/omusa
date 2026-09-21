import numpy as np
from types import SimpleNamespace

from omusa.guided_exploration import (
    build_omusa_guided_action,
)
from omusa.environment_quantum import Environment
from omusa.job import Job, SubJob
from omusa.mesh_topology import MeshTopology


def _subjob(jid, sid, qubits, **kwargs):
    return SubJob(
        job_instance_id=jid,
        job_id=jid,
        subjob_id=sid,
        topological_rank=kwargs.pop("topological_rank", sid),
        num_qubits_used=len(qubits),
        qubits_used=list(qubits),
        **kwargs,
    )


def _environment(rq, logical_qubits, capacities, mesh=None):
    env = Environment.__new__(Environment)
    env.rq = rq
    env.num_qcores = len(capacities)
    env.effective_capacities = capacities
    env.mesh = mesh
    env.current_time = 0
    env.scheduling_period = 100
    env.teledata_cost = 10
    env.qcore_busy_until = [0.0 for _ in capacities]
    env.qcore_retained = [{} for _ in capacities]
    env._active_jobs = {
        jid: Job(
            job_id=jid,
            num_logical_qubits=num_qubits,
            circuit_depth=1,
            min_latency=1,
            num_subjobs=1,
        )
        for jid, num_qubits in logical_qubits.items()
    }
    return env


def test_small_job_stays_local_while_core_can_run_subjobs_in_parallel():
    env = _environment(
        [
            _subjob(0, 0, [0, 1], estimated_exec_time=100),
            _subjob(0, 1, [2, 3], estimated_exec_time=100),
        ],
        logical_qubits={0: 4},
        capacities=[4, 4],
    )

    action = build_omusa_guided_action(env)

    assert np.argmax(action[0, 1:]) == 0
    assert np.argmax(action[1, 1:]) == 0


def test_warmup_round_robin_balances_jobs_across_cores():
    env = _environment(
        [
            _subjob(0, 0, [0, 1]),
            _subjob(1, 0, [0, 1]),
            _subjob(2, 0, [0, 1]),
        ],
        logical_qubits={0: 2, 1: 2, 2: 2},
        capacities=[4, 4, 4],
    )

    action = build_omusa_guided_action(env)

    assert np.argmax(action[:, 1:], axis=1).tolist() == [0, 1, 2]


def test_edf_round_robin_bootstrap_splits_one_job_without_locality_rule():
    env = _environment(
        [
            _subjob(7, 0, [0, 1], absolute_deadline=30),
            _subjob(7, 1, [2, 3], absolute_deadline=10),
            _subjob(7, 2, [4, 5], absolute_deadline=20),
        ],
        logical_qubits={7: 6},
        capacities=[8, 8, 8],
    )

    action = build_omusa_guided_action(
        env, SimpleNamespace(guided_exploration_policy="edf_round_robin")
    )

    # EDF order is sj1, sj2, sj0; round-robin maps those rows to cores 0,1,2.
    assert np.argmax(action[:, 1:], axis=1).tolist() == [2, 0, 1]


def test_cost_aware_guide_changes_placement_with_teledata_cost():
    parent = _subjob(
        0,
        0,
        [0, 1],
        estimated_exec_time=10,
        finish_time=0,
        qcore_id=0,
        children=[1],
        shared_qubits_out={1: 2},
    )
    child = _subjob(
        0,
        1,
        [0, 1],
        estimated_exec_time=10,
        dependencies=[0],
        relative_deadline=100,
        absolute_deadline=100,
        arrival_time=0,
    )
    env = _environment(
        [parent, child],
        logical_qubits={0: 2},
        capacities=[4, 4],
        mesh=MeshTopology(rows=1, cols=2),
    )
    env.qcore_busy_until = [50.0, 0.0]
    env._orphan_retentions = {}
    config = SimpleNamespace(guided_exploration_policy="cost_aware_earliest_finish")

    env.teledata_cost = 1
    cheap = build_omusa_guided_action(env, config)
    env.teledata_cost = 100
    expensive = build_omusa_guided_action(env, config)

    assert np.argmax(cheap[1, 1:]) == 1
    assert np.argmax(expensive[1, 1:]) == 0


def test_large_job_uses_minimum_nearby_core_group():
    mesh = MeshTopology(rows=1, cols=3)
    env = _environment(
        [
            _subjob(0, 0, [0, 1, 2, 3]),
            _subjob(0, 1, [4, 5, 6, 7]),
        ],
        logical_qubits={0: 8},
        capacities=[4, 4, 4],
        mesh=mesh,
    )

    action = build_omusa_guided_action(env)

    assert np.argmax(action[0, 1:]) == 0
    assert np.argmax(action[1, 1:]) == 1


def test_unscheduled_parent_has_priority_over_its_child():
    parent = _subjob(
        0,
        0,
        [0, 1],
        estimated_exec_time=10,
        children=[1],
        shared_qubits_out={1: 2},
        transferred_qubits_out={1: [0, 1]},
    )
    child = _subjob(
        0,
        1,
        [0, 1],
        estimated_exec_time=50,
        dependencies=[0],
    )
    env = _environment(
        [parent, child],
        logical_qubits={0: 2},
        capacities=[4, 4],
    )

    action = build_omusa_guided_action(env)

    assert action[0, 0] < action[1, 0]


def test_state_v2_is_bounded_and_exposes_the_job_home_core():
    env = Environment.__new__(Environment)
    env.state_encoding_version = 2
    env.max_logical_qubits = 8
    env.num_qcores = 3
    env.max_subjobs_per_job = 20
    env.current_time = 1_000
    env.scheduling_period = 100
    env.rank_mean = 0
    env.rank_std = 1
    env.sort_attr = "absolute_deadline"
    env.effective_capacities = [4, 4, 4]
    env.qcore_busy_until = [10_000, 0, 0]
    env.qcore_retained = [{}, {}, {}]
    env._orphan_retentions = {}
    env.prepend_sa_remaining_time = False
    env.rq = [
        SubJob(
            job_instance_id=1,
            job_id=1,
            subjob_id=0,
            topological_rank=100,
            num_qubits_used=2,
            qubits_used=[0, 1],
            estimated_exec_time=10_000,
            comm_edges_out=100,
            relative_deadline=100,
            absolute_deadline=900,
            arrival_time=-10_000,
        ),
    ]

    state = env.encode_state()

    assert state.shape == (1, 30)
    assert np.abs(state).max() <= 1.0
    home_offset = 10 + env.max_logical_qubits + 3 * env.num_qcores
    assert state[0, home_offset : home_offset + 3].tolist() == [0.0, 1.0, 0.0]


def test_state_v3_distinguishes_identical_subjobs_from_different_jobs():
    env = Environment.__new__(Environment)
    env.state_encoding_version = 3
    env.max_logical_qubits = 8
    env.num_qcores = 3
    env.max_subjobs_per_job = 20
    env.current_time = 0
    env.scheduling_period = 100
    env.rank_mean = 0
    env.rank_std = 1
    env.sort_attr = "absolute_deadline"
    env.effective_capacities = [4, 4, 4]
    env.qcore_busy_until = [0, 0, 0]
    env.qcore_retained = [{}, {}, {}]
    env._orphan_retentions = {}
    env.prepend_sa_remaining_time = False
    env._active_jobs = {jid: Job(jid, 4, 1, 10, 1) for jid in (1, 4)}
    env._job_stats = {jid: {"num_clusters": 1} for jid in (1, 4)}
    env._job_clusters_done = {1: 0, 4: 0}
    env.rq = [
        SubJob(
            job_instance_id=jid,
            job_id=jid,
            subjob_id=0,
            topological_rank=0,
            num_qubits_used=2,
            qubits_used=[0, 1],
            estimated_exec_time=10,
            comm_edges_out=0,
            relative_deadline=100,
            absolute_deadline=100,
            arrival_time=0,
        )
        for jid in (1, 4)
    ]

    state = env.encode_state()

    # Both jobs have home core 1 and otherwise identical scheduling features.
    assert state.shape == (2, 46 + 8 + 12)
    assert not np.array_equal(state[0], state[1])
    identity_start = 14
    assert not np.array_equal(
        state[0, identity_start : identity_start + 32],
        state[1, identity_start : identity_start + 32],
    )


def test_state_v4_identity_changes_between_episodes_and_has_no_home_core():
    env = Environment.__new__(Environment)
    env.state_encoding_version = 4
    env.max_logical_qubits = 8
    env.num_qcores = 3
    env.max_subjobs_per_job = 20
    env.current_time = 0
    env.scheduling_period = 100
    env.rank_mean = 0
    env.rank_std = 1
    env.sort_attr = "absolute_deadline"
    env.effective_capacities = [4, 4, 4]
    env.qcore_busy_until = [0, 0, 0]
    env.qcore_retained = [{}, {}, {}]
    env._orphan_retentions = {}
    env.prepend_sa_remaining_time = False
    env._active_jobs = {7: Job(7, 4, 1, 10, 1)}
    env._job_stats = {7: {"num_clusters": 2}}
    env._job_clusters_done = {7: 0}
    env.rq = [
        SubJob(
            job_instance_id=7,
            job_id=7,
            subjob_id=0,
            num_qubits_used=2,
            qubits_used=[0, 1],
            estimated_exec_time=10,
            relative_deadline=100,
            absolute_deadline=100,
            shared_qubits_out={1: 2},
        ),
        SubJob(
            job_instance_id=7,
            job_id=7,
            subjob_id=1,
            num_qubits_used=2,
            qubits_used=[2, 3],
            estimated_exec_time=10,
            relative_deadline=100,
            absolute_deadline=100,
            qcore_id=2,
        ),
    ]

    env._state_identity_salt = 11
    first = env.encode_state()
    env._state_identity_salt = 12
    second = env.encode_state()

    identity_start = 14
    assert not np.array_equal(
        first[0, identity_start : identity_start + 32],
        second[0, identity_start : identity_start + 32],
    )
    assert first[0, 5] == 1.0
    assert first[0, -env.num_qcores :].tolist() == [0.0, 0.0, 0.5]


def test_state_v6_adds_home_affinity_without_changing_shape():
    env = Environment.__new__(Environment)
    env.state_encoding_version = 6
    env.max_logical_qubits = 8
    env.num_qcores = 3
    env.max_subjobs_per_job = 20
    env.current_time = 0
    env.scheduling_period = 100
    env.rank_mean = 0
    env.rank_std = 1
    env.sort_attr = "absolute_deadline"
    env.effective_capacities = [4, 4, 4]
    env.qcore_busy_until = [0, 0, 0]
    env.qcore_retained = [{}, {}, {}]
    env._orphan_retentions = {}
    env.prepend_sa_remaining_time = False
    env._state_identity_salt = 11
    env._active_jobs = {7: Job(7, 4, 1, 10, 1)}
    env._job_stats = {7: {"num_clusters": 2}}
    env._job_clusters_done = {7: 0}
    env.rq = [
        SubJob(
            job_instance_id=7,
            job_id=7,
            subjob_id=0,
            num_qubits_used=2,
            qubits_used=[0, 1],
            estimated_exec_time=10,
            relative_deadline=100,
            absolute_deadline=100,
        ),
        SubJob(
            job_instance_id=7,
            job_id=7,
            subjob_id=1,
            num_qubits_used=2,
            qubits_used=[2, 3],
            estimated_exec_time=10,
            relative_deadline=100,
            absolute_deadline=100,
            qcore_id=2,
        ),
    ]

    state = env.encode_state()

    assert state.shape == (2, 46 + 8 + 12)
    assert state[0, -env.num_qcores :].tolist() == [0.0, 1.0, 0.5]
