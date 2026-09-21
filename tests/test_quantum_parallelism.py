import numpy as np

from omusa.environment_quantum import Environment
from omusa.job import SubJob
from omusa.mesh_topology import MeshTopology


def _reservation(start, end, qubits):
    return {
        "start": start,
        "end": end,
        "qubits": set(qubits),
        "kind": "execution",
        "key": None,
    }


def test_capacity_search_allows_overlap_when_qubits_fit():
    reservations = [
        _reservation(0, 10, {(1, q) for q in range(6)}),
    ]
    candidate = {(2, q) for q in range(8)}

    start = Environment._earliest_capacity_start(
        earliest_start=0,
        duration=10,
        candidate_qubits=candidate,
        reservations=reservations,
        capacity=16,
    )

    assert start == 0


def test_capacity_search_waits_when_concurrent_qubits_do_not_fit():
    reservations = [
        _reservation(0, 10, {(1, q) for q in range(6)}),
    ]
    candidate = {(2, q) for q in range(6)}

    start = Environment._earliest_capacity_start(
        earliest_start=0,
        duration=10,
        candidate_qubits=candidate,
        reservations=reservations,
        capacity=10,
    )

    assert start == 10


def test_capacity_search_counts_inherited_retained_qubits_once():
    reservations = [
        _reservation(0, float("inf"), {(1, 0), (1, 1), (1, 2)}),
    ]
    candidate = {(1, 0), (1, 1), (1, 3), (1, 4), (1, 5), (1, 6)}

    start = Environment._earliest_capacity_start(
        earliest_start=10,
        duration=5,
        candidate_qubits=candidate,
        reservations=reservations,
        capacity=7,
    )

    assert start == 10


def test_capacity_search_uses_progressive_candidate_allocation():
    reservations = [
        _reservation(0, 10, {(1, q) for q in range(8)}),
    ]
    candidate_profile = [
        {"start": 0, "end": 20, "qubits": {(2, 0), (2, 1)}},
        {"start": 10, "end": 20, "qubits": {(2, q) for q in range(2, 6)}},
    ]

    start = Environment._earliest_capacity_start(
        earliest_start=0,
        duration=20,
        candidate_qubits={(2, q) for q in range(6)},
        candidate_profile=candidate_profile,
        reservations=reservations,
        capacity=10,
    )

    assert start == 0


def test_capacity_search_left_shifts_only_to_future_safe_start():
    reservations = [
        _reservation(0, 10, {(1, q) for q in range(8)}),
    ]
    candidate_profile = [
        {"start": 0, "end": 20, "qubits": {(2, 0), (2, 1)}},
        {"start": 5, "end": 20, "qubits": {(2, q) for q in range(2, 6)}},
    ]

    start = Environment._earliest_capacity_start(
        earliest_start=0,
        duration=20,
        candidate_qubits={(2, q) for q in range(6)},
        candidate_profile=candidate_profile,
        reservations=reservations,
        capacity=10,
    )

    assert start == 5


def _minimal_environment(capacity, subjob_qubits):
    env = Environment.__new__(Environment)
    env.prepend_sa_remaining_time = False
    env.scheduling_period = 100
    env.current_time = 0.0
    env.num_qcores = 1
    env.effective_capacities = [capacity]
    env.qcore_capacity = capacity
    env.qcore_busy_until = [0.0]
    env.qcore_retained = [{}]
    env.use_sa_assignement_heuristic = False
    env.whole_circuit_allocation = False
    env.mesh = None
    env.teledata_cost = 1
    env.training_mode = True
    env.normalize_reward = False
    env.drop_incomplete_jobs_after_deadline = False
    env.next_state_mode = "none"
    env.imminents_lengths = []
    env.executed_sjs = 0
    env._orphan_retentions = {}
    env._job_clusters_done = {1: 0}
    env._job_stats = {}
    env._job_failed = set()
    env._active_jobs = {}
    env._job_subjob_specs = {}
    env._job_qiskit_circuits = {}
    env._schedule_history_keys = set()
    env._schedule_history_index = {}
    env.schedule_history = []
    env.sort_attr = "absolute_deadline"

    env._update_cluster_stats = lambda *args, **kwargs: None
    env._compute_reward = lambda completed: 0.0
    env.encode_state = lambda: np.zeros((1, 1), dtype=np.float32)
    env.new_jobs_arrival = lambda *args, **kwargs: None

    env.rq = [
        SubJob(
            job_instance_id=1,
            job_id=0,
            subjob_id=index,
            num_qubits_used=count,
            qubits_used=list(range(index * count, (index + 1) * count)),
            estimated_exec_time=10,
            relative_deadline=1000,
            absolute_deadline=1000,
            arrival_time=0,
            dependencies=[],
            children=[],
        )
        for index, count in enumerate(subjob_qubits)
    ]
    env.imminents = set(range(len(env.rq)))
    return env


def _schedule_both_on_the_only_core(env):
    action = np.array(
        [
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )
    env.step(action)
    return sorted(env.old_rq, key=lambda sj: sj.subjob_id)


def test_step_runs_independent_subjobs_in_parallel_on_same_core():
    env = _minimal_environment(capacity=10, subjob_qubits=[4, 4])

    scheduled = _schedule_both_on_the_only_core(env)

    assert [sj.start_time for sj in scheduled] == [0.0, 0.0]
    assert [sj.finish_time for sj in scheduled] == [10.0, 10.0]


def test_step_serializes_independent_subjobs_when_capacity_is_insufficient():
    env = _minimal_environment(capacity=10, subjob_qubits=[6, 6])

    scheduled = _schedule_both_on_the_only_core(env)

    assert [sj.start_time for sj in scheduled] == [0.0, 10.0]
    assert [sj.finish_time for sj in scheduled] == [10.0, 20.0]


def test_splitting_one_circuit_across_cores_reduces_its_completion_time():
    local = _minimal_environment(capacity=10, subjob_qubits=[6, 6])
    local_scheduled = _schedule_both_on_the_only_core(local)

    split = _minimal_environment(capacity=10, subjob_qubits=[6, 6])
    split.num_qcores = 2
    split.effective_capacities = [10, 10]
    split.qcore_busy_until = [0.0, 0.0]
    split.qcore_retained = [{}, {}]
    split.mesh = MeshTopology(
        rows=1,
        cols=2,
        comm_qubits_per_link=1,
        teledata_cost_per_qubit=100,
    )
    split_action = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
        ]
    )
    split.step(split_action)
    split_scheduled = sorted(split.old_rq, key=lambda sj: sj.subjob_id)

    assert max(sj.finish_time for sj in local_scheduled) == 20.0
    assert max(sj.finish_time for sj in split_scheduled) == 10.0
    assert split.mesh.transfer_history == []  # independent parallel branches


def _branched_transfer_environment(split):
    env = _minimal_environment(capacity=10, subjob_qubits=[2, 6, 6])
    env.training_mode = False
    env.deferred_orphan_teledata_enabled = True
    env.scheduling_period = 100
    env.rq[0].estimated_exec_time = 100
    env.rq[1].estimated_exec_time = 1_000
    env.rq[2].estimated_exec_time = 1_000
    env.rq[1].qubits_used = [0, 2, 3, 4, 5, 6]
    env.rq[2].qubits_used = [1, 7, 8, 9, 10, 11]
    env.rq[0].children = [1, 2]
    env.rq[0].shared_qubits_out = {1: 1, 2: 1}
    env.rq[0].transferred_qubits_out = {1: [0], 2: [1]}
    env.rq[1].dependencies = [0]
    env.rq[2].dependencies = [0]
    env.imminents = {0}
    if split:
        env.num_qcores = 2
        env.effective_capacities = [10, 10]
        env.qcore_busy_until = [0.0, 0.0]
        env.qcore_retained = [{}, {}]
        env.mesh = MeshTopology(
            rows=1,
            cols=2,
            comm_qubits_per_link=1,
            teledata_cost_per_qubit=100,
        )
    return env


def _run_branched_circuit(env, split):
    action = (
        np.array([[0, 1, 0], [1, 1, 0], [2, 0, 1]], dtype=float)
        if split
        else np.array([[0, 1], [1, 1], [2, 1]], dtype=float)
    )
    finishes = {}
    for _ in range(22):
        env.step(action)
        for sj in env.old_rq:
            if sj.finish_time is not None:
                finishes[sj.subjob_id] = sj.finish_time
    return max(finishes.values())


def test_transfer_can_be_worthwhile_for_parallel_dependent_branches():
    local = _branched_transfer_environment(split=False)
    split = _branched_transfer_environment(split=True)

    local_finish = _run_branched_circuit(local, split=False)
    split_finish = _run_branched_circuit(split, split=True)

    assert local_finish == 2_100.0
    assert split_finish == 1_200.0
    assert len(split.mesh.transfer_history) == 1
    assert split.mesh.transfer_history[0]["end"] == 200.0


def test_step_keeps_dependency_order_even_when_capacity_allows_overlap():
    env = _minimal_environment(capacity=10, subjob_qubits=[4, 4])
    env.rq[0].children = [1]
    env.rq[0].shared_qubits_out = {1: 1}
    env.rq[0].transferred_qubits_out = {1: [0]}
    env.rq[1].dependencies = [0]
    env.imminents = {0}

    scheduled = _schedule_both_on_the_only_core(env)

    assert [sj.start_time for sj in scheduled] == [0.0, 10.0]
    assert [sj.finish_time for sj in scheduled] == [10.0, 20.0]


def test_deferred_subjob_rolls_back_speculative_teledata():
    env = _minimal_environment(capacity=10, subjob_qubits=[1, 1])
    env.num_qcores = 2
    env.effective_capacities = [10, 10]
    env.qcore_capacity = 10
    env.qcore_busy_until = [0.0, 0.0]
    env.qcore_retained = [{}, {}]
    env.scheduling_period = 5
    env.teledata_cost = 10
    env.mesh = MeshTopology(
        rows=1,
        cols=2,
        comm_qubits_per_link=1,
        teledata_cost_per_qubit=10,
    )

    parent, child = env.rq
    parent.start_time = -1
    parent.finish_time = 0
    parent.qcore_id = 0
    parent.children = [1]
    parent.shared_qubits_out = {1: 1}
    parent.transferred_qubits_out = {1: [0]}
    child.dependencies = [0]
    env.imminents = {1}

    action = np.array(
        [
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    env.step(action)

    assert len(env.rq) == 1
    assert env.rq[0].start_time is None
    assert env.mesh.transfer_history == []
    assert set(env.mesh._link_busy_until.values()) == {0.0}
