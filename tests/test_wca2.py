import numpy as np

from omusa.environment_quantum import Environment
from omusa.job import SubJob
from omusa.mesh_topology import MeshTopology


def _spec(
    sid,
    qubits,
    exec_time=10,
    predecessors=None,
    successors=None,
    shared_qubits_out=None,
):
    return {
        "subjob_id": sid,
        "num_qubits_used": len(qubits),
        "qubits_used": list(qubits),
        "estimated_exec_time": exec_time,
        "predecessors": predecessors or [],
        "successors": successors or [],
        "shared_qubits_out": shared_qubits_out or {},
    }


def _circuit(jid, num_qubits):
    return SubJob(
        job_instance_id=jid,
        job_id=0,
        subjob_id=0,
        num_qubits_used=num_qubits,
        qubits_used=list(range(num_qubits)),
        estimated_exec_time=10,
        relative_deadline=1000,
        absolute_deadline=1000,
        arrival_time=0,
        dependencies=[],
        children=[],
        is_last=True,
        is_wca2_circuit=True,
        wca2_num_logical_qubits=num_qubits,
    )


def _stats():
    return {
        "arrival_time": 0,
        "deadline": 1000,
        "relative_deadline": 1000,
        "ideal_latency": 10,
        "arch_ideal_latency": 10,
        "start_time": None,
        "finish_time": None,
        "num_clusters": 1,
        "queue_wait_time": 0,
        "stall_time": 0,
        "intercore_comm_time": 0,
        "cross_core_count": 0,
        "cross_core_qubits": 0,
        "completed": False,
        "owner": None,
        "target_slasr": 1,
        "is_hrt": False,
    }


def _environment(circuits, specs_by_job, capacities):
    env = Environment.__new__(Environment)
    env.wca2_enabled = True
    env.prepend_sa_remaining_time = False
    env.scheduling_period = 5
    env.current_time = 0.0
    env.num_qcores = len(capacities)
    env.effective_capacities = list(capacities)
    env.qcore_capacity = max(capacities)
    env.qcore_busy_until = [0.0] * len(capacities)
    env.sa_busy_until = env.qcore_busy_until
    env.mesh = None
    env.teledata_cost = 2
    env.training_mode = False
    env.normalize_reward = False
    env.next_state_mode = "none"
    env.imminents_lengths = []
    env.executed_sjs = 0
    env._job_failed = set()
    env._job_clusters_done = {circuit.job_instance_id: 0 for circuit in circuits}
    env._job_stats = {circuit.job_instance_id: _stats() for circuit in circuits}
    env._active_jobs = {}
    env._job_subjob_specs = specs_by_job
    env._job_qiskit_circuits = {}
    env._schedule_history_keys = set()
    env._schedule_history_index = {}
    env.schedule_history = []
    env.sort_attr = "absolute_deadline"
    env.rq = list(circuits)
    env.imminents = set(range(len(circuits)))

    env._compute_reward = lambda completed: 0.0
    env.encode_state = lambda: np.zeros((max(1, len(env.rq)), 1), dtype=np.float32)
    env.new_jobs_arrival = lambda *args, **kwargs: None
    return env


def test_wca2_selects_minimum_actor_ranked_core_set():
    env = _environment([], {}, capacities=[4, 3, 5])

    selected, allocation = env._wca2_select_cores(
        num_qubits=7,
        core_scores=np.array([0.2, 0.9, 0.8]),
    )

    assert selected == [1, 2]
    assert allocation == {1: [0, 1, 2], 2: [3, 4, 5, 6]}


def test_wca2_lower_priority_value_reserves_cores_first():
    first = _circuit(1, 6)
    second = _circuit(2, 4)
    env = _environment(
        [first, second],
        {
            1: [_spec(0, range(6))],
            2: [_spec(0, range(4))],
        },
        capacities=[4, 4],
    )
    action = np.array(
        [
            [-0.8, 1.0, 0.9],
            [0.4, 1.0, 0.9],
        ]
    )

    env.step(action)

    assert first.wca2_selected_cores == [0, 1]
    assert first.start_time == 0
    assert first.finish_time == 10
    assert second.start_time is None

    env.step(action)

    assert second.wca2_selected_cores == [0]
    assert second.start_time == 10
    assert second.finish_time == 20


def test_wca2_releases_all_selected_cores_after_circuit_completion():
    circuit = _circuit(1, 6)
    env = _environment(
        [circuit],
        {1: [_spec(0, range(6))]},
        capacities=[4, 4],
    )
    action = np.array([[-0.5, 1.0, 0.9]])

    env.step(action)
    env.step(np.zeros((1, 3), dtype=np.float32))

    assert env.rq == []
    assert env.qcore_busy_until == [10, 10]
    assert env.current_time == 10


def test_wca2_adds_intercore_teledata_to_circuit_duration():
    circuit = _circuit(1, 8)
    env = _environment(
        [circuit],
        {
            1: [
                _spec(
                    0,
                    range(4),
                    predecessors=[],
                    successors=[1],
                    shared_qubits_out={1: 1},
                ),
                _spec(1, range(4, 8), predecessors=[0], successors=[]),
            ],
        },
        capacities=[4, 4],
    )
    action = np.array([[-0.5, 1.0, 0.9]])

    env.step(action)

    assert circuit.wca2_internal_assignments == {0: 0, 1: 1}
    assert circuit.start_time == 0
    assert circuit.finish_time == 22
    assert env._job_stats[1]["cross_core_count"] == 1
    assert env._job_stats[1]["cross_core_qubits"] == 1
    assert env._job_stats[1]["intercore_comm_time"] == 2


def test_wca2_mesh_transfer_cost_includes_qubits_and_every_hop():
    circuit = _circuit(1, 8)
    env = _environment(
        [circuit],
        {
            1: [
                _spec(
                    0,
                    range(4),
                    predecessors=[],
                    successors=[1],
                    shared_qubits_out={1: 2},
                ),
                _spec(1, range(4, 8), predecessors=[0], successors=[]),
            ],
        },
        capacities=[4, 1, 4],
    )
    env.mesh = MeshTopology(
        rows=1,
        cols=3,
        comm_qubits_per_link=1,
        teledata_cost_per_qubit=2,
    )
    action = np.array([[-0.5, 1.0, 0.0, 0.9]])

    env.step(action)

    # Two qubits need 4 ns per hop; core 0 -> core 2 traverses two hops.
    assert circuit.wca2_internal_assignments == {0: 0, 1: 2}
    assert circuit.finish_time == 28
    assert env._job_stats[1]["intercore_comm_time"] == 8
    assert len(env.mesh.transfer_history) == 2
    assert [event["end"] - event["start"] for event in env.mesh.transfer_history] == [
        4,
        4,
    ]
