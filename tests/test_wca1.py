import numpy as np

from omusa.environment_quantum import Environment
from omusa.job import SubJob


def _stats():
    return {
        "arrival_time": 0,
        "deadline": 1000,
        "relative_deadline": 1000,
        "ideal_latency": 20,
        "arch_ideal_latency": 20,
        "start_time": None,
        "finish_time": None,
        "num_clusters": 3,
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


def _subjob(sid, qubits, deps=None, children=None):
    return SubJob(
        job_instance_id=1,
        job_id=0,
        subjob_id=sid,
        num_qubits_used=len(qubits),
        qubits_used=list(qubits),
        estimated_exec_time=10,
        relative_deadline=1000,
        absolute_deadline=1000,
        arrival_time=0,
        dependencies=deps or [],
        children=children or [],
        is_last=not children,
        wca_pred_sjids=list(deps or []),
        wca_succ_sjids=[0 if child == 0 else child for child in children or []],
        wca_sqo_sjid={child: 1 for child in children or []},
    )


def _environment(capacity=10, busy_until=None):
    env = Environment.__new__(Environment)
    env.drop_incomplete_jobs_after_deadline = False
    env.whole_circuit_allocation = True
    env.wca2_enabled = False
    env.prepend_sa_remaining_time = False
    env.scheduling_period = 5
    env.current_time = 0.0
    env.num_qcores = 5
    env.effective_capacities = [capacity] * env.num_qcores
    env.qcore_capacity = capacity
    env.qcore_busy_until = list(busy_until or [0.0] * env.num_qcores)
    env.sa_busy_until = env.qcore_busy_until
    env.qcore_retained = [{} for _ in range(env.num_qcores)]
    env.use_sa_assignement_heuristic = False
    env.mesh = None
    env.teledata_cost = 0
    env.training_mode = True
    env.normalize_reward = False
    env.next_state_mode = "none"
    env.imminents_lengths = []
    env.executed_sjs = 0
    env._orphan_retentions = {}
    env._job_clusters_done = {1: 0}
    env._job_stats = {1: _stats()}
    env._job_failed = set()
    env._active_jobs = {}
    env._job_subjob_specs = {}
    env._job_qiskit_circuits = {}
    env._wca_pending = {}
    env._schedule_history_keys = set()
    env._schedule_history_index = {}
    env.schedule_history = []
    env.sort_attr = "absolute_deadline"
    env.total_rejected_jobs = 0

    env._compute_reward = lambda completed: 0.0
    env.encode_state = lambda: np.zeros((max(1, len(env.rq)), 1), dtype=np.float32)
    env.new_jobs_arrival = lambda *args, **kwargs: None

    env.rq = [
        _subjob(0, range(0, 4), deps=[], children=[2]),
        _subjob(1, range(4, 8), deps=[], children=[2]),
        _subjob(2, range(8, 10), deps=[0, 1], children=[]),
    ]
    env.imminents = {0, 1}
    return env


def _action(assignments):
    action = np.full((3, 6), -0.9, dtype=np.float32)
    action[:, 0] = [0.5, -0.5, 0.8]
    for row, core in assignments.items():
        action[row, 1 + core] = 1.0
    return action


def test_wca1_ready_subjob_triggers_whole_job_gang_schedule():
    env = _environment()

    env.step(_action({0: 2, 1: 0, 2: 4}))

    scheduled = sorted(env.old_rq, key=lambda sj: sj.subjob_id)
    assert [sj.qcore_id for sj in scheduled] == [2, 0, 4]
    assert [sj.start_time for sj in scheduled] == [0.0, 0.0, 10.0]
    assert [sj.finish_time for sj in scheduled] == [10.0, 10.0, 20.0]
    assert env.qcore_busy_until[0] == 20.0
    assert env.qcore_busy_until[2] == 20.0
    assert env.qcore_busy_until[4] == 20.0


def test_wca1_waits_until_all_required_cores_are_available():
    env = _environment(busy_until=[0.0, 0.0, 0.0, 0.0, 12.0])

    env.step(_action({0: 2, 1: 0, 2: 4}))

    scheduled = sorted(env.old_rq, key=lambda sj: sj.subjob_id)
    assert [sj.start_time for sj in scheduled] == [12.0, 12.0, 22.0]
    assert env.qcore_busy_until[0] == 32.0
    assert env.qcore_busy_until[2] == 32.0
    assert env.qcore_busy_until[4] == 32.0


def test_wca1_does_not_start_when_actor_core_assignment_exceeds_capacity():
    env = _environment(capacity=6)

    env.step(_action({0: 0, 1: 0, 2: 4}))

    assert all(sj.start_time is None for sj in env.rq)
    assert env._wca_pending == {}
