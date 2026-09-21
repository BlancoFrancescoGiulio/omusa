import numpy as np

from omusa.environment_quantum import Environment
from omusa.job import Job, SubJob


def _subjob(job_instance_id, subjob_id=0):
    return SubJob(
        job_instance_id=job_instance_id,
        job_id=0,
        subjob_id=subjob_id,
    )


def test_admission_counts_circuits_instead_of_ready_queue_entries():
    omusa = Environment.__new__(Environment)
    omusa.max_active_jobs = 2
    omusa.rq = [_subjob(1, 0), _subjob(1, 1), _subjob(1, 2)]

    wca2 = Environment.__new__(Environment)
    wca2.max_active_jobs = 2
    wca2.rq = [_subjob(1)]

    assert omusa._active_job_ids() == {1}
    assert wca2._active_job_ids() == {1}
    assert omusa._can_admit_job()
    assert wca2._can_admit_job()


def test_rejected_arrivals_still_advance_the_workload_generator():
    class CircuitGenerator:
        def __init__(self):
            self.generated = 0
            self.last_qiskit_circuit = None

        def generate_circuit(self):
            self.generated += 1
            job = Job(
                job_id=self.generated,
                num_logical_qubits=4,
                circuit_depth=1,
                min_latency=10,
                num_subjobs=1,
            )
            return job, []

    env = Environment.__new__(Environment)
    env.max_active_jobs = 1
    env.rq = [_subjob(1)]
    env.circuit_gen = CircuitGenerator()
    env.total_rejected_jobs = 0
    admitted = []
    env._new_quantum_job_arrival = (
        lambda arrival_time, tenant_id=None, generated_job=None: admitted.append(
            generated_job[0].job_id
        )
    )

    env._process_quantum_job_arrival(0)
    env.rq.clear()
    env._process_quantum_job_arrival(1)

    assert env.total_rejected_jobs == 1
    assert env.circuit_gen.generated == 2
    assert admitted == [2]


def test_deadline_drop_applies_only_before_the_job_has_started():
    env = Environment.__new__(Environment)
    env.current_time = 11
    env.rq = [_subjob(1, 0), _subjob(1, 1)]
    env._job_stats = {
        1: {
            "deadline": 10,
            "start_time": None,
        },
    }

    assert env._expired_unstarted_job_ids() == {1}

    env._job_stats[1]["start_time"] = 5

    assert env._expired_unstarted_job_ids() == set()


def test_deadline_drop_penalty_is_applied_once_per_circuit():
    env = Environment.__new__(Environment)
    env._dropped_job_penalty = -2.0
    env.hrt_miss_penalty = -30.0
    env._job_stats = {
        1: {"is_hrt": False},
        2: {"is_hrt": True},
    }

    assert env._compute_dropped_job_penalty({1}) == -2.0
    assert env._compute_dropped_job_penalty({1, 2}) == -34.0


def _deadline_boundary_environment(execution_time):
    """Minimal environment for completion/deadline ordering regressions."""
    env = Environment.__new__(Environment)
    env.prepend_sa_remaining_time = False
    env.scheduling_period = 100.0
    env.current_time = 0.0
    env.num_qcores = 1
    env.effective_capacities = [1]
    env.qcore_capacity = 1
    env.qcore_busy_until = [0.0]
    env.qcore_retained = [{}]
    env.use_sa_assignement_heuristic = False
    env.whole_circuit_allocation = False
    env.wca2_enabled = False
    env.mesh = None
    env.teledata_cost = 0.0
    env.training_mode = True
    env.normalize_reward = False
    env.next_state_mode = "none"
    env.imminents_lengths = []
    env.executed_sjs = 0
    env._orphan_retentions = {}
    env._job_clusters_done = {1: 0}
    env._job_failed = set()
    env._active_jobs = {1: object()}
    env._job_subjob_specs = {}
    env._job_qiskit_circuits = {}
    env._schedule_history_keys = set()
    env._schedule_history_index = {}
    env.schedule_history = []
    env.sort_attr = "absolute_deadline"
    env.drop_incomplete_jobs_after_deadline = True
    env.total_rejected_jobs = 0

    env.reward_mode = "deadline"
    env.hrt_miss_penalty = -30.0
    env.enable_balancing_reward = False
    env._dropped_job_penalty = -2.0
    env._completed_job_latencies = []
    env.deadline_hits_be = 0
    env.deadline_hits_hrt = 0
    env.deadline_misses_be = 0
    env.deadline_misses_hrt = 0
    env.deadline_hits_per_tenant = []
    env.arrived_jobs_per_tenant = []

    env._job_stats = {
        1: {
            "arrival_time": 0.0,
            "deadline": 90.0,
            "relative_deadline": 90.0,
            "ideal_latency": float(execution_time),
            "arch_ideal_latency": float(execution_time),
            "start_time": None,
            "finish_time": None,
            "num_clusters": 1,
            "queue_wait_time": 0.0,
            "stall_time": 0.0,
            "intercore_comm_time": 0.0,
            "cross_core_count": 0,
            "cross_core_qubits": 0,
            "completed": False,
            "owner": None,
            "target_slasr": 1.0,
            "is_hrt": False,
        }
    }
    env.rq = [
        SubJob(
            job_instance_id=1,
            job_id=0,
            subjob_id=0,
            num_qubits_used=1,
            qubits_used=[0],
            estimated_exec_time=float(execution_time),
            relative_deadline=90.0,
            absolute_deadline=90.0,
            arrival_time=0.0,
            dependencies=[],
            children=[],
            owner=None,
        )
    ]
    env.imminents = {0}
    env.encode_state = lambda: np.zeros((max(1, len(env.rq)), 1), dtype=np.float32)
    env.new_jobs_arrival = lambda *args, **kwargs: None
    return env


def test_completion_before_deadline_is_hit_when_period_ends_after_deadline():
    env = _deadline_boundary_environment(execution_time=80.0)

    env.step(np.array([[0.0, 1.0]], dtype=np.float32))

    assert env.current_time == 100.0
    assert env._job_stats[1]["finish_time"] == 80.0
    assert env.deadline_hits_be == 1
    assert env.deadline_misses_be == 0
    assert env._job_failed == set()


def test_completion_after_deadline_is_miss_not_period_boundary_drop():
    env = _deadline_boundary_environment(execution_time=95.0)

    env.step(np.array([[0.0, 1.0]], dtype=np.float32))

    assert env.current_time == 100.0
    assert env._job_stats[1]["finish_time"] == 95.0
    assert env.deadline_hits_be == 0
    assert env.deadline_misses_be == 1
    assert env._job_failed == set()


def test_admission_rejection_penalty_scales_with_rejected_jobs():
    env = Environment.__new__(Environment)
    env._rejected_job_penalty = -0.25

    assert env._compute_rejected_job_penalty(0) == 0.0
    assert env._compute_rejected_job_penalty(3) == -0.75
