import pickle

import pytest

from omusa.mesh_topology import MeshTopology
from omusa.osdqc import OSDQCSchedulingPolicy, predict_assignment, system_tail
from test_quantum_parallelism import _minimal_environment


def test_shortest_uses_best_finish_and_arrival_ties():
    env = _minimal_environment(10, [1, 1, 1])
    env.current_time = 10
    env.rq[0].estimated_exec_time = 9
    env.rq[1].estimated_exec_time = 2
    env.rq[2].estimated_exec_time = 2
    env.rq[1].arrival_time = 1
    p = OSDQCSchedulingPolicy("OSDQC_SHORTEST")
    assert p.select(env, [[]], 0).rq_index == 2
    env.rq[2].absolute_deadline = -999
    env.rq[1].absolute_deadline = -10000
    assert p.select(env, [[]], 0).rq_index == 2


def test_mmft_uses_marginal_tail_without_finish_tiebreak():
    env = _minimal_environment(10, [1, 1, 1])
    env.current_time = 0
    env.rq[0].start_time = 0
    env.rq[0].finish_time = 100
    env.rq[0].qcore_id = 0
    env.imminents = {1, 2}
    env.rq[1].estimated_exec_time = 80
    env.rq[2].estimated_exec_time = 2
    choice = OSDQCSchedulingPolicy("OSDQC_MMFT").select(env, [[]], 0)
    assert choice.rq_index == 1
    assert (choice.tail, choice.delta_tail) == (100, 0)
    assert OSDQCSchedulingPolicy("OSDQC_SHORTEST").select(env, [[]], 0).rq_index == 2


@pytest.mark.parametrize("name", ["OSDQC_SHORTEST", "OSDQC_MMFT"])
def test_real_step_recomputes_after_commits_and_respects_dependencies(name):
    env = _minimal_environment(10, [4, 4])
    env.scheduling_period = 5
    env.rq[0].children = [1]
    env.rq[1].dependencies = [0]
    env.imminents = {0}
    policy = OSDQCSchedulingPolicy(name)
    tails = []
    original = policy.select

    def select(*args):
        tails.append(system_tail(args[0]))
        return original(*args)

    policy.select = select
    env.step(policy.build_action(env))
    assert tails == [5, 10]
    child = next(sj for sj in env.rq if sj.subjob_id == 1)
    assert child.start_time is None  # parent finishes beyond this window
    env.step(policy.build_action(env))
    env.step(policy.build_action(env))  # normal readiness rebuild after completion
    child = next(sj for sj in env.old_rq if sj.subjob_id == 1)
    assert child.start_time == 10
    assert child.finish_time == 20


@pytest.mark.parametrize("name", ["OSDQC_SHORTEST", "OSDQC_MMFT"])
def test_filters_future_unready_and_committed_candidates(name):
    env = _minimal_environment(10, [1, 1, 1, 1])
    env.current_time = 0
    env.rq[0].arrival_time = 100
    env.rq[1].dependencies = [0]
    env.rq[2].qcore_id = 0
    env.rq[2].start_time = 0
    env.rq[2].finish_time = 100
    assert OSDQCSchedulingPolicy(name).select(env, [[]], 0).rq_index == 3


def test_prediction_mesh_contention_capacity_and_no_mutation():
    env = _minimal_environment(10, [1, 1])
    env.num_qcores = 2
    env.effective_capacities = [10, 10]
    env.current_time = 100
    env.mesh = MeshTopology(1, 2, 1, 5)
    parent, child = env.rq
    parent.qcore_id, parent.start_time, parent.finish_time = 0, 0, 10
    parent.shared_qubits_out = {1: 1}
    child.dependencies = [0]
    env.mesh.schedule_transfer(
        env.mesh.compute_route(0, 1),
        1,
        earliest_start=30,
        src_core=0,
        dst_core=1,
        job_instance_id=99,
        subjob_id=0,
    )
    reservations = [[], []]
    before = pickle.dumps((env.rq, env.mesh, reservations))
    pred = predict_assignment(env, 1, 1, reservations, 0, system_tail(env))
    assert pred.finish == 50  # busy through 35, transfer to 40, execution to 50
    assert pickle.dumps((env.rq, env.mesh, reservations)) == before
    local = predict_assignment(env, 1, 0, reservations, 0, system_tail(env))
    assert local.finish == 20
    env.effective_capacities[1] = 0
    assert predict_assignment(env, 1, 1, reservations, 0, system_tail(env)) is None


def test_prediction_does_not_deepcopy_mesh_or_growing_history():
    class NoDeepcopyMesh(MeshTopology):
        def __deepcopy__(self, memo):
            raise AssertionError("prediction must not deepcopy the mesh")

    env = _minimal_environment(10, [1, 1])
    env.num_qcores = 2
    env.effective_capacities = [10, 10]
    env.current_time = 100
    env.mesh = NoDeepcopyMesh(1, 2, 1, 5)
    parent, child = env.rq
    parent.qcore_id, parent.start_time, parent.finish_time = 0, 0, 10
    parent.shared_qubits_out = {1: 1}
    child.dependencies = [0]
    env.mesh.transfer_history.extend({"sentinel": i} for i in range(1000))
    before_links = env.mesh._link_busy_until.copy()
    before_history = list(env.mesh.transfer_history)

    prediction = predict_assignment(env, 1, 1, [[], []], 0, system_tail(env))

    assert prediction.finish == 25
    assert env.mesh._link_busy_until == before_links
    assert env.mesh.transfer_history == before_history


@pytest.mark.parametrize("name", ["OSDQC_SHORTEST", "OSDQC_MMFT"])
def test_best_core_prediction_matches_commit(name):
    env = _minimal_environment(1, [1, 1])
    env.num_qcores = 2
    env.effective_capacities = [1, 1]
    env.qcore_retained = [{}, {}]
    env.qcore_busy_until = [30, 0]
    running, candidate = env.rq
    running.qcore_id, running.start_time, running.finish_time = 0, 0, 30
    running.estimated_exec_time = 30
    env.imminents = {1}
    policy = OSDQCSchedulingPolicy(name)
    candidate.estimated_exec_time = 40
    reservations = [env._execution_reservations(running, 0), []]
    # Core 0 cannot start within the window; core 1 can overlap its work.
    env.current_time = 20
    prediction = policy.select(env, reservations, 0)
    assert prediction.core == 1
    assert prediction.finish == 40
    env.current_time = 0
    env.scheduling_period = 20
    env.step(policy.build_action(env))
    assert candidate.qcore_id == prediction.core
    assert candidate.finish_time == prediction.finish


def test_shortest_reorders_and_repredicts_capacity_after_each_commit():
    env = _minimal_environment(1, [1, 1, 1])
    for sj, duration in zip(env.rq, [30, 5, 10]):
        sj.estimated_exec_time = duration
    jobs = list(env.rq)
    policy = OSDQCSchedulingPolicy("OSDQC_SHORTEST")
    env.step(policy.build_action(env))
    assert [sj.start_time for sj in jobs] == [15, 0, 5]
    assert [sj.finish_time for sj in jobs] == [45, 5, 15]


def test_prediction_includes_transfer_from_completed_parent():
    env = _minimal_environment(10, [1])
    env.num_qcores = 2
    env.effective_capacities = [10, 10]
    env.current_time = 100
    env.mesh = MeshTopology(1, 2, 1, 50)
    env.deferred_orphan_teledata_enabled = True
    env._orphan_retentions = {(1, 0): [((1, 99), 0, {(1, 0)})]}
    prediction = predict_assignment(env, 0, 1, [[], []], 0, 0)
    assert prediction.finish == 60  # 50 ns transfer, then 10 ns execution
    assert env.mesh.transfer_history == []
