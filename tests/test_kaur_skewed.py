from dataclasses import FrozenInstanceError
from itertools import combinations

import numpy as np
import pytest
from qiskit import QuantumCircuit

from omusa.partitioners import (
    KaurSkewedPartitioner,
    InteractionGraph,
    partition_targets,
)
from omusa.partitioners.static_subjobs import circuit_payload, build_static_subjobs
from omusa.partitioners.static_runtime import static_transfer_finish
from omusa.job import SubJob
from omusa.mesh_topology import MeshTopology
from test_quantum_parallelism import _minimal_environment


def test_capacity_packed_and_explicit_targets():
    assert partition_targets(50, [20, 20, 20]) == ((20, 20, 10), (20, 20, 20))
    assert partition_targets(9, [3, 7, 5]) == ((7, 2), (7, 5))
    assert partition_targets(9, [3, 7, 5], [4, 5]) == ((4, 5), (7, 5))
    assert partition_targets(0, [5]) == ((), ())
    assert partition_targets(5, [5, 5]) == ((5,), (5,))


@pytest.mark.parametrize(
    "n,caps,targets",
    [
        (11, [5, 5], None),
        (5, [0, 5], None),
        (5, [5], [4]),
        (7, [5, 2], [3, 4]),
        (7, [5, 5], [3, 2, 2]),
        (7, [5, 5], [0, 7]),
        (7, [5, 5], [3.0, 4]),
    ],
)
def test_invalid_sizes_rejected(n, caps, targets):
    with pytest.raises(ValueError):
        partition_targets(n, caps, targets)


def test_weighted_graph_cut_and_cross_interactions():
    interactions = [(0, 1), (1, 0), (2, 3), (1, 2), (0, 1)]
    graph = InteractionGraph.from_interactions(5, interactions)
    assert graph.edges == ((0, 1, 3), (1, 2, 1), (2, 3, 1))
    result = KaurSkewedPartitioner([3, 3], [3, 2]).partition_interactions(
        5, interactions
    )
    assert result.weighted_edge_cut == sum(
        result.is_cross_partition(*e) for e in interactions
    )
    assert sorted(q for part in result.partitions for q in part) == list(range(5))
    assert tuple(map(len, result.partitions)) == (3, 2)
    with pytest.raises(FrozenInstanceError):
        result.qubit_to_partition = (0,) * 5


def test_recursive_kway_exact_sizes_determinism_and_swap_optimum():
    rng = np.random.default_rng(12)
    interactions = [
        (u, v)
        for u, v in combinations(range(13), 2)
        for _ in range(int(rng.integers(0, 5)))
    ]
    partitioner = KaurSkewedPartitioner([6, 5, 4], [6, 4, 3], seed=42)
    result = partitioner.partition_interactions(13, interactions)
    assert tuple(map(len, result.partitions)) == (6, 4, 3)
    assert (
        result.qubit_to_partition
        == partitioner.partition_interactions(13, interactions).qubit_to_partition
    )
    for u, v in combinations(range(13), 2):
        mapping = list(result.qubit_to_partition)
        mapping[u], mapping[v] = mapping[v], mapping[u]
        assert result.graph.weighted_cut(mapping) >= result.weighted_edge_cut


def test_generic_gates_and_isolated_qubits():
    qc = QuantumCircuit(5)
    qc.cx(0, 1)
    qc.cz(0, 1)
    qc.h(4)
    result = KaurSkewedPartitioner([3, 2]).partition(qc)
    assert result.graph.edges == ((0, 1, 2),)
    assert len(result.qubit_to_partition) == 5


def _native_env(circuit, period=100, capacity=1):
    payload = circuit_payload(circuit)
    partitioner = KaurSkewedPartitioner([capacity] * circuit.num_qubits)
    job, specs, result = build_static_subjobs(payload, partitioner)
    env = _minimal_environment(capacity, [])
    env.num_qcores = circuit.num_qubits
    env.qcore_retained = [{} for _ in range(env.num_qcores)]
    env.effective_capacities = [capacity] * env.num_qcores
    env.qcore_busy_until = [0.0] * env.num_qcores
    env._job_subjob_specs = {1: specs}
    env._static_partition_cores = {}
    env._job_clusters_done = {1: 0}
    env.scheduling_period = period
    env.mesh = MeshTopology(1, env.num_qcores, 1, 5) if env.num_qcores > 1 else None
    env.teledata_cost = 5
    env.rq = []
    for spec in specs:
        sj = SubJob(
            job_instance_id=1,
            job_id=0,
            subjob_id=spec["subjob_id"],
            qubits_used=spec["qubits_used"],
            num_qubits_used=spec["num_qubits_used"],
            estimated_exec_time=spec["estimated_exec_time"],
            dependencies=spec["predecessors"],
            children=spec["successors"],
            shared_qubits_out=spec["shared_qubits_out"],
            transferred_qubits_out=spec["transferred_qubits_out"],
            qubit_lifetimes=spec["qubit_lifetimes"],
            arrival_time=0,
            absolute_deadline=1e9,
        )
        sj.static_partition_id = spec["static_partition_id"]
        sj.remote_source_partition = spec["remote_source_partition"]
        env.rq.append(sj)
    env.imminents = {i for i, sj in enumerate(env.rq) if not sj.dependencies}
    return env, specs, result


def test_remote_gate_static_homes_dependencies_and_communication_across_periods():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(0)
    qc.z(1)
    env, specs, result = _native_env(qc, period=20)
    original = list(env.rq)
    for _ in range(100):
        # Change preferences at every decision: committed homes must stay fixed.
        action = np.zeros((len(env.rq), 3))
        action[:, 1 + (_ % 2)] = 1
        env.step(action)
        if not env.rq:
            break
    assert not env.rq
    homes = env._static_partition_cores[1]
    assert len(set(homes.values())) == 2
    for sj, spec in zip(original, specs):
        assert sj.qcore_id == homes[spec["static_partition_id"]]
        for q in sj.qubits_used:
            assert result.qubit_to_partition[q] == spec["static_partition_id"]
        for pred in spec["predecessors"]:
            assert original[pred].finish_time <= sj.start_time
    remote = next(sj for sj in original if sj.remote_source_partition is not None)
    assert remote.finish_time - remote.start_time == 300
    assert sum(env.mesh._link_busy_until.values()) > 0
    assert all(not retained for retained in env.qcore_retained)


def test_expanded_dag_keeps_gate_and_barrier_order_without_cycles():
    qc = QuantumCircuit(3, 1)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.cx(1, 2)
    qc.measure(0, 0)
    qc.measure(2, 0)  # classical write-after-write dependency
    payload = circuit_payload(qc)
    _, specs, result = build_static_subjobs(payload, KaurSkewedPartitioner([1] * 3))
    assert sum(s["gate_count"] for s in specs) == 5
    assert sorted(i for s in specs for i in s["gate_indices"]) == [
        i for i, g in enumerate(payload["gates"]) if g["name"] != "barrier"
    ]
    for spec in specs:
        assert all(p < spec["subjob_id"] for p in spec["predecessors"])
        for dst, qs in spec["transferred_qubits_out"].items():
            for q in qs:
                assert specs[dst]["static_partition_id"] == result.qubit_to_partition[q]
                assert spec["static_partition_id"] == result.qubit_to_partition[q]


def test_native_transfer_prediction_does_not_touch_links():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    env, _, _ = _native_env(qc)
    sj = next(s for s in env.rq if s.remote_source_partition is not None)
    homes = {0: 0, 1: 1}
    before = dict(env.mesh._link_busy_until)
    finish = static_transfer_finish(env, sj, homes, 0, tentative=True)
    assert finish == 5
    assert env.mesh._link_busy_until == before
    assert env.mesh.transfer_history == []


def test_hybrid_is_two_lists_with_exact_threshold_and_ties():
    from omusa.kaur import order_candidates, KaurOrderingOptions

    rows = []
    for i, (width, height, arrival) in enumerate(
        [
            (10, 1, 0),
            (6, 100, 0),
            (5, 1000, 0),
            (2, 2000, 2),
            (2, 2000, 1),
            (2, 2000, 1),
        ]
    ):
        rows.append(
            (
                i,
                SubJob(
                    job_instance_id=i,
                    job_id=i,
                    subjob_id=0,
                    num_qubits_used=width,
                    estimated_exec_time=height,
                    arrival_time=arrival,
                    absolute_deadline=-i,
                ),
            )
        )
    assert order_candidates(rows) == [0, 1, 4, 5, 3, 2]
    assert order_candidates(rows, options=KaurOrderingOptions(False, False, False)) == [
        2,
        4,
        5,
        3,
        1,
        0,
    ]


def test_kaur_first_fit_is_not_earliest_finish():
    from omusa.kaur import KaurSchedulingPolicy

    env = _minimal_environment(1, [1, 1])
    env.num_qcores = 2
    env.effective_capacities = [1, 1]
    env.current_time = 100
    running, candidate = env.rq
    running.qcore_id, running.start_time, running.finish_time = 0, 0, 30
    running.estimated_exec_time = 30
    env.imminents = {1}
    decision = KaurSchedulingPolicy().select(
        env, [env._execution_reservations(running, 0), []], 0, np.zeros((2, 3))
    )
    assert decision.core == 0  # core 1 could finish sooner, but core 0 fits first
    assert decision.finish == 40


@pytest.mark.parametrize("partitioner", ["OMUSA", "KAUR_SKEWED"])
def test_common_and_native_share_one_scheduler(partitioner):
    from types import SimpleNamespace
    from omusa.kaur import configure_baseline, KaurSchedulingPolicy

    name = "KAUR_COMMON" if partitioner == "OMUSA" else "KAUR_NATIVE"
    original = SimpleNamespace(kaur_ordering="KAUR_HEIGHT")
    cfg = configure_baseline(original, name)
    assert cfg.partitioner == partitioner
    assert KaurSchedulingPolicy(cfg).ordering == "KAUR_HEIGHT"
    assert not hasattr(original, "partitioner")


def test_native_kaur_step_accounts_for_every_remote_gate():
    from omusa.kaur import KaurSchedulingPolicy

    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cx(1, 0)
    env, specs, result = _native_env(qc, period=20)
    env.training_mode = False
    policy = KaurSchedulingPolicy()
    original = list(env.rq)
    for _ in range(100):
        env.step(policy.build_action(env))
        if not env.rq:
            break
    assert not env.rq
    assert len(env.mesh.transfer_history) == result.weighted_edge_cut == 2
    for event in env.mesh.transfer_history:
        assert event["end"] - event["start"] == 5
        assert event["n_qubits"] == 1
    for sj, spec in zip(original, specs):
        assert all(
            original[p].finish_time <= sj.start_time for p in spec["predecessors"]
        )


def test_alternative_partitioner_requires_retrained_checkpoint_declaration():
    from types import SimpleNamespace
    from omusa.partitioners.static_runtime import require_matching_actor_partitioner

    require_matching_actor_partitioner(SimpleNamespace())
    with pytest.raises(ValueError, match="Retrain"):
        require_matching_actor_partitioner(SimpleNamespace(partitioner="KAUR_SKEWED"))
    require_matching_actor_partitioner(
        SimpleNamespace(partitioner="KAUR_SKEWED", actor_partitioner="KAUR_SKEWED")
    )


def test_trace_payload_native_and_common_execute_same_arrivals(tmp_path):
    from omusa import utils
    from omusa.kaur import KaurSchedulingPolicy, configure_baseline
    from omusa.environment_quantum import Environment
    from omusa.workload_trace import generate_workload_trace, save_workload_trace
    from omusa.metrics_quantum import aggregate_multi_core_metrics

    from train_omusa_categorical import make_config

    config = make_config(100)
    config.circuit_generator_backend = "native"
    config.standardization_num_samples = 0
    config.circuit_pool_size = 0
    config.max_logical_qubits = 4
    config.min_qubits = 2
    config.max_subjob_qubits = 2
    config.scheduling_period = 1000
    config.num_tenants = 1
    config.max_active_jobs = 10
    config.mesh_rows, config.mesh_cols = 1, 2
    config.num_qcores = config.num_sas = 2
    config.qcore_capacity = 4
    config.comm_qubits_per_link = 1
    config.teledata_cost = 5
    config.next_state_mode = "nonewjobs"
    config.export_schedule_excel = False
    trace = generate_workload_trace(
        config,
        {
            "seed": 12,
            "num_jobs": 2,
            "core_capacity": 4,
            "size_mix": {"medium": 1},
            "size_ranges": {"medium": [1, 1]},
            "include_circuit_payload": True,
            "deadline_factor": 100,
        },
    )
    path = tmp_path / "trace.json"
    save_workload_trace(trace, path)
    outputs = {}
    for baseline in ("KAUR_COMMON", "KAUR_NATIVE"):
        cfg = configure_baseline(config, baseline)
        cfg.workload_trace_path = str(path)
        env = Environment(cfg, seed=0, use_sa_assignement_heuristic=False)
        env.prepend_sa_remaining_time = False
        env.reset(clear=True, hrt_only=False, no_new_jobs=False)
        policy = KaurSchedulingPolicy(cfg)
        for _ in range(200):
            env.step(policy.build_action(env))
            if env.trace_exhausted() and not env.rq:
                break
        assert env.trace_exhausted() and not env.rq
        assert all(stats["completed"] for stats in env._job_stats.values())
        outputs[baseline] = [
            (stats["arrival_time"], stats["deadline"])
            for stats in env._job_stats.values()
        ]
        metrics = aggregate_multi_core_metrics(
            env,
            baseline=baseline,
            mesh_rows=1,
            mesh_cols=2,
            core_capacity=4,
            deadline_tightness="medium",
            decision_times=[],
            trace_path=str(path),
        )
        assert metrics["completed_jobs"] == 2
        if baseline == "KAUR_NATIVE":
            expected_remote = sum(
                specs[0]["static_partitioning"]["weighted_edge_cut"]
                for specs in env._job_subjob_specs.values()
            )
            assert (
                sum(stats["cross_core_count"] for stats in env._job_stats.values())
                == expected_remote
            )
    assert outputs["KAUR_COMMON"] == outputs["KAUR_NATIVE"]


def test_source_hold_cannot_overbook_committed_future_capacity():
    from omusa.partitioners.static_runtime import static_capacity_start

    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    env, _, _ = _native_env(qc)
    source = env.rq[0]
    env.current_time = 100
    reservations = [
        [
            {
                "start": 10,
                "end": 20,
                "qubits": {(99, 0)},
                "kind": "execution",
                "key": (99, 0),
            }
        ],
        [],
    ]
    assert static_capacity_start(env, source, 0, reservations, 0) == 20


def test_native_trace_requires_original_circuit_and_preserves_reference():
    from omusa.partitioners.static_subjobs import materialize_static_trace

    partitioner = KaurSkewedPartitioner([2, 2])
    with pytest.raises(ValueError, match="original gates"):
        materialize_static_trace({}, partitioner)
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(1, 2)
    event = {
        "circuit_payload": circuit_payload(qc),
        "job": {"job_id": 7, "min_latency": 123},
    }
    job, _, _ = build_static_subjobs(event["circuit_payload"], partitioner)
    assert job.min_latency != 123
    restored, _ = materialize_static_trace(event, partitioner)
    assert restored.min_latency == 123
    assert restored.job_id == 7


def test_partitioner_export_cli(tmp_path):
    import json
    from omusa.partitioners.__main__ import main

    qasm = tmp_path / "circuit.qasm"
    qasm.write_text('OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; cx q[0],q[1];')
    output = tmp_path / "result.json"
    main([str(qasm), "--capacities", "1", "1", "--output", str(output)])
    result = json.loads(output.read_text())
    assert result["partitioning"]["weighted_edge_cut"] == 1
    assert sum(s["gate_count"] for s in result["subjob_specs"]) == 1


def test_native_first_fit_tries_another_available_core_before_binding():
    from omusa.partitioners.static_runtime import choose_partition_cores

    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    env, _, _ = _native_env(qc)
    env.current_time = 5
    source = env.rq[0]
    reservations = [
        [
            {
                "start": 0,
                "end": 50,
                "qubits": {(99, 0)},
                "kind": "execution",
                "key": (99, 0),
            }
        ],
        [],
    ]
    homes = choose_partition_cores(
        env, source, np.zeros((len(env.rq), 3)), reservations, 0
    )
    assert homes[source.static_partition_id] == 1
    assert env._static_partition_cores == {}  # proposal is not committed


def test_native_generator_pool_has_distinct_partitioner_cache_signature(tmp_path):
    from omusa.quantum_circuit import QuantumCircuitGenerator

    kwargs = dict(
        num_qcores=2,
        qcore_capacity=3,
        min_qubits=4,
        max_logical_qubits=4,
        family="qaoa_maxcut",
        max_subjobs=1000,
        pool_size=1,
        pool_cache_path=tmp_path / "templates.gz",
        pool_seed=12,
    )
    native = QuantumCircuitGenerator(
        **kwargs, partitioner="KAUR_SKEWED", partition_capacities=[3, 3]
    )
    job, specs = native.generate_circuit()
    assert specs[0]["static_partitioning"]["partition_sizes"] == [3, 1]
    assert native.last_gate_clusters is None
    cached = QuantumCircuitGenerator(
        **kwargs, partitioner="KAUR_SKEWED", partition_capacities=[3, 3]
    )
    _, cached_specs = cached.generate_circuit()
    assert cached_specs == specs
    common = QuantumCircuitGenerator(**dict(kwargs, pool_size=0))
    assert common._pool_cache_signature() != native._pool_cache_signature()


def test_retaining_original_payload_does_not_change_common_trace():
    from types import SimpleNamespace
    from omusa.workload_trace import generate_workload_trace

    config = SimpleNamespace(
        seed=1,
        qcore_capacity=4,
        min_qubits=2,
        scheduling_period=1000,
        max_subjob_qubits=2,
    )
    exp = {"seed": 1, "num_jobs": 2, "size_mix": {"medium": 1}}
    common = generate_workload_trace(config, exp)
    with_payload = generate_workload_trace(
        config, dict(exp, include_circuit_payload=True)
    )
    for event in with_payload["jobs"]:
        assert event.pop("circuit_payload")["gates"]
    assert with_payload == common


def test_execution_preserves_barrier_and_classical_wire_order():
    from omusa.kaur import KaurSchedulingPolicy

    qc = QuantumCircuit(3, 1)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(2, 0)
    payload = circuit_payload(qc)
    env, specs, _ = _native_env(qc, period=20)
    original = list(env.rq)
    policy = KaurSchedulingPolicy()
    for _ in range(200):
        env.step(policy.build_action(env))
        if not env.rq:
            break
    assert not env.rq
    gates = {
        g: original[sid] for sid, spec in enumerate(specs) for g in spec["gate_indices"]
    }
    for pred, succ in payload["edges"]:
        if pred in gates and succ in gates:
            assert gates[pred].finish_time <= gates[succ].start_time
    remote_index = next(i for i, g in enumerate(payload["gates"]) if g["name"] == "cx")
    x_index = next(i for i, g in enumerate(payload["gates"]) if g["name"] == "x")
    assert gates[remote_index].finish_time <= gates[x_index].start_time
    measurements = [
        gates[i] for i, g in enumerate(payload["gates"]) if g["name"] == "measure"
    ]
    assert measurements[0].finish_time <= measurements[1].start_time


def test_native_deferred_commit_rolls_back_mesh_transfer():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    env, _, _ = _native_env(qc, period=20)
    env.training_mode = False
    env.mesh.schedule_transfer(env.mesh.compute_route(0, 1), 1, 100, 0, 1)
    before = dict(env.mesh._link_busy_until), list(env.mesh.transfer_history)
    env.step(np.zeros((len(env.rq), 3)))
    remote = next(sj for sj in env.rq if sj.remote_source_partition is not None)
    assert remote.finish_time is None
    assert (env.mesh._link_busy_until, env.mesh.transfer_history) == before
