"""Circuit conservation, acyclicity, fair replay and measured runtime contract."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

from omusa.partitioners.gate_dag import (
    DEFAULT_METHODS,
    merge_is_acyclic,
    partition_gates,
    topological_order,
    validate_partition,
)
from omusa.partitioning_assessment import assess_trace, summarize_measurements
from omusa.quantum_circuit import QuantumCircuitGenerator, _cluster_gates


def payload():
    # Two independent chains, then a join and another interaction. Interleaving
    # gate order makes contiguous packing meaningfully different from locality.
    qs = [[0], [2], [0, 1], [2, 3], [0], [2], [1, 2], [0, 3]]
    last, edges = {}, []
    for i, operands in enumerate(qs):
        for q in operands:
            if q in last:
                edges.append((last[q], i))
            last[q] = i
    return {
        "num_qubits": 4,
        "depth": 5,
        "gates": [
            {"name": "cx" if len(q) == 2 else "h", "qubits": q, "time_ns": 100}
            for q in qs
        ],
        "edges": edges,
    }


def trace():
    p = payload()
    groups, _ = partition_gates(p["gates"], p["edges"], 4, 2)
    gen = QuantumCircuitGenerator(num_qcores=1, qcore_capacity=2)
    job, specs = gen.materialize_gate_clusters(p["gates"], p["edges"], 4, groups)
    from omusa.workload_trace import _job_to_dict

    event = {
        "job": _job_to_dict(job),
        "job_id": 0,
        "arrival_time": 1234.0,
        "deadline": 99999.0,
        "relative_deadline": 98765.0,
        "generated_family": "test",
        "subjob_specs": specs,
        "gate_dag_payload": p,
    }
    return {"seed": 44, "jobs": [event]}


@pytest.mark.parametrize("method", DEFAULT_METHODS)
def test_partition_and_subjobs_preserve_all_gates_dependencies_and_capacity(method):
    p = payload()
    groups, stats = partition_gates(p["gates"], p["edges"], 4, 2, method, max_subjobs=1)
    assignment = validate_partition(p["gates"], p["edges"], groups, 2)
    job, specs = QuantumCircuitGenerator(
        num_qcores=1, qcore_capacity=2
    ).materialize_gate_clusters(p["gates"], p["edges"], 4, groups)
    assert sum(s["gate_count"] for s in specs) == len(p["gates"])
    assert sorted(g for s in specs for g in s["gate_indices"]) == list(
        range(len(p["gates"]))
    )
    for u, v in p["edges"]:
        cu, cv = assignment[u], assignment[v]
        assert cu == cv or cv in specs[cu]["successors"]
    for s in specs:
        assert s["num_qubits_used"] <= 2
        assert sum(s["shared_qubits_out"].values()) <= s["num_qubits_used"]
        for dest, qubits in s["transferred_qubits_out"].items():
            assert set(qubits) <= set(s["qubits_used"]) & set(
                specs[dest]["qubits_used"]
            )
    topological_order(len(specs), job.dag_edges)
    assert stats["partitioning_time_ms"] > 0
    assert stats["subjob_target_exceeded"] is True


def test_nonconvex_merge_is_rejected_and_materializer_never_erases_edges():
    gates = [{"qubits": [0], "time_ns": 10}] * 3
    edges = [(0, 1), (1, 2)]
    assert not merge_is_acyclic([0, 1, 2], edges, 2, 0)
    assert merge_is_acyclic([0, 1, 2], edges, 1, 0)
    with pytest.raises(ValueError, match="cycle"):
        QuantumCircuitGenerator(
            num_qcores=1, qcore_capacity=1
        ).materialize_gate_clusters(gates, edges, 1, [[0, 2], [1]])


def test_streaming_merge_phase_cannot_create_cycle():
    # Force three qubit-limited clusters. End groups overlap, but merging them
    # closes a dependency cycle through the middle cluster.
    gates = [{"qubits": q, "time_ns": 10} for q in [[0, 1], [1, 2], [0, 1]]]
    edges = [(0, 1), (1, 2)]
    groups = _cluster_gates(gates, edges, 3, 2, max_subjobs=1)
    validate_partition(gates, edges, groups, 2)
    assert len(groups) == 3


def test_matched_trace_is_immutable_and_every_operation_is_measured():
    source = trace()
    before = deepcopy(source)
    variants, rows = assess_trace(source, list(DEFAULT_METHODS), 2, repeats=3)
    assert source == before
    assert len(rows) == len(DEFAULT_METHODS) * 3
    for method, variant in variants.items():
        event = variant["jobs"][0]
        original = source["jobs"][0]
        for key in (
            "arrival_time",
            "deadline",
            "relative_deadline",
            "gate_dag_payload",
        ):
            assert event[key] == original[key]
        assert event["job"]["min_latency"] == original["job"]["min_latency"]
        samples = [r for r in rows if r["partitioner"] == method]
        assert len({r["partition_signature"] for r in samples}) == 1
        assert all(
            r["partitioning_pipeline_time_ms"] >= r["partitioning_time_ms"] > 0
            for r in samples
        )
        summary = summarize_measurements(samples, 0.001)
        assert summary["partitioning_operations"] == 3
        assert summary["partitioned_circuits"] == 1
        assert (
            summary["max_partitioning_time_ms"]
            >= summary["median_partitioning_time_ms"]
        )
        assert summary["avg_num_subjobs"] == len(event["subjob_specs"])
    assert len({tuple(r["partition_gate_sizes"]) for r in rows}) > 1


def test_reject_cached_only_or_transformed_traces():
    source = trace()
    del source["jobs"][0]["gate_dag_payload"]
    with pytest.raises(ValueError, match="original gates"):
        assess_trace(source, ["OMUSA"], 2)
    source = trace()
    source["jobs"][0]["communication_pressure"] = True
    with pytest.raises(ValueError):
        assess_trace(source, ["OMUSA"], 2)


@pytest.mark.parametrize("method", DEFAULT_METHODS)
def test_invalid_dag_and_oversize_gate_fail(method):
    with pytest.raises(ValueError, match="cycle"):
        partition_gates([{"qubits": [0]}] * 2, [(0, 1), (1, 0)], 1, 1, method)
    with pytest.raises(ValueError, match="wider"):
        partition_gates([{"qubits": [0, 1]}], [], 2, 1, method)
    groups, _ = partition_gates([], [], 0, 2, method)
    assert groups == []


def test_heavy_edge_budget_is_enforced():
    p = payload()
    _, stats = partition_gates(
        p["gates"], p["edges"], 4, 4, "HEAVY_EDGE", rounds=2, candidate_budget=1
    )
    assert stats["rounds"] <= 2
    assert stats["candidate_checks"] <= 2
    assert stats["candidate_budget_exhausted_rounds"] > 0


def test_optional_metis_produces_executable_fragments():
    pytest.importorskip("pymetis")
    p = payload()
    groups, stats = partition_gates(p["gates"], p["edges"], 4, 2, "METIS", seed=44)
    validate_partition(p["gates"], p["edges"], groups, 2)
    assert stats["metis_requested_parts"] == 2
    assert stats["metis_repair_extra_parts"] >= 0


def test_control_dependencies_survive_materialization():
    gates = [{"qubits": [0], "time_ns": 100}, {"qubits": [1], "time_ns": 100}]
    job, specs = QuantumCircuitGenerator(
        num_qcores=1, qcore_capacity=1
    ).materialize_gate_clusters(gates, [(0, 1)], 2, [[0], [1]])
    assert job.dag_edges == [(0, 1)]
    assert specs[0]["shared_qubits_out"] == {1: 0}


def test_new_generator_methods_and_pool_signatures():
    signatures = []
    for method in DEFAULT_METHODS:
        generator = QuantumCircuitGenerator(
            num_qcores=1, qcore_capacity=32, partitioner=method, pool_size=0
        )
        assert generator.spatial_partitioner is None
        signatures.append(generator._pool_cache_signature()["gate_partitioner"])
    assert len(set(signatures)) == len(DEFAULT_METHODS)


def test_windowed_quantum_swaps_preserve_capacity_and_reduce_cut():
    from collections import Counter
    from omusa.partitioners.windowed import cut, improve_swaps, windowed_labels

    weights = Counter({(0, 2): 7, (1, 3): 8, (0, 1): 1})
    initial = [0, 0, 1, 1]
    stats = {
        "qubit_swap_candidate_checks": 0,
        "qubit_swaps": 0,
        "swap_budget_reached_windows": 0,
    }
    improved = improve_swaps(weights, initial, 8, stats)
    assert sorted(improved) == sorted(initial)
    assert cut(weights, improved) < cut(weights, initial)
    assert initial == [0, 0, 1, 1]
    p = payload()
    labels, stats = windowed_labels(
        p["gates"], topological_order(len(p["gates"]), p["edges"]), 4, 2, window_size=1
    )
    assert len(labels) == len(p["gates"])
    assert stats["wbcp_windows"] == 4
    assert (
        stats["wbcp_allocation_objective"]
        == stats["wbcp_allocation_cut"] + stats["wbcp_migrated_qubits"]
    )


def test_full_training_plan_matches_requested_matrix_and_never_compares_schedulers():
    import sys

    path = (
        Path(__file__).resolve().parents[1] / "scripts/run_partitioning_assessment.py"
    )
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("partitioning_training_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    args = runner.parser().parse_args([])
    stages = runner.plan(args)
    training = [s for s in stages if s["name"].endswith(("/core", "/joint"))]
    testing = [s for s in stages if s["name"].endswith("/test")]
    assert args.meshes == ["3x3", "6x6"]
    assert args.costs == [100, 5000]
    assert len(training) == 2 * 2 * 2 * len(args.partitioners)
    assert len(testing) == 2 * 2 * len(args.partitioners)
    for stage in training:
        cmd = stage["command"]
        assert cmd[cmd.index("--updates") + 1] == "300"
        assert "--skip-test" in cmd
        assert "--partitioner" in cmd
        assert "--population" in cmd
    assert all(
        "evaluate_omusa_categorical.py" not in " ".join(s["command"]) for s in testing
    )
    assert runner.counts(args) == {
        "train": 2000,
        "validation": 256,
        "test": 512,
        "final": 4096,
    }


def test_fast_training_profile_keeps_matched_costs_and_substantially_reduces_work():
    import sys

    path = (
        Path(__file__).resolve().parents[1] / "scripts/run_partitioning_assessment.py"
    )
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("partitioning_fast_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    full = runner.parser().parse_args([])
    fast = runner.apply_profile(runner.parser().parse_args(["--fast"]))
    assert fast.out.name == "partitioning-fast"
    assert fast.meshes == ["3x3"] and fast.costs == [100, 5000]
    assert fast.partitioners == ["OMUSA", "WBCP", "METIS", "CONTIGUOUS"]
    assert runner.counts(fast) == {
        "train": 64,
        "validation": 32,
        "test": 4,
        "final": 64,
    }
    stages = runner.plan(fast)
    training = [s for s in stages if s["name"].endswith(("/core", "/joint"))]
    assert len(stages) == 29 and len(training) == 16
    assert all(
        s["command"][s["command"].index("--updates") + 1] == "10" for s in training
    )
    assert all("--fast" in s["command"] for s in stages if s not in training)
    full_rollouts = 48 * full.updates * full.paired * full.episodes_per_update
    fast_rollouts = 16 * fast.updates * fast.paired * fast.episodes_per_update
    assert full_rollouts // fast_rollouts == 720
    assert runner.counts(full)["test"] == 512
