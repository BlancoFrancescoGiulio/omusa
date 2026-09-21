import json
from types import SimpleNamespace

import numpy as np

from omusa.qgen_adapter import QGEN_FAMILIES, generate_qgen_circuit
from omusa.quantum_circuit import QuantumCircuitGenerator
from omusa.workload_trace import (
    retime_workload_trace,
    validate_deadline_regimes,
)


def test_qgen_generation_is_deterministic():
    first, info_first = generate_qgen_circuit(12, family="qgen_qaoa", seed=123)
    second, info_second = generate_qgen_circuit(12, family="qgen_qaoa", seed=123)
    assert info_first.family == info_second.family == "qgen_qaoa"
    assert first == second


def test_all_qgen_families_respect_cluster_cap():
    widths = {
        "qgen_grover": 8,
        "qgen_quantum_counting": 8,
        "qgen_quantum_walk": 11,
        "qgen_qpe": 10,
        "qgen_shor": 10,
        "qgen_teleportation": 15,
    }
    for index, family in enumerate(QGEN_FAMILIES):
        width = widths.get(family, 16)
        generator = QuantumCircuitGenerator(
            num_qcores=4,
            qcore_capacity=32,
            min_qubits=width,
            max_logical_qubits=width,
            max_subjob_qubits=9,
            max_subjobs=80,
            family=family,
            generator_backend="qgen",
            store_pool_visuals=False,
            rng=np.random.default_rng(100 + index),
        )
        _, specs = generator.generate_circuit()
        assert specs
        assert max(spec["num_qubits_used"] for spec in specs) <= 9
        assert {spec["family"] for spec in specs} == {family}


def test_preclustered_pool_cache_is_reused(tmp_path):
    cache = tmp_path / "pool.pkl.gz"
    common = dict(
        num_qcores=9,
        qcore_capacity=32,
        min_qubits=4,
        max_logical_qubits=32,
        max_subjob_qubits=9,
        max_subjobs=80,
        pool_size=8,
        store_pool_visuals=False,
        generator_backend="qgen",
        pool_cache_path=cache,
        pool_seed=999,
    )
    first = QuantumCircuitGenerator(**common, rng=np.random.default_rng(5))
    second = QuantumCircuitGenerator(**common, rng=np.random.default_rng(5))
    assert cache.is_file()

    def snapshot(generator):
        job, specs = generator.generate_circuit()
        return (
            job.num_logical_qubits,
            job.num_subjobs,
            json.dumps(specs, sort_keys=True),
        )

    assert snapshot(first) == snapshot(second)


def test_retime_changes_only_deadlines():
    trace = {
        "deadline_tightness": "loose",
        "deadline_factor": 4.0,
        "jobs": [
            {
                "arrival_time": 12.0,
                "deadline": 412.0,
                "relative_deadline": 400.0,
                "deadline_tightness": "loose",
                "job": {"min_latency": 100.0},
                "subjob_specs": [{"subjob_id": 0, "family": "qgen_qaoa"}],
            }
        ],
    }
    config = SimpleNamespace(
        scheduling_period=10.0,
        min_deadline_period_factor=3.2,
    )
    retimed = retime_workload_trace(trace, config, "tight")
    assert retimed["jobs"][0]["subjob_specs"] == trace["jobs"][0]["subjob_specs"]
    assert retimed["jobs"][0]["relative_deadline"] == 200.0
    assert retimed["jobs"][0]["deadline"] == 212.0
    assert trace["jobs"][0]["deadline"] == 412.0


def test_period_aware_deadlines_keep_regimes_distinct():
    trace = {
        "jobs": [
            {
                "arrival_time": 12.0,
                "job": {"min_latency": 100.0},
                "subjob_specs": [],
            }
        ],
    }
    config = SimpleNamespace(
        scheduling_period=1000.0,
        deadline_policy="period_aware",
        deadline_period_scale=1.0,
        deadline_min_periods=0.5,
        deadline_factors={"loose": 2.3, "medium": 1.9, "tight": 1.5},
    )
    audit = validate_deadline_regimes(trace, config, ["loose", "medium", "tight"])
    assert audit["collapsed_pairs"] == []
    assert (
        audit["regimes"]["loose"]["median_ns"]
        > audit["regimes"]["medium"]["median_ns"]
        > audit["regimes"]["tight"]["median_ns"]
    )
