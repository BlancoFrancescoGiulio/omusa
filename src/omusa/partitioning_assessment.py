"""Matched gate-DAG partition measurements, separate from scheduler sweeps."""

from copy import deepcopy
from hashlib import sha256
import json
from statistics import mean, median
from time import perf_counter_ns

from omusa.partitioners.gate_dag import (
    partition_gates,
    quotient_edges,
    topological_order,
)
from omusa.quantum_circuit import QuantumCircuitGenerator
from omusa.workload_trace import _job_to_dict, _jsonable, _trace_metadata


def fingerprint(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def partition_quality(payload, clusters, specs):
    gates, edges = payload["gates"], payload["edges"]
    assignment = [0] * len(gates)
    for c, group in enumerate(clusters):
        for g in group:
            assignment[g] = c
    cuts = quotient_edges(assignment, edges)
    order = topological_order(len(clusters), cuts)
    parents = {s["subjob_id"]: s["predecessors"] for s in specs}
    levels, finish = {}, {}
    for c in order:
        levels[c] = 1 + max((levels[p] for p in parents[c]), default=0)
        finish[c] = specs[c]["estimated_exec_time"] + max(
            (finish[p] for p in parents[c]), default=0
        )
    from collections import Counter

    widths = Counter(levels.values())
    critical = max(finish.values(), default=0)
    return {
        "gate_count": len(gates),
        "gate_dag_edges": len(edges),
        "num_qubits": payload["num_qubits"],
        "num_subjobs": len(specs),
        "partition_gate_sizes": [len(c) for c in clusters],
        "partition_qubit_sizes": [s["num_qubits_used"] for s in specs],
        "avg_partition_qubits": (
            mean(s["num_qubits_used"] for s in specs) if specs else 0
        ),
        "max_partition_qubits": max((s["num_qubits_used"] for s in specs), default=0),
        "cross_partition_gate_dependencies": sum(
            assignment[u] != assignment[v] for u, v in edges
        ),
        "boundary_qubit_transfers": sum(
            sum(s["shared_qubits_out"].values()) for s in specs
        ),
        "dag_edges": len(cuts),
        "dag_roots": sum(not p for p in parents.values()),
        "dag_depth": max(levels.values(), default=0),
        "max_topological_generation_width": max(widths.values(), default=0),
        "partition_critical_path_ns": critical,
        "work_over_critical_path": (
            sum(s["estimated_exec_time"] for s in specs) / critical if critical else 0
        ),
    }


def assess_trace(
    trace,
    methods,
    capacity,
    max_subjobs=20,
    repeats=3,
    seed=0,
    rounds=8,
    candidate_budget=2000,
):
    """Repartition every original circuit, never time cached SubJobs.

    Interleave method order by circuit/repetition to reduce systematic warm-up
    bias. Inputs, deadlines and ideal latency references remain identical.
    Returned rows contain *all* timed operations; traces use repetition zero.
    """
    if repeats < 1 or not methods or len(set(methods)) != len(methods):
        raise ValueError("Positive repeats and distinct partitioners are required")
    if not trace.get("jobs"):
        raise ValueError("Partition assessment requires a nonempty workload")
    for event in trace["jobs"]:
        if event.get("communication_pressure") or "gate_dag_payload" not in event:
            raise ValueError(
                "Regenerate an unmodified trace with include_gate_dag_payload=true; cached SubJobs cannot reconstruct original gates"
            )
        if not event["gate_dag_payload"]["gates"]:
            raise ValueError(
                "Empty gate circuits are not supported by this executable assessment"
            )
    variants = {method: deepcopy(trace) for method in methods}
    generator = QuantumCircuitGenerator(
        num_qcores=1, qcore_capacity=capacity, max_subjob_qubits=capacity, pool_size=0
    )
    measurements = []
    for index, event in enumerate(trace["jobs"]):
        payload = event["gate_dag_payload"]
        expected_hashes = {}
        quality = {}
        for repetition in range(repeats):
            shift = (index + repetition) % len(methods)
            for method in methods[shift:] + methods[:shift]:
                clusters, stats = partition_gates(
                    payload["gates"],
                    payload["edges"],
                    payload["num_qubits"],
                    capacity,
                    method,
                    max_subjobs,
                    seed,
                    rounds,
                    candidate_budget,
                )
                started = perf_counter_ns()
                job, specs = generator.materialize_gate_clusters(
                    payload["gates"],
                    payload["edges"],
                    payload["num_qubits"],
                    clusters,
                    event.get("generated_family"),
                    payload.get("depth", 0),
                )
                adapter_ms = (perf_counter_ns() - started) / 1e6
                signature = fingerprint(clusters)
                if method in expected_hashes and expected_hashes[method] != signature:
                    raise ValueError(
                        f"Non-deterministic partition for {method}, circuit {index}"
                    )
                expected_hashes[method] = signature
                if repetition == 0:
                    quality[method] = partition_quality(payload, clusters, specs)
                    job.job_id = event["job"]["job_id"]
                    job.min_latency = event["job"]["min_latency"]
                    target = variants[method]["jobs"][index]
                    target["job"] = _job_to_dict(job)
                    target["subjob_specs"] = _jsonable(specs)
                    target["metadata"] = dict(
                        target.get("metadata", {}), **_trace_metadata(job, specs)
                    )
                    target["partitioner"] = method
                    target["partition_signature"] = signature
                measurements.append(
                    dict(
                        stats,
                        **quality[method],
                        circuit_index=index,
                        job_id=event["job"]["job_id"],
                        repeat=repetition,
                        family=event.get("generated_family"),
                        partition_signature=signature,
                        circuit_signature=fingerprint(payload),
                        materialization_time_ms=adapter_ms,
                        partitioning_pipeline_time_ms=stats["partitioning_time_ms"]
                        + adapter_ms,
                        arrival_time_ns=event["arrival_time"],
                        relative_deadline_ns=event["relative_deadline"],
                    )
                )
    for method, variant in variants.items():
        variant.update(
            partitioner=method,
            max_subjob_qubits=capacity,
            max_subjobs_per_job_observed=max(
                len(e["subjob_specs"]) for e in variant["jobs"]
            ),
            subjob_limit_violation_jobs=sum(
                len(e["subjob_specs"]) > max_subjobs for e in variant["jobs"]
            ),
        )
    return variants, measurements


def summarize_measurements(rows, online_budget_ms):
    """Aggregate actual samples, with circuit-level medians for budget metrics."""
    import numpy as np

    if not rows or online_budget_ms <= 0:
        raise ValueError("Measurements and a positive online budget are required")
    result = {
        "partitioning_operations": len(rows),
        "partitioned_circuits": len({r["circuit_index"] for r in rows}),
        "online_budget_ms": online_budget_ms,
    }
    for key in (
        "partitioning_time_ms",
        "materialization_time_ms",
        "partitioning_pipeline_time_ms",
    ):
        samples = [r[key] for r in rows]
        for label, value in [
            ("avg", mean(samples)),
            ("median", median(samples)),
            ("max", max(samples)),
            ("p95", float(np.percentile(samples, 95))),
        ]:
            result[f"{label}_{key}"] = value
    circuits = [r for r in rows if r["repeat"] == 0]
    for key in (
        "num_subjobs",
        "avg_partition_qubits",
        "max_partition_qubits",
        "cross_partition_gate_dependencies",
        "boundary_qubit_transfers",
        "dag_edges",
        "dag_roots",
        "dag_depth",
        "max_topological_generation_width",
        "partition_critical_path_ns",
        "work_over_critical_path",
    ):
        result[f"avg_{key}"] = mean(r[key] for r in circuits)
    result["subjob_target_exceeded_circuits"] = sum(
        r["subjob_target_exceeded"] for r in circuits
    )
    result["coarsening_budget_exhausted_circuits"] = sum(
        r["candidate_budget_exhausted_rounds"] > 0 for r in circuits
    )
    medians = {
        r["circuit_index"]: median(
            x["partitioning_pipeline_time_ms"]
            for x in rows
            if x["circuit_index"] == r["circuit_index"]
        )
        for r in circuits
    }
    result["pipeline_budget_exceeded_fraction"] = mean(
        t > online_budget_ms for t in medians.values()
    )
    result["avg_pipeline_to_deadline_ratio"] = mean(
        medians[r["circuit_index"]] / max(r["relative_deadline_ns"] / 1e6, 1e-12)
        for r in circuits
    )
    # Explicit single-worker serial CPU queue model; not an OMUSA simulation.
    finish, max_lag = 0.0, 0.0
    for r in sorted(circuits, key=lambda x: (x["arrival_time_ns"], x["circuit_index"])):
        arrival = r["arrival_time_ns"] / 1e6
        finish = max(finish, arrival) + medians[r["circuit_index"]]
        max_lag = max(max_lag, finish - arrival)
    result["estimated_serial_partition_worker_max_response_ms"] = max_lag
    return result
