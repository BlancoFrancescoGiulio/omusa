"""Deterministic workload traces for lightweight OMUSA experiments."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np

from omusa.deadline_policy import (
    deadline_factor as resolve_deadline_factor,
    policy_metadata,
    relative_deadline as compute_relative_deadline,
)
from omusa.job import Job
from omusa.quantum_circuit import QuantumCircuitGenerator
from omusa import utils

TRACE_SCHEMA_VERSION = 1


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _job_to_dict(job: Job) -> Dict[str, Any]:
    return {
        "job_id": job.job_id,
        "num_logical_qubits": job.num_logical_qubits,
        "circuit_depth": job.circuit_depth,
        "min_latency": job.min_latency,
        "num_subjobs": job.num_subjobs,
        "dag_edges": _jsonable(job.dag_edges),
    }


def _job_from_dict(data: Dict[str, Any]) -> Job:
    return Job(
        job_id=int(data.get("job_id", -1)),
        num_logical_qubits=int(data["num_logical_qubits"]),
        circuit_depth=int(data.get("circuit_depth", 0)),
        min_latency=float(data.get("min_latency", 0.0)),
        num_subjobs=int(data.get("num_subjobs", 1)),
        dag_edges=[tuple(edge) for edge in data.get("dag_edges", [])],
    )


def _subjob_peak_live_qubits(spec: Dict[str, Any]) -> int:
    lifetimes = spec.get("qubit_lifetimes") or {}
    if not lifetimes:
        return int(spec.get("num_qubits_used", 0))

    events = []
    for raw in lifetimes.values():
        start, end = float(raw[0]), float(raw[1])
        if end <= start:
            continue
        events.append((start, 1))
        events.append((end, -1))
    live = 0
    peak = 0
    for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
        live += delta
        peak = max(peak, live)
    return peak


def _trace_metadata(job: Job, specs: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    specs = list(specs)
    subjob_qubits = [int(s.get("num_qubits_used", 0)) for s in specs]
    boundary_widths = [
        sum(int(v) for v in (s.get("shared_qubits_out") or {}).values()) for s in specs
    ]
    peak_subjob_live = [_subjob_peak_live_qubits(s) for s in specs]
    peak_live = max(peak_subjob_live, default=job.num_logical_qubits)
    nominal = max(int(job.num_logical_qubits), 1)
    return {
        "nominal_width": int(job.num_logical_qubits),
        "depth": int(job.circuit_depth),
        "gate_count": int(sum(s.get("gate_count", 0) for s in specs)),
        "num_subjobs": len(specs),
        "avg_subjob_qubits": (
            float(sum(subjob_qubits) / len(subjob_qubits)) if subjob_qubits else 0.0
        ),
        "max_subjob_qubits": max(subjob_qubits, default=0),
        "avg_boundary_width": (
            float(sum(boundary_widths) / len(boundary_widths))
            if boundary_widths
            else 0.0
        ),
        "max_boundary_width": max(boundary_widths, default=0),
        "peak_subjob_live_qubits": int(peak_live),
        "estimated_reuse_potential": max(
            0.0, float(nominal - peak_live) / float(nominal)
        ),
        "family": specs[0].get("family") if specs else None,
    }


def materialize_trace_job(event: Dict[str, Any]) -> Tuple[Job, list]:
    """Return a fresh ``(Job, subjob_specs)`` pair from one trace event."""
    return (
        _job_from_dict(event["job"]),
        copy.deepcopy(event["subjob_specs"]),
    )


def load_workload_trace(path: str | Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def save_workload_trace(trace: Dict[str, Any], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(trace, f, indent=2, sort_keys=True)


DEFAULT_SIZE_RANGES = {
    "small": (0.25, 0.50),
    "medium": (0.50, 0.90),
    "large": (0.90, 1.30),
    "oversize": (1.00, 1.50),
    "hyper_oversize": (2.00, 3.00),
}


def _range_for_size_class(
    capacity: int, size_class: str, size_ranges: Dict[str, Any] | None = None
) -> tuple[int, int]:
    ranges = dict(DEFAULT_SIZE_RANGES)
    if size_ranges:
        for name, raw in size_ranges.items():
            if raw is None:
                continue
            low, high = raw
            ranges[str(name)] = (float(low), float(high))
    low, high = ranges.get(size_class, ranges["medium"])
    return (
        max(1, int(np.floor(low * capacity))),
        max(1, int(np.ceil(high * capacity))),
    )


def _sample_size_class(rng, weights: Dict[str, float]) -> str:
    names = list(weights) or ["small", "medium", "large", "oversize"]
    probs = np.array([max(0.0, float(weights[n])) for n in names], dtype=float)
    if probs.sum() <= 0:
        probs = np.ones(len(names), dtype=float)
    probs /= probs.sum()
    return str(rng.choice(names, p=probs))


def _sample_weighted_key(rng, weights: Dict[str, float]) -> str:
    names = list(weights)
    probs = np.array([max(0.0, float(weights[n])) for n in names], dtype=float)
    if not names or probs.sum() <= 0:
        return "medium_reuse"
    probs /= probs.sum()
    return str(rng.choice(names, p=probs))


def _family_for_reuse_class(rng, reuse_class: str) -> str:
    """Map Milestone-1 reuse labels onto currently implemented families.

    TODO: add a genuine dense-dependency low-reuse synthetic family. For now
    the trace records both the requested class and the concrete Q-gen family.
    """
    if reuse_class == "high_reuse":
        return "qaoa_maxcut"
    if reuse_class == "low_reuse":
        return "vqc_style"
    return str(rng.choice(["vqe_hwe", "vqc_style"]))


def _deadline_factor(name: str, config=None) -> float:
    """Backward-compatible wrapper around the shared deadline policy."""
    return resolve_deadline_factor(name, config)


def _cycled_qubits(start: int, count: int, width: int) -> list[int]:
    if width <= 0 or count <= 0:
        return []
    return [int((start + offset) % width) for offset in range(count)]


def _apply_communication_pressure(
    job: Job,
    specs: list[Dict[str, Any]],
    core_capacity: int,
    experiment_config: Dict[str, Any],
    rng,
) -> bool:
    """Make one trace job communication-pressure oriented.

    This keeps the workload fair by changing the circuit trace itself, not the
    scheduler.  The transformed job has a mostly serial SubJob chain with
    relatively large fragments and high boundary width.  A scheduler can still
    keep the chain local, but spreading it across cores becomes communication
    expensive and deadline-relevant.
    """
    if len(specs) < int(experiment_config.get("communication_pressure_min_subjobs", 3)):
        return False
    max_subjobs = int(experiment_config.get("communication_pressure_max_subjobs", 0))
    if max_subjobs > 0 and len(specs) > max_subjobs:
        return False

    width = int(job.num_logical_qubits)
    if width <= 1:
        return False

    fragment_fraction = float(
        experiment_config.get("communication_pressure_subjob_qubit_fraction", 0.70)
    )
    boundary_fraction = float(
        experiment_config.get("communication_pressure_boundary_fraction", 0.45)
    )
    max_fragment = int(
        experiment_config.get(
            "communication_pressure_max_subjob_qubits",
            max(1, core_capacity - 1),
        )
    )
    fragment_qubits = max(
        1,
        min(
            width,
            core_capacity,
            max_fragment,
            int(np.ceil(fragment_fraction * core_capacity)),
        ),
    )
    boundary_qubits = max(
        1,
        min(fragment_qubits, int(np.ceil(boundary_fraction * fragment_qubits))),
    )
    if fragment_qubits <= boundary_qubits:
        return False

    cursor = int(rng.integers(0, max(width, 1)))
    previous_boundary: list[int] = []
    ordered = sorted(
        specs,
        key=lambda s: (
            float(s.get("topological_rank", 0.0)),
            int(s.get("subjob_id", 0)),
        ),
    )

    for idx, spec in enumerate(ordered):
        new_qubits_needed = fragment_qubits - (len(previous_boundary) if idx > 0 else 0)
        fresh = _cycled_qubits(cursor, new_qubits_needed, width)
        cursor += max(new_qubits_needed, 1)
        qubits = list(dict.fromkeys(previous_boundary + fresh))
        if len(qubits) < fragment_qubits:
            for q in _cycled_qubits(cursor, fragment_qubits - len(qubits), width):
                if q not in qubits:
                    qubits.append(q)
            cursor += fragment_qubits
        qubits = qubits[:fragment_qubits]

        duration = max(1, int(spec.get("estimated_exec_time", 1)))
        spec["subjob_id"] = idx
        spec["num_qubits_used"] = len(qubits)
        spec["qubits_used"] = sorted(qubits)
        spec["qubit_lifetimes"] = {int(q): [0.0, float(duration)] for q in qubits}
        spec["topological_rank"] = idx / max(1, len(ordered) - 1)
        spec["predecessors"] = [idx - 1] if idx > 0 else []
        spec["successors"] = [idx + 1] if idx + 1 < len(ordered) else []
        spec["comm_edges_out"] = 1 if idx + 1 < len(ordered) else 0
        spec["is_last"] = idx + 1 >= len(ordered)
        spec["communication_pressure"] = True

        boundary = qubits[-boundary_qubits:]
        if idx + 1 < len(ordered):
            spec["shared_qubits_out"] = {idx + 1: len(boundary)}
            spec["transferred_qubits_out"] = {idx + 1: list(boundary)}
        else:
            spec["shared_qubits_out"] = {}
            spec["transferred_qubits_out"] = {}
        previous_boundary = list(boundary)

    specs[:] = ordered
    job.num_subjobs = len(specs)
    job.dag_edges = [(idx, idx + 1) for idx in range(len(specs) - 1)]
    job.min_latency = float(
        sum(max(1, int(s.get("estimated_exec_time", 1))) for s in specs)
    )
    return True


def generate_workload_trace(
    config, experiment_config: Dict[str, Any]
) -> Dict[str, Any]:
    """Generate a deterministic single-core trace from an experiment config."""
    seed = int(experiment_config.get("seed", getattr(config, "seed", 0)))
    rng = np.random.default_rng(seed)

    core_capacity = int(
        experiment_config.get("core_capacity", getattr(config, "qcore_capacity", 32))
    )
    num_jobs = int(experiment_config.get("num_jobs", 100))
    deadline_tightness = str(experiment_config.get("deadline_tightness", "medium"))
    deadline_factor = float(
        experiment_config.get(
            "deadline_factor", _deadline_factor(deadline_tightness, config)
        )
    )
    arrival_rate = float(experiment_config.get("arrival_rate", 1.0))
    scheduling_period = float(getattr(config, "scheduling_period", 1_000_000))
    size_mix = experiment_config.get(
        "size_mix",
        {
            "small": 0.25,
            "medium": 0.35,
            "large": 0.25,
            "oversize": 0.15,
        },
    )
    size_ranges = experiment_config.get("size_ranges", None)
    workload_mix = experiment_config.get(
        "workload_mix",
        {
            "high_reuse": 0.5,
            "medium_reuse": 0.3,
            "low_reuse": 0.2,
        },
    )
    communication_pressure_enabled = bool(
        experiment_config.get("communication_pressure_enabled", False)
    )
    communication_pressure_fraction = float(
        experiment_config.get("communication_pressure_fraction", 0.0)
    )
    communication_pressure_size_classes = set(
        experiment_config.get("communication_pressure_size_classes", ["hyper_oversize"])
    )
    generator_backend = str(
        experiment_config.get(
            "circuit_generator_backend",
            getattr(config, "circuit_generator_backend", "native"),
        )
    ).lower()

    generator = QuantumCircuitGenerator(
        num_qcores=1,
        qcore_capacity=core_capacity,
        max_logical_qubits=max(
            1, int(experiment_config.get("max_logical_qubits", core_capacity))
        ),
        max_circuit_depth=int(getattr(config, "max_circuit_depth", 10)),
        min_circuit_depth=int(getattr(config, "min_circuit_depth", 3)),
        min_qubits=int(getattr(config, "min_qubits", 4)),
        max_subjobs=int(getattr(config, "max_subjobs_per_job", 20)),
        max_subjob_qubits=min(
            int(getattr(config, "max_subjob_qubits", core_capacity)),
            core_capacity,
        ),
        teledata_cost=int(getattr(config, "teledata_cost", 0)),
        pool_size=0,
        store_pool_visuals=False,
        generator_backend=generator_backend,
        qgen_root=experiment_config.get(
            "qgen_root", getattr(config, "qgen_root", None)
        ),
        subjob_limit_policy=experiment_config.get(
            "subjob_limit_policy", getattr(config, "subjob_limit_policy", "report")
        ),
        rng=rng,
    )

    jobs = []
    arrival_time = 0.0
    for jid in range(num_jobs):
        size_class = _sample_size_class(rng, size_mix)
        reuse_class = _sample_weighted_key(rng, workload_mix)
        # For Q-gen, leaving the family open lets the adapter sample the full
        # scalability-safe suite (including bounded algorithms at small
        # widths).  The actual family is recorded below for stratified paper
        # analysis.  Native milestone traces retain their reuse-class map.
        requested_family = (
            None
            if generator_backend == "qgen"
            else _family_for_reuse_class(rng, reuse_class)
        )
        min_q, max_q = _range_for_size_class(core_capacity, size_class, size_ranges)
        generator.min_qubits = max(1, min_q)
        generator.max_logical_qubits = max(generator.min_qubits, max_q)
        generator.family = requested_family

        job, specs = generator.generate_circuit()
        job.job_id = jid
        communication_pressure = False
        if (
            communication_pressure_enabled
            and size_class in communication_pressure_size_classes
            and rng.random() < communication_pressure_fraction
        ):
            communication_pressure = _apply_communication_pressure(
                job, specs, core_capacity, experiment_config, rng
            )
        relative_deadline = compute_relative_deadline(
            float(job.min_latency),
            deadline_factor,
            scheduling_period,
            config,
        )
        deadline = arrival_time + relative_deadline
        metadata = _trace_metadata(job, specs)
        event_seed = int(rng.integers(0, 2**31))
        jobs.append(
            {
                "job_id": jid,
                "tenant_id": (
                    int(rng.integers(0, int(getattr(config, "num_tenants", 0))))
                    if int(getattr(config, "num_tenants", 0)) > 0
                    else None
                ),
                "arrival_time": float(arrival_time),
                "deadline": float(deadline),
                "relative_deadline": float(relative_deadline),
                "deadline_tightness": deadline_tightness,
                "size_class": size_class,
                "requested_reuse_class": reuse_class,
                "requested_family": requested_family,
                "generated_family": metadata.get("family"),
                "communication_pressure": communication_pressure,
                "seed": event_seed,
                "job": _job_to_dict(job),
                "subjob_specs": _jsonable(specs),
                "metadata": metadata,
            }
        )

        if experiment_config.get("include_circuit_payload", False):
            from omusa.partitioners.static_subjobs import circuit_payload

            if generator.last_qiskit_circuit is None:
                raise ValueError(
                    "Original circuit unavailable for native partition comparison"
                )
            jobs[-1]["circuit_payload"] = circuit_payload(generator.last_qiskit_circuit)

        if experiment_config.get("include_gate_dag_payload", False):
            # Exact representation used by OMUSA, before any partitioning.
            from omusa.quantum_circuit import _build_gate_dag

            if generator.last_qiskit_circuit is None or communication_pressure:
                raise ValueError(
                    "Original gate DAG unavailable for partition assessment"
                )
            gates, edges, width = _build_gate_dag(generator.last_qiskit_circuit)
            jobs[-1]["gate_dag_payload"] = {
                "gates": gates,
                "edges": edges,
                "num_qubits": width,
                "depth": job.circuit_depth,
            }

        if arrival_rate <= 0:
            interarrival = scheduling_period
        else:
            interarrival = float(rng.exponential(scheduling_period / arrival_rate))
        arrival_time += interarrival

    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "seed": seed,
        "single_core": True,
        "core_capacity": core_capacity,
        "num_jobs": num_jobs,
        "deadline_tightness": deadline_tightness,
        "deadline_formula": ("see deadline_policy and deadline_policy_parameters"),
        "deadline_factor": deadline_factor,
        "deadline_policy": str(getattr(config, "deadline_policy", "legacy_floor")),
        "deadline_policy_parameters": policy_metadata(config),
        "arrival_rate": arrival_rate,
        "cluster_size_fraction": float(
            experiment_config.get(
                "cluster_size_fraction",
                getattr(config, "cluster_size_fraction", 1.0),
            )
        ),
        "max_subjob_qubits": int(
            experiment_config.get(
                "max_subjob_qubits",
                getattr(config, "max_subjob_qubits", core_capacity),
            )
        ),
        "max_subjobs_per_job": int(getattr(config, "max_subjobs_per_job", 20)),
        "subjob_limit_policy": str(
            experiment_config.get(
                "subjob_limit_policy", getattr(config, "subjob_limit_policy", "report")
            )
        ),
        "max_subjobs_per_job_observed": int(
            max(
                (len(event.get("subjob_specs", [])) for event in jobs),
                default=0,
            )
        ),
        "subjob_limit_violation_jobs": int(
            sum(
                len(event.get("subjob_specs", []))
                > int(getattr(config, "max_subjobs_per_job", 20))
                for event in jobs
            )
        ),
        "effective_cluster_size_fraction": float(
            experiment_config.get(
                "effective_cluster_size_fraction",
                int(
                    experiment_config.get(
                        "max_subjob_qubits",
                        getattr(config, "max_subjob_qubits", core_capacity),
                    )
                )
                / max(float(core_capacity), 1.0),
            )
        ),
        "size_mix": size_mix,
        "size_ranges": size_ranges or DEFAULT_SIZE_RANGES,
        "workload_mix": workload_mix,
        "circuit_generator_backend": generator_backend,
        "communication_pressure_enabled": communication_pressure_enabled,
        "communication_pressure_fraction": communication_pressure_fraction,
        "communication_pressure_size_classes": sorted(
            communication_pressure_size_classes
        ),
        "jobs": jobs,
    }


def retime_workload_trace(
    trace: Dict[str, Any],
    config,
    deadline_tightness: str,
) -> Dict[str, Any]:
    """Copy a trace and change only its deadline regime.

    Circuit generation, clustering, arrivals, tenants, and communication
    pressure remain bit-for-bit identical.  This avoids regenerating the same
    expensive Q-gen DAG once for every deadline setting.
    """
    result = copy.deepcopy(trace)
    deadline_tightness = str(deadline_tightness)
    factor = _deadline_factor(deadline_tightness, config)
    scheduling_period = float(getattr(config, "scheduling_period", 1_000_000))
    for event in result.get("jobs", []):
        arrival = float(event.get("arrival_time", 0.0))
        min_latency = float(event.get("job", {}).get("min_latency", 0.0))
        relative = compute_relative_deadline(
            min_latency,
            factor,
            scheduling_period,
            config,
        )
        event["relative_deadline"] = float(relative)
        event["deadline"] = float(arrival + relative)
        event["deadline_tightness"] = deadline_tightness
    result["deadline_tightness"] = deadline_tightness
    result["deadline_factor"] = float(factor)
    result["deadline_policy"] = str(getattr(config, "deadline_policy", "legacy_floor"))
    result["deadline_policy_parameters"] = policy_metadata(config)
    return result


def validate_deadline_regimes(
    trace: Dict[str, Any],
    config,
    deadline_names,
) -> Dict[str, Any]:
    """Audit named regimes and reject a collapsed deadline experiment."""
    names = [str(name) for name in deadline_names]
    vectors = {}
    summary = {}
    for name in names:
        retimed = retime_workload_trace(trace, config, name)
        values = np.asarray(
            [
                float(event.get("relative_deadline", 0.0))
                for event in retimed.get("jobs", [])
            ],
            dtype=float,
        )
        vectors[name] = values
        summary[name] = {
            "factor": float(retimed.get("deadline_factor", 0.0)),
            "minimum_ns": float(values.min()) if values.size else 0.0,
            "median_ns": float(np.median(values)) if values.size else 0.0,
            "p90_ns": float(np.percentile(values, 90)) if values.size else 0.0,
            "maximum_ns": float(values.max()) if values.size else 0.0,
            "unique_deadlines": int(np.unique(values).size),
        }

    collapsed = []
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            if np.array_equal(vectors[left], vectors[right]):
                collapsed.append([left, right])
    audit = {
        "policy": policy_metadata(config),
        "num_jobs": int(len(trace.get("jobs", []))),
        "regimes": summary,
        "collapsed_pairs": collapsed,
    }
    if collapsed:
        pairs = ", ".join(f"{a}/{b}" for a, b in collapsed)
        raise ValueError(
            "Deadline regimes collapse to identical per-job deadlines: "
            f"{pairs}. Adjust deadline policy/factors before running the "
            "experiment."
        )
    return audit


def main():
    parser = argparse.ArgumentParser(description="Generate OMUSA workload trace")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--core-capacity", type=int, default=None)
    parser.add_argument("--deadline-tightness", default=None)
    parser.add_argument("--num-jobs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    data = utils.load_yaml(args.config)
    config_data = data.get("config", data)
    config = utils.Config(**config_data)
    exp = data.get("experiment", {}).copy()
    for key, value in (
        ("core_capacity", args.core_capacity),
        ("deadline_tightness", args.deadline_tightness),
        ("num_jobs", args.num_jobs),
        ("seed", args.seed),
    ):
        if value is not None:
            exp[key] = value
    trace = generate_workload_trace(config, exp)
    save_workload_trace(trace, args.output)


if __name__ == "__main__":
    main()
