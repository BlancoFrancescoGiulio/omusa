"""Dependency-preserving static-partition adapter for the OMUSA SubJob model.

Remote operations use one OMUSA communication unit, not operand migration.
Zero-duration synchronization markers keep source operands retained until the
remote operation completes. These are scheduling events, not extra gates.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

from omusa.job import Job
from omusa.quantum_circuit import (
    QuantumCircuitGenerator,
    _gate_time,
    _prepare_circuit_for_clustering,
    _subjob_exec_time,
    _subjob_qubit_lifetimes,
)


def circuit_payload(circuit):
    """Keep operation order and quantum/classical wire dependencies in a trace.

    Qiskit's gate DAG supplies classical and barrier ordering too. Structured
    control flow must be expanded by the caller, rather than silently erased.
    """
    from qiskit.converters import circuit_to_dag

    prepared = _prepare_circuit_for_clustering(circuit)
    dag = circuit_to_dag(prepared)
    nodes = list(dag.topological_op_nodes())
    positions = {node._node_id: i for i, node in enumerate(nodes)}
    gates = []
    edges = set()
    for i, node in enumerate(nodes):
        op = node.op
        if getattr(op, "blocks", None) or (
            op.name != "barrier" and len(node.qargs) > 2
        ):
            raise ValueError(
                "Static partitioning requires decomposed one/two-qubit operations"
            )
        gates.append(
            {
                "name": op.name,
                "qubits": [prepared.find_bit(q).index for q in node.qargs],
                "clbits": [prepared.find_bit(c).index for c in node.cargs],
                "params": [str(p) for p in op.params],
                "time_ns": (
                    0 if op.name == "barrier" else _gate_time(op.name, len(node.qargs))
                ),
            }
        )
        for pred in dag.predecessors(node):
            if pred._node_id in positions:
                edges.add((positions[pred._node_id], i))
    return {
        "num_qubits": prepared.num_qubits,
        "depth": prepared.depth(),
        "gates": gates,
        "edges": [list(edge) for edge in sorted(edges)],
    }


def build_static_subjobs(payload, partitioner, family=None, job_id=-1):
    """Return (Job, ordinary SubJob specs, static partition result).

    One local gate per chunk is the smallest safe conversion; it cannot create
    cycles by merging spatially related but temporally interleaved operations.
    Every original gate occurs exactly once. Original DAG edges become control
    edges between expanded-operation boundaries. Per-qubit data edges preserve
    retention identities and never cross partition ownership boundaries.
    """
    gates = payload["gates"]
    n = payload["num_qubits"]
    for gate in gates:
        if any(q < 0 or q >= n for q in gate["qubits"]):
            raise ValueError("Gate operand outside circuit")
        if gate["name"] != "barrier" and len(gate["qubits"]) > 2:
            raise ValueError("Undecomposed multi-qubit gate in circuit payload")
    result = partitioner.partition_interactions(
        n,
        (
            g["qubits"]
            for g in gates
            if len(g["qubits"]) == 2 and g["name"] != "barrier"
        ),
    )
    specs = []
    control_edges = set()
    data_edges = defaultdict(set)
    last_use = {}
    boundaries = []

    def node(part, qubits, gate_index=None, remote_source=None):
        sid = len(specs)
        used = sorted(qubits)
        if gate_index is None:
            duration, lifetimes = 0.0, {q: [0.0, 0.0] for q in used}
        else:
            # Reuse OMUSA execution-time/lifetime machinery with local operands.
            local_gate = dict(gates[gate_index], qubits=used)
            duration = _subjob_exec_time([0], [local_gate], [])
            lifetimes = _subjob_qubit_lifetimes([0], [local_gate], [], duration)
        specs.append(
            {
                "subjob_id": sid,
                "num_qubits_used": len(used),
                "qubits_used": used,
                "estimated_exec_time": duration,
                "qubit_lifetimes": lifetimes,
                "static_partition_id": part,
                "remote_source_partition": remote_source,
                "gate_indices": [] if gate_index is None else [gate_index],
                "gate_count": int(gate_index is not None),
                "family": family,
            }
        )
        for q in used:
            if q in last_use:
                data_edges[(last_use[q], sid)].add(q)
            last_use[q] = sid
        return sid

    for index, gate in enumerate(gates):
        qubits = gate["qubits"]
        parts = sorted({result.qubit_to_partition[q] for q in qubits})
        if gate["name"] == "barrier" and len(parts) > 1:
            starts = [
                node(p, [q for q in qubits if result.qubit_to_partition[q] == p])
                for p in parts
            ]
            join = node(parts[0], [])
            control_edges.update((s, join) for s in starts)
            ends = [
                node(p, [q for q in qubits if result.qubit_to_partition[q] == p])
                for p in parts
            ]
            control_edges.update((join, e) for e in ends)
            boundaries.append((starts, ends))
        elif len(parts) == 2:
            source, target = qubits
            p, q = (result.qubit_to_partition[v] for v in qubits)
            before = node(p, [source])
            execute = node(q, [target], index, remote_source=p)
            after = node(p, [source])
            control_edges.update(((before, execute), (execute, after)))
            boundaries.append(([before, execute], [execute, after]))
        else:
            part = parts[0] if parts else 0
            sid = node(part, qubits, None if gate["name"] == "barrier" else index)
            boundaries.append(([sid], [sid]))

    if not specs:
        if n == 0:
            raise ValueError(
                "OMUSA executable circuits require at least one logical qubit"
            )
        node(0, [])

    for pred, succ in payload["edges"]:
        if not (0 <= pred < succ < len(gates)):
            raise ValueError("Circuit payload edges must follow gate topological order")
        control_edges.update(
            (u, v) for u in boundaries[pred][1] for v in boundaries[succ][0]
        )
    all_edges = control_edges | set(data_edges)
    parents, children = defaultdict(set), defaultdict(set)
    for u, v in all_edges:
        parents[v].add(u)
        children[u].add(v)
    for sid, spec in enumerate(specs):
        transferred = {v: sorted(data_edges[(sid, v)]) for v in sorted(children[sid])}
        spec.update(
            {
                "topological_rank": sid / max(1, len(specs) - 1),
                "predecessors": sorted(parents[sid]),
                "successors": sorted(children[sid]),
                "transferred_qubits_out": transferred,
                "shared_qubits_out": {v: len(qs) for v, qs in transferred.items()},
                "comm_edges_out": len(children[sid]),
                "is_last": not children[sid],
            }
        )
        # Incoming/outgoing state is live to the boundary, exactly as OMUSA.
        incoming = set().union(*(data_edges[(p, sid)] for p in parents[sid]))
        outgoing = set().union(*transferred.values())
        for q in spec["qubits_used"]:
            first, last = spec["qubit_lifetimes"].get(
                q, (0, spec["estimated_exec_time"])
            )
            spec["qubit_lifetimes"][q] = [
                0 if q in incoming else first,
                spec["estimated_exec_time"] if q in outgoing else last,
            ]
    if specs:
        specs[0]["static_partitioning"] = result.to_dict()
        specs[0]["static_partitioning"]["number_of_subjobs"] = len(specs)
        specs[0]["static_partitioning"]["dag_edges"] = len(all_edges)
        specs[0]["static_partitioning"]["dag_roots"] = sum(
            not parents[i] for i in range(len(specs))
        )
    job = Job(
        job_id=job_id,
        num_logical_qubits=n,
        circuit_depth=payload.get("depth", 0),
        min_latency=QuantumCircuitGenerator._compute_critical_path(specs),
        num_subjobs=len(specs),
        dag_edges=sorted(all_edges),
    )
    return job, specs, result


def materialize_static_trace(event, partitioner):
    """Repartition the original circuit, preserving external arrival/deadline."""
    if event.get("communication_pressure"):
        raise ValueError(
            "Synthetic communication-pressure traces have no equivalent original gate circuit"
        )
    if "circuit_payload" not in event:
        raise ValueError(
            "KAUR_NATIVE needs original gates: regenerate trace with include_circuit_payload=true"
        )
    job, specs, _ = build_static_subjobs(
        deepcopy(event["circuit_payload"]),
        partitioner,
        event.get("generated_family"),
        event["job"]["job_id"],
    )
    # The workload's ideal reference and deadlines stay identical across variants.
    job.min_latency = float(event["job"]["min_latency"])
    return job, specs
