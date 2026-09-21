"""
OMUSA Quantum — Realistic quantum circuit generator (Q-gen inspired).

Parametric generator inspired by:
    Q-gen: A Parameterized Quantum Circuit Generator
    (Quetschlich et al., 2023)

Instead of random DAGs, circuits are sampled from realistic application
families commonly executed on near-term quantum hardware:

    1. **qaoa_maxcut**  — QAOA for combinatorial optimisation (MaxCut)
    2. **vqe_hwe**      — Hardware-efficient ansatz / VQE workloads
    3. **vqc_style**    — Feature-map + ansatz (Quantum ML / classification)

The generator returns a Qiskit ``QuantumCircuit`` together with a
``CircuitInfo`` dataclass describing the provenance and parameters so
that the downstream clustering pipeline can produce SubJob partitions.

References
----------
* Quetschlich, N., Burgholzer, L., & Wille, R. (2023).
  "MQT Bench: Benchmarking Software and Design Automation Tools for
  Quantum Computing."  IEEE TCAD.
* Farhi, E., Goldstone, J., & Gutmann, S. (2014).
  "A Quantum Approximate Optimization Algorithm." arXiv:1411.4028.
* Kandala, A. et al. (2017). "Hardware-efficient variational quantum
  eigensolver for small molecules and quantum magnets." Nature 549.

Dependencies
------------
    pip install qiskit networkx
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
from qiskit import QuantumCircuit

# =====================================================================
# Helpers
# =====================================================================


def _make_rng(seed: Optional[int]) -> random.Random:
    return random.Random(seed)


def _linear_edges(n: int) -> List[Tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def _ring_edges(n: int) -> List[Tuple[int, int]]:
    if n < 2:
        return []
    edges = _linear_edges(n)
    if n > 2:
        edges.append((n - 1, 0))
    return edges


def _random_angles(
    rng: random.Random, count: int, lo: float = 0.0, hi: float = 2 * math.pi
) -> List[float]:
    return [rng.uniform(lo, hi) for _ in range(count)]


# =====================================================================
# Metadata
# =====================================================================


@dataclass
class CircuitInfo:
    family: str
    num_qubits: int
    depth_hint: int
    parameters: Dict = field(default_factory=dict)
    description: str = ""


# =====================================================================
# 1) QAOA MaxCut
# =====================================================================


def generate_qaoa_maxcut(
    num_qubits: int,
    p: int = 2,
    edge_probability: float = 0.5,
    seed: Optional[int] = None,
) -> Tuple[QuantumCircuit, CircuitInfo]:
    """QAOA‑like circuit for MaxCut on a random Erdős–Rényi graph."""
    rng = _make_rng(seed)
    graph = nx.erdos_renyi_graph(n=num_qubits, p=edge_probability, seed=seed)
    edges = (
        list(graph.edges()) if graph.number_of_edges() else _linear_edges(num_qubits)
    )

    qc = QuantumCircuit(num_qubits)
    for q in range(num_qubits):
        qc.h(q)

    gammas = _random_angles(rng, p, 0.0, math.pi)
    betas = _random_angles(rng, p, 0.0, math.pi)

    for layer in range(p):
        for i, j in edges:
            qc.cx(i, j)
            qc.rz(2.0 * gammas[layer], j)
            qc.cx(i, j)
        for q in range(num_qubits):
            qc.rx(2.0 * betas[layer], q)

    return qc, CircuitInfo(
        family="qaoa_maxcut",
        num_qubits=num_qubits,
        depth_hint=p,
        parameters={
            "p": p,
            "edge_prob": edge_probability,
            "edges": edges,
            "gammas": gammas,
            "betas": betas,
        },
        description="QAOA MaxCut — combinatorial optimisation workload",
    )


# =====================================================================
# 2) VQE / Hardware-Efficient Ansatz
# =====================================================================


def generate_vqe_hwe(
    num_qubits: int,
    reps: int = 2,
    entanglement: str = "linear",
    seed: Optional[int] = None,
) -> Tuple[QuantumCircuit, CircuitInfo]:
    """Hardware-efficient / VQE ansatz with RY-RZ rotation + CX layers."""
    rng = _make_rng(seed)
    edges = (
        _linear_edges(num_qubits)
        if entanglement == "linear"
        else _ring_edges(num_qubits)
    )

    qc = QuantumCircuit(num_qubits)
    for _ in range(reps):
        for q in range(num_qubits):
            qc.ry(rng.uniform(0, 2 * math.pi), q)
            qc.rz(rng.uniform(0, 2 * math.pi), q)
        for i, j in edges:
            qc.cx(i, j)
    # final rotation layer
    for q in range(num_qubits):
        qc.ry(rng.uniform(0, 2 * math.pi), q)
        qc.rz(rng.uniform(0, 2 * math.pi), q)

    return qc, CircuitInfo(
        family="vqe_hwe",
        num_qubits=num_qubits,
        depth_hint=reps,
        parameters={"reps": reps, "entanglement": entanglement, "edges": edges},
        description="VQE hardware-efficient ansatz — variational workload",
    )


# =====================================================================
# 3) VQC (Quantum ML / Classification)
# =====================================================================


def generate_vqc_style(
    num_qubits: int,
    feature_reps: int = 1,
    ansatz_reps: int = 2,
    seed: Optional[int] = None,
) -> Tuple[QuantumCircuit, CircuitInfo]:
    """ZZ-feature-map + RealAmplitudes-style ansatz (QML workload)."""
    rng = _make_rng(seed)
    edges = _linear_edges(num_qubits)
    x_data = _random_angles(rng, num_qubits, 0.0, math.pi)

    qc = QuantumCircuit(num_qubits)
    for _ in range(feature_reps):
        for q in range(num_qubits):
            qc.h(q)
            qc.rz(2.0 * x_data[q], q)
        for i, j in edges:
            qc.cx(i, j)
            qc.rz(2.0 * (math.pi - x_data[i]) * (math.pi - x_data[j]), j)
            qc.cx(i, j)
    for _ in range(ansatz_reps):
        for q in range(num_qubits):
            qc.ry(rng.uniform(0, 2 * math.pi), q)
        for i, j in edges:
            qc.cx(i, j)
    for q in range(num_qubits):
        qc.ry(rng.uniform(0, 2 * math.pi), q)

    return qc, CircuitInfo(
        family="vqc_style",
        num_qubits=num_qubits,
        depth_hint=feature_reps + ansatz_reps,
        parameters={
            "feature_reps": feature_reps,
            "ansatz_reps": ansatz_reps,
            "x_data": x_data,
            "edges": edges,
        },
        description="VQC feature-map + ansatz — quantum ML workload",
    )


# =====================================================================
# Dispatcher
# =====================================================================

# Weights reflect near-term workload mix (literature surveys 2023-2025)
_FAMILY_WEIGHTS = {"vqe_hwe": 0.40, "vqc_style": 0.35, "qaoa_maxcut": 0.25}


def generate_realistic_circuit(
    num_qubits: int,
    family: Optional[str] = None,
    seed: Optional[int] = None,
) -> Tuple[QuantumCircuit, CircuitInfo]:
    """Sample a realistic quantum circuit.

    If *family* is ``None`` the family is chosen randomly with weights
    40 % VQE, 35 % VQC, 25 % QAOA.
    """
    rng = _make_rng(seed)

    if family is None:
        families = list(_FAMILY_WEIGHTS.keys())
        weights = list(_FAMILY_WEIGHTS.values())
        family = rng.choices(families, weights=weights, k=1)[0]

    if family == "vqe_hwe":
        return generate_vqe_hwe(
            num_qubits,
            reps=rng.randint(1, 3),
            entanglement=rng.choice(["linear", "ring"]),
            seed=seed,
        )

    if family == "vqc_style":
        return generate_vqc_style(
            num_qubits,
            feature_reps=rng.randint(1, 2),
            ansatz_reps=rng.randint(1, 3),
            seed=seed,
        )

    if family == "qaoa_maxcut":
        return generate_qaoa_maxcut(
            num_qubits,
            p=rng.randint(1, 3),
            edge_probability=rng.uniform(0.3, 0.7),
            seed=seed,
        )

    raise ValueError(f"Unknown family '{family}'")
