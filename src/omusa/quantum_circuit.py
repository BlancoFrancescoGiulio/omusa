"""
OMUSA Quantum — Realistic circuit-to-SubJob pipeline.

Pipeline
--------
1. **Generate** a realistic Qiskit ``QuantumCircuit`` via the Q-gen-inspired
   parametric generator (``realistic_circuit_generator``).
2. **Build a gate-level DAG** where nodes are individual quantum gates and
   edges are *per-qubit* data dependencies (gate B on qubit q depends on the
   most recent gate A that also touches q).
3. **Cluster** gates into SubJobs with a fast, online, **density-aware
   streaming partitioning** algorithm (inspired by Fennel [Tsourakakis2014]_
   and the qubit-aware circuit-cutting literature [Tang2021]_).
   Each SubJob is guaranteed to fit on a single Q-core
   (``|qubits_used| <= qcore_capacity``).
4. Derive inter-SubJob dependency edges (teledata transfers) and realistic
   execution times from the internal critical path.

Timing model  (superconducting transmon, IBM Eagle/Heron class, 2024-2025)
--------------------------------------------------------------------------
========================  ===========  =====================================
Parameter                 Value (ns)   Reference
========================  ===========  =====================================
Single-qubit gate (RZ)        35       IBM Quantum systems, McKay2017
Two-qubit gate (CX/ECR)      300       IBM Quantum systems, Sundaresan2023
Measurement                   660       Gambetta2017
Qubit reset                   300       IBM Qiskit documentation
Teledata per qubit          5 000       Modular quantum computing estimates
                                        (EPR + Bell meas. + classical comm.)
========================  ===========  =====================================

References
----------
.. [Tsourakakis2014] Tsourakakis et al., "Fennel: Streaming Graph
   Partitioning for Massive Scale Graphs", WSDM 2014.
.. [Tang2021] Tang et al., "CutQC: Using Small Quantum Computers for
   Large Quantum Circuit Evaluations", ASPLOS 2021.
.. [McKay2017] McKay et al., "Efficient Z gates for quantum computing",
   Phys. Rev. A, 2017.
.. [Sundaresan2023] Sundaresan et al., "Demonstrating multi-round QECF
   on a quantum processor", Nature 2023.
"""

from __future__ import annotations

import copy
import gzip
import os
import pickle
import tempfile
import numpy as np
from collections import defaultdict, deque
from pathlib import Path
from typing import List, Dict, Tuple

from omusa.job import Job, SubJob
from omusa.realistic_circuit_generator import generate_realistic_circuit

# =====================================================================
# Gate timing model  (ns)
# =====================================================================

# IBM Eagle / Heron class superconducting transmon (2024-2025 literature)
SINGLE_QUBIT_GATE_TIME = 35  # RZ, SX, X, H, RY, RX, S, T, SDG, TDG
TWO_QUBIT_GATE_TIME = 300  # CX (CNOT), ECR, CZ
MEASUREMENT_TIME = 660  # mid-circuit measurement
RESET_TIME = 300  # qubit reset
TELEDATA_PER_QUBIT = 5_000  # inter-core qubit state transfer

# Map Qiskit gate names -> timing  (extend as needed)
_GATE_TIME: Dict[str, int] = {
    # single-qubit
    "h": SINGLE_QUBIT_GATE_TIME,
    "x": SINGLE_QUBIT_GATE_TIME,
    "y": SINGLE_QUBIT_GATE_TIME,
    "z": SINGLE_QUBIT_GATE_TIME,
    "s": SINGLE_QUBIT_GATE_TIME,
    "sdg": SINGLE_QUBIT_GATE_TIME,
    "t": SINGLE_QUBIT_GATE_TIME,
    "tdg": SINGLE_QUBIT_GATE_TIME,
    "sx": SINGLE_QUBIT_GATE_TIME,
    "sxdg": SINGLE_QUBIT_GATE_TIME,
    "rx": SINGLE_QUBIT_GATE_TIME,
    "ry": SINGLE_QUBIT_GATE_TIME,
    "rz": SINGLE_QUBIT_GATE_TIME,
    "p": SINGLE_QUBIT_GATE_TIME,
    "phase": SINGLE_QUBIT_GATE_TIME,
    "u": SINGLE_QUBIT_GATE_TIME,
    "u1": SINGLE_QUBIT_GATE_TIME,
    "u2": SINGLE_QUBIT_GATE_TIME,
    "u3": SINGLE_QUBIT_GATE_TIME,
    "id": 0,
    # two-qubit
    "cx": TWO_QUBIT_GATE_TIME,
    "cnot": TWO_QUBIT_GATE_TIME,
    "cz": TWO_QUBIT_GATE_TIME,
    "ecr": TWO_QUBIT_GATE_TIME,
    "swap": 3 * TWO_QUBIT_GATE_TIME,  # SWAP = 3 x CX
    "iswap": TWO_QUBIT_GATE_TIME,
    "rxx": TWO_QUBIT_GATE_TIME,
    "ryy": TWO_QUBIT_GATE_TIME,
    "rzz": TWO_QUBIT_GATE_TIME,
    "cp": TWO_QUBIT_GATE_TIME,
    "crx": TWO_QUBIT_GATE_TIME,
    "cry": TWO_QUBIT_GATE_TIME,
    "crz": TWO_QUBIT_GATE_TIME,
    "cu": TWO_QUBIT_GATE_TIME,
    # three-qubit (decomposed internally)
    "ccx": 6 * TWO_QUBIT_GATE_TIME,
    "cswap": 8 * TWO_QUBIT_GATE_TIME,
    # measurement / reset
    "measure": MEASUREMENT_TIME,
    "reset": RESET_TIME,
}


def _gate_time(name: str, num_qubits: int = 1) -> int:
    """Return the execution time (ns) for a gate by name."""
    known = _GATE_TIME.get(name.lower())
    if known is not None:
        return known
    if num_qubits <= 1:
        return SINGLE_QUBIT_GATE_TIME
    if num_qubits == 2:
        return TWO_QUBIT_GATE_TIME
    # Conservative fallback for any opaque multi-controlled operation left by
    # Qiskit's decomposition pass.
    return max(1, 2 * num_qubits - 3) * TWO_QUBIT_GATE_TIME


def _prepare_circuit_for_clustering(qc, max_rounds: int = 16):
    """Expand opaque Q-gen/library instructions to clusterable operations.

    A barrier is a compiler directive, not a physical gate.  It is ignored by
    ``_build_gate_dag``.  Other instructions with definitions are recursively
    expanded only when their timing is unknown or they touch more than two
    qubits; this avoids the very expensive full-basis decomposition of large
    QFT circuits.
    """
    prepared = qc
    for _ in range(max_rounds):
        names = {
            instruction.operation.name
            for instruction in prepared.data
            if instruction.operation.name != "barrier"
            and instruction.operation.definition is not None
            and (
                len(instruction.qubits) > 2
                or instruction.operation.name.lower() not in _GATE_TIME
            )
        }
        if not names:
            break
        previous = [
            (instruction.operation.name, len(instruction.qubits))
            for instruction in prepared.data
        ]
        expanded = prepared.decompose(gates_to_decompose=sorted(names))
        current = [
            (instruction.operation.name, len(instruction.qubits))
            for instruction in expanded.data
        ]
        prepared = expanded
        if current == previous:
            break
    return prepared


# =====================================================================
# Gate-level DAG extraction from Qiskit QuantumCircuit
# =====================================================================


def _build_gate_dag(qc):
    """Build a gate-level DAG from a Qiskit QuantumCircuit.

    Returns
    -------
    gates : list[dict]
        ``gates[i]`` = ``{'name': str, 'qubits': list[int], 'time_ns': int}``
    edges : list[tuple[int,int]]
        Directed edges ``(pred_gate_idx, succ_gate_idx)`` induced by
        per-qubit ordering.
    num_qubits : int
    """
    gates: List[Dict] = []
    edges: List[Tuple[int, int]] = []
    last_gate_on_qubit: Dict[int, int] = {}

    for instruction in qc.data:
        op = instruction.operation
        if op.name == "barrier":
            continue
        qubit_indices = [qc.find_bit(qb).index for qb in instruction.qubits]
        gate_idx = len(gates)
        gates.append(
            {
                "name": op.name,
                "qubits": qubit_indices,
                "time_ns": _gate_time(op.name, len(qubit_indices)),
            }
        )
        for q in qubit_indices:
            if q in last_gate_on_qubit:
                edges.append((last_gate_on_qubit[q], gate_idx))
            last_gate_on_qubit[q] = gate_idx

    return gates, edges, qc.num_qubits


# =====================================================================
# Density-aware streaming graph partitioning  (Fennel-inspired)
# =====================================================================


def _would_create_cycle(
    candidate_cluster: int,
    new_pred_clusters: set,
    inter_cluster_children: Dict[int, set],
) -> bool:
    """Return True if adding edges new_pred_clusters→candidate_cluster
    would create a cycle in the inter-cluster DAG.

    This checks whether there is already a path from *candidate_cluster*
    to any cluster in *new_pred_clusters*; if so, adding the reverse edge
    would close a cycle.
    """
    if not new_pred_clusters:
        return False
    # BFS from candidate_cluster; if we can reach any pred cluster → cycle
    visited = {candidate_cluster}
    frontier = [candidate_cluster]
    while frontier:
        node = frontier.pop()
        for ch in inter_cluster_children.get(node, set()):
            if ch in new_pred_clusters:
                return True
            if ch not in visited:
                visited.add(ch)
                frontier.append(ch)
    return False


def _cluster_gates(
    gates: List[Dict],
    edges: List[Tuple[int, int]],
    num_qubits: int,
    qcore_capacity: int,
    max_subjobs: int = 20,
) -> List[List[int]]:
    """Partition gates into SubJob clusters.

    Algorithm -- *qubit-density-aware streaming partitioning*:

    1. Process gates in topological order.
    2. For each gate, score every open cluster with a combined metric:

       score(g, S) = alpha * shared_qubits / |gate_qubits|
                   + beta  * preds_in_S / |all_preds|
                   - gamma * new_qubits / capacity

       This favours **qubit locality** (many shared qubits, few new ones)
       and **predecessor affinity** (keep dependent gates together).
    3. **Cycle guard**: reject any cluster assignment that would introduce
       a cycle in the inter-cluster dependency DAG (checked via BFS).
    4. Assign to best cluster if capacity allows, else open new one.
    5. Merge small clusters to respect max_subjobs.
    """

    n_gates = len(gates)
    if n_gates == 0:
        return []

    # Build adjacency
    children = defaultdict(list)
    parents = defaultdict(list)
    for u, v in edges:
        children[u].append(v)
        parents[v].append(u)

    # Kahn's topological sort
    in_deg = [0] * n_gates
    for _, v in edges:
        in_deg[v] += 1
    queue = deque(i for i in range(n_gates) if in_deg[i] == 0)
    topo = []
    while queue:
        node = queue.popleft()
        topo.append(node)
        for ch in children[node]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                queue.append(ch)
    seen = set(topo)
    for i in range(n_gates):
        if i not in seen:
            topo.append(i)

    # Scoring hyper-parameters
    ALPHA = 2.0  # qubit overlap reward
    BETA = 1.0  # predecessor affinity reward
    GAMMA = 1.5  # new-qubit penalty

    # Streaming assignment — tracks inter-cluster DAG for cycle checks
    cluster_gate_sets: List[set] = []
    cluster_qubit_sets: List[set] = []
    gate_to_cluster = [-1] * n_gates
    inter_cluster_children: Dict[int, set] = defaultdict(set)

    for g_idx in topo:
        gate = gates[g_idx]
        g_qubits = set(gate["qubits"])
        g_preds = parents.get(g_idx, [])
        n_preds = max(len(g_preds), 1)

        # Predecessor clusters for this gate (already assigned)
        pred_clusters_all = {
            gate_to_cluster[p] for p in g_preds if gate_to_cluster[p] >= 0
        }

        best_score = -1e9
        best_c = -1

        for c_idx in range(len(cluster_gate_sets)):
            cq = cluster_qubit_sets[c_idx]
            if len(cq | g_qubits) > qcore_capacity:
                continue

            # --- Cycle guard ---
            new_pred_clusters = pred_clusters_all - {c_idx}
            if _would_create_cycle(c_idx, new_pred_clusters, inter_cluster_children):
                continue

            shared = len(g_qubits & cq)
            new = len(g_qubits - cq)
            preds_in = sum(1 for p in g_preds if gate_to_cluster[p] == c_idx)

            score = (
                ALPHA * shared / max(len(g_qubits), 1)
                + BETA * preds_in / n_preds
                - GAMMA * new / qcore_capacity
            )
            if score > best_score:
                best_score = score
                best_c = c_idx

        if best_c >= 0:
            cluster_gate_sets[best_c].add(g_idx)
            cluster_qubit_sets[best_c] |= g_qubits
            gate_to_cluster[g_idx] = best_c
            # Update inter-cluster edges
            for pc in pred_clusters_all - {best_c}:
                inter_cluster_children[pc].add(best_c)
        else:
            new_c = len(cluster_gate_sets)
            gate_to_cluster[g_idx] = new_c
            cluster_gate_sets.append({g_idx})
            cluster_qubit_sets.append(g_qubits.copy())
            # Update inter-cluster edges
            for pc in pred_clusters_all:
                inter_cluster_children[pc].add(new_c)

    # Merge tiny clusters to stay within max_subjobs.
    # After the streaming phase, rebuild inter_cluster_children from
    # gate_to_cluster to keep it consistent for cycle checks.
    def _rebuild_inter_cluster(n_c, g2c, edge_list):
        ic = defaultdict(set)
        for u, v in edge_list:
            cu, cv = g2c[u], g2c[v]
            if cu != cv:
                ic[cu].add(cv)
        return ic

    while len(cluster_gate_sets) > max_subjobs:
        inter_cluster_children = _rebuild_inter_cluster(
            len(cluster_gate_sets), gate_to_cluster, edges
        )

        sizes = [len(s) for s in cluster_gate_sets]
        min_c = int(np.argmin(sizes))
        best_target = -1
        best_overlap = -1
        sq = cluster_qubit_sets[min_c]
        for t_c in range(len(cluster_gate_sets)):
            if t_c == min_c:
                continue
            if len(cluster_qubit_sets[t_c] | sq) <= qcore_capacity:
                # Contracting non-convex DAG regions can create a cycle.
                # Never rely on deleting dependencies during materialization.
                from omusa.partitioners.gate_dag import merge_is_acyclic

                if not merge_is_acyclic(gate_to_cluster, edges, min_c, t_c):
                    continue
                overlap = len(cluster_qubit_sets[t_c] & sq)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_target = t_c
        if best_target >= 0:
            cluster_gate_sets[best_target] |= cluster_gate_sets[min_c]
            cluster_qubit_sets[best_target] |= cluster_qubit_sets[min_c]
            for g in cluster_gate_sets[min_c]:
                gate_to_cluster[g] = best_target
            del cluster_gate_sets[min_c]
            del cluster_qubit_sets[min_c]
            # Fix indices after removal
            for g in range(n_gates):
                if gate_to_cluster[g] > min_c:
                    gate_to_cluster[g] -= 1
        else:
            break

    return [sorted(s) for s in cluster_gate_sets]


# =====================================================================
# SubJob critical-path execution time
# =====================================================================


def _subjob_exec_time(
    gate_indices: List[int],
    gates: List[Dict],
    edges: List[Tuple[int, int]],
) -> int:
    """Critical path through the SubJob's internal gate sub-DAG.

    Gates on independent qubits execute in parallel; the execution time
    equals the longest dependency chain (in ns).
    """
    if not gate_indices:
        return 0

    idx_set = set(gate_indices)
    local_children = defaultdict(list)
    in_deg = defaultdict(int)
    for u, v in edges:
        if u in idx_set and v in idx_set:
            local_children[u].append(v)
            in_deg[v] += 1

    longest = {g: gates[g]["time_ns"] for g in gate_indices}
    q = [g for g in gate_indices if in_deg.get(g, 0) == 0]
    topo = []
    while q:
        n = q.pop(0)
        topo.append(n)
        for ch in local_children[n]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                q.append(ch)
    for n in reversed(topo):
        for ch in local_children[n]:
            cand = gates[n]["time_ns"] + longest[ch]
            if cand > longest[n]:
                longest[n] = cand

    return max(longest.values()) if longest else 0


def _subjob_qubit_lifetimes(
    gate_indices: List[int],
    gates: List[Dict],
    edges: List[Tuple[int, int]],
    duration: int,
) -> Dict[int, Tuple[float, float]]:
    """Return conservative per-qubit live intervals inside one SubJob."""
    if not gate_indices:
        return {}

    idx_set = set(gate_indices)
    local_children = defaultdict(list)
    in_deg = defaultdict(int)
    for u, v in edges:
        if u in idx_set and v in idx_set:
            local_children[u].append(v)
            in_deg[v] += 1

    q = [g for g in gate_indices if in_deg.get(g, 0) == 0]
    topo = []
    earliest = {g: 0.0 for g in gate_indices}
    while q:
        n = q.pop(0)
        topo.append(n)
        finish = earliest[n] + gates[n]["time_ns"]
        for ch in local_children[n]:
            if finish > earliest.get(ch, 0.0):
                earliest[ch] = finish
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                q.append(ch)

    # Fallback for any disconnected/cyclic artefact not reached by Kahn.
    for g in gate_indices:
        if g not in earliest:
            earliest[g] = 0.0

    total = max(float(duration), 1.0)
    lifetimes: Dict[int, Tuple[float, float]] = {}
    for g in gate_indices:
        g_start = max(0.0, min(float(earliest.get(g, 0.0)), total))
        g_end = max(g_start, min(g_start + gates[g]["time_ns"], total))
        for qb in gates[g]["qubits"]:
            if qb not in lifetimes:
                lifetimes[qb] = (g_start, g_end)
            else:
                old_start, old_end = lifetimes[qb]
                lifetimes[qb] = (min(old_start, g_start), max(old_end, g_end))

    return lifetimes


# =====================================================================
# Main generator class  (drop-in replacement)
# =====================================================================


class QuantumCircuitGenerator:
    """Realistic quantum circuit generator with gate-level DAG clustering.

    Drop-in replacement for the original ``QuantumCircuitGenerator``.
    Call ``generate_circuit()`` to get ``(Job, list[subjob_spec_dict])``.
    """

    def __init__(
        self,
        num_qcores: int,
        qcore_capacity: int,
        max_logical_qubits: int = 50,
        max_circuit_depth: int = 10,
        min_circuit_depth: int = 3,
        min_qubits: int = 4,
        max_subjobs: int = 20,
        max_subjob_qubits: int | None = None,
        exec_time_base: int = 0,  # unused; kept for compat
        exec_time_var: int = 0,  # unused; kept for compat
        teledata_cost: int = 5_000,
        pool_size: int = 0,
        store_pool_visuals: bool = True,
        family: str | None = None,
        generator_backend: str = "native",
        qgen_root: str | Path | None = None,
        pool_cache_path: str | Path | None = None,
        pool_seed: int = 20_260_901,
        subjob_limit_policy: str = "report",
        rng=None,
        partitioner="OMUSA",
        partition_capacities=None,
        target_partition_sizes=None,
        partition_seed=0,
    ):
        self.partitioner_name = str(partitioner).upper()
        self.partition_seed = int(partition_seed)
        self.last_partitioning_metrics = None
        from omusa.partitioners.gate_dag import METHODS

        if self.partitioner_name not in {
            *METHODS,
            "KAUR_SKEWED",
            "KAUR_SKEWED_PARTITIONER",
        }:
            raise ValueError(f"Unknown partitioner: {partitioner}")
        self.spatial_partitioner = None
        if self.partitioner_name in {"KAUR_SKEWED", "KAUR_SKEWED_PARTITIONER"}:
            from omusa.partitioners import KaurSkewedPartitioner

            self.spatial_partitioner = KaurSkewedPartitioner(
                (
                    partition_capacities
                    if partition_capacities is not None
                    else [qcore_capacity] * num_qcores
                ),
                target_partition_sizes,
                partition_seed,
            )
        self.num_qcores = num_qcores
        self.qcore_capacity = qcore_capacity
        self.max_logical_qubits = max_logical_qubits
        self.max_circuit_depth = max_circuit_depth
        self.min_circuit_depth = min_circuit_depth
        self.min_qubits = min_qubits
        self.max_subjobs = max_subjobs
        self.max_subjob_qubits = (
            min(max_subjob_qubits, qcore_capacity)
            if max_subjob_qubits
            else qcore_capacity
        )
        self.teledata_cost = teledata_cost
        self.store_pool_visuals = store_pool_visuals
        self.family = family
        self.generator_backend = str(generator_backend).strip().lower()
        if self.generator_backend not in {"native", "qgen"}:
            raise ValueError("generator_backend must be either 'native' or 'qgen'")
        self.qgen_root = Path(qgen_root).expanduser() if qgen_root else None
        self.pool_cache_path = (
            Path(pool_cache_path).expanduser() if pool_cache_path else None
        )
        self.pool_seed = int(pool_seed)
        self.subjob_limit_policy = str(subjob_limit_policy).lower()
        if self.subjob_limit_policy not in {"report", "error"}:
            raise ValueError("subjob_limit_policy must be either 'report' or 'error'")
        self.rng = rng if rng is not None else np.random.default_rng()

        # Pre-generated circuit pool for fast sampling during training
        self._circuit_pool: list = []
        if pool_size > 0:
            self._build_pool(pool_size)

    # -----------------------------------------------------------------
    #  Circuit pool — pre-generate once, sample fast
    # -----------------------------------------------------------------

    def _build_pool(self, pool_size: int):
        """Load or pre-generate *pool_size* pre-clustered templates."""
        cached = self._load_pool_cache(pool_size)
        if cached is not None:
            self._circuit_pool = cached[:pool_size]
            print(
                f"  Circuit template cache: loaded {len(self._circuit_pool)} "
                f"{self.generator_backend} circuits from "
                f"{self.pool_cache_path}"
            )
            return

        self._circuit_pool = []
        sampling_rng = self.rng
        self.rng = np.random.default_rng(self.pool_seed)
        try:
            for _ in range(pool_size):
                job, specs = self._generate_circuit_fresh()
                self._validate_subjob_count(specs)
                qc = self.last_qiskit_circuit if self.store_pool_visuals else None
                gc = self.last_gate_clusters if self.store_pool_visuals else None
                self._circuit_pool.append((job, specs, qc, gc))
        finally:
            self.rng = sampling_rng
        self._save_pool_cache()

    def _pool_cache_signature(self):
        signature = {
            "schema_version": 2,
            "gate_partitioner": self.partitioner_name,
            "gate_partition_seed": self.partition_seed,
            "generator_backend": self.generator_backend,
            "qcore_capacity": int(self.qcore_capacity),
            "max_subjob_qubits": int(self.max_subjob_qubits),
            "min_qubits": int(self.min_qubits),
            "max_logical_qubits": int(self.max_logical_qubits),
            "max_subjobs": int(self.max_subjobs),
            "family": self.family,
            "pool_seed": int(self.pool_seed),
        }
        if self.spatial_partitioner is not None:
            signature["partitioner"] = "KAUR_SKEWED_V1"
            signature["partition_capacities"] = self.spatial_partitioner.capacities
            signature["target_partition_sizes"] = (
                self.spatial_partitioner.target_partition_sizes
            )
            signature["partition_seed"] = self.spatial_partitioner.seed
        if self.generator_backend == "qgen":
            from omusa.qgen_adapter import qgen_source_fingerprint

            signature["qgen_adapter_schema_version"] = 3
            signature["qgen_source_fingerprint"] = qgen_source_fingerprint(
                self.qgen_root
            )
        return signature

    def _load_pool_cache(self, pool_size):
        if self.pool_cache_path is None or not self.pool_cache_path.is_file():
            return None
        try:
            with gzip.open(self.pool_cache_path, "rb") as handle:
                payload = pickle.load(handle)
        except (OSError, EOFError, pickle.UnpicklingError):
            return None
        if payload.get("signature") != self._pool_cache_signature():
            return None
        templates = payload.get("templates", [])
        if len(templates) < int(pool_size):
            return None
        # Persistent caches intentionally omit heavyweight Qiskit/diagram
        # objects: scheduling consumes only Job and SubJob specifications.
        return [(job, specs, None, None) for job, specs in templates]

    def _save_pool_cache(self):
        if self.pool_cache_path is None:
            return
        self.pool_cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "signature": self._pool_cache_signature(),
            "templates": [(job, specs) for job, specs, _, _ in self._circuit_pool],
        }
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".pkl.gz.tmp",
                prefix=self.pool_cache_path.name + ".",
                dir=self.pool_cache_path.parent,
                delete=False,
            ) as raw:
                temp_path = Path(raw.name)
                with gzip.GzipFile(fileobj=raw, mode="wb") as handle:
                    pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temp_path, self.pool_cache_path)
            print(
                f"  Circuit template cache: saved {len(self._circuit_pool)} "
                f"{self.generator_backend} circuits to "
                f"{self.pool_cache_path}"
            )
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def generate_circuit(self):
        """Return ``(Job, specs)`` — from pool if available, else fresh.

        After the call, ``self.last_qiskit_circuit`` and
        ``self.last_gate_clusters`` are set accordingly.
        """
        if self._circuit_pool:
            self.last_partitioning_metrics = (
                None  # A cache lookup is not partitioning work.
            )
            idx = int(self.rng.integers(0, len(self._circuit_pool)))
            job_tpl, specs_tpl, qc, gc = self._circuit_pool[idx]
            self.last_qiskit_circuit = qc
            self.last_gate_clusters = gc
            # Return deep copies so callers can't mutate the cached originals
            job, specs = copy.copy(job_tpl), copy.deepcopy(specs_tpl)
        else:
            job, specs = self._generate_circuit_fresh()
        self._validate_subjob_count(specs)
        return job, specs

    def _validate_subjob_count(self, specs):
        """Make an unachievable clustering cap explicit, never silent."""
        if len(specs) <= int(self.max_subjobs):
            return
        if self.subjob_limit_policy == "error":
            raise ValueError(
                "Circuit clustering produced "
                f"{len(specs)} SubJobs, exceeding max_subjobs="
                f"{self.max_subjobs}. The cap cannot be reached without "
                "exceeding max_subjob_qubits="
                f"{self.max_subjob_qubits} or violating DAG dependencies; select a larger core-relative "
                "cluster fraction or raise max_subjobs_per_job explicitly."
            )

    def discard_circuit(self):
        """Advance the workload stream without copying an unused pool item."""
        if self._circuit_pool:
            self.rng.integers(0, len(self._circuit_pool))
            self.last_qiskit_circuit = None
            self.last_gate_clusters = None
            return
        self._generate_circuit_fresh()

    def _generate_circuit_fresh(self):
        """Generate a realistic quantum circuit from scratch (slow path)."""
        self.last_partitioning_metrics = None
        num_qubits = int(
            self.rng.integers(self.min_qubits, self.max_logical_qubits + 1)
        )
        seed_val = int(self.rng.integers(0, 2**31))

        if self.generator_backend == "qgen":
            from omusa.qgen_adapter import generate_qgen_circuit

            qc, info = generate_qgen_circuit(
                num_qubits=num_qubits,
                family=self.family,
                seed=seed_val,
                qgen_root=self.qgen_root,
            )
        else:
            qc, info = generate_realistic_circuit(
                num_qubits=num_qubits, family=self.family, seed=seed_val
            )

        qc = _prepare_circuit_for_clustering(qc)

        if self.spatial_partitioner is not None:
            from omusa.partitioners.static_subjobs import (
                circuit_payload,
                build_static_subjobs,
            )

            job, specs, _ = build_static_subjobs(
                circuit_payload(qc), self.spatial_partitioner, info.family
            )
            self.last_qiskit_circuit = qc
            # Static specs index the dependency-preserving payload (including
            # barriers), not the old diagram renderer's barrier-free gate list.
            self.last_gate_clusters = None
            return job, specs

        gates, edges, n_qubits = _build_gate_dag(qc)

        if not gates:
            self.last_qiskit_circuit = None
            self.last_gate_clusters = None
            return self._trivial_circuit(num_qubits, info)

        from omusa.partitioners.gate_dag import partition_gates

        clusters, self.last_partitioning_metrics = partition_gates(
            gates,
            edges,
            n_qubits,
            self.max_subjob_qubits,
            method=self.partitioner_name,
            max_subjobs=self.max_subjobs,
            seed=self.partition_seed,
        )

        if not clusters:
            self.last_qiskit_circuit = None
            self.last_gate_clusters = None
            return self._trivial_circuit(num_qubits, info)

        # Store raw Qiskit circuit and cluster partition for diagram export
        self.last_qiskit_circuit = qc
        self.last_gate_clusters = clusters

        return self.materialize_gate_clusters(
            gates, edges, n_qubits, clusters, info.family, info.depth_hint
        )

    def materialize_gate_clusters(
        self, gates, edges, n_qubits, clusters, family=None, circuit_depth=0
    ):
        """Build ordinary SubJobs from a validated acyclic gate partition.

        Shared by generation and the partitioning assessment; no placement or
        communication policy depends on the selected gate partitioner.
        """
        from omusa.partitioners.gate_dag import validate_partition

        validate_partition(gates, edges, clusters, self.max_subjob_qubits)
        # Build SubJob specs
        n_clusters = len(clusters)
        cluster_qubits: List[set] = []
        cluster_exec_times: List[int] = []
        cluster_gate_counts: List[int] = []
        cluster_qubit_lifetimes: List[Dict[int, Tuple[float, float]]] = []
        gate_to_cluster = {}

        for c_idx, g_list in enumerate(clusters):
            qs = set()
            for g in g_list:
                qs.update(gates[g]["qubits"])
                gate_to_cluster[g] = c_idx
            cluster_qubits.append(qs)
            exec_time = _subjob_exec_time(g_list, gates, edges)
            cluster_exec_times.append(exec_time)
            cluster_qubit_lifetimes.append(
                _subjob_qubit_lifetimes(g_list, gates, edges, exec_time)
            )
            cluster_gate_counts.append(len(g_list))

        # =============================================================
        # Inter-cluster dependency edges — per-qubit temporal chains
        # =============================================================
        # For each qubit, find the *ordered* sequence of distinct clusters
        # it visits (using the topological order of gates on that qubit).
        # Only *consecutive* pairs in each qubit's chain produce an edge.
        # This guarantees:
        #   - No qubit is counted on multiple outgoing edges of the same
        #     SubJob (no "branching" of a single qubit).
        #   - sum(outgoing_edge_weights) <= num_qubits for every SubJob.
        #   - The resulting inter-cluster graph is a DAG (since the per-
        #     qubit chains follow the gate topological order).
        # =============================================================

        # 1) Build per-qubit gate lists in topological order.
        #    We need the topo position of each gate to sort per-qubit lists.
        topo_pos = {}
        # Kahn's topological sort on gates
        _in_deg = [0] * len(gates)
        _children_g = defaultdict(list)
        for u, v in edges:
            _children_g[u].append(v)
            _in_deg[v] += 1
        _q = [i for i in range(len(gates)) if _in_deg[i] == 0]
        _pos = 0
        while _q:
            nd = _q.pop(0)
            topo_pos[nd] = _pos
            _pos += 1
            for ch in _children_g[nd]:
                _in_deg[ch] -= 1
                if _in_deg[ch] == 0:
                    _q.append(ch)
        # Fallback for any gates not reached (should not happen)
        for i in range(len(gates)):
            if i not in topo_pos:
                topo_pos[i] = _pos
                _pos += 1

        # 2) For each qubit, collect its gates sorted by topological order,
        #    then extract the ordered list of *distinct* clusters.
        qubit_gates: Dict[int, List[int]] = defaultdict(list)
        for g_idx, gate in enumerate(gates):
            for qb in gate["qubits"]:
                qubit_gates[qb].append(g_idx)

        # edge_qubits[(src_cluster, dst_cluster)] = set of qubits
        edge_qubits: Dict[Tuple[int, int], set] = defaultdict(set)

        for qb, g_list in qubit_gates.items():
            # Sort gates on this qubit by topological position
            g_list.sort(key=lambda g: topo_pos[g])
            # Extract ordered distinct cluster sequence
            cluster_chain = []
            for g in g_list:
                c = gate_to_cluster[g]
                if not cluster_chain or cluster_chain[-1] != c:
                    cluster_chain.append(c)
            # Create edges between consecutive clusters only
            for i in range(len(cluster_chain) - 1):
                src, dst = cluster_chain[i], cluster_chain[i + 1]
                edge_qubits[(src, dst)].add(qb)

        # Build cluster_children / cluster_parents from the per-qubit chains
        cluster_children: Dict[int, set] = defaultdict(set)
        cluster_parents: Dict[int, set] = defaultdict(set)
        for src, dst in edge_qubits:
            cluster_children[src].add(dst)
            cluster_parents[dst].add(src)

        # Preserve any control dependencies present in the supplied gate DAG.
        # They carry zero qubits unless also present in a per-qubit chain.
        for u, v in edges:
            src, dst = gate_to_cluster[u], gate_to_cluster[v]
            if src != dst:
                cluster_children[src].add(dst)
                cluster_parents[dst].add(src)
        from omusa.partitioners.gate_dag import topological_order

        topological_order(
            n_clusters, [(u, v) for u, vs in cluster_children.items() for v in vs]
        )

        topo_order = self._topological_sort(
            n_clusters, cluster_children, cluster_parents
        )
        rank_map = {}
        for order_idx, c_idx in enumerate(topo_order):
            rank_map[c_idx] = order_idx / max(1, n_clusters - 1)

        has_successor = {c for c in range(n_clusters) if cluster_children[c]}

        subjob_specs = []
        for c_idx in range(n_clusters):
            # Per-successor transferred qubit identities and counts.
            transferred_qubits_out = {
                dst: sorted(edge_qubits.get((c_idx, dst), set()))
                for dst in sorted(cluster_children.get(c_idx, set()))
            }
            shared_qubits_out = {
                dst: len(qubits) for dst, qubits in transferred_qubits_out.items()
            }
            incoming_qubits = set()
            for src in sorted(cluster_parents.get(c_idx, set())):
                incoming_qubits |= edge_qubits.get((src, c_idx), set())
            outgoing_qubits = set()
            for dst in sorted(cluster_children.get(c_idx, set())):
                outgoing_qubits |= edge_qubits.get((c_idx, dst), set())
            duration = max(1, cluster_exec_times[c_idx])
            lifetimes = {}
            for qb in sorted(cluster_qubits[c_idx]):
                first, last = cluster_qubit_lifetimes[c_idx].get(
                    qb, (0.0, float(duration))
                )
                if qb in incoming_qubits:
                    first = 0.0
                if qb in outgoing_qubits:
                    last = float(duration)
                lifetimes[qb] = [
                    max(0.0, min(float(first), float(duration))),
                    max(0.0, min(float(last), float(duration))),
                ]
                if lifetimes[qb][1] < lifetimes[qb][0]:
                    lifetimes[qb][1] = lifetimes[qb][0]
            subjob_specs.append(
                {
                    "subjob_id": c_idx,
                    "num_qubits_used": len(cluster_qubits[c_idx]),
                    "qubits_used": sorted(cluster_qubits[c_idx]),
                    "estimated_exec_time": duration,
                    "qubit_lifetimes": lifetimes,
                    "topological_rank": rank_map.get(c_idx, 0.0),
                    "comm_edges_out": len(cluster_children.get(c_idx, set())),
                    "predecessors": sorted(cluster_parents.get(c_idx, set())),
                    "successors": sorted(cluster_children.get(c_idx, set())),
                    "shared_qubits_out": shared_qubits_out,
                    "transferred_qubits_out": transferred_qubits_out,
                    "is_last": c_idx not in has_successor,
                    "family": family,
                    "gate_count": cluster_gate_counts[c_idx],
                    "gate_indices": list(clusters[c_idx]),
                }
            )

        # === Validation: clamp outgoing edge weights to num qubits ===
        for spec in subjob_specs:
            total_out = sum(spec["shared_qubits_out"].values())
            nq = spec["num_qubits_used"]
            if total_out > nq and total_out > 0:
                remaining = nq
                for dst in sorted(spec["transferred_qubits_out"]):
                    qubits = spec["transferred_qubits_out"][dst][:remaining]
                    spec["transferred_qubits_out"][dst] = qubits
                    spec["shared_qubits_out"][dst] = len(qubits)
                    remaining -= len(qubits)

        min_latency = self._compute_critical_path(subjob_specs)

        job = Job(
            job_id=-1,
            num_logical_qubits=n_qubits,
            circuit_depth=circuit_depth,
            min_latency=min_latency,
            num_subjobs=n_clusters,
            dag_edges=[
                (s["subjob_id"], d) for s in subjob_specs for d in s["successors"]
            ],
        )

        return job, subjob_specs

    # -----------------------------------------------------------------

    def _trivial_circuit(self, num_qubits, info):
        self.last_qiskit_circuit = None
        self.last_gate_clusters = None
        spec = {
            "subjob_id": 0,
            "num_qubits_used": min(num_qubits, self.max_subjob_qubits),
            "qubits_used": list(range(min(num_qubits, self.max_subjob_qubits))),
            "estimated_exec_time": SINGLE_QUBIT_GATE_TIME * num_qubits,
            "qubit_lifetimes": {
                q: [0.0, float(SINGLE_QUBIT_GATE_TIME * num_qubits)]
                for q in range(min(num_qubits, self.max_subjob_qubits))
            },
            "topological_rank": 0.0,
            "comm_edges_out": 0,
            "predecessors": [],
            "successors": [],
            "shared_qubits_out": {},
            "transferred_qubits_out": {},
            "is_last": True,
            "family": info.family,
            "gate_count": 0,
        }
        job = Job(
            job_id=-1,
            num_logical_qubits=num_qubits,
            circuit_depth=info.depth_hint,
            min_latency=spec["estimated_exec_time"],
            num_subjobs=1,
            dag_edges=[],
        )
        return job, [spec]

    @staticmethod
    def _topological_sort(n, children, parents):
        in_degree = [len(parents.get(i, set())) for i in range(n)]
        queue = [i for i in range(n) if in_degree[i] == 0]
        order = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for ch in children.get(node, set()):
                in_degree[ch] -= 1
                if in_degree[ch] == 0:
                    queue.append(ch)
        if len(order) < n:
            seen = set(order)
            for i in range(n):
                if i not in seen:
                    order.append(i)
        return order

    @staticmethod
    def _compute_critical_path(subjob_specs):
        if not subjob_specs:
            return 0.0
        n = len(subjob_specs)
        children = defaultdict(list)
        parents = defaultdict(list)
        for s in subjob_specs:
            for succ in s["successors"]:
                children[s["subjob_id"]].append(succ)
                parents[succ].append(s["subjob_id"])

        in_degree = [len(parents.get(i, [])) for i in range(n)]
        queue = [i for i in range(n) if in_degree[i] == 0]
        topo = []
        while queue:
            nd = queue.pop(0)
            topo.append(nd)
            for ch in children[nd]:
                in_degree[ch] -= 1
                if in_degree[ch] == 0:
                    queue.append(ch)
        if len(topo) < n:
            seen = set(topo)
            for i in range(n):
                if i not in seen:
                    topo.append(i)

        exec_times = {s["subjob_id"]: s["estimated_exec_time"] for s in subjob_specs}
        longest = {i: exec_times.get(i, 0) for i in range(n)}
        for nd in reversed(topo):
            child_max = max((longest[ch] for ch in children[nd]), default=0)
            longest[nd] = exec_times.get(nd, 0) + child_max

        return max(longest.values()) if longest else 0.0
