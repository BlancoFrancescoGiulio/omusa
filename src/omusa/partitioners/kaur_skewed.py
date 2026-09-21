"""Static, exact-size graph partitioning adapted from Kaur et al. (2025).

This implements the static methodology, not WBCP. CAPACITY_PACKED_SKEW is
our explicit default size-selection rule, not a formula attributed to Kaur.
No physical placement, deadlines, scheduler state or temporal migration enter
this module. See docs/baselines/kaur_skewed.md for the execution boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from random import Random
from time import perf_counter
from typing import Iterable, Mapping, Sequence

NAME = "KAUR_SKEWED_PARTITIONER"
CAPACITY_PACKED_SKEW = "CAPACITY_PACKED_SKEW"


def _integer(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


def partition_targets(num_qubits, capacities, target_partition_sizes=None):
    """Return exact target sizes and abstract capacity slots, largest first.

    The largest k capacities give the smallest feasible k. Slots describe
    capacity requirements, not physical core IDs. Explicit targets correspond
    to these sorted slots; they must have exactly k strictly positive entries.
    """
    n = _integer(num_qubits, "num_qubits")
    available = sorted((_integer(c, "capacity", 1) for c in capacities), reverse=True)
    selected = []
    total = 0
    for capacity in available:
        if total >= n:
            break
        selected.append(capacity)
        total += capacity
    if total < n:
        raise ValueError(f"Circuit width {n} exceeds total available capacity {total}")
    if target_partition_sizes is None:
        remaining = n
        targets = []
        for capacity in selected:
            size = min(remaining, capacity)
            targets.append(size)
            remaining -= size
    else:
        targets = [
            _integer(s, "target partition size", 1) for s in target_partition_sizes
        ]
        if len(targets) != len(selected):
            raise ValueError(
                f"Expected minimum partition count {len(selected)} targets"
            )
        if sum(targets) != n:
            raise ValueError("target_partition_sizes must sum to num_qubits")
        if any(size > capacity for size, capacity in zip(targets, selected)):
            raise ValueError(
                "Target exceeds its corresponding descending capacity slot"
            )
    return tuple(targets), tuple(selected)


@dataclass(frozen=True)
class InteractionGraph:
    """All vertices 0..n-1, including idle qubits; one (u<v, weight) per edge."""

    num_qubits: int
    edges: tuple[tuple[int, int, int], ...]

    @classmethod
    def from_interactions(cls, num_qubits, interactions: Iterable[Sequence[int]]):
        n = _integer(num_qubits, "num_qubits")
        weights = {}
        for operands in interactions:
            if len(operands) != 2:
                raise ValueError("Each interaction must have exactly two operands")
            u, v = (_integer(q, "qubit") for q in operands)
            if u >= n or v >= n or u == v:
                raise ValueError("Interaction operands must be distinct circuit qubits")
            key = tuple(sorted((u, v)))
            weights[key] = weights.get(key, 0) + 1
        return cls(n, tuple((u, v, w) for (u, v), w in sorted(weights.items())))

    def weighted_cut(self, qubit_to_partition):
        if len(qubit_to_partition) != self.num_qubits:
            raise ValueError("Mapping must cover every logical qubit")
        return sum(
            w
            for u, v, w in self.edges
            if qubit_to_partition[u] != qubit_to_partition[v]
        )

    def adjacency(self):
        neighbors = [dict() for _ in range(self.num_qubits)]
        for u, v, weight in self.edges:
            neighbors[u][v] = weight
            neighbors[v][u] = weight
        return neighbors


def _improve_swaps(vertices, membership, neighbors):
    """Best positive-gain KL-style swaps; exact cardinalities never change.

    Only vertices in this induced graph contribute. With exact-size constraints
    a single-vertex move is inadmissible. Strict integer cut reduction guarantees
    termination. Stable vertex IDs resolve equal-gain choices.
    """
    vertices = sorted(vertices)
    active = set(vertices)
    swaps = 0
    while True:
        connections = {}
        for u in vertices:
            by_partition = {}
            for v, weight in neighbors[u].items():
                if v in active:
                    part = membership[v]
                    by_partition[part] = by_partition.get(part, 0) + weight
            connections[u] = by_partition
        best_gain = 0
        best_pair = None
        for i, u in enumerate(vertices):
            p = membership[u]
            for v in vertices[i + 1 :]:
                q = membership[v]
                if p == q:
                    continue
                gain = (
                    connections[u].get(q, 0)
                    - connections[u].get(p, 0)
                    + connections[v].get(p, 0)
                    - connections[v].get(q, 0)
                    - 2 * neighbors[u].get(v, 0)
                )
                if gain > best_gain:
                    best_gain, best_pair = gain, (u, v)
        if best_pair is None:
            return swaps
        u, v = best_pair
        membership[u], membership[v] = membership[v], membership[u]
        swaps += 1


def recursive_partition(graph, targets, seed=0):
    """Recursively bisect target groups, then refine across all final parts."""
    neighbors = graph.adjacency()
    rng = Random(seed)
    final = [-1] * graph.num_qubits
    swaps = 0

    def divide(vertices, part_ids):
        nonlocal swaps
        if len(part_ids) == 1:
            for vertex in vertices:
                final[vertex] = part_ids[0]
            return
        middle = len(part_ids) // 2
        left_ids, right_ids = part_ids[:middle], part_ids[middle:]
        left_size = sum(targets[p] for p in left_ids)
        ordered = sorted(vertices)
        rng.shuffle(ordered)
        membership = {v: int(i >= left_size) for i, v in enumerate(ordered)}
        swaps += _improve_swaps(vertices, membership, neighbors)
        divide([v for v in vertices if membership[v] == 0], left_ids)
        divide([v for v in vertices if membership[v] == 1], right_ids)

    if targets:
        divide(list(range(graph.num_qubits)), list(range(len(targets))))
        swaps += _improve_swaps(range(graph.num_qubits), final, neighbors)
    return tuple(final), swaps


@dataclass(frozen=True)
class KaurPartitionResult:
    graph: InteractionGraph
    qubit_to_partition: tuple[int, ...]
    target_partition_sizes: tuple[int, ...]
    capacity_slots: tuple[int, ...]
    size_rule: str
    seed: int
    weighted_edge_cut: int
    partitioning_runtime: float
    improving_swaps: int

    @property
    def partitions(self):
        return tuple(
            tuple(q for q, p in enumerate(self.qubit_to_partition) if p == i)
            for i in range(len(self.target_partition_sizes))
        )

    def is_cross_partition(self, q1, q2):
        for q in (q1, q2):
            _integer(q, "qubit")
            if q >= self.graph.num_qubits:
                raise ValueError("Qubit outside circuit")
        return self.qubit_to_partition[q1] != self.qubit_to_partition[q2]

    def to_dict(self):
        return {
            "partitioner": NAME,
            "size_rule": self.size_rule,
            "seed": self.seed,
            "qubit_to_partition": dict(enumerate(self.qubit_to_partition)),
            "number_of_partitions": len(self.partitions),
            "partition_sizes": [len(p) for p in self.partitions],
            "target_partition_sizes": list(self.target_partition_sizes),
            "capacity_slots": list(self.capacity_slots),
            "weighted_edge_cut": self.weighted_edge_cut,
            "number_of_cross_partition_two_qubit_interactions": self.weighted_edge_cut,
            "partitioning_runtime": self.partitioning_runtime,
            "improving_swaps": self.improving_swaps,
            "interaction_edges": [list(edge) for edge in self.graph.edges],
        }


class KaurSkewedPartitioner:
    def __init__(self, capacities, target_partition_sizes=None, seed=0):
        self.capacities = tuple(capacities)
        self.target_partition_sizes = (
            None if target_partition_sizes is None else tuple(target_partition_sizes)
        )
        self.seed = _integer(seed, "seed")

    @classmethod
    def from_config(cls, config, capacities):
        """Select independently of scheduler/model configuration."""
        get = (
            config.get
            if isinstance(config, Mapping)
            else lambda k, d: getattr(config, k, d)
        )
        name = str(get("partitioner", "OMUSA")).upper()
        if name not in {NAME, "KAUR_SKEWED"}:
            raise ValueError("KaurSkewedPartitioner requires partitioner=KAUR_SKEWED")
        rule = get("kaur_partition_size_rule", CAPACITY_PACKED_SKEW)
        if rule != CAPACITY_PACKED_SKEW:
            raise ValueError(
                "Unsupported default size rule; supply target_partition_sizes"
            )
        return cls(
            capacities,
            get("target_partition_sizes", None),
            get("kaur_partition_seed", 0),
        )

    def partition_interactions(self, num_qubits, interactions):
        """Generic two-qubit events count once each as CNOT-equivalent weights."""
        started = perf_counter()
        graph = InteractionGraph.from_interactions(num_qubits, interactions)
        targets, capacities = partition_targets(
            num_qubits, self.capacities, self.target_partition_sizes
        )
        mapping, swaps = recursive_partition(graph, targets, self.seed)
        return KaurPartitionResult(
            graph,
            mapping,
            targets,
            capacities,
            CAPACITY_PACKED_SKEW if self.target_partition_sizes is None else "EXPLICIT",
            self.seed,
            graph.weighted_cut(mapping),
            perf_counter() - started,
            swaps,
        )

    def partition(self, circuit):
        """Partition a circuit using OMUSA's existing instruction decomposition.

        Returns only spatial ownership. `build_static_gate_plan` preserves the
        prepared operations and annotates dependencies for an execution adapter.
        """
        from omusa.quantum_circuit import _prepare_circuit_for_clustering

        prepared = _prepare_circuit_for_clustering(circuit)
        interactions = []
        for instruction in prepared.data:
            op = instruction.operation
            if op.name == "barrier":
                continue
            if len(instruction.qubits) > 2 or getattr(op, "blocks", None):
                raise ValueError(
                    "Static Kaur partitioning requires decomposed one/two-qubit operations"
                )
            if len(instruction.qubits) == 2:
                interactions.append(
                    tuple(prepared.find_bit(q).index for q in instruction.qubits)
                )
        return self.partition_interactions(prepared.num_qubits, interactions)
