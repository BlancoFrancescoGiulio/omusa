"""Capacity-constrained, acyclic gate partitions for ordinary OMUSA SubJobs.

LDG and heavy-edge coarsening are circuit-specific adaptations, not claims to
reproduce a published implementation. METIS is an optional external reference;
its labels are split into feasible acyclic fragments before execution.
"""

from collections import Counter, defaultdict, deque
from time import perf_counter_ns

METHODS = ("OMUSA", "CONTIGUOUS", "LDG", "HEAVY_EDGE", "WBCP", "METIS")
DEFAULT_METHODS = METHODS[:-1]
ALGORITHMS = {
    "OMUSA": {
        "kind": "density/affinity streaming greedy + safe merge",
        "complexity": "O(V*K*(Q+K+Ec) + K^2*(V+E+Q) + V log V+E)",
        "operations": "FIFO topological traversal, cluster scoring, qubit unions, quotient reachability, merge validation",
    },
    "CONTIGUOUS": {
        "kind": "topological next-fit greedy",
        "complexity": "O(V log V+E+V*Q), including output canonicalization",
        "operations": "topological traversal and one capacity union per gate",
    },
    "LDG": {
        "kind": "linear deterministic greedy adaptation",
        "complexity": "O(V*K*(Q+K+Ec)+E)",
        "operations": "predecessor affinity times free-qubit fraction, capacity and cycle checks",
    },
    "HEAVY_EDGE": {
        "kind": "bounded iterative heavy-edge coarsening",
        "complexity": "O(R*(E log E+B*(V+E+Q)))",
        "operations": "weighted quotient edges, sorted candidates, disjoint safe contractions; R rounds, B checks/round",
    },
    "METIS": {
        "kind": "external multilevel graph optimization + DAG repair",
        "complexity": "METIS multilevel heuristic (no optimality bound); repair O(V*K*(Q+K+Ec)+E)",
        "operations": "symmetrize weighted gate graph, METIS, capacity/acyclic label fragmentation",
    },
    "WBCP": {
        "kind": "Kaur 2025 window-based quantum allocation + OMUSA adapter",
        "complexity": "O(V + W*S*(n^2+n*k+I) + V*K*(Q+K+Ec)); S=R*n swap limit/window",
        "operations": "qubit interaction graphs, bounded exact-size swaps, cut+migration acceptance, acyclic gate grouping",
    },
}


def topological_order(n, edges):
    children = [[] for _ in range(n)]
    degree = [0] * n
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n) or u == v:
            raise ValueError("Invalid gate DAG edge")
        children[u].append(v)
        degree[v] += 1
    ready = deque(i for i in range(n) if degree[i] == 0)
    order = []
    while ready:
        u = ready.popleft()
        order.append(u)
        for v in children[u]:
            degree[v] -= 1
            if degree[v] == 0:
                ready.append(v)
    if len(order) != n:
        raise ValueError("Partition quotient or input gate graph contains a cycle")
    return order


def quotient_edges(assignment, edges):
    return {
        (assignment[u], assignment[v])
        for u, v in edges
        if assignment[u] != assignment[v]
    }


def merge_is_acyclic(assignment, edges, source, target):
    mapping = [target if c == source else c for c in assignment]
    labels = {c: i for i, c in enumerate(dict.fromkeys(mapping))}
    try:
        topological_order(
            len(labels), quotient_edges([labels[c] for c in mapping], edges)
        )
    except ValueError:
        return False
    return True


def validate_partition(gates, edges, clusters, capacity):
    flat = [g for cluster in clusters for g in cluster]
    if sorted(flat) != list(range(len(gates))) or any(not c for c in clusters):
        raise ValueError("Each gate must occur in exactly one nonempty partition")
    assignment = [0] * len(gates)
    for c, group in enumerate(clusters):
        if len({q for g in group for q in gates[g]["qubits"]}) > capacity:
            raise ValueError("Partition exceeds the qubit capacity")
        for g in group:
            assignment[g] = c
    topological_order(len(clusters), quotient_edges(assignment, edges))
    return assignment


def _greedy(gates, edges, capacity, order, stats, labels=None):
    from omusa.quantum_circuit import _would_create_cycle

    parents = defaultdict(list)
    for u, v in edges:
        parents[v].append(u)
    groups, qubits, group_labels = [], [], []
    assignment = [-1] * len(gates)
    children = defaultdict(set)
    for g in order:
        qs = set(gates[g]["qubits"])
        pred_counts = Counter(assignment[p] for p in parents[g])
        pred_groups = set(pred_counts)
        candidates = []
        for c, used in enumerate(qubits):
            stats["candidate_checks"] += 1
            if labels is not None and group_labels[c] != labels[g]:
                continue
            if len(used | qs) > capacity:
                continue
            stats["cycle_checks"] += 1
            if _would_create_cycle(c, pred_groups - {c}, children):
                continue
            # LDG's linear occupancy penalty uses unique qubits, the physical
            # capacity constraint here, instead of the usual vertex count.
            score = pred_counts[c] * (1.0 - len(used) / capacity)
            candidates.append((score, -len(used), -c, c))
        if candidates:
            c = max(candidates)[-1]
            groups[c].append(g)
            qubits[c].update(qs)
        else:
            c = len(groups)
            groups.append([g])
            qubits.append(qs)
            group_labels.append(labels[g] if labels is not None else None)
        assignment[g] = c
        for p in pred_groups - {c}:
            children[p].add(c)
    return groups


def partition_gates(
    gates,
    edges,
    num_qubits,
    capacity,
    method="OMUSA",
    max_subjobs=20,
    seed=0,
    rounds=8,
    candidate_budget=2000,
):
    """Return clusters and actual uncached Python wall time (including validation).

    max_subjobs is a soft target, as in OMUSA: physical capacity and DAG
    correctness take precedence. Budgets bound expensive coarsening searches.
    """
    method = method.upper()
    if method not in METHODS:
        raise ValueError(f"Unknown gate partitioner: {method}")
    if capacity < 1 or max_subjobs < 1 or rounds < 1 or candidate_budget < 1:
        raise ValueError(
            "Capacity, target, rounds and candidate budget must be positive"
        )
    # Exclude one-time imports from per-operation timings, including METIS load.
    from omusa.quantum_circuit import _cluster_gates

    if method == "METIS":
        try:
            import pymetis
        except ImportError as exc:
            raise ImportError(
                "METIS requires the optional partitioning extra: pip install -e '.[partitioning]'"
            ) from exc
    started = perf_counter_ns()
    order = topological_order(len(gates), edges)
    if any(len(set(g["qubits"])) > capacity for g in gates):
        raise ValueError("A gate is wider than the partition capacity")
    if any(q < 0 or q >= num_qubits for g in gates for q in g["qubits"]):
        raise ValueError("Gate operand outside circuit")
    stats = {
        "candidate_checks": 0,
        "cycle_checks": 0,
        "rounds": 0,
        "candidate_budget_exhausted_rounds": 0,
    }
    if method == "OMUSA":
        groups = _cluster_gates(gates, edges, num_qubits, capacity, max_subjobs)
        # Legacy routine is timed unmodified apart from dependency-safe merging.
        stats["candidate_checks"] = None
        stats["cycle_checks"] = None
    elif method == "CONTIGUOUS":
        groups, used = [], set()
        for g in order:
            qs = set(gates[g]["qubits"])
            stats["candidate_checks"] += 1
            if not groups or len(used | qs) > capacity:
                groups.append([])
                used = set()
            groups[-1].append(g)
            used.update(qs)
    elif method == "LDG":
        groups = _greedy(gates, edges, capacity, order, stats)
    elif method == "WBCP":
        from omusa.partitioners.windowed import windowed_labels

        labels, allocation_stats = windowed_labels(
            gates, order, num_qubits, capacity, rounds
        )
        stats.update(allocation_stats)
        groups = _greedy(gates, edges, capacity, order, stats, labels=labels)
    elif method == "HEAVY_EDGE":
        groups = {i: [i] for i in order}
        qubits = {i: set(gates[i]["qubits"]) for i in order}
        assignment = list(range(len(gates)))
        for _ in range(rounds):
            stats["rounds"] += 1
            weights = Counter(
                (assignment[u], assignment[v])
                for u, v in edges
                if assignment[u] != assignment[v]
            )
            candidates = sorted(weights, key=lambda pair: (-weights[pair], pair))
            touched, merged, checked = set(), 0, 0
            for u, v in candidates:
                if u in touched or v in touched:
                    continue
                if checked >= candidate_budget:
                    stats["candidate_budget_exhausted_rounds"] += 1
                    break
                checked += 1
                stats["candidate_checks"] += 1
                if len(qubits[u] | qubits[v]) > capacity:
                    continue
                stats["cycle_checks"] += 1
                if not merge_is_acyclic(assignment, edges, v, u):
                    continue
                for g in groups[v]:
                    assignment[g] = u
                groups[u].extend(groups.pop(v))
                qubits[u].update(qubits.pop(v))
                touched.update((u, v))
                merged += 1
            if not merged:
                break
        groups = list(groups.values())
    else:
        adjacency = [Counter() for _ in gates]
        for u, v in edges:
            adjacency[u][v] += 1
            adjacency[v][u] += 1
        starts, neighbors, weights = [0], [], []
        for adjacent in adjacency:
            for v, weight in sorted(adjacent.items()):
                neighbors.append(v)
                weights.append(weight)
            starts.append(len(neighbors))
        target = min(len(gates), max(1, (num_qubits + capacity - 1) // capacity))
        labels = [0] * len(gates)
        if target > 1:
            _, labels = pymetis.part_graph(
                target,
                adjacency=pymetis.CSRAdjacency(starts, neighbors),
                eweights=weights,
                options=pymetis.Options(seed=int(seed), niter=10),
            )
        stats["metis_requested_parts"] = target
        groups = _greedy(gates, edges, capacity, order, stats, labels=labels)
        stats["metis_repair_extra_parts"] = len(groups) - len(set(labels))
    groups = [sorted(c) for c in groups]
    validate_partition(gates, edges, groups, capacity)
    stats.update(
        partitioner=method,
        partitioning_time_ms=(perf_counter_ns() - started) / 1e6,
        subjob_target_exceeded=len(groups) > max_subjobs,
    )
    return groups, stats
