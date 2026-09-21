"""Bounded implementation of the qubit-allocation objective in Kaur et al.

Algorithms 1/3, arXiv:2501.14947 (2025): interaction graphs per two-qubit-gate
window, history-weighted proposals, accepted only when cut + migration improves.
The separate OMUSA adapter groups gates by allocation label and preserves the
ordinary state-transfer execution model; it does not implement remote gates.
"""

from collections import Counter


def cut(weights, assignment):
    return sum(w for (u, v), w in weights.items() if assignment[u] != assignment[v])


def improve_swaps(weights, assignment, max_swaps, stats):
    """Exact-size k-way positive-gain KL-style swaps, with a hard swap limit.

    Gain(a,b) = affinity(a,B)-affinity(a,A) + affinity(b,A)-affinity(b,B)
                - 2*w(a,b). Labels A and B remain fixed, preserving capacity.
    This bounded local search is not KL's negative-move/best-prefix variant.
    """
    n = len(assignment)
    k = max(assignment, default=-1) + 1
    result = list(assignment)
    for _ in range(max_swaps):
        affinity = [[0] * k for _ in range(n)]
        for (u, v), weight in weights.items():
            affinity[u][result[v]] += weight
            affinity[v][result[u]] += weight
        best = (0, 0, 0)
        for a in range(n):
            for b in range(a + 1, n):
                A, B = result[a], result[b]
                if A == B:
                    continue
                stats["qubit_swap_candidate_checks"] += 1
                gain = (
                    affinity[a][B]
                    - affinity[a][A]
                    + affinity[b][A]
                    - affinity[b][B]
                    - 2 * weights.get((a, b), 0)
                )
                if gain > best[0]:
                    best = gain, a, b
        if best[0] <= 0:
            return result
        _, a, b = best
        result[a], result[b] = result[b], result[a]
        stats["qubit_swaps"] += 1
    stats["swap_budget_reached_windows"] += 1
    return result


def windowed_labels(gates, order, num_qubits, capacity, rounds=8, window_size=128):
    """Return gate grouping labels plus allocation/cost counters.

    A label is (window, operand partition IDs). Cross-allocation two-qubit gates
    remain one atomic gate; they are later packed into ordinary executable
    SubJobs with both operands. Thus estimated EPR cost is only an allocation
    diagnostic, never silently substituted for OMUSA network traffic.
    """
    windows, current, two_qubit = [], [], 0
    for g in order:
        operands = gates[g]["qubits"]
        if len(operands) > 2:
            raise ValueError("WBCP requires decomposed one/two-qubit gates")
        if len(operands) == 2 and two_qubit == window_size:
            windows.append(current)
            current, two_qubit = [], 0
        current.append(g)
        two_qubit += len(operands) == 2
    if current:
        windows.append(current)
    assignment = [q // capacity for q in range(num_qubits)]
    labels = [None] * len(gates)
    stats = dict(
        qubit_swap_candidate_checks=0,
        qubit_swaps=0,
        swap_budget_reached_windows=0,
        wbcp_windows=len(windows),
        wbcp_window_two_qubit_gates=window_size,
        wbcp_allocation_cut=0,
        wbcp_migrated_qubits=0,
        wbcp_allocation_objective=0,
    )
    for index, group in enumerate(windows):
        raw = Counter(
            tuple(sorted(gates[g]["qubits"]))
            for g in group
            if len(gates[g]["qubits"]) == 2
        )
        weighted = {
            edge: w * (2 if index and assignment[edge[0]] == assignment[edge[1]] else 1)
            for edge, w in raw.items()
        }
        proposed = improve_swaps(
            weighted, assignment, rounds * max(1, num_qubits), stats
        )
        moved = sum(a != b for a, b in zip(assignment, proposed)) if index else 0
        if cut(raw, proposed) + moved <= cut(raw, assignment):
            assignment = proposed
        else:
            moved = 0
        communication = cut(raw, assignment)
        stats["wbcp_allocation_cut"] += communication
        stats["wbcp_migrated_qubits"] += moved
        stats["wbcp_allocation_objective"] += communication + moved
        for g in group:
            labels[g] = (
                index,
                tuple(sorted({assignment[q] for q in gates[g]["qubits"]})),
            )
    return labels, stats
