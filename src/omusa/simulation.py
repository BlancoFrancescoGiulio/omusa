"""Heuristic scheduling actions used by the DATE comparisons."""

import numpy as np

SUPPORTED_HEURISTIC_ALGORITHMS = (
    "EDF",
    "SJF",
    "SSJF",
    "SGF",
    "CAG",
    "FCFS",
    "LCFS",
    "random",
)


def heuristic_priority(sj, algorithm):
    """Return the canonical OMUSA priority for one heuristic scheduler.

    Lower values are scheduled first. ``SSJF`` is the legacy OMUSA name for
    shortest-sub-job-first; in the quantum model its direct counterpart is
    ``SGF`` (shortest-subgraph-first), so both use estimated execution time.
    """
    if algorithm == "EDF":
        return sj.absolute_deadline
    if algorithm == "SJF":
        return sj.relative_deadline
    if algorithm in {"SSJF", "SGF"}:
        return sj.estimated_exec_time
    if algorithm == "CAG":
        return -sj.comm_edges_out
    if algorithm == "FCFS":
        return sj.arrival_time
    if algorithm == "LCFS":
        return -sj.arrival_time
    if algorithm == "random":
        return np.random.rand()
    raise ValueError(
        f"Invalid algorithm {algorithm!r}; expected one of "
        f"{SUPPORTED_HEURISTIC_ALGORITHMS}"
    )


def build_heuristic_action(env, config, algorithm=None):
    """Build the canonical heuristic action tensor used by OMUSA."""
    algorithm = algorithm or config.algorithm
    action = []
    for sj in env.rq:
        priority = heuristic_priority(sj, algorithm)

        sa_choice_feat = np.random.rand(config.num_sas)
        action.append(np.concatenate(([priority], sa_choice_feat)))

    if not action:
        return np.zeros((0, 1 + config.num_sas), dtype=np.float32)

    return np.array(action, dtype=np.float32)


def _build_baseline_action(env, config):
    """Backward-compatible wrapper for the canonical heuristic builder."""
    return build_heuristic_action(env, config)
