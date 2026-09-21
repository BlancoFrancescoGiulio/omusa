"""Execution-lifetime objective at the simulator's SubJob resolution.

Live intervals are conservative execution intervals, not gate-level activity.
Their per-qubit gaps include retention, contention and communication delays.
"""

from collections import defaultdict


def record_execution(stats, sj, profile):
    """Record only a finished SubJob; stable IDs avoid counting placements twice."""
    stats.setdefault("_coherence_executions", {})[sj.subjob_id] = {
        "start": float(sj.start_time),
        "finish": float(sj.finish_time),
        "qubits": list(sj.qubits_used),
        "profile": profile,
    }


def execution_metrics(executions):
    """Union intervals per logical qubit, then sum gaps within its lifetime.

    Qubits initialize at first use and retire at last use. Overlapping intervals
    count once, regardless of placement order or core. No dependency-edge sum
    is used, so joins and repeated edges cannot multiply a qubit's idle time.
    """
    intervals = defaultdict(list)
    for rec in executions:
        for q in rec["qubits"]:
            intervals[q]  # Include participating qubits with zero-length work.
        for segment in rec["profile"]:
            for _, q in segment["qubits"]:
                intervals[q].append(
                    (
                        rec["start"] + segment["start"],
                        rec["start"] + segment["end"],
                    )
                )
    stalls = {}
    for q, spans in intervals.items():
        end = None
        idle = 0.0
        for start, finish in sorted(spans):
            if end is not None:
                idle += max(0.0, start - end)
            end = finish if end is None else max(end, finish)
        stalls[str(q)] = idle
    total = sum(stalls.values())
    return {
        "start_time": min(rec["start"] for rec in executions),
        "finish_time": max(rec["finish"] for rec in executions),
        "qubit_stall_time_ns": total,
        "mean_qubit_stall_ns": total / max(len(intervals), 1),
        "max_qubit_stall_ns": max(stalls.values(), default=0.0),
        "participating_qubits": len(intervals),
        "qubit_stalls_ns": stalls,
    }


def reward_components(stats):
    """Cost-independent circuit normalization; no hard stall saturation."""
    ideal = max(float(stats["ideal_latency"]), 1.0)
    duration = max(0.0, stats["finish_time"] - stats["start_time"])
    stall = max(0.0, stats["mean_qubit_stall_ns"])
    return {
        "execution_duration_ns": duration,
        "execution_reward_component": ideal / max(duration, ideal),
        "stall_reward_component": -stall / (ideal + stall),
    }
