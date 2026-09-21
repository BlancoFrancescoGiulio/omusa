"""Lightweight metrics for Milestone 1 single-core experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np


def _completed_stats(env):
    return [s for s in getattr(env, "_job_stats", {}).values() if s.get("completed")]


def _execution_intervals_from_history(env) -> List[Dict[str, Any]]:
    intervals = []
    specs_by_job = getattr(env, "_job_subjob_specs", {})
    for rec in getattr(env, "schedule_history", []):
        start = float(rec.get("start_time", 0.0))
        finish = float(rec.get("finish_time", start))
        if finish <= start:
            continue

        job_id = rec.get("job_instance_id")
        subjob_id = rec.get("subjob_id")
        spec = None
        for candidate in specs_by_job.get(job_id, []):
            if candidate.get("subjob_id") == subjob_id:
                spec = candidate
                break

        if spec is None:
            count = int(rec.get("num_qubits_used", 0))
            intervals.append(
                {
                    "start": start,
                    "end": finish,
                    "count": count,
                    "qcore_id": int(rec.get("qcore_id", 0)),
                    "kind": "execution",
                }
            )
            continue

        duration = max(finish - start, 1.0)
        lifetimes = spec.get("qubit_lifetimes") or {}
        qubits = spec.get("qubits_used") or rec.get("qubits_used") or []
        for q in qubits:
            raw = lifetimes.get(q, lifetimes.get(str(q), (0.0, duration)))
            rel_start = max(0.0, min(float(raw[0]), duration))
            rel_end = max(0.0, min(float(raw[1]), duration))
            if rel_end <= rel_start:
                continue
            intervals.append(
                {
                    "start": start + rel_start,
                    "end": start + rel_end,
                    "count": 1,
                    "qcore_id": int(rec.get("qcore_id", 0)),
                    "kind": "execution",
                }
            )
    return intervals


def _wca_intervals(env) -> List[Dict[str, Any]]:
    intervals = []
    for jid, stats in getattr(env, "_job_stats", {}).items():
        if stats.get("start_time") is None or stats.get("finish_time") is None:
            continue
        start = float(stats["start_time"])
        finish = float(stats["finish_time"])
        if finish <= start:
            continue
        intervals.append(
            {
                "start": start,
                "end": finish,
                "count": int(stats.get("nominal_logical_width", 0)),
                "qcore_id": 0,
                "kind": "wca_nominal_hold",
            }
        )
    return intervals


def _wca_multicore_intervals(env) -> List[Dict[str, Any]]:
    """Approximate WCA per-core reservations from schedule history.

    WCA2 records one full-circuit reservation per selected core. WCA1 records
    SubJob placements; for Milestone 2 we conservatively turn all records of
    one job on one core into a whole-job block from the first local SubJob start
    to the last local SubJob finish.
    """
    intervals = []
    grouped = {}
    for rec in getattr(env, "schedule_history", []):
        start = rec.get("start_time")
        finish = rec.get("finish_time")
        if start is None or finish is None or float(finish) <= float(start):
            continue
        qcore_id = int(rec.get("qcore_id", 0))
        count = int(rec.get("num_qubits_used", 0))
        if rec.get("is_wca2_allocation"):
            intervals.append(
                {
                    "start": float(start),
                    "end": float(finish),
                    "count": count,
                    "qcore_id": qcore_id,
                    "kind": "wca2_nominal_hold",
                }
            )
            continue

        key = (rec.get("job_instance_id"), qcore_id)
        item = grouped.setdefault(
            key,
            {
                "start": float(start),
                "end": float(finish),
                "qubits": set(),
                "fallback_count": 0,
            },
        )
        item["start"] = min(item["start"], float(start))
        item["end"] = max(item["end"], float(finish))
        qubits = rec.get("qubits_used") or []
        item["qubits"].update(qubits)
        item["fallback_count"] = max(item["fallback_count"], count)

    for (_, qcore_id), item in grouped.items():
        count = len(item["qubits"]) or int(item["fallback_count"])
        if item["end"] > item["start"] and count > 0:
            intervals.append(
                {
                    "start": item["start"],
                    "end": item["end"],
                    "count": count,
                    "qcore_id": int(qcore_id),
                    "kind": "wca1_whole_job_hold",
                }
            )
    return intervals


def _retention_intervals(env) -> List[Dict[str, Any]]:
    intervals = []
    for rec in getattr(env, "schedule_history", []):
        for phase in rec.get("retention_phases", []) or []:
            start = phase.get("start")
            end = phase.get("end")
            if start is None:
                continue
            if end is None:
                end = getattr(env, "current_time", start)
            start = float(start)
            end = float(end)
            if end <= start:
                continue
            intervals.append(
                {
                    "start": start,
                    "end": end,
                    "count": int(phase.get("qubits", 0)),
                    "qcore_id": int(rec.get("qcore_id", 0)),
                    "kind": "retention",
                }
            )
    return intervals


def _area_and_peak(intervals: Iterable[Dict[str, Any]]) -> tuple[float, int]:
    events = []
    for interval in intervals:
        start = float(interval["start"])
        end = float(interval["end"])
        count = int(interval.get("count", 0))
        if end <= start or count <= 0:
            continue
        events.append((start, count))
        events.append((end, -count))
    if not events:
        return 0.0, 0
    events.sort(key=lambda item: (item[0], item[1]))
    area = 0.0
    current = 0
    peak = 0
    last_t = events[0][0]
    for t, delta in events:
        if t > last_t:
            area += current * (t - last_t)
            last_t = t
        current += delta
        peak = max(peak, current)
    return area, peak


def _area_and_peak_by_core(
    intervals: Iterable[Dict[str, Any]],
    num_qcores: int,
) -> tuple[list[float], list[int]]:
    per_core = [[] for _ in range(num_qcores)]
    for interval in intervals:
        qcore_id = int(interval.get("qcore_id", 0))
        if 0 <= qcore_id < num_qcores:
            per_core[qcore_id].append(interval)
    areas = []
    peaks = []
    for core_intervals in per_core:
        area, peak = _area_and_peak(core_intervals)
        areas.append(float(area))
        peaks.append(int(peak))
    return areas, peaks


def _offered_workload_metrics(
    trace_path: str | Path,
    total_effective_capacity: int,
    core_capacity: int,
) -> Dict[str, Any]:
    """Return policy-independent workload pressure from the input trace.

    Completed-work utilization is scheduler dependent and can look deceptively
    low when a policy rejects or fails to drain work. These quantities use all
    jobs offered by the trace and its fixed arrival span, so every baseline in
    one case receives exactly the same numerator and denominator.
    """
    try:
        with open(trace_path, "r") as handle:
            trace = json.load(handle)
    except (OSError, TypeError, json.JSONDecodeError):
        return {
            "offered_execution_qubit_time": 0.0,
            "trace_arrival_span": 0.0,
            "offered_load": 0.0,
            "offered_load_one_core_equivalent": 0.0,
            "max_subjobs_per_job_observed": 0,
            "subjob_limit_violation_jobs": 0,
        }

    offered_qubit_time = 0.0
    arrivals = []
    counts = []
    configured_limit = int(trace.get("max_subjobs_per_job", 0) or 0)
    for event in trace.get("jobs", []):
        arrivals.append(float(event.get("arrival_time", 0.0)))
        specs = event.get("subjob_specs", []) or []
        counts.append(len(specs))
        for spec in specs:
            duration = max(float(spec.get("estimated_exec_time", 0.0)), 0.0)
            lifetimes = spec.get("qubit_lifetimes") or {}
            qubits = spec.get("qubits_used") or []
            if lifetimes:
                for raw in lifetimes.values():
                    offered_qubit_time += max(
                        0.0,
                        min(float(raw[1]), duration) - max(float(raw[0]), 0.0),
                    )
            else:
                offered_qubit_time += duration * len(qubits)

    arrival_span = max(arrivals) - min(arrivals) if len(arrivals) > 1 else 0.0
    system_capacity_time = arrival_span * max(int(total_effective_capacity), 1)
    one_core_capacity_time = arrival_span * max(int(core_capacity), 1)
    return {
        "offered_execution_qubit_time": float(offered_qubit_time),
        "trace_arrival_span": float(arrival_span),
        "offered_load": float(
            offered_qubit_time / system_capacity_time
            if system_capacity_time > 0
            else 0.0
        ),
        "offered_load_one_core_equivalent": float(
            offered_qubit_time / one_core_capacity_time
            if one_core_capacity_time > 0
            else 0.0
        ),
        "max_subjobs_per_job_observed": int(max(counts, default=0)),
        "subjob_limit_violation_jobs": int(
            sum(count > configured_limit for count in counts)
            if configured_limit > 0
            else 0
        ),
    }


def _lifetime_event_counts(env) -> tuple[int, int]:
    early = 0
    late = 0
    for specs in getattr(env, "_job_subjob_specs", {}).values():
        for spec in specs:
            duration = float(spec.get("estimated_exec_time", 0.0))
            for raw in (spec.get("qubit_lifetimes") or {}).values():
                rel_start = float(raw[0])
                rel_end = float(raw[1])
                if rel_start > 0.0:
                    late += 1
                if duration > 0.0 and rel_end < duration:
                    early += 1
    return early, late


def _overlapping_job_count(env) -> int:
    completed = _completed_stats(env)
    count = 0
    for i, a in enumerate(completed):
        a0, a1 = a.get("start_time"), a.get("finish_time")
        if a0 is None or a1 is None:
            continue
        overlaps = False
        for j, b in enumerate(completed):
            if i == j:
                continue
            b0, b1 = b.get("start_time"), b.get("finish_time")
            if b0 is None or b1 is None:
                continue
            if max(a0, b0) < min(a1, b1):
                overlaps = True
                break
        if overlaps:
            count += 1
    return count


def _assignment_map_from_history(env) -> Dict[int, Dict[int, int]]:
    assignments: Dict[int, Dict[int, int]] = {}
    for rec in getattr(env, "schedule_history", []):
        jid = rec.get("job_instance_id")
        if jid is None:
            continue
        jid = int(jid)
        if rec.get("wca2_internal_assignments"):
            internal = rec.get("wca2_internal_assignments") or {}
            assignments.setdefault(jid, {})
            for sid, core in internal.items():
                assignments[jid][int(sid)] = int(core)
            continue
        sid = rec.get("subjob_id")
        if sid is None or int(sid) < 0:
            continue
        assignments.setdefault(jid, {})[int(sid)] = int(rec.get("qcore_id", 0))
    return assignments


def _dependency_locality_metrics(env) -> Dict[str, Any]:
    assignments = _assignment_map_from_history(env)
    total_pairs = 0
    same_pairs = 0
    boundary_transferred = 0

    for jid, specs in getattr(env, "_job_subjob_specs", {}).items():
        amap = assignments.get(int(jid), {})
        for spec in specs:
            src = int(spec.get("subjob_id", -1))
            if src not in amap:
                continue
            shared_out = spec.get("shared_qubits_out") or {}
            for dst_raw, n_qubits_raw in shared_out.items():
                dst = int(dst_raw)
                if dst not in amap:
                    continue
                total_pairs += 1
                if amap[src] == amap[dst]:
                    same_pairs += 1
                else:
                    boundary_transferred += int(n_qubits_raw)

    return {
        "dependent_subjob_pairs": int(total_pairs),
        "dependent_subjob_pairs_same_core": int(same_pairs),
        "dependent_subjob_pairs_same_core_pct": (
            float(same_pairs / total_pairs) if total_pairs else 0.0
        ),
        "boundary_qubits_transferred": int(boundary_transferred),
    }


def _transfer_metrics(env) -> Dict[str, Any]:
    mesh = getattr(env, "mesh", None)
    events = list(getattr(mesh, "transfer_history", []) or [])
    grouped = {}
    for event in events:
        key = (
            int(event.get("job_instance_id", -1)),
            int(event.get("subjob_id", -1)),
            int(event.get("src_core", -1)),
            int(event.get("dst_core", -1)),
        )
        item = grouped.setdefault(
            key,
            {
                "start": float(event.get("start", 0.0)),
                "end": float(event.get("end", 0.0)),
                "n_qubits": int(event.get("n_qubits", 0)),
                "hops": 0,
            },
        )
        item["start"] = min(item["start"], float(event.get("start", 0.0)))
        item["end"] = max(item["end"], float(event.get("end", 0.0)))
        item["n_qubits"] = max(item["n_qubits"], int(event.get("n_qubits", 0)))
        item["hops"] += 1

    transfer_latencies = [
        max(0.0, item["end"] - item["start"]) for item in grouped.values()
    ]
    hop_weighted_traffic = sum(int(event.get("n_qubits", 0)) for event in events)
    total_hop_time = sum(
        max(0.0, float(event.get("end", 0.0)) - float(event.get("start", 0.0)))
        for event in events
    )
    job_stats = env.job_statistics() if hasattr(env, "job_statistics") else {}

    return {
        "num_intercore_transfers": int(
            job_stats.get("total_cross_core_edges", len(grouped))
        ),
        "hop_weighted_intercore_traffic": int(hop_weighted_traffic),
        "total_communication_time": float(
            job_stats.get("avg_intercore_comm", 0.0)
            * max(int(job_stats.get("num_completed", 0)), 1)
        ),
        "total_transfer_hop_time": float(total_hop_time),
        "avg_transfer_latency": (
            float(np.mean(transfer_latencies)) if transfer_latencies else 0.0
        ),
        "communication_delay": float(total_hop_time),
        "link_contention_delay": 0.0,
        "total_cross_core_edges": int(job_stats.get("total_cross_core_edges", 0)),
        "total_cross_core_qubits": int(job_stats.get("total_cross_core_qubits", 0)),
        "avg_cross_core_edges": float(job_stats.get("avg_cross_core_edges", 0.0)),
        "avg_cross_core_qubits": float(job_stats.get("avg_cross_core_qubits", 0.0)),
    }


def aggregate_single_core_metrics(
    env,
    baseline: str,
    core_capacity: int,
    deadline_tightness: str,
    decision_times: Iterable[float],
    trace_path: str,
) -> Dict[str, Any]:
    """Build one compact metrics row from a completed run."""
    lm = env.latency_metrics()
    completed = _completed_stats(env)
    total_admitted = env.total_arrived_jobs_be + env.total_arrived_jobs_hrt
    total_jobs = total_admitted + env.total_rejected_jobs
    deadline_misses = env.deadline_misses_be + env.deadline_misses_hrt
    deadline_hits = env.deadline_hits_be + env.deadline_hits_hrt
    deadline_evaluated = deadline_hits + deadline_misses
    decision_times = list(decision_times)

    if getattr(env, "whole_circuit_allocation", False):
        execution_intervals = _wca_intervals(env)
    else:
        execution_intervals = _execution_intervals_from_history(env)
    retention_intervals = _retention_intervals(env)
    all_intervals = execution_intervals + retention_intervals

    exec_area, exec_peak = _area_and_peak(execution_intervals)
    retained_area, retained_peak = _area_and_peak(retention_intervals)
    _, combined_peak = _area_and_peak(all_intervals)
    makespan = float(getattr(env, "current_time", 0.0))
    capacity_time = max(makespan * max(core_capacity, 1), 1.0)

    response_times = [
        float(s["finish_time"] - s["arrival_time"])
        for s in completed
        if s.get("finish_time") is not None
    ]
    early_release, late_init = _lifetime_event_counts(env)
    p95_decision = float(np.percentile(decision_times, 95)) if decision_times else 0.0

    row = {
        "baseline": baseline,
        "core_capacity": int(core_capacity),
        "deadline_tightness": deadline_tightness,
        "trace_path": str(trace_path),
        "total_jobs": int(total_jobs),
        "offered_jobs": int(total_jobs),
        "admitted_jobs": int(total_admitted),
        "rejected_jobs": int(env.total_rejected_jobs),
        "completed_jobs": int(lm["num_completed_jobs"]),
        "deadline_misses": int(deadline_misses),
        "deadline_hits": int(deadline_hits),
        "deadline_evaluated_jobs": int(deadline_evaluated),
        "incomplete_admitted_jobs": int(max(total_admitted - deadline_evaluated, 0)),
        "admission_rate": (float(total_admitted / total_jobs) if total_jobs else 0.0),
        "rejection_ratio": (
            float(env.total_rejected_jobs / total_jobs) if total_jobs else 0.0
        ),
        "service_success_ratio": (
            float(deadline_hits / total_jobs) if total_jobs else 0.0
        ),
        "service_failure_ratio": (
            float(
                (
                    env.total_rejected_jobs
                    + deadline_misses
                    + max(total_admitted - deadline_evaluated, 0)
                )
                / total_jobs
            )
            if total_jobs
            else 0.0
        ),
        "completion_rate": (
            float(lm["num_completed_jobs"] / total_jobs) if total_jobs else 0.0
        ),
        "deadline_miss_ratio": (
            float(deadline_misses / total_admitted) if total_admitted else 0.0
        ),
        "deadline_hit_ratio": (
            float(deadline_hits / deadline_evaluated) if deadline_evaluated else 0.0
        ),
        "deadline_miss_ratio_evaluated": (
            float(deadline_misses / deadline_evaluated) if deadline_evaluated else 0.0
        ),
        "deadline_hit_ratio_admitted": (
            float(deadline_hits / total_admitted) if total_admitted else 0.0
        ),
        "avg_response_time": (
            float(np.mean(response_times)) if response_times else 0.0
        ),
        "avg_normalized_latency_ratio": float(lm["avg_latency_ratio"]),
        "makespan": makespan,
        "jobs_throughput_per_s": float(
            lm["num_completed_jobs"] * 1e9 / makespan if makespan > 0 else 0.0
        ),
        "subjobs_throughput_per_s": float(
            getattr(env, "executed_sjs", 0) * 1e9 / makespan if makespan > 0 else 0.0
        ),
        "executed_subjobs": int(getattr(env, "executed_sjs", 0)),
        "avg_real_latency": float(lm.get("avg_real_latency", 0.0)),
        "avg_ideal_latency": float(lm.get("avg_ideal_latency", 0.0)),
        "avg_arch_ideal_latency": float(lm.get("avg_arch_ideal_latency", 0.0)),
        "avg_arch_normalized_latency_ratio": float(
            lm.get("avg_arch_latency_ratio", 0.0)
        ),
        "avg_physical_qubit_utilization": float(
            (exec_area + retained_area) / capacity_time
        ),
        "peak_physical_qubit_utilization": float(combined_peak / max(core_capacity, 1)),
        "rejected_nominal_oversize": int(getattr(env, "rejected_nominal_oversize", 0)),
        "completed_nominal_oversize": int(
            sum(1 for s in completed if s.get("nominal_oversize"))
        ),
        "total_retained_qubit_time": float(retained_area),
        "avg_retained_qubit_count": float(
            retained_area / makespan if makespan > 0 else 0.0
        ),
        "peak_retained_qubit_count": int(retained_peak),
        "early_release_event_count": int(early_release),
        "late_initialization_event_count": int(late_init),
        "intra_circuit_reuse_event_count": int(min(early_release, late_init)),
        "inter_circuit_reuse_event_count": int(_overlapping_job_count(env)),
        "avg_scheduler_decision_time_s": (
            float(np.mean(decision_times)) if decision_times else 0.0
        ),
        "p95_scheduler_decision_time_s": p95_decision,
        "max_scheduler_decision_time_s": (
            float(max(decision_times)) if decision_times else 0.0
        ),
    }
    row.update(_offered_workload_metrics(trace_path, core_capacity, core_capacity))
    return row


def aggregate_multi_core_metrics(
    env,
    baseline: str,
    mesh_rows: int,
    mesh_cols: int,
    core_capacity: int,
    deadline_tightness: str,
    decision_times: Iterable[float],
    trace_path: str,
) -> Dict[str, Any]:
    """Build one compact metrics row for Milestone 2 multi-core runs."""
    lm = env.latency_metrics()
    completed = _completed_stats(env)
    total_admitted = env.total_arrived_jobs_be + env.total_arrived_jobs_hrt
    total_jobs = total_admitted + env.total_rejected_jobs
    deadline_misses = env.deadline_misses_be + env.deadline_misses_hrt
    deadline_hits = env.deadline_hits_be + env.deadline_hits_hrt
    deadline_evaluated = deadline_hits + deadline_misses
    decision_times = list(decision_times)
    num_qcores = int(getattr(env, "num_qcores", mesh_rows * mesh_cols))

    if getattr(env, "whole_circuit_allocation", False):
        execution_intervals = _wca_multicore_intervals(env)
    else:
        execution_intervals = _execution_intervals_from_history(env)
    retention_intervals = _retention_intervals(env)

    all_intervals = execution_intervals + retention_intervals
    exec_area, exec_peak = _area_and_peak(execution_intervals)
    retained_area, retained_peak = _area_and_peak(retention_intervals)
    _, combined_peak = _area_and_peak(all_intervals)
    per_core_area, per_core_peak = _area_and_peak_by_core(all_intervals, num_qcores)

    makespan = float(getattr(env, "current_time", 0.0))
    effective_capacities = list(
        getattr(env, "effective_capacities", [core_capacity] * num_qcores)
    )
    total_effective_capacity = max(sum(effective_capacities), 1)
    capacity_time = max(makespan * total_effective_capacity, 1.0)
    per_core_util = [
        float(area / max(makespan * max(cap, 1), 1.0))
        for area, cap in zip(per_core_area, effective_capacities)
    ]

    response_times = [
        float(s["finish_time"] - s["arrival_time"])
        for s in completed
        if s.get("finish_time") is not None
    ]
    early_release, late_init = _lifetime_event_counts(env)
    p95_decision = float(np.percentile(decision_times, 95)) if decision_times else 0.0
    transfer = _transfer_metrics(env)
    locality = _dependency_locality_metrics(env)
    job_stats = env.job_statistics() if hasattr(env, "job_statistics") else {}

    tenant_rates = []
    tenant_rates_all = []
    arrived_per_tenant = list(getattr(env, "arrived_jobs_per_tenant", []))
    hits_per_tenant = list(getattr(env, "deadline_hits_per_tenant", []))
    for arrived, hits in zip(arrived_per_tenant, hits_per_tenant):
        rate = float(hits / arrived) if arrived else None
        tenant_rates_all.append(rate)
        if rate is not None:
            tenant_rates.append(rate)
    tenant_rate_sum = sum(tenant_rates)
    tenant_rate_sq_sum = sum(rate * rate for rate in tenant_rates)
    tenant_jain = (
        tenant_rate_sum * tenant_rate_sum / (len(tenant_rates) * tenant_rate_sq_sum)
        if tenant_rates and tenant_rate_sq_sum > 0
        else 0.0
    )

    row = {
        "baseline": baseline,
        "latency_definition": (
            "response_time"
            if getattr(env, "_latency_reward_uses_response_time", False)
            else "execution_span"
        ),
        "reward_w_latency": float(getattr(env, "_reward_w_latency", 0.0)),
        "reward_w_deadline": float(getattr(env, "_reward_w_deadline", 0.0)),
        "reward_w_stall": float(getattr(env, "_reward_w_stall", 0.0)),
        "scheduling_period_ns": float(getattr(env, "scheduling_period", 0.0)),
        "teledata_cost_ns_per_qubit_hop": float(getattr(env, "teledata_cost", 0.0)),
        "deferred_orphan_teledata_enabled": bool(
            getattr(env, "deferred_orphan_teledata_enabled", False)
        ),
        "mesh_rows": int(mesh_rows),
        "mesh_cols": int(mesh_cols),
        "mesh_size": f"{int(mesh_rows)}x{int(mesh_cols)}",
        "num_qcores": int(num_qcores),
        "core_capacity": int(core_capacity),
        "total_effective_capacity": int(total_effective_capacity),
        "deadline_tightness": deadline_tightness,
        "trace_path": str(trace_path),
        "total_jobs": int(total_jobs),
        "offered_jobs": int(total_jobs),
        "admitted_jobs": int(total_admitted),
        "rejected_jobs": int(env.total_rejected_jobs),
        "completed_jobs": int(lm["num_completed_jobs"]),
        "deadline_misses": int(deadline_misses),
        "deadline_hits": int(deadline_hits),
        "deadline_evaluated_jobs": int(deadline_evaluated),
        "incomplete_admitted_jobs": int(max(total_admitted - deadline_evaluated, 0)),
        "admission_rate": (float(total_admitted / total_jobs) if total_jobs else 0.0),
        "rejection_ratio": (
            float(env.total_rejected_jobs / total_jobs) if total_jobs else 0.0
        ),
        "service_success_ratio": (
            float(deadline_hits / total_jobs) if total_jobs else 0.0
        ),
        "service_failure_ratio": (
            float(
                (
                    env.total_rejected_jobs
                    + deadline_misses
                    + max(total_admitted - deadline_evaluated, 0)
                )
                / total_jobs
            )
            if total_jobs
            else 0.0
        ),
        "completion_rate": (
            float(lm["num_completed_jobs"] / total_jobs) if total_jobs else 0.0
        ),
        "deadline_miss_ratio": (
            float(deadline_misses / total_admitted) if total_admitted else 0.0
        ),
        "deadline_hit_ratio": (
            float(deadline_hits / deadline_evaluated) if deadline_evaluated else 0.0
        ),
        "deadline_miss_ratio_evaluated": (
            float(deadline_misses / deadline_evaluated) if deadline_evaluated else 0.0
        ),
        "deadline_hit_ratio_admitted": (
            float(deadline_hits / total_admitted) if total_admitted else 0.0
        ),
        "avg_response_time": (
            float(np.mean(response_times)) if response_times else 0.0
        ),
        "avg_normalized_latency_ratio": float(lm["avg_latency_ratio"]),
        "makespan": makespan,
        "jobs_throughput_per_s": float(
            lm["num_completed_jobs"] * 1e9 / makespan if makespan > 0 else 0.0
        ),
        "subjobs_throughput_per_s": float(
            getattr(env, "executed_sjs", 0) * 1e9 / makespan if makespan > 0 else 0.0
        ),
        "executed_subjobs": int(getattr(env, "executed_sjs", 0)),
        "avg_real_latency": float(lm.get("avg_real_latency", 0.0)),
        "avg_ideal_latency": float(lm.get("avg_ideal_latency", 0.0)),
        "avg_arch_ideal_latency": float(lm.get("avg_arch_ideal_latency", 0.0)),
        "avg_arch_normalized_latency_ratio": float(
            lm.get("avg_arch_latency_ratio", 0.0)
        ),
        "avg_queue_wait": float(job_stats.get("avg_queue_wait", 0.0)),
        "avg_stall_time": float(job_stats.get("avg_stall_time", 0.0)),
        "avg_intercore_communication_time": float(
            job_stats.get("avg_intercore_comm", 0.0)
        ),
        "avg_deadline_slack": float(job_stats.get("avg_slack", 0.0)),
        "jobs_with_cross_core_pct": float(
            job_stats.get("pct_jobs_with_cross_core", 0.0)
        ),
        "num_tenants": int(getattr(env, "num_tenants", len(tenant_rates))),
        "active_tenants": int(len(tenant_rates)),
        "tenant_deadline_hit_ratio_mean": float(
            np.mean(tenant_rates) if tenant_rates else 0.0
        ),
        "tenant_deadline_hit_ratio_std": float(
            np.std(tenant_rates) if tenant_rates else 0.0
        ),
        "tenant_deadline_hit_ratio_min": float(
            min(tenant_rates) if tenant_rates else 0.0
        ),
        "tenant_deadline_hit_ratio_max": float(
            max(tenant_rates) if tenant_rates else 0.0
        ),
        "tenant_deadline_hit_jain_fairness": float(tenant_jain),
        "per_tenant_deadline_hit_ratio_json": json.dumps(tenant_rates_all),
        "avg_physical_qubit_utilization": float(
            (exec_area + retained_area) / capacity_time
        ),
        "peak_physical_qubit_utilization": float(
            combined_peak / total_effective_capacity
        ),
        "per_core_utilization_json": json.dumps(per_core_util),
        "per_core_peak_qubits_json": json.dumps(per_core_peak),
        "rejected_nominal_oversize": int(getattr(env, "rejected_nominal_oversize", 0)),
        "completed_nominal_oversize": int(
            sum(1 for s in completed if s.get("nominal_oversize"))
        ),
        "total_retained_qubit_time": float(retained_area),
        "avg_retained_qubit_count": float(
            retained_area / makespan if makespan > 0 else 0.0
        ),
        "peak_retained_qubit_count": int(retained_peak),
        "early_release_event_count": int(early_release),
        "late_initialization_event_count": int(late_init),
        "intra_circuit_reuse_event_count": int(min(early_release, late_init)),
        "inter_circuit_reuse_event_count": int(_overlapping_job_count(env)),
        "avg_scheduler_decision_time_s": (
            float(np.mean(decision_times)) if decision_times else 0.0
        ),
        "p95_scheduler_decision_time_s": p95_decision,
        "max_scheduler_decision_time_s": (
            float(max(decision_times)) if decision_times else 0.0
        ),
        "retained_boundary_qubits_before_transfer": int(
            locality["boundary_qubits_transferred"]
        ),
        "retention_time_before_transfer": float(retained_area),
    }
    row.update(transfer)
    row.update(locality)
    row.update(
        _offered_workload_metrics(trace_path, total_effective_capacity, core_capacity)
    )
    return row


def write_json(path: str | Path, data: Dict[str, Any]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def write_csv(path: str | Path, rows: List[Dict[str, Any]]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
