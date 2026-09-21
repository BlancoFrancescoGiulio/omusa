"""Guided exploration helpers for OMUSA training."""

import math

import numpy as np


def _nearby_cores(env, home_core):
    """Return cores ordered from one core outwards."""
    if env.mesh is None:
        return [
            (home_core + offset) % env.num_qcores for offset in range(env.num_qcores)
        ]

    ordered = []
    frontier = [home_core]
    seen = {home_core}
    while frontier:
        core = frontier.pop(0)
        ordered.append(core)
        for neighbor in sorted(env.mesh.neighbors(core)):
            if neighbor not in seen:
                seen.add(neighbor)
                frontier.append(neighbor)
    return ordered


def _candidate_group(env, ordered, required_qubits):
    selected = []
    total_capacity = 0
    for core in ordered:
        capacity = env.effective_capacities[core]
        if capacity <= 0:
            continue
        selected.append(core)
        total_capacity += capacity
        if total_capacity >= required_qubits:
            break
    return selected


def _job_layout(env, job_instance_id, root_core, nearby_orders):
    """Choose the minimum nearby group rooted at a contextual start core."""
    job = env._active_jobs.get(job_instance_id)
    required_qubits = getattr(job, "num_logical_qubits", 0)
    selected = _candidate_group(env, nearby_orders[root_core], required_qubits)
    if not selected:
        selected = [root_core]

    owners = {}
    next_qubit = 0
    for core in selected:
        capacity = env.effective_capacities[core]
        for qubit in range(next_qubit, next_qubit + capacity):
            owners[qubit] = core
        next_qubit += capacity

    return selected, owners


def _priority_order(env, policy):
    """Return rq indices from most to least urgent for the guide."""
    if policy in (
        "edf",
        "job_edf_locality",
        "edf_round_robin",
        "cost_aware_earliest_finish",
    ):
        return sorted(
            range(len(env.rq)),
            key=lambda idx: (
                env.rq[idx].absolute_deadline,
                env.rq[idx].arrival_time,
                env.rq[idx].job_instance_id,
                env.rq[idx].subjob_id,
            ),
        )

    if env.num_qcores == 1:
        return sorted(
            range(len(env.rq)),
            key=lambda idx: (
                env.rq[idx].absolute_deadline,
                env.rq[idx].estimated_exec_time,
                env.rq[idx].topological_rank,
                env.rq[idx].job_instance_id,
                env.rq[idx].subjob_id,
            ),
        )

    return sorted(
        range(len(env.rq)),
        key=lambda idx: (
            env.rq[idx].job_instance_id,
            env.rq[idx].topological_rank,
            env.rq[idx].subjob_id,
        ),
    )


def _transfer_delay(env, source_core, target_core, width):
    """Return the configured deterministic transfer delay for one edge."""
    if source_core is None or source_core == target_core:
        return 0.0
    width = max(int(width), 1)
    if env.mesh is None:
        return float(env.teledata_cost) * width
    hops = env.mesh.hop_count(source_core, target_core)
    bandwidth = max(int(env.mesh.comm_qubits_per_link), 1)
    return float(hops * math.ceil(width / bandwidth) * env.teledata_cost)


def _cost_aware_earliest_finish_action(env):
    """Build a cheap cost-aware list-scheduling bootstrap action.

    This is intentionally a one-pass, myopic estimate rather than an optimal
    scheduler.  It sees the same configured core availability, DAG affinity,
    deadlines and teledata cost as the actor.  At low communication cost it
    exposes load-spreading trajectories; at high cost a dependency's current
    core naturally becomes preferable.  The policy neither rolls out the
    environment nor searches future schedules, leaving RL room to improve.
    """
    action = np.full((len(env.rq), 1 + env.num_qcores), -0.8, dtype=np.float32)
    if not env.rq:
        return action

    virtual_busy = [
        max(float(env.current_time), float(value)) for value in env.qcore_busy_until
    ]
    planned_core = {}
    planned_finish = {}
    score_step = 1.6 / max(env.num_qcores - 1, 1)

    # Plan and emit actions in the same causal ready-queue order.
    planning_order = list(range(len(env.rq)))

    for rq_idx in planning_order:
        sj = env.rq[rq_idx]
        if sj.qcore_id is not None and sj.finish_time is not None:
            core = int(sj.qcore_id)
            planned_core[rq_idx] = core
            planned_finish[rq_idx] = float(sj.finish_time)
            action[rq_idx, 1 + core] = 0.8
            continue
        dependency_finish = float(env.current_time)
        dependency_locations = []
        for dep_idx in sj.dependencies:
            if dep_idx >= len(env.rq):
                continue
            dep = env.rq[dep_idx]
            finish = (
                float(dep.finish_time)
                if dep.finish_time is not None
                else planned_finish.get(dep_idx, float(env.current_time))
            )
            source = (
                dep.qcore_id if dep.qcore_id is not None else planned_core.get(dep_idx)
            )
            width = dep.shared_qubits_out.get(rq_idx, 1)
            dependency_finish = max(dependency_finish, finish)
            dependency_locations.append((source, finish, width))

        orphan_locations = []
        child_key = (sj.job_instance_id, sj.subjob_id)
        for _, source, transferred in getattr(env, "_orphan_retentions", {}).get(
            child_key, []
        ):
            orphan_locations.append((source, env.current_time, len(transferred)))

        finishes = []
        for core in range(env.num_qcores):
            start = max(
                float(env.current_time),
                float(sj.arrival_time),
                virtual_busy[core],
                dependency_finish,
            )
            for source, finish, width in dependency_locations:
                start = max(
                    start,
                    finish + _transfer_delay(env, source, core, width),
                )
            for source, finish, width in orphan_locations:
                start = max(
                    start,
                    finish + _transfer_delay(env, source, core, width),
                )
            finishes.append(start + float(sj.estimated_exec_time))

        ranked_cores = sorted(
            range(env.num_qcores), key=lambda core: (finishes[core], core)
        )
        for rank, core in enumerate(ranked_cores):
            action[rq_idx, 1 + core] = max(-0.8, 0.8 - rank * score_step)

        target = ranked_cores[0]
        planned_core[rq_idx] = target
        planned_finish[rq_idx] = finishes[target]
        virtual_busy[target] = finishes[target]

    # Smaller actor priority is scheduled first. Keep it identical to the
    # order used by the virtual schedule so the estimated loads and emitted
    # action are internally consistent. The score dictionaries remain useful
    # diagnostics for follow-up guide variants, but do not silently reorder the
    # schedule after placement has already been planned.
    priority_order = planning_order
    if len(priority_order) == 1:
        action[priority_order[0], 0] = -0.8
    else:
        priority_step = 1.6 / (len(priority_order) - 1)
        for rank, rq_idx in enumerate(priority_order):
            action[rq_idx, 0] = -0.8 + rank * priority_step
    return action


def build_omusa_guided_action(env, config=None):
    """Build a stable locality-first warm-start action.

    Circuits use a deterministic rotating home core, stay local afterwards,
    and span nearby cores only when they do not fit. This is deliberately a
    cheap, imperfect bootstrap heuristic: it does not inspect projected load
    or search future schedules. The actor receives this recommendation as one
    state feature but is free to override it once RL takes control.

    The guide intentionally avoids simulating the full backlog. Such plans are
    expensive and become stale before non-ready descendants can execute.
    """
    policy = getattr(config, "guided_exploration_policy", "locality")
    if policy == "cost_aware_earliest_finish":
        return _cost_aware_earliest_finish_action(env)
    job_locality = policy in ("job_locality", "job_edf_locality")

    action = np.full(
        (len(env.rq), 1 + env.num_qcores),
        -0.8,
        dtype=np.float32,
    )
    if not env.rq:
        return action

    priority_order = _priority_order(env, policy)
    priority_rank = {rq_idx: rank for rank, rq_idx in enumerate(priority_order)}
    if len(priority_order) == 1:
        action[priority_order[0], 0] = -0.8
    else:
        denominator = len(priority_order) - 1
        for rank, rq_idx in enumerate(priority_order):
            action[rq_idx, 0] = -0.8 + 1.6 * rank / denominator

    nearby_orders = {core: _nearby_cores(env, core) for core in range(env.num_qcores)}
    layouts = {}
    score_step = 1.6 / max(env.num_qcores - 1, 1)

    job_order = []
    seen_jobs = set()
    for rq_idx in priority_order:
        job_instance_id = env.rq[rq_idx].job_instance_id
        if job_instance_id not in seen_jobs:
            seen_jobs.add(job_instance_id)
            job_order.append(job_instance_id)
    for job_instance_id in job_order:
        root_core = job_instance_id % env.num_qcores
        layouts[job_instance_id] = _job_layout(
            env,
            job_instance_id,
            root_core,
            nearby_orders,
        )

    for rq_idx, subjob in enumerate(env.rq):
        job_instance_id = subjob.job_instance_id
        cores, owners = layouts[job_instance_id]

        if policy == "edf_round_robin":
            # Intentionally weak latency bootstrap: expose the critic to
            # multi-core trajectories without estimating completion times or
            # preserving locality.  Dependent SubJobs may be moved needlessly,
            # so RL has ample room to improve rather than copy this policy.
            target = priority_rank[rq_idx] % env.num_qcores
        elif job_locality:
            # Multi-core warm start: keep all SubJobs of one circuit on the
            # same home core first.  The environment can still spill to nearby
            # cores when the home core is not capacity-feasible.
            target = cores[0]
        else:
            target = max(
                cores,
                key=lambda core: (
                    sum(owners.get(qubit) == core for qubit in subjob.qubits_used),
                    -cores.index(core),
                ),
            )
        for rank, core in enumerate(nearby_orders[target]):
            action[rq_idx, 1 + core] = max(
                -0.8,
                0.8 - rank * score_step,
            )

    return action
