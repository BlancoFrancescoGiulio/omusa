"""Opt-in static ownership constraints inside the existing OMUSA step loop."""

from __future__ import annotations

import math


def is_static(sj):
    return getattr(sj, "static_partition_id", None) is not None


def choose_partition_cores(
    env,
    sj,
    action,
    reservations=None,
    earliest=None,
    prediction_cache=None,
    window_start=None,
    rq_index=None,
):
    """Tentatively assign abstract partitions using scheduler preferences.

    Try the current partition's capacity/resource-feasible cores in preference
    order. Fill remaining abstract slots largest-first on distinct compatible
    cores. This is first-fit, not a minimum-latency assignment optimization.
    A mapping becomes immutable only after its first successful commit.
    """
    homes = getattr(env, "_static_partition_cores", {}).get(sj.job_instance_id)
    if homes is not None:
        return homes
    specs = env._job_subjob_specs[sj.job_instance_id]
    sizes = specs[0]["static_partitioning"]["target_partition_sizes"]
    scores = {}
    for part in range(len(sizes)):
        rows = [
            i
            for i, candidate in enumerate(env.rq)
            if candidate.job_instance_id == sj.job_instance_id
            and candidate.static_partition_id == part
        ]
        scores[part] = (
            action[rows, 1 : 1 + env.num_qcores].mean(axis=0)
            if rows
            else [0] * env.num_qcores
        )
    current = sj.static_partition_id
    candidates = sorted(
        range(env.num_qcores), key=lambda c: (-float(scores[current][c]), c)
    )
    for first_core in candidates:
        if env.effective_capacities[first_core] < sizes[current]:
            continue
        homes, used = {current: first_core}, {first_core}
        for part in sorted(
            (p for p in range(len(sizes)) if p != current), key=lambda p: (-sizes[p], p)
        ):
            compatible = [
                core
                for core in range(env.num_qcores)
                if core not in used and env.effective_capacities[core] >= sizes[part]
            ]
            if not compatible:
                break
            core = min(compatible, key=lambda c: (-float(scores[part][c]), c))
            homes[part] = core
            used.add(core)
        if len(homes) != len(sizes):
            continue
        if reservations is not None:
            if prediction_cache is not None and prediction_cache.known_infeasible(
                env, rq_index, first_core, window_start
            ):
                continue
            ready = static_transfer_finish(env, sj, homes, earliest, tentative=True)
            timeline = (
                prediction_cache.timeline(env, first_core, reservations, window_start)
                if prediction_cache is not None
                else None
            )
            if (
                static_capacity_start(
                    env, sj, first_core, reservations, ready, capacity_timeline=timeline
                )
                is None
            ):
                if prediction_cache is not None:
                    prediction_cache.mark_infeasible(
                        env, rq_index, first_core, window_start
                    )
                continue
        return homes
    return None


def commit_partition_cores(env, sj, homes):
    if not hasattr(env, "_static_partition_cores"):
        env._static_partition_cores = {}
    existing = env._static_partition_cores.setdefault(sj.job_instance_id, dict(homes))
    if existing != homes:
        raise RuntimeError(
            "Static partition placement changed during circuit execution"
        )


def static_capacity_start(
    env, sj, core, reservations, earliest, capacity_timeline=None
):
    # Zero-duration synchronization markers can establish retention. Check their
    # instantaneous capacity with a positive probe, without charging gate time.
    duration = sj.estimated_exec_time
    profile = env._relative_execution_profile(sj)
    retained = env._retained_qubits_for_successors(sj)
    if retained:
        # The consuming chunk is not committed yet, so retention has the same
        # unknown end as the simulator's reservation. Check already committed
        # future work too, especially when a zero-time marker creates a hold.
        profile = [*profile, {"start": duration, "end": math.inf, "qubits": retained}]
        duration = math.inf
    elif duration == 0 and sj.qubits_used:
        duration = 1e-9
        profile = [{"start": 0, "end": duration, "qubits": env._tagged_qubits(sj)}]
    kwargs = {
        "earliest_start": earliest,
        "duration": duration,
        "candidate_qubits": env._tagged_qubits(sj),
        "candidate_profile": profile,
        "capacity": env.effective_capacities[core],
        "latest_start": env.current_time,
    }
    if capacity_timeline is not None:
        return capacity_timeline.earliest_start(**kwargs)
    return env._earliest_capacity_start(reservations=reservations[core], **kwargs)


def static_transfer_finish(env, sj, homes, earliest, *, tentative=False):
    """One common-model communication unit per remote two-qubit interaction.

    No logical operand is transferred or released by this operation. Data edges
    connect chunks in the same partition; other cross-partition edges merely
    synchronize operations and carry zero traffic. A remote gate's metadata
    survives removal of completed predecessors from the ready queue.
    """
    source = getattr(sj, "remote_source_partition", None)
    if source is None:
        return earliest
    src, dst = homes[source], homes[sj.static_partition_id]
    if env.mesh is None:
        return earliest + env.teledata_cost
    mesh = env.mesh

    def schedule(record):
        finish, _ = mesh.schedule_transfer(
            mesh.compute_route(src, dst),
            1,
            earliest_start=earliest,
            src_core=src,
            dst_core=dst,
            job_instance_id=sj.job_instance_id,
            subjob_id=sj.subjob_id,
            record=record,
        )
        return finish

    if not tentative:
        return schedule(record=not env.training_mode)
    with mesh.tentative_schedule():
        return schedule(record=False)


def static_communication_delay(env, sj, homes):
    if sj.remote_source_partition is None:
        return 0.0
    src, dst = homes[sj.remote_source_partition], homes[sj.static_partition_id]
    hops = env.mesh.hop_count(src, dst) if env.mesh is not None else 1
    width = env.mesh.comm_qubits_per_link if env.mesh is not None else 1
    return hops * math.ceil(1 / width) * env.teledata_cost


def static_communication_stats(env, sj, stats):
    if sj.remote_source_partition is None:
        return
    homes = env._static_partition_cores[sj.job_instance_id]
    stats["cross_core_count"] += 1
    stats["cross_core_qubits"] += 1
    stats["intercore_comm_time"] += static_communication_delay(env, sj, homes)


def require_matching_actor_partitioner(config):
    """Alternative-partitioner evaluation/resume needs an explicitly matched model."""
    partitioner = str(getattr(config, "partitioner", "OMUSA")).upper()
    if partitioner in {"KAUR_SKEWED", "KAUR_SKEWED_PARTITIONER"}:
        if str(getattr(config, "actor_partitioner", "")).upper() not in {
            "KAUR_SKEWED",
            "KAUR_SKEWED_PARTITIONER",
        }:
            raise ValueError(
                "Retrain OMUSA for KAUR_SKEWED and set actor_partitioner=KAUR_SKEWED "
                "when evaluating or resuming that checkpoint"
            )
