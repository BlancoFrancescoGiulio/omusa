"""OS-DQC scheduling-policy adaptations to OMUSA's common execution model.

Original OS-DQC admits complete circuits and maps logical qubits to distributed
memories/QCs. Here candidates are OMUSA ready SubJobs and placements are Q-cores.
OMUSA's DAGs, temporal capacity and mesh communication replace the original
quantum-network/EP model. This is not an end-to-end reproduction. Assignments
are fixed; Teleport-and-Carry and Fragmentation-Aware Admission are excluded.
"""

from dataclasses import dataclass
from contextlib import nullcontext

import numpy as np

from omusa.capacity_bridge import CapacityTimeline

POLICIES = ("OSDQC_SHORTEST", "OSDQC_MMFT")


@dataclass(frozen=True)
class Prediction:
    rq_index: int
    core: int
    finish: float
    tail: float
    delta_tail: float


class AssignmentPredictionCache:
    """Exact per-window cache shared by KAUR and OS-DQC policy bridges.

    A committed SubJob only changes reservations on a few cores. Predictions
    for every other core remain valid. Remote predictions additionally depend
    on the mesh state version. The environment exposes conservative capacity
    revisions, so stale values are never reused.
    """

    _NONE = object()

    def __init__(self):
        self._context = None
        self._values = {}
        self._timelines = {}
        self._infeasible = set()

    def _ensure_context(self, env, window_start):
        context = (id(env), float(window_start), float(env.current_time))
        if context != self._context:
            self._context = context
            self._values.clear()
            self._timelines.clear()
            self._infeasible.clear()

    def _infeasible_key(self, env, index, core):
        relaxations = getattr(env, "_capacity_relaxation_revisions", None)
        return (index, core, relaxations[core]) if relaxations is not None else None

    def known_infeasible(self, env, index, core, window_start):
        """Whether monotonic changes cannot rescue this placement."""
        self._ensure_context(env, window_start)
        key = self._infeasible_key(env, index, core)
        return key is not None and key in self._infeasible

    def mark_infeasible(self, env, index, core, window_start):
        self._ensure_context(env, window_start)
        key = self._infeasible_key(env, index, core)
        if key is not None:
            self._infeasible.add(key)

    def timeline(self, env, core, reservations, window_start):
        """Return the exact indexed timeline for one core revision."""
        revisions = getattr(env, "_capacity_revisions", None)
        if revisions is None:
            return None
        self._ensure_context(env, window_start)

        revision = revisions[core]
        entry = self._timelines.get(core)
        if entry is None or entry[0] != revision:
            timeline = CapacityTimeline(reservations[core])
            self._timelines[core] = (revision, timeline)
            return timeline
        return entry[1]

    def predict(self, env, index, core, reservations, window_start, tail):
        revisions = getattr(env, "_capacity_revisions", None)
        if revisions is None:
            # Outside the normal step loop callers may mutate reservation lists
            # without revision bookkeeping; retain safe public-test behaviour.
            return predict_assignment(
                env, index, core, reservations, window_start, tail
            )

        self._ensure_context(env, window_start)

        if self.known_infeasible(env, index, core, window_start):
            return None

        sj = env.rq[index]
        remote = any(
            env.rq[d].qcore_id is not None and env.rq[d].qcore_id != core
            for d in sj.dependencies
        )
        if not sj.dependencies and getattr(
            env, "deferred_orphan_teledata_enabled", False
        ):
            remote = remote or any(
                src != core
                for _, src, _ in env._orphan_retentions.get(
                    (sj.job_instance_id, sj.subjob_id), []
                )
            )
        mesh_version = (
            getattr(env.mesh, "_state_version", 0)
            if remote and env.mesh is not None
            else None
        )
        key = (index, core)
        token = (revisions[core], mesh_version)
        cached_entry = self._values.get(key)
        if cached_entry is not None and cached_entry[0] == token:
            cached = cached_entry[1]
            if cached is self._NONE:
                return None
            candidate_tail = max(tail, cached)
            return Prediction(
                index, core, cached, candidate_tail, candidate_tail - tail
            )

        timeline = self.timeline(env, core, reservations, window_start)
        prediction = predict_assignment(
            env,
            index,
            core,
            reservations,
            window_start,
            tail,
            capacity_timeline=timeline,
        )
        self._values[key] = (
            token,
            self._NONE if prediction is None else prediction.finish,
        )
        if prediction is None:
            self.mark_infeasible(env, index, core, window_start)
        return prediction


def system_tail(env):
    """Absolute tail of committed executions; idle tail is event time.

    Retention with no admitted successor has no predicted completion and is
    not additional executable work. Committed transfers precede the execution
    they serve, so their ends are already bounded by its finish.
    """
    return max(
        [float(env.current_time)]
        + [
            float(sj.finish_time)
            for sj in env.rq
            if sj.qcore_id is not None and sj.finish_time is not None
        ]
    )


def predict_assignment(
    env,
    index,
    core,
    reservations,
    window_start,
    tail,
    capacity_timeline=None,
    reserve_transfers=False,
):
    """Mirror the normal step's transfer and capacity checks without writes.

    Mesh scheduling runs inside ``MeshTopology.tentative_schedule``. It calls
    the normal transfer implementation and rolls back only its mutable state,
    preserving the predicted finish without copying transfer history.

    ``reserve_transfers`` is for multi-placement lookahead inside an outer mesh
    transaction only: it keeps tentative link/RNG changes, including on failure.
    Ordinary callers retain the read-only default.
    """
    sj = env.rq[index]
    earliest = max(
        window_start,
        sj.arrival_time,
        max(
            (
                env.rq[d].finish_time
                for d in sj.dependencies
                if env.rq[d].finish_time is not None
            ),
            default=window_start,
        ),
    )

    candidate_qubits = env._tagged_qubits(sj)
    candidate_profile = env._relative_execution_profile(sj)

    def capacity_start(time):
        if capacity_timeline is not None:
            return capacity_timeline.earliest_start(
                earliest_start=time,
                duration=sj.estimated_exec_time,
                candidate_qubits=candidate_qubits,
                candidate_profile=candidate_profile,
                capacity=env.effective_capacities[core],
                latest_start=env.current_time,
            )
        return env._earliest_capacity_start(
            earliest_start=time,
            duration=sj.estimated_exec_time,
            candidate_qubits=candidate_qubits,
            candidate_profile=candidate_profile,
            reservations=reservations[core],
            capacity=env.effective_capacities[core],
            latest_start=env.current_time,
        )

    remote_dependencies = []
    for dep_index in sj.dependencies:
        dep = env.rq[dep_index]
        if dep.qcore_id is None or dep.qcore_id == core:
            continue
        remote_dependencies.append((dep_index, dep))

    orphan_transfers = []
    if not sj.dependencies and getattr(env, "deferred_orphan_teledata_enabled", False):
        orphan_transfers = [
            (src, max(len(qubits), 1))
            for _, src, qubits in env._orphan_retentions.get(
                (sj.job_instance_id, sj.subjob_id), []
            )
            if src != core
        ]

    # Roots and affinity-preserving placements need no mesh transaction, and
    # their single capacity query is already the exact final answer.
    if not remote_dependencies and not orphan_transfers:
        initial_start = capacity_start(earliest)
        if initial_start is None:
            return None
        finish = float(initial_start + sj.estimated_exec_time)
        candidate_tail = max(tail, finish)
        return Prediction(index, core, finish, candidate_tail, candidate_tail - tail)

    mesh = env.mesh

    def apply_transfers():
        nonlocal earliest
        for _, dep in remote_dependencies:
            width = dep.shared_qubits_out.get(index, 1)
            if mesh is None:
                transfer_finish = dep.finish_time + env.teledata_cost * width
            else:
                transfer_finish, _ = mesh.schedule_transfer(
                    mesh.compute_route(dep.qcore_id, core),
                    width,
                    earliest_start=dep.finish_time,
                    src_core=dep.qcore_id,
                    dst_core=core,
                    job_instance_id=sj.job_instance_id,
                    subjob_id=sj.subjob_id,
                    record=False,
                )
            earliest = max(earliest, transfer_finish)
        # The ordinary execution path starts all orphan transfers from the
        # same dependency-ready time; mesh contention orders shared links.
        orphan_start = earliest
        for src, width in orphan_transfers:
            if mesh is None:
                transfer_finish = orphan_start + env.teledata_cost * width
            else:
                transfer_finish, _ = mesh.schedule_transfer(
                    mesh.compute_route(src, core),
                    width,
                    earliest_start=orphan_start,
                    src_core=src,
                    dst_core=core,
                    job_instance_id=sj.job_instance_id,
                    subjob_id=sj.subjob_id,
                    record=False,
                )
            earliest = max(earliest, transfer_finish)

    if mesh is None:
        apply_transfers()
    else:
        with nullcontext() if reserve_transfers else mesh.tentative_schedule():
            apply_transfers()

    # A preliminary capacity check is unnecessary here: transfers can only
    # increase ``earliest``, so this final query implies the same feasibility
    # result and avoids doing the expensive interval sweep twice.
    start = capacity_start(earliest)
    if start is None:
        return None
    finish = float(start + sj.estimated_exec_time)
    candidate_tail = max(tail, finish)
    return Prediction(index, core, finish, candidate_tail, candidate_tail - tail)


class OSDQCSchedulingPolicy:
    def __init__(self, name):
        if name not in POLICIES:
            raise ValueError(f"Unknown OS-DQC policy: {name}")
        self.name = name
        self._prediction_cache = AssignmentPredictionCache()

    def build_action(self, env):
        """Install an opt-in decision hook; existing step owns every commit."""
        if env.whole_circuit_allocation:
            raise ValueError("OS-DQC requires OMUSA SubJob decomposition")
        env.osdqc_policy = self
        rows = len(env.rq) + int(env.prepend_sa_remaining_time)
        return np.zeros((rows, 1 + env.num_qcores), dtype=np.float32)

    def select(self, env, reservations, window_start):
        # Called anew after every commit: never cache Tn or candidate scores.
        tail = system_tail(env)
        candidates = []
        for index in env.imminents:
            sj = env.rq[index]
            if (
                sj.arrival_time > env.current_time
                or sj.qcore_id is not None
                or sj.start_time is not None
                or sj.finish_time is not None
            ):
                continue
            if any(env.rq[d].finish_time is None for d in sj.dependencies):
                continue
            earliest = max(
                window_start,
                sj.arrival_time,
                max(
                    (
                        env.rq[d].finish_time
                        for d in sj.dependencies
                        if env.rq[d].finish_time is not None
                    ),
                    default=window_start,
                ),
            )
            lower_finish = float(earliest + sj.estimated_exec_time)
            # Index only reproduces the old stable-min behaviour if malformed
            # input ever contains duplicate job/subjob identities.
            tie = (sj.arrival_time, sj.job_instance_id, sj.subjob_id, index)
            candidates.append((index, sj, lower_finish, tie))

        # SHORTEST gets a tight incumbent early. MMFT uses tie order so its
        # zero-delta early exit remains exactly equivalent to min(choices).
        if self.name == "OSDQC_SHORTEST":
            candidates.sort(key=lambda item: (item[2], *item[3]))
        else:
            candidates.sort(key=lambda item: item[3])

        best_rank = None
        best_prediction = None
        for index, sj, lower_finish, _ in candidates:
            lower_score = (
                lower_finish
                if self.name == "OSDQC_SHORTEST"
                else max(tail, lower_finish) - tail
            )
            if best_rank is not None and lower_score > best_rank[0]:
                continue
            for core in range(env.num_qcores):
                prediction = self._prediction_cache.predict(
                    env, index, core, reservations, window_start, tail
                )
                if prediction is None:
                    continue
                score = (
                    prediction.finish
                    if self.name == "OSDQC_SHORTEST"
                    else prediction.delta_tail
                )
                # Core ID resolves placement ties, without a second objective.
                key = (score, sj.arrival_time, sj.job_instance_id, sj.subjob_id, core)
                rank = (*key, index)
                if best_rank is None or rank < best_rank:
                    best_rank, best_prediction = rank, prediction
                # Delta-tail cannot be negative. Candidates and cores follow
                # the remaining key fields' order, so the first zero is the
                # same globally optimal decision as min(choices).
                if self.name == "OSDQC_MMFT" and score == 0:
                    return prediction
        return best_prediction
