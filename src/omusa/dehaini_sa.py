"""Bounded online adaptation of Dehaini et al. (arXiv:2512.06157).

Subcircuits are common OMUSA SubJobs; QPUs are Q-cores. Only ready ordering and
core choices are searched. OMUSA owns partitioning, timing, transfers and all
commits. This is not the paper's cutting/shot-allocation/global optimizer.
"""

from contextlib import nullcontext
from heapq import nsmallest
import math
import random
from time import perf_counter

import numpy as np

from omusa.osdqc import AssignmentPredictionCache, predict_assignment

NAME = "DEHAINI_SA_FAST"
CANDIDATE_WINDOW = 8
MAX_NEIGHBOR_EVALUATIONS = 64
NO_IMPROVEMENT_EARLY_STOP = 16
EARLY_BONUS = 0.05
INITIAL_TEMPERATURE = 0.5
COOLING_RATE = 0.9


class DehainiSAFastPolicy:
    def __init__(self, config=None, seed=None):
        def setting(key, default):
            return getattr(config, "dehaini_sa_" + key, default)

        self.candidate_window = int(setting("candidate_window", CANDIDATE_WINDOW))
        self.max_neighbor_evaluations = int(
            setting("max_neighbor_evaluations", MAX_NEIGHBOR_EVALUATIONS)
        )
        self.no_improvement_early_stop = int(
            setting("no_improvement_early_stop", NO_IMPROVEMENT_EARLY_STOP)
        )
        self.alpha = float(setting("early_bonus", EARLY_BONUS))
        self.temperature = float(setting("initial_temperature", INITIAL_TEMPERATURE))
        self.cooling = float(setting("cooling_rate", COOLING_RATE))
        if (
            self.candidate_window < 1
            or self.max_neighbor_evaluations < 0
            or self.no_improvement_early_stop < 1
            or not 0 <= self.alpha < 1
            or not 0 < self.temperature < math.inf
            or not 0 < self.cooling < 1
        ):
            raise ValueError("Invalid DEHAINI_SA_FAST budget/cooling/bonus")
        self.rng = random.Random(
            seed if seed is not None else getattr(config, "seed", 0)
        )
        self._cache = AssignmentPredictionCache()
        self._event = None
        self._plan = []
        self.decision_count = 0
        self.decision_seconds = 0.0
        self.search_count = 0
        self.search_seconds = 0.0
        self.neighbor_evaluations = 0
        self.last_neighbor_evaluations = 0

    def build_action(self, env):
        if env.whole_circuit_allocation:
            raise ValueError("DEHAINI_SA_FAST requires OMUSA SubJob decomposition")
        # Reuse the existing exact-prediction bridge; the normal step commits.
        env.osdqc_policy = self
        return np.zeros(
            (len(env.rq) + int(env.prepend_sa_remaining_time), 1 + env.num_qcores),
            dtype=np.float32,
        )

    @staticmethod
    def _ready(env, index):
        sj = env.rq[index]
        return (
            sj.arrival_time <= env.current_time
            and sj.qcore_id is None
            and sj.start_time is None
            and sj.finish_time is None
            and all(
                env.rq[d].finish_time is not None
                and env.rq[d].finish_time <= env.current_time
                for d in sj.dependencies
            )
        )

    @staticmethod
    def _rank(env, index):
        sj = env.rq[index]
        stats = env._job_stats.get(sj.job_instance_id, {})
        return (
            stats.get("deadline", sj.absolute_deadline),
            sj.arrival_time,
            sj.job_instance_id,
            sj.subjob_id,
            index,
        )

    @staticmethod
    def _projection(env, candidates):
        """Compile only the affected arrived parents' remaining DAGs once.

        Unplaced nodes get optimistic execution-only earliest finishes (future
        placements/transfers are unknown). Tentative ready nodes use exact OMUSA
        predictions. Every parent is counted once, including all sibling paths.
        No future-arrival queue or workload population is inspected.
        """
        parents = {env.rq[i].job_instance_id for i in candidates}
        nodes = {
            i: sj
            for i, sj in enumerate(env.rq)
            if sj.job_instance_id in parents and sj.arrival_time <= env.current_time
        }
        degree = {
            i: sum(d in nodes for d in sj.dependencies) for i, sj in nodes.items()
        }
        queue = [i for i in nodes if degree[i] == 0]
        ordered = []
        for i in queue:
            sj = nodes[i]
            ordered.append((i, sj))
            for child in sj.children:
                if child in degree:
                    degree[child] -= 1
                    if degree[child] == 0:
                        queue.append(child)
        if len(ordered) != len(nodes):
            raise ValueError("DEHAINI_SA_FAST requires an acyclic SubJob DAG")
        deadlines = {}
        for _, sj in ordered:
            stats = env._job_stats.get(sj.job_instance_id, {})
            arrival = stats.get("arrival_time", sj.arrival_time)
            deadline = stats.get("deadline", sj.absolute_deadline)
            deadlines[sj.job_instance_id] = (
                deadline,
                arrival + 0.8 * (deadline - arrival),
                stats.get("finish_time") or arrival,
            )
        return ordered, deadlines

    def _score(self, env, placements, projection):
        ordered, deadlines = projection
        finishes = {p.rq_index: p.finish for p in placements}
        completion = {jid: values[2] for jid, values in deadlines.items()}
        for index, sj in ordered:
            if index not in finishes:
                finishes[index] = (
                    sj.finish_time
                    if sj.finish_time is not None
                    else max(
                        env.current_time,
                        sj.arrival_time,
                        max(
                            (finishes[d] for d in sj.dependencies if d in finishes),
                            default=env.current_time,
                        ),
                    )
                    + sj.estimated_exec_time
                )
            completion[sj.job_instance_id] = max(
                completion[sj.job_instance_id], finishes[index]
            )
        return sum(
            int(completion[jid] <= deadline)
            + self.alpha * int(completion[jid] <= early)
            for jid, (deadline, early, _) in deadlines.items()
        )

    @staticmethod
    def _reserve(env, reservations, prediction):
        """Small private reservation overlay; never edit SubJobs or histories."""
        sj = env.rq[prediction.rq_index]
        start = prediction.finish - sj.estimated_exec_time
        releases = [
            (
                env.rq[d].qcore_id,
                env._retention_key(env.rq[d]),
                env._transferred_qubits_for_child(env.rq[d], prediction.rq_index),
            )
            for d in sj.dependencies
            if env.rq[d].qcore_id is not None
        ]
        releases += [
            (core, key, qubits)
            for key, core, qubits in env._orphan_retentions.get(
                env._retention_key(sj), []
            )
        ]
        for core, key, qubits in releases:
            for pos in range(len(reservations[core]) - 1, -1, -1):
                r = reservations[core][pos]
                if (
                    r["kind"] == "retention"
                    and r["key"] == key
                    and math.isinf(r["end"])
                ):
                    if not r["qubits"] & qubits:
                        break
                    end = max(r["start"], start)
                    reservations[core][pos] = dict(r, end=end)
                    remaining = r["qubits"] - qubits
                    if remaining:
                        reservations[core].append(dict(r, start=end, qubits=remaining))
                    break
        core = prediction.core
        reservations[core].extend(env._execution_reservations(sj, start))
        retained = env._retained_qubits_for_successors(sj) if sj.children else set()
        if retained:
            reservations[core].append(
                dict(
                    start=prediction.finish,
                    end=math.inf,
                    qubits=retained,
                    kind="retention",
                    key=env._retention_key(sj),
                )
            )

    def _decode(self, env, reservations, window_start, order, cores, options=None):
        temporary = [list(rs) for rs in reservations]
        placements = []
        with env.mesh.tentative_schedule() if env.mesh is not None else nullcontext():
            for index in order:
                if options is not None:
                    choices = [
                        p
                        for option in options[index]
                        if (
                            p := predict_assignment(
                                env,
                                index,
                                option.core,
                                temporary,
                                window_start,
                                env.current_time,
                            )
                        )
                        is not None
                    ]
                    prediction = min(
                        choices, key=lambda p: (p.finish, p.core), default=None
                    )
                    if prediction is not None:
                        cores[index] = prediction.core
                else:
                    prediction = predict_assignment(
                        env,
                        index,
                        cores[index],
                        temporary,
                        window_start,
                        env.current_time,
                    )
                if prediction is None:
                    continue  # defer; subsequent ready candidates can still fit
                if env.mesh is not None:
                    # Same state as the read-only feasibility check. Keep these
                    # transfers until the outer transaction rolls back, so the
                    # next tentative placement observes actual link contention.
                    predict_assignment(
                        env,
                        index,
                        cores[index],
                        temporary,
                        window_start,
                        env.current_time,
                        reserve_transfers=True,
                    )
                self._reserve(env, temporary, prediction)
                placements.append(prediction)
        return placements

    def _search(self, env, reservations, window_start, candidates, options):
        order = list(candidates)  # EDF seed, earliest-feasible core per candidate
        cores = {
            i: min(options[i], key=lambda p: (p.finish, p.core)).core for i in order
        }
        projection = self._projection(env, candidates)
        current = self._decode(env, reservations, window_start, order, cores, options)
        score = self._score(env, current, projection)
        best, best_score = current, score
        movable = [i for i in order if len(options[i]) > 1]
        temperature, stale = self.temperature, 0
        for _ in range(self.max_neighbor_evaluations):
            if len(order) < 2 and not movable:
                break
            neighbor_order, neighbor_cores = order[:], cores.copy()
            if len(order) > 1 and (not movable or self.rng.random() < 0.5):
                a, b = self.rng.sample(range(len(order)), 2)
                neighbor_order[a], neighbor_order[b] = (
                    neighbor_order[b],
                    neighbor_order[a],
                )
            else:
                index = self.rng.choice(movable)
                neighbor_cores[index] = self.rng.choice(
                    [p.core for p in options[index] if p.core != cores[index]]
                )
            neighbor = self._decode(
                env, reservations, window_start, neighbor_order, neighbor_cores
            )
            value = self._score(env, neighbor, projection)
            self.last_neighbor_evaluations += 1
            stale += 1
            if value > best_score:
                best, best_score, stale = neighbor, value, 0
            delta = value - score
            if delta >= 0 or self.rng.random() < math.exp(
                delta / max(temperature, 1e-12)
            ):
                order, cores, score = neighbor_order, neighbor_cores, value
            temperature *= self.cooling
            if stale >= self.no_improvement_early_stop:
                break
        return list(best)

    def select(self, env, reservations, window_start):
        started = perf_counter()
        try:
            event = (id(env), window_start, env.current_time)
            if event != self._event:
                self._event, self._plan = event, []
                self.last_neighbor_evaluations = 0
                candidates = nsmallest(
                    self.candidate_window,
                    (i for i in env.imminents if self._ready(env, i)),
                    key=lambda i: self._rank(env, i),
                )
                options = {
                    i: [
                        p
                        for core in range(env.num_qcores)
                        if (
                            p := self._cache.predict(
                                env,
                                i,
                                core,
                                reservations,
                                window_start,
                                env.current_time,
                            )
                        )
                        is not None
                    ]
                    for i in candidates
                }
                candidates = [i for i in candidates if options[i]]
                if candidates:
                    self._plan = self._search(
                        env, reservations, window_start, candidates, options
                    )
                    self.search_count += 1
                    self.search_seconds += perf_counter() - started
                self.neighbor_evaluations += self.last_neighbor_evaluations
            while self._plan:
                planned = self._plan.pop(0)
                if planned.rq_index in env.imminents and self._ready(
                    env, planned.rq_index
                ):
                    prediction = self._cache.predict(
                        env,
                        planned.rq_index,
                        planned.core,
                        reservations,
                        window_start,
                        env.current_time,
                    )
                    if prediction is not None:
                        return prediction
            # Drain beyond the small horizon with EDF; do not spend another SA
            # budget in this event or let blocked head entries starve later work.
            for index in sorted(env.imminents, key=lambda i: self._rank(env, i)):
                if not self._ready(env, index):
                    continue
                choices = [
                    p
                    for core in range(env.num_qcores)
                    if (
                        p := self._cache.predict(
                            env,
                            index,
                            core,
                            reservations,
                            window_start,
                            env.current_time,
                        )
                    )
                    is not None
                ]
                if choices:
                    return min(choices, key=lambda p: (p.finish, p.core))
            return None
        finally:
            self.decision_count += 1
            self.decision_seconds += perf_counter() - started
