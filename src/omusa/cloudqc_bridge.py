"""CloudQC scheduling bridge for OMUSA Quantum simulation.

This module adapts key ideas from CloudQC into the OMUSA environment:
- FIFO-ready ordering (CloudQC schedule_fifo style)
- network-aware placement score based on execution time and communication cost
- contention grouping metric inspired by CloudQC flow scheduler overlap logic

The bridge produces an action tensor compatible with Environment.step:
    action[i, 0]          -> priority (lower is more urgent)
    action[i, 1:1+Ncores] -> per-core placement scores (higher is better)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set

import numpy as np


def _group_tasks_by_overlap(task_sets: Sequence[Set[int]]) -> List[List[int]]:
    """Group tasks by overlapping resource sets."""
    if not task_sets:
        return []

    n = len(task_sets)
    adjacency = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if task_sets[i].intersection(task_sets[j]):
                adjacency[i].add(j)
                adjacency[j].add(i)

    visited = [False] * n
    groups: List[List[int]] = []
    for node in range(n):
        if visited[node]:
            continue
        stack = [node]
        visited[node] = True
        group = []
        while stack:
            cur = stack.pop()
            group.append(cur)
            for nxt in adjacency[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        groups.append(group)

    return groups


@dataclass
class CandidatePlacement:
    qcore_id: int
    predicted_finish_time: float
    communication_cost: float
    score: float = 0.0
    time_component: float = 0.0
    comm_component: float = 0.0


class CloudQCSchedulingBridge:
    """CloudQC-style policy adapter for OMUSA Environment."""

    def __init__(self, config):
        self.priority_mode = str(
            getattr(config, "cloudqc_priority_mode", "fifo")
        ).lower()

        w_time = float(getattr(config, "cloudqc_score_weight_time", 0.5))
        w_comm = float(getattr(config, "cloudqc_score_weight_comm", 0.5))
        w_sum = w_time + w_comm
        if w_sum <= 0:
            self.weight_time = 0.5
            self.weight_comm = 0.5
        else:
            self.weight_time = w_time / w_sum
            self.weight_comm = w_comm / w_sum

        self._score_samples: List[float] = []
        self._time_samples: List[float] = []
        self._comm_samples: List[float] = []
        self._time_components: List[float] = []
        self._comm_components: List[float] = []
        self._contention_groups_per_step: List[int] = []
        self._largest_group_per_step: List[int] = []

    def build_action(self, env) -> np.ndarray:
        """Build action matrix with CloudQC-inspired priorities and core scores."""
        n_rq = len(env.rq)
        action = np.zeros((n_rq, 1 + env.num_qcores), dtype=np.float32)

        if n_rq == 0:
            return action

        action[:, 0] = np.float32(1e12)
        action[:, 1:] = np.float32(-1e9)

        imminents = set(env.imminents)
        step_scores: List[float] = []
        step_time_vals: List[float] = []
        step_comm_vals: List[float] = []
        step_time_components: List[float] = []
        step_comm_components: List[float] = []
        contention_sets: List[Set[int]] = []
        # Plan dependency placements coherently inside one scheduling call.
        # Do not invent synthetic serial load: OMUSA can overlap independent
        # qubits on one core, so such a penalty would unfairly weaken CloudQC.
        planned_cores: Dict[int, int] = {}
        planned_finishes: Dict[int, float] = {}

        planning_order = sorted(
            range(n_rq),
            key=lambda idx: (
                int(getattr(env.rq[idx], "topological_rank", 0)),
                float(getattr(env.rq[idx], "arrival_time", 0.0)),
                idx,
            ),
        )
        for rq_idx in planning_order:
            sj = env.rq[rq_idx]
            candidates = self._candidate_placements(
                env,
                rq_idx,
                sj,
                planned_cores=planned_cores,
                planned_finishes=planned_finishes,
            )
            self._score_candidates(candidates)

            if candidates:
                for cand in candidates:
                    action[rq_idx, 1 + cand.qcore_id] = np.float32(cand.score)
                best = max(candidates, key=lambda c: c.score)
                planned_cores[rq_idx] = best.qcore_id
                planned_finishes[rq_idx] = best.predicted_finish_time
            else:
                best = None

            if rq_idx in imminents:
                if best is None:
                    action[rq_idx, 0] = np.float32(1e12 + rq_idx)
                else:
                    action[rq_idx, 0] = np.float32(self._priority_for(sj, best.score))
                    step_scores.append(best.score)
                    step_time_vals.append(best.predicted_finish_time - env.current_time)
                    step_comm_vals.append(best.communication_cost)
                    step_time_components.append(best.time_component)
                    step_comm_components.append(best.comm_component)

                    involved = {best.qcore_id}
                    for dep_idx in sj.dependencies:
                        if dep_idx < len(env.rq):
                            dep_qcore = env.rq[dep_idx].qcore_id
                            if dep_qcore is not None:
                                involved.add(dep_qcore)
                    contention_sets.append(involved)
            else:
                action[rq_idx, 0] = np.float32(1e12 + rq_idx)

        groups = _group_tasks_by_overlap(contention_sets)
        self._contention_groups_per_step.append(len(groups))
        self._largest_group_per_step.append(max((len(g) for g in groups), default=0))

        self._score_samples.extend(step_scores)
        self._time_samples.extend(step_time_vals)
        self._comm_samples.extend(step_comm_vals)
        self._time_components.extend(step_time_components)
        self._comm_components.extend(step_comm_components)

        return action

    def summary(self) -> Dict[str, float]:
        """Aggregate CloudQC metrics used for OMUSA vs CloudQC comparison."""
        n = len(self._score_samples)
        if n == 0:
            return {
                "priority_mode": self.priority_mode,
                "weight_time": self.weight_time,
                "weight_comm": self.weight_comm,
                "num_scored_ready_subjobs": 0,
                "avg_cloudqc_score": 0.0,
                "avg_predicted_completion_horizon": 0.0,
                "avg_predicted_comm_cost": 0.0,
                "avg_time_component": 0.0,
                "avg_comm_component": 0.0,
                "avg_contention_groups_per_step": 0.0,
                "avg_largest_contention_group": 0.0,
            }

        return {
            "priority_mode": self.priority_mode,
            "weight_time": self.weight_time,
            "weight_comm": self.weight_comm,
            "num_scored_ready_subjobs": n,
            "avg_cloudqc_score": float(np.mean(self._score_samples)),
            "avg_predicted_completion_horizon": float(np.mean(self._time_samples)),
            "avg_predicted_comm_cost": float(np.mean(self._comm_samples)),
            "avg_time_component": float(np.mean(self._time_components)),
            "avg_comm_component": float(np.mean(self._comm_components)),
            "avg_contention_groups_per_step": float(
                np.mean(self._contention_groups_per_step)
                if self._contention_groups_per_step
                else 0.0
            ),
            "avg_largest_contention_group": float(
                np.mean(self._largest_group_per_step)
                if self._largest_group_per_step
                else 0.0
            ),
        }

    def _priority_for(self, sj, best_score: float) -> float:
        if self.priority_mode == "score":
            return -best_score
        if self.priority_mode == "hybrid":
            return sj.arrival_time - 1e-3 * best_score
        return sj.arrival_time

    def _score_candidates(self, candidates: Sequence[CandidatePlacement]) -> None:
        if not candidates:
            return

        times = [c.predicted_finish_time for c in candidates]
        comms = [c.communication_cost for c in candidates]
        min_t, max_t = min(times), max(times)
        min_c, max_c = min(comms), max(comms)

        for c in candidates:
            if min_t == max_t:
                time_comp = 1.0
            else:
                time_comp = 1.0 - ((c.predicted_finish_time - min_t) / (max_t - min_t))

            if min_c == max_c:
                comm_comp = 1.0
            else:
                comm_comp = 1.0 - ((c.communication_cost - min_c) / (max_c - min_c))

            c.time_component = float(time_comp)
            c.comm_component = float(comm_comp)
            c.score = float(
                self.weight_time * c.time_component
                + self.weight_comm * c.comm_component
            )

    def _candidate_placements(
        self,
        env,
        rq_idx: int,
        sj,
        *,
        shadow_work=None,
        planned_cores=None,
        planned_finishes=None,
    ) -> List[CandidatePlacement]:
        candidates: List[CandidatePlacement] = []
        for qcore in range(env.num_qcores):
            placement = self._estimate_placement(
                env,
                rq_idx,
                sj,
                qcore,
                shadow_work=shadow_work,
                planned_cores=planned_cores,
                planned_finishes=planned_finishes,
            )
            if placement is not None:
                candidates.append(placement)
        return candidates

    def _estimate_placement(
        self,
        env,
        rq_idx: int,
        sj,
        qcore_id: int,
        *,
        shadow_work=None,
        planned_cores=None,
        planned_finishes=None,
    ):
        if not self._fits_capacity(env, sj, qcore_id):
            return None

        start_time = max(
            float(env.qcore_busy_until[qcore_id]),
            float(env.current_time),
        )
        if shadow_work is not None:
            start_time += float(shadow_work[qcore_id])
        communication_cost = 0.0

        for dep_idx in sj.dependencies:
            if dep_idx >= len(env.rq):
                continue
            dep_sj = env.rq[dep_idx]
            dep_finish = (
                planned_finishes.get(dep_idx)
                if planned_finishes and dep_idx in planned_finishes
                else (
                    dep_sj.finish_time
                    if dep_sj.finish_time is not None
                    else env.current_time
                )
            )
            dep_ready = dep_finish

            dep_core = (
                planned_cores.get(dep_idx)
                if planned_cores and dep_idx in planned_cores
                else dep_sj.qcore_id
            )
            if dep_core is not None and dep_core != qcore_id:
                n_qubits = dep_sj.shared_qubits_out.get(rq_idx, 1)
                if env.mesh is not None:
                    hops = env.mesh.hop_count(dep_core, qcore_id)
                    per_link_bw = max(1, env.mesh.comm_qubits_per_link)
                    transfer_delay = (
                        hops * math.ceil(n_qubits / per_link_bw) * env.teledata_cost
                    )
                    communication_cost += hops * n_qubits
                else:
                    transfer_delay = env.teledata_cost * n_qubits
                    communication_cost += n_qubits
                dep_ready = dep_finish + transfer_delay

            start_time = max(start_time, dep_ready)

        # Completed parents may already have left rq while their boundary
        # qubits remain retained for this child.  Ignoring these orphan
        # retentions made CloudQC migrate descendants even though the real
        # simulator subsequently charged a transfer. Include exactly that
        # observable communication state in the placement estimate.
        if hasattr(env, "_retention_key"):
            child_key = env._retention_key(sj)
            for _, parent_core, transferred in getattr(
                env, "_orphan_retentions", {}
            ).get(child_key, []):
                if parent_core == qcore_id:
                    continue
                n_qubits = max(len(transferred), 1)
                if env.mesh is not None:
                    hops = env.mesh.hop_count(parent_core, qcore_id)
                    per_link_bw = max(1, env.mesh.comm_qubits_per_link)
                    transfer_delay = (
                        hops * math.ceil(n_qubits / per_link_bw) * env.teledata_cost
                    )
                    communication_cost += hops * n_qubits
                else:
                    transfer_delay = env.teledata_cost * n_qubits
                    communication_cost += n_qubits
                start_time = max(
                    start_time,
                    float(env.current_time) + transfer_delay,
                )

        predicted_finish = start_time + sj.estimated_exec_time

        return CandidatePlacement(
            qcore_id=qcore_id,
            predicted_finish_time=float(predicted_finish),
            communication_cost=float(communication_cost),
        )

    @staticmethod
    def _fits_capacity(env, sj, qcore_id: int) -> bool:
        retained_on_core = set()
        for rset in env.qcore_retained[qcore_id].values():
            retained_on_core |= rset

        candidate = {(sj.job_instance_id, q) for q in sj.qubits_used}
        overlap = retained_on_core & candidate
        new_needed = len(candidate) - len(overlap)

        return len(retained_on_core) + new_needed <= env.effective_capacities[qcore_id]
