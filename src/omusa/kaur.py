"""Shared Kaur ordering + first-fit placement for COMMON and NATIVE.

Online candidates are ready OMUSA SubJobs. Circuit height is adapted to the
canonical standalone estimated_exec_time, never queue/communication delay.
The existing OMUSA scheduling windows and temporal reservations supply the
scheduling levels; no alternate clock or abstract 1/10 gate costs are used.
"""

from dataclasses import dataclass

import numpy as np

from omusa.osdqc import AssignmentPredictionCache
from omusa.partitioners.static_runtime import (
    choose_partition_cores,
    is_static,
    static_capacity_start,
    static_transfer_finish,
)

ORDERINGS = ("KAUR_HYBRID", "KAUR_QUBITS", "KAUR_HEIGHT", "KAUR_FIFO")
BASELINES = ("KAUR_COMMON", "KAUR_NATIVE", *ORDERINGS)


@dataclass(frozen=True)
class KaurOrderingOptions:
    # The paper leaves HYBRID sort/merge directions ambiguous. These defaults
    # are the user's deterministic interpretation, not uniquely specified by
    # the source: descending width for LARGE, descending height for SMALL,
    # then LARGE + SMALL. Keep all three choices independently configurable.
    large_descending: bool = True
    small_descending: bool = True
    large_first: bool = True


def order_candidates(candidates, mode="KAUR_HYBRID", options=None):
    """Return indices in order; there is deliberately no scalar HYBRID score."""
    if mode not in ORDERINGS:
        raise ValueError(f"Unknown Kaur ordering: {mode}")
    options = options or KaurOrderingOptions()
    candidates = list(candidates)
    if not candidates:
        return []

    def tie(item):
        _, sj = item
        return sj.arrival_time, sj.job_instance_id, sj.subjob_id

    def width(item):
        return item[1].num_qubits_used

    def height(item):
        # OMUSA's execution-time estimate is core-independent. Effective
        # capacity determines feasibility, not standalone gate latency.
        return item[1].estimated_exec_time

    def ordered(items, value, descending):
        return sorted(
            items,
            key=lambda item: ((-1 if descending else 1) * value(item), *tie(item)),
        )

    if mode == "KAUR_HYBRID":
        threshold = max(width(item) for item in candidates) / 2
        large = ordered(
            [item for item in candidates if width(item) > threshold],
            width,
            options.large_descending,
        )
        small = ordered(
            [item for item in candidates if width(item) <= threshold],
            height,
            options.small_descending,
        )
        result = large + small if options.large_first else small + large
    elif mode == "KAUR_QUBITS":
        result = ordered(candidates, width, options.large_descending)
    elif mode == "KAUR_HEIGHT":
        result = ordered(candidates, height, options.small_descending)
    else:
        result = sorted(candidates, key=tie)
    return [index for index, _ in result]


@dataclass(frozen=True)
class KaurDecision:
    rq_index: int
    core: int
    finish: float
    homes: dict | None = None


class KaurSchedulingPolicy:
    def __init__(self, config=None, ordering=None):
        self.ordering = ordering or getattr(config, "kaur_ordering", "KAUR_HYBRID")
        if self.ordering not in ORDERINGS:
            raise ValueError(f"Unknown Kaur ordering: {self.ordering}")
        self.options = KaurOrderingOptions(
            getattr(config, "kaur_large_descending", True),
            getattr(config, "kaur_small_descending", True),
            getattr(config, "kaur_large_first", True),
        )
        self._prediction_cache = AssignmentPredictionCache()

    def build_action(self, env):
        if env.whole_circuit_allocation:
            raise ValueError(
                "Kaur policies require the normal OMUSA SubJob execution path"
            )
        env.kaur_policy = self
        return np.zeros(
            (len(env.rq) + int(env.prepend_sa_remaining_time), 1 + env.num_qcores),
            dtype=np.float32,
        )

    def select(self, env, reservations, window_start, action):
        ready = [
            (i, env.rq[i])
            for i in sorted(env.imminents)
            if env.rq[i].arrival_time <= env.current_time
            and env.rq[i].qcore_id is None
            and env.rq[i].start_time is None
            and env.rq[i].finish_time is None
            and all(env.rq[d].finish_time is not None for d in env.rq[i].dependencies)
        ]
        # Refresh the groups (including Qmax) after each committed SubJob.
        for index in order_candidates(ready, self.ordering, self.options):
            sj = env.rq[index]
            if is_static(sj):
                earliest = max(
                    window_start,
                    sj.arrival_time,
                    max(
                        (env.rq[d].finish_time for d in sj.dependencies),
                        default=window_start,
                    ),
                )
                homes = choose_partition_cores(
                    env,
                    sj,
                    action,
                    reservations,
                    earliest,
                    prediction_cache=self._prediction_cache,
                    window_start=window_start,
                    rq_index=index,
                )
                if homes is None:
                    continue
                core = homes[sj.static_partition_id]
                earliest = static_transfer_finish(
                    env, sj, homes, earliest, tentative=True
                )
                timeline = self._prediction_cache.timeline(
                    env, core, reservations, window_start
                )
                start = static_capacity_start(
                    env, sj, core, reservations, earliest, capacity_timeline=timeline
                )
                if start is not None:
                    return KaurDecision(
                        index, core, start + sj.estimated_exec_time, homes
                    )
            else:
                # First feasible core, not minimum finish/communication score.
                for core in range(env.num_qcores):
                    prediction = self._prediction_cache.predict(
                        env, index, core, reservations, window_start, env.current_time
                    )
                    if prediction is not None:
                        return KaurDecision(index, core, prediction.finish)
        return None


def configure_baseline(config, baseline):
    """Resolve COMMON/NATIVE without copying scheduler or mutating caller config."""
    from copy import deepcopy

    if baseline not in BASELINES:
        raise ValueError(f"Unknown Kaur baseline: {baseline}")
    config = deepcopy(config)
    config.whole_circuit_allocation = False
    config.partitioner = "KAUR_SKEWED" if baseline == "KAUR_NATIVE" else "OMUSA"
    if baseline in ORDERINGS:
        config.kaur_ordering = baseline
    else:
        config.kaur_ordering = getattr(config, "kaur_ordering", "KAUR_HYBRID")
    return config
