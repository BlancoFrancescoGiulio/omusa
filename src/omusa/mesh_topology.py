"""
OMUSA Quantum — 2D Mesh Topology for Multi-Core Quantum Processor.

Models a homogeneous grid of Q-cores connected by nearest-neighbour links.
Each link has a configurable number of communication qubits.  Inter-core
qubit transfers are routed hop-by-hop (e.g. X-Y dimension-order routing)
and serialised when multiple transfers contend for the same link.

Communication qubits are permanently reserved and reduce the effective
computational capacity of each core.  An extra qubit per link (×2 factor)
is left empty to prevent deadlock during concurrent transfers.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


class MeshTopology:
    """2D mesh interconnect for a multi-Q-core quantum processor."""

    def __init__(
        self,
        rows: int,
        cols: int,
        comm_qubits_per_link: int = 1,
        teledata_cost_per_qubit: int = 5_000,
        routing_algorithm: str = "xy",
        contention_policy: str = "scheduling_order",
        teledata_failure_enabled: bool = False,
        teledata_success_prob: float = 0.3,
        rng=None,
    ):
        self.rows = rows
        self.cols = cols
        self.num_cores = rows * cols
        self.comm_qubits_per_link = comm_qubits_per_link
        self.teledata_cost = teledata_cost_per_qubit
        self.routing_algorithm = routing_algorithm
        self.contention_policy = contention_policy

        # Inter-core transfer failure model.
        # When enabled, each hop's duration is multiplied by the number of
        # transmission attempts, sampled from Geometric(teledata_success_prob).
        # E[attempts] = 1 / p, so p=0.3 → ~3.3× average overhead per hop.
        self.teledata_failure_enabled = teledata_failure_enabled
        self.teledata_success_prob = max(1e-6, min(1.0, teledata_success_prob))
        self.rng = rng

        # Adjacency list
        self._neighbors: List[List[int]] = self._build_neighbors()
        self._num_neighbors = [len(self._neighbors[c]) for c in range(self.num_cores)]

        # Links: keyed by (min_core, max_core)
        self._link_keys: List[Tuple[int, int]] = []
        self._link_busy_until: Dict[Tuple[int, int], float] = {}
        self._build_links()

        # Transfer history for Excel visualisation
        self.transfer_history: List[dict] = []
        # Monotonic token used by scheduling-policy lookahead caches. It is
        # restored by tentative transactions, so only committed link-state
        # changes invalidate predictions.
        self._state_version = 0

    # ------------------------------------------------------------------
    #  Topology construction
    # ------------------------------------------------------------------

    def _build_neighbors(self) -> List[List[int]]:
        neighbors: List[List[int]] = [[] for _ in range(self.num_cores)]
        for r in range(self.rows):
            for c in range(self.cols):
                cid = r * self.cols + c
                if c + 1 < self.cols:
                    neighbors[cid].append(r * self.cols + c + 1)
                if c - 1 >= 0:
                    neighbors[cid].append(r * self.cols + c - 1)
                if r + 1 < self.rows:
                    neighbors[cid].append((r + 1) * self.cols + c)
                if r - 1 >= 0:
                    neighbors[cid].append((r - 1) * self.cols + c)
        return neighbors

    def _build_links(self):
        seen = set()
        for r in range(self.rows):
            for c in range(self.cols):
                cid = r * self.cols + c
                # Right
                if c + 1 < self.cols:
                    right = r * self.cols + c + 1
                    key = (min(cid, right), max(cid, right))
                    if key not in seen:
                        seen.add(key)
                        self._link_keys.append(key)
                        self._link_busy_until[key] = 0.0
                # Down
                if r + 1 < self.rows:
                    down = (r + 1) * self.cols + c
                    key = (min(cid, down), max(cid, down))
                    if key not in seen:
                        seen.add(key)
                        self._link_keys.append(key)
                        self._link_busy_until[key] = 0.0

    # ------------------------------------------------------------------
    #  Queries
    # ------------------------------------------------------------------

    def core_position(self, core_id: int) -> Tuple[int, int]:
        """Return ``(row, col)`` of *core_id*."""
        return divmod(core_id, self.cols)

    def neighbors(self, core_id: int) -> List[int]:
        return self._neighbors[core_id]

    def num_neighbors(self, core_id: int) -> int:
        return self._num_neighbors[core_id]

    def effective_capacity(self, core_id: int, base_capacity: int) -> int:
        """Computational capacity after reserving communication qubits.

        Each neighbouring link consumes ``2 × comm_qubits_per_link`` physical
        qubits (one set for communication, one set kept empty as anti-deadlock
        buffer).
        """
        # reserved = 2 * self.comm_qubits_per_link * self._num_neighbors[core_id]
        reserved = self.comm_qubits_per_link * self._num_neighbors[core_id]
        return max(0, base_capacity - reserved)

    def min_effective_capacity(self, base_capacity: int) -> int:
        """Minimum effective capacity across all cores (corner/center differ)."""
        return min(
            self.effective_capacity(c, base_capacity) for c in range(self.num_cores)
        )

    def hop_count(self, src: int, dst: int) -> int:
        """Manhattan distance."""
        sr, sc = self.core_position(src)
        dr, dc = self.core_position(dst)
        return abs(sr - dr) + abs(sc - dc)

    def all_links(self) -> List[Tuple[int, int]]:
        return list(self._link_keys)

    def link_label(self, link_key: Tuple[int, int]) -> str:
        """Human-readable label for a link, e.g. 'Q0↔Q1'."""
        return f"Q{link_key[0]}↔Q{link_key[1]}"

    # ------------------------------------------------------------------
    #  Routing
    # ------------------------------------------------------------------

    def compute_route(self, src: int, dst: int) -> List[Tuple[int, int]]:
        """Return ordered list of link keys from *src* to *dst*."""
        if src == dst:
            return []
        if self.routing_algorithm == "xy":
            return self._route_xy(src, dst)
        raise ValueError(f"Unknown routing algorithm: {self.routing_algorithm}")

    def _route_xy(self, src: int, dst: int) -> List[Tuple[int, int]]:
        """X-Y (dimension-order) routing: columns first, then rows."""
        sr, sc = self.core_position(src)
        dr, dc = self.core_position(dst)

        route: List[Tuple[int, int]] = []
        cur_r, cur_c = sr, sc

        # X direction (columns)
        while cur_c != dc:
            step = 1 if dc > cur_c else -1
            nxt_c = cur_c + step
            cur_core = cur_r * self.cols + cur_c
            nxt_core = cur_r * self.cols + nxt_c
            route.append((min(cur_core, nxt_core), max(cur_core, nxt_core)))
            cur_c = nxt_c

        # Y direction (rows)
        while cur_r != dr:
            step = 1 if dr > cur_r else -1
            nxt_r = cur_r + step
            cur_core = cur_r * self.cols + cur_c
            nxt_core = nxt_r * self.cols + cur_c
            route.append((min(cur_core, nxt_core), max(cur_core, nxt_core)))
            cur_r = nxt_r

        return route

    # ------------------------------------------------------------------
    #  Transfer scheduling (with link contention)
    # ------------------------------------------------------------------

    def schedule_transfer(
        self,
        route: List[Tuple[int, int]],
        n_qubits: int,
        earliest_start: float,
        src_core: int,
        dst_core: int,
        job_instance_id: int = -1,
        subjob_id: int = -1,
        record: bool = True,
    ) -> Tuple[float, List[dict]]:
        """Schedule a multi-hop qubit transfer through *route*.

        Each hop occupies a link for
        ``ceil(n_qubits / comm_qubits_per_link) × teledata_cost`` ns.
        Hops are sequential (store-and-forward).
        Link contention is resolved by the naturally determined scheduling
        order (SubJob priority).

        Returns:
            (finish_time, list_of_hop_events)
        """
        if not route:
            return earliest_start, []

        self._state_version += 1

        x = self.comm_qubits_per_link
        nominal_hop_duration = math.ceil(n_qubits / x) * self.teledata_cost
        events: List[dict] = []
        hop_start = earliest_start

        for link_key in route:
            # When failure model is active, the number of transmission attempts
            # per hop is Geometric(p_success): each attempt succeeds with prob p
            # and fails (requiring a full retry) otherwise.
            # E[attempts] = 1/p → average overhead factor of 1/p.
            if self.teledata_failure_enabled and self.rng is not None:
                n_attempts = int(self.rng.geometric(self.teledata_success_prob))
                hop_duration = nominal_hop_duration * n_attempts
            else:
                hop_duration = nominal_hop_duration

            link_free = self._link_busy_until.get(link_key, 0.0)
            actual_start = max(hop_start, link_free)
            hop_end = actual_start + hop_duration
            self._link_busy_until[link_key] = hop_end
            events.append(
                {
                    "link": link_key,
                    "start": actual_start,
                    "end": hop_end,
                    "n_qubits": n_qubits,
                    "src_core": src_core,
                    "dst_core": dst_core,
                    "job_instance_id": job_instance_id,
                    "subjob_id": subjob_id,
                }
            )
            hop_start = hop_end  # next hop after this one finishes

        if record:
            self.transfer_history.extend(events)

        return hop_start, events  # hop_start == finish of last hop

    @contextmanager
    def tentative_schedule(self):
        """Use the real transfer model temporarily, then restore its state.

        Policy lookahead only changes link availability and, when enabled, the
        failure RNG. Copying the complete mesh also copies the ever-growing
        transfer history, which makes long simulations progressively slower.
        This transaction preserves ``schedule_transfer`` semantics while
        snapshotting only mutable state that can affect a prediction.

        The simulator is single-threaded. Predictive calls should still pass
        ``record=False``; history rollback is retained defensively.
        """
        link_state = self._link_busy_until.copy()
        history_size = len(self.transfer_history)
        state_version = self._state_version
        rng_state = None
        if self.teledata_failure_enabled and self.rng is not None:
            rng_state = deepcopy(self.rng.bit_generator.state)
        try:
            yield self
        finally:
            self._link_busy_until.clear()
            self._link_busy_until.update(link_state)
            del self.transfer_history[history_size:]
            self._state_version = state_version
            if rng_state is not None:
                self.rng.bit_generator.state = rng_state

    # ------------------------------------------------------------------
    #  Reset
    # ------------------------------------------------------------------

    def set_failure_mode(
        self,
        enabled: bool,
        success_prob: Optional[float] = None,
        rng=None,
    ):
        """Enable or disable the inter-core transfer failure model at runtime.

        Args:
            enabled:      Whether to activate geometric retransmission sampling.
            success_prob: Per-attempt success probability (overrides constructor
                          value if provided).
            rng:          NumPy Generator to use for sampling (e.g. env.rng).
        """
        self.teledata_failure_enabled = enabled
        if success_prob is not None:
            self.teledata_success_prob = max(1e-6, min(1.0, success_prob))
        if rng is not None:
            self.rng = rng

    def reset(self):
        """Reset all link states for a new episode."""
        for key in self._link_busy_until:
            self._link_busy_until[key] = 0.0
        self.transfer_history.clear()
        self._state_version += 1

    # ------------------------------------------------------------------
    #  Summary / debug
    # ------------------------------------------------------------------

    def topology_summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Mesh topology: {self.rows}×{self.cols} = {self.num_cores} cores",
            f"Comm qubits per link: {self.comm_qubits_per_link}",
            f"Routing: {self.routing_algorithm}",
            f"Total links: {len(self._link_keys)}",
        ]
        return "\n".join(lines)
