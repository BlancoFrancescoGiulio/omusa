"""Exact indexed capacity lookahead for scheduling-policy bridges."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from heapq import merge
import math


class CapacityTimeline:
    """Immutable reservation timeline with compact qubit-union bitsets.

    This is an indexed form of ``Environment._earliest_capacity_start``.  It
    deliberately tests the same candidate start times and the same occupancy
    changes; only the representation differs.  One instance can serve every
    KAUR/OS-DQC prediction until that core's reservation revision changes.
    """

    def __init__(self, reservations):
        self.reservations = reservations
        self._qubit_bits = {}
        self._next_bit = 0
        events = {}
        finite_ends = []

        for reservation in reservations:
            start = float(reservation["start"])
            end = float(reservation["end"])
            if not math.isinf(end):
                # The reference implementation uses all finite ends to form
                # candidate starts, including zero-duration reservations.
                finite_ends.append(end)
            if end <= start:
                continue
            bits = self._bits(reservation["qubits"])
            events.setdefault(start, []).append((1, bits))
            if not math.isinf(end):
                events.setdefault(end, []).append((-1, bits))

        self.finite_ends = sorted(finite_ends)
        self.times = []
        self.masks = []
        self.counts = []
        self._positions_at_least = {}
        counts = {}
        active_mask = 0
        for event_time in sorted(events):
            updates = events[event_time]
            # Releases precede allocations at identical timestamps, matching
            # Environment._earliest_capacity_start.
            for delta, bits in updates:
                if delta >= 0:
                    continue
                for bit in bits:
                    remaining = counts[bit] - 1
                    if remaining:
                        counts[bit] = remaining
                    else:
                        del counts[bit]
                        active_mask &= ~(1 << bit)
            for delta, bits in updates:
                if delta <= 0:
                    continue
                for bit in bits:
                    if counts.get(bit, 0) == 0:
                        active_mask |= 1 << bit
                    counts[bit] = counts.get(bit, 0) + 1
            self.times.append(event_time)
            self.masks.append(active_mask)
            self.counts.append(active_mask.bit_count())

    def _bits(self, qubits):
        result = []
        for qubit in qubits:
            bit = self._qubit_bits.get(qubit)
            if bit is None:
                bit = self._next_bit
                self._next_bit += 1
                self._qubit_bits[qubit] = bit
            result.append(bit)
        return tuple(result)

    def _base_mask_at(self, time):
        pos = bisect_right(self.times, time) - 1
        return self.masks[pos] if pos >= 0 else 0

    def earliest_start(
        self,
        earliest_start,
        duration,
        candidate_qubits,
        capacity,
        latest_start=None,
        candidate_profile=None,
    ):
        """Return the same result as the reference capacity sweep."""
        candidate_qubits = set(candidate_qubits)
        if latest_start is not None and earliest_start > latest_start:
            return None

        duration = max(0.0, duration)
        if duration == 0.0:
            return earliest_start
        if candidate_profile is None:
            candidate_profile = [
                {
                    "start": 0.0,
                    "end": duration,
                    "qubits": candidate_qubits,
                }
            ]
        profile = [
            {
                "start": max(0.0, min(float(segment["start"]), duration)),
                "end": max(0.0, min(float(segment["end"]), duration)),
                "bits": self._bits(segment["qubits"]),
            }
            for segment in candidate_profile
            if segment.get("qubits")
        ]
        profile = [segment for segment in profile if segment["end"] > segment["start"]]
        if not profile:
            return earliest_start

        def shifted_starts(begin, finish, offset):
            for pos in range(begin, finish):
                yield self.finite_ends[pos] - offset

        start_sequences = [[earliest_start]]
        for segment in profile:
            offset = segment["start"]
            low = earliest_start + offset
            high = (latest_start + offset) if latest_start is not None else math.inf
            begin = bisect_left(self.finite_ends, low)
            finish = (
                bisect_right(self.finite_ends, high)
                if not math.isinf(high)
                else len(self.finite_ends)
            )
            if begin < finish:
                start_sequences.append(shifted_starts(begin, finish, offset))

        constant_mask = self._constant_infinite_mask(duration, profile)
        if constant_mask is not None:
            candidate_width = constant_mask.bit_count()
            if candidate_width > capacity:
                return None
            threshold = earliest_start
            minimum_base = max(0, capacity - candidate_width + 1)
            positions = self._positions_at_least.get(minimum_base)
            if positions is None:
                positions = tuple(
                    pos
                    for pos, count in enumerate(self.counts)
                    if count >= minimum_base
                )
                self._positions_at_least[minimum_base] = positions
            # Only the final violating interval constrains an infinite,
            # constant candidate; scan likely-full intervals backwards.
            for pos in reversed(positions):
                if (self.masks[pos] | constant_mask).bit_count() <= capacity:
                    continue
                interval_end = (
                    self.times[pos + 1] if pos + 1 < len(self.times) else math.inf
                )
                if math.isinf(interval_end):
                    return None
                threshold = max(threshold, interval_end)
                break
            previous = None
            have_previous = False
            for start in merge(*start_sequences):
                if have_previous and start == previous:
                    continue
                previous = start
                have_previous = True
                if start >= threshold:
                    return start
            return None

        previous = None
        have_previous = False
        for start in merge(*start_sequences):
            if have_previous and start == previous:
                continue
            previous = start
            have_previous = True
            if self._fits_at(start, duration, profile, capacity):
                return start
        return None

    @staticmethod
    def _constant_infinite_mask(duration, profile):
        """Return the unchanging candidate mask, or ``None``.

        Static-partition markers commonly retain the same qubits forever.
        Their feasibility can be answered with one backwards constraint over
        the base timeline instead of replaying every candidate start.
        """
        if not math.isinf(duration):
            return None
        counts = {}
        active_mask = 0
        events = {}
        for segment in profile:
            bits = segment["bits"]
            if segment["start"] <= 0:
                for bit in bits:
                    if counts.get(bit, 0) == 0:
                        active_mask |= 1 << bit
                    counts[bit] = counts.get(bit, 0) + 1
            else:
                events.setdefault(segment["start"], []).append((1, bits))
            if not math.isinf(segment["end"]):
                events.setdefault(segment["end"], []).append((-1, bits))
        if not active_mask:
            return None
        constant_mask = active_mask
        for event_time in sorted(events):
            updates = events[event_time]
            for delta, bits in updates:
                if delta >= 0:
                    continue
                for bit in bits:
                    remaining = counts[bit] - 1
                    if remaining:
                        counts[bit] = remaining
                    else:
                        del counts[bit]
                        active_mask &= ~(1 << bit)
            for delta, bits in updates:
                if delta <= 0:
                    continue
                for bit in bits:
                    if counts.get(bit, 0) == 0:
                        active_mask |= 1 << bit
                    counts[bit] = counts.get(bit, 0) + 1
            if active_mask != constant_mask:
                return None
        return constant_mask

    def _fits_at(self, start, duration, profile, capacity):
        end = start + duration
        candidate_counts = {}
        candidate_mask = 0
        candidate_events = {}

        for segment in profile:
            segment_start = start + segment["start"]
            segment_end = start + segment["end"]
            bits = segment["bits"]
            if segment_start <= start:
                for bit in bits:
                    if candidate_counts.get(bit, 0) == 0:
                        candidate_mask |= 1 << bit
                    candidate_counts[bit] = candidate_counts.get(bit, 0) + 1
            else:
                candidate_events.setdefault(segment_start, []).append((1, bits))
            if segment_end < end:
                candidate_events.setdefault(segment_end, []).append((-1, bits))

        base_pos = bisect_right(self.times, start) - 1
        base_mask = self.masks[base_pos] if base_pos >= 0 else 0
        if (base_mask | candidate_mask).bit_count() > capacity:
            return False

        next_base = base_pos + 1
        candidate_times = sorted(candidate_events)
        candidate_pos = 0
        infinity = math.inf

        while True:
            base_time = (
                self.times[next_base] if next_base < len(self.times) else infinity
            )
            candidate_time = (
                candidate_times[candidate_pos]
                if candidate_pos < len(candidate_times)
                else infinity
            )
            event_time = min(base_time, candidate_time)
            if event_time >= end:
                return True

            if base_time == event_time:
                base_pos = next_base
                base_mask = self.masks[base_pos]
                next_base += 1

            if candidate_time == event_time:
                updates = candidate_events[event_time]
                for delta, bits in updates:
                    if delta >= 0:
                        continue
                    for bit in bits:
                        remaining = candidate_counts[bit] - 1
                        if remaining:
                            candidate_counts[bit] = remaining
                        else:
                            del candidate_counts[bit]
                            candidate_mask &= ~(1 << bit)
                for delta, bits in updates:
                    if delta <= 0:
                        continue
                    for bit in bits:
                        if candidate_counts.get(bit, 0) == 0:
                            candidate_mask |= 1 << bit
                        candidate_counts[bit] = candidate_counts.get(bit, 0) + 1
                candidate_pos += 1

            if (base_mask | candidate_mask).bit_count() > capacity:
                return False
