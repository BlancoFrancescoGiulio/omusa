import math
import random

from omusa.capacity_bridge import CapacityTimeline
from omusa.environment_quantum import Environment


def test_indexed_capacity_matches_reference_randomized():
    rng = random.Random(20260910)
    for _ in range(250):
        reservations = []
        for key in range(rng.randrange(25)):
            start = rng.randrange(30)
            end = math.inf if rng.random() < 0.1 else start + rng.randrange(16)
            reservations.append(
                {
                    "start": start,
                    "end": end,
                    "qubits": {
                        (rng.randrange(6), rng.randrange(8))
                        for _ in range(rng.randrange(1, 6))
                    },
                    "kind": "test",
                    "key": key,
                }
            )

        earliest = rng.randrange(25)
        latest = None if rng.random() < 0.2 else earliest + rng.randrange(12)
        duration = rng.randrange(16)
        capacity = rng.randrange(1, 20)
        candidate = {(99, q) for q in range(rng.randrange(9))}
        if rng.random() < 0.2:
            profile = None
        else:
            profile = []
            for qubit in candidate:
                start = rng.randrange(duration + 1) if duration else 0
                end = rng.randrange(start, duration + 1) if duration else 0
                profile.append(
                    {
                        "start": start,
                        "end": end,
                        "qubits": {qubit},
                    }
                )

        expected = Environment._earliest_capacity_start(
            earliest, duration, candidate, reservations, capacity, latest, profile
        )
        actual = CapacityTimeline(reservations).earliest_start(
            earliest, duration, candidate, capacity, latest, profile
        )
        assert actual == expected


def test_indexed_capacity_matches_infinite_retention_reference():
    reservations = [
        {"start": 0, "end": 12, "qubits": {(1, 0), (1, 1)}},
        {"start": 3, "end": math.inf, "qubits": {(2, 0)}},
    ]
    candidate = {(3, 0), (3, 1)}
    profile = [
        {"start": 0, "end": 5, "qubits": candidate},
        {"start": 5, "end": math.inf, "qubits": {(3, 1)}},
    ]
    expected = Environment._earliest_capacity_start(
        0, math.inf, candidate, reservations, 4, 20, profile
    )
    actual = CapacityTimeline(reservations).earliest_start(
        0, math.inf, candidate, 4, 20, profile
    )
    assert actual == expected
