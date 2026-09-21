"""Shared, configurable deadline policy for training and trace generation.

The original policy used a fixed lower bound expressed in scheduling periods.
That lower bound dominated short Q-gen circuits and collapsed loose, medium,
and tight into the same deadline.  ``period_aware`` instead builds a deadline
from both the circuit critical path and the unavoidable online scheduling
granularity, then applies the requested tightness factor.
"""

from __future__ import annotations

from typing import Any

DEFAULT_DEADLINE_FACTORS = {
    "loose": 4.0,
    "medium": 3.0,
    "tight": 2.0,
    "very_tight": 1.35,
}


def deadline_factor(
    name: str,
    config: Any | None = None,
    explicit: float | None = None,
) -> float:
    """Resolve a named factor from an explicit value or configuration."""
    if explicit is not None:
        return float(explicit)
    name = str(name)
    configured = getattr(config, "deadline_factors", None) if config else None
    if isinstance(configured, dict) and name in configured:
        return float(configured[name])
    attribute = f"deadline_factor_{name}"
    if config is not None and hasattr(config, attribute):
        return float(getattr(config, attribute))
    return float(DEFAULT_DEADLINE_FACTORS.get(name, 2.5))


def relative_deadline(
    ideal_latency: float,
    factor: float,
    scheduling_period: float,
    config: Any | None = None,
) -> float:
    """Return a relative deadline under the selected policy.

    Supported policies:

    ``legacy_floor``
        ``max(ideal * factor, min_periods * period)``.  This preserves older
        experiments when no new policy is configured.

    ``period_aware``
        ``max(factor * (ideal + period_scale * period),
        min_periods * period)``.  The factor therefore remains effective for
        short circuits while still accounting for online decision granularity.

    ``ideal_only``
        ``max(ideal * factor, min_periods * period)`` with the new configurable
        minimum.  Useful for experiments with a negligible scheduling period.
    """
    ideal = max(float(ideal_latency), 1.0)
    factor = max(float(factor), 1e-9)
    period = max(float(scheduling_period), 0.0)
    policy = (
        str(
            getattr(config, "deadline_policy", "legacy_floor")
            if config
            else "legacy_floor"
        )
        .strip()
        .lower()
    )

    if policy == "legacy_floor":
        minimum_periods = float(
            getattr(config, "min_deadline_period_factor", 2.1) if config else 2.1
        )
        return max(ideal * factor, minimum_periods * period)

    minimum_periods = float(
        getattr(config, "deadline_min_periods", 0.0) if config else 0.0
    )
    if policy == "period_aware":
        period_scale = float(
            getattr(config, "deadline_period_scale", 1.0) if config else 1.0
        )
        candidate = factor * (ideal + max(period_scale, 0.0) * period)
    elif policy == "ideal_only":
        candidate = ideal * factor
    else:
        raise ValueError(
            "deadline_policy must be 'legacy_floor', 'period_aware', or "
            f"'ideal_only', got {policy!r}"
        )
    return max(candidate, max(minimum_periods, 0.0) * period)


def policy_metadata(config: Any) -> dict:
    """Return serializable parameters for manifests and trace audits."""
    policy = str(getattr(config, "deadline_policy", "legacy_floor"))
    return {
        "deadline_policy": policy,
        "deadline_period_scale": float(getattr(config, "deadline_period_scale", 1.0)),
        "deadline_min_periods": float(
            getattr(
                config,
                "deadline_min_periods",
                getattr(config, "min_deadline_period_factor", 2.1),
            )
        ),
        "deadline_factors": {
            name: deadline_factor(name, config) for name in DEFAULT_DEADLINE_FACTORS
        },
    }
