"""Cost of a schedule up to a target accuracy, and the choice between the schedules.

A schedule averages the models every `interval` local epochs and visits the cloud at every m-th
average. The relay has m = 1. phi and psi are ratios of cloud visits: phi compares groups with the
relay, psi compares groups with averaging everybody nearby.
"""

import math
from dataclasses import dataclass


def visits_to_target(accuracy, target, every=1):
    """Number of cloud visits until the target accuracy is reached, infinite if it never is.

    `accuracy` starts with the value before training. A relay run read with every=m gives the
    schedule that averages everybody nearby and visits the cloud at every m-th average.
    """
    for visit, value in enumerate(accuracy[::every]):
        if value >= target:
            return visit
    return math.inf


def break_even_price(phi, m):
    """Price ratio R / A above which groups cost less than the relay (Proposition 1)."""
    return (m - 1) * phi / (1 - phi) if phi < 1 else math.inf


def groups_beat_everybody(R, A, F, psi, m):
    """Whether groups cost less than averaging everybody nearby (Proposition 2)."""
    return (m - 1) * (F - psi * A) > (psi - 1) * R


def break_even_time(phi, m, interval, cloud_visit, nearby_round):
    """Seconds per local epoch below which a schedule with nearby averages beats the relay in time.

    `cloud_visit` and `nearby_round` are the durations of the transfers in seconds.
    """
    saved = (1 - phi) * cloud_visit - (m - 1) * phi * nearby_round
    return saved / (interval * (m * phi - 1))


@dataclass
class Choice:
    schedule: str
    cost_groups: float  # relative to the relay
    cost_everybody: float  # relative to the relay


def choose(relay, grouped, target, m, R, A, F=math.inf):
    """Return the cheapest schedule for a target accuracy (Algorithm 1).

    `relay` and `grouped` are the accuracies of one training run each, at the start and after every
    cloud visit. Leave F out if sites cannot exchange models.
    """
    relay_visits = visits_to_target(relay, target)
    everybody_visits = visits_to_target(relay, target, every=m)
    group_visits = visits_to_target(grouped, target)
    if math.isinf(relay_visits):
        raise ValueError("the relay does not reach the target")

    groups = group_visits / relay_visits * (1 + (m - 1) * A / R)
    everybody = everybody_visits / relay_visits * (1 + (m - 1) * F / R)
    if min(groups, everybody) >= 1:
        return Choice("relay", groups, everybody)
    if math.isinf(everybody):
        return Choice("groups", groups, everybody)
    if math.isinf(group_visits):
        return Choice("everybody nearby", groups, everybody)
    if groups_beat_everybody(R, A, F, group_visits / everybody_visits, m):
        return Choice("groups", groups, everybody)
    return Choice("everybody nearby", groups, everybody)
