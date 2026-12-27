import math

import pytest

from hflgroups.schedules import (
    break_even_price,
    break_even_time,
    choose,
    groups_beat_everybody,
    visits_to_target,
)


def test_visits_to_target():
    accuracy = [0.1, 0.4, 0.6, 0.7, 0.8]
    assert visits_to_target(accuracy, 0.6) == 2
    assert visits_to_target(accuracy, 0.7, every=2) == 2
    assert math.isinf(visits_to_target(accuracy, 0.9))


def test_costs_are_equal_at_the_break_even_price():
    q = break_even_price(0.3, 4)
    assert 0.3 * (1 + 3 / q) == pytest.approx(1)
    assert math.isinf(break_even_price(1.0, 4))


def test_times_are_equal_at_the_break_even_time():
    phi, interval, cloud_visit, nearby = 0.3, 5, 2.0, 0.1
    epoch = break_even_time(phi, 4, interval, cloud_visit, nearby)
    relay = interval * epoch + cloud_visit
    grouped = phi * (4 * interval * epoch + cloud_visit + 3 * nearby)
    assert grouped == pytest.approx(relay)


@pytest.mark.parametrize("lag", [0, 1, 2])
@pytest.mark.parametrize("R", [1, 2, 5, 20])
@pytest.mark.parametrize("A", [1, 2])
@pytest.mark.parametrize("extra", [1, 1.1, 1.4, math.inf])
def test_the_chosen_schedule_is_the_cheapest(lag, R, A, extra):
    relay = [0.1 + 0.02 * i for i in range(41)]
    grouped = [0.1] + [max(0.1, 0.1 + 0.08 * (i - lag / 2)) for i in range(1, 11)]
    F, target, m = A * extra, 0.6, 4
    relay_visits = visits_to_target(relay, target)
    everybody_visits = visits_to_target(relay, target, every=m)
    group_visits = visits_to_target(grouped, target)
    costs = {
        "relay": relay_visits * R,
        "groups": group_visits * (R + 3 * A),
        "everybody nearby": everybody_visits * (R + 3 * F),
    }

    choice = choose(relay, grouped, target, m, R, A, F)
    assert costs[choice.schedule] == pytest.approx(min(costs.values()))
    assert choice.cost_groups == pytest.approx(costs["groups"] / costs["relay"])
    if math.isfinite(F):
        psi = group_visits / everybody_visits
        cheaper = costs["groups"] < costs["everybody nearby"] - 1e-9
        assert groups_beat_everybody(R, A, F, psi, m) == cheaper
