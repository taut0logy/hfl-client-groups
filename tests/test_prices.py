import itertools

import numpy as np
import pytest

from hflgroups import prices
from hflgroups.evaluation import load_groups
from hflgroups.network import Network, load_network


def cheapest_by_enumeration(distance, opening, capacity, sites=None):
    clients, places = distance.shape
    best = np.inf
    for chosen in itertools.product(range(places), repeat=clients):
        used = set(chosen)
        if max(map(chosen.count, used)) > capacity or sites not in (None, len(used)):
            continue
        cost = sum(distance[n, h] for n, h in enumerate(chosen)) + sum(opening[h] for h in used)
        best = min(best, cost)
    return best


def random_network(seed, clients=6):
    rng = np.random.default_rng(seed)
    points = rng.random((clients, 2))
    between = np.linalg.norm(points[:, None] - points[None], axis=2)
    return Network(between, 3 + rng.random(clients))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(("capacity", "sites"), [(3, None), (3, 2), (2, 3)])
def test_sites_match_enumeration(seed, capacity, sites):
    rng = np.random.default_rng(seed)
    distance, opening = rng.random((6, 4)), rng.random(4)
    cost = prices.place_sites(distance, opening, capacity, sites)[0]
    expected = cheapest_by_enumeration(distance, opening, capacity, sites)
    assert cost == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_exchange_never_raises_a_price(seed):
    net = random_network(seed)
    groups = [[0, 1, 2], [3, 4, 5]]
    visit = prices.cloud_visit(net, 10, 3)
    collected = prices.to_hub(net, capacity=3)
    assert prices.cloud_visit_exchange(visit, collected, 10 * net.to_cloud) <= visit
    assert prices.group_round_exchange(net, groups) <= prices.group_round(net, groups) + 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_one_more_hop_costs_at_most_the_group_trees(seed):
    net = random_network(seed)
    trees = np.array([prices.group_trees(net, group) for group in ([0, 1, 2], [3, 4, 5])])
    extra_hop = prices.to_hub_extra_hop(net, trees)
    assert (extra_hop <= trees.sum(0) + 1e-9).all()


def test_cheapest_groups_of_geant():
    net = load_network("geant2010", "Seattle")
    price, groups = prices.cheapest_groups(net)
    assert price == pytest.approx(25662.283, abs=0.01)
    assert price == pytest.approx(prices.group_round(net, groups))
    assert price == pytest.approx(prices.group_round(net, load_groups("common")))
    assert sorted(client for group in groups for client in group) == list(range(30))
    assert [len(group) for group in groups] == [10, 10, 10]
