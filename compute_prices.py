"""Compute the prices of all deployments with integer programs.

    python compute_prices.py            # 30 clients, results/prices.json
    python compute_prices.py --ninety   # 90 clients, results/prices_ninety.json

R is the price of a cloud visit, A of a round of group averages and F of an average over all
clients nearby (hflgroups/prices.py). For 30 clients there are 48 deployments: four networks, four
cloud sites and three price factors. Each one holds

R, R_unlimited        sites add up at most ten models, or any number
A_common, A_planned   the common groups, or the cheapest three groups of ten on this network
exchange_common       R, F and A if sites exchange models; F uses the sites of the common groups
exchange_planned      the same with the planned groups, and with the cheapest sites for R and F
exchange_extra_hop    the same if R and F may also collect at the sites of the planned groups

"plans" holds A without and with exchange for all groups of the experiments.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from hflgroups import prices
from hflgroups.evaluation import ROOT, load_groups, planned
from hflgroups.network import CLOUDS, NETWORKS, PRICE_FACTORS, load_network

PROCESSES = 4
NINETY_NETWORK = "viatel"


def with_exchange(net, factor, visit, collected, A):
    """R, F and A if all models can be collected at one site for the prices in `collected`."""
    return {
        "R": prices.cloud_visit_exchange(visit, collected, factor * net.to_cloud),
        "F": float(collected.min()),
        "A": A,
    }


def one_network(name):
    net = load_network(name, "Seattle")
    common = load_groups("common")
    A_planned, planned_groups = prices.cheapest_groups(net)
    # Several groupings can be equally cheap. Keep the one that was used for training.
    trained = load_groups(planned()["plans"]["fmnist"]["location"][name]["dirichlet-6"])
    if prices.group_round(net, trained) <= A_planned * (1 + 1e-9):
        planned_groups = trained

    A_common = prices.group_round(net, common)
    A_exchange = prices.group_round_exchange(net, planned_groups)
    through_groups = prices.to_hub_through_groups(net, common)
    one_level = prices.to_hub(net)
    trees = np.array([prices.group_trees(net, group) for group in planned_groups])
    extra_hop = np.minimum(one_level, prices.to_hub_extra_hop(net, trees))

    rows = []
    for cloud in CLOUDS:
        net = load_network(name, cloud)
        for factor in PRICE_FACTORS:
            R = prices.cloud_visit(net, factor)
            exchange = partial(with_exchange, net, factor, R)
            rows.append(
                {
                    "network": name,
                    "cloud": cloud,
                    "factor": factor,
                    "R": R,
                    "R_unlimited": prices.cloud_visit(net, factor, capacity=len(net)),
                    "A_common": A_common,
                    "A_planned": A_planned,
                    "exchange_common": exchange(through_groups, A_common),
                    "exchange_planned": exchange(one_level, A_exchange),
                    "exchange_extra_hop": exchange(extra_hop, A_exchange),
                }
            )
    return planned_groups, rows


def group_prices(name, groups_name):
    net, groups = load_network(name, "Seattle"), load_groups(groups_name)
    return {
        "A": prices.group_round(net, groups),
        "A_exchange": prices.group_round_exchange(net, groups),
    }


def thirty(pool):
    names = {network: {"common"} for network in NETWORKS}
    for methods in planned()["plans"].values():
        for networks in methods.values():
            for network, partitions in networks.items():
                names[network].update(partitions.values())
    plans = [(network, name) for network in NETWORKS for name in sorted(names[network])]

    networks = pool.map(one_network, NETWORKS)
    plan_prices = pool.map(group_prices, *zip(*plans, strict=True), chunksize=4)
    result = {"planned_groups": {}, "deployments": [], "plans": {name: {} for name in NETWORKS}}
    for network, (groups, rows) in zip(NETWORKS, networks, strict=True):
        result["planned_groups"][network] = groups
        result["deployments"] += rows
    for (network, name), values in zip(plans, plan_prices, strict=True):
        result["plans"][network][name] = values
    return result


def ninety_visit(capacity, cloud, factor):
    return prices.cloud_visit(load_network(NINETY_NETWORK, cloud, 90), factor, capacity)


def ninety_hub(hub):
    return prices.to_hub(load_network(NINETY_NETWORK, "Seattle", 90), [hub])[0]


def ninety_trees(group):
    return prices.group_trees(load_network(NINETY_NETWORK, "Seattle", 90), group)


def ninety(pool):
    """Nine groups of ten with sites for ten models, and three of thirty with sites for thirty."""
    nets = {cloud: load_network(NINETY_NETWORK, cloud, 90) for cloud in CLOUDS}
    net = nets["Seattle"]
    places = [(cloud, factor) for cloud in CLOUDS for factor in PRICE_FACTORS]
    visits = {
        capacity: [pool.submit(ninety_visit, capacity, *place) for place in places]
        for capacity in (10, 30)
    }
    ten, thirty = load_groups("ninety-ten"), load_groups("ninety-thirty")
    trees = pool.map(ninety_trees, ten)
    one_level = np.array(list(pool.map(ninety_hub, range(len(net)))))
    trees = np.array(list(trees))
    extra_hop = np.minimum(one_level, prices.to_hub_extra_hop(net, trees))
    A_exchange = float(trees.min(1).sum())

    result = {"ninety-ten": [], "ninety-thirty": []}
    for i, (cloud, factor) in enumerate(places):
        place = {"cloud": cloud, "factor": factor}
        R = visits[10][i].result()
        exchange = partial(with_exchange, nets[cloud], factor, R)
        result["ninety-ten"].append(
            {
                **place,
                "R": R,
                "A": prices.group_round(net, ten),
                "exchange": exchange(one_level, A_exchange),
                "exchange_extra_hop": exchange(extra_hop, A_exchange),
            }
        )
        result["ninety-thirty"].append(
            {**place, "R": visits[30][i].result(), "A": prices.group_round(net, thirty)}
        )
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ninety", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(PROCESSES) as pool:
        result = ninety(pool) if args.ninety else thirty(pool)
    file = ROOT / ("results/prices_ninety.json" if args.ninety else "results/prices.json")
    file.write_text(json.dumps(result, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main()
