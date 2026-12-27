import json

import numpy as np
import pytest

from hflgroups import prices
from hflgroups.evaluation import (
    EPOCHS,
    PARTITIONS,
    ROOT,
    deployments,
    load_groups,
    partition_name,
    plan_results,
    planned,
    proposition,
    read_json,
    stored_runs,
)
from hflgroups.network import NETWORKS, load_network


def test_stored_runs_are_complete():
    lines = (ROOT / "results/runs.jsonl").read_text().splitlines()
    assert len(stored_runs()) == len(lines), "two runs have the same settings"
    for run in map(json.loads, lines):
        assert (len(run["accuracy"]) - 1) * run["interval"] * run["averages"] == EPOCHS
        if run["groups"]:
            members = [client for group in load_groups(run["groups"]) for client in group]
            assert sorted(members) == list(range(run["clients"]))


def test_every_partition_has_planned_groups():
    for task, methods in planned()["plans"].items():
        expected = {partition_name(partition) for partition in PARTITIONS[task]}
        for networks in methods.values():
            assert set(networks) == set(NETWORKS)
            assert all(set(names) == expected for names in networks.values())


@pytest.mark.parametrize("task", planned()["plans"])
def test_proposition_gives_the_cost_of_every_plan(task):
    for plan in plan_results(task):
        cost = proposition(plan["psi"], plan["ratio"], plan["network"])
        assert cost == pytest.approx(plan["cost"])


def place_name(place):
    return f"{place['network']}-{place['cloud']}-{place['factor']}"


@pytest.mark.parametrize("place", deployments(), ids=place_name)
def test_emulated_trees_have_the_stored_prices(place):
    net = load_network(place["network"], place["cloud"])
    trees = read_json(f"emulation/{place['network']}.json")[place["cloud"]]

    def collect(sites):
        return sum(net.between[members, int(site)].sum() for site, members in sites.items())

    assert collect(trees["groups"]) == pytest.approx(place["A_common"])

    everybody = trees["everybody"]
    sites = [int(site) for site in everybody["sites"]]
    F = collect(everybody["sites"]) + net.between[sites, everybody["hub"]].sum()
    assert F == pytest.approx(place["exchange_common"]["F"])

    relay = trees["relay"][str(place["factor"])]
    R = collect(relay) + place["factor"] * net.to_cloud[[int(site) for site in relay]].sum()
    assert R == pytest.approx(place["R"])


def test_stored_prices_of_the_common_groups():
    for place in deployments():
        net = load_network(place["network"], place["cloud"])
        assert prices.group_round(net, load_groups("common")) == pytest.approx(place["A_common"])
        assert place["R_unlimited"] <= place["R"] + 1e-6
        assert np.isfinite(place["exchange_extra_hop"]["F"])
