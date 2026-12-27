"""The measures of the paper, computed from the stored training runs and prices."""

import json
from functools import cache
from pathlib import Path

import numpy as np

from .network import CLOUDS, NETWORKS, PRICE_FACTORS
from .schedules import break_even_time, visits_to_target

ROOT = Path(__file__).resolve().parents[1]

TASKS = {
    "fmnist": "Fashion-MNIST",
    "femnist": "FEMNIST",
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
}
LEARNING_RATE = {"fmnist": 0.03, "femnist": 0.1, "cifar10": 0.01, "cifar100": 0.1}
EPOCHS = 480  # local epochs of every run
INTERVALS = (5, 10)  # local epochs between two averages
AVERAGES = 4  # per cloud visit, in the schedules that average nearby
STREAMS = (0, 1)  # mini-batch sequences

# Lowest and highest target accuracy; the targets in between are 0.005 apart
TARGETS = {
    "fmnist": (0.74, 0.80),
    "femnist": (0.60, 0.68),
    "cifar10": (0.54, 0.62),
    "cifar100": (0.215, 0.275),
    "ninety": (0.75, 0.81),
}

# Data partitions as (split, seed). The schedules were chosen on EARLIER and tested on PARTITIONS.
PARTITIONS = {
    "fmnist": [("dirichlet", s) for s in range(6, 11)] + [("shards", s) for s in range(6, 10)],
    "femnist": [("natural", s) for s in (3, 4, 5)],
    "cifar10": [("dirichlet", s) for s in (2, 3)],
    "cifar100": [("dirichlet", s) for s in (1, 2)],
}
EARLIER = {
    "fmnist": [(split, s) for split in ("dirichlet", "shards") for s in (0, 1)],
    "femnist": [("natural", s) for s in (0, 1)],
    "cifar10": [("dirichlet", s) for s in (0, 1)],
}
NINETY = [(split, s) for split in ("dirichlet", "shards") for s in (11, 12)]

# Columns of the arrays returned by visits() and three_costs()
RELAY, EVERYBODY, GROUPS = 0, 1, 2


def read_json(path):
    return json.loads((ROOT / path).read_text())


@cache
def stored_runs():
    """All training runs: {settings: accuracy at the start and after every cloud visit}."""
    runs = {}
    for line in (ROOT / "results/runs.jsonl").read_text().splitlines():
        run = json.loads(line)
        settings = ("task", "split", "seed", "stream", "rate", "interval", "averages", "groups")
        runs[tuple(run[name] for name in settings)] = np.array(run["accuracy"])
    return runs


@cache
def planned():
    """Contents of groups/planned.json.

    plans   {task: {method: {network: {partition: name of the groups}}}}
    groups  {name: groups}
    sites   like plans, with the sites that SHARE and ShapeFL chose for their groups
    """
    return read_json("groups/planned.json")


def load_groups(name):
    """Client groups by the name that is used in results/runs.jsonl."""
    file = ROOT / f"groups/{name}.json"
    return json.loads(file.read_text()) if file.exists() else planned()["groups"][name]


def partition_name(partition):
    split, seed = partition
    return f"{split}-{seed}"


@cache
def prices():
    return read_json("results/prices.json")


@cache
def prices_ninety():
    return read_json("results/prices_ninety.json")


def deployments():
    return prices()["deployments"]


def price(*path):
    """One price for each of the 48 deployments, e.g. price("exchange_planned", "F")."""
    values = []
    for value in deployments():
        for key in path:
            value = value[key]
        values.append(value)
    return np.array(values)


def on_network(network):
    """Mask of the deployments on one network."""
    return price("network") == network


def accuracy(task, partition, stream, interval, averages=1, groups="common", rate=None):
    """Test accuracy at the start and after every cloud visit; averages=1 is the relay."""
    split, seed = partition
    groups = groups if averages > 1 else None
    rate = rate or LEARNING_RATE[task]
    return stored_runs()[task, split, seed, stream, rate, interval, averages, groups]


def targets(task):
    low, high = TARGETS[task]
    return [round(low + 0.005 * i, 3) for i in range(round((high - low) / 0.005) + 1)]


def visits(
    task,
    partition,
    interval,
    averages=AVERAGES,
    groups="common",
    rate=None,
    goals=None,
    streams=STREAMS,
):
    """Cloud visits to every target by the relay, by averaging everybody nearby and by groups.

    One row per mini-batch sequence and target, infinite where a target is missed. Averaging
    everybody nearby trains like the relay but visits the cloud only at every m-th average.
    """
    rows = []
    for stream in streams:
        relay = accuracy(task, partition, stream, interval, rate=rate)
        grouped = accuracy(task, partition, stream, interval, averages, groups, rate)
        for target in targets(goals or task):
            rows.append(
                (
                    visits_to_target(relay, target),
                    visits_to_target(relay, target, every=averages),
                    visits_to_target(grouped, target),
                )
            )
    return np.array(rows, float)


def reached(table, *schedules):
    """Rows of visits() in which all given schedules reach the target; default: all three."""
    columns = list(schedules) or [RELAY, EVERYBODY, GROUPS]
    return table[np.isfinite(table[:, columns]).all(1)]


def geometric_mean(values, axis=None):
    return np.exp(np.log(values).mean(axis))


def share(table, schedule, other):
    """Cloud visits of one schedule relative to another, at the targets that both reach."""
    rows = reached(table, schedule, other)
    return geometric_mean(rows[:, schedule] / rows[:, other])


def bill(R, nearby, averages=AVERAGES):
    """Price of one cloud visit with the nearby averages before it."""
    return R + (averages - 1) * nearby


def three_costs(table, R, F, A):
    """Mean cost of the three schedules at every deployment, relative to the relay.

    Uses the targets that all three schedules reach.
    """
    rows = reached(table)
    everybody = geometric_mean(rows[:, EVERYBODY] / rows[:, RELAY]) * bill(R, F) / R
    groups = geometric_mean(rows[:, GROUPS] / rows[:, RELAY]) * bill(R, A) / R
    return np.stack([np.ones_like(everybody), everybody, groups])


def final_accuracy(history):
    """Accuracy in points, averaged over the cloud visits in the last sixth of training."""
    epoch = np.linspace(0, EPOCHS, len(history))
    return 100 * history[epoch >= EPOCHS * 5 / 6].mean()


def points_lost(
    task, partition, interval, averages=AVERAGES, groups="common", rate=None, same_epochs=False
):
    """Final accuracy that groups lose against the relay, one value per mini-batch sequence.

    With same_epochs, the relay is tested only when the grouped schedule visits the cloud.
    """
    every = averages if same_epochs else 1
    return [
        final_accuracy(accuracy(task, partition, stream, interval, rate=rate)[::every])
        - final_accuracy(accuracy(task, partition, stream, interval, averages, groups, rate))
        for stream in STREAMS
    ]


def points_lost_half(task, partition, interval, rate=None):
    """Final accuracy that a relay loses by averaging half as often."""
    return [
        final_accuracy(accuracy(task, partition, stream, interval, rate=rate))
        - final_accuracy(accuracy(task, partition, stream, 2 * interval, rate=rate))
        for stream in STREAMS
    ]


def planned_cases(task, method, networks=None, intervals=INTERVALS):
    """Yield the results with the groups that one method planned for every network and partition."""
    plans = planned()["plans"][task][method]
    for network in networks or plans:
        for partition in PARTITIONS[task]:
            name = plans[network][partition_name(partition)]
            for interval in intervals:
                yield {
                    "network": network,
                    "partition": partition,
                    "interval": interval,
                    "groups": name,
                    "visits": visits(task, partition, interval, groups=name),
                    **prices()["plans"][network][name],
                }


def planned_costs(task, interval, prices="exchange_planned", partitions=None, streams=STREAMS):
    """three_costs() with the groups by location that were trained for every network."""
    plans = planned()["plans"][task]["location"]
    costs = np.empty((3, len(deployments())))
    for network in NETWORKS:
        tables = [
            visits(task, p, interval, groups=plans[network][partition_name(p)], streams=streams)
            for p in partitions or PARTITIONS[task]
        ]
        here = on_network(network)
        costs[:, here] = three_costs(
            np.concatenate(tables), *(price(prices, name)[here] for name in "RFA")
        )
    return costs


def plan_results(task):
    """Groups against averaging everybody nearby, one entry per method, network and partition.

    ratio  F / A with exchange
    cost   of groups relative to averaging everybody, mean over deployments and both schedules
    psi    the same for the cloud visits
    """
    results = []
    for method, networks in planned()["plans"][task].items():
        for network, names in networks.items():
            here = on_network(network)
            R, F = price("exchange_planned", "R")[here], price("exchange_planned", "F")[here]
            for partition in PARTITIONS[task]:
                name = names[partition_name(partition)]
                A = prices()["plans"][network][name]["A_exchange"]
                tables = [visits(task, partition, i, groups=name) for i in INTERVALS]
                rows = [reached(table) for table in tables]
                psi = geometric_mean([geometric_mean(x[:, GROUPS] / x[:, EVERYBODY]) for x in rows])
                results.append(
                    {
                        "method": method,
                        "network": network,
                        "partition": partition,
                        "groups": name,
                        "ratio": F[0] / A,
                        "cost": psi * geometric_mean(bill(R, A) / bill(R, F)),
                        "psi": psi,
                    }
                )
    return results


def proposition(psi, ratio, network=None):
    """Cost that Proposition 2 compares with 1, for one or more values of F / A.

    This is the cost of groups relative to averaging everybody nearby, mean over the deployments
    on one network, or over all of them.
    """
    here = on_network(network) if network else slice(None)
    rho = (price("exchange_planned", "R") / price("exchange_planned", "F"))[here]
    nearby = 1 / np.asarray(ratio)[..., None]
    return psi * geometric_mean(bill(rho, nearby) / bill(rho, 1), -1)


def break_even_times(rate, interval, schedule=GROUPS, exchange=False):
    """Compute time per local epoch below which a schedule finishes before the relay.

    One value for each of the 16 emulated networks, the median over the price factors, for a link
    of `rate` Mbit/s to the cloud and the cloud visits on Fashion-MNIST. With exchange, the relay
    may collect all models at one site.
    """
    table = np.concatenate([visits("fmnist", p, interval) for p in PARTITIONS["fmnist"]])
    rows = reached(table)
    phi = geometric_mean(rows[:, schedule] / rows[:, RELAY])
    relays = ("relay", "relay_exchange") if exchange else ("relay",)

    limits = []
    for network in NETWORKS:
        for cloud in CLOUDS:
            times = read_json(f"results/emulation/{network}-{cloud}.json")
            nearby = times["groups" if schedule == GROUPS else "everybody"]["median"]
            by_factor = []
            for factor in PRICE_FACTORS:
                measured = [times[relay][str(factor)][str(rate)] for relay in relays]
                cloud_visit = min(m["up"] + m["down"] for m in measured)
                by_factor.append(break_even_time(phi, AVERAGES, interval, cloud_visit, nearby))
            limits.append(np.median(by_factor))
    return np.array(limits)


TUNED_RELAY = [(interval, 1) for interval in (5, 10, 20, 40, 80)]
TUNED_GROUPS = [(80 // averages, averages) for averages in (1, 2, 4, 8)]


def run_costs(task, partition, stream, schedules, rate=None):
    """Cost to every target, by target, schedule and deployment."""
    R, A = price("R"), price("A_common")
    histories = [
        accuracy(task, partition, stream, interval, averages, rate=rate)
        for interval, averages in schedules
    ]
    bills = [bill(R, A, averages) for _, averages in schedules]
    return np.array(
        [
            [visits_to_target(h, target) * b for h, b in zip(histories, bills, strict=True)]
            for target in targets(task)
        ]
    )


def tuned_cost(task, partition, schedules, rate=None, trials=None):
    """Cost by target and deployment if the cheapest schedule is picked in trial runs.

    The trial uses the first mini-batch sequence of the partition, or of all partitions in
    `trials`. The cost is that of the second sequence.
    """
    trial = sum(run_costs(task, p, 0, schedules, rate) for p in trials or [partition])
    charged = run_costs(task, partition, 1, schedules, rate)
    pick = trial.argmin(1)[:, None]
    costs = np.take_along_axis(charged, pick, 1)[:, 0]
    return np.where(np.isfinite(trial.min(1)), costs, np.inf)


def compare_tuned(ours, other):
    """Relative cost over the targets that both reach at half of the deployments or more.

    Returns the geometric mean, infinite if there is no such target, and the number of targets.
    """
    ratios = []
    for a, b in zip(ours, other, strict=True):
        both = np.isfinite(a) & np.isfinite(b)
        if both.sum() >= len(both) / 2:
            ratios.append(np.log(a[both] / b[both]).mean())
    return np.exp(np.mean(ratios)) if ratios else np.inf, len(ratios)
