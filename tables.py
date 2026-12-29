"""Print the tables of the paper from the stored runs, prices and transfer times."""

import numpy as np

from hflgroups.evaluation import (
    AVERAGES,
    EARLIER,
    EVERYBODY,
    GROUPS,
    INTERVALS,
    NINETY,
    PARTITIONS,
    RELAY,
    TASKS,
    TUNED_GROUPS,
    TUNED_RELAY,
    bill,
    break_even_times,
    compare_tuned,
    deployments,
    geometric_mean,
    planned,
    planned_cases,
    planned_costs,
    points_lost,
    points_lost_half,
    price,
    prices_ninety,
    reached,
    share,
    three_costs,
    tuned_cost,
    visits,
)
from hflgroups.schedules import break_even_price

GROUP_KINDS = {
    "ten-mixed": "3 of 10 clients, well mixed",
    "common": "3 of 10 clients, by location",
    "location-six": "6 of 1 to 9 clients, by location",
    "ten-similar": "3 of 10 clients, similar data",
    "three-mixed": "10 of 3 clients, well mixed",
    "three-similar": "10 of 3 clients, similar data",
}
METHODS = {
    "location": "By location",
    "share-5000": "SHARE (5000)",
    "share-25000": "SHARE (25 000)",
    "shapefl-1800": "ShapeFL (1800)",
    "shapefl-5000": "ShapeFL (5000)",
}


def schedule_name(interval):
    return f"({interval * AVERAGES}, {AVERAGES})"


def main_table():
    print("\nTable I. Three of four averages moved from the cloud to the groups")
    print(f"{'':40s}lost by  half as  relative  extra")
    print(f"{'':40s}moving   often    cost      misses")
    thirty = price("A_common") / price("R")
    cases = [
        (title, task, None, PARTITIONS[task], "common", thirty) for task, title in TASKS.items()
    ]
    for size, groups in ((10, "ninety-ten"), (30, "ninety-thirty")):
        ratio = np.array([row["A"] / row["R"] for row in prices_ninety()[groups]])
        cases.append((f"90 clients, groups of {size}", "fmnist", "ninety", NINETY, groups, ratio))

    for title, task, goals, partitions, groups, ratio in cases:
        for interval in INTERVALS:
            moved = [points_lost(task, p, interval, groups=groups) for p in partitions]
            half = [points_lost_half(task, p, interval) for p in partitions]
            tables = [visits(task, p, interval, groups=groups, goals=goals) for p in partitions]
            price_term = geometric_mean(bill(1, ratio))
            costs = [share(table, GROUPS, RELAY) * price_term for table in tables]
            missed = np.isinf(np.concatenate(tables)).mean(0)
            extra = missed[GROUPS] - missed[RELAY]
            print(
                f"{title:28s}{schedule_name(interval):12s}{np.mean(moved):4.1f}"
                f"{np.mean(half):9.1f}{min(costs):9.2f}-{max(costs):.2f}{100 * extra:7.1f}%"
            )


def time_table():
    print("\nTable II. Seconds per local epoch below which groups finish before the relay")
    print(f"{'Link to the cloud':22s}" + "".join(f"{schedule_name(i):24s}" for i in INTERVALS))
    for rate in (100, 20, 5):
        cells = []
        for interval in INTERVALS:
            limits = break_even_times(rate, interval)
            cells.append(f"{np.median(limits):.2f} s, {(limits > 0).sum():2d} of {len(limits)}")
        print(f"{rate:3d} Mbit/s{'':12s}" + "".join(f"{cell:24s}" for cell in cells))


def groups_table():
    print("\nTable III. Points lost with different groups (Fashion-MNIST) and break-even price")
    print(f"{'':36s}" + "".join(f"{schedule_name(i):10s}" for i in INTERVALS) + "q*")
    partitions = EARLIER["fmnist"]
    for kind, title in GROUP_KINDS.items():
        one_for_all = kind in ("common", "location-six")
        lost, limits = [], []
        for interval in INTERVALS:
            names = [
                kind if one_for_all else f"{kind}-{split}-s{seed}" for split, seed in partitions
            ]
            cases = list(zip(partitions, names, strict=True))
            lost.append(np.mean([points_lost("fmnist", p, interval, groups=g) for p, g in cases]))
            table = np.concatenate([visits("fmnist", p, interval, groups=g) for p, g in cases])
            limits.append(break_even_price(share(table, GROUPS, RELAY), AVERAGES))
        points = "".join(f"{x:<10.1f}" for x in lost)
        print(f"{title:36s}{points}{min(limits):.1f}-{max(limits):.1f}")
    half = [np.mean([points_lost_half("fmnist", p, i) for p in partitions]) for i in INTERVALS]
    print(f"{'Relay, half as many averages':36s}" + "".join(f"{x:<10.1f}" for x in half))


def planner_costs(task, method, without=()):
    """Cost of planned groups relative to the relay and, with exchange, to averaging everybody.

    Means over both schedules and all partitions, targets and deployments.
    """
    relay, everybody = [], []
    for case in planned_cases(task, method):
        rows, common = reached(case["visits"], RELAY, GROUPS), reached(case["visits"])
        for place in deployments():
            if place["network"] != case["network"] or place["network"] in without:
                continue
            R = place["R"]
            relay.append(rows[:, GROUPS] * bill(R, case["A"]) / (rows[:, RELAY] * R))
            R, F = place["exchange_planned"]["R"], place["exchange_planned"]["F"]
            costs = common[:, GROUPS] * bill(R, case["A_exchange"])
            everybody.append(costs / (common[:, EVERYBODY] * bill(R, F)))
    return geometric_mean(np.concatenate(relay)), geometric_mean(np.concatenate(everybody))


def planners_table():
    print("\nTable IV. Groups planned for every network; the last column assumes exchange")
    print(f"{'':32s}{'cost to relay':16s}{'points lost':14s}cost to everybody")
    for task, methods in planned()["plans"].items():
        for method in methods:
            lost = [
                points_lost(task, case["partition"], case["interval"], groups=case["groups"])
                for case in planned_cases(task, method)
            ]
            relay, everybody = planner_costs(task, method)
            print(
                f"{TASKS[task]:15s}{METHODS[method]:17s}{relay:<16.2f}{np.mean(lost):<14.2f}"
                f"{everybody:.2f}"
            )


def exchange_row(costs, lost):
    relay = (costs[GROUPS] < costs[RELAY]).sum()
    both = (costs[GROUPS] < np.minimum(costs[RELAY], costs[EVERYBODY])).sum()
    everybody, groups = geometric_mean(costs[EVERYBODY]), geometric_mean(costs[GROUPS])
    return f"{everybody:<8.2f}{groups:<8.2f}{relay:<8d}{both:<8d}{lost:<8.1f}"


def exchange_table():
    print("\nTable V. Cost relative to the relay if sites can exchange models")
    print(f"{'':20s}{'planned per network':40s}common groups")
    print(f"{'':15s}tau  " + 2 * f"{'full':8s}{'groups':8s}{'relay':8s}{'both':8s}{'loss':8s}")
    for task, title in TASKS.items():
        for interval in INTERVALS:
            tables = [visits(task, p, interval) for p in PARTITIONS[task]]
            table = np.concatenate(tables)
            common = three_costs(table, *(price("exchange_common", x) for x in "RFA"))
            lost = [points_lost(task, p, interval, same_epochs=True) for p in PARTITIONS[task]]
            right = exchange_row(common, np.mean(lost))
            if task in planned()["plans"]:
                lost = [
                    points_lost(
                        task, case["partition"], interval, groups=case["groups"], same_epochs=True
                    )
                    for case in planned_cases(task, "location", intervals=[interval])
                ]
                left = exchange_row(planned_costs(task, interval), np.mean(lost))
            else:  # CIFAR-100 was trained with the common groups only
                R, F = price("exchange_planned", "R"), price("exchange_planned", "F")
                everybody = geometric_mean(three_costs(table, R, F, F)[EVERYBODY])
                left = f"{everybody:<8.2f}" + 4 * f"{'-':8s}"
            print(f"{title:15s}{interval:<5d}{left}{right}")


def tuned_table():
    print("\nTable VI. Both sides tuned in a trial run, charged for a second run")
    print(f"{'':15s}{'partitions':12s}{'relative cost':16s}targets missed, groups and relay")
    for task in ("fmnist", "femnist", "cifar10"):
        ratios, missed = [], []
        for partition in PARTITIONS[task]:
            groups = tuned_cost(task, partition, TUNED_GROUPS)
            relay = tuned_cost(task, partition, TUNED_RELAY)
            ratios.append(compare_tuned(groups, relay)[0])
            missed.append((np.isinf(groups).mean(), np.isinf(relay).mean()))
        by_groups, by_relay = 100 * np.mean(missed, 0)
        print(
            f"{TASKS[task]:15s}{len(ratios):<12d}{min(ratios):.2f}-{max(ratios):.2f}{'':7s}"
            f"{by_groups:.1f}%, {by_relay:.1f}%"
        )


if __name__ == "__main__":
    main_table()
    time_table()
    groups_table()
    planners_table()
    exchange_table()
    tuned_table()
